#!/bin/sh
# Builds the bridge to Metal for MACBOX_GPU=metal (crates/gdk-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/macbox_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/macbox_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. MacBox loads the stub by its
# full path (MACBOX_METAL_DLL) or from beside gdk-run.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because gdk-run.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
arch="${MACBOX_BRIDGE_ARCH:-x86_64}"
case "$arch" in
    x86_64) unix_dir="x86_64-unix"; win_dir="x86_64-windows"; clang_arch="x86_64" ;;
    arm64)  unix_dir="aarch64-unix"; win_dir="aarch64-windows"; clang_arch="arm64" ;;
    *) echo "unsupported MACBOX_BRIDGE_ARCH: $arch (expected x86_64 or arm64)" >&2; exit 2 ;;
esac
mkdir -p "$out/$unix_dir"
[ "$cc" = none ] || mkdir -p "$out/$win_dir"
so="$out/$unix_dir/macbox_metal.so"
dll="$out/$win_dir/macbox_metal.dll"
# Keep the final basenames inside a temp directory so PE export tables (emitted
# on ARM64EC) record `macbox_metal.dll` rather than a `.tmp.$$` suffix, which
# Wine 12's find_builtin_dll matches when binding the Unix library.
tmp_dir=$(mktemp -d "$out/bridge.tmp.XXXXXX")
so_tmp="$tmp_dir/macbox_metal.so"
dll_tmp="$tmp_dir/macbox_metal.dll"
trap 'rm -rf "$tmp_dir"' EXIT
sh "$(dirname "$0")/metal-bridge-mtl4.sh" pipe > "$tmp_dir/mtl4_pipeline.h"
sh "$(dirname "$0")/metal-bridge-mtl4-cmd.sh" > "$tmp_dir/mtl4_cmd.h"

{
cat <<'OBJC'
// The unix side of MacBox's Metal backend. Wine calls these entries from
// gdk-run.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/gdk-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define MACBOX_HAVE_MFX_FG 1
#else
#define MACBOX_HAVE_MFX_FG 0
#endif
#if __has_include(<Metal/MTL4Compiler.h>)
#define MACBOX_HAVE_MTL4 1
#else
#define MACBOX_HAVE_MTL4 0
#endif
#if __has_include(<MetalFX/MTL4FXTemporalScaler.h>)
#define MACBOX_HAVE_MTL4FX 1
#else
#define MACBOX_HAVE_MTL4FX 0
#endif
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#import <GameController/GameController.h>
#import <CoreHaptics/CoreHaptics.h>
#include <CommonCrypto/CommonDigest.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <notify.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 41

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLCommandQueue> compute_queue;
static id<MTLCommandQueue> rt_queue;
static id<MTLSharedEvent> event;
static id<MTLSharedEvent> compute_event;
static id<MTLSharedEvent> queue_order_event;
static u64 queue_order_seq;
static id<MTLSharedEvent> compute_order_event;
static u64 compute_order_seq;
static id<MTLSharedEvent> rt_event;
static id<MTLSharedEvent> rt_tlas_event;
static _Atomic u64 rt_event_val = 0;
static _Atomic u64 rt_refit_event_val = 0;
static _Atomic u64 rt_event_waited = 0;
static _Atomic u64 rt_tlas_event_val = 0;
static _Atomic u64 rt_blas_inflight = 0;
static int async_compute_on = 0;
static _Atomic u64 last_direct_serial;
static _Atomic u64 last_compute_serial;
static u64 last_upload_serial;
static os_unfair_lock done_lock = OS_UNFAIR_LOCK_INIT;
static u64 done_contiguous;
// Start with a 1024-bit window; grow it if queues finish farther out of order.
static u64 done_bits_inline[16];
static u64 *done_bits = done_bits_inline;
static size_t done_words = 16;
static size_t done_pending;
// 1,048,576 serials use at most 128 KiB for the bitmap.
#define DONE_WINDOW_MAX_SERIALS (1u << 20)
static int done_window_failed;
// Every resource is untracked, so Metal orders nothing by itself:
// `queue_order_event` orders separate command buffers on `queue` (so a faulted
// CB can bump the shared event instead of wedging later CBs on an unsignaled
// `MTLFence`), while `fence` and `rfence` order encoders strictly within a
// single command buffer (`rfence` tracks render-pass fragment completion so
// consecutive barrier-free render passes can overlap vertex/mesh tiling with
// the prior pass's fragment stage on Apple Silicon TBDR).
static id<MTLFence> fence;
static id<MTLFence> rfence;
static id<MTLFence> compute_fence;
static id<MTLResidencySet> residency;
static id<MTLResidencySet> residency_wraps;
static id<MTLResidencySet> residency_recent;
static id<MTLResidencySet> residency_rt;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_added;
static u64 residency_removed;
static int residency_wraps_added;
static u64 residency_wraps_removed;
static int residency_rt_added;
static u64 residency_rt_removed;
static int residency_detach = 1;
static u64 residency_keep_ns = 250000000ull; // 250 ms (`MACBOX_METAL_RESIDENCY_KEEP`)
static u64 residency_last_keep_ns = 0;
static int residency_recent_added;
static u64 residency_recent_removed;
static int residency_flush_removals;
static _Atomic int gpu_revoked;
static _Atomic int gpu_stopping;
static _Atomic int residency_ended;
static os_unfair_lock shared_event_lock = OS_UNFAIR_LOCK_INIT;
static inline int gpu_dead(void)
{
    return atomic_load_explicit(&gpu_stopping, memory_order_acquire)
        || atomic_load_explicit(&gpu_revoked, memory_order_acquire);
}
static int bump_shared_event(id<MTLSharedEvent> ev, u64 target)
{
    if (!ev || target == 0) return 0;
    int bumped = 0;
    os_unfair_lock_lock(&shared_event_lock);
    if (ev.signaledValue < target) { ev.signaledValue = target; bumped = 1; }
    os_unfair_lock_unlock(&shared_event_lock);
    return bumped;
}
// Command buffers on `queue` wait for the one before through
// `queue_order_fast`, a plain MTLEvent: a wait on the MTLSharedEvent leaves
// the GPU idle between command buffers (about 75 us each), a wait on a
// plain event does not. Both are signalled. A plain event cannot be set from
// the CPU, so a command buffer that faults releases its waiters through a
// command buffer on `order_recovery_queue`, and from then on the waits use
// `queue_order_event`. `MACBOX_METAL_SHARED_ORDER=1` waits on it always.
static id<MTLEvent> queue_order_fast;
static id<MTLCommandQueue> order_recovery_queue;
static _Atomic int order_fault_seen;
static inline void order_wait(id<MTLCommandBuffer> cb, u64 seq)
{
    if (queue_order_fast && !atomic_load_explicit(&order_fault_seen, memory_order_acquire))
        [cb encodeWaitForEvent:queue_order_fast value:seq];
    else
        [cb encodeWaitForEvent:queue_order_event value:seq];
}
static inline void order_signal(id<MTLCommandBuffer> cb, u64 seq)
{
    if (queue_order_fast) [cb encodeSignalEvent:queue_order_fast value:seq];
    [cb encodeSignalEvent:queue_order_event value:seq];
}
static int order_release(u64 seq)
{
    int bumped = bump_shared_event(queue_order_event, seq);
    if (!queue_order_fast) return bumped;
    atomic_store_explicit(&order_fault_seen, 1, memory_order_release);
    u64 top = queue_order_seq > seq ? queue_order_seq : seq;
    id<MTLCommandBuffer> r = [order_recovery_queue commandBuffer];
    if (!r) return bumped;
    [r encodeSignalEvent:queue_order_fast value:top];
    [r commit];
    return bumped;
}
static id<MTLEvent> compute_order_fast;
static _Atomic int compute_order_fault_seen;
static inline void compute_order_wait(id<MTLCommandBuffer> cb, u64 seq)
{
    if (compute_order_fast && !atomic_load_explicit(&compute_order_fault_seen, memory_order_acquire))
        [cb encodeWaitForEvent:compute_order_fast value:seq];
    else
        [cb encodeWaitForEvent:compute_order_event value:seq];
}
static inline void compute_order_signal(id<MTLCommandBuffer> cb, u64 seq)
{
    if (compute_order_fast) [cb encodeSignalEvent:compute_order_fast value:seq];
    [cb encodeSignalEvent:compute_order_event value:seq];
}
static int compute_order_release(u64 seq)
{
    int bumped = bump_shared_event(compute_order_event, seq);
    if (!compute_order_fast) return bumped;
    atomic_store_explicit(&compute_order_fault_seen, 1, memory_order_release);
    u64 top = compute_order_seq > seq ? compute_order_seq : seq;
    id<MTLCommandBuffer> r = [order_recovery_queue commandBuffer];
    if (!r) return bumped;
    [r encodeSignalEvent:compute_order_fast value:top];
    [r commit];
    return bumped;
}
static void teardown_gpu_state(const char *why, int for_exit, u64 *out_drained, u64 *out_bumped, u64 *out_res);
static void install_signal_teardown_once(void);
static void gpu_error(NSError *e)
{
    if (e && [e.domain isEqualToString:MTLCommandBufferErrorDomain]
        && e.code == MTLCommandBufferErrorAccessRevoked
        && atomic_exchange(&gpu_revoked, 1) == 0) {
        atomic_store_explicit(&gpu_stopping, 1, memory_order_seq_cst);
        fprintf(stderr, "macbox_metal: macOS revoked this process's GPU access after repeated GPU errors; "
                "stopping submissions, unblocking events, and ending residency\n");
        fflush(stderr);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                teardown_gpu_state("GPU access revoked", 0, NULL, NULL, NULL);
            }
        });
    }
}
static NSString *const WRAP_LABEL = @"wrap";
static NSString *const ON_DEMAND_LABEL = @"on demand";
static _Atomic u64 res_wrap_cnt, res_wrap_bytes;
static _Atomic u64 res_th_cnt, res_th_bytes;
static _Atomic u64 res_rh_cnt, res_rh_bytes;
static _Atomic u64 res_bh_cnt, res_bh_bytes;
static _Atomic u64 res_stex_cnt, res_stex_bytes;
static _Atomic u64 res_sbuf_cnt, res_sbuf_bytes;
// Buffers whose pages take RAM only once written (`make_buffer` flag 2).
static _Atomic u64 res_od_cnt, res_od_bytes;
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// `read_archives_by_kind` is loaded once at init and never mutated, so all pipeline
// worker threads look up cached binaries lock-free in parallel (only searching shards
// of their own pipeline kind). Cache misses compile and return immediately, then record
// asynchronously into a new immutable delta shard on a background serial queue (or, in
// `MACBOX_PREBUILD=1` mode, directly into an 8-slot per-kind parallel builder pool).
static NSString *ir_cache_dir;
static NSArray<NSString *> *ir_fallback_dirs;
static NSString *archive_root;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
// Binary archive streams for vertex render (0), compute (1), mesh+fragment
// (2), and object+mesh+fragment geometry emulation (3) so Apple's gpuarchiver
// never mixes mismatched pipeline stage layouts in one shard.
//
// Shards are immutable: each save packs the pipelines registered since the
// previous save into a new archive and writes it as the next free shard. An
// archive that was serialized or loaded before is never added to and packed
// again: repacking reads back the pipelines it packed earlier, and gpuarchiver
// refuses some of those ("expecting 'fragment' stage in pipeline no. N"),
// which used to lose every pipeline registered after a shard's first save.
enum { ARCHIVE_KIND_RENDER = 0, ARCHIVE_KIND_COMPUTE = 1, ARCHIVE_KIND_MESH = 2, ARCHIVE_KIND_GEOM = 3, ARCHIVE_KINDS = 4 };
static NSArray<id<MTLBinaryArchive>> *read_archives_by_kind[ARCHIVE_KINDS];
// The next free immutable shard index of each kind (shared atomically by
// `archive_save_queue` and `MACBOX_PREBUILD=1` parallel archive slots).
static _Atomic int write_shard_idx[ARCHIVE_KINDS];
static dispatch_queue_t archive_save_queue;
static dispatch_group_t archive_save_group;
static int archive_fail_next_save;
static _Atomic u64 archive_dirty_count[ARCHIVE_KINDS], archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses;
static _Atomic int hud_compiles_active;
static _Atomic u64 hud_last_compile_ns;
static _Atomic u64 hud_waiting_pipelines;
// Shards read at init, shards written to disk, and failures registering a
// pipeline, serializing a shard or moving it into place (`archive_stats`).
static _Atomic u64 archive_shards_loaded, archive_shards_written;
static _Atomic u64 archive_add_failures, archive_save_failures, archive_rename_failures;
static _Atomic u64 archive_dropped;
static int mtl4_compiler_active = 0;
enum { MTL4_SLOTS = 4 };
static int mtl4_slot_count = 1;
static NSArray *read_mtl4_archives_by_kind[ARCHIVE_KINDS]; // NSArray<id<MTL4Archive>> * on macOS 26+
static _Atomic NSUInteger mtl4_last_hit_shard[ARCHIVE_KINDS];
static __strong id mtl4_compilers[ARCHIVE_KINDS][MTL4_SLOTS]; // id<MTL4Compiler> on macOS 26+
static __strong id mtl4_serializers[ARCHIVE_KINDS][MTL4_SLOTS]; // id<MTL4PipelineDataSetSerializer> on macOS 26+
static pthread_rwlock_t mtl4_slot_rwlock[ARCHIVE_KINDS][MTL4_SLOTS];
static _Atomic int mtl4_active_slot[ARCHIVE_KINDS];
static _Atomic uint32_t mtl4_rr[ARCHIVE_KINDS];
static _Atomic int mtl4_next_shard_idx[ARCHIVE_KINDS];
static _Atomic u64 mtl4_slot_dirty[ARCHIVE_KINDS][MTL4_SLOTS];
static _Atomic int mtl4_slot_flush_queued[ARCHIVE_KINDS][MTL4_SLOTS];
static int mtl4_double_buffered = 0;
typedef void (^archive_add_block)(id<MTLBinaryArchive>, NSString *);
// Registrations not yet in a shard, replayed into a new archive at each save.
static NSMutableArray<archive_add_block> *archive_unsaved[ARCHIVE_KINDS];
static _Atomic int archive_kind_off[ARCHIVE_KINDS];
static const NSUInteger ARCHIVE_GIVE_UP_AT = 16;
// Parallel per-kind archive builders used during offline prebuild (`MACBOX_PREBUILD=1`)
// so worker threads compile directly into independent shards without funneling
// through a single serial queue.
#define PREBUILD_SLOTS 8
#define PREBUILD_SHARD_PIPELINES 200
struct prebuild_slot {
    pthread_mutex_t lock;
    id<MTLBinaryArchive> archive;
    NSMutableArray<archive_add_block> *unsaved;
    int count;
};
static struct prebuild_slot prebuild_slots[ARCHIVE_KINDS][PREBUILD_SLOTS];
static _Atomic uint32_t prebuild_rr[ARCHIVE_KINDS];
static int prebuild_slots_inited;
static int prebuild_init_flag;
static int gpu_family;

static int prebuild_mode(void)
{
    if (prebuild_init_flag) return 1;
    static int env_on = -1;
    if (env_on < 0) {
        const char *e = getenv("MACBOX_PREBUILD");
        env_on = (e && strcmp(e, "1") == 0);
    }
    return env_on;
}

static int prewarm_all_mode(void)
{
    static int env_on = -1;
    if (env_on < 0) {
        const char *e = getenv("MACBOX_PREWARM_ALL");
        env_on = (e && strcmp(e, "1") == 0);
    }
    return env_on;
}

static int mtl4_cmd_enabled(void);

#include "mtl4_pipeline.h"

// A save waits for this many new pipelines, or `ARCHIVE_SAVE_DELAY_S` after
// the first one. Every save is a shard file, so small deltas are batched.
static const u64 ARCHIVE_SAVE_BATCH = 128;
static const long long ARCHIVE_SAVE_DELAY_S = 30;
static const int ARCHIVE_MAX_SHARDS = 999;

static NSString *archive_shard_path(int kind, int idx)
{
    if (!archive_root) return nil;
    if (kind == ARCHIVE_KIND_COMPUTE) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-c-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_MESH) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-m-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_GEOM) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-g-%02d.metallib", idx]];
    }
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

// Rate-limited: the first few archive write failures of each kind.
static void archive_warn(_Atomic u64 *count, const char *what, NSString *path, const char *why)
{
    if (atomic_fetch_add(count, 1) < 8)
        fprintf(stderr, "macbox_metal: binary archive %s failed for %s (%s)\n",
                what, path.lastPathComponent.UTF8String ?: "?", why ?: "?");
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

static int dir_has_archive_shards(NSString *dir)
{
    if (!dir) return 0;
    NSArray<NSString *> *entries = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil];
    for (NSString *name in entries) {
        if ([name hasPrefix:@"."]) continue;
        if (![name hasSuffix:@".metallib"]) continue;
        if (file_size_bytes([dir stringByAppendingPathComponent:name]) > 0) return 1;
    }
    return 0;
}

// Find the existing prefix before creating a cache path. Inspect its real
// ancestors so a symlink cannot redirect a cache write into a source tree.
static BOOL external_cache_path(NSString *path)
{
    if (!path.isAbsolutePath || [path.pathComponents containsObject:@".."]) return NO;
    NSString *existing = path;
    struct stat st;
    while (lstat(existing.fileSystemRepresentation, &st) != 0) {
        if (errno != ENOENT) return NO;
        existing = existing.stringByDeletingLastPathComponent;
        if (!existing.length) return NO;
    }
    char *resolved = realpath(existing.fileSystemRepresentation, NULL);
    if (!resolved) return NO;
    NSString *ancestor = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:resolved length:strlen(resolved)];
    free(resolved);
    while (ancestor.length) {
        NSString *marker = [ancestor stringByAppendingPathComponent:@".macbox-root"];
        if (lstat(marker.fileSystemRepresentation, &st) == 0 || (errno != ENOENT && errno != ENOTDIR)) return NO;
        if ([ancestor isEqualToString:@"/"]) break;
        ancestor = ancestor.stringByDeletingLastPathComponent;
    }
    return YES;
}

static uint64_t ir_compat_flags(void);
static int tight_heaps(void);

// `raw`: the cache folder the caller found in its environment (empty: none).
static int is_transient_compiler_error(NSError *error);

static void init_cache(const char *raw, BOOL archive_write)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    mtl4_compiler_active = mtl4_compiler_enabled();
    unsigned htag = compute_hint_tag();
    if (!raw[0]) {
        if (mtl4_compiler_active) mtl4_compiler_active = init_mtl4_compilers(0);
        fprintf(stderr, "macbox_metal: pipeline compiler=%s (cache=off, req_tpg=%d, fwd_progress=%d, contention_relief=%d)\n",
                mtl4_compiler_active ? "metal4" : "metal3",
                req_tpg_enabled(), compute_fwd_progress_mode(), compute_contention_relief_mode());
        return;
    }
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (raw[i] || buf[0] != '/') {
        if (mtl4_compiler_active) mtl4_compiler_active = init_mtl4_compilers(0);
        return;
    }
    NSString *base = [NSString stringWithUTF8String:buf];
    uint64_t icf = ir_compat_flags();
    NSString *m4_tag = [NSString stringWithFormat:@"metal-cache-m4-v2-f%d-c%llx-h%x", gpu_family, (unsigned long long)icf, htag];
    NSString *m3_default_tag = [NSString stringWithFormat:@"metal-cache-v2-f%d-c%llx", gpu_family, (unsigned long long)icf];
    NSString *m3_tag = (htag == 1)
        ? m3_default_tag
        : [NSString stringWithFormat:@"metal-cache-v2-f%d-c%llx-h%x", gpu_family, (unsigned long long)icf, htag];
    NSString *m4_default_tag = [NSString stringWithFormat:@"metal-cache-m4-v2-f%d-c%llx-h1", gpu_family, (unsigned long long)icf];
    if (mtl4_compiler_active && !mtl4_compiler_explicit() && !prebuild_mode() && !prewarm_all_mode() && !mtl4_cmd_enabled()) {
        NSString *m4_dir = [base stringByAppendingPathComponent:m4_tag];
        NSString *m3_dir = [base stringByAppendingPathComponent:m3_tag];
        if (!dir_has_archive_shards(m4_dir) && dir_has_archive_shards(m3_dir)) {
            mtl4_compiler_active = 0;
            fprintf(stderr, "macbox_metal: preserving warm Metal 3 pipeline archive in %s (set MACBOX_METAL_MTL4_COMPILER=1 or run tools/macos/prewarm.sh to migrate to Metal 4)\n",
                    m3_dir.UTF8String ?: "?");
        }
    }
    NSString *tag = mtl4_compiler_active ? m4_tag : m3_tag;
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    NSMutableArray<NSString *> *fb_dirs = [NSMutableArray new];
    NSFileManager *fm = [NSFileManager defaultManager];
    for (NSString *cand_tag in @[m3_tag, m3_default_tag, m4_default_tag, m4_tag]) {
        if ([cand_tag isEqualToString:tag]) continue;
        NSString *cand_ir = [[base stringByAppendingPathComponent:cand_tag] stringByAppendingPathComponent:@"ir"];
        BOOL is_dir = NO;
        if ([fm fileExistsAtPath:cand_ir isDirectory:&is_dir] && is_dir && ![fb_dirs containsObject:cand_ir]) {
            [fb_dirs addObject:cand_ir];
        }
    }
    ir_fallback_dirs = fb_dirs.count ? [fb_dirs copy] : nil;
    archive_root = root;
    NSError *err = nil;
    if (!external_cache_path(ir_cache_dir) || ![fm createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        fprintf(stderr, "macbox_metal: cache %s unusable (%s); pipelines are not cached\n",
                root.UTF8String ?: "?", err ? err.localizedDescription.UTF8String ?: "?" : "inside the source tree");
        ir_cache_dir = nil;
        ir_fallback_dirs = nil;
        archive_root = nil;
        if (mtl4_compiler_active) mtl4_compiler_active = init_mtl4_compilers(0);
        return;
    }
    dispatch_qos_class_t qos = prebuild_mode() ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY;
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, qos, 0);
    archive_save_group = dispatch_group_create();
    if (archive_write) archive_save_queue = dispatch_queue_create("macbox.metal.archive_save", qa);
#if MACBOX_HAVE_MTL4
    if (mtl4_compiler_active) {
        if (@available(macOS 26.0, *)) {
            if (init_mtl4_compilers(archive_write_enabled())) {
                if (archive_write && prebuild_mode()) {
                    dispatch_queue_attr_t cqa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, qos, 0);
                    archive_save_queue = dispatch_queue_create("macbox.metal.archive_save", cqa);
                }
                u64 total_loaded4 = 0;
                for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
                    NSMutableArray *loaded4 = [NSMutableArray new];
                    int last_existing = -1;
                    for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
                        NSString *p = archive_shard_path(kind, idx);
                        if (!file_size_bytes(p)) continue;
                        last_existing = idx;
                        err = nil;
                        id<MTL4Archive> a = [device newArchiveWithURL:[NSURL fileURLWithPath:p] error:&err];
                        if (a) {
                            [loaded4 addObject:a];
                            atomic_fetch_add(&archive_shards_loaded, 1);
                            total_loaded4++;
                        } else {
                            fprintf(stderr, "macbox_metal: binary archive %s reload failed (%s), skipping\n",
                                    p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
                        }
                    }
                    read_mtl4_archives_by_kind[kind] = [loaded4 copy];
                    atomic_store(&mtl4_last_hit_shard[kind], 0);
                    atomic_store(&mtl4_rr[kind], 0);
                    atomic_store(&mtl4_next_shard_idx[kind], last_existing + 1);
                    atomic_store(&write_shard_idx[kind], last_existing + 1);
                }
                fprintf(stderr, "macbox_metal: pipeline compiler=metal4 (shards_loaded=%llu, req_tpg=%d, fwd_progress=%d, contention_relief=%d)\n",
                        (unsigned long long)total_loaded4,
                        req_tpg_enabled(), compute_fwd_progress_mode(), compute_contention_relief_mode());
                fprintf(stderr, "macbox_metal: pipeline archive: %llu shards loaded from %s%s\n",
                        (unsigned long long)total_loaded4, root.UTF8String ?: "?",
                        archive_write ? "" : " (read only: MACBOX_METAL_ARCHIVE_WRITE=0)");
                return;
            }
            mtl4_compiler_active = 0;
        } else {
            mtl4_compiler_active = 0;
        }
    }
#endif
    u64 total_loaded = 0;
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray new];
        int last_existing = -1;
        for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
            NSString *p = archive_shard_path(kind, idx);
            if (!file_size_bytes(p)) continue;
            last_existing = idx;
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            bd.url = [NSURL fileURLWithPath:p];
            err = nil;
            id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&err];
            if (a) {
                [loaded addObject:a];
                atomic_fetch_add(&archive_shards_loaded, 1);
                total_loaded++;
            } else {
                fprintf(stderr, "macbox_metal: binary archive %s reload failed (%s), skipping\n",
                        p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
            }
        }
        read_archives_by_kind[kind] = [loaded copy];
        atomic_store(&write_shard_idx[kind], last_existing + 1);
        for (int s = 0; s < PREBUILD_SLOTS; s++) {
            pthread_mutex_init(&prebuild_slots[kind][s].lock, NULL);
        }
    }
    prebuild_slots_inited = 1;
    fprintf(stderr, "macbox_metal: pipeline archive: %llu shards loaded from %s%s\n",
            (unsigned long long)total_loaded, root.UTF8String ?: "?",
            archive_write ? "" : " (read only: MACBOX_METAL_ARCHIVE_WRITE=0)");
}

// Packs `adds` into a new archive and writes it as the next free shard. The
// archiver refuses a whole archive for one pipeline it cannot pack, so a
// refused batch is split in halves, each written as its own shard, until the
// refused pipelines stand alone and are dropped. `retry_alone`: a lone
// pipeline refused at the first try is tried once more. After a transient
// compiler service failure, the unsaved rest goes to `requeue`.
static NSUInteger archive_write_batch(int kind, NSArray<archive_add_block> *adds, int retry_alone,
                                      NSMutableArray<archive_add_block> *requeue, int *transient)
{
    if (!adds.count) return 0;
    if (*transient) {
        [requeue addObjectsFromArray:adds];
        return 0;
    }
    if (atomic_load(&write_shard_idx[kind]) > ARCHIVE_MAX_SHARDS) {
        if (!atomic_exchange(&archive_kind_off[kind], 1))
            fprintf(stderr, "macbox_metal: binary archive: all %d shards of %s are used; no more of this kind are saved\n",
                    ARCHIVE_MAX_SHARDS + 1, archive_shard_path(kind, 0).lastPathComponent.UTF8String ?: "?");
        atomic_fetch_add(&archive_dropped, adds.count);
        return 0;
    }
    NSString *tmp = [archive_root stringByAppendingPathComponent:
        [NSString stringWithFormat:@"shard-%d.tmp.%d.%llu", kind, (int)getpid(), (u64)(uintptr_t)pthread_self()]];
    NSString *hint_path = archive_shard_path(kind, atomic_load(&write_shard_idx[kind]));
    if (!external_cache_path(tmp) || !external_cache_path(hint_path)) {
        archive_warn(&archive_save_failures, "save", hint_path, "path inside the source tree");
        atomic_fetch_add(&archive_dropped, adds.count);
        return 0;
    }
    NSError *err = nil;
    BOOL saved = NO;
    @autoreleasepool {
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
        if (!archive) {
            archive_warn(&archive_save_failures, "creation", hint_path, err.localizedDescription.UTF8String);
            [requeue addObjectsFromArray:adds];
            *transient = 1;
            return 0;
        }
        for (archive_add_block add in adds) add(archive, hint_path);
        err = nil;
        if (archive_fail_next_save) {
            archive_fail_next_save = 0;
            err = [NSError errorWithDomain:@"macbox" code:1 userInfo:@{NSLocalizedDescriptionKey: @"injected save failure"}];
        } else {
            saved = [archive serializeToURL:[NSURL fileURLWithPath:tmp] error:&err];
        }
    }
    if (saved) {
        int idx = atomic_fetch_add(&write_shard_idx[kind], 1);
        if (idx > ARCHIVE_MAX_SHARDS) {
            unlink(tmp.UTF8String);
            if (!atomic_exchange(&archive_kind_off[kind], 1))
                fprintf(stderr, "macbox_metal: binary archive: all %d shards of %s are used; no more of this kind are saved\n",
                        ARCHIVE_MAX_SHARDS + 1, archive_shard_path(kind, 0).lastPathComponent.UTF8String ?: "?");
            atomic_fetch_add(&archive_dropped, adds.count);
            return 0;
        }
        NSString *path = archive_shard_path(kind, idx);
        if (!external_cache_path(path)) {
            archive_warn(&archive_save_failures, "save", path, "path inside the source tree");
            unlink(tmp.UTF8String);
            atomic_fetch_add(&archive_dropped, adds.count);
            return 0;
        }
        if (rename(tmp.UTF8String, path.UTF8String) != 0) {
            archive_warn(&archive_rename_failures, "rename", path, strerror(errno));
            unlink(tmp.UTF8String);
            atomic_fetch_add(&archive_dropped, adds.count);
            return 0;
        }
        atomic_fetch_add(&archive_shards_written, 1);
        return adds.count;
    }
    archive_warn(&archive_save_failures, "serialization", tmp, err.localizedDescription.UTF8String);
    unlink(tmp.UTF8String);
    if (is_transient_compiler_error(err)) {
        *transient = 1;
        [requeue addObjectsFromArray:adds];
        return 0;
    }
    if (adds.count == 1) {
        if (retry_alone) return archive_write_batch(kind, adds, 0, requeue, transient);
        atomic_fetch_add(&archive_dropped, 1);
        return 0;
    }
    NSUInteger half = adds.count / 2;
    NSUInteger kept = archive_write_batch(kind, [adds subarrayWithRange:NSMakeRange(0, half)], 0, requeue, transient);
    kept += archive_write_batch(kind, [adds subarrayWithRange:NSMakeRange(half, adds.count - half)], 0, requeue, transient);
    return kept;
}

#if MACBOX_HAVE_MTL4
static void save_mtl4_slot_on_queue(int kind, int slot)
{
    if (@available(macOS 26.0, *)) {
        if (!archive_root || !mtl4_serializers[kind][slot]
            || atomic_load_explicit(&mtl4_next_shard_idx[kind], memory_order_acquire) > ARCHIVE_MAX_SHARDS) {
            atomic_store_explicit(&mtl4_slot_flush_queued[kind][slot], 0, memory_order_release);
            return;
        }
        if (atomic_load_explicit(&mtl4_slot_dirty[kind][slot], memory_order_acquire) == 0) {
            atomic_store_explicit(&mtl4_slot_flush_queued[kind][slot], 0, memory_order_release);
            return;
        }
        // Flip active slot BEFORE taking wrlock so new compiles immediately use the next slot.
        if (mtl4_double_buffered && mtl4_slot_count > 1) {
            int expected = slot;
            atomic_compare_exchange_strong_explicit(&mtl4_active_slot[kind], &expected,
                (slot + 1) % mtl4_slot_count, memory_order_acq_rel, memory_order_acquire);
        }
        pthread_rwlock_wrlock(&mtl4_slot_rwlock[kind][slot]);
        u64 dirty = atomic_exchange_explicit(&mtl4_slot_dirty[kind][slot], 0, memory_order_acq_rel);
        if (!dirty) {
            atomic_store_explicit(&mtl4_slot_flush_queued[kind][slot], 0, memory_order_release);
            pthread_rwlock_unlock(&mtl4_slot_rwlock[kind][slot]);
            return;
        }
        NSString *tmp = [archive_root stringByAppendingPathComponent:
            [NSString stringWithFormat:@".mtl4-tmp-%d-%d-%d-%llu.metallib",
                kind, slot, (int)getpid(), (u64)(uintptr_t)pthread_self()]];
        if (!external_cache_path(tmp)) {
            atomic_store_explicit(&mtl4_slot_flush_queued[kind][slot], 0, memory_order_release);
            pthread_rwlock_unlock(&mtl4_slot_rwlock[kind][slot]);
            archive_warn(&archive_save_failures, "save", tmp, "path inside the source tree");
            return;
        }
        if (archive_fail_next_save) {
            archive_fail_next_save = 0;
            archive_warn(&archive_save_failures, "serialization", tmp, "injected save failure");
        }
        NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
        NSError *err = nil;
        id<MTL4PipelineDataSetSerializer> ser = mtl4_serializers[kind][slot];
        BOOL ok = [ser serializeAsArchiveAndFlushToURL:tmp_url error:&err];
        atomic_store_explicit(&mtl4_slot_flush_queued[kind][slot], 0, memory_order_release);
        pthread_rwlock_unlock(&mtl4_slot_rwlock[kind][slot]);
        if (!ok) {
            unlink(tmp.UTF8String);
            NSString *desc = err.localizedDescription ?: @"";
            if ([desc rangeOfString:@"Nothing to serialize" options:NSCaseInsensitiveSearch].location != NSNotFound) {
                return;
            }
            archive_warn(&archive_save_failures, "serialization", tmp, err.localizedDescription.UTF8String);
            if (is_transient_compiler_error(err)) {
                atomic_fetch_add_explicit(&mtl4_slot_dirty[kind][slot], dirty, memory_order_acq_rel);
            }
            return;
        }
        int idx = atomic_fetch_add_explicit(&mtl4_next_shard_idx[kind], 1, memory_order_acq_rel);
        if (idx > ARCHIVE_MAX_SHARDS) {
            unlink(tmp.UTF8String);
            return;
        }
        NSString *dst = archive_shard_path(kind, idx);
        if (!external_cache_path(dst)) {
            unlink(tmp.UTF8String);
            archive_warn(&archive_save_failures, "save", dst, "path inside the source tree");
            return;
        }
        if (rename(tmp.UTF8String, dst.UTF8String) != 0) {
            archive_warn(&archive_rename_failures, "rename", dst, strerror(errno));
            unlink(tmp.UTF8String);
            return;
        }
        atomic_fetch_add(&archive_shards_written, 1);
    }
}
#endif

static void save_archive_kind_on_queue(int kind)
{
#if MACBOX_HAVE_MTL4
    if (mtl4_compiler_active) {
        int n = mtl4_slot_count > 0 ? mtl4_slot_count : 1;
        int cur = mtl4_double_buffered ? (atomic_load_explicit(&mtl4_active_slot[kind], memory_order_acquire) % n) : 0;
        for (int s = 0; s < n; s++) {
            if (s != cur) save_mtl4_slot_on_queue(kind, s);
        }
        save_mtl4_slot_on_queue(kind, cur);
        return;
    }
#endif
    u64 dirty = atomic_exchange(&archive_dirty_count[kind], 0);
    if (!dirty || !archive_unsaved[kind].count) return;
    NSArray<archive_add_block> *adds = [archive_unsaved[kind] copy];
    [archive_unsaved[kind] removeAllObjects];
    NSMutableArray<archive_add_block> *requeue = [NSMutableArray new];
    int transient = 0;
    u64 shards_before = atomic_load(&archive_shards_written);
    u64 failures_before = atomic_load(&archive_save_failures) + atomic_load(&archive_rename_failures);
    NSUInteger kept = archive_write_batch(kind, adds, 1, requeue, &transient);
    if (requeue.count) {
        [archive_unsaved[kind] addObjectsFromArray:requeue];
        atomic_fetch_add(&archive_dirty_count[kind], requeue.count);
    }
    u64 failures = atomic_load(&archive_save_failures) + atomic_load(&archive_rename_failures) - failures_before;
    if (!failures) return;
    NSUInteger dropped = adds.count - kept - requeue.count;
    if (!kept && adds.count >= ARCHIVE_GIVE_UP_AT && !requeue.count) {
        atomic_store(&archive_kind_off[kind], 1);
        fprintf(stderr, "macbox_metal: binary archive %s: none of %lu new pipelines serializes; no more of this kind are saved this session\n",
                archive_shard_path(kind, atomic_load(&write_shard_idx[kind])).lastPathComponent.UTF8String ?: "?", (unsigned long)adds.count);
        return;
    }
    fprintf(stderr, "macbox_metal: binary archive %s: kept %lu of %lu new pipelines in %llu shards, dropped %lu it could not save%s\n",
            archive_shard_path(kind, 0).lastPathComponent.UTF8String ?: "?", (unsigned long)kept, (unsigned long)adds.count,
            (unsigned long long)(atomic_load(&archive_shards_written) - shards_before), (unsigned long)dropped,
            requeue.count ? ", the rest waits for the compiler service" : "");
}

static void save_archive_on_queue(void)
{
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        save_archive_kind_on_queue(kind);
    }
}

static void mark_archive_dirty_on_queue(int kind)
{
    u64 n = atomic_fetch_add(&archive_dirty_count[kind], 1) + 1;
    if (!archive_save_queue) return;
    if (n >= ARCHIVE_SAVE_BATCH) {
        save_archive_kind_on_queue(kind);
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ARCHIVE_SAVE_DELAY_S * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int binary_archives_enabled(void)
{
    static int on;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ on = !getenv("MTL_SHADER_VALIDATION"); });
    return on;
}

static int archive_write_enabled(void)
{
    return binary_archives_enabled() && archive_save_queue != nil;
}

// Keeps a pipeline's registration for the next save; the save replays it
// into that save's new archive.
static void enqueue_archive_add(int kind, void (^add_fn)(id<MTLBinaryArchive>, NSString *))
{
    if (!archive_write_enabled() || !archive_root || atomic_load(&archive_kind_off[kind])) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 4096) {
        atomic_fetch_sub(&archive_pending, 1);
        return;
    }
    archive_add_block add = [add_fn copy];
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            if (!archive_unsaved[kind]) archive_unsaved[kind] = [NSMutableArray new];
            [archive_unsaved[kind] addObject:add];
            mark_archive_dirty_on_queue(kind);
        }
        atomic_fetch_sub(&archive_pending, 1);
    });
}

#if MACBOX_HAVE_MTL4
static void schedule_mtl4_archive_flush(int kind, int slot, u64 dirty_after)
{
    if (!archive_write_enabled() || !mtl4_serializers[kind][slot]) return;
    if (dirty_after >= mtl4_flush_batch()) {
        if (atomic_exchange_explicit(&mtl4_slot_flush_queued[kind][slot], 1, memory_order_acq_rel) == 0) {
            // Flip active slot eagerly before the async flush runs so incoming
            // compiles immediately spill onto the alternate slot during bursts.
            if (mtl4_double_buffered && mtl4_slot_count > 1) {
                int expected = slot;
                atomic_compare_exchange_strong_explicit(&mtl4_active_slot[kind], &expected,
                    (slot + 1) % mtl4_slot_count, memory_order_acq_rel, memory_order_acquire);
            }
            dispatch_group_async(archive_save_group, archive_save_queue, ^{
                @autoreleasepool {
                    save_mtl4_slot_on_queue(kind, slot);
                }
            });
        }
        return;
    }
    if (!prebuild_mode() && atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ARCHIVE_SAVE_DELAY_S * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}
#endif
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ mach_timebase_info(&base); });
    return mach_absolute_time() * base.numer / base.denom;
}

static void mark_serial_done(u64 serial)
{
    os_unfair_lock_lock(&done_lock);
    if (serial > done_contiguous) {
        u64 diff = serial - done_contiguous - 1;
        if (gpu_dead() && (diff >= 1024 || done_window_failed)) {
            // Teardown deliberately unblocks all outstanding work.
            done_contiguous = serial;
            memset(done_bits, 0, done_words * sizeof(*done_bits));
            done_pending = 0;
        } else {
            if (diff / 64 >= done_words) {
                if (diff >= DONE_WINDOW_MAX_SERIALS) {
                    if (!done_window_failed)
                        fprintf(stderr, "macbox_metal: completion window limit reached; progress held until teardown\n");
                    done_window_failed = 1;
                    goto publish_done;
                }
                u64 need = diff / 64 + 1;
                size_t words = done_words;
                while (words < need && words <= SIZE_MAX / 2 / 64) words *= 2;
                if (words < need || words > SIZE_MAX / 64) {
                    fprintf(stderr, "macbox_metal: completion window is too large\n");
                    goto publish_done;
                }
                u64 *grown = calloc(words, sizeof(*grown));
                if (!grown) {
                    if (!done_window_failed)
                        fprintf(stderr, "macbox_metal: cannot grow completion window; progress held until teardown\n");
                    done_window_failed = 1;
                    goto publish_done;
                }
                // The window is a ring indexed by serial. Remap its live bits
                // before changing its power-of-two capacity.
                size_t old_mask = done_words * 64 - 1, new_mask = words * 64 - 1;
                for (size_t i = 1; i <= old_mask + 1; i++) {
                    u64 n = done_contiguous + i;
                    size_t old = (size_t)n & old_mask, next = (size_t)n & new_mask;
                    if (done_bits[old >> 6] & (1ull << (old & 63)))
                        grown[next >> 6] |= 1ull << (next & 63);
                }
                if (done_bits != done_bits_inline) free(done_bits);
                done_bits = grown;
                done_words = words;
            }
            size_t mask = done_words * 64 - 1, index = (size_t)serial & mask;
            u64 bit = 1ull << (index & 63);
            if (!(done_bits[index >> 6] & bit)) {
                done_bits[index >> 6] |= bit;
                done_pending++;
            }
            while (done_pending) {
                index = (size_t)(done_contiguous + 1) & mask;
                bit = 1ull << (index & 63);
                if (!(done_bits[index >> 6] & bit)) break;
                done_bits[index >> 6] &= ~bit;
                done_pending--;
                done_contiguous++;
            }
        }
        if (!done_pending && done_words > 16) {
            free(done_bits);
            memset(done_bits_inline, 0, sizeof(done_bits_inline));
            done_bits = done_bits_inline;
            done_words = 16;
        }
    }
publish_done:;
    u64 cur = done_contiguous;
    os_unfair_lock_unlock(&done_lock);
    if (!completion_word) return;
    u64 seen = atomic_load(completion_word);
    while (seen < cur && !atomic_compare_exchange_weak(completion_word, &seen, cur)) {}
}

// Snapshot the contiguous completion counter under the lock used by callbacks.
static u64 completed_serial(void)
{
    os_unfair_lock_lock(&done_lock);
    u64 done = done_contiguous;
    os_unfair_lock_unlock(&done_lock);
    return done;
}

// Opt-in GPU stream profiler (`MACBOX_METAL_STATS=1`: counts/frame;
// `MACBOX_METAL_STATS=2`: counts/frame + Apple Silicon hardware GPU pass timestamps).
static _Atomic int metal_stats = -1;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc, render_pipelined, render_merged, color_folds;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_c_u1, ind_r_batches, ind_r_calls, ind_geometry, ind_mesh, fence_runs, icb_slots, icb_batches, mesh_calls, mesh_single;
    u64 barriers_c, barriers_c_imp, barriers_c_narrow, barriers_c_res, barriers_c_skip, barriers_r, sync_depth, clear_uav, res_commits;
    u64 res_commit_ns;
    u64 enc_cpu_ns;
    u64 enc_pre_ticks, enc_pass_ticks, enc_comp_ticks, enc_bar_ticks, enc_draw_ticks, enc_args_ticks, enc_other_ticks;
    u64 last_report_ns;
    u64 hud_samples, hud_dips10, hud_dips5;
    double hud_fps_sum, hud_min_fps;
};
static struct stream_stats gstats;
static _Atomic u64 gstats_gpu_gap_ns;
static _Atomic u64 gstats_gpu_gap_n02;
static _Atomic u64 gstats_gpu_gap_n2;
static _Atomic u64 gstats_gpu_gap_max_ns;
static double gstats_last_gpu_end;
static os_unfair_lock gstats_gap_lock = OS_UNFAIR_LOCK_INIT;

// Residency churn for the stats line: allocations added to and removed from
// the residency sets since the last report, by kind (wrap, other buffer,
// texture, heap); each add is memory the kernel wires before the GPU uses it.
static _Atomic u64 churn_n[2][4], churn_b[2][4];

// Used and allocated bytes of the private texture, render-target and buffer
// heap pools, for the stats line (defined with the pools).
static void heap_pool_usage(u64 used[3], u64 size[3]);

// Host time of the last commit of title work, under `submit_lock`.
static double last_commit_at;

// The GPU's idle time before a command buffer that ran from `gpu_start` to
// `gpu_end`, for the stats line; returns it in seconds (0 if none).
static double stats_note_gpu_span(double gpu_start, double gpu_end)
{
    double gap = 0.0;
    os_unfair_lock_lock(&gstats_gap_lock);
    if (gstats_last_gpu_end > 0.0 && gpu_start > gstats_last_gpu_end) {
        gap = gpu_start - gstats_last_gpu_end;
        if (gap < 1.0) {
            u64 gn = (u64)(gap * 1e9);
            atomic_fetch_add(&gstats_gpu_gap_ns, gn);
            if (gn > 200000ull) atomic_fetch_add(&gstats_gpu_gap_n02, 1);
            if (gn > 2000000ull) atomic_fetch_add(&gstats_gpu_gap_n2, 1);
            u64 prev_max = atomic_load(&gstats_gpu_gap_max_ns);
            while (gn > prev_max && !atomic_compare_exchange_weak(&gstats_gpu_gap_max_ns, &prev_max, gn)) {}
        }
    }
    if (gpu_end > gstats_last_gpu_end) gstats_last_gpu_end = gpu_end;
    os_unfair_lock_unlock(&gstats_gap_lock);
    return gap;
}

// `stats_note_gpu_span` for `done`. A gap past 100 ms is written at once with
// when `done` was committed: late after the commit before it, the CPU held the
// work back; late after its own commit, the GPU did. The driver's span
// (`kernelStartTime` to `kernelEndTime`, where residency is made) splits the
// latter: `driver` waited before the driver took the buffer, `in driver` is
// the driver's own time, `then` the wait for the GPU after it.
static void note_gpu_gap(id<MTLCommandBuffer> done, const char *what, u64 serial, double committed, double prev_committed)
{
    double gap = stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
    if (gap > 0.1 && gap < 1.0) {
        double ks = done.kernelStartTime, ke = done.kernelEndTime;
        int k = ks > 0.0 && ke >= ks;
        fprintf(stderr,
                "macbox_metal: GPU idle %.0f ms before %s %llu: committed %.0f ms after the commit before, "
                "started %.0f ms after its own commit (driver after %.0f ms, in driver %.1f ms, then %.0f ms), ran %.1f ms\n",
                gap * 1e3, what, serial, (committed - prev_committed) * 1e3, (done.GPUStartTime - committed) * 1e3,
                k ? (ks - committed) * 1e3 : -1.0, k ? (ke - ks) * 1e3 : -1.0, k ? (done.GPUStartTime - ke) * 1e3 : -1.0,
                (done.GPUEndTime - done.GPUStartTime) * 1e3);
    }
}

enum {
    GPROF_COMP_TITLE = 0,
    GPROF_COMP_CLAMP = 1,
    GPROF_COMP_MIX   = 2,
    GPROF_COMP_AUX   = 3,
    GPROF_REND_VTX   = 4,
    GPROF_REND_FRAG  = 5,
    GPROF_REND_DEPTH = 6,
    GPROF_REND_COLOR = 7,
    GPROF_BLIT_SDEPTH = 8,
    GPROF_BLIT_OTHER  = 9,
    // Disjoint classes of whole color encoders. These subdivide COLOR.
    GPROF_COLOR_INDIRECT = 10,
    GPROF_COLOR_MESH = 11,
    GPROF_COLOR_DIRECT = 12,
    GPROF_COLOR_OTHER = 13,
    GPROF_CB_WALL_NS  = 14,
    GPROF_MFX_WALL_NS = 15,
    GPROF_BUCKETS     = 16,
    GPROF_MAX_SAMPLES = 8192,
    GPROF_MAX_RECS    = 4096,
    GPROF_SLOTS       = 32,
    GPROF_CMETA_MAX   = 16384,
    GPROF_CHOT_MAX    = 1024,
    GPROF_RHOT_MAX    = 64,
};

enum { RPROF_DEPTH = 1, RPROF_INDIRECT = 2, RPROF_MESH = 4, RPROF_DIRECT = 8 };

struct gprof_rec {
    uint16_t kind;   // 0=compute, 1=render, 2=blit
    uint16_t flags;  // compute: 1=title 2=clamp 4=aux; render: RPROF_*; blit: 1=sdepth 2=other
    uint16_t s0, s1, s2, s3;
    uint16_t rw, rh;
    uint32_t disps;  // compute: total dispatches / indirect records in this encoder
    u64 cpipe;       // 0=none, ~0ull=multi-pipeline, else single pipeline handle
};

struct gprof_cmeta { u64 handle, hash; uint32_t dxil_len; uint16_t tx, ty, tz; };
struct gprof_chot  { u64 cpipe, ticks, encs, disps; };
struct gprof_rhot  { uint16_t w, h, depth_only; u64 ticks, encs; };
static os_unfair_lock gprof_hot_lock = OS_UNFAIR_LOCK_INIT;
static struct gprof_cmeta gprof_cmeta_tab[GPROF_CMETA_MAX];
static u64 gprof_cmeta_n;
static struct gprof_chot gprof_chot_tab[GPROF_CHOT_MAX];
static u64 gprof_chot_n;
static struct gprof_rhot gprof_rhot_tab[GPROF_RHOT_MAX];
static u64 gprof_rhot_n;
static _Atomic u64 gprof_dropped;

static void gprof_note_cpipe(u64 handle, const uint8_t *dxil, u64 len, u64 tx, u64 ty, u64 tz)
{
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= dxil[i]; h *= 1099511628211ull; }
    h ^= len * 1099511628211ull;
    struct gprof_cmeta rec = {
        .handle = handle, .hash = h, .dxil_len = (uint32_t)len,
        .tx = (uint16_t)tx, .ty = (uint16_t)ty, .tz = (uint16_t)tz,
    };
    os_unfair_lock_lock(&gprof_hot_lock);
    int updated = 0;
    for (u64 m = gprof_cmeta_n; m > 0; m--) {
        if (gprof_cmeta_tab[m - 1].handle == handle) {
            gprof_cmeta_tab[m - 1] = rec;
            updated = 1;
            break;
        }
    }
    if (!updated && gprof_cmeta_n < GPROF_CMETA_MAX) {
        gprof_cmeta_tab[gprof_cmeta_n++] = rec;
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
}

static _Atomic u64 gprof_accum[GPROF_BUCKETS];
static id<MTLCounterSet> gprof_ts_set;
static int gprof_ts_checked;
static __strong id<MTLCounterSampleBuffer> gprof_ring_sb[GPROF_SLOTS];
static u64 gprof_ring_cap[GPROF_SLOTS];
static _Atomic int gprof_ring_busy[GPROF_SLOTS];
static u64 gprof_cal_wall_ns;
static MTLTimestamp gprof_cal_gpu;

static int stats_enabled(void)
{
    int level = atomic_load_explicit(&metal_stats, memory_order_relaxed);
    if (level < 0) {
        const char *v = getenv("MACBOX_METAL_STATS");
        int configured = (v && v[0]) ? atoi(v) : 0;
        // A concurrent initializer must not undo a finished one-shot capture.
        if (atomic_compare_exchange_strong_explicit(
                &metal_stats, &level, configured, memory_order_relaxed, memory_order_relaxed))
            level = configured;
    }
    return level;
}

static int stats_capture_complete(const char *sample_once, double cb_ms, u64 frames)
{
    return sample_once && sample_once[0] && strcmp(sample_once, "0") != 0
        && cb_ms >= 35.0 && frames >= 15;
}

// Opt-in Metal encoder execution status (`MACBOX_METAL_ERROR_INFO`):
// - 0 (default): zero overhead, standard unretained/retained command buffers.
// - 1: sets MTLCommandBufferErrorOptionEncoderExecutionStatus, labels each
//   encoder and inserts debug signposts on compute pipeline switches and
//   internal helper compute dispatches, and logs MTLCommandBufferEncoderInfoErrorKey
//   on GPU failures.
// - 2: also splits compute encoders on title and internal helper compute pipeline
//   switches so a faulted encoder names the single pipeline/helper that faulted.
static int error_info_level(void)
{
    static _Atomic int lvl = -1;
    int v = atomic_load_explicit(&lvl, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("MACBOX_METAL_ERROR_INFO");
        v = (e && e[0]) ? atoi(e) : 0;
        if (v < 0) v = 0;
        atomic_store_explicit(&lvl, v, memory_order_relaxed);
    }
    return v;
}

static id<MTLCommandBuffer> new_command_buffer(id<MTLCommandQueue> q, int retained, NSString *label)
{
    if (!error_info_level()) {
        return retained ? [q commandBuffer] : [q commandBufferWithUnretainedReferences];
    }
    MTLCommandBufferDescriptor *d = [MTLCommandBufferDescriptor new];
    d.retainedReferences = retained ? YES : NO;
    d.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    id<MTLCommandBuffer> cb = [q commandBufferWithDescriptor:d];
    if (cb && label) cb.label = label;
    return cb;
}

static void log_one_encoder_info(id<MTLCommandBufferEncoderInfo> info, NSUInteger i, NSUInteger total)
{
    static const char *const state_names[] = { "unknown", "completed", "affected", "pending", "faulted" };
    MTLCommandEncoderErrorState st = info.errorState;
    const char *sn = ((NSUInteger)st < 5) ? state_names[st] : "?";
    NSString *lbl = info.label.length ? info.label : @"(unlabeled)";
    NSArray<NSString *> *sp = info.debugSignposts;
    if (sp.count > 0) {
        const NSUInteger max_sp = 24;
        NSUInteger start = sp.count > max_sp ? (sp.count - max_sp) : 0;
        NSString *joined = [[sp subarrayWithRange:NSMakeRange(start, sp.count - start)] componentsJoinedByString:@", "];
        fprintf(stderr, "macbox_metal:   encoder[%lu/%lu] state=%s label=\"%s\" signposts(%lu)=[%s%s]\n",
                (unsigned long)i, (unsigned long)total, sn, lbl.UTF8String, (unsigned long)sp.count,
                start > 0 ? "..., " : "", joined.UTF8String);
    } else {
        fprintf(stderr, "macbox_metal:   encoder[%lu/%lu] state=%s label=\"%s\"\n",
                (unsigned long)i, (unsigned long)total, sn, lbl.UTF8String);
    }
}

static void log_encoder_infos(NSError *e)
{
    if (!e || !error_info_level()) return;
    NSArray<id<MTLCommandBufferEncoderInfo>> *infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    if (!infos || infos.count == 0) return;
    NSUInteger total = infos.count, shown = 0, faulted = 0;
    // Print every faulted encoder first so capping non-faulted encoders never hides it.
    for (NSUInteger i = 0; i < total; i++) {
        if (infos[i].errorState == MTLCommandEncoderErrorStateFaulted) {
            log_one_encoder_info(infos[i], i, total);
            faulted++;
            shown++;
        }
    }
    for (NSUInteger i = 0; i < total; i++) {
        MTLCommandEncoderErrorState st = infos[i].errorState;
        if (st == MTLCommandEncoderErrorStateFaulted) continue;
        if (st == MTLCommandEncoderErrorStateCompleted && (faulted > 0 || i + 1 < total)) continue;
        if (shown >= 16) {
            fprintf(stderr, "macbox_metal:   ... (additional non-faulted encoders omitted; total=%lu)\n",
                    (unsigned long)total);
            break;
        }
        log_one_encoder_info(infos[i], i, total);
        shown++;
    }
}

static id<MTLCounterSampleBuffer> gprof_acquire_sb(int *out_slot, u64 *out_cap)
{
    *out_slot = -1;
    if (out_cap) *out_cap = 0;
    if (!device) return nil;
    if (!gprof_ts_checked) {
        gprof_ts_checked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    gprof_ts_set = cs;
                    break;
                }
            }
        }
        if (gprof_ts_set) {
            MTLTimestamp c0 = 0, g0 = 0;
            [device sampleTimestamps:&c0 gpuTimestamp:&g0];
            gprof_cal_wall_ns = now_ns();
            gprof_cal_gpu = g0;
        }
    }
    if (!gprof_ts_set) return nil;
    for (int i = 0; i < GPROF_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&gprof_ring_busy[i], &expected, 1)) {
            if (!gprof_ring_sb[i]) {
                u64 cap = GPROF_MAX_SAMPLES;
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = gprof_ts_set;
                d.sampleCount = cap;
                d.storageMode = MTLStorageModeShared;
                NSError *err = nil;
                gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                if (!gprof_ring_sb[i] && cap > 4096) {
                    cap = 4096;
                    d.sampleCount = cap;
                    err = nil;
                    gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                }
                if (!gprof_ring_sb[i]) {
                    atomic_store(&gprof_ring_busy[i], 0);
                    return nil;
                }
                gprof_ring_cap[i] = cap;
            }
            *out_slot = i;
            if (out_cap) *out_cap = gprof_ring_cap[i];
            return gprof_ring_sb[i];
        }
    }
    return nil;
}

static void tex_heap_used_bytes(u64 *th_out, u64 *rh_out);

static void stats_maybe_report_locked(void)
{
    int st = stats_enabled();
    if (!st) return;
    gstats.frames++;
    u64 now = now_ns();
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    double f = (double)gstats.frames;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = (residency ? residency.allocationCount : 0)
        + (residency_wraps ? residency_wraps.allocationCount : 0)
        + (residency_recent ? residency_recent.allocationCount : 0);
    u64 res_bytes = (residency ? residency.allocatedSize : 0)
        + (residency_wraps ? residency_wraps.allocatedSize : 0)
        + (residency_recent ? residency_recent.allocatedSize : 0);
    os_unfair_lock_unlock(&residency_lock);
    u64 gap_ns = atomic_exchange(&gstats_gpu_gap_ns, 0);
    u64 gap_n02 = atomic_exchange(&gstats_gpu_gap_n02, 0);
    u64 gap_n2 = atomic_exchange(&gstats_gpu_gap_n2, 0);
    u64 gap_max = atomic_exchange(&gstats_gpu_gap_max_ns, 0);
    u64 th_used = 0, rh_used = 0;
    tex_heap_used_bytes(&th_used, &rh_used);
    double hud_min = gstats.hud_samples ? gstats.hud_min_fps : -1.0;
    double hud_avg = gstats.hud_samples ? (gstats.hud_fps_sum / (double)gstats.hud_samples) : -1.0;
    fprintf(stderr,
            "macbox_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f/u1=%.1f r=%.1f/%.1f) igeom=%.1f imesh=%.1f "
            "bar(c=%.1f+%.1f/n=%.1f/r=%.1f/s=%.1f r=%.1f) sdepth=%.1f clruav=%.1f rpipe=%.1f rmerge=%.1f cfold=%.1f fence_runs=%.1f mesh_icb=%.1f/%.1f mesh_calls=%.1f/single=%.1f res_commit=%.2f(%.2fms) "
            "enc_cpu=%.2fms gpu_gap=%.2fms(>.2:%.1f >2:%.1f max:%.2fms) "
            "hud(min=%.1f avg=%.1f <10=%llu <5=%llu) "
            "tlab=%.0fKiB res=%llu(%.2fGiB w=%llu/%.2fG th=%llu/%.2fG(u=%.2fG) rh=%llu/%.2fG(u=%.2fG) bh=%llu/%.2fG st=%llu/%.2fG sb=%llu/%.2fG) "
            "dev=%.2fGiB arch=%llu/%llu shards(l=%llu w=%llu) arch_fail(add=%llu save=%llu mv=%llu drop=%llu)\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f, gstats.ind_c_u1 / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f, gstats.ind_geometry / f, gstats.ind_mesh / f,
            gstats.barriers_c / f, gstats.barriers_c_imp / f, gstats.barriers_c_narrow / f, gstats.barriers_c_res / f, gstats.barriers_c_skip / f, gstats.barriers_r / f,
            gstats.sync_depth / f, gstats.clear_uav / f, gstats.render_pipelined / f, gstats.render_merged / f, gstats.color_folds / f, gstats.fence_runs / f,
            gstats.icb_batches / f, gstats.icb_slots / f, gstats.mesh_calls / f, gstats.mesh_single / f,
            gstats.res_commits / f, (gstats.res_commit_ns * 1e-6) / f,
            (gstats.enc_cpu_ns * 1e-6) / f, (gap_ns * 1e-6) / f,
            gap_n02 / f, gap_n2 / f, gap_max * 1e-6,
            hud_min, hud_avg, gstats.hud_dips10, gstats.hud_dips5,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            atomic_load(&res_wrap_cnt), atomic_load(&res_wrap_bytes) / 1073741824.0,
            atomic_load(&res_th_cnt), atomic_load(&res_th_bytes) / 1073741824.0, th_used / 1073741824.0,
            atomic_load(&res_rh_cnt), atomic_load(&res_rh_bytes) / 1073741824.0, rh_used / 1073741824.0,
            atomic_load(&res_bh_cnt), atomic_load(&res_bh_bytes) / 1073741824.0,
            atomic_load(&res_stex_cnt), atomic_load(&res_stex_bytes) / 1073741824.0,
            atomic_load(&res_sbuf_cnt), atomic_load(&res_sbuf_bytes) / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses),
            atomic_load(&archive_shards_loaded), atomic_load(&archive_shards_written),
            atomic_load(&archive_add_failures), atomic_load(&archive_save_failures), atomic_load(&archive_rename_failures),
            atomic_load(&archive_dropped));
    {
        u64 n[2][4], b[2][4];
        for (int r = 0; r < 2; r++)
            for (int k = 0; k < 4; k++) {
                n[r][k] = atomic_exchange(&churn_n[r][k], 0);
                b[r][k] = atomic_exchange(&churn_b[r][k], 0);
            }
        const double m = 1.0 / 1048576.0;
        u64 hu[3], hs[3];
        heap_pool_usage(hu, hs);
        fprintf(stderr,
                "macbox_metal: residency churn (%.1fs): added wrap=%llu/%.0fM buf=%llu/%.0fM tex=%llu/%.0fM heap=%llu/%.0fM; "
                "removed wrap=%llu/%.0fM buf=%llu/%.0fM tex=%llu/%.0fM heap=%llu/%.0fM; "
                "heaps used tex=%.0f/%.0fM rt=%.0f/%.0fM buf=%.0f/%.0fM\n",
                dt_ns * 1e-9, n[0][0], b[0][0] * m, n[0][1], b[0][1] * m, n[0][2], b[0][2] * m, n[0][3], b[0][3] * m,
                n[1][0], b[1][0] * m, n[1][1], b[1][1] * m, n[1][2], b[1][2] * m, n[1][3], b[1][3] * m,
                hu[0] * m, hs[0] * m, hu[1] * m, hs[1] * m, hu[2] * m, hs[2] * m);
    }
    if (st >= 2) {
        static mach_timebase_info_data_t tb;
        if (!tb.denom) mach_timebase_info(&tb);
        double tk_ms = ((double)tb.numer / (double)tb.denom) * 1e-6 / f;
        fprintf(stderr,
                "macbox_metal: enc_cpu_split/frame (n=%llu): total=%.2fms pre=%.2fms pass=%.2fms comp=%.2fms bar=%.2fms draw=%.2fms args=%.2fms other=%.2fms\n",
                gstats.frames, (gstats.enc_cpu_ns * 1e-6) / f,
                gstats.enc_pre_ticks * tk_ms, gstats.enc_pass_ticks * tk_ms,
                gstats.enc_comp_ticks * tk_ms, gstats.enc_bar_ticks * tk_ms,
                gstats.enc_draw_ticks * tk_ms, gstats.enc_args_ticks * tk_ms,
                gstats.enc_other_ticks * tk_ms);
    }
    if (st >= 2 && gprof_ts_set && device) {
        MTLTimestamp c1 = 0, g1 = 0;
        [device sampleTimestamps:&c1 gpuTimestamp:&g1];
        u64 w1 = now_ns();
        u64 raw[GPROF_BUCKETS];
        for (int b = 0; b < GPROF_BUCKETS; b++) raw[b] = atomic_exchange(&gprof_accum[b], 0);
        u64 dropped = atomic_exchange(&gprof_dropped, 0);
        if (w1 > gprof_cal_wall_ns && g1 > gprof_cal_gpu) {
            double to_ms = ((double)(w1 - gprof_cal_wall_ns) / (double)(g1 - gprof_cal_gpu)) * 1e-6 / f;
            double cb_ms = (double)raw[GPROF_CB_WALL_NS] * 1e-6 / f;
            double mfx_ms = (double)raw[GPROF_MFX_WALL_NS] * 1e-6 / f;
            double ct = raw[GPROF_COMP_TITLE] * to_ms;
            double cc = raw[GPROF_COMP_CLAMP] * to_ms;
            double cm = raw[GPROF_COMP_MIX] * to_ms;
            double ca = raw[GPROF_COMP_AUX] * to_ms;
            double rv = raw[GPROF_REND_VTX] * to_ms;
            double rf = raw[GPROF_REND_FRAG] * to_ms;
            double rd = raw[GPROF_REND_DEPTH] * to_ms;
            double rc = raw[GPROF_REND_COLOR] * to_ms;
            double bs = raw[GPROF_BLIT_SDEPTH] * to_ms;
            double bo = raw[GPROF_BLIT_OTHER] * to_ms;
            double enc_sum = ct + cc + cm + ca + rd + rc + bs + bo;
            fprintf(stderr,
                    "macbox_metal: gpu_ms/frame (n=%llu): cb=%.2f mfx=%.2f | comp(title=%.2f clamp=%.2f mix=%.2f aux=%.2f) "
                    "| rend(vtx=%.2f frag=%.2f depth=%.2f color=%.2f) | blit(sdepth=%.2f other=%.2f) | enc_sum=%.2f%s\n",
                    gstats.frames, cb_ms, mfx_ms, ct, cc, cm, ca, rv, rf, rd, rc, bs, bo, enc_sum,
                    dropped ? " [SAMPLES_CAPPED]" : "");
            fprintf(stderr, "macbox_metal: color_ms/frame (encoder classes): indirect=%.2f mesh=%.2f direct=%.2f other=%.2f\n",
                    raw[GPROF_COLOR_INDIRECT] * to_ms, raw[GPROF_COLOR_MESH] * to_ms,
                    raw[GPROF_COLOR_DIRECT] * to_ms, raw[GPROF_COLOR_OTHER] * to_ms);
            static struct gprof_chot csnap[GPROF_CHOT_MAX];
            static struct gprof_rhot rsnap[GPROF_RHOT_MAX];
            u64 cn = 0, rn = 0;
            os_unfair_lock_lock(&gprof_hot_lock);
            cn = gprof_chot_n;
            if (cn > GPROF_CHOT_MAX) cn = GPROF_CHOT_MAX;
            memcpy(csnap, gprof_chot_tab, cn * sizeof(csnap[0]));
            gprof_chot_n = 0;
            rn = gprof_rhot_n;
            if (rn > GPROF_RHOT_MAX) rn = GPROF_RHOT_MAX;
            memcpy(rsnap, gprof_rhot_tab, rn * sizeof(rsnap[0]));
            gprof_rhot_n = 0;
            os_unfair_lock_unlock(&gprof_hot_lock);
            u64 top_c = (st >= 3) ? 24 : 6;
            u64 top_r = (st >= 3) ? 8 : 5;
            double c_total_ms = 0.0;
            for (u64 i = 0; i < cn; i++) c_total_ms += csnap[i].ticks * to_ms;
            // Selection-sort top compute & top render buckets.
            for (u64 i = 0; i < cn && i < top_c; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < cn; j++) if (csnap[j].ticks > csnap[best].ticks) best = j;
                if (best != i) { struct gprof_chot tmp = csnap[i]; csnap[i] = csnap[best]; csnap[best] = tmp; }
            }
            for (u64 i = 0; i < rn && i < top_r; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < rn; j++) if (rsnap[j].ticks > rsnap[best].ticks) best = j;
                if (best != i) { struct gprof_rhot tmp = rsnap[i]; rsnap[i] = rsnap[best]; rsnap[best] = tmp; }
            }
            fprintf(stderr, "macbox_metal: gpu_hot/frame (uniq_c=%llu sum_c=%.2fms drop=%llu): comp=[", cn, c_total_ms, dropped);
            for (u64 i = 0; i < cn && i < top_c; i++) {
                if (i) fprintf(stderr, " ");
                if (csnap[i].cpipe == ~0ull) {
                    fprintf(stderr, "multi:%.2fms(%.1fe/%.1fd)", csnap[i].ticks * to_ms, csnap[i].encs / f, csnap[i].disps / f);
                } else {
                    u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
                    os_unfair_lock_lock(&gprof_hot_lock);
                    for (u64 m = 0; m < gprof_cmeta_n; m++) {
                        if (gprof_cmeta_tab[m].handle == csnap[i].cpipe) {
                            h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
                            tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
                            break;
                        }
                    }
                    os_unfair_lock_unlock(&gprof_hot_lock);
                    fprintf(stderr, "%08llx(%ux%ux%u,%uB):%.2fms(%.1fe/%.1fd)",
                            h & 0xffffffffull, tx, ty, tz, dl, csnap[i].ticks * to_ms, csnap[i].encs / f, csnap[i].disps / f);
                }
            }
            fprintf(stderr, "] rend=[");
            for (u64 i = 0; i < rn && i < top_r; i++) {
                if (i) fprintf(stderr, " ");
                fprintf(stderr, "%ux%u%c:%.2fms(%.1f)",
                        rsnap[i].w, rsnap[i].h, rsnap[i].depth_only ? 'd' : 'c',
                        rsnap[i].ticks * to_ms, rsnap[i].encs / f);
            }
            fprintf(stderr, "]\n");
            // Stop only after writing a complete hardware timing report.
            if (stats_capture_complete(getenv("MACBOX_METAL_SAMPLE_ONCE"), cb_ms, gstats.frames)) {
                atomic_store_explicit(&metal_stats, 0, memory_order_relaxed);
                fprintf(stderr, "macbox_metal: MACBOX_METAL_SAMPLE_ONCE captured window (cb=%.2fms n=%llu); disabling bridge profiler\n",
                        cb_ms, gstats.frames);
            }
        }
        gprof_cal_wall_ns = w1;
        gprof_cal_gpu = g1;
    }
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

static u64 host_mem_bytes, host_wire_limit_bytes;
static _Atomic u64 wrap_refused_total;
static _Atomic u64 mlock_locked_bytes;
static _Atomic u64 mlock_capped_total;
static id<NSObject> app_nap_activity;

// Scoped per-process App Nap suppression (never touches global NSAppSleepDisabled).
// Default ON once a presentation window attaches (disable with MACBOX_NO_APPNAP=0);
// also activates in init() when MACBOX_NO_APPNAP=1 is set explicitly.
static void app_nap_suppress(int from_init)
{
    const char *e = getenv("MACBOX_NO_APPNAP");
    if (e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0))
        return;
    if (from_init && (!e || !e[0])) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
        app_nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                          reason:@"MacBox Metal GPU rendering"];
        if (app_nap_activity) {
            fprintf(stderr, "macbox_metal: App Nap suppressed for this process "
                    "(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)\n");
        }
    });
}

static void os_health_init(void)
{
    size_t sz = sizeof(host_mem_bytes);
    if (sysctlbyname("hw.memsize", &host_mem_bytes, &sz, NULL, 0) != 0) host_mem_bytes = 0;
    sz = sizeof(host_wire_limit_bytes);
    if (sysctlbyname("vm.global_user_wire_limit", &host_wire_limit_bytes, &sz, NULL, 0) != 0) host_wire_limit_bytes = 0;

    u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
    if (ws > 0 && host_wire_limit_bytes > 0 && host_wire_limit_bytes < ws) {
        fprintf(stderr,
                "macbox_metal: WARNING: vm.global_user_wire_limit is %.1f GiB "
                "(RAM %.1f GiB, Metal working set %.1f GiB) — GPU evictions "
                "may cause submission stalls\n",
                host_wire_limit_bytes / 1073741824.0,
                host_mem_bytes / 1073741824.0,
                ws / 1073741824.0);
    }
    app_nap_suppress(1);
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = (residency ? residency.allocatedSize : 0)
        + (residency_wraps ? residency_wraps.allocatedSize : 0)
        + (residency_recent ? residency_recent.allocatedSize : 0);
    u64 count = (residency ? residency.allocationCount : 0)
        + (residency_wraps ? residency_wraps.allocationCount : 0)
        + (residency_recent ? residency_recent.allocationCount : 0);
    os_unfair_lock_unlock(&residency_lock);
    u64 refused = atomic_load(&wrap_refused_total);
    u64 locked = atomic_load(&mlock_locked_bytes);
    fprintf(stderr,
            "macbox_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set"
            " (wire_limit %.1f GiB); residency set %.1f GiB in %llu allocations; mlock %.1f GiB; refused_wraps=%llu\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            host_wire_limit_bytes / 1073741824.0, resident / 1073741824.0, count,
            locked / 1073741824.0, refused);
}

static void note_churn(id<MTLAllocation> allocation, int removed)
{
    if (!allocation || !stats_enabled()) return;
    int kind;
    if ([allocation conformsToProtocol:@protocol(MTLHeap)]) kind = 3;
    else if ([allocation conformsToProtocol:@protocol(MTLTexture)]) kind = 2;
    else kind = [(id<MTLBuffer>)allocation label] == WRAP_LABEL ? 0 : 1;
    atomic_fetch_add(&churn_n[removed][kind], 1);
    atomic_fetch_add(&churn_b[removed][kind], (u64)allocation.allocatedSize);
}

static void make_resident(id<MTLAllocation> allocation)
{
    if (gpu_dead()) return;
    note_churn(allocation, 0);
    os_unfair_lock_lock(&residency_lock);
    if (residency_recent && residency && residency.allocationCount >= 64) {
        [residency_recent addAllocation:allocation];
        residency_recent_added = 1;
    } else {
        [residency addAllocation:allocation];
        residency_added = 1;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void make_resident_rt(id<MTLAllocation> allocation)
{
    if (gpu_dead()) return;
    note_churn(allocation, 0);
    os_unfair_lock_lock(&residency_lock);
    if (residency_rt) {
        [residency_rt addAllocation:allocation];
        residency_rt_added = 1;
    } else if (residency_recent) {
        [residency_recent addAllocation:allocation];
        residency_recent_added = 1;
    } else if (residency) {
        [residency addAllocation:allocation];
        residency_added = 1;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void commit_residency_rt(void)
{
    if (gpu_dead()) return;
    os_unfair_lock_lock(&residency_lock);
    if (residency_rt && (residency_rt_added || residency_rt_removed >= 64)) {
        [residency_rt commit];
        if (residency_detach) [residency_rt requestResidency];
        residency_rt_added = 0;
        residency_rt_removed = 0;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void unmake_resident(id<MTLAllocation> allocation)
{
    if (gpu_dead()) return;
    note_churn(allocation, 1);
    os_unfair_lock_lock(&residency_lock);
    if (residency_rt && [residency_rt containsAllocation:allocation]) {
        [residency_rt removeAllocation:allocation];
        residency_rt_removed++;
    } else if (residency_recent && [residency_recent containsAllocation:allocation]) {
        [residency_recent removeAllocation:allocation];
        residency_recent_removed++;
    } else if (residency_wraps && [residency_wraps containsAllocation:allocation]) {
        [residency_wraps removeAllocation:allocation];
        residency_wraps_removed++;
    } else if (residency && [residency containsAllocation:allocation]) {
        [residency removeAllocation:allocation];
        residency_removed++;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void make_resident_wrap(id<MTLAllocation> allocation)
{
    if (gpu_dead()) return;
    note_churn(allocation, 0);
    os_unfair_lock_lock(&residency_lock);
    [residency_recent addAllocation:allocation];
    residency_recent_added = 1;
    os_unfair_lock_unlock(&residency_lock);
}

static void unmake_resident_wrap(id<MTLAllocation> allocation)
{
    if (gpu_dead()) return;
    note_churn(allocation, 1);
    os_unfair_lock_lock(&residency_lock);
    if (residency_recent && [residency_recent containsAllocation:allocation]) {
        [residency_recent removeAllocation:allocation];
        residency_recent_removed++;
    } else if (residency_wraps && [residency_wraps containsAllocation:allocation]) {
        [residency_wraps removeAllocation:allocation];
        residency_wraps_removed++;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void commit_residency_added(int measure, u64 *cnt_out, u64 *ns_out, u64 *r_ns, u64 *rw_ns, u64 *rr_ns)
{
    if (gpu_dead()) return;
    os_unfair_lock_lock(&residency_lock);
    int req_r = 0, req_rw = 0, req_rr = 0;
    if (residency_added || residency_wraps_added || residency_recent_added) {
        u64 n = 0;
        if (residency_added) {
            u64 t0 = measure ? now_ns() : 0;
            [residency commit];
            if (residency_detach) { [residency requestResidency]; req_r = 1; }
            if (measure) {
                u64 dt = now_ns() - t0;
                if (ns_out) *ns_out += dt;
                if (r_ns) *r_ns += dt;
            }
            residency_added = 0;
            residency_removed = 0;
            n++;
        }
        if (residency_wraps_added) {
            u64 t0 = measure ? now_ns() : 0;
            [residency_wraps commit];
            if (residency_detach) { [residency_wraps requestResidency]; req_rw = 1; }
            if (measure) {
                u64 dt = now_ns() - t0;
                if (ns_out) *ns_out += dt;
                if (rw_ns) *rw_ns += dt;
            }
            residency_wraps_added = 0;
            residency_wraps_removed = 0;
            n++;
        }
        if (residency_recent_added) {
            u64 t0 = measure ? now_ns() : 0;
            [residency_recent commit];
            if (residency_detach) { [residency_recent requestResidency]; req_rr = 1; }
            if (measure) {
                u64 dt = now_ns() - t0;
                if (ns_out) *ns_out += dt;
                if (rr_ns) *rr_ns += dt;
            }
            residency_recent_added = 0;
            residency_recent_removed = 0;
            n++;
        }
        if (measure && cnt_out) *cnt_out += n;
    }
    // New or released BLAS/TLAS: commit residency_rt before work runs so fresh
    // BLASes (even when TLAS is skipped) stay resident and freed ones leave.
    int req_rt = 0;
    if (residency_rt && (residency_rt_added || residency_rt_removed >= 16)) {
        [residency_rt commit];
        if (residency_detach) { [residency_rt requestResidency]; req_rt = 1; }
        residency_rt_added = 0;
        residency_rt_removed = 0;
    }
    // Detached residency sets (`requestResidency` without queue attachment) can
    // lapse after ~2 s without a refresh. Enforce the `residency_keep_ns`
    // keepalive on submissions as well as on present so headless workloads and
    // >2 s CPU stalls stay resident even when eager commits cleared `*_added`.
    if (residency_detach && residency_keep_ns > 0) {
        u64 now = now_ns();
        if (now - residency_last_keep_ns >= residency_keep_ns) {
            residency_last_keep_ns = now;
            if (residency && !req_r) [residency requestResidency];
            if (residency_wraps && !req_rw) [residency_wraps requestResidency];
            if (residency_recent && !req_rr) [residency_recent requestResidency];
            if (residency_rt && !req_rt) [residency_rt requestResidency];
        }
    }
    os_unfair_lock_unlock(&residency_lock);
}

static int eager_residency_commit_on(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("MACBOX_METAL_EAGER_RESIDENCY_COMMIT");
        cached = !(v && strcmp(v, "0") == 0);
    }
    return cached;
}

static void commit_residency_recent_now(void)
{
    if (gpu_dead() || !eager_residency_commit_on()) return;
    os_unfair_lock_lock(&residency_lock);
    if (residency_recent_added && residency_recent) {
        [residency_recent commit];
        if (residency_detach) [residency_recent requestResidency];
        residency_recent_added = 0;
        residency_recent_removed = 0;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void commit_residency_added_now(void)
{
    if (gpu_dead() || !eager_residency_commit_on()) return;
    os_unfair_lock_lock(&residency_lock);
    if (residency_recent_added && residency_recent) {
        [residency_recent commit];
        if (residency_detach) [residency_recent requestResidency];
        residency_recent_added = 0;
        residency_recent_removed = 0;
    }
    if (residency_added && residency) {
        [residency commit];
        if (residency_detach) [residency requestResidency];
        residency_added = 0;
        residency_removed = 0;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static void prune_empty_tex_heaps(void);
static int metal_over_budget(void);

static void maintain_residency_on_present(u64 frame)
{
    if (gpu_dead()) return;
    // Over the budget, removals are committed every frame: a residency set
    // keeps what it lost allocated until it commits.
    int pressed = metal_over_budget();
    os_unfair_lock_lock(&residency_lock);
    u64 r0 = stats_enabled() ? now_ns() : 0;
    u64 n = 0;
    if (residency_removed >= 32 || (residency_removed > 0 && ((frame & 255) == 0 || pressed))) {
        [residency commit];
        if (residency_detach) [residency requestResidency];
        residency_added = 0;
        residency_removed = 0;
        n++;
    }
    if (residency_recent && residency_recent.allocationCount >= 128 && (frame & 63) == 0) {
        NSArray<id<MTLAllocation>> *all = residency_recent.allAllocations;
        if (all.count > 0) {
            for (id<MTLAllocation> al in all) [residency_wraps addAllocation:al];
            [residency_wraps commit];
            if (residency_detach) [residency_wraps requestResidency];
            residency_wraps_added = 0;
            residency_wraps_removed = 0;
            for (id<MTLAllocation> al in all) [residency_recent removeAllocation:al];
            [residency_recent commit];
            if (residency_detach) [residency_recent requestResidency];
            residency_recent_added = 0;
            residency_recent_removed = 0;
            n += 2;
        }
    } else if (residency_recent_removed >= 64 || (residency_recent_removed > 0 && ((frame & 63) == 0 || residency_flush_removals || pressed))) {
        [residency_recent commit];
        if (residency_detach) [residency_recent requestResidency];
        residency_recent_added = 0;
        residency_recent_removed = 0;
        n++;
    }
    if (residency_wraps_removed >= 128 || (residency_wraps_removed > 0 && ((frame & 255) == 0 || residency_flush_removals || pressed))) {
        [residency_wraps commit];
        if (residency_detach) [residency_wraps requestResidency];
        residency_wraps_added = 0;
        residency_wraps_removed = 0;
        n++;
    }
    // Released BLAS/TLAS: the queues hold `residency_rt`, so commit removals
    // here too rather than only at the next fresh TLAS build.
    if (residency_rt && (residency_rt_removed >= 16 || (residency_rt_removed > 0 && ((frame & 63) == 0 || residency_flush_removals || pressed)))) {
        [residency_rt commit];
        if (residency_detach) [residency_rt requestResidency];
        residency_rt_added = 0;
        residency_rt_removed = 0;
        n++;
    }
    residency_flush_removals = 0;
    if (residency_detach && residency_keep_ns > 0) {
        u64 now = now_ns();
        if (now - residency_last_keep_ns >= residency_keep_ns) {
            residency_last_keep_ns = now;
            if (residency) [residency requestResidency];
            if (residency_wraps) [residency_wraps requestResidency];
            if (residency_recent) [residency_recent requestResidency];
            if (residency_rt) [residency_rt requestResidency];
        }
    }
    if (n > 0 && stats_enabled()) {
        gstats.res_commits += n;
        gstats.res_commit_ns += now_ns() - r0;
    }
    os_unfair_lock_unlock(&residency_lock);
    if ((frame & 63) == 0) {
        prune_empty_tex_heaps();
    }
}

// Queue-attached 3-tier MTLResidencySet default (avoids per-CB attachment
// overhead now that dynamic wraps commit into the small `residency_recent`
// tier; set MACBOX_METAL_PER_CB_RESIDENCY=1 to restore per-CB mode).
static int per_cb_residency = 0;
static inline void attach_residency(id<MTLCommandBuffer> cb)
{
    if (per_cb_residency && cb && !gpu_dead()
        && !atomic_load_explicit(&residency_ended, memory_order_acquire)) {
        if (residency) [cb useResidencySet:residency];
        if (residency_wraps) [cb useResidencySet:residency_wraps];
        if (residency_recent) [cb useResidencySet:residency_recent];
    }
}

static void mfx_fg_init(void);

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, test_hooks, host_flags; char cache[1024]; char name[64]; char err[128]; u64 archive_write; u64 gpu_family; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        // Test switches (only set by test builds):
        //   bit 0: fail the next shard save once (rescue/replay test)
        //   bit 1: force MACBOX_METAL_MTL4_COMPILER=0
        //   bit 2: force MACBOX_METAL_MTL4_COMPILER=1
        //   bit 3: unset MACBOX_METAL_MTL4_COMPILER / MACBOX_METAL4_CMD / prewarm overrides
        //   bit 4: point MACBOX_MSC_LIB at a nonexistent path (prove IR fallback hit)
        archive_fail_next_save = (a->test_hooks & 1) != 0;
        if (a->test_hooks & 8) {
            unsetenv("MACBOX_METAL_MTL4_COMPILER");
            unsetenv("MACBOX_METAL4_CMD");
            unsetenv("MACBOX_PREBUILD");
            unsetenv("MACBOX_PREWARM_ALL");
        }
        if (a->test_hooks & 2) setenv("MACBOX_METAL_MTL4_COMPILER", "0", 1);
        if (a->test_hooks & 4) setenv("MACBOX_METAL_MTL4_COMPILER", "1", 1);
        if (a->test_hooks & 16) setenv("MACBOX_MSC_LIB", "/nonexistent-msc-proof", 1);
        if (!device) {
            if (error_info_level() >= 2)
                fprintf(stderr, "macbox_metal: warning: MACBOX_METAL_ERROR_INFO >= 2 splits compute encoders and can significantly reduce performance; disable it for benchmarks\n");
            device = MTLCreateSystemDefaultDevice();
            install_signal_teardown_once();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            queue_order_event = [device newSharedEvent];
            const char *so = getenv("MACBOX_METAL_SHARED_ORDER");
            if (!(so && so[0] == '1')) {
                queue_order_fast = [device newEvent];
                order_recovery_queue = [device newCommandQueue];
                if (!order_recovery_queue) queue_order_fast = nil;
            }
            const char *ac = getenv("MACBOX_METAL_ASYNC_COMPUTE");
            async_compute_on = (ac && strcmp(ac, "1") == 0);
            if (async_compute_on) {
                compute_queue = [device newCommandQueueWithMaxCommandBufferCount:128];
                compute_event = [device newSharedEvent];
                compute_order_event = [device newSharedEvent];
                if (queue_order_fast && order_recovery_queue) {
                    compute_order_fast = [device newEvent];
                }
                compute_fence = [device newFence];
            }
            fence = [device newFence];
            rfence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"macbox";
            rd.initialCapacity = 512;
            NSError *e = nil;
            const char *pcbr = getenv("MACBOX_METAL_PER_CB_RESIDENCY");
            if (pcbr && pcbr[0] == '1' && pcbr[1] == '\0') per_cb_residency = 1;
            // Detached residency (`MACBOX_METAL_RESIDENCY_DETACH=1`, normally on):
            // keep sets resident via `requestResidency` instead of attaching to `queue`,
            // avoiding macOS IOGPU's `wired + set_size` double-count unwire/rewire stalls
            // once the working set crosses half the wired limit. With GPU
            // validation, detached sets can leave indirect resources unrecognized;
            // default to queue attachment while respecting an explicit override.
            const char *rdet = getenv("MACBOX_METAL_RESIDENCY_DETACH");
            const char *validation = getenv("MTL_SHADER_VALIDATION");
            int gpu_validation = validation && strcmp(validation, "1") == 0;
            residency_detach = (!per_cb_residency)
                && (rdet ? strcmp(rdet, "0") != 0 : !gpu_validation);
            if (!rdet && gpu_validation && !per_cb_residency)
                fprintf(stderr, "macbox_metal: attaching residency sets to the queue for GPU validation\n");
            const char *rkeep = getenv("MACBOX_METAL_RESIDENCY_KEEP");
            if (rkeep && rkeep[0]) {
                long ms = strtol(rkeep, NULL, 10);
                residency_keep_ns = ms > 0 ? (u64)ms * 1000000ull : 0;
            }
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            MTLResidencySetDescriptor *rdw = [MTLResidencySetDescriptor new];
            rdw.label = @"macbox_wraps";
            rdw.initialCapacity = 2048;
            residency_wraps = [device newResidencySetWithDescriptor:rdw error:&e];
            MTLResidencySetDescriptor *rdr = [MTLResidencySetDescriptor new];
            rdr.label = @"macbox_recent";
            rdr.initialCapacity = 256;
            residency_recent = [device newResidencySetWithDescriptor:rdr error:&e];
            MTLResidencySetDescriptor *rdrt = [MTLResidencySetDescriptor new];
            rdrt.label = @"macbox_rt";
            rdrt.initialCapacity = 2048;
            residency_rt = [device newResidencySetWithDescriptor:rdrt error:&e];
            if (residency && residency_wraps && residency_recent) {
                [residency requestResidency];
                [residency_wraps requestResidency];
                [residency_recent requestResidency];
                if (residency_rt) [residency_rt requestResidency];
                residency_last_keep_ns = now_ns();
                if (!per_cb_residency && !residency_detach) {
                    [queue addResidencySet:residency];
                    [queue addResidencySet:residency_wraps];
                    [queue addResidencySet:residency_recent];
                    if (compute_queue) {
                        [compute_queue addResidencySet:residency];
                        [compute_queue addResidencySet:residency_wraps];
                        [compute_queue addResidencySet:residency_recent];
                    }
                }
                // Acceleration structures stay attached in every mode: a
                // dispatch reaches instanced BLASes only through the TLAS, and
                // `requestResidency` alone leaves them unread (every ray
                // misses once a BLAS outgrows a few dozen triangles). The set
                // holds only RT structures and headers, so it stays small.
                if (residency_rt) {
                    [queue addResidencySet:residency_rt];
                    if (compute_queue) [compute_queue addResidencySet:residency_rt];
                }
            }
            prebuild_init_flag = (a->archive_write & 2) != 0;
            init_cache(a->cache, (a->archive_write & 1) != 0);
            os_health_init();
            mfx_fg_init();
        }
        if (!device || !queue || !event || !queue_order_event || !fence || !residency || !residency_wraps || !residency_recent) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        a->gpu_family = (u64)gpu_family;
        u64 hflags = 0;
#if defined(__aarch64__)
        hflags |= 1ull;
#endif
        int translated = 0;
        size_t tlen = sizeof(translated);
        if (sysctlbyname("sysctl.proc_translated", &translated, &tlen, NULL, 0) == 0 && translated == 1)
            hflags |= 2ull;
        a->host_flags = hflags;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        static int logged_path = 0;
        if (!logged_path) {
            logged_path = 1;
            Dl_info dli;
            if (dladdr((const void *)init, &dli) && dli.dli_fname) {
                fprintf(stderr, "macbox_metal: loaded %s\n", dli.dli_fname);
                fflush(stderr);
            }
        }
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;
static int mfx_fg_enabled;

// The backing scale of the screen the layer's window is on (2 on Retina
// displays). winemac leaves the Metal layer at its default scale of 1, so on
// a 2x display the drawable had half the window's pixels in each direction
// and the system scaled the presented picture up again. On the main thread.
// MACBOX_METAL_RETINA=0 keeps the layer's own scale.
static CGFloat window_scale(void)
{
    static int keep = -1;
    if (keep < 0) {
        const char *v = getenv("MACBOX_METAL_RETINA");
        keep = v && !strcmp(v, "0");
    }
    if (keep) return layer.contentsScale;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    CGFloat scale = window ? window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    return scale >= 1 ? scale : layer.contentsScale;
}

static void fgp_reset_bias(void);

// The display's refresh period in ns (0 = unknown), read on the main thread
// whenever the layer is fitted. Frame generation quantises its hold of the
// paced real frame to this grid (see fg_quantised_hold).
static _Atomic u64 fg_refresh_ns;

static void fg_query_refresh(void)
{
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    NSScreen *screen = window.screen ?: NSScreen.mainScreen;
    double s = 0.0;
    if (screen) {
        s = screen.minimumRefreshInterval;
        if (!(s > 0.0) && screen.maximumFramesPerSecond > 0) s = 1.0 / (double)screen.maximumFramesPerSecond;
    }
    u64 ns = (s >= 0.002 && s <= 0.050) ? (u64)(s * 1e9) : 0;
    atomic_store_explicit(&fg_refresh_ns, ns, memory_order_relaxed);
}

// The layer's size in pixels from its bounds and its window's scale, on the
// main thread; set as its drawable size when it differs (the window was
// resized or moved to a screen of another scale).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        static int vsync_cfg = -1;
        if (vsync_cfg < 0) {
            const char *vs = getenv("MACBOX_METAL_VSYNC");
            vsync_cfg = !(vs && (!strcmp(vs, "0") || !strcmp(vs, "off") || !strcmp(vs, "false")));
        }
        if (!vsync_cfg && [layer respondsToSelector:@selector(setDisplaySyncEnabled:)]) {
            layer.displaySyncEnabled = NO;
        }
        if ((mfx_fg_enabled || !vsync_cfg) && layer.maximumDrawableCount < 3)
            layer.maximumDrawableCount = 3;
        CGSize points = layer.bounds.size;
        CGFloat scale = window_scale();
        if (layer.contentsScale != scale) layer.contentsScale = scale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize)) {
            layer.drawableSize = pixels;
            fgp_reset_bias();
        }
        size = layer.drawableSize;
        fg_query_refresh();
    });
    return size;
}

// Native AppKit relative mouse-look capture (`MACBOX_MOUSE_PAD`, on unless 0):
// clicking inside the game window hides the cursor and disassociates cursor
// position so `event.deltaX/deltaY` deliver true sub-pixel relative motion
// without screen-edge clamping; F8, Option+Esc, any Cmd shortcut, Mission
// Control / Spotlight overlays, trackpad gestures, Space switches, or losing
// window focus releases it.
static os_unfair_lock mouse_lock = OS_UNFAIR_LOCK_INIT;
static double mouse_dx, mouse_dy, mouse_scroll_y;
static uint32_t mouse_held, mouse_pressed;
static _Atomic int mouse_captured;
static _Atomic uint32_t mouse_window_id;
static _Atomic uint64_t mouse_capture_gen;
static int mouse_cursor_hidden, mouse_monitor_installed;
static __weak NSWindow *mouse_window;
static dispatch_source_t mouse_guard_timer;

static int mouse_pad_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MACBOX_MOUSE_PAD");
        on = !(v && (!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "false")));
    }
    return on;
}

static NSWindow *mouse_resolve_window_main(void)
{
    NSWindow *gw = mouse_window;
    if (!gw && metal_view) {
        NSView *v = (__bridge NSView *)metal_view;
        if ([v isKindOfClass:[NSView class]]) {
            gw = v.window;
            mouse_window = gw;
        }
    }
    if (gw && gw.windowNumber > 0) atomic_store(&mouse_window_id, (uint32_t)gw.windowNumber);
    return gw;
}

static int mouse_system_overlay_active(CGWindowID game_wid)
{
    CGWindowListOption opts = kCGWindowListExcludeDesktopElements
        | (game_wid ? kCGWindowListOptionOnScreenAboveWindow : kCGWindowListOptionOnScreenOnly);
    NSArray *wins = CFBridgingRelease(CGWindowListCopyWindowInfo(opts, game_wid));
    for (NSDictionary *w in wins) {
        NSString *owner = w[(id)kCGWindowOwnerName];
        if (!owner) continue;
        CGRect r = CGRectZero;
        if ([owner isEqualToString:@"WindowManager"]) {
            // Mission Control / App Expose (ExposeShieldWindow at layer 19 on macOS 15+).
            int layer = [w[(id)kCGWindowLayer] intValue];
            if (layer >= 18 && CGRectMakeWithDictionaryRepresentation((CFDictionaryRef)w[(id)kCGWindowBounds], &r)) {
                if (r.size.width >= 400.0 && r.size.height >= 200.0) return 1;
            }
        } else if ([owner isEqualToString:@"Dock"]) {
            // Strictly layer 18 (legacy Expose); never layer 20 (kCGDockWindowLevel),
            // which is the always-on-screen normal Dock when auto-hide is off.
            int layer = [w[(id)kCGWindowLayer] intValue];
            if (layer == 18 && CGRectMakeWithDictionaryRepresentation((CFDictionaryRef)w[(id)kCGWindowBounds], &r)) {
                if (r.size.width >= 400.0 && r.size.height >= 200.0) return 1;
            }
        } else if ([owner isEqualToString:@"Spotlight"]) {
            if (CGRectMakeWithDictionaryRepresentation((CFDictionaryRef)w[(id)kCGWindowBounds], &r)
                && r.size.width >= 200.0 && r.size.height >= 40.0) {
                return 1;
            }
        }
    }
    return 0;
}

static void mouse_release_atexit(void)
{
    if (atomic_load(&mouse_captured)) CGAssociateMouseAndMouseCursorPosition(true);
}

static void set_mouse_captured_main(int on, const char *reason);

static void mouse_guard_stop_main(void)
{
    if (mouse_guard_timer) {
        dispatch_source_cancel(mouse_guard_timer);
        mouse_guard_timer = nil;
    }
}

static void mouse_guard_start_main(void)
{
    if (mouse_guard_timer) return;
    // Poll off the main queue so CGWindowListCopyWindowInfo (~1-2 ms WindowServer IPC)
    // never stalls AppKit event delivery, and only hop back to main when an overlay appears.
    dispatch_source_t t = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, 150 * NSEC_PER_MSEC), 150 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(t, ^{
        if (!atomic_load(&mouse_captured)) return;
        uint64_t gen = atomic_load(&mouse_capture_gen);
        CGWindowID wid = (CGWindowID)atomic_load(&mouse_window_id);
        if (mouse_system_overlay_active(wid)) {
            dispatch_async(dispatch_get_main_queue(), ^{
                if (atomic_load(&mouse_captured) && atomic_load(&mouse_capture_gen) == gen) {
                    set_mouse_captured_main(0, "system-overlay");
                }
            });
        }
    });
    mouse_guard_timer = t;
    dispatch_resume(t);
}

static void set_mouse_captured_main(int on, const char *reason)
{
    int was = atomic_load(&mouse_captured);
    if (on && !was) {
        mouse_resolve_window_main();
        atomic_fetch_add(&mouse_capture_gen, 1);
        atomic_store(&mouse_captured, 1);
        CGAssociateMouseAndMouseCursorPosition(false);
        if (!mouse_cursor_hidden) {
            [NSCursor hide];
            mouse_cursor_hidden = 1;
        }
        mouse_guard_start_main();
        fprintf(stderr, "macbox_metal: cursor capture ON (%s)\n", reason ?: "?");
    } else if (!on && was) {
        atomic_fetch_add(&mouse_capture_gen, 1);
        atomic_store(&mouse_captured, 0);
        mouse_guard_stop_main();
        CGAssociateMouseAndMouseCursorPosition(true);
        if (mouse_cursor_hidden) {
            [NSCursor unhide];
            mouse_cursor_hidden = 0;
        }
        os_unfair_lock_lock(&mouse_lock);
        mouse_dx = 0.0;
        mouse_dy = 0.0;
        mouse_scroll_y = 0.0;
        mouse_held = 0;
        mouse_pressed = 0;
        os_unfair_lock_unlock(&mouse_lock);
        fprintf(stderr, "macbox_metal: cursor capture OFF (%s)\n", reason ?: "?");
    }
}

static void fps_overlay_toggle(void);
static void fps_hud_cycle(void);

static void install_mouse_monitor_main(void)
{
    if (mouse_monitor_installed) return;
    mouse_monitor_installed = 1;
    atexit(mouse_release_atexit);
    mouse_resolve_window_main();
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:NSApplicationWillResignActiveNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    fprintf(stderr, "macbox_metal: app focus lost (will-resign-active)\n");
                    set_mouse_captured_main(0, "will-resign-active");
                }];
    [nc addObserverForName:NSApplicationDidResignActiveNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    set_mouse_captured_main(0, "did-resign-active");
                }];
    [nc addObserverForName:NSApplicationDidBecomeActiveNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    fprintf(stderr, "macbox_metal: app focus gained\n");
                }];
    void (^winReleaseBlock)(NSNotification *, const char *) = ^(NSNotification *note, const char *why) {
        NSWindow *gw = mouse_resolve_window_main();
        if ([note.object isKindOfClass:[NSWindow class]] && gw && note.object != gw) return;
        set_mouse_captured_main(0, why);
    };
    [nc addObserverForName:NSWindowDidResignKeyNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification *note) {
                    NSWindow *gw = mouse_resolve_window_main();
                    if ([note.object isKindOfClass:[NSWindow class]] && gw && note.object != gw) return;
                    fprintf(stderr, "macbox_metal: window focus lost (resign-key)\n");
                    set_mouse_captured_main(0, "resign-key");
                }];
    [nc addObserverForName:NSWindowDidBecomeKeyNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification *note) {
                    NSWindow *gw = mouse_resolve_window_main();
                    if ([note.object isKindOfClass:[NSWindow class]] && gw && note.object != gw) return;
                    fprintf(stderr, "macbox_metal: window focus gained (become-key)\n");
                }];
    [nc addObserverForName:NSWindowWillMiniaturizeNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification *note) { winReleaseBlock(note, "miniaturize"); }];
    [nc addObserverForName:NSWindowWillCloseNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification *note) { winReleaseBlock(note, "window-close"); }];
    [[[NSWorkspace sharedWorkspace] notificationCenter]
        addObserverForName:NSWorkspaceActiveSpaceDidChangeNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    set_mouse_captured_main(0, "space-change");
                }];
    NSEventMask mask = NSEventMaskMouseMoved
        | NSEventMaskLeftMouseDragged
        | NSEventMaskRightMouseDragged
        | NSEventMaskOtherMouseDragged
        | NSEventMaskLeftMouseDown
        | NSEventMaskLeftMouseUp
        | NSEventMaskRightMouseDown
        | NSEventMaskRightMouseUp
        | NSEventMaskOtherMouseDown
        | NSEventMaskOtherMouseUp
        | NSEventMaskScrollWheel
        | NSEventMaskSwipe
        | NSEventMaskKeyDown;
    [NSEvent addLocalMonitorForEventsMatchingMask:mask handler:^NSEvent *(NSEvent *event) {
        // The key left of 1 (` on ANSI, § / ^ on ISO keyboards; key codes 50
        // and 10) toggles the FPS HUD, while fn+F7 (key code 98) cycles its
        // detail modes; swallowed so the title never sees them. Neither
        // keyboard gamepad layout uses these keys.
        if (event.type == NSEventTypeKeyDown
            && (event.keyCode == 50 || event.keyCode == 10)
            && !(event.modifierFlags & (NSEventModifierFlagCommand | NSEventModifierFlagOption
                                        | NSEventModifierFlagControl | NSEventModifierFlagShift))) {
            if (!event.isARepeat) fps_overlay_toggle();
            return nil;
        }
        if (event.type == NSEventTypeKeyDown
            && event.keyCode == 98
            && !(event.modifierFlags & (NSEventModifierFlagCommand | NSEventModifierFlagOption
                                        | NSEventModifierFlagControl | NSEventModifierFlagShift))) {
            if (!event.isARepeat) fps_hud_cycle();
            return nil;
        }
        if (!mouse_pad_enabled()) return event;
        NSWindow *gw = mouse_resolve_window_main();
        NSEventType type = event.type;
        int captured = atomic_load(&mouse_captured);
        if (type == NSEventTypeSwipe) {
            if (captured) set_mouse_captured_main(0, "gesture");
            return event;
        }
        if (type == NSEventTypeKeyDown) {
            unsigned short kc = event.keyCode;
            NSEventModifierFlags mods = event.modifierFlags;
            if (mods & NSEventModifierFlagCommand) {
                if (captured) set_mouse_captured_main(0, "cmd-shortcut");
            } else if (kc == 53 && (mods & NSEventModifierFlagOption)) { // Option+Esc releases capture (plain Esc opens pause menu)
                if (captured) set_mouse_captured_main(0, "option-esc");
            } else if (kc == 100) { // F8 toggles capture
                if (captured) {
                    set_mouse_captured_main(0, "f8");
                } else if (gw && gw.isKeyWindow && NSApp.isActive) {
                    CGWindowID wid = gw.windowNumber > 0 ? (CGWindowID)gw.windowNumber : kCGNullWindowID;
                    if (!mouse_system_overlay_active(wid)) set_mouse_captured_main(1, "f8");
                }
            }
            return event;
        }
        if (type == NSEventTypeLeftMouseUp) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~1u;
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeRightMouseUp) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~2u;
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeOtherMouseUp) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~4u;
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeLeftMouseDown) {
            if (captured) {
                os_unfair_lock_lock(&mouse_lock);
                mouse_held |= 1u;
                mouse_pressed |= 1u;
                os_unfair_lock_unlock(&mouse_lock);
            } else if (gw && event.window == gw && gw.isKeyWindow && NSApp.isActive
                && !(event.modifierFlags & (NSEventModifierFlagCommand | NSEventModifierFlagOption | NSEventModifierFlagControl))) {
                CGWindowID wid = gw.windowNumber > 0 ? (CGWindowID)gw.windowNumber : kCGNullWindowID;
                NSView *cv = gw.contentView;
                NSPoint pt = cv ? [cv convertPoint:event.locationInWindow fromView:nil] : NSZeroPoint;
                if (cv && NSPointInRect(pt, cv.bounds) && !mouse_system_overlay_active(wid)) {
                    set_mouse_captured_main(1, "click");
                }
            }
            return event;
        }
        if (type == NSEventTypeRightMouseDown) {
            if (captured) {
                os_unfair_lock_lock(&mouse_lock);
                mouse_held |= 2u;
                mouse_pressed |= 2u;
                os_unfair_lock_unlock(&mouse_lock);
            }
            return event;
        }
        if (type == NSEventTypeOtherMouseDown) {
            if (captured) {
                os_unfair_lock_lock(&mouse_lock);
                mouse_held |= 4u;
                mouse_pressed |= 4u;
                os_unfair_lock_unlock(&mouse_lock);
            }
            return event;
        }
        if (!captured) return event;
        if (gw && (!gw.isKeyWindow || !NSApp.isActive)) {
            set_mouse_captured_main(0, "inactive");
            return event;
        }
        if (type == NSEventTypeScrollWheel) {
            if (event.momentumPhase == NSEventPhaseNone) {
                double sy = event.scrollingDeltaY;
                if (isfinite(sy) && sy != 0.0) {
                    os_unfair_lock_lock(&mouse_lock);
                    mouse_scroll_y += sy;
                    os_unfair_lock_unlock(&mouse_lock);
                }
            }
            return event;
        }
        double dx = event.deltaX;
        double dy = event.deltaY;
        if (isfinite(dx) && isfinite(dy) && (dx != 0.0 || dy != 0.0)) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_dx += dx;
            mouse_dy += dy;
            os_unfair_lock_unlock(&mouse_lock);
        }
        return event;
    }];
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                install_mouse_monitor_main();
            });
            app_nap_suppress(0);
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with MACBOX_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    float sys_color[4];
    uint32_t count0, fps_chars, count1, count2;
    uint32_t sys_start, pad0, pad1, pad2;
    uint8_t chars[144];
};
_Static_assert(sizeof(struct fps_hud_uniform) == 240, "fps_hud_uniform layout");
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    float4 sys_color;\n"
    "    uint count0, fps_chars, count1, count2;\n"
    "    uint sys_start, pad0, pad1, pad2;\n"
    "    uchar chars[144];\n"
    "};\n"
    "constant uchar kHudGlyphs[44][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 19: C
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 20: U
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 21: %
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 22: R
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 23: A
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 25: G
    "    {0x00,0x00,0x0E,0x11,0x11,0x11,0x0E},\n" // 26: o
    "    {0x00,0x00,0x1E,0x11,0x1E,0x10,0x10},\n" // 27: p
    "    {0x04,0x00,0x0C,0x04,0x04,0x04,0x0E},\n" // 28: i
    "    {0x0C,0x04,0x04,0x04,0x04,0x04,0x0E},\n" // 29: l
    "    {0x00,0x00,0x1E,0x11,0x11,0x11,0x11},\n" // 30: n
    "    {0x00,0x00,0x0F,0x11,0x0F,0x01,0x0E},\n" // 31: g
    "    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},\n" // 32: T
    "    {0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E},\n" // 33: e
    "    {0x00,0x00,0x11,0x0A,0x04,0x0A,0x11},\n" // 34: x
    "    {0x04,0x04,0x0E,0x04,0x04,0x05,0x02},\n" // 35: t
    "    {0x00,0x00,0x11,0x11,0x11,0x11,0x0F},\n" // 36: u
    "    {0x00,0x00,0x16,0x19,0x10,0x10,0x10},\n" // 37: r
    "    {0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F},\n" // 38: a
    "    {0x02,0x04,0x08,0x08,0x08,0x04,0x02},\n" // 39: (
    "    {0x08,0x04,0x02,0x02,0x02,0x04,0x08},\n" // 40: )
    "    {0x11,0x11,0x0A,0x04,0x04,0x04,0x04},\n" // 41: Y
    "    {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 42: H
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},\n" // 43: E
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0) return false;\n"
    "    uint row, ry, cnt;\n"
    "    if (gp.y < 7) {\n"
    "        row = 0u; ry = uint(gp.y); cnt = h.count0;\n"
    "    } else if (gp.y >= 10 && gp.y < 17 && h.count1 > 0u) {\n"
    "        row = 1u; ry = uint(gp.y - 10); cnt = h.count1;\n"
    "    } else if (h.count2 > 0u && gp.y >= ((h.pad0 >= 2u) ? 10 : 20) && gp.y < ((h.pad0 >= 2u) ? 17 : 27)) {\n"
    "        row = 2u; ry = uint(gp.y - ((h.pad0 >= 2u) ? 10 : 20)); cnt = h.count2;\n"
    "    } else {\n"
    "        return false;\n"
    "    }\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= cnt || gx >= 5u) return false;\n"
    "    uchar g = h.chars[row * 48u + ci];\n"
    "    if (g >= 44u) return false;\n"
    "    row_out = row;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint row = 0, ci = 0;\n"
    "    if (hud_hit(gp, h, row, ci)) {\n"
    "        float3 fg = (row == 0u) ? ((ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94))\n"
    "                  : ((row == 2u) ? float3(1.00, 0.82, 0.25)\n"
    "                  : ((ci >= h.sys_start) ? h.sys_color.rgb : float3(0.76, 0.84, 0.92)));\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint srow = 0, sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, srow, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

// MACBOX_METAL_FPS_OVERLAY (or MACBOX_FPS_HUD, which the README lists
// beside it) gives the starting state; ` (or fn+F7) flips it while running.
static _Atomic int fps_overlay_state = -1;

static int fps_overlay_enabled(void)
{
    int on = atomic_load_explicit(&fps_overlay_state, memory_order_relaxed);
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_FPS_OVERLAY");
        if (!e) e = getenv("MACBOX_FPS_HUD");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
        int unset = -1;
        if (!atomic_compare_exchange_strong(&fps_overlay_state, &unset, on)) on = unset;
    }
    return on;
}

static void fps_overlay_toggle(void)
{
    int on = !fps_overlay_enabled();
    atomic_store(&fps_overlay_state, on);
    fprintf(stderr, "macbox_metal: fps overlay %s\n", on ? "on" : "off");
}

// HUD detail mode, cycled live by fn+F7:
//   0 = full rows, standard font
//   1 = full rows, half font
//   2 = mini (just the fps digits), standard font
//   3 = mini, half font
static _Atomic int fps_hud_mode = 0;
static void fps_hud_cycle(void)
{
    if (!fps_overlay_enabled()) {
        atomic_store(&fps_overlay_state, 1);
        atomic_store(&fps_hud_mode, 0);
        fprintf(stderr, "macbox_metal: fps hud full\n");
        return;
    }
    int mode = atomic_load(&fps_hud_mode);
    if (mode == 0) {
        atomic_store(&fps_hud_mode, 1);
        fprintf(stderr, "macbox_metal: fps hud full small\n");
    } else if (mode == 1) {
        atomic_store(&fps_hud_mode, 2);
        fprintf(stderr, "macbox_metal: fps hud mini\n");
    } else if (mode == 2) {
        atomic_store(&fps_hud_mode, 3);
        fprintf(stderr, "macbox_metal: fps hud mini small\n");
    } else {
        atomic_store(&fps_overlay_state, 0);
        atomic_store(&fps_hud_mode, 0);
        fprintf(stderr, "macbox_metal: fps hud off\n");
    }
}

static int present_stretch_enabled(void)
{
    static int on;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("MACBOX_METAL_STRETCH");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    });
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'C': return 19;
    case 'U': return 20;
    case '%': return 21;
    case 'R': return 22;
    case 'A': return 23;
    case 'M': return 24;
    case 'G': return 25;
    case 'o': return 26;
    case 'p': return 27;
    case 'i': return 28;
    case 'l': return 29;
    case 'n': return 30;
    case 'g': return 31;
    case 'T': return 32;
    case 'e': return 33;
    case 'x': return 34;
    case 't': return 35;
    case 'u': return 36;
    case 'r': return 37;
    case 'a': return 38;
    case '(': return 39;
    case ')': return 40;
    case 'Y': return 41;
    case 'H': return 42;
    case 'E': return 43;
    default:  return 11;
    }
}

// Sample host CPU %, process RAM MiB, system memory used % (of hw.memsize),
// and Apple Silicon GPU % off the present thread at a 500 ms cadence so
// fill_fps_hud() only performs relaxed atomic loads and adds zero jitter.
static _Atomic int hud_cpu_pct = -1;
static _Atomic int hud_gpu_pct = -1;
static _Atomic int hud_ram_mb = -1;
static _Atomic int hud_sys_pct = -1;
static _Atomic int hud_sys_level = 0;

static u64 hud_clamp_u64(u64 v, u64 lo, u64 hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static int hud_sys_severity(u64 sys_used, u64 total_ram, u64 wired_bytes, u64 wire_limit, int vm_pressure)
{
    int lvl = 0;
    if (vm_pressure >= 4) lvl = 2;
    else if (vm_pressure >= 2) lvl = 1;

    const u64 gib = 1073741824ull;
    if (total_ram > 0) {
        u64 ram_free  = (total_ram > sys_used) ? (total_ram - sys_used) : 0;
        u64 ram_amber = hud_clamp_u64((total_ram * 15ull) / 100ull, 3ull * gib, 8ull * gib);
        u64 ram_red   = hud_clamp_u64((total_ram * 5ull)  / 100ull, (3ull * gib) / 2ull, (7ull * gib) / 2ull);
        if (ram_free <= ram_red) lvl = 2;
        else if (ram_free <= ram_amber && lvl < 1) lvl = 1;
    }
    if (wire_limit > 0 && (total_ram == 0 || wire_limit < total_ram)) {
        u64 wire_free  = (wire_limit > wired_bytes) ? (wire_limit - wired_bytes) : 0;
        u64 wire_amber = hud_clamp_u64((wire_limit * 12ull) / 100ull, 2ull * gib, 6ull * gib);
        u64 wire_red   = hud_clamp_u64((wire_limit * 5ull)  / 100ull, 1ull * gib, (5ull * gib) / 2ull);
        if (wire_free <= wire_red) lvl = 2;
        else if (wire_free <= wire_amber && lvl < 1) lvl = 1;
    }
    return lvl;
}
// The system's thermal pressure level, as `powermetrics` shows it: 0 nominal,
// 1 moderate, 2 heavy, 3 trapping, 4 sleeping. From heavy on macOS lowers the
// GPU clock. NSProcessInfo.thermalState is coarser: it stays "fair" at heavy.
static _Atomic int hud_thermal = -1;
static _Atomic int hud_sys_inflight;
static _Atomic u64 hud_sys_last_ns;

static void hud_maybe_refresh_sys_metrics(u64 now)
{
    u64 last = atomic_load_explicit(&hud_sys_last_ns, memory_order_relaxed);
    if (last != 0 && (now <= last || now - last < 500000000ull)) return;
    if (atomic_exchange_explicit(&hud_sys_inflight, 1, memory_order_acq_rel) != 0) return;
    atomic_store_explicit(&hud_sys_last_ns, now, memory_order_relaxed);

    static dispatch_queue_t sys_q;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        sys_q = dispatch_queue_create("macbox.hud.sys", attr);
    });
    dispatch_async(sys_q, ^{
        static int thermal_token = -1;
        if (thermal_token < 0 && notify_register_check("com.apple.system.thermalpressurelevel", &thermal_token) != NOTIFY_STATUS_OK)
            thermal_token = -2;
        uint64_t level = 0;
        if (thermal_token >= 0 && notify_get_state(thermal_token, &level) == NOTIFY_STATUS_OK)
            atomic_store_explicit(&hud_thermal, (int)level, memory_order_relaxed);
        else
            atomic_store_explicit(&hud_thermal, (int)[NSProcessInfo processInfo].thermalState, memory_order_relaxed);
        static mach_port_t host_port = MACH_PORT_NULL;
        static int have_cpu = 0;
        static u64 prev_active = 0, prev_total = 0;
        static io_service_t accel_svc = IO_OBJECT_NULL;
        static int accel_checked = 0;
        static int lim_checked = 0;
        static u64 cached_lim_bytes = 0;
        static u64 cached_page_bytes = 0;

        if (host_port == MACH_PORT_NULL) host_port = mach_host_self();

        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(host_port, HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                int pct = (int)(100.0 * (double)(active - prev_active) / (double)(total - prev_total) + 0.5);
                if (pct < 0) pct = 0;
                if (pct > 100) pct = 100;
                atomic_store_explicit(&hud_cpu_pct, pct, memory_order_relaxed);
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }

        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            atomic_store_explicit(&hud_ram_mb, (int)(bytes / 1048576ull), memory_order_relaxed);
        }

        if (!lim_checked) {
            lim_checked = 1;
            u64 lim_bytes = 0;
            size_t sz = sizeof(lim_bytes);
            if (sysctlbyname("hw.memsize", &lim_bytes, &sz, NULL, 0) != 0) lim_bytes = 0;
            cached_lim_bytes = lim_bytes;
            vm_size_t hpg = 0;
            if (host_page_size(host_port, &hpg) == KERN_SUCCESS && hpg > 0) {
                cached_page_bytes = (u64)hpg;
            } else if (vm_kernel_page_size > 0) {
                cached_page_bytes = (u64)vm_kernel_page_size;
            } else {
                cached_page_bytes = (u64)vm_page_size;
            }
        }
        if (cached_lim_bytes > 0 && cached_page_bytes > 0) {
            vm_statistics64_data_t vm64;
            mach_msg_type_number_t vm64_cnt = HOST_VM_INFO64_COUNT;
            if (host_statistics64(host_port, HOST_VM_INFO64, (host_info64_t)&vm64, &vm64_cnt) == KERN_SUCCESS) {
                u64 app_pages = (vm64.internal_page_count > vm64.purgeable_count)
                    ? (u64)(vm64.internal_page_count - vm64.purgeable_count) : 0;
                u64 wired_bytes = (u64)vm64.wire_count * cached_page_bytes;
                u64 sys_used = (app_pages + (u64)vm64.wire_count + (u64)vm64.compressor_page_count)
                    * cached_page_bytes;
                int pct = (int)(100.0 * (double)sys_used / (double)cached_lim_bytes + 0.5);
                if (pct < 0) pct = 0;
                if (pct > 100) pct = 100;
                u64 wire_limit = 0;
                size_t wsz = sizeof(wire_limit);
                if (sysctlbyname("vm.global_user_wire_limit", &wire_limit, &wsz, NULL, 0) != 0) wire_limit = 0;
                int vm_pressure = 0;
                size_t psz = sizeof(vm_pressure);
                if (sysctlbyname("kern.memorystatus_vm_pressure_level", &vm_pressure, &psz, NULL, 0) != 0) vm_pressure = 0;
                int lvl = hud_sys_severity(sys_used, cached_lim_bytes, wired_bytes, wire_limit, vm_pressure);
                atomic_store_explicit(&hud_sys_pct, pct, memory_order_relaxed);
                atomic_store_explicit(&hud_sys_level, lvl, memory_order_relaxed);
            }
        }

        if (!accel_checked) {
            accel_checked = 1;
            accel_svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
        }
        int gpu = -1;
        if (accel_svc != IO_OBJECT_NULL) {
            CFTypeRef prop = IORegistryEntryCreateCFProperty(
                accel_svc, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
            if (prop) {
                if (CFGetTypeID(prop) == CFDictionaryGetTypeID()) {
                    CFTypeRef v = CFDictionaryGetValue((CFDictionaryRef)prop, CFSTR("Device Utilization %"));
                    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) {
                        int val = 0;
                        if (CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &val)) {
                            if (val < 0) val = 0;
                            if (val > 100) val = 100;
                            gpu = val;
                        }
                    }
                }
                CFRelease(prop);
            }
        }
        atomic_store_explicit(&hud_gpu_pct, gpu, memory_order_relaxed);
        atomic_store_explicit(&hud_sys_inflight, 0, memory_order_release);
    });
}

// MACBOX_FPS_HUD_CORNER picks the overlay's corner: tl (default), tr, bl
// or br. Bit 0 set puts it on the right, bit 1 at the bottom.
static int fps_hud_corner(void)
{
    static _Atomic int corner = -1;
    int c = atomic_load_explicit(&corner, memory_order_relaxed);
    if (c < 0) {
        const char *e = getenv("MACBOX_FPS_HUD_CORNER");
        c = 0;
        if (e && (e[0] == 'b' || e[0] == 'B')) c |= 2;
        if (e && e[0] && (e[1] == 'r' || e[1] == 'R')) c |= 1;
        atomic_store_explicit(&corner, c, memory_order_relaxed);
    }
    return c;
}

static void fps_hud_origin(float *rect, float target_w, float target_h, float box_w, float box_h, float margin)
{
    int corner = fps_hud_corner();
    rect[0] = (corner & 1) && target_w > box_w + 2.0f * margin ? target_w - box_w - margin : margin;
    rect[1] = (corner & 2) && target_h > box_h + 2.0f * margin ? target_h - box_h - margin : margin;
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int presented_frames, int fg_active)
{
    static os_unfair_lock hud_lock = OS_UNFAIR_LOCK_INIT;
    os_unfair_lock_lock(&hud_lock);
    static u64 ts[128];
    static uint8_t fw[128];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0, disp_real = -1.0;
    static int disp_fg = 0;
    static u64 last_update = 0;

    u64 now = now_ns();
    if (presented_frames > 0) {
        ts[head] = now;
        fw[head] = (uint8_t)presented_frames;
        head = (head + 1) & 127;
        if (count < 128) count++;
        disp_fg = fg_active ? 1 : 0;

        if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
            // Walk back up to ~500 ms (at least 2 samples) and sum presented frames
            // after `oldest` so MetalFX FG interpolated frames are counted accurately.
            int samples = 1;
            int oldest_idx = (head - 1) & 127;
            u64 oldest = ts[oldest_idx];
            u64 sum_frames = fw[oldest_idx];
            for (int i = 1; i < count; i++) {
                int idx = (head - 1 - i) & 127;
                u64 t = ts[idx];
                if (now - t > 500000000ull && samples >= 2) break;
                oldest = t;
                oldest_idx = idx;
                sum_frames += fw[idx];
                samples++;
            }
            u64 total_frames = sum_frames - fw[oldest_idx];
            if (samples >= 2 && now > oldest && total_frames > 0) {
                double dt = (double)(now - oldest) * 1e-9;
                disp_fps = (double)total_frames / dt;
                // Each sample is one title frame (with its interpolated one, if any).
                disp_real = (double)(samples - 1) / dt;
                disp_ms = (disp_real > 0.01) ? (1000.0 / disp_real) : 999.9;
                last_update = now;
                if (stats_enabled()) {
                    if (gstats.hud_samples == 0 || disp_fps < gstats.hud_min_fps) gstats.hud_min_fps = disp_fps;
                    gstats.hud_fps_sum += disp_fps;
                    gstats.hud_samples++;
                    if (disp_fps < 10.0) {
                        gstats.hud_dips10++;
                        if (disp_fps < 5.0) gstats.hud_dips5++;
                        fprintf(stderr, "macbox_metal: hud_dip fps=%.1f ms=%.1f (dt=%.0fms frames=%llu)\n",
                                disp_fps, disp_ms, dt * 1e3, total_frames);
                    }
                }
            }
        }
    }

    hud_maybe_refresh_sys_metrics(now);
    int cpu = atomic_load_explicit(&hud_cpu_pct, memory_order_relaxed);
    int gpu = atomic_load_explicit(&hud_gpu_pct, memory_order_relaxed);
    int ram_mb = atomic_load_explicit(&hud_ram_mb, memory_order_relaxed);
    int sys_pct = atomic_load_explicit(&hud_sys_pct, memory_order_relaxed);
    int sys_level = atomic_load_explicit(&hud_sys_level, memory_order_relaxed);
    int thermal = atomic_load_explicit(&hud_thermal, memory_order_relaxed);

    char row0[52], row1[64];
    const int hud_mode = atomic_load_explicit(&fps_hud_mode, memory_order_relaxed);
    const int mini = hud_mode >= 2;
    const int small = hud_mode == 1 || hud_mode == 3;
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        double r = disp_real > 999.9 ? 999.9 : disp_real;
        // Shown frames, and while frame generation interpolates, the title's
        // own ("real"); the time is the title's frame time.
        int interp = disp_fg && r > 0.0 && f > r * 1.15;
        if (mini) {
            fps_len = snprintf(row0, sizeof(row0), "%.0f", f);
            if (fps_len < 0) fps_len = 2;
        } else {
            fps_len = snprintf(row0, sizeof(row0), "%.0f FPS", f);
            if (fps_len < 0) fps_len = 6;
            if (fps_len > 12) fps_len = 12;
            if (interp)
                snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, " FG (%.0f real) | %4.1f ms", r, m);
            else
                snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, " | %4.1f ms", m);
        }
    } else {
        if (mini) {
            fps_len = snprintf(row0, sizeof(row0), "--");
            if (fps_len < 0) fps_len = 2;
        } else {
            snprintf(row0, sizeof(row0), "-- FPS | --.- ms");
        }
    }
    if (!mini && thermal >= 0) {
        size_t l0 = strlen(row0);
        snprintf(row0 + l0, sizeof(row0) - l0, " | HEAT %d", thermal > 9 ? 9 : thermal);
    }

    if (gpu >= 0 && ram_mb >= 0) {
        double r = (double)ram_mb / 1024.0;
        if (r > 99.9) r = 99.9;
        if (cpu >= 0) {
            snprintf(row1, sizeof(row1), "CPU %3d%% | GPU %3d%% | RAM %4.1fG", cpu, gpu, r);
        } else {
            snprintf(row1, sizeof(row1), "CPU  --%% | GPU %3d%% | RAM %4.1fG", gpu, r);
        }
    } else if (cpu >= 0 && ram_mb >= 0) {
        double r = (double)ram_mb / 1024.0;
        if (r > 99.9) r = 99.9;
        snprintf(row1, sizeof(row1), "CPU %3d%% | RAM %4.1fG", cpu, r);
    } else if (ram_mb >= 0) {
        double r = (double)ram_mb / 1024.0;
        if (r > 99.9) r = 99.9;
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM %4.1fG", r);
    } else {
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM --.-G");
    }

    uint32_t sys_start = 48u;
    float sys_r = 0.76f, sys_g = 0.84f, sys_b = 0.92f;
    if (sys_pct >= 0) {
        size_t base_len = strlen(row1);
        sys_start = (uint32_t)(base_len + 3u);
        snprintf(row1 + base_len, sizeof(row1) - base_len, " | SYS %3d%%", sys_pct);
        if (sys_level >= 2) {
            sys_r = 1.00f; sys_g = 0.38f; sys_b = 0.35f;
        } else if (sys_level >= 1) {
            sys_r = 1.00f; sys_g = 0.82f; sys_b = 0.25f;
        }
    }

    memset(hud, 0, sizeof(*hud));
    if (mini) row1[0] = '\0';
    hud->pad0 = (uint32_t)hud_mode;
    uint32_t len0 = (uint32_t)strlen(row0);
    uint32_t len1 = (uint32_t)strlen(row1);
    if (len0 > 48) len0 = 48;
    if (len1 > 48) len1 = 48;
    for (uint32_t i = 0; i < len0; i++) hud->chars[i] = hud_char_code(row0[i]);
    for (uint32_t i = 0; i < len1; i++) hud->chars[48u + i] = hud_char_code(row1[i]);
    hud->count0 = len0;
    hud->fps_chars = (uint32_t)fps_len;
    hud->count1 = len1;
    hud->sys_start = sys_start;
    hud->sys_color[0] = sys_r; hud->sys_color[1] = sys_g; hud->sys_color[2] = sys_b; hud->sys_color[3] = 1.0f;

    u64 last_c = atomic_load(&hud_last_compile_ns);
    u64 waiting = atomic_load(&hud_waiting_pipelines);
    int compiling = (waiting > 0)
        || (atomic_load(&hud_compiles_active) > 0)
        || (last_c > 0 && now > last_c && now - last_c < 750000000ull);
    uint32_t len2 = 0;
    if (compiling) {
        char row2[52];
        if (waiting > 0) {
            snprintf(row2, sizeof(row2), "Compiling %llu", waiting);
        } else {
            snprintf(row2, sizeof(row2), "Compiling");
        }
        len2 = (uint32_t)strlen(row2);
        if (len2 > 48) len2 = 48;
        for (uint32_t i = 0; i < len2; i++) hud->chars[96u + i] = hud_char_code(row2[i]);
    }
    hud->count2 = len2;

    uint32_t max_len = len0 > len1 ? len0 : len1;
    if (len2 > max_len) max_len = len2;
    if (max_len < 1) max_len = 1;
    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    if (small && sc > 1.0f) sc *= 0.5f;
    float box_w = ((float)(max_len * 6u - 1u) + 10.0f) * sc;
    float box_h = mini ? ((len2 > 0 ? 17.0f : 7.0f) + 6.0f) * sc
                       : ((len2 > 0 ? 27.0f : 17.0f) + 6.0f) * sc;
    float margin = 6.0f * sc;
    fps_hud_origin(hud->rect, target_w, target_h, box_w, box_h, margin);
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
    os_unfair_lock_unlock(&hud_lock);
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "macbox_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`MACBOX_METALFX_FG=1`) consumes the exact depth and
// motion-vector snapshots captured by `K_TEMPORAL_UPSCALE`, generates an
// intermediate frame with `MTLFXFrameInterpolator`, composites the crisp UI
// overlay onto both frames independently, and paces the real frame via
// non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;

#if MACBOX_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 8
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid` and `fg_prev_ready` are atomic for
// lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
// Set by the first depth/motion snapshot (`K_TEMPORAL_UPSCALE`, `K_FG_SNAPSHOT`); until then
// frame interpolation has no inputs (see `fg_idle_note`).
static _Atomic int fg_snap_ever;
// Snapshots taken by `fg_snap_encode` (`K_TEMPORAL_UPSCALE` or `K_FG_SNAPSHOT`).
static _Atomic u64 fg_snaps_taken;
// Temporal upscale commands seen, snapshot or not (`fg_idle_note`).
static _Atomic u64 fg_upscales_seen;
static _Atomic int fg_prev_ready;
static _Atomic int fg_inflight_drawables;
static _Atomic u64 fg_present_prev_ns;
static _Atomic u64 fg_present_ema_us;
static id<MTLTexture> fg_depth_r32f;
static u64 fg_depth_w, fg_depth_h, fg_depth_fmt, fg_depth_usage;
static id<MTLTexture> fg_motion_snap;
static u64 fg_mv_w, fg_mv_h, fg_mv_fmt, fg_mv_usage;
static id<MTLTexture> fg_cmd_depth;
static u64 fg_cmd_depth_w, fg_cmd_depth_h, fg_cmd_depth_fmt, fg_cmd_depth_usage;
static id<MTLTexture> fg_cmd_motion;
static u64 fg_cmd_mv_w, fg_cmd_mv_h, fg_cmd_mv_fmt, fg_cmd_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_spare_color;
static u64 fg_spare_w, fg_spare_h, fg_spare_fmt, fg_spare_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static id<MTLTexture> fg_interp_out2;
static u64 fg_out2_w, fg_out2_h, fg_out2_fmt, fg_out2_usage;
static id<MTLTexture> fg_ov_ring[2];
static u64 fg_ov_w[2], fg_ov_h[2], fg_ov_fmt[2], fg_ov_usage[2];
static id<MTLTexture> fg_pov_ring[2];
static u64 fg_pov_w[2], fg_pov_h[2], fg_pov_fmt[2], fg_pov_usage[2];
static u64 fg_async_seq;
static NSUInteger fg_snap_w, fg_snap_h;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static float fg_snap_near = 0.1f, fg_snap_far = 1000.0f, fg_snap_fov = 60.0f, fg_snap_dt = 0.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static int fg_need_reset = 1;
static u64 fg_interp_count;
static id<MTLComputePipelineState> fg_snap_pso[2]; // 0 = depth2d, 1 = r32f
static int fg_snap_pso_failed;

// opt/ab-perf: on-glass FG pacing telemetry (`macbox_metal: fg pacing`) and
// closed-loop compositor offset estimation, fed by `addPresentedHandler:` on
// every presented drawable. Kinds: 0 = real frame without FG, 1 = interpolated
// frame, 2 = real frame paced after an interpolated one.
//
// On macOS fullscreen Direct-to-Display (e.g. 120 Hz ProMotion), Metal's
// `presentDrawable:afterMinimumDuration:D` consistently delivers ~16.7 ms
// shorter on-glass `interp->paced` intervals than `D`, whereas WindowServer
// composited windowed mode honors `D` (+VSync ceiling). Estimating the direct
// plant offset `sample = clamp(D - actual_i2p, -10ms, +35ms)` via a bounded
// EMA (`fgp_bias_ema`) and adding only positive shortfall (`bias = max(0, ema)`)
// restores 50/50 cadence in fullscreen while leaving windowed mode untouched
// and adapting automatically to notifications, resizes, or display switches.
static os_unfair_lock fgp_lock = OS_UNFAIR_LOCK_INIT;
static double fgp_last_t, fgp_report_t;
static int fgp_last_kind = -1;
static u64 fgp_shown[3], fgp_dropped[3];
static u64 fgp_n, fgp_long34, fgp_long50;
static double fgp_sum, fgp_sumsq, fgp_max;
static double fgp_tr_sum[3][3];
static u64 fgp_tr_n[3][3];
static _Atomic u64 fgp_fg_skipped;
static double fgp_hold_sum, fgp_bias_sum;
static u64 fgp_hold_n;
static double fgp_bias_ema;
#define FGP_SAMPLE_CAP 1024
static float fgp_samples[FGP_SAMPLE_CAP];
static u64 fgp_sample_count;

static int cmp_float_asc(const void *a, const void *b)
{
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static void fgp_reset_bias(void)
{
    os_unfair_lock_lock(&fgp_lock);
    fgp_bias_ema = 0.0;
    os_unfair_lock_unlock(&fgp_lock);
}

static double fgp_current_bias(void)
{
    os_unfair_lock_lock(&fgp_lock);
    double b = fgp_bias_ema;
    os_unfair_lock_unlock(&fgp_lock);
    if (b < 0.0) b = 0.0;
    if (b > 0.035) b = 0.035;
    return b;
}

// `MACBOX_FG_AUTO` as `crates/gdk-gpu/src/fg_auto.rs` reads it: on unless
// unset, empty, `0`, `off` or `false` (white space around it ignored).
static int fg_auto_env_on(const char *v)
{
    if (!v) return 0;
    while (*v == ' ' || (*v >= '\t' && *v <= '\r')) v++;
    size_t n = strlen(v);
    while (n && (v[n - 1] == ' ' || (v[n - 1] >= '\t' && v[n - 1] <= '\r'))) n--;
    return !(n == 0 || (n == 1 && v[0] == '0') || (n == 3 && !strncmp(v, "off", 3))
             || (n == 5 && !strncmp(v, "false", 5)));
}

// `MACBOX_METALFX_FG=1` interpolates from the depth and motion vectors that a
// title's FidelityFX temporal upscale hands `K_TEMPORAL_UPSCALE`. A title that
// never runs one leaves FG idle for the whole session (`interp=0` in every
// `fg pacing` line); say so once, after 60 s of presented frames, so a user
// does not read the flag as having no effect for another reason. Without
// `MACBOX_FG_AUTO=1` the note names it (it takes them from the title's render
// passes instead); with it, `K_FG_SNAPSHOT` never came either, and the
// recorder's `fg auto: report` lines say why.
static void fg_idle_note(double report_s, u64 interp_shown)
{
    static double idle_s;
    static int said;
    if (said || atomic_load_explicit(&fg_snap_ever, memory_order_relaxed) || interp_shown) {
        idle_s = 0.0;
        return;
    }
    idle_s += report_s;
    if (idle_s < 60.0) return;
    said = 1;
    u64 upscales = atomic_load_explicit(&fg_upscales_seen, memory_order_relaxed);
    const char *ran = upscales ? "the title's FidelityFX temporal upscale ran without depth and motion vectors that "
                                 "interpolation can use"
                               : "the title ran no FidelityFX temporal upscale";
    if (fg_auto_env_on(getenv("MACBOX_FG_AUTO"))) {
        fprintf(stderr,
                "macbox_metal: MetalFX frame interpolation is on (MACBOX_METALFX_FG=1, MACBOX_FG_AUTO=1) but idle: in "
                "%.0f s of presented frames %s, and MACBOX_FG_AUTO=1 took no depth and motion snapshot from its render "
                "passes, so no frame was interpolated. The `fg auto: report` lines in the log (info level, after 300 "
                "frames with render passes) say whether a velocity target was locked and list the candidates; "
                "MACBOX_METALFX_FG=0 (--no-fg) skips the idle FG bookkeeping\n",
                idle_s, ran);
        return;
    }
    fprintf(stderr,
            "macbox_metal: MetalFX frame interpolation is on (MACBOX_METALFX_FG=1) but idle: in %.0f s of "
            "presented frames %s, which is where interpolation takes its depth and motion vectors, so no frame "
            "was interpolated. Some titles use their upscaler only under another console profile (try "
            "--console series-s) or another upscaler setting in the title; a title that does its own "
            "anti-aliasing instead can get frame generation from MACBOX_FG_AUTO=1 (--fg-auto), which takes them "
            "from its render passes; MACBOX_METALFX_FG=0 (--no-fg) skips the idle FG bookkeeping\n",
            idle_s, ran);
}

// FG pacing base: the title's own frame cadence, from the GPU end times of the
// one present command buffer each title frame commits (the interpolation
// buffer on the async path, the present buffer otherwise). Intervals between
// present() calls include the time present() was held up by our own paced
// presents (the worker's drawables, the hold of the previous real frame), so a
// single late frame could feed back into the hold that delayed it: hold 24 ms
// rounds to two refreshes at 60 Hz, the period grows to 50 ms, the estimate
// follows, and the pipeline locks at 20 FPS. MACBOX_FG_PACE_SOURCE=present
// restores the present-interval estimate.
static os_unfair_lock fg_cad_lock = OS_UNFAIR_LOCK_INIT;
static double fg_cad_last_end, fg_cad_ema, fg_cad_at;
static double fg_present_dt_ema = 1.0 / 30.0;

static void fg_note_title_frame(id<MTLCommandBuffer> done)
{
    if (!mfx_fg_enabled || done.status != MTLCommandBufferStatusCompleted) return;
    double end = done.GPUEndTime;
    if (!(end > 0.0)) return;
    os_unfair_lock_lock(&fg_cad_lock);
    if (fg_cad_last_end > 0.0 && end > fg_cad_last_end) {
        double d = end - fg_cad_last_end;
        if (d > 0.25) {
            fg_cad_ema = 0.0;
        } else {
            if (d < 0.008) d = 0.008;
            if (d > 0.125) d = 0.125;
            fg_cad_ema = fg_cad_ema > 0.0 ? 0.85 * fg_cad_ema + 0.15 * d : d;
        }
    }
    if (end > fg_cad_last_end) fg_cad_last_end = end;
    fg_cad_at = CACurrentMediaTime();
    os_unfair_lock_unlock(&fg_cad_lock);
}

// Seconds per title frame, or 0 while there is no recent estimate.
static double fg_title_cadence(void)
{
    os_unfair_lock_lock(&fg_cad_lock);
    double e = fg_cad_ema, at = fg_cad_at;
    os_unfair_lock_unlock(&fg_cad_lock);
    if (!(e > 0.0) || CACurrentMediaTime() - at > 0.25) return 0.0;
    return e;
}

// Updates `fg_ema_dt` (the pacing base) for an interpolated frame whose
// previous one was `elapsed_s` ago. Under the submit lock.
static void fg_update_pace_base(double elapsed_s)
{
    static int src_present = -1;
    if (src_present < 0) {
        const char *e = getenv("MACBOX_FG_PACE_SOURCE");
        src_present = e && !strcasecmp(e, "present");
    }
    if (elapsed_s > 0.25) {
        fg_need_reset = 1;
        fg_present_dt_ema = 1.0 / 30.0;
    } else {
        double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
        fg_present_dt_ema = 0.85 * fg_present_dt_ema + 0.15 * clamped_e;
    }
    double cad = src_present ? 0.0 : fg_title_cadence();
    fg_ema_dt = cad > 0.0 ? cad : fg_present_dt_ema;
}

static double fg_refresh_interval(void)
{
    static double env_s = -1.0;
    if (env_s < 0.0) {
        const char *e = getenv("MACBOX_FG_REFRESH_HZ");
        double hz = e ? atof(e) : 0.0;
        env_s = (hz >= 20.0 && hz <= 500.0) ? 1.0 / hz : 0.0;
    }
    if (env_s > 0.0) return env_s;
    u64 ns = atomic_load_explicit(&fg_refresh_ns, memory_order_relaxed);
    return ns ? (double)ns * 1e-9 : (1.0 / 60.0);
}

// The hold before the paced real frame, on the display's refresh grid:
// `n` refreshes minus a small margin, so `afterMinimumDuration:` lands on the
// n-th refresh and never slips to the next one. `n` is the nearest whole
// number of refreshes to `ratio * base_dt`, but only one refresh unless the
// base frame lasts at least three, so a 33 ms base at 60 Hz always holds one
// refresh (16.7/16.7) and can never turn into a two-refresh hold and a 50 ms
// period. MACBOX_FG_HOLD_GRID=0 restores the unquantised hold.
static double fg_quantised_hold(double base_dt, double ratio, double max_hold)
{
    static int grid_cfg = -1;
    if (grid_cfg < 0) {
        const char *e = getenv("MACBOX_FG_HOLD_GRID");
        grid_cfg = !(e && (!strcmp(e, "0") || !strcasecmp(e, "off") || !strcasecmp(e, "false")));
    }
    double hold;
    if (!grid_cfg) {
        hold = base_dt * ratio;
        if (hold > max_hold) hold = max_hold;
    } else {
        double p = fg_refresh_interval();
        static double said_p;
        if (fabs(p - said_p) > 1e-5) {
            said_p = p;
            fprintf(stderr, "macbox_metal: fg pacing grid: refresh %.2f ms, hold quantised to it\n", p * 1000.0);
        }
        double margin = 0.04 * p;
        double target = base_dt * ratio;
        int n = (int)floor(target / p + 0.5);
        int n_max = (int)floor(base_dt / p) - 1;
        if (n_max < 1) n_max = 1;
        if (n < 1) n = 1;
        if (n > n_max) n = n_max;
        hold = n * p - margin;
        if (hold > max_hold) {
            int n_cap = (int)floor((max_hold + margin) / p);
            hold = n_cap >= 1 ? n_cap * p - margin : max_hold;
        }
    }
    if (hold < 0.004) hold = 0.004;
    return hold;
}

// The `afterMinimumDuration:` for the paced real frame of an interpolated
// pair, from `fg_ema_dt`; records it for the `fg pacing` line. Under the
// submit lock.
static double fg_pace_hold(void)
{
    static double pace_ratio = -1.0;
    if (pace_ratio < 0.0) {
        const char *pr = getenv("MACBOX_FG_PACE_RATIO");
        double v = pr ? atof(pr) : 0.48;
        pace_ratio = (v >= 0.20 && v <= 0.55) ? v : 0.48;
    }
    // opt/ab-perf: the 15.5 ms cap for slow base frames showed an interpolated
    // frame for ~16 ms and the real one for the rest of the base frame (a 1:3
    // cadence at 15-20 base FPS, i.e. visible judder). `MACBOX_FG_MAX_HOLD_MS`
    // sets the cap (default 45 ms: an even cadence down to ~11 base FPS);
    // `MACBOX_FG_MAX_HOLD_MS=15.5` restores the old behaviour.
    static double max_hold_cfg = -1.0;
    if (max_hold_cfg < 0.0) {
        const char *mh = getenv("MACBOX_FG_MAX_HOLD_MS");
        double v = mh ? atof(mh) : 45.0;
        max_hold_cfg = (v >= 4.0 && v <= 100.0) ? v * 1e-3 : 0.045;
    }
    static int auto_bias_cfg = -1;
    if (auto_bias_cfg < 0) {
        const char *ab = getenv("MACBOX_FG_AUTO_BIAS");
        auto_bias_cfg = !(ab && (!strcmp(ab, "0") || !strcasecmp(ab, "off") || !strcasecmp(ab, "false")));
    }
    double half_dt = fg_quantised_hold(fg_ema_dt, pace_ratio, max_hold_cfg);
    double bias = auto_bias_cfg ? fgp_current_bias() : 0.0;
    double pace_dt = half_dt + bias;
    // Keep total hold at least 8 ms below fg_ema_dt so the 3-drawable ring
    // releases the prior interpolated drawable before the next frame finishes
    // GPU work (preventing GPU starvation in lighter / higher-FPS scenes).
    double ring_cap = fg_ema_dt - 0.008;
    if (ring_cap < half_dt) ring_cap = half_dt;
    if (pace_dt > ring_cap) pace_dt = ring_cap;
    if (pace_dt > max_hold_cfg + 0.035) pace_dt = max_hold_cfg + 0.035;
    os_unfair_lock_lock(&fgp_lock);
    fgp_hold_sum += pace_dt;
    fgp_bias_sum += (pace_dt - half_dt);
    fgp_hold_n++;
    os_unfair_lock_unlock(&fgp_lock);
    return pace_dt;
}

static void fgp_note(int kind, double t, double req_hold_s)
{
    int do_report = 0;
    double rep_dt = 0.0, rep_sum = 0.0, rep_sumsq = 0.0, rep_max = 0.0;
    double rep_hold_sum = 0.0, rep_bias_sum = 0.0;
    u64 rep_shown[3] = {0}, rep_dropped[3] = {0};
    u64 rep_n = 0, rep_long34 = 0, rep_long50 = 0, rep_hold_n = 0, rep_sc = 0;
    double rep_tr_sum[3][3] = {{0}};
    u64 rep_tr_n[3][3] = {{0}};
    float rep_samples[FGP_SAMPLE_CAP];

    os_unfair_lock_lock(&fgp_lock);
    if (t <= 0.0) {
        fgp_dropped[kind]++;
    } else {
        fgp_shown[kind]++;
        if (fgp_last_t > 0.0 && t > fgp_last_t) {
            double d_s = t - fgp_last_t;
            double d = d_s * 1000.0;
            if (d < 1000.0) {
                fgp_n++;
                fgp_sum += d;
                fgp_sumsq += d * d;
                if (d > fgp_max) fgp_max = d;
                if (d > 34.0) fgp_long34++;
                if (d > 50.0) fgp_long50++;
                if (fgp_sample_count < FGP_SAMPLE_CAP)
                    fgp_samples[fgp_sample_count++] = (float)d;
                if (fgp_last_kind >= 0) {
                    fgp_tr_sum[fgp_last_kind][kind] += d;
                    fgp_tr_n[fgp_last_kind][kind]++;
                }
                if (kind == 2 && fgp_last_kind == 1 && req_hold_s > 0.009
                    && d_s > 0.002 && d_s < 0.120) {
                    double sample = req_hold_s - d_s;
                    if (sample < -0.010) sample = -0.010;
                    if (sample > 0.035) sample = 0.035;
                    fgp_bias_ema = 0.80 * fgp_bias_ema + 0.20 * sample;
                }
            }
        }
        fgp_last_t = t;
        fgp_last_kind = kind;
    }
    if (fgp_report_t <= 0.0) fgp_report_t = t > 0.0 ? t : CACurrentMediaTime();
    double now = t > 0.0 ? t : CACurrentMediaTime();
    if (now - fgp_report_t >= 5.0 && fgp_n) {
        do_report = 1;
        rep_dt = now - fgp_report_t;
        memcpy(rep_shown, fgp_shown, sizeof(rep_shown));
        memcpy(rep_dropped, fgp_dropped, sizeof(rep_dropped));
        memcpy(rep_tr_sum, fgp_tr_sum, sizeof(rep_tr_sum));
        memcpy(rep_tr_n, fgp_tr_n, sizeof(rep_tr_n));
        rep_n = fgp_n;
        rep_long34 = fgp_long34;
        rep_long50 = fgp_long50;
        rep_sum = fgp_sum;
        rep_sumsq = fgp_sumsq;
        rep_max = fgp_max;
        rep_hold_sum = fgp_hold_sum;
        rep_bias_sum = fgp_bias_sum;
        rep_hold_n = fgp_hold_n;
        rep_sc = fgp_sample_count;
        if (rep_sc > 0) memcpy(rep_samples, fgp_samples, (size_t)rep_sc * sizeof(float));

        memset(fgp_shown, 0, sizeof(fgp_shown));
        memset(fgp_dropped, 0, sizeof(fgp_dropped));
        memset(fgp_tr_sum, 0, sizeof(fgp_tr_sum));
        memset(fgp_tr_n, 0, sizeof(fgp_tr_n));
        fgp_n = fgp_long34 = fgp_long50 = 0;
        fgp_sum = fgp_sumsq = fgp_max = 0.0;
        fgp_hold_sum = fgp_bias_sum = 0.0;
        fgp_hold_n = 0;
        fgp_sample_count = 0;
        fgp_report_t = now;
    }
    os_unfair_lock_unlock(&fgp_lock);

    if (do_report) {
        double mean = rep_sum / (double)rep_n;
        double var = rep_sumsq / (double)rep_n - mean * mean;
        double p99_ms = rep_max;
        double low1_fps = rep_max > 0.0 ? 1000.0 / rep_max : 0.0;
        if (rep_sc > 0) {
            qsort(rep_samples, (size_t)rep_sc, sizeof(float), cmp_float_asc);
            size_t p99_i = ((size_t)rep_sc * 99) / 100;
            if (p99_i >= (size_t)rep_sc) p99_i = (size_t)rep_sc - 1;
            p99_ms = rep_samples[p99_i];
            size_t k1 = ((size_t)rep_sc + 99) / 100;
            if (k1 < 1) k1 = 1;
            double low1_sum = 0.0;
            for (size_t i = (size_t)rep_sc - k1; i < (size_t)rep_sc; i++)
                low1_sum += rep_samples[i];
            double low1_ms = low1_sum / (double)k1;
            if (low1_ms > 0.0) low1_fps = 1000.0 / low1_ms;
        }
#define FGP_TR(a, b) (rep_tr_n[a][b] ? rep_tr_sum[a][b] / (double)rep_tr_n[a][b] : 0.0)
        fprintf(stderr,
                "macbox_metal: fg pacing (%.1fs): shown real=%llu interp=%llu paced=%llu dropped real=%llu interp=%llu paced=%llu "
                "fg_skipped=%llu glass_ms(mean=%.1f sd=%.1f p99=%.1f max=%.1f >34=%llu >50=%llu 1%%low=%.1ffps) "
                "interp->paced=%.1f(%llu) paced->interp=%.1f(%llu) real->real=%.1f(%llu) hold=%.1fms(bias=+%.1fms)\n",
                rep_dt, rep_shown[0], rep_shown[1], rep_shown[2],
                rep_dropped[0], rep_dropped[1], rep_dropped[2],
                atomic_exchange(&fgp_fg_skipped, 0),
                mean, var > 0.0 ? sqrt(var) : 0.0, p99_ms, rep_max, rep_long34, rep_long50, low1_fps,
                FGP_TR(1, 2), rep_tr_n[1][2], FGP_TR(2, 1), rep_tr_n[2][1], FGP_TR(0, 0), rep_tr_n[0][0],
                rep_hold_n ? rep_hold_sum / (double)rep_hold_n * 1000.0 : 0.0,
                rep_hold_n ? rep_bias_sum / (double)rep_hold_n * 1000.0 : 0.0);
#undef FGP_TR
        fg_idle_note(rep_dt, rep_shown[1]);
    }
}

static void fgp_watch(id<CAMetalDrawable> d, int kind, double req_hold_s)
{
    if (!d || !mfx_fg_enabled) return;
    [d addPresentedHandler:^(id<MTLDrawable> shown) {
        fgp_note(kind, shown.presentedTime, req_hold_s);
    }];
}

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init(void)
{
#if MACBOX_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    const char *fg = getenv("MACBOX_METALFX_FG");
    if (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0) {
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *mvs = getenv("MACBOX_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                if (sscanf(mvs, "%f,%f", &sx, &sy) == 2) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "macbox_metal: MetalFX Frame Interpolation enabled (fg=1, metal4fx=%d, mv_scale=%s)\n",
                    mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "macbox_metal: MACBOX_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    }
}

struct fg_snap_args {
    uint32_t dst_w, dst_h;
    uint32_t src_w, src_h;
    float mv_sx, mv_sy;
    // mv_decode 1: unsigned normalized motion, decoded as v * 2 - 1.
    uint32_t depth_rev, mv_decode;
    uint32_t qx, rx, qy, ry;
};

static inline void fg_snap_ratio(uint32_t src, uint32_t dst, uint32_t *q_out, uint32_t *r_out)
{
    if (dst == 0) { *q_out = 0; *r_out = 0; return; }
    uint32_t q = src / dst;
    uint32_t rem = src % dst;
    *q_out = q;
    *r_out = rem ? (uint32_t)((((uint64_t)rem << 32) + (uint64_t)(dst - 1u)) / (uint64_t)dst) : 0u;
}

// Combined single-pass compute pipeline for MetalFX Frame Interpolation:
// resamples active DRS rect `src_w x src_h` into fixed `dst_w x dst_h` (avoiding
// per-DRS-step texture/residency/interpolator churn), converts depth to R32Float,
// skips far-sky sentinels in O(1), inpaints non-sky sentinel MVs (e.g. -10000.0)
// from the closest-depth valid neighbor (3x3 first, 7x7 fallback), applies
// depth-first 4-neighbor foreground velocity dilation on silhouette edges, and
// attenuates border-exiting MVs when `p + 0.5*mv` hits a closer occluder or
// divergent perspective flow.
static id<MTLComputePipelineState> mfx_fg_snap_pipeline(int depth_is_r32f)
{
    int idx = depth_is_r32f ? 1 : 0;
    if (fg_snap_pso[idx] || fg_snap_pso_failed || !device) return fg_snap_pso[idx];
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct FgSnapArgs { uint dst_w; uint dst_h; uint src_w; uint src_h; float mv_sx; float mv_sy; uint depth_rev; uint mv_decode; uint qx; uint rx; uint qy; uint ry; };\n"
        @"static inline float4 mvd(float4 m, FgSnapArgs a) {\n"
        @"    if (a.mv_decode != 0u) m.xy = m.xy * 2.0f - 1.0f;\n"
        @"    return m;\n"
        @"}\n"
        @"static inline bool mv_is_bad(float4 mv, FgSnapArgs a) {\n"
        @"    float2 px = mv.xy * float2(a.mv_sx, a.mv_sy);\n"
        @"    return !isfinite(mv.x) || !isfinite(mv.y)\n"
        @"        || fabs(mv.x) > 4096.0f || fabs(mv.y) > 4096.0f\n"
        @"        || fabs(px.x) > float(a.src_w) || fabs(px.y) > float(a.src_h);\n"
        @"}\n"
        @"static inline bool depth_is_closer(float cand, float cur, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (cand > cur) : (cand < cur);\n"
        @"}\n"
        @"static inline bool depth_closer_margin(float cand, float cur, uint depth_rev) {\n"
        @"    if (depth_rev != 0u) return cand > cur * 1.05f + 1e-5f;\n"
        @"    return (1.0f - cand) > (1.0f - cur) * 1.05f + 1e-5f;\n"
        @"}\n"
        @"static inline bool is_far_sky(float d, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (d <= 1e-6f) : (d >= 1.0f - 1e-6f);\n"
        @"}\n"
        @"static inline float border_exit_t(float2 p, float2 mv_px, FgSnapArgs a) {\n"
        @"    float2 h = -0.5f * mv_px;\n"
        @"    float margin = min(2.0f, 0.125f * float(min(a.src_w, a.src_h)));\n"
        @"    float2 lo = float2(margin);\n"
        @"    float2 hi = float2(float(a.src_w) - 1.0f - margin, float(a.src_h) - 1.0f - margin);\n"
        @"    float t = 1.0f;\n"
        @"    if (p.x + h.x < lo.x && h.x < -1e-4f) t = min(t, max(0.0f, (lo.x - p.x) / h.x));\n"
        @"    if (p.x + h.x > hi.x && h.x >  1e-4f) t = min(t, max(0.0f, (hi.x - p.x) / h.x));\n"
        @"    if (p.y + h.y < lo.y && h.y < -1e-4f) t = min(t, max(0.0f, (lo.y - p.y) / h.y));\n"
        @"    if (p.y + h.y > hi.y && h.y >  1e-4f) t = min(t, max(0.0f, (hi.y - p.y) / h.y));\n"
        @"    return t;\n"
        @"}\n"
        @"kernel void fg_snap_depth_mv(\n"
        @"    depth2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.dst_w || gid.y >= a.dst_h) return;\n"
        @"    uint2 sp = (a.src_w == a.dst_w && a.src_h == a.dst_h)\n"
        @"        ? gid\n"
        @"        : uint2(min(a.src_w - 1u, gid.x * a.qx + mulhi(gid.x, a.rx)),\n"
        @"                min(a.src_h - 1u, gid.y * a.qy + mulhi(gid.y, a.ry)));\n"
        @"    float d0 = src_d.read(sp);\n"
        @"    float d_clean = isfinite(d0) ? d0 : (a.depth_rev != 0u ? 0.0f : 1.0f);\n"
        @"    dst_d.write(float4(d_clean, 0.0f, 0.0f, 1.0f), gid);\n"
        @"    float4 m0 = mvd(src_m.read(sp), a);\n"
        @"    bool bad = mv_is_bad(m0, a);\n"
        @"    if (bad && is_far_sky(d_clean, a.depth_rev)) {\n"
        @"        dst_m.write(float4(0.0f), gid);\n"
        @"        return;\n"
        @"    }\n"
        @"    float4 best_m = bad ? float4(0.0f) : m0;\n"
        @"    float best_d = bad ? (a.depth_rev != 0u ? -1.0f : 2.0f) : d_clean;\n"
        @"    int sx = int(sp.x), sy = int(sp.y);\n"
        @"    int sw = int(a.src_w) - 1, sh = int(a.src_h) - 1;\n"
        @"    if (!bad) {\n"
        @"        uint2 n4[4] = {\n"
        @"            uint2(uint(max(0, sx - 1)), sp.y),\n"
        @"            uint2(uint(min(sw, sx + 1)), sp.y),\n"
        @"            uint2(sp.x, uint(max(0, sy - 1))),\n"
        @"            uint2(sp.x, uint(min(sh, sy + 1))),\n"
        @"        };\n"
        @"        for (int k = 0; k < 4; k++) {\n"
        @"            float nd = src_d.read(n4[k]);\n"
        @"            if (isfinite(nd) && depth_closer_margin(nd, best_d, a.depth_rev)) {\n"
        @"                float4 nm = mvd(src_m.read(n4[k]), a);\n"
        @"                if (!mv_is_bad(nm, a)) { best_d = nd; best_m = nm; }\n"
        @"            }\n"
        @"        }\n"
        @"    } else {\n"
        @"        bool found = false;\n"
        @"        int x0 = max(0, sx - 1), x1 = min(sw, sx + 1);\n"
        @"        int y0 = max(0, sy - 1), y1 = min(sh, sy + 1);\n"
        @"        for (int ny = y0; ny <= y1; ny++) {\n"
        @"            for (int nx = x0; nx <= x1; nx++) {\n"
        @"                uint2 np = uint2(uint(nx), uint(ny));\n"
        @"                float nd = src_d.read(np);\n"
        @"                if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"                float4 nm = mvd(src_m.read(np), a);\n"
        @"                if (mv_is_bad(nm, a)) continue;\n"
        @"                best_d = nd; best_m = nm; found = true;\n"
        @"            }\n"
        @"        }\n"
        @"        if (!found) {\n"
        @"            int bx0 = max(0, sx - 3), bx1 = min(sw, sx + 3);\n"
        @"            int by0 = max(0, sy - 3), by1 = min(sh, sy + 3);\n"
        @"            for (int ny = by0; ny <= by1; ny++) {\n"
        @"                for (int nx = bx0; nx <= bx1; nx++) {\n"
        @"                    if (abs(nx - sx) <= 1 && abs(ny - sy) <= 1) continue;\n"
        @"                    uint2 np = uint2(uint(nx), uint(ny));\n"
        @"                    float nd = src_d.read(np);\n"
        @"                    if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"                    float4 nm = mvd(src_m.read(np), a);\n"
        @"                    if (mv_is_bad(nm, a)) continue;\n"
        @"                    best_d = nd; best_m = nm;\n"
        @"                }\n"
        @"            }\n"
        @"        }\n"
        @"    }\n"
        @"    float2 mv_s = float2(a.mv_sx, a.mv_sy);\n"
        @"    float2 mv_px = best_m.xy * mv_s;\n"
        @"    float bt = border_exit_t(float2(sp), mv_px, a);\n"
        @"    if (bt < 1.0f) {\n"
        @"        float2 max_p = float2(float(a.src_w - 1u), float(a.src_h - 1u));\n"
        @"        uint2 p1 = uint2(clamp(float2(sp) + 0.5f * mv_px, float2(0.0f), max_p));\n"
        @"        uint2 p2 = uint2(clamp(float2(sp) + 0.25f * mv_px, float2(0.0f), max_p));\n"
        @"        float dp1 = src_d.read(p1);\n"
        @"        float dp2 = src_d.read(p2);\n"
        @"        float4 pm1 = mvd(src_m.read(p1), a);\n"
        @"        float4 pm2 = mvd(src_m.read(p2), a);\n"
        @"        bool occl = !isfinite(dp1) || !isfinite(dp2) || mv_is_bad(pm1, a) || mv_is_bad(pm2, a)\n"
        @"            || depth_closer_margin(dp1, best_d, a.depth_rev)\n"
        @"            || depth_closer_margin(dp2, best_d, a.depth_rev);\n"
        @"        float mv_mag = length(mv_px);\n"
        @"        float mv_diff = max(length(pm1.xy * mv_s - mv_px), length(pm2.xy * mv_s - mv_px));\n"
        @"        float mismatch = mv_diff / max(mv_mag, 1.0f);\n"
        @"        float w_clamp = occl ? 1.0f : clamp((mismatch - 0.04f) / 0.10f, 0.0f, 1.0f);\n"
        @"        best_m.xy *= (1.0f - w_clamp * (1.0f - bt));\n"
        @"    }\n"
        @"    dst_m.write(best_m, gid);\n"
        @"}\n"
        @"kernel void fg_snap_r32f_mv(\n"
        @"    texture2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.dst_w || gid.y >= a.dst_h) return;\n"
        @"    uint2 sp = (a.src_w == a.dst_w && a.src_h == a.dst_h)\n"
        @"        ? gid\n"
        @"        : uint2(min(a.src_w - 1u, gid.x * a.qx + mulhi(gid.x, a.rx)),\n"
        @"                min(a.src_h - 1u, gid.y * a.qy + mulhi(gid.y, a.ry)));\n"
        @"    float d0 = src_d.read(sp).r;\n"
        @"    float d_clean = isfinite(d0) ? d0 : (a.depth_rev != 0u ? 0.0f : 1.0f);\n"
        @"    dst_d.write(float4(d_clean, 0.0f, 0.0f, 1.0f), gid);\n"
        @"    float4 m0 = mvd(src_m.read(sp), a);\n"
        @"    bool bad = mv_is_bad(m0, a);\n"
        @"    if (bad && is_far_sky(d_clean, a.depth_rev)) {\n"
        @"        dst_m.write(float4(0.0f), gid);\n"
        @"        return;\n"
        @"    }\n"
        @"    float4 best_m = bad ? float4(0.0f) : m0;\n"
        @"    float best_d = bad ? (a.depth_rev != 0u ? -1.0f : 2.0f) : d_clean;\n"
        @"    int sx = int(sp.x), sy = int(sp.y);\n"
        @"    int sw = int(a.src_w) - 1, sh = int(a.src_h) - 1;\n"
        @"    if (!bad) {\n"
        @"        uint2 n4[4] = {\n"
        @"            uint2(uint(max(0, sx - 1)), sp.y),\n"
        @"            uint2(uint(min(sw, sx + 1)), sp.y),\n"
        @"            uint2(sp.x, uint(max(0, sy - 1))),\n"
        @"            uint2(sp.x, uint(min(sh, sy + 1))),\n"
        @"        };\n"
        @"        for (int k = 0; k < 4; k++) {\n"
        @"            float nd = src_d.read(n4[k]).r;\n"
        @"            if (isfinite(nd) && depth_closer_margin(nd, best_d, a.depth_rev)) {\n"
        @"                float4 nm = mvd(src_m.read(n4[k]), a);\n"
        @"                if (!mv_is_bad(nm, a)) { best_d = nd; best_m = nm; }\n"
        @"            }\n"
        @"        }\n"
        @"    } else {\n"
        @"        bool found = false;\n"
        @"        int x0 = max(0, sx - 1), x1 = min(sw, sx + 1);\n"
        @"        int y0 = max(0, sy - 1), y1 = min(sh, sy + 1);\n"
        @"        for (int ny = y0; ny <= y1; ny++) {\n"
        @"            for (int nx = x0; nx <= x1; nx++) {\n"
        @"                uint2 np = uint2(uint(nx), uint(ny));\n"
        @"                float nd = src_d.read(np).r;\n"
        @"                if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"                float4 nm = mvd(src_m.read(np), a);\n"
        @"                if (mv_is_bad(nm, a)) continue;\n"
        @"                best_d = nd; best_m = nm; found = true;\n"
        @"            }\n"
        @"        }\n"
        @"        if (!found) {\n"
        @"            int bx0 = max(0, sx - 3), bx1 = min(sw, sx + 3);\n"
        @"            int by0 = max(0, sy - 3), by1 = min(sh, sy + 3);\n"
        @"            for (int ny = by0; ny <= by1; ny++) {\n"
        @"                for (int nx = bx0; nx <= bx1; nx++) {\n"
        @"                    if (abs(nx - sx) <= 1 && abs(ny - sy) <= 1) continue;\n"
        @"                    uint2 np = uint2(uint(nx), uint(ny));\n"
        @"                    float nd = src_d.read(np).r;\n"
        @"                    if (!isfinite(nd) || !depth_is_closer(nd, best_d, a.depth_rev)) continue;\n"
        @"                    float4 nm = mvd(src_m.read(np), a);\n"
        @"                    if (mv_is_bad(nm, a)) continue;\n"
        @"                    best_d = nd; best_m = nm;\n"
        @"                }\n"
        @"            }\n"
        @"        }\n"
        @"    }\n"
        @"    float2 mv_s = float2(a.mv_sx, a.mv_sy);\n"
        @"    float2 mv_px = best_m.xy * mv_s;\n"
        @"    float bt = border_exit_t(float2(sp), mv_px, a);\n"
        @"    if (bt < 1.0f) {\n"
        @"        float2 max_p = float2(float(a.src_w - 1u), float(a.src_h - 1u));\n"
        @"        uint2 p1 = uint2(clamp(float2(sp) + 0.5f * mv_px, float2(0.0f), max_p));\n"
        @"        uint2 p2 = uint2(clamp(float2(sp) + 0.25f * mv_px, float2(0.0f), max_p));\n"
        @"        float dp1 = src_d.read(p1).r;\n"
        @"        float dp2 = src_d.read(p2).r;\n"
        @"        float4 pm1 = mvd(src_m.read(p1), a);\n"
        @"        float4 pm2 = mvd(src_m.read(p2), a);\n"
        @"        bool occl = !isfinite(dp1) || !isfinite(dp2) || mv_is_bad(pm1, a) || mv_is_bad(pm2, a)\n"
        @"            || depth_closer_margin(dp1, best_d, a.depth_rev)\n"
        @"            || depth_closer_margin(dp2, best_d, a.depth_rev);\n"
        @"        float mv_mag = length(mv_px);\n"
        @"        float mv_diff = max(length(pm1.xy * mv_s - mv_px), length(pm2.xy * mv_s - mv_px));\n"
        @"        float mismatch = mv_diff / max(mv_mag, 1.0f);\n"
        @"        float w_clamp = occl ? 1.0f : clamp((mismatch - 0.04f) / 0.10f, 0.0f, 1.0f);\n"
        @"        best_m.xy *= (1.0f - w_clamp * (1.0f - bt));\n"
        @"    }\n"
        @"    dst_m.write(best_m, gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    NSString *names[2] = { @"fg_snap_depth_mv", @"fg_snap_r32f_mv" };
    for (int i = 0; i < 2; i++) {
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:names[i]] : nil;
        fg_snap_pso[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    }
    if (!fg_snap_pso[0] || !fg_snap_pso[1]) {
        fg_snap_pso_failed = 1;
        fprintf(stderr, "macbox_metal: fg_snap pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_snap_pso[idx];
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        unmake_resident(*slot);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

// `MACBOX_FG_AUTO=1` UI handling and motion calibration follow, from
// tools/macos/metal-bridge-fg-auto.sh.
OBJC
sh "$(dirname "$0")/metal-bridge-fg-auto.sh"
cat <<'OBJC'

// One depth + motion snapshot for live frame interpolation, shared by
// `K_TEMPORAL_UPSCALE` (the title's FidelityFX upscaler) and `K_FG_SNAPSHOT`
// (`MACBOX_FG_AUTO=1`, a render pass's own depth and velocity targets).
struct fg_snap_req {
    id<MTLTexture> depth, motion;
    // The active rect (0 or larger than the texture: all of it).
    NSUInteger in_w, in_h;
    // Motion times this is pixels of the active rect (signs applied).
    float mv_sx, mv_sy;
    float near_p, far_p, fov, dt;
    int depth_rev, reset, mv_decode;
    // The snapshot's motion format (MTLPixelFormatInvalid: the motion's own).
    MTLPixelFormat snap_mfmt;
    // From `K_FG_SNAPSHOT`; a calibration snapshot (no interpolation yet).
    int is_auto, calibrating;
};
struct fg_snap_plan {
    id<MTLComputePipelineState> pso;
    id<MTLTexture> snap_d, snap_m;
    struct fg_snap_args sa;
    NSUInteger dw, dh, sw, sh;
};

// Whether `r` makes a snapshot, and its pipeline, textures and arguments.
// Snapshot textures keep fixed `depth` dimensions and resample the active
// DRS `sw x sh` inside the shader, so DRS changes never trigger texture
// reallocation, residency commits, or MTLFXFrameInterpolator recreation.
// Keeps the largest viewport per frame.
static int fg_snap_prepare(const struct fg_snap_req *r, NSMutableArray *retain, struct fg_snap_plan *pl)
{
    id<MTLTexture> depth_tex = r->depth, motion_tex = r->motion;
    if (!(mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex
          && depth_tex.width == motion_tex.width && depth_tex.height == motion_tex.height
          && (depth_tex.usage & MTLTextureUsageShaderRead) != 0
          && (motion_tex.usage & MTLTextureUsageShaderRead) != 0))
        return 0;
    NSUInteger dw = depth_tex.width, dh = depth_tex.height;
    NSUInteger sw = (r->in_w > 0 && r->in_w <= dw) ? r->in_w : dw;
    NSUInteger sh = (r->in_h > 0 && r->in_h <= dh) ? r->in_h : dh;
    int depth_is_r32f = (depth_tex.pixelFormat == MTLPixelFormatR32Float);
    int depth_ok = depth_is_r32f || mfx_is_depth_format(depth_tex.pixelFormat);
    int snap_active = atomic_load_explicit(&fg_snap_valid, memory_order_acquire);
    if (!depth_ok || sw < 64 || sh < 64
        || (snap_active && (u64)dw * (u64)dh < (u64)fg_snap_w * (u64)fg_snap_h))
        return 0;
    id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(depth_is_r32f);
    if (!spso) return 0;
    MTLPixelFormat mfmt = r->snap_mfmt != MTLPixelFormatInvalid ? r->snap_mfmt : motion_tex.pixelFormat;
    id<MTLTexture> snap_d = mfx_ensure_private_tex(
        &fg_depth_r32f, &fg_depth_w, &fg_depth_h, &fg_depth_fmt, &fg_depth_usage,
        dw, dh, MTLPixelFormatR32Float,
        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, retain);
    id<MTLTexture> snap_m = mfx_ensure_private_tex(
        &fg_motion_snap, &fg_mv_w, &fg_mv_h, &fg_mv_fmt, &fg_mv_usage,
        dw, dh, mfmt,
        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, retain);
    if (!snap_d || !snap_m) return 0;
    pl->pso = spso;
    pl->snap_d = snap_d;
    pl->snap_m = snap_m;
    pl->dw = dw;
    pl->dh = dh;
    pl->sw = sw;
    pl->sh = sh;
    uint32_t qx, rx, qy, ry;
    fg_snap_ratio((uint32_t)sw, (uint32_t)dw, &qx, &rx);
    fg_snap_ratio((uint32_t)sh, (uint32_t)dh, &qy, &ry);
    struct fg_snap_args sa = {
        (uint32_t)dw,
        (uint32_t)dh,
        (uint32_t)sw,
        (uint32_t)sh,
        fg_mv_scale_custom ? fg_mv_sx : r->mv_sx,
        fg_mv_scale_custom ? fg_mv_sy : r->mv_sy,
        r->depth_rev ? 1u : 0u,
        r->mv_decode ? 1u : 0u,
        qx,
        rx,
        qy,
        ry,
    };
    pl->sa = sa;
    return 1;
}

// Encodes the snapshot `fg_snap_prepare` planned and hands it to present().
// The snapshot textures are private bridge textures read only by present()
// behind `fence`; the title never reads them, so the caller need not mark
// compute dirty.
static void fg_snap_encode(id<MTLComputeCommandEncoder> compute, const struct fg_snap_req *r, const struct fg_snap_plan *pl)
{
    [compute setComputePipelineState:pl->pso];
    [compute setTexture:r->depth atIndex:0];
    [compute setTexture:r->motion atIndex:1];
    [compute setTexture:pl->snap_d atIndex:2];
    [compute setTexture:pl->snap_m atIndex:3];
    [compute setBytes:&pl->sa length:sizeof(pl->sa) atIndex:0];
    [compute dispatchThreadgroups:MTLSizeMake((pl->dw + 15) / 16, (pl->dh + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    fg_snap_w = pl->dw;
    fg_snap_h = pl->dh;
    fg_snap_mv_sx = r->mv_sx * ((float)pl->dw / (float)pl->sw);
    fg_snap_mv_sy = r->mv_sy * ((float)pl->dh / (float)pl->sh);
    fg_snap_near = r->near_p;
    fg_snap_far = r->far_p;
    fg_snap_fov = r->fov;
    fg_snap_dt = r->dt;
    fg_snap_depth_rev = r->depth_rev ? 1 : 0;
    fg_snap_reset = r->reset ? 1 : 0;
    fg_snap_auto = r->is_auto ? 1 : 0;
    atomic_store_explicit(&fg_snap_cal, r->calibrating ? 1 : 0, memory_order_relaxed);
    atomic_store_explicit(&fg_snap_valid, 1, memory_order_release);
    atomic_store_explicit(&fg_snap_ever, 1, memory_order_relaxed);
    atomic_fetch_add(&fg_snaps_taken, 1);
}

#if MACBOX_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "macbox_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

static void present_fit_rect(
    id<MTLTexture> src, id<MTLTexture> target,
    MTLViewport *vp, MTLScissorRect *sc, int *letterboxed)
{
    *vp = (MTLViewport){ 0.0, 0.0, (double)target.width, (double)target.height, 0.0, 1.0 };
    *sc = (MTLScissorRect){ 0, 0, target.width, target.height };
    *letterboxed = 0;
    if (src && !present_stretch_enabled()
        && src.width > 0 && src.height > 0 && target.width > 0 && target.height > 0) {
        double sw = (double)src.width, sh = (double)src.height;
        double tw = (double)target.width, th = (double)target.height;
        double scale = fmin(tw / sw, th / sh);
        double vw = floor(sw * scale + 0.5);
        double vh = floor(sh * scale + 0.5);
        if (vw < 1.0) vw = 1.0;
        if (vh < 1.0) vh = 1.0;
        if (vw > tw) vw = tw;
        if (vh > th) vh = th;
        if (fabs(vw - tw) > 1.5 || fabs(vh - th) > 1.5) {
            vp->originX = floor((tw - vw) * 0.5);
            vp->originY = floor((th - vh) * 0.5);
            vp->width = vw;
            vp->height = vh;
            sc->x = (NSUInteger)vp->originX;
            sc->y = (NSUInteger)vp->originY;
            sc->width = (NSUInteger)vp->width;
            sc->height = (NSUInteger)vp->height;
            *letterboxed = 1;
        }
    }
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
// Tracks in-flight GPU present command buffers so `want_fg` backs off only when
// GPU execution itself falls behind, without letting late asynchronous post-scanout
// `addPresentedHandler:` callbacks disable MetalFX 2x Frame Generation.
static void track_drawable_gpu(id<MTLCommandBuffer> cb)
{
    if (!cb) return;
    atomic_fetch_add_explicit(&fg_inflight_drawables, 1, memory_order_relaxed);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _done) {
        (void)_done;
        atomic_fetch_sub_explicit(&fg_inflight_drawables, 1, memory_order_release);
    }];
}

// Decoupled async FG present worker: keeps blocking `[layer nextDrawable]` calls
// off `macbox metal submit` so Frame N+1 command encoding overlaps Frame N GPU
// execution without 20-30 ms drawable waits creating `gpu_gap` stalls.
static int async_present_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("MACBOX_ASYNC_PRESENT");
        cached = !(e && (!strcmp(e, "0") || !strcasecmp(e, "off") || !strcasecmp(e, "false")));
    }
    return cached;
}

struct ap_job {
    id<MTLTexture> out_c;
    id<MTLTexture> cur_c;
    id<MTLTexture> ov_c;
    id<MTLTexture> pov_c;
    id<MTLRenderPipelineState> pipe;
    u64 ready_val;
    u64 done_val;
    u64 wait_val;
    double pace_dt;
};

static id<MTLCommandQueue> ap_queue;
static id<MTLSharedEvent> ap_ready_ev;
static id<MTLSharedEvent> ap_done_ev;
static u64 ap_ready_seq;
static u64 ap_done_seq;
static u64 ap_slot_done_val[2];
static pthread_mutex_t ap_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ap_cv = PTHREAD_COND_INITIALIZER;
static int ap_started;
static int ap_has_job;
static int ap_working;
static struct ap_job ap_pending;
// The largest `done_val` of a job the worker has taken. A taken job always
// signals its `done_val` (or the nop path does), so every wait up to this
// value is satisfied without depending on later work. Under `ap_lock`.
static u64 ap_taken_done;

// Promote hot render/present/submission threads to QOS_CLASS_USER_INTERACTIVE
// once per thread so macOS schedules them on Performance cores instead of
// Efficiency cores (opt-out: MACBOX_PCORE_QOS=0).
static int pcore_qos_enabled(void)
{
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("MACBOX_PCORE_QOS");
        cached = !(e && (!strcmp(e, "0") || !strcasecmp(e, "off") || !strcasecmp(e, "false")));
    }
    return cached;
}

static void pcore_promote_thread_once(void)
{
    static __thread int promoted = 0;
    if (__builtin_expect(promoted, 1)) return;
    promoted = 1;
    if (pcore_qos_enabled()) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

static void *ap_worker_main(void *unused)
{
    (void)unused;
    pthread_setname_np("macbox metal present");
    pcore_promote_thread_once();
    for (;;) {
        struct ap_job job;
        pthread_mutex_lock(&ap_lock);
        while (!ap_has_job) pthread_cond_wait(&ap_cv, &ap_lock);
        job = ap_pending;
        ap_pending.out_c = nil;
        ap_pending.cur_c = nil;
        ap_pending.ov_c = nil;
        ap_pending.pov_c = nil;
        ap_pending.pipe = nil;
        ap_has_job = 0;
        if (job.done_val > ap_taken_done) ap_taken_done = job.done_val;
        ap_working = 1;
        pthread_cond_broadcast(&ap_cv);
        pthread_mutex_unlock(&ap_lock);

        @autoreleasepool {
            if (gpu_dead()) {
                if (job.done_val > 0) bump_shared_event(ap_done_ev, job.done_val);
                job.out_c = nil;
                job.cur_c = nil;
                job.ov_c = nil;
                job.pov_c = nil;
                job.pipe = nil;
                pthread_mutex_lock(&ap_lock);
                ap_working = 0;
                pthread_cond_broadcast(&ap_cv);
                pthread_mutex_unlock(&ap_lock);
                continue;
            }
            id<CAMetalDrawable> d_interp = layer ? [layer nextDrawable] : nil;
            id<CAMetalDrawable> d_real = layer ? [layer nextDrawable] : nil;
            if (d_interp && d_real && ap_queue) {
                // 1) Interpolated frame
                id<MTLTexture> itarget = d_interp.texture;
                MTLViewport ivp;
                MTLScissorRect isc;
                int iletterboxed = 0;
                present_fit_rect(job.out_c, itarget, &ivp, &isc, &iletterboxed);
                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                ipass.colorAttachments[0].texture = itarget;
                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (iletterboxed) {
                    ipass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    ipass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                } else {
                    ipass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                }
                id<MTLCommandBuffer> cb1 = [ap_queue commandBuffer];
                [cb1 encodeWaitForEvent:ap_ready_ev value:job.ready_val];
                id<MTLRenderCommandEncoder> ienc = [cb1 renderCommandEncoderWithDescriptor:ipass];
                if (iletterboxed) {
                    [ienc setViewport:ivp];
                    [ienc setScissorRect:isc];
                }
                [ienc setRenderPipelineState:job.pipe];
                [ienc setFragmentTexture:job.out_c atIndex:0];
                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (job.ov_c && overlay_pipeline) {
                    [ienc setRenderPipelineState:overlay_pipeline];
                    [ienc setFragmentTexture:job.ov_c atIndex:0];
                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                if (job.pov_c && overlay_pipeline) {
                    [ienc setRenderPipelineState:overlay_pipeline];
                    [ienc setFragmentTexture:job.pov_c atIndex:0];
                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                if (fps_overlay_enabled() && fps_hud_pipeline) {
                    struct fps_hud_uniform ihud;
                    fill_fps_hud(&ihud, (float)ivp.width, (float)ivp.height, 2, 1);
                    [ienc setRenderPipelineState:fps_hud_pipeline];
                    [ienc setVertexBytes:&ihud length:sizeof(ihud) atIndex:0];
                    [ienc setFragmentBytes:&ihud length:sizeof(ihud) atIndex:0];
                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                }
                [ienc endEncoding];
                track_drawable_gpu(cb1);
                fgp_watch(d_interp, 1, 0.0);
                [cb1 presentDrawable:d_interp];
                [cb1 commit];

                // 2) Paced real frame
                id<MTLTexture> rtarget = d_real.texture;
                MTLViewport rvp;
                MTLScissorRect rsc;
                int rletterboxed = 0;
                present_fit_rect(job.cur_c, rtarget, &rvp, &rsc, &rletterboxed);
                MTLRenderPassDescriptor *rpass = [MTLRenderPassDescriptor renderPassDescriptor];
                rpass.colorAttachments[0].texture = rtarget;
                rpass.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (rletterboxed) {
                    rpass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rpass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                } else {
                    rpass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                }
                id<MTLCommandBuffer> cb2 = [ap_queue commandBuffer];
                [cb2 encodeWaitForEvent:ap_ready_ev value:job.ready_val];
                id<MTLRenderCommandEncoder> renc = [cb2 renderCommandEncoderWithDescriptor:rpass];
                if (rletterboxed) {
                    [renc setViewport:rvp];
                    [renc setScissorRect:rsc];
                }
                [renc setRenderPipelineState:job.pipe];
                [renc setFragmentTexture:job.cur_c atIndex:0];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (job.ov_c && overlay_pipeline) {
                    [renc setRenderPipelineState:overlay_pipeline];
                    [renc setFragmentTexture:job.ov_c atIndex:0];
                    [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                if (job.pov_c && overlay_pipeline) {
                    [renc setRenderPipelineState:overlay_pipeline];
                    [renc setFragmentTexture:job.pov_c atIndex:0];
                    [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                if (fps_overlay_enabled() && fps_hud_pipeline) {
                    struct fps_hud_uniform rhud;
                    fill_fps_hud(&rhud, (float)rvp.width, (float)rvp.height, 0, 1);
                    [renc setRenderPipelineState:fps_hud_pipeline];
                    [renc setVertexBytes:&rhud length:sizeof(rhud) atIndex:0];
                    [renc setFragmentBytes:&rhud length:sizeof(rhud) atIndex:0];
                    [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                }
                [renc endEncoding];
                [cb2 encodeSignalEvent:ap_done_ev value:job.done_val];
                u64 done_v = job.done_val;
                [cb2 addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    if (done.status == MTLCommandBufferStatusError) {
                        bump_shared_event(ap_done_ev, done_v);
                    }
                }];
                track_drawable_gpu(cb2);
                fgp_watch(d_real, 2, job.pace_dt);
                [cb2 presentDrawable:d_real afterMinimumDuration:job.pace_dt];
                [cb2 commit];
            } else if (ap_queue) {
                // Always advance ap_done_ev so ring-slot waits on `queue` never stall.
                id<MTLCommandBuffer> cb_nop = [ap_queue commandBuffer];
                [cb_nop encodeWaitForEvent:ap_ready_ev value:job.ready_val];
                [cb_nop encodeSignalEvent:ap_done_ev value:job.done_val];
                u64 done_v = job.done_val;
                [cb_nop addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    if (done.status == MTLCommandBufferStatusError) {
                        bump_shared_event(ap_done_ev, done_v);
                    }
                }];
                [cb_nop commit];
            }
            job.out_c = nil;
            job.cur_c = nil;
            job.ov_c = nil;
            job.pov_c = nil;
            job.pipe = nil;
        }

        pthread_mutex_lock(&ap_lock);
        ap_working = 0;
        pthread_cond_broadcast(&ap_cv);
        pthread_mutex_unlock(&ap_lock);
    }
    return NULL;
}

static int ap_ensure_started(void)
{
    if (!device) return 0;
    if (!ap_queue) ap_queue = [device newCommandQueue];
    if (!ap_ready_ev) ap_ready_ev = [device newSharedEvent];
    if (!ap_done_ev) ap_done_ev = [device newSharedEvent];
    if (!ap_queue || !ap_ready_ev || !ap_done_ev) return 0;
    pthread_mutex_lock(&ap_lock);
    if (!ap_started) {
        pthread_t th;
        if (pthread_create(&th, NULL, ap_worker_main, NULL) == 0) {
            pthread_detach(th);
            ap_started = 1;
        }
    }
    int ok = ap_started;
    pthread_mutex_unlock(&ap_lock);
    return ok;
}

static void ap_drain(void)
{
    pthread_mutex_lock(&ap_lock);
    while (ap_has_job || ap_working) pthread_cond_wait(&ap_cv, &ap_lock);
    pthread_mutex_unlock(&ap_lock);
}

// Hands a frame to the present worker without waiting for it. While the
// worker is still busy with an earlier frame (typically waiting in
// `nextDrawable`) and has not yet taken the one before this, that stale
// frame is replaced: its interpolated and paced presents are skipped (counted
// as `fg_skipped`) instead of parking the submit thread, which would stall the
// GPU behind our own pacing.
//
// Replacing is only safe while this job's interpolation buffer (already
// committed on `queue`) does not wait for the stale job's `done_val`. It
// waits for `wait_val`, the `done_val` of the job two frames back. If that
// job was itself replaced (two replacements in a row) and the worker has not
// taken anything at or past it, the only job left that can signal
// `wait_val` is this one, and this one's `ready_val` comes from the buffer
// that waits: a cycle on the GPU that ends in a command buffer timeout. So
// replace only when `wait_val <= ap_taken_done`; otherwise wait until the
// worker takes the pending job (no GPU dependency, at most one
// `nextDrawable` timeout). MACBOX_FG_ENQUEUE_BLOCK=1 restores waiting always.
static void ap_enqueue(struct ap_job job)
{
    static int block_cfg = -1;
    if (block_cfg < 0) {
        const char *e = getenv("MACBOX_FG_ENQUEUE_BLOCK");
        block_cfg = e && (!strcmp(e, "1") || !strcasecmp(e, "on") || !strcasecmp(e, "true"));
    }
    pthread_mutex_lock(&ap_lock);
    if (block_cfg) {
        while (ap_has_job) pthread_cond_wait(&ap_cv, &ap_lock);
    } else {
        while (ap_has_job && job.wait_val > ap_taken_done) pthread_cond_wait(&ap_cv, &ap_lock);
    }
    if (ap_has_job) {
        atomic_fetch_add(&fgp_fg_skipped, 1);
    }
    ap_pending = job;
    ap_has_job = 1;
    pthread_cond_broadcast(&ap_cv);
    pthread_mutex_unlock(&ap_lock);
}

struct present_args { u64 frame, refit, texture, overlay, plugin_overlay, ok, width, height, cpu_ns, waited_ns, wait_compute; };
static NTSTATUS present(void *p)
{
    pcore_promote_thread_once();
    struct present_args *a = p;
    @autoreleasepool {
        if (!layer) return 0;
        if (gpu_dead()) { a->ok = 0; return 0; }
        u64 start = now_ns();
        u64 waiting = a->refit >> 1;
        atomic_store(&hud_waiting_pipelines, waiting);
        if (a->refit & 1ull) {
            ap_drain();
            fit_layer();
        }
        u64 asked = now_ns();
        u64 prev_p = atomic_exchange_explicit(&fg_present_prev_ns, asked, memory_order_relaxed);
        u64 ema_us = atomic_load_explicit(&fg_present_ema_us, memory_order_relaxed);
        if (prev_p > 0 && asked > prev_p) {
            u64 dt_us = (asked - prev_p) / 1000;
            if (dt_us > 500000) dt_us = 500000;
            ema_us = (ema_us == 0) ? dt_us : (ema_us * 3 + dt_us) / 4;
            atomic_store_explicit(&fg_present_ema_us, ema_us, memory_order_relaxed);
        }
#if MACBOX_HAVE_MFX_FG
        if (@available(macOS 26.0, *)) {
            if (async_present_enabled() && mfx_fg_enabled && mfx_fg_ok && a->texture
                && !(a->refit & 1ull)
                && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                && !atomic_load_explicit(&fg_snap_cal, memory_order_relaxed)
                && atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                && ap_ensure_started()) {
                id<MTLTexture> asrc = OBJ(a->texture);
                id<MTLRenderPipelineState> apipe = asrc ? make_present_pipeline() : nil;
                if (asrc && apipe) {
                    pthread_mutex_lock(&submit_lock);
                    if (atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                        && fg_depth_r32f && fg_motion_snap) {
                        NSUInteger in_w = fg_snap_w, in_h = fg_snap_h;
                        NSUInteger out_w = asrc.width, out_h = asrc.height;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            asrc.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                            MTLPixelFormatInvalid, asrc.pixelFormat,
                            in_w, in_h, out_w, out_h);
                        MTLTextureUsage col_u = fg ? (MTLTextureUsageShaderRead | fg.colorTextureUsage) : 0;
                        MTLTextureUsage out_u = fg ? (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage) : 0;
                        int prev_matches = fg
                            && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)asrc.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        // `MACBOX_FG_AUTO_UI` (`fg_ui_mode`): interpolate the pre-UI images.
                        int ui_mode = fg_snap_auto ? fg_ui_mode() : 1;
                        int fg_alt = -1;
                        int cur_kind = ui_mode == 0 ? fg_preui_pick(asrc, &fg_alt) : 0;
                        prev_matches = prev_matches && fg_prev_kind == cur_kind
                            && fg_ui_can_interpolate(ui_mode, cur_kind);
                        if (prev_matches) {
                            int slot = (int)(fg_async_seq & 1ull);
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, asrc.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = (slot == 0)
                                ? mfx_ensure_private_tex(
                                    &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                    out_w, out_h, asrc.pixelFormat, out_u, fg_retain)
                                : mfx_ensure_private_tex(
                                    &fg_interp_out2, &fg_out2_w, &fg_out2_h, &fg_out2_fmt, &fg_out2_usage,
                                    out_w, out_h, asrc.pixelFormat, out_u, fg_retain);
                            id<MTLTexture> ov_src = (a->overlay && overlay_pipeline) ? OBJ(a->overlay) : nil;
                            id<MTLTexture> ov_c = nil;
                            if (ov_src) {
                                ov_c = mfx_ensure_private_tex(
                                    &fg_ov_ring[slot], &fg_ov_w[slot], &fg_ov_h[slot],
                                    &fg_ov_fmt[slot], &fg_ov_usage[slot],
                                    ov_src.width, ov_src.height, ov_src.pixelFormat,
                                    MTLTextureUsageShaderRead, fg_retain);
                            }
                            id<MTLTexture> pov_src = (a->plugin_overlay && overlay_pipeline) ? OBJ(a->plugin_overlay) : nil;
                            id<MTLTexture> pov_c = nil;
                            if (pov_src) {
                                pov_c = mfx_ensure_private_tex(
                                    &fg_pov_ring[slot], &fg_pov_w[slot], &fg_pov_h[slot],
                                    &fg_pov_fmt[slot], &fg_pov_usage[slot],
                                    pov_src.width, pov_src.height, pov_src.pixelFormat,
                                    MTLTextureUsageShaderRead, fg_retain);
                            }
                            id<MTLTexture> fin_c = nil, comp_c = nil, zm_c = nil;
                            if (cur_kind) {
                                fin_c = mfx_ensure_private_tex(
                                    &fg_fin_ring[slot], &fg_fin_w[slot], &fg_fin_h[slot], &fg_fin_fmt[slot], &fg_fin_usage[slot],
                                    out_w, out_h, asrc.pixelFormat, MTLTextureUsageShaderRead, fg_retain);
                                comp_c = mfx_ensure_private_tex(
                                    &fg_comp_ring[slot], &fg_comp_w[slot], &fg_comp_h[slot], &fg_comp_fmt[slot], &fg_comp_usage[slot],
                                    out_w, out_h, asrc.pixelFormat, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, fg_retain);
                            } else if (ui_mode == 2) {
                                zm_c = mfx_ensure_private_tex(
                                    &fg_motion_zm, &fg_zm_w, &fg_zm_h, &fg_zm_fmt, &fg_zm_usage,
                                    fg_motion_snap.width, fg_motion_snap.height, fg_motion_snap.pixelFormat,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fg.motionTextureUsage, fg_retain);
                            }
                            if (cur_c && out_c && (!ov_src || ov_c) && (!pov_src || pov_c) && (!cur_kind || (fin_c && comp_c))) {
                                atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
                                fg_preui_clear();
                                if (ui_mode == 0 && !cur_kind) fg_preui_missing++;
                                fg_snap_w = 0;
                                fg_snap_h = 0;
                                commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                fg_update_pace_base(elapsed_s);
                                float dt = (fg_snap_dt > 0.0f && isfinite(fg_snap_dt)) ? fg_snap_dt : (float)elapsed_s;
                                if (dt < 0.004f) dt = 0.004f;
                                if (dt > 0.25f) dt = 0.25f;
                                double pace_dt = fg_pace_hold();

                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;
                                float near_p = (isfinite(fg_snap_near) && fg_snap_near > 0.0f) ? fg_snap_near : 0.1f;
                                float far_p = (isfinite(fg_snap_far) && fg_snap_far > near_p) ? fg_snap_far : 1000.0f;
                                float fov_d = (isfinite(fg_snap_fov) && fg_snap_fov > 0.0f && fg_snap_fov < 180.0f) ? fg_snap_fov : 60.0f;

                                id<MTLCommandBuffer> cb_interp = new_command_buffer(queue, 1, @"fg-interp-async");
                                if (queue_order_event && queue_order_seq > 0) {
                                    order_wait(cb_interp, queue_order_seq);
                                }
                                if (a->wait_compute > 0 && compute_event) {
                                    u64 c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                                    u64 c_wait = a->wait_compute < c_max ? a->wait_compute : c_max;
                                    if (c_wait > 0 && compute_event.signaledValue < c_wait) {
                                        [cb_interp encodeWaitForEvent:compute_event value:c_wait];
                                    }
                                }
                                u64 slot_wait_val = ap_slot_done_val[slot];
                                if (ap_slot_done_val[slot] > 0) {
                                    [cb_interp encodeWaitForEvent:ap_done_ev value:ap_slot_done_val[slot]];
                                }
                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                if (error_info_level() > 0) fg_blit.label = @"fg-blit-async";
                                [fg_blit copyFromTexture:cur_kind ? fg_preui_tex[cur_kind - 1] : asrc sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                if (fin_c) {
                                    [fg_blit copyFromTexture:asrc sourceSlice:0 sourceLevel:0
                                                sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                                   toTexture:fin_c destinationSlice:0 destinationLevel:0
                                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                                }
                                if (ov_src && ov_c) {
                                    [fg_blit copyFromTexture:ov_src sourceSlice:0 sourceLevel:0
                                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                                  sourceSize:MTLSizeMake(ov_src.width, ov_src.height, 1)
                                                   toTexture:ov_c destinationSlice:0 destinationLevel:0
                                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                                }
                                if (pov_src && pov_c) {
                                    [fg_blit copyFromTexture:pov_src sourceSlice:0 sourceLevel:0
                                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                                  sourceSize:MTLSizeMake(pov_src.width, pov_src.height, 1)
                                                   toTexture:pov_c destinationSlice:0 destinationLevel:0
                                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                                }
                                [fg_blit updateFence:fence];
                                [fg_blit endEncoding];
                                if (zm_c && !fg_zm_encode(cb_interp, fg_prev_color, cur_c, fg_motion_snap, zm_c)) zm_c = nil;
                                // The UI mask, and motion with zero motion under it.
                                id<MTLTexture> ui_mv = fg_motion_snap;
                                if (cur_kind)
                                    fg_ui_prepare(cb_interp, fin_c, cur_c, fg_alt >= 0 ? fg_preui_tex[fg_alt] : nil, cur_kind,
                                                  fg_motion_snap, fg.motionTextureUsage, fg_retain, &ui_mv);

                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = fg_depth_r32f;
                                fg.motionTexture = zm_c ? zm_c : ui_mv;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                fg.deltaTime = dt;
                                fg.nearPlane = near_p;
                                fg.farPlane = far_p;
                                fg.fieldOfView = fov_d;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                fg.shouldResetHistory = (fg_need_reset || fg_snap_reset) ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;
                                // The interpolated pre-UI image with the real frame's UI.
                                id<MTLTexture> shown_c = out_c;
                                // An uncomposited pre-UI image would blink the HUD off.
                                if (cur_kind)
                                    shown_c = fg_ui_composite(cb_interp, out_c, fin_c, comp_c) ? comp_c : fin_c;

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "macbox_metal: MetalFX Frame Generation active (async present, world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f%s%s)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)asrc.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            fg_snap_auto ? ", fg auto ui=" : "", fg_snap_auto ? fg_ui_mode_names[ui_mode] : "");
                                }

                                u64 ready_val = ++ap_ready_seq;
                                u64 done_val = ++ap_done_seq;
                                ap_slot_done_val[slot] = done_val;
                                [cb_interp encodeSignalEvent:ap_ready_ev value:ready_val];
                                u64 fg_qseq = queue_order_event ? ++queue_order_seq : 0;
                                if (fg_qseq > 0) order_signal(cb_interp, fg_qseq);

                                [fg_retain addObject:fg];
                                int st_on = stats_enabled();
                                u64 shown = a->frame;
                                double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
                                last_commit_at = committed;
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        gpu_error(done.error);
                                        if (fg_qseq > 0) order_release(fg_qseq);
                                        bump_shared_event(ap_ready_ev, ready_val);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4) {
                                            fprintf(stderr, "macbox_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                            log_encoder_infos(done.error);
                                        }
                                    } else if (done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        fg_note_title_frame(done);
                                        if (st_on) note_gpu_gap(done, "the present of frame", shown, committed, prev_committed);
                                        if (gpu_word) {
                                            u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                            atomic_fetch_add(gpu_word, cb_ns);
                                        }
                                    }
                                }];
                                // Helper textures and buffers made resident after the commit above.
                                commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
                                attach_residency(cb_interp);
                                [cb_interp commit];

                                // 3-slot color ring rotation: prev <- curr <- spare <- old prev.
                                id<MTLTexture> old_prev = fg_prev_color;
                                u64 op_w = fg_prev_w, op_h = fg_prev_h, op_f = fg_prev_fmt, op_u = fg_prev_usage;
                                fg_prev_color = fg_curr_color; fg_prev_w = fg_curr_w; fg_prev_h = fg_curr_h; fg_prev_fmt = fg_curr_fmt; fg_prev_usage = fg_curr_usage;
                                fg_curr_color = fg_spare_color; fg_curr_w = fg_spare_w; fg_curr_h = fg_spare_h; fg_curr_fmt = fg_spare_fmt; fg_curr_usage = fg_spare_usage;
                                fg_spare_color = old_prev; fg_spare_w = op_w; fg_spare_h = op_h; fg_spare_fmt = op_f; fg_spare_usage = op_u;
                                fg_prev_kind = cur_kind;
                                fg_async_seq++;

                                maintain_residency_on_present(a->frame);
                                stats_maybe_report_locked();
                                pthread_mutex_unlock(&submit_lock);

                                struct ap_job job;
                                job.out_c = shown_c;
                                job.cur_c = fin_c ? fin_c : cur_c;
                                job.ov_c = ov_c;
                                job.pov_c = pov_c;
                                job.pipe = apipe;
                                job.ready_val = ready_val;
                                job.done_val = done_val;
                                job.wait_val = slot_wait_val;
                                job.pace_dt = pace_dt;
                                ap_enqueue(job);

                                a->waited_ns = 0;
                                a->width = (u64)layer.drawableSize.width;
                                a->height = (u64)layer.drawableSize.height;
                                a->cpu_ns = now_ns() - start;
                                a->ok = 1;
                                return 0;
                            }
                        }
                    }
                    pthread_mutex_unlock(&submit_lock);
                }
            }
        }
#endif
        ap_drain();
        int inflight = atomic_load_explicit(&fg_inflight_drawables, memory_order_acquire);
        // Steady-state 2x FG commits 2 drawables per frame (interp + paced real), so
        // `inflight == 2` is normal while the previous frame executes on GPU. Allow
        // `inflight == 2` up to 115 ms (~8.7 base FPS) so heavy 85-105 ms scenes keep
        // continuous 2x FG without 1-on/1-off oscillation, while still backing off above
        // 115 ms before `[layer nextDrawable]` blocks the single submit thread long enough
        // to starve the GPU (`gpu_gap`) and trigger AGX downclocking.
        int want_fg = (mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                       && !atomic_load_explicit(&fg_snap_cal, memory_order_relaxed)
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                       && (inflight <= 1 || (inflight == 2 && ema_us < 115000)));
        id<CAMetalDrawable> __attribute__((unused)) drawable_interp = want_fg ? [layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        if (!drawable) {
            drawable_interp = nil;
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        MTLViewport vp;
        MTLScissorRect sc;
        int letterboxed = 0;
        present_fit_rect(src, target, &vp, &sc, &letterboxed);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = src ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        if (pipeline) {
            if (letterboxed) {
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            } else {
                pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            }
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        if (gpu_dead()) {
            pthread_mutex_unlock(&submit_lock);
            a->ok = 0;
            return 0;
        }
        id<MTLTexture> present_src = src;
        int fg_seeded_this_frame = 0;
        int fg_paced_real = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
        id<MTLTexture> fg_seed_src = nil;
        // `MACBOX_FG_AUTO=1` motion calibration (`fg_cal_encode`), before the seed.
        id<MTLTexture> fg_cal_cur = nil, fg_cal_prev = nil, fg_cal_mv = nil;
        if (__builtin_expect(mfx_fg_enabled && mfx_fg_ok, 0)) {
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            fg_snap_w = 0;
            fg_snap_h = 0;
            if (has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                        MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg
                        && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                        MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                        // `MACBOX_FG_AUTO_UI` (`fg_ui_mode`): interpolate the pre-UI images.
                        int ui_mode = fg_snap_auto ? fg_ui_mode() : 1;
                        int fg_alt = -1;
                        int cur_kind = ui_mode == 0 ? fg_preui_pick(src, &fg_alt) : 0;
                        if (ui_mode == 0 && !cur_kind) fg_preui_missing++;
                        id<MTLTexture> cur_src = cur_kind ? fg_preui_tex[cur_kind - 1] : src;
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u
                            && fg_prev_kind == cur_kind;
                        if (!prev_matches || !drawable_interp || !fg_ui_can_interpolate(ui_mode, cur_kind)) {
                            if (prev_matches && fg_snap_auto && atomic_load_explicit(&fg_snap_cal, memory_order_relaxed)) {
                                fg_cal_cur = cur_src;
                                fg_cal_prev = fg_prev_color;
                                fg_cal_mv = fg_motion_snap;
                            }
                            fg_seed_src = cur_src;
                            fg_prev_kind = cur_kind;
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_prev_time_ns = now_ns();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            if (cur_c && out_c) {
                                commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                fg_update_pace_base(elapsed_s);
                                float dt = (fg_snap_dt > 0.0f && isfinite(fg_snap_dt)) ? fg_snap_dt : (float)elapsed_s;
                                if (dt < 0.004f) dt = 0.004f;
                                if (dt > 0.25f) dt = 0.25f;
                                double pace_dt = fg_pace_hold();

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;
                                float near_p = (isfinite(fg_snap_near) && fg_snap_near > 0.0f) ? fg_snap_near : 0.1f;
                                float far_p = (isfinite(fg_snap_far) && fg_snap_far > near_p) ? fg_snap_far : 1000.0f;
                                float fov_d = (isfinite(fg_snap_fov) && fg_snap_fov > 0.0f && fg_snap_fov < 180.0f) ? fg_snap_fov : 60.0f;

                                id<MTLCommandBuffer> cb_interp = new_command_buffer(queue, 1, @"fg-interp-sync");
                                if (queue_order_event && queue_order_seq > 0) {
                                    order_wait(cb_interp, queue_order_seq);
                                }
                                if (a->wait_compute > 0 && compute_event) {
                                    u64 c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                                    u64 c_wait = a->wait_compute < c_max ? a->wait_compute : c_max;
                                    if (c_wait > 0 && compute_event.signaledValue < c_wait) {
                                        [cb_interp encodeWaitForEvent:compute_event value:c_wait];
                                    }
                                }
                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                if (error_info_level() > 0) fg_blit.label = @"fg-blit-sync";
                                [fg_blit copyFromTexture:cur_src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                [fg_blit updateFence:fence];
                                [fg_blit endEncoding];
                                id<MTLTexture> zm_c = nil;
                                if (ui_mode == 2 && !cur_kind) {
                                    zm_c = mfx_ensure_private_tex(
                                        &fg_motion_zm, &fg_zm_w, &fg_zm_h, &fg_zm_fmt, &fg_zm_usage,
                                        fg_motion_snap.width, fg_motion_snap.height, fg_motion_snap.pixelFormat,
                                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fg.motionTextureUsage, fg_retain);
                                    if (zm_c && !fg_zm_encode(cb_interp, fg_prev_color, cur_c, fg_motion_snap, zm_c)) zm_c = nil;
                                }
                                // The UI mask, and motion with zero motion under it.
                                id<MTLTexture> ui_mv = fg_motion_snap;
                                if (cur_kind)
                                    fg_ui_prepare(cb_interp, src, cur_c, fg_alt >= 0 ? fg_preui_tex[fg_alt] : nil, cur_kind,
                                                  fg_motion_snap, fg.motionTextureUsage, fg_retain, &ui_mv);

                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = fg_depth_r32f;
                                fg.motionTexture = zm_c ? zm_c : ui_mv;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
                                // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                fg.deltaTime = dt;
                                fg.nearPlane = near_p;
                                fg.farPlane = far_p;
                                fg.fieldOfView = fov_d;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                fg.shouldResetHistory = (fg_need_reset || fg_snap_reset) ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;
                                // The interpolated pre-UI image with the real frame's UI.
                                id<MTLTexture> shown_c = out_c;
                                if (cur_kind) {
                                    id<MTLTexture> comp_c = mfx_ensure_private_tex(
                                        &fg_comp_ring[0], &fg_comp_w[0], &fg_comp_h[0], &fg_comp_fmt[0], &fg_comp_usage[0],
                                        out_w, out_h, src.pixelFormat, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, fg_retain);
                                    // Keep the full real frame when mask/composite setup fails.
                                    shown_c = comp_c && fg_ui_composite(cb_interp, out_c, src, comp_c) ? comp_c : src;
                                }

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "macbox_metal: MetalFX Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f, drawable=%lux%lu%s%s)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            (unsigned long)drawable_interp.texture.width, (unsigned long)drawable_interp.texture.height,
                                            fg_snap_auto ? ", fg auto ui=" : "", fg_snap_auto ? fg_ui_mode_names[ui_mode] : "");
                                }

                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLViewport ivp;
                                MTLScissorRect isc;
                                int iletterboxed = 0;
                                present_fit_rect(shown_c, itarget, &ivp, &isc, &iletterboxed);
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                if (iletterboxed) {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionClear;
                                    ipass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                                } else {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                                }
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                if (error_info_level() > 0) ienc.label = @"fg-present";
                                [ienc waitForFence:fence beforeStages:MTLRenderStageFragment];
                                if (iletterboxed) {
                                    [ienc setViewport:ivp];
                                    [ienc setScissorRect:isc];
                                }
                                [ienc setRenderPipelineState:pipeline];
                                [ienc setFragmentTexture:shown_c atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                if (a->plugin_overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->plugin_overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                if (fps_overlay_enabled() && fps_hud_pipeline) {
                                    struct fps_hud_uniform ihud;
                                    fill_fps_hud(&ihud, (float)ivp.width, (float)ivp.height, 2, 1);
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc setFragmentBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                [ienc endEncoding];

                                u64 fg_sync_qseq = queue_order_event ? ++queue_order_seq : 0;
                                if (fg_sync_qseq > 0) order_signal(cb_interp, fg_sync_qseq);
                                [fg_retain addObject:fg];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        gpu_error(done.error);
                                        if (fg_sync_qseq > 0) order_release(fg_sync_qseq);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4) {
                                            fprintf(stderr, "macbox_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                            log_encoder_infos(done.error);
                                        }
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                track_drawable_gpu(cb_interp);
                                fgp_watch(drawable_interp, 1, 0.0);
                                [cb_interp presentDrawable:drawable_interp];
                                // Helper textures and buffers made resident after the commit above.
                                commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
                                attach_residency(cb_interp);
                                [cb_interp commit];

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and present the already-copied `cur_c` as the paced real frame
                                // (the title's own image when `cur_c` is its pre-UI image).
                                present_src = cur_kind ? src : cur_c;
                                fg_prev_kind = cur_kind;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;

                                fg_paced_real = 1;
                                fg_pace_dt = pace_dt;
                                drawable_interp = nil;
                            } else {
                                drawable_interp = nil;
                            }
                        }
                    } else {
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h;
                drawable_interp = nil;
#endif
            } else {
                // Frames without a temporal depth/MV snapshot (e.g. menus): reset history.
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_preui_clear();
                fg_need_reset = 1;
                drawable_interp = nil;
            }
        }
        fg_preui_clear();
        id<MTLCommandBuffer> commands = new_command_buffer(queue, 1, @"present");
        if (queue_order_event && queue_order_seq > 0) {
            order_wait(commands, queue_order_seq);
        }
        if (a->wait_compute > 0 && compute_event) {
            u64 c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
            u64 c_wait = a->wait_compute < c_max ? a->wait_compute : c_max;
            if (c_wait > 0 && compute_event.signaledValue < c_wait) {
                [commands encodeWaitForEvent:compute_event value:c_wait];
            }
        }
        int pres_fence_armed = 0;
        if (__builtin_expect(fg_cal_cur != nil, 0)) {
            // First encoder of this command buffer: earlier ones are ordered
            // by `queue_order_event`. It reads `fg_prev_color`, which the seed
            // blit below overwrites, so that blit waits for its `fence` update.
            commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
            pres_fence_armed = fg_cal_encode(commands, fg_cal_cur, fg_cal_prev, fg_cal_mv);
        }
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            if (error_info_level() > 0) sblit.label = @"present-seed-blit";
            if (pres_fence_armed) [sblit waitForFence:fence];
            id<MTLTexture> seed_src = fg_seed_src ? fg_seed_src : present_src;
            [sblit copyFromTexture:seed_src sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(seed_src.width, seed_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
            pres_fence_armed = 1;
        }
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        if (error_info_level() > 0) encoder.label = @"present-render";
        // Cross-CB ordering is handled by `queue_order_event`; only wait on the
        // intra-CB `fence` when `present-seed-blit` ran in this command buffer.
        if (pres_fence_armed) [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
        if (letterboxed) {
            [encoder setViewport:vp];
            [encoder setScissorRect:sc];
        }
        if (pipeline) {
            [encoder setRenderPipelineState:pipeline];
            [encoder setFragmentTexture:present_src atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            if (a->plugin_overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->plugin_overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)vp.width, (float)vp.height, fg_paced_real ? 0 : 1, fg_paced_real);
            [encoder setRenderPipelineState:fps_hud_pipeline];
            [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        [encoder endEncoding];
        u64 pres_qseq = queue_order_event ? ++queue_order_seq : 0;
        if (pres_qseq > 0) order_signal(commands, pres_qseq);
        int st_on = stats_enabled();
        u64 shown = a->frame;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            fg_note_title_frame(done);
            if (st_on && done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime)
                note_gpu_gap(done, "the present of frame", shown, committed, prev_committed);
            if (done.status == MTLCommandBufferStatusError) {
                gpu_error(done.error);
                if (pres_qseq > 0) order_release(pres_qseq);
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4) {
                    fprintf(stderr, "macbox_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                    log_encoder_infos(done.error);
                }
            }
        }];
        track_drawable_gpu(commands);
        fgp_watch(drawable, fg_paced_real ? 2 : 0, fg_paced_real ? fg_pace_dt : 0.0);
        if (mfx_fg_enabled && !fg_paced_real && src && atomic_load_explicit(&fg_prev_ready, memory_order_acquire))
            atomic_fetch_add(&fgp_fg_skipped, 1);
        if (fg_paced_real) {
            [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        } else {
            [commands presentDrawable:drawable];
        }
        attach_residency(commands);
        [commands commit];
        maintain_residency_on_present(a->frame);
        stats_maybe_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu, flags; };
enum { WRAP_RETRIES = 2 };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine's write watch can set pages read-only again on another
        // thread between the lift and the wrap, and newBufferWithBytesNoCopy
        // then refuses the range; lift again and retry.
        lift_readonly(a->va, a->len);
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        for (int k = 1; !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "macbox_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (!b) {
            if (atomic_fetch_add(&wrap_refused_total, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        b.label = WRAP_LABEL;
        // `flags & 1`: lazy residency (`MACBOX_METAL_LAZY_RESIDENCY`) — defer
        // `make_resident_wrap` until GPU work first touches this slice.
        if (!(a->flags & 1)) {
            make_resident_wrap(b);
            // Commit `residency_recent` before returning `b.gpuAddress` so live
            // in-flight shaders reading shared page tables / descriptor heaps
            // never dereference an uncommitted allocation.
            commit_residency_recent_now();
        }
        atomic_fetch_add(&res_wrap_cnt, 1);
        atomic_fetch_add(&res_wrap_bytes, (u64)b.allocatedSize);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, while
        // texture views and typed buffer views have their own indirect resource
        // IDs; keep their residency lifetime separate from parent counters.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        id<MTLTexture> texture = [object conformsToProtocol:@protocol(MTLTexture)] ? object : nil;
        if (texture.parentTexture || texture.buffer) {
            unmake_resident(texture);
        } else if (!from_heap && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            u64 sz = (u64)[(id<MTLAllocation>)object allocatedSize];
            int is_wrap = 0;
            if ([object conformsToProtocol:@protocol(MTLTexture)]) {
                atomic_fetch_sub(&res_stex_cnt, 1);
                atomic_fetch_sub(&res_stex_bytes, sz);
            } else if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                if ([(id<MTLBuffer>)object label] == WRAP_LABEL) {
                    is_wrap = 1;
                    atomic_fetch_sub(&res_wrap_cnt, 1);
                    atomic_fetch_sub(&res_wrap_bytes, sz);
                } else if ([(id<MTLBuffer>)object label] == ON_DEMAND_LABEL) {
                    atomic_fetch_sub(&res_od_cnt, 1);
                    atomic_fetch_sub(&res_od_bytes, sz);
                } else {
                    atomic_fetch_sub(&res_sbuf_cnt, 1);
                    atomic_fetch_sub(&res_sbuf_bytes, sz);
                }
            }
            if (is_wrap) {
                unmake_resident_wrap(object);
            } else {
                unmake_resident(object);
                if (tight_heaps()) {
                    os_unfair_lock_lock(&residency_lock);
                    residency_flush_removals = 1;
                    os_unfair_lock_unlock(&residency_lock);
                }
            }
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            if ((atomic_fetch_add(&heap_releases, 1) & 7) == 7)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from MACBOX_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;
// Apple's libmetalirconverter is not thread-safe across concurrent in-process
// IRCompilerAllocCompileAndLink calls; serialize cold cache-miss conversions.
static pthread_mutex_t msc_compile_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("MACBOX_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(MACBOX_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
            if (!ir.Yield || !ir.GloballyCoherent || !ir.FP64Emulation || !ir.FloatToUnorm || !ir.PayloadReadWA || !ir.ShaderDetection) {
                fprintf(stderr, "macbox_metal: MSC %s missing optional D3DMetal symbols:%s%s%s%s%s%s\n",
                        path ? path : "?",
                        ir.Yield ? "" : " Yield",
                        ir.GloballyCoherent ? "" : " GloballyCoherent",
                        ir.FP64Emulation ? "" : " FP64Emulation",
                        ir.FloatToUnorm ? "" : " FloatToUnorm",
                        ir.PayloadReadWA ? "" : " PayloadReadWA",
                        ir.ShaderDetection ? "" : " ShaderDetection");
            }
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

static int fast_ir_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("MACBOX_METAL_FAST_IR");
        if (v && (!strcmp(v, "nan") || !strcmp(v, "safe"))) {
            mode = 3;
        } else if (v && !strcmp(v, "nobounds_force")) {
            mode = 4;
        } else if (v && !strcmp(v, "nobounds")) {
            // On Apple 7/8/9 GPUs (M1/M2/M3), dropping per-load bounds checks
            // (`nobounds`) corrupts indirect geometry draw counts and renders a
            // black 3D world (issue #78); fall back to `nan` (mode 3) below Apple 10.
            mode = (gpu_family > 0 && gpu_family < 1010) ? 3 : 4;
        } else {
            mode = (v && v[0]) ? atoi(v) : 3;
        }
    }
    return mode;
}

static uint64_t ir_compat_flags(void)
{
    const char *env = getenv("MACBOX_METAL_IR_FLAGS");
    if (env && env[0]) return (uint64_t)strtoull(env, NULL, 0);
    int family = gpu_family;
    int fast = fast_ir_mode();
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32,
    // D3DMetal's 0x80, and 0x600.
    // Bit 0x100 is omitted on Apple 7/8/9 GPUs where it causes flat-colour panels
    // and zeroed deferred lighting/sky HDR outputs.
    uint64_t flags = 1 | 2 | 4 | 16 | 32 | 0x80 | 0x600;
    if (family < 1010) flags |= 8;
    // On Apple 7 (M1 family), LOD bias (bit 8) can cause flat-colour rendering;
    // omit it below Apple 8 unless MACBOX_METAL_EXTRA_FLAGS=1.
    if (family < 1008) {
        const char *extra = getenv("MACBOX_METAL_EXTRA_FLAGS");
        if (!(extra && extra[0] == '1')) flags &= ~(uint64_t)8;
    }
    if (fast == 3) {
        // Safe fast IR (`nan`/`safe`, default): drop loop yield for speed while
        // keeping hardware bounds checks (bit 1) and sample-NaN-to-zero (bit 32)
        // so out-of-bounds tile/edge reads never inject garbage/Inf into HDR
        // bloom or DOF tile classification.
    } else if (fast == 4) {
        // `nobounds`: drop per-load bounds checks (bit 1) while keeping
        // sample-NaN-to-zero (bit 32) so NaNs cannot hang compute loops.
        flags &= ~(uint64_t)1;
    } else if (fast >= 1) {
        flags &= ~(uint64_t)1;
    }
    if (fast == 2) flags &= ~(uint64_t)(2 | 16 | 32);
    return flags;
}

// Programs whose bounds checks stay whatever the level drops (a caller asks for
// it with bit 32 of a compute pipeline's kind), by a hash of their DXIL.
static u64 dxil_hash(u64 dxil, u64 len)
{
    const uint8_t *p = (const uint8_t *)(uintptr_t)dxil;
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h ^ (len * 1099511628211ull);
}
static u64 checked[4096];
static _Atomic int n_checked;
static uint64_t ir_checked(u64 dxil, u64 len)
{
    int n = atomic_load(&n_checked);
    if (!n) return 0;
    u64 h = dxil_hash(dxil, len);
    for (int i = 0; i < n; i++) if (checked[i] == h) return 1;
    return 0;
}

// Inspects the DXBC container's `SFI0` (Shader Feature Info) chunk and returns
// 1 if bit 0 (`SHADER_FEATURE_DOUBLES` / FP64) is set, 0 otherwise.
static int dxil_has_fp64(u64 dxil, u64 len)
{
    if (!dxil || len < 36) return 1;
    const uint8_t *b = (const uint8_t *)(uintptr_t)dxil;
    if (b[0] != 'D' || b[1] != 'X' || b[2] != 'B' || b[3] != 'C') return 1;
    uint32_t parts = 0;
    memcpy(&parts, b + 28, 4);
    if (parts > 64 || (u64)32 + (u64)parts * 4 > len) return 1;
    for (uint32_t i = 0; i < parts; i++) {
        uint32_t off = 0;
        memcpy(&off, b + 32 + i * 4, 4);
        if ((u64)off + 16 > len) continue;
        if (b[off] == 'S' && b[off + 1] == 'F' && b[off + 2] == 'I' && b[off + 3] == '0') {
            uint64_t sfi0 = 0;
            memcpy(&sfi0, b + off + 8, 8);
            return (sfi0 & 1ull) != 0;
        }
    }
    return 0;
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum {
    PLAIN = 0,
    EMULATED_VERTEX = 1,
    EMULATED_GEOMETRY = 2,
    COMPUTE_PLAIN = 3,
    VERTEX_PLAIN = 4,
    FRAGMENT_PLAIN = 5,
};

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, per-shader FP64 emulation, and family workarounds
// for the highest GPU family supported by the device (up to Apple 10).
static void configure(IRCompiler *compiler, uint64_t extra, int need_fp64, int mode)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    int yield = (fast == 0) && (family == 1009 || family == 1010);
    int is_compute = (mode == COMPUTE_PLAIN);
    int is_vertex = (mode == VERTEX_PLAIN);
    int is_fragment = (mode == FRAGMENT_PLAIN);
    uint64_t flags = ir_compat_flags() | extra;
    if (is_compute) {
        flags &= ~(uint64_t)(2 | 8 | 16);
    } else if (is_fragment) {
        // Fragment shaders do not emit clip-space positions (bits 2, 16).
        flags &= ~(uint64_t)(2 | 16);
    } else if (is_vertex) {
        // Plain vertex shaders have no screen-space derivatives for LOD bias (bit 8).
        flags &= ~(uint64_t)8;
    }
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, fast == 2 ? 0 : 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, (fast == 2 || !need_fp64) ? 0 : 1);
    // Keep FloatToUnorm enabled on compute pipelines too: compute post-process,
    // tonemap, and UAV-writing shaders store HDR floats into UNORM targets and
    // need D3D12's NaN -> 0.0 / out-of-range clamp semantics.
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, is_vertex ? 0 : 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, (is_compute || is_vertex || is_fragment) ? 0 : 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    uint64_t flags = ir_compat_flags() | ir_checked(dxil, len);
    if (mode == COMPUTE_PLAIN) {
        flags &= ~(uint64_t)(2 | 8 | 16);
        uint32_t f2u = 1;
        CC_SHA256_Update(&ctx, &f2u, sizeof(f2u));
    } else if (mode == FRAGMENT_PLAIN) flags &= ~(uint64_t)(2 | 16);
    else if (mode == VERTEX_PLAIN) flags &= ~(uint64_t)8;
    CC_SHA256_Update(&ctx, &flags, sizeof(flags));
    int fast = fast_ir_mode();
    if (fast) {
        uint32_t fv = (uint32_t)fast;
        CC_SHA256_Update(&ctx, &fv, sizeof(fv));
    }
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
struct converted_fn {
    __strong id<MTLFunction> fn;
    __strong id<MTLLibrary> lib;
    __strong NSString *entry;
    __strong MTLFunctionConstantValues *constants;
};

static pthread_mutex_t ir_inflight_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ir_inflight_cv = PTHREAD_COND_INITIALIZER;
static NSMutableSet<NSString *> *ir_inflight;
static void ir_inflight_release(NSString *key, int owns)
{
    if (!owns) return;
    pthread_mutex_lock(&ir_inflight_lock);
    [ir_inflight removeObject:key];
    pthread_cond_broadcast(&ir_inflight_cv);
    pthread_mutex_unlock(&ir_inflight_lock);
}

static void ir_cache_put(NSString *key, NSArray *entry_val)
{
    os_unfair_lock_lock(&ir_cache_lock);
    NSUInteger ir_cap = (host_mem_bytes > 0 && host_mem_bytes <= (19ull << 30)) ? 64 : 512;
    if (ir_cache_dir && ir_cache.count >= ir_cap) {
        NSArray *keys = [ir_cache allKeys];
        NSUInteger drop = keys.count / 2;
        for (NSUInteger di = 0; di < drop; di++) [ir_cache removeObjectForKey:keys[di]];
    }
    ir_cache[key] = entry_val;
    os_unfair_lock_unlock(&ir_cache_lock);
}

static id<MTLLibrary> ir_load_file(NSString *path, uint32_t magic, NSString **out_entry, NSString **out_reflected)
{
    NSData *blob = [NSData dataWithContentsOfFile:path];
    if (blob.length < 16) return nil;
    const uint8_t *p = (const uint8_t *)blob.bytes;
    uint32_t h[4];
    memcpy(h, p, 16);
    if (h[0] != magic || (size_t)16 + h[1] + h[2] + h[3] != blob.length || h[1] == 0 || h[3] == 0) return nil;
    NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
    if (!e_str) return nil;
    NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
    dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *lib_err = nil;
    id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
    if (!lib) return nil;
    *out_entry = e_str;
    *out_reflected = j_str;
    return lib;
}

static id<MTLFunction> convert_as_ex(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json, struct converted_fn *out)
{
    if (out) { out->fn = nil; out->lib = nil; out->entry = nil; out->constants = nil; }
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // Single-flight guard: if another worker is already converting this exact
    // `key`, wait for it and reuse its cached MTLLibrary instead of running
    // duplicate MSC conversions.
    int owns_inflight = 0;
    if (!library) {
        pthread_mutex_lock(&ir_inflight_lock);
        if (!ir_inflight) ir_inflight = [NSMutableSet new];
        while ([ir_inflight containsObject:key]) {
            pthread_cond_wait(&ir_inflight_cv, &ir_inflight_lock);
        }
        os_unfair_lock_lock(&ir_cache_lock);
        NSArray *cached2 = ir_cache[key];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (cached2) {
            library = cached2[0];
            entry = cached2[1];
            NSString *r = cached2[2];
            reflected = r.length ? r : nil;
        } else {
            [ir_inflight addObject:key];
            owns_inflight = 1;
        }
        pthread_mutex_unlock(&ir_inflight_lock);
    }

    // 2. On-disk IR cache lookup (primary variant dir, then compiler/hint-independent fallback dirs).
    NSString *ir_name = [key stringByAppendingString:@".ir"];
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:ir_name] : nil;
    if (!library && file_path) {
        id<MTLLibrary> lib = ir_load_file(file_path, IR_MAGIC, &entry, &reflected);
        if (lib) {
            library = lib;
            ir_cache_put(key, @[library, entry, reflected ?: @""]);
        }
    }
    if (!library && ir_fallback_dirs) {
        for (NSString *fb_dir in ir_fallback_dirs) {
            NSString *fb_path = [fb_dir stringByAppendingPathComponent:ir_name];
            id<MTLLibrary> lib = ir_load_file(fb_path, IR_MAGIC, &entry, &reflected);
            if (lib) {
                library = lib;
                ir_cache_put(key, @[library, entry, reflected ?: @""]);
                if (file_path && external_cache_path(file_path)) {
                    (void)link(fb_path.UTF8String, file_path.UTF8String);
                }
                break;
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) {
            ir_inflight_release(key, owns_inflight);
            return nil;
        }
        pthread_mutex_lock(&msc_compile_lock);
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler, ir_checked(dxil, len), dxil_has_fp64(dxil, len), mode);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                pthread_mutex_unlock(&msc_compile_lock);
                ir_inflight_release(key, owns_inflight);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode == EMULATED_VERTEX || mode == EMULATED_GEOMETRY) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                pthread_mutex_unlock(&msc_compile_lock);
                ir_inflight_release(key, owns_inflight);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            pthread_mutex_unlock(&msc_compile_lock);
            ir_inflight_release(key, owns_inflight);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        pthread_mutex_unlock(&msc_compile_lock);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            ir_inflight_release(key, owns_inflight);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            ir_inflight_release(key, owns_inflight);
            return nil;
        }
        ir_cache_put(key, @[library, entry, reflected ?: @""]);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if (external_cache_path(tmp) && external_cache_path(file_path) && [out_blob writeToFile:tmp atomically:NO]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    ir_inflight_release(key, owns_inflight);

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode != EMULATED_VERTEX && mode != EMULATED_GEOMETRY) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        if (function && out) { out->fn = function; out->lib = library; out->entry = entry; out->constants = nil; }
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    if (function && out) { out->fn = function; out->lib = library; out->entry = entry; out->constants = constants; }
    return function;
}

static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    return convert_as_ex(dxil, len, mode, vertex_output, dual, err, errlen, json, NULL);
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as_ex(dxil, len, PLAIN, NULL, 0, err, errlen, json, NULL);
}

#if MACBOX_HAVE_MTL4
API_AVAILABLE(macos(26.0))
static MTL4FunctionDescriptor *mtl4_fn_desc(const struct converted_fn *cf)
{
    if (!cf || !cf->lib || !cf->entry) return nil;
    MTL4LibraryFunctionDescriptor *lf = [MTL4LibraryFunctionDescriptor new];
    lf.library = cf->lib;
    lf.name = cf->entry;
    if (cf->constants) {
        MTL4SpecializedFunctionDescriptor *sf = [MTL4SpecializedFunctionDescriptor new];
        sf.functionDescriptor = lf;
        sf.constantValues = cf->constants;
        return sf;
    }
    return lf;
}
#endif

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(int kind)
{
    return binary_archives_enabled() && kind >= 0 && kind < ARCHIVE_KINDS
        && read_archives_by_kind[kind].count > 0;
}

// The blit option that moves a combined depth-stencil texture's depth
// plane, or its stencil plane, to or from a buffer (Metal refuses such a
// blit without one); none for any other texture.
static MTLBlitOption plane_option(id<MTLTexture> t, int stencil)
{
    switch (t.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return stencil ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
    default:
        return MTLBlitOptionNone;
    }
}

static int is_transient_compiler_error(NSError *error)
{
    if (!error) return 0;
    NSString *desc = error.localizedDescription;
    if (!desc) return 0;
    return ([desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound);
}

// Cap concurrent live Metal compiler XPC requests (archive hits stay unthrottled)
// and serialize transient XPC retries so worker bursts never thundering-herd
// MTLCompilerService into dropping connections or spiking SYS CPU.
static _Atomic int compiler_xpc_cap;
static _Atomic int compiler_xpc_debt;
static int compiler_xpc_user_set;
static dispatch_semaphore_t compiler_xpc_sem(void)
{
    static dispatch_semaphore_t sem;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("MACBOX_METAL_COMPILER_JOBS");
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
        int low_mem = (ws > 0 && ws <= (12ull << 30));
        long def;
        if (prebuild_mode() || prewarm_all_mode()) {
            if (ws > (24ull << 30)) {
                def = (ncpu < 12) ? ncpu : 12;
                if (def < 4) def = 4;
            } else if (!low_mem) {
                def = (ncpu * 3) / 4;
                if (def < 6) def = 6;
                if (def > 10) def = 10;
            } else {
                def = 4;
            }
        } else {
            def = low_mem ? 4 : ((ncpu > 4) ? (ncpu / 2) : 4);
            if (def < 4) def = 4;
            if (def > 8) def = 8;
        }
        long n;
        if (v && v[0]) {
            compiler_xpc_user_set = 1;
            n = strtol(v, NULL, 10);
            if (n < 1) n = 1;
            if (n > 24) n = 24;
        } else {
            n = def;
        }
        atomic_store_explicit(&compiler_xpc_cap, (int)n, memory_order_relaxed);
        sem = dispatch_semaphore_create(n);
    });
    return sem;
}
static pthread_mutex_t compiler_retry_lock = PTHREAD_MUTEX_INITIALIZER;

static void compiler_xpc_release(dispatch_semaphore_t sem)
{
    int d = atomic_load_explicit(&compiler_xpc_debt, memory_order_relaxed);
    while (d > 0) {
        if (atomic_compare_exchange_weak_explicit(&compiler_xpc_debt, &d, d - 1,
                memory_order_acq_rel, memory_order_relaxed)) {
            return;
        }
    }
    dispatch_semaphore_signal(sem);
}

// Called under `compiler_retry_lock`: step down XPC concurrency by 2
// (floor 4 live / 6 prebuild) on transient XPC interrupts without deadlocking.
static void compiler_xpc_note_interrupt(void)
{
    if (compiler_xpc_user_set) return;
    int floor_jobs = (prebuild_mode() || prewarm_all_mode()) ? 6 : 4;
    static int effective_cap;
    if (effective_cap == 0) {
        effective_cap = atomic_load_explicit(&compiler_xpc_cap, memory_order_relaxed);
    }
    if (effective_cap <= floor_jobs) return;
    int drop = (effective_cap - floor_jobs >= 2) ? 2 : (effective_cap - floor_jobs);
    int prev = effective_cap;
    effective_cap -= drop;
    atomic_fetch_add_explicit(&compiler_xpc_debt, drop, memory_order_acq_rel);
    fprintf(stderr, "macbox_metal: compiler XPC interrupt — stepping compiler jobs down %d -> %d\n", prev, effective_cap);
}

static id compile_with_retry(const char *kind_name, NSError **out_error, id (^build)(NSError **))
{
    atomic_fetch_add(&hud_compiles_active, 1);
    dispatch_semaphore_t sem = compiler_xpc_sem();
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    NSError *err = nil;
    id obj = build(&err);
    compiler_xpc_release(sem);
    if (!obj && is_transient_compiler_error(err)) {
        pthread_mutex_lock(&compiler_retry_lock);
        compiler_xpc_note_interrupt();
        // A crashed MTLCompilerService takes a second or two to restart: cover
        // that with capped exponential backoff (~2.5 s worst) instead of giving
        // up after ~300 ms, which negative-cached the pipeline for the session.
        for (int retry = 0; !obj && retry < 5 && is_transient_compiler_error(err); retry++) {
            fprintf(stderr, "macbox_metal: compiler service interrupted; retrying %s pipeline (%d/5)\n", kind_name, retry + 1);
            useconds_t wait = (useconds_t)(100000u << retry);
            if (wait > 1000000u) wait = 1000000u;
            usleep(wait);
            err = nil;
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            obj = build(&err);
            compiler_xpc_release(sem);
        }
        pthread_mutex_unlock(&compiler_retry_lock);
    }
    atomic_store(&hud_last_compile_ns, now_ns());
    atomic_fetch_sub(&hud_compiles_active, 1);
    if (out_error) *out_error = err;
    return obj;
}

static BOOL compile_with_retry_bool(const char *kind_name, NSError **out_error, BOOL (^build)(NSError **))
{
    atomic_fetch_add(&hud_compiles_active, 1);
    dispatch_semaphore_t sem = compiler_xpc_sem();
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    NSError *err = nil;
    BOOL ok = build(&err);
    compiler_xpc_release(sem);
    if (!ok && is_transient_compiler_error(err)) {
        pthread_mutex_lock(&compiler_retry_lock);
        compiler_xpc_note_interrupt();
        for (int retry = 0; !ok && retry < 2 && is_transient_compiler_error(err); retry++) {
            fprintf(stderr, "macbox_metal: compiler service interrupted; retrying %s archive add (%d/2)\n", kind_name, retry + 1);
            usleep((useconds_t)(100000u << retry));
            err = nil;
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            ok = build(&err);
            compiler_xpc_release(sem);
        }
        pthread_mutex_unlock(&compiler_retry_lock);
    }
    atomic_store(&hud_last_compile_ns, now_ns());
    atomic_fetch_sub(&hud_compiles_active, 1);
    if (out_error) *out_error = err;
    return ok;
}

static void prebuild_serialize_detached(int kind, id<MTLBinaryArchive> archive, NSMutableArray<archive_add_block> *unsaved, int count)
{
    if (!archive || count <= 0 || !archive_root) return;
    @autoreleasepool {
        if (atomic_load(&write_shard_idx[kind]) > ARCHIVE_MAX_SHARDS) {
            atomic_fetch_add(&archive_dropped, (u64)count);
            return;
        }
        NSString *tmp = [archive_root stringByAppendingPathComponent:
            [NSString stringWithFormat:@"prebuild-%d.tmp.%d.%llu", kind, (int)getpid(), (u64)(uintptr_t)pthread_self()]];
        if (!external_cache_path(tmp)) {
            archive_warn(&archive_save_failures, "prebuild save", tmp, "path inside the source tree");
            atomic_fetch_add(&archive_dropped, (u64)count);
            return;
        }
        NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
        NSError *err = nil;
        BOOL serialized = [archive serializeToURL:tmp_url error:&err];
        if (!serialized && is_transient_compiler_error(err)) {
            unlink(tmp.UTF8String);
            usleep(200000);
            err = nil;
            serialized = [archive serializeToURL:tmp_url error:&err];
        }
        if (serialized) {
            int idx = atomic_fetch_add(&write_shard_idx[kind], 1);
            if (idx > ARCHIVE_MAX_SHARDS) {
                unlink(tmp.UTF8String);
                atomic_fetch_add(&archive_dropped, (u64)count);
                return;
            }
            NSString *path = archive_shard_path(kind, idx);
            if (!external_cache_path(path)) {
                archive_warn(&archive_save_failures, "prebuild save", path, "path inside the source tree");
                unlink(tmp.UTF8String);
                atomic_fetch_add(&archive_dropped, (u64)count);
                return;
            }
            if (rename(tmp.UTF8String, path.UTF8String) != 0) {
                archive_warn(&archive_rename_failures, "prebuild rename", path, strerror(errno));
                unlink(tmp.UTF8String);
                atomic_fetch_add(&archive_dropped, (u64)count);
                return;
            }
            atomic_fetch_add(&archive_shards_written, 1);
            return;
        }
        unlink(tmp.UTF8String);
        archive_warn(&archive_save_failures, "prebuild serialization", tmp, err.localizedDescription.UTF8String);
        if (!unsaved.count) {
            atomic_fetch_add(&archive_dropped, (u64)count);
            return;
        }
        // Bisect the refused batch into fresh immutable shards using the
        // shared `archive_write_batch` path (same as normal runtime saves).
        if (unsaved.count == 1) {
            atomic_fetch_add(&archive_dropped, 1);
            return;
        }
        NSMutableArray<archive_add_block> *requeue = [NSMutableArray new];
        int transient = 0;
        NSUInteger half = unsaved.count / 2;
        archive_write_batch(kind, [unsaved subarrayWithRange:NSMakeRange(0, half)], 0, requeue, &transient);
        archive_write_batch(kind, [unsaved subarrayWithRange:NSMakeRange(half, unsaved.count - half)], 0, requeue, &transient);
        if (requeue.count) {
            atomic_fetch_add(&archive_dropped, requeue.count);
        }
    }
}

static BOOL prebuild_archive_add(int kind, const char *kind_name,
                                 BOOL (^add_fn)(id<MTLBinaryArchive>, NSError **), NSError **out_error)
{
    if (!prebuild_slots_inited) return NO;
    uint32_t start = atomic_fetch_add(&prebuild_rr[kind], 1) % PREBUILD_SLOTS;
    struct prebuild_slot *s = NULL;
    for (int i = 0; i < PREBUILD_SLOTS; i++) {
        struct prebuild_slot *cand = &prebuild_slots[kind][(start + (uint32_t)i) % PREBUILD_SLOTS];
        if (pthread_mutex_trylock(&cand->lock) == 0) {
            s = cand;
            break;
        }
    }
    if (!s) {
        s = &prebuild_slots[kind][start];
        pthread_mutex_lock(&s->lock);
    }
    NSError *err = nil;
    if (!s->archive) {
        s->archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
        if (!s->archive) {
            pthread_mutex_unlock(&s->lock);
            if (out_error) *out_error = err;
            return NO;
        }
    }
    BOOL ok = compile_with_retry_bool(kind_name, &err, ^BOOL(NSError **e) {
        return add_fn(s->archive, e);
    });
    if (!ok) {
        pthread_mutex_unlock(&s->lock);
        if (out_error) *out_error = err;
        return NO;
    }
    if (!s->unsaved) s->unsaved = [NSMutableArray new];
    BOOL (^copied_add)(id<MTLBinaryArchive>, NSError **) = [add_fn copy];
    [s->unsaved addObject:[^(id<MTLBinaryArchive> wa, NSString *wp) {
        (void)wp;
        NSError *e = nil;
        copied_add(wa, &e);
    } copy]];
    s->count++;
    id<MTLBinaryArchive> done_archive = nil;
    NSMutableArray<archive_add_block> *done_unsaved = nil;
    int done_count = 0;
    if (s->count >= PREBUILD_SHARD_PIPELINES) {
        done_archive = s->archive;
        done_unsaved = s->unsaved;
        done_count = s->count;
        s->archive = nil;
        s->unsaved = nil;
        s->count = 0;
    }
    pthread_mutex_unlock(&s->lock);
    if (done_archive) {
        prebuild_serialize_detached(kind, done_archive, done_unsaved, done_count);
    }
    return YES;
}

static void prebuild_flush_all_slots(void)
{
    if (!prebuild_slots_inited) return;
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        for (int i = 0; i < PREBUILD_SLOTS; i++) {
            struct prebuild_slot *s = &prebuild_slots[kind][i];
            pthread_mutex_lock(&s->lock);
            id<MTLBinaryArchive> done_archive = s->archive;
            NSMutableArray<archive_add_block> *done_unsaved = s->unsaved;
            int done_count = s->count;
            s->archive = nil;
            s->unsaved = nil;
            s->count = 0;
            pthread_mutex_unlock(&s->lock);
            if (done_archive && done_count > 0) {
                prebuild_serialize_detached(kind, done_archive, done_unsaved, done_count);
            }
        }
    }
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind >> 32) {
        static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
        os_unfair_lock_lock(&lock);
        int n = atomic_load(&n_checked);
        if (n < 4096 && !ir_checked(a->dxil, a->len)) {
            checked[n] = dxil_hash(a->dxil, a->len);
            atomic_store(&n_checked, n + 1);
        }
        os_unfair_lock_unlock(&lock);
        a->kind &= 0xffffffff;
    }
    if (a->kind != 0 && a->kind != 100) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        struct converted_fn cfn = {0};
        id<MTLFunction> function = nil;
        if (a->kind == 0) {
            NSString *json = nil;
            function = convert_as_ex(a->dxil, a->len, COMPUTE_PLAIN, NULL, 0, a->err, sizeof(a->err), &json, &cfn);
            a->convert_us = (now_ns() - t) / 1000;
            if (!function) return 0;
            three(json, "tg_size", &a->threads_x);
        } else {
            NSString *src = [[NSString alloc] initWithBytes:(const void *)(uintptr_t)a->dxil
                                                     length:(NSUInteger)a->len
                                                   encoding:NSUTF8StringEncoding];
            if (!src) {
                SAY(a->err, "msl: invalid UTF-8 source");
                return 0;
            }
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_2;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            // Direct MSL has an instant DXIL fallback in the caller: run a single
            // attempt under compiler_xpc_sem (no 2x retry loop on XPC interrupts).
            atomic_fetch_add(&hud_compiles_active, 1);
            dispatch_semaphore_t sem = compiler_xpc_sem();
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            NSError *lerr = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&lerr];
            compiler_xpc_release(sem);
            atomic_store(&hud_last_compile_ns, now_ns());
            atomic_fetch_sub(&hud_compiles_active, 1);
            a->convert_us = (now_ns() - t) / 1000;
            if (!lib) {
                const char *desc = lerr.localizedDescription.UTF8String ?: "?";
                const char *ep = strstr(desc, "error:");
                SAY(a->err, "msl compile: %s", ep ? ep : desc);
                return 0;
            }
            function = [lib newFunctionWithName:@"main_cs"];
            if (!function) {
                SAY(a->err, "msl: missing entry point main_cs");
                return 0;
            }
            cfn.fn = function;
            cfn.lib = lib;
            cfn.entry = @"main_cs";
            cfn.constants = nil;
        }
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        u64 tx = a->threads_x, ty = a->threads_y ? a->threads_y : 1, tz = a->threads_z ? a->threads_z : 1;
        u64 cthreads = tx * ty * tz;
        int mtl4_transient_fail = 0;
#if MACBOX_HAVE_MTL4
        if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_COMPUTE][0]) {
            if (@available(macOS 26.0, *)) {
                MTL4ComputePipelineDescriptor *d4 = [MTL4ComputePipelineDescriptor new];
                d4.computeFunctionDescriptor = mtl4_fn_desc(&cfn);
                if (cthreads > 0 && cthreads <= 1024) {
                    d4.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
                    if ((cthreads & 31) == 0) d4.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                apply_compute_hints(d4, tx, ty, tz, a->kind == 0);
                int has_arc = use_mtl4_archive_kind(ARCHIVE_KIND_COMPUTE);
                if (has_arc) pipeline = mtl4_lookup_compute_archive(d4);
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (has_arc) atomic_fetch_add(&archive_misses, 1);
                    MTL4CompilerTaskOptions *opts4 = nil;
                    if (has_arc) {
                        opts4 = [MTL4CompilerTaskOptions new];
                        opts4.lookupArchives = read_mtl4_archives_by_kind[ARCHIVE_KIND_COMPUTE];
                    }
                    __block int compiled_slot = 0;
                    __block u64 dirty_after = 0;
                    pipeline = compile_with_retry("compute-mtl4", &error, ^id(NSError **e) {
                        int s = mtl4_acquire_slot_rdlock(ARCHIVE_KIND_COMPUTE);
                        id<MTL4Compiler> comp4 = mtl4_compilers[ARCHIVE_KIND_COMPUTE][s];
                        id<MTLComputePipelineState> pso = [comp4 newComputePipelineStateWithDescriptor:d4 compilerTaskOptions:opts4 error:e];
                        if (pso && mtl4_serializers[ARCHIVE_KIND_COMPUTE][s]) {
                            compiled_slot = s;
                            dirty_after = atomic_fetch_add_explicit(&mtl4_slot_dirty[ARCHIVE_KIND_COMPUTE][s], 1, memory_order_acq_rel) + 1;
                        }
                        pthread_rwlock_unlock(&mtl4_slot_rwlock[ARCHIVE_KIND_COMPUTE][s]);
                        return pso;
                    });
                    if (pipeline) {
                        if (dirty_after) schedule_mtl4_archive_flush(ARCHIVE_KIND_COMPUTE, compiled_slot, dirty_after);
                    } else if (is_transient_compiler_error(error)) {
                        mtl4_transient_fail = 1;
                    } else {
                        static _Atomic u64 mtl4_c_fb;
                        if (atomic_fetch_add(&mtl4_c_fb, 1) < 8)
                            fprintf(stderr, "macbox_metal: MTL4Compiler compute failed (%s); falling back to Metal 3\n",
                                    error.localizedDescription.UTF8String ?: "?");
                        error = nil;
                    }
                }
            }
        }
#endif
        if (!pipeline && !mtl4_transient_fail) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = function;
            if (a->kind != 0) {
                cd.buffers[0].mutability = MTLMutabilityImmutable;
                cd.buffers[1].mutability = MTLMutabilityImmutable;
                cd.buffers[2].mutability = MTLMutabilityImmutable;
            }
            if (cthreads > 0 && cthreads <= 1024) {
                cd.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
                if ((cthreads & 31) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            }
            apply_compute_hints(cd, tx, ty, tz, a->kind == 0);
            if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_COMPUTE)) {
                cd.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_COMPUTE];
                pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            }
            if (pipeline) {
                atomic_fetch_add(&archive_hits, 1);
            } else {
                if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_COMPUTE)) atomic_fetch_add(&archive_misses, 1);
                cd.binaryArchives = nil;
                if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled()) {
                    if (!prebuild_archive_add(ARCHIVE_KIND_COMPUTE, "compute",
                        ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                            return [wa addComputePipelineFunctionsWithDescriptor:cd error:e];
                        }, &error)) {
                        SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                        return 0;
                    }
                    a->build_us = (now_ns() - t) / 1000;
                    a->handle = 0;
                    a->ok = 1;
                    return 0;
                }
                pipeline = compile_with_retry("compute", &error, ^id(NSError **e) {
                    return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:e];
                });
                if (pipeline && !mtl4_compiler_active) {
                    enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                        NSError *e = nil;
                        if (![wa addComputePipelineFunctionsWithDescriptor:cd error:&e]) archive_warn(&archive_add_failures, "compute pipeline registration", wp, e.localizedDescription.UTF8String);
                    });
                }
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        if (mtl4_compiler_active && prebuild_mode()) {
            a->handle = 0;
            a->ok = 1;
            return 0;
        }
        a->handle = hand_out(pipeline);
        if (stats_enabled() >= 2 || error_info_level() > 0) {
            gprof_note_cpipe(a->handle, (const uint8_t *)(uintptr_t)a->dxil, a->len,
                             a->threads_x, a->threads_y, a->threads_z);
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
// One SIMD group per batch, preserving order across and within tiles.
// Per-job mesh & fragment buffer bindings (GPU addresses) encoded into each
// ICB slot when `inheritBuffers = NO`, allowing adjacent mesh draws with
// distinct K_ARGS to share one `executeCommandsInBuffer:` call.
struct mesh_icb_bind {
    u64 m0, m1, m2;
    u64 f0, f1, f2;
};

// The range is written on the GPU. Slots past its end are never executed.
// MeshJob overlays clamp_job: mesh jobs do not use widest, vertices or
// min_vertices.
static const char *MESH_ICB_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Commands { command_buffer list [[id(0)]]; };\n"
    "struct MeshJob {\n"
    "    ulong input, count;\n"
    "    uint offset, kind, stride, records, counted, xy, z, first;\n"
    "};\n"
    "struct MeshBind {\n"
    "    ulong m0, m1, m2, f0, f1, f2;\n"
    "};\n"
    "kernel void encode_mesh(device const MeshJob *jobs [[buffer(0)]],\n"
    "                        device uchar *base [[buffer(1)]],\n"
    "                        constant Commands &commands [[buffer(2)]],\n"
    "                        constant uint &single [[buffer(3)]],\n"
    "                        device const MeshBind *binds [[buffer(4)]],\n"
    "                        uint tid [[thread_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_simdgroup]]) {\n"
    "    uint ji = single ? tid : tid / 32;\n"
    "    MeshJob r = jobs[ji];\n"
    "    if (r.kind != 3 || !r.first) return;\n"
    "    uint start = r.first - 1, n = 0;\n"
    "    device const uint *xyz = (device const uint *)(base + r.offset);\n"
    "    uint3 threads = uint3(r.xy & 65535u, r.xy >> 16, r.z);\n"
    "    MeshBind b = binds[ji];\n"
    "    if (r.records == 1) {\n"
    "        if (!single && lane) return;\n"
    "        uint x = xyz[0];\n"
    "        render_command cmd(commands.list, start);\n"
    "        cmd.reset();\n"
    "        if (x) {\n"
    "            if (b.m0) cmd.set_mesh_buffer((device const void *)b.m0, 0);\n"
    "            if (b.m1) cmd.set_mesh_buffer((device const void *)b.m1, 1);\n"
    "            if (b.m2) cmd.set_mesh_buffer((device const void *)b.m2, 2);\n"
    "            if (b.f0) cmd.set_fragment_buffer((device const void *)b.f0, 0);\n"
    "            if (b.f1) cmd.set_fragment_buffer((device const void *)b.f1, 1);\n"
    "            if (b.f2) cmd.set_fragment_buffer((device const void *)b.f2, 2);\n"
    "            cmd.draw_mesh_threadgroups(uint3(x, 1, 1), uint3(1), threads);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    for (uint i = 0; i < r.records; i += 32) {\n"
    "        uint x = i + lane < r.records ? xyz[(i + lane) * 3] : 0;\n"
    "        uint live = x != 0;\n"
    "        uint pos = simd_prefix_exclusive_sum(live);\n"
    "        if (live) {\n"
    "            render_command cmd(commands.list, start + n + pos);\n"
    "            cmd.reset();\n"
    "            if (b.m0) cmd.set_mesh_buffer((device const void *)b.m0, 0);\n"
    "            if (b.m1) cmd.set_mesh_buffer((device const void *)b.m1, 1);\n"
    "            if (b.m2) cmd.set_mesh_buffer((device const void *)b.m2, 2);\n"
    "            if (b.f0) cmd.set_fragment_buffer((device const void *)b.f0, 0);\n"
    "            if (b.f1) cmd.set_fragment_buffer((device const void *)b.f1, 1);\n"
    "            if (b.f2) cmd.set_fragment_buffer((device const void *)b.f2, 2);\n"
    "            cmd.draw_mesh_threadgroups(uint3(x, 1, 1), uint3(1), threads);\n"
    "        }\n"
    "        n += simd_sum(live);\n"
    "    }\n"
    "    if (lane == 0) *(device uint2 *)(base + r.offset - 16) = uint2(start, n);\n"
    "}\n";

static u64 mesh_icb_min_batch(void)
{
    static u64 min_batch = 0;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("MACBOX_METAL_MESH_ICB");
        int n = v ? atoi(v) : 0;
        min_batch = n >= 2 ? (u64)n : (n == 1 ? 2ull : 0ull);
    });
    return min_batch;
}

static id<MTLComputePipelineState> mesh_icb_pipeline(void)
{
    static dispatch_once_t once;
    static id<MTLComputePipelineState> pipeline;
    dispatch_once(&once, ^{
        if (!mesh_icb_min_batch()) return;
        if (![device supportsFamily:MTLGPUFamilyApple7] || device.argumentBuffersSupport != MTLArgumentBuffersTier2) {
            fprintf(stderr, "macbox_metal: mesh ICB unavailable on this device\n");
            return;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(MESH_ICB_SOURCE) options:nil error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"encode_mesh"];
        if (fn) pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (pipeline.threadExecutionWidth != 32) pipeline = nil;
        if (!pipeline) fprintf(stderr, "macbox_metal: mesh ICB unavailable: %s\n",
                               error.localizedDescription.UTF8String ?: "unsupported SIMD width");
    });
    return pipeline;
}

// Only plain mesh draws share every binding across records. Geometry
// emulation changes its object and mesh arguments on every draw.
static int mesh_icb_job(const u64 *o)
{
    return o[0] == 3 && o[1] && o[4] && o[4] <= 16384 &&
        o[8] && o[8] <= 1024 && o[9] && o[9] <= 1024 && o[10] && o[10] <= 1024;
}

// Called under the submit lock. Reuse an ICB only with the corresponding
// completed scratch slot. Cap total retained command capacity across slots.
static id<MTLIndirectCommandBuffer> mesh_icb_for_slot(int slot, u64 records)
{
    static id<MTLIndirectCommandBuffer> pool[32];
    static u64 capacity[32], total;
    if (slot < 0 || !records || records > 16384) return nil;
    if (capacity[slot] < records) {
        u64 want = (records + 255) & ~255ull;
        if (total - capacity[slot] + want > 65536) return nil;
        MTLIndirectCommandBufferDescriptor *desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes = MTLIndirectCommandTypeDrawMeshThreadgroups;
        desc.inheritPipelineState = YES;
        desc.inheritBuffers = NO;
        desc.maxMeshBufferBindCount = 3;
        desc.maxFragmentBufferBindCount = 3;
        id<MTLIndirectCommandBuffer> icb = [device newIndirectCommandBufferWithDescriptor:desc
            maxCommandCount:want options:MTLResourceStorageModePrivate];
        if (!icb) return nil;
        total = total - capacity[slot] + want;
        capacity[slot] = want;
        pool[slot] = icb;
    }
    return pool[slot];
}

// A guest can reuse an RGB10A2 pipeline with an RG11B10 or RGBA8 RTV.
// Metal encodes fragment outputs according to the pipeline's attachment format.
static char rgb10_descriptor_key, rg11_pipeline_key, rgba8_pipeline_key;
static id<MTLRenderPipelineState> pipeline_for_color_target(id<MTLRenderPipelineState> original, MTLPixelFormat format)
{
    id descriptor = objc_getAssociatedObject(original, &rgb10_descriptor_key);
    if (!descriptor) return original;
    const void *key = format == MTLPixelFormatRG11B10Float ? &rg11_pipeline_key : &rgba8_pipeline_key;
    id cached = objc_getAssociatedObject(original, key);
    if (cached) return cached;
    @synchronized (original) {
        cached = objc_getAssociatedObject(original, key);
        if (!cached) {
            NSError *error = nil;
            id<MTLRenderPipelineState> variant;
            if ([descriptor isKindOfClass:MTLRenderPipelineDescriptor.class]) {
                MTLRenderPipelineDescriptor *d = [descriptor copy];
                d.colorAttachments[0].pixelFormat = format;
                d.binaryArchives = nil;
                variant = compile_with_retry("render color-format variant", &error, ^id(NSError **e) {
                    return [device newRenderPipelineStateWithDescriptor:d error:e];
                });
            } else {
                MTLMeshRenderPipelineDescriptor *d = [descriptor copy];
                d.colorAttachments[0].pixelFormat = format;
                d.binaryArchives = nil;
                variant = compile_with_retry("mesh color-format variant", &error, ^id(NSError **e) {
                    return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                });
            }
            if (!variant) {
                fprintf(stderr, "macbox_metal: color pipeline variant (format %lu): %s\n", (unsigned long)format, error.localizedDescription.UTF8String ?: "unavailable");
                return nil;
            }
            cached = variant;
            objc_setAssociatedObject(original, key, cached, OBJC_ASSOCIATION_RETAIN);
        }
    }
    return cached;
}

#if MACBOX_HAVE_MTL4
API_AVAILABLE(macos(26.0))
static void mtl4_fill_color_attachments(MTL4RenderPipelineColorAttachmentDescriptorArray *colors, const struct graphics_args *a)
{
    for (int i = 0; i < 8; i++) {
        if (!a->colors[i]) continue;
        MTL4RenderPipelineColorAttachmentDescriptor *c = colors[i];
        u64 b = a->blend[i];
        c.pixelFormat = (MTLPixelFormat)a->colors[i];
        c.blendingState = (b & 1) ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
        c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
        c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
        c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
        c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
        c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
        c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
        c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
    }
}

API_AVAILABLE(macos(26.0))
static id<MTLRenderPipelineState> mtl4_build_render_pipeline(int archive_kind, const char *label, MTL4PipelineDescriptor *d4, NSError **out_err)
{
    id<MTLRenderPipelineState> pipeline = nil;
    int has_arc = use_mtl4_archive_kind(archive_kind);
    if (has_arc) pipeline = mtl4_lookup_render_archive(archive_kind, d4);
    if (pipeline) {
        atomic_fetch_add(&archive_hits, 1);
        return pipeline;
    }
    if (has_arc) atomic_fetch_add(&archive_misses, 1);
    MTL4CompilerTaskOptions *opts4 = nil;
    if (has_arc) {
        opts4 = [MTL4CompilerTaskOptions new];
        opts4.lookupArchives = read_mtl4_archives_by_kind[archive_kind];
    }
    NSError *err = nil;
    __block int compiled_slot = 0;
    __block u64 dirty_after = 0;
    pipeline = compile_with_retry(label, &err, ^id(NSError **e) {
        int s = mtl4_acquire_slot_rdlock(archive_kind);
        id<MTL4Compiler> comp4 = mtl4_compilers[archive_kind][s];
        id<MTLRenderPipelineState> pso = [comp4 newRenderPipelineStateWithDescriptor:d4 compilerTaskOptions:opts4 error:e];
        if (pso && mtl4_serializers[archive_kind][s]) {
            compiled_slot = s;
            dirty_after = atomic_fetch_add_explicit(&mtl4_slot_dirty[archive_kind][s], 1, memory_order_acq_rel) + 1;
        }
        pthread_rwlock_unlock(&mtl4_slot_rwlock[archive_kind][s]);
        return pso;
    });
    if (pipeline) {
        if (dirty_after) schedule_mtl4_archive_flush(archive_kind, compiled_slot, dirty_after);
    } else if (is_transient_compiler_error(err)) {
        if (out_err) *out_err = err;
    } else {
        static _Atomic u64 mtl4_g_fb;
        if (atomic_fetch_add(&mtl4_g_fb, 1) < 8)
            fprintf(stderr, "macbox_metal: MTL4Compiler %s failed (%s); falling back to Metal 3\n",
                    label, err.localizedDescription.UTF8String ?: "?");
        if (out_err) *out_err = err;
    }
    return pipeline;
}
#endif

static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        struct converted_fn first_fn = {0}, geom_fn = {0}, frag_fn = {0};
        id<MTLFunction> first = a->kind == 3
            ? convert_as_ex(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL, &first_fn)
            : convert_as_ex(a->first, a->first_len, a->kind == 1 ? VERTEX_PLAIN : PLAIN, NULL, 0, a->err, sizeof(a->err), &json, &first_fn);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as_ex(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json, &geom_fn)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as_ex(a->fragment, a->fragment_len, FRAGMENT_PLAIN, NULL, dual, a->err, sizeof(a->err), NULL, &frag_fn) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id descriptor = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLVertexDescriptor *vdesc = nil;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    vdesc = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = vdesc.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = vdesc.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                }
#if MACBOX_HAVE_MTL4
                if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_RENDER][0]) {
                    if (@available(macOS 26.0, *)) {
                        MTL4RenderPipelineDescriptor *d4 = [MTL4RenderPipelineDescriptor new];
                        d4.vertexFunctionDescriptor = mtl4_fn_desc(&first_fn);
                        d4.fragmentFunctionDescriptor = fragment ? mtl4_fn_desc(&frag_fn) : nil;
                        mtl4_fill_color_attachments(d4.colorAttachments, a);
                        d4.rasterSampleCount = a->samples ? a->samples : 1;
                        d4.alphaToCoverageState = a->alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
                        d4.rasterizationEnabled = YES;
                        d4.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                        if (vdesc) d4.vertexDescriptor = vdesc;
                        int mtl4_transient_fail = 0;
                        pipeline = mtl4_build_render_pipeline(ARCHIVE_KIND_RENDER, "render-mtl4", d4, &error);
                        if (pipeline && prebuild_mode()) {
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        if (!pipeline && is_transient_compiler_error(error)) mtl4_transient_fail = 1;
                        else if (!pipeline) error = nil;
                        if (mtl4_transient_fail) {
                            a->build_us = (now_ns() - t) / 1000;
                            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                            return 0;
                        }
                    }
                }
#endif
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                descriptor = d;
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                if (vdesc) d.vertexDescriptor = vdesc;
                if (!pipeline) {
                    if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_RENDER)) {
                        d.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_RENDER];
                        pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    }
                    if (pipeline) {
                        atomic_fetch_add(&archive_hits, 1);
                    } else {
                        if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_RENDER)) atomic_fetch_add(&archive_misses, 1);
                        d.binaryArchives = nil;
                        // Depth-only / zero-color / write-masked-out render pipelines (fragment == nil,
                        // no color targets, or all color write masks 0) stay out of the archive;
                        // they compile fast on demand.
                        int has_color = 0;
                        for (int ci = 0; ci < 8; ci++) if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) has_color = 1;
                        if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled() && fragment && has_color) {
                            if (!prebuild_archive_add(ARCHIVE_KIND_RENDER, "render",
                                ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                                    return [wa addRenderPipelineFunctionsWithDescriptor:d error:e];
                                }, &error)) {
                                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                                return 0;
                            }
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        pipeline = compile_with_retry("render", &error, ^id(NSError **e) {
                            return [device newRenderPipelineStateWithDescriptor:d error:e];
                        });
                        if (pipeline && fragment && has_color && !mtl4_compiler_active) {
                            enqueue_archive_add(ARCHIVE_KIND_RENDER, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                                NSError *e = nil;
                                if (![wa addRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "render pipeline registration", wp, e.localizedDescription.UTF8String);
                            });
                        }
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                u64 mx = a->threads[0], my = a->threads[1] ? a->threads[1] : 1, mz = a->threads[2] ? a->threads[2] : 1;
                u64 threads = mx * my * mz;
#if MACBOX_HAVE_MTL4
                if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_MESH][0]) {
                    if (@available(macOS 26.0, *)) {
                        MTL4MeshRenderPipelineDescriptor *d4 = [MTL4MeshRenderPipelineDescriptor new];
                        d4.meshFunctionDescriptor = mtl4_fn_desc(&first_fn);
                        d4.fragmentFunctionDescriptor = fragment ? mtl4_fn_desc(&frag_fn) : nil;
                        mtl4_fill_color_attachments(d4.colorAttachments, a);
                        d4.rasterSampleCount = a->samples ? a->samples : 1;
                        d4.alphaToCoverageState = a->alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
                        d4.rasterizationEnabled = YES;
                        if (threads) {
                            d4.maxTotalThreadsPerMeshThreadgroup = threads;
                            if ((threads & 31) == 0) d4.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                            apply_mesh_req_tpg(d4, mx, my, mz);
                        }
                        int mtl4_transient_fail = 0;
                        pipeline = mtl4_build_render_pipeline(ARCHIVE_KIND_MESH, "mesh-mtl4", d4, &error);
                        if (pipeline && prebuild_mode()) {
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        if (!pipeline && is_transient_compiler_error(error)) mtl4_transient_fail = 1;
                        else if (!pipeline) error = nil;
                        if (mtl4_transient_fail) {
                            a->build_us = (now_ns() - t) / 1000;
                            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                            return 0;
                        }
                    }
                }
#endif
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                descriptor = d;
                d.meshFunction = first;
                d.supportIndirectCommandBuffers = mesh_icb_pipeline() != nil;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (threads) {
                    d.maxTotalThreadsPerMeshThreadgroup = threads;
                    if ((threads & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                    apply_mesh_req_tpg(d, mx, my, mz);
                }
                if (!pipeline) {
                    if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_MESH)) {
                        d.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_MESH];
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    }
                    if (pipeline) {
                        atomic_fetch_add(&archive_hits, 1);
                    } else {
                        if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_MESH)) atomic_fetch_add(&archive_misses, 1);
                        d.binaryArchives = nil;
                        int has_color = 0;
                        for (int ci = 0; ci < 8; ci++) if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) has_color = 1;
                        if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled() && fragment && has_color) {
                            if (!prebuild_archive_add(ARCHIVE_KIND_MESH, "mesh",
                                ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                                    return [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:e];
                                }, &error)) {
                                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                                return 0;
                            }
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        pipeline = compile_with_retry("mesh", &error, ^id(NSError **e) {
                            return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                        });
                        if (!pipeline && d.supportIndirectCommandBuffers) {
                            // Keep the ordinary draw path for incompatible pipelines.
                            d.supportIndirectCommandBuffers = NO;
                            pipeline = compile_with_retry("mesh", &error, ^id(NSError **e) {
                                return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                            });
                        }
                        if (pipeline && fragment && has_color && !mtl4_compiler_active) {
                            enqueue_archive_add(ARCHIVE_KIND_MESH, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                                NSError *e = nil;
                                if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "mesh pipeline registration", wp, e.localizedDescription.UTF8String);
                            });
                        }
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
#if MACBOX_HAVE_MTL4
                if (mtl4_compiler_active && mtl4_compilers[ARCHIVE_KIND_GEOM][0]) {
                    if (@available(macOS 26.0, *)) {
                        MTL4MeshRenderPipelineDescriptor *d4 = [MTL4MeshRenderPipelineDescriptor new];
                        d4.objectFunctionDescriptor = mtl4_fn_desc(&first_fn);
                        d4.meshFunctionDescriptor = mtl4_fn_desc(&geom_fn);
                        d4.fragmentFunctionDescriptor = fragment ? mtl4_fn_desc(&frag_fn) : nil;
                        mtl4_fill_color_attachments(d4.colorAttachments, a);
                        d4.rasterSampleCount = a->samples ? a->samples : 1;
                        d4.alphaToCoverageState = a->alpha_to_coverage ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
                        d4.rasterizationEnabled = YES;
                        int mtl4_transient_fail = 0;
                        pipeline = mtl4_build_render_pipeline(ARCHIVE_KIND_GEOM, "geom-mtl4", d4, &error);
                        if (pipeline && prebuild_mode()) {
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        if (!pipeline && is_transient_compiler_error(error)) mtl4_transient_fail = 1;
                        else if (!pipeline) error = nil;
                        if (mtl4_transient_fail) {
                            a->build_us = (now_ns() - t) / 1000;
                            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                            return 0;
                        }
                    }
                }
#endif
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                descriptor = d;
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (!pipeline) {
                    if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_GEOM)) {
                        d.binaryArchives = read_archives_by_kind[ARCHIVE_KIND_GEOM];
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    }
                    if (pipeline) {
                        atomic_fetch_add(&archive_hits, 1);
                    } else {
                        if (!mtl4_compiler_active && use_binary_archive(ARCHIVE_KIND_GEOM)) atomic_fetch_add(&archive_misses, 1);
                        d.binaryArchives = nil;
                        int has_color = 0;
                        for (int ci = 0; ci < 8; ci++) if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) has_color = 1;
                        if (!mtl4_compiler_active && prebuild_mode() && archive_write_enabled() && fragment && has_color) {
                            if (!prebuild_archive_add(ARCHIVE_KIND_GEOM, "geom",
                                ^BOOL(id<MTLBinaryArchive> wa, NSError **e) {
                                    return [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:e];
                                }, &error)) {
                                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                                return 0;
                            }
                            a->build_us = (now_ns() - t) / 1000;
                            a->handle = 0;
                            a->ok = 1;
                            return 0;
                        }
                        pipeline = compile_with_retry("geom", &error, ^id(NSError **e) {
                            return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                        });
                        if (pipeline && fragment && has_color && !mtl4_compiler_active) {
                            enqueue_archive_add(ARCHIVE_KIND_GEOM, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                                NSError *e = nil;
                                if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "geom pipeline registration", wp, e.localizedDescription.UTF8String);
                            });
                        }
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            if (fragment && a->colors[0] == MTLPixelFormatRGB10A2Unorm && a->samples <= 1 &&
                !a->depth && !a->stencil) {
                BOOL single = YES;
                for (int i = 1; i < 8; ++i) if (a->colors[i]) single = NO;
                if (single) objc_setAssociatedObject(pipeline, &rgb10_descriptor_key, descriptor, OBJC_ASSOCIATION_RETAIN);
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/gdk-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_SPATIAL_UPSCALE = 27,
    K_TEMPORAL_UPSCALE = 28,
    K_FG_SNAPSHOT = 30, // depth, motion, width | height << 32, mv scale x|y, near|far, fov|dt (float bits),
                     // flags (bit0 depth reversed, bit1 reset, bit2 unorm motion); MACBOX_FG_AUTO=1
    K_RESOLVE = 29, // src tex, src_lvl | src_slc<<16, dst tex, dst_lvl | dst_slc<<16, format (0: src), flags (bit0: depth)
    K_FG_PREUI = 35, // texture, width | height << 32, flags (1 before the pass, 2 by shape); MACBOX_FG_AUTO_UI=mask
    K_METALFX_INTERPOLATE = 31, // flags, color, prev_color, depth, motion, ui, output, mv_scale, jitter, dt|near, far|fov, aspect, pad
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
    K_DETILE_UPLOAD = 32, // src_buf, src_off, dst_tex, packed_meta, pitch_blocks, tail_x|tail_y, elem_w|elem_h, row_start, dst_row_bytes, ox, oy, sw, sh
    K_SHADOW_SYNC = 33, // src_buf, src_off, dst_buf, dst_off, count, mode | (w_bits << 32)
    K_DRAIN = 34, // MACBOX_DRAIN_BEFORE: wait (1 = also wait on CPU, 0 = cut with GPU ordering)
};

// Compute kernels for GPU-side console texture detiling (`MACBOX_METAL_GPU_DETILE=1`):
// reads RDNA2 non-XOR tiled bytes (SW_256B_S/D, SW_4KB_S/D, SW_64KB_S/D, 1..16 BPE,
// standard mips, mip tails, and partial row bands) directly from wrapped single-wrap
// or paged multi-wrap title memory into a GPU-private linear scratch buffer for blit.
static const char *DETILE_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct DetileArgs {\n"
    "    uint kind, elog2, blog2, bw_log2, bh_log2, in_tail;\n"
    "    uint pitch_blocks, tail_x, tail_y, elem_w, elem_h, row_start, dst_row_bytes, paged, page_off;\n"
    "};\n"
    "static inline uint detile_intra(uint kind, uint elog2, uint blog2, uint x, uint y) {\n"
    "    uint off = 0u, mx = 4u, my = 4u;\n"
    "    if (elog2 == 0u) {\n"
    "        mx = 4u; my = 4u;\n"
    "        off = (kind == 0u)\n"
    "            ? ((x & 15u) | ((y & 15u) << 4u))\n"
    "            : ((x & 7u) | (((y >> 1u) & 1u) << 3u) | ((y & 1u) << 4u) | (((y >> 2u) & 1u) << 5u) | (((x >> 3u) & 1u) << 6u) | (((y >> 3u) & 1u) << 7u));\n"
    "    } else if (elog2 == 1u) {\n"
    "        mx = 4u; my = 3u;\n"
    "        off = ((x & 7u) << 1u) | ((y & 7u) << 4u) | (((x >> 3u) & 1u) << 7u);\n"
    "    } else if (elog2 == 2u) {\n"
    "        mx = 3u; my = 3u;\n"
    "        off = (kind == 0u)\n"
    "            ? (((x & 3u) << 2u) | ((y & 7u) << 4u) | (((x >> 2u) & 1u) << 7u))\n"
    "            : (((x & 3u) << 2u) | ((y & 3u) << 4u) | (((x >> 2u) & 1u) << 6u) | (((y >> 2u) & 1u) << 7u));\n"
    "    } else if (elog2 == 3u) {\n"
    "        mx = 3u; my = 2u;\n"
    "        off = (kind == 0u)\n"
    "            ? (((x & 1u) << 3u) | ((y & 3u) << 4u) | (((x >> 1u) & 3u) << 6u))\n"
    "            : (((x & 1u) << 3u) | ((y & 1u) << 4u) | (((x >> 1u) & 3u) << 5u) | (((y >> 1u) & 1u) << 7u));\n"
    "    } else {\n"
    "        mx = 2u; my = 2u;\n"
    "        off = (kind == 0u)\n"
    "            ? (((y & 3u) << 4u) | ((x & 3u) << 6u))\n"
    "            : (((x & 1u) << 4u) | ((y & 1u) << 5u) | (((x >> 1u) & 1u) << 6u) | (((y >> 1u) & 1u) << 7u));\n"
    "    }\n"
    "    for (uint bit = 8u; bit < blog2; bit += 2u) {\n"
    "        uint k = (bit - 8u) >> 1u;\n"
    "        off |= ((y >> (my + k)) & 1u) << bit;\n"
    "        off |= ((x >> (mx + k)) & 1u) << (bit + 1u);\n"
    "    }\n"
    "    return off;\n"
    "}\n"
    "kernel void detile_2d_to_linear(\n"
    "    const device uchar *src [[buffer(0)]],\n"
    "    device uchar *dst [[buffer(1)]],\n"
    "    constant DetileArgs &a [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= a.elem_w || gid.y >= a.elem_h) return;\n"
    "    uint tx = gid.x + a.tail_x, ty = a.row_start + gid.y + a.tail_y;\n"
    "    uint blk = a.in_tail ? 0u : ((ty >> a.bh_log2) * a.pitch_blocks + (tx >> a.bw_log2));\n"
    "    uint intra = detile_intra(a.kind, a.elog2, a.blog2, tx & ((1u << a.bw_log2) - 1u), ty & ((1u << a.bh_log2) - 1u));\n"
    "    ulong src_off = ((ulong)blk << a.blog2) + (ulong)intra;\n"
    "    ulong dst_off = (ulong)gid.y * (ulong)a.dst_row_bytes + ((ulong)gid.x << a.elog2);\n"
    "    const device uchar *sptr;\n"
    "    if (a.paged != 0u) {\n"
    "        ulong bo = src_off + (ulong)a.page_off;\n"
    "        const device ulong *pt = (const device ulong *)src;\n"
    "        sptr = (const device uchar *)(pt[bo >> 16u] + (bo & 0xFFFFu));\n"
    "    } else {\n"
    "        sptr = src + src_off;\n"
    "    }\n"
    "    if (a.elog2 == 0u) dst[dst_off] = sptr[0];\n"
    "    else if (a.elog2 == 1u) *(device ushort *)(dst + dst_off) = *(const device ushort *)sptr;\n"
    "    else if (a.elog2 == 2u) *(device uint *)(dst + dst_off) = *(const device uint *)sptr;\n"
    "    else if (a.elog2 == 3u) *(device uint2 *)(dst + dst_off) = *(const device uint2 *)sptr;\n"
    "    else *(device uint4 *)(dst + dst_off) = *(const device uint4 *)sptr;\n"
    "}\n"
    "struct DetileJob {\n"
    "    ulong src_gpu;\n"
    "    uint dst_off, tile_end, tiles_x, meta, pitch_blocks, tail_x, tail_y, elem_w, elem_h, row_start, dst_row_bytes, page_off;\n"
    "};\n"
    "struct DetileBatchMeta { uint n_jobs, total_tiles, grid_w, _pad; };\n"
    "kernel void detile_batch_2d_to_linear(\n"
    "    const device DetileJob *jobs [[buffer(0)]],\n"
    "    device uchar *dst_base [[buffer(1)]],\n"
    "    constant DetileBatchMeta &bm [[buffer(2)]],\n"
    "    uint2 tgid2 [[threadgroup_position_in_grid]],\n"
    "    uint2 tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    uint tgid = tgid2.y * bm.grid_w + tgid2.x;\n"
    "    if (tgid >= bm.total_tiles) return;\n"
    "    uint lo = 0u, hi = bm.n_jobs;\n"
    "    while (lo < hi) {\n"
    "        uint mid = (lo + hi) >> 1u;\n"
    "        if (jobs[mid].tile_end <= tgid) lo = mid + 1u;\n"
    "        else hi = mid;\n"
    "    }\n"
    "    if (lo >= bm.n_jobs) return;\n"
    "    const device DetileJob &a = jobs[lo];\n"
    "    uint tile_start = (lo > 0u) ? jobs[lo - 1u].tile_end : 0u;\n"
    "    uint local_tile = tgid - tile_start;\n"
    "    uint gx = (local_tile % a.tiles_x) * 8u + tid.x;\n"
    "    uint gy = (local_tile / a.tiles_x) * 8u + tid.y;\n"
    "    if (gx >= a.elem_w || gy >= a.elem_h) return;\n"
    "    uint meta = a.meta;\n"
    "    uint kind = meta & 1u, elog2 = (meta >> 1u) & 7u, blog2 = (meta >> 4u) & 31u;\n"
    "    uint bw_log2 = (meta >> 9u) & 15u, bh_log2 = (meta >> 13u) & 15u;\n"
    "    uint in_tail = (meta >> 17u) & 1u, paged = (meta >> 18u) & 1u;\n"
    "    uint tx = gx + a.tail_x, ty = a.row_start + gy + a.tail_y;\n"
    "    uint blk = in_tail ? 0u : ((ty >> bh_log2) * a.pitch_blocks + (tx >> bw_log2));\n"
    "    uint intra = detile_intra(kind, elog2, blog2, tx & ((1u << bw_log2) - 1u), ty & ((1u << bh_log2) - 1u));\n"
    "    device uchar *dst = dst_base + (ulong)a.dst_off;\n"
    "    ulong src_off = ((ulong)blk << blog2) + (ulong)intra;\n"
    "    const device uchar *sptr;\n"
    "    if (paged != 0u) {\n"
    "        ulong bo = src_off + (ulong)a.page_off;\n"
    "        const device ulong *pt = (const device ulong *)a.src_gpu;\n"
    "        sptr = (const device uchar *)(pt[bo >> 16u] + (bo & 0xFFFFu));\n"
    "    } else {\n"
    "        sptr = (const device uchar *)a.src_gpu + src_off;\n"
    "    }\n"
    "    ulong dst_off = (ulong)gy * (ulong)a.dst_row_bytes + ((ulong)gx << elog2);\n"
    "    if (elog2 == 0u) dst[dst_off] = sptr[0];\n"
    "    else if (elog2 == 1u) *(device ushort *)(dst + dst_off) = *(const device ushort *)sptr;\n"
    "    else if (elog2 == 2u) *(device uint *)(dst + dst_off) = *(const device uint *)sptr;\n"
    "    else if (elog2 == 3u) *(device uint2 *)(dst + dst_off) = *(const device uint2 *)sptr;\n"
    "    else *(device uint4 *)(dst + dst_off) = *(const device uint4 *)sptr;\n"
    "}\n";

struct detile_args {
    uint32_t kind, elog2, blog2, bw_log2, bh_log2, in_tail;
    uint32_t pitch_blocks, tail_x, tail_y, elem_w, elem_h, row_start, dst_row_bytes, paged, page_off;
};
struct detile_job {
    u64 src_gpu;
    uint32_t dst_off, tile_end, tiles_x, meta, pitch_blocks, tail_x, tail_y, elem_w, elem_h, row_start, dst_row_bytes, page_off;
};
_Static_assert(sizeof(struct detile_job) == 56, "detile_job must match MSL DetileJob (56 bytes)");
struct detile_batch_meta { uint32_t n_jobs, total_tiles, grid_w, _pad; };
_Static_assert(sizeof(struct detile_batch_meta) == 16, "detile_batch_meta must match MSL DetileBatchMeta (16 bytes)");

static id<MTLComputePipelineState> detile_pipeline_kind(int batched)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:DETILE_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"detile_2d_to_linear", @"detile_batch_2d_to_linear"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: %s failed: %s\n", names[i].UTF8String, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[batched ? 1 : 0];
}

// Keep larger completed buffers available for later requests in the same submission.
static int scratch_best_fit(id<MTLBuffer> __strong *ring, const u64 *serials, int count,
                            u64 bytes, u64 done)
{
    int best = -1;
    u64 smallest = UINT64_MAX;
    for (int i = 0; i < count; i++) {
        if (serials[i] > done || !ring[i]) continue;
        u64 size = ring[i].length;
        if (size >= bytes && size < smallest) {
            best = i;
            smallest = size;
            if (size == bytes) break;
        }
    }
    return best;
}

// One flattened group per tile. Balance the rows so crossing the width
// limit by one tile does not dispatch an entire extra row of idle groups.
static struct detile_batch_meta detile_grid(uint32_t jobs, uint32_t tiles, uint32_t *rows)
{
    *rows = 1u + (tiles - 1u) / 65535u;
    uint32_t width = 1u + (tiles - 1u) / *rows;
    return (struct detile_batch_meta){ jobs, tiles, width, 0 };
}

static u64 detile_ring_serial[16];
static __strong id<MTLBuffer> detile_ring_buf[16];
static u64 detile_ring_used[16];
static u64 detile_jobs_serial[16];
static __strong id<MTLBuffer> detile_jobs_buf[16];
static u64 detile_jobs_used[16];

// A pooled detile buffer the GPU is done with and no upload took for this
// long goes: a slot grows to the largest upload it served (a whole mip of
// a large texture) and would otherwise hold that until the process ends.
#define DETILE_POOL_IDLE_NS (2000ull * 1000 * 1000)

static void trim_detile_pool(id<MTLBuffer> __strong *ring, u64 *ser, u64 *used, u64 done_serial, int keep, u64 now)
{
    int trimmed = 0;
    for (int i = 0; i < 16; i++) {
        if (i == keep || !ring[i] || ser[i] > done_serial || now - used[i] < DETILE_POOL_IDLE_NS) continue;
        unmake_resident(ring[i]);
        ring[i] = nil;
        ser[i] = 0;
        trimmed = 1;
    }
    // The residency set holds what it lost until it commits, which removals
    // alone wait hundreds of frames for. Trims are seconds apart at most.
    if (!trimmed || gpu_dead()) return;
    os_unfair_lock_lock(&residency_lock);
    if (residency) {
        [residency commit];
        if (residency_detach) [residency requestResidency];
        residency_added = 0;
        residency_removed = 0;
    }
    os_unfair_lock_unlock(&residency_lock);
}

static id<MTLBuffer> acquire_detile_pool(id<MTLBuffer> __strong *ring, u64 *ser, u64 *used, u64 bytes, u64 min_bytes, MTLResourceOptions opts, u64 done_serial, u64 reserve_serial, int *out_slot)
{
    u64 now = now_ns();
    *out_slot = scratch_best_fit(ring, ser, 16, bytes, done_serial);
    if (*out_slot >= 0) {
        ser[*out_slot] = reserve_serial;
        used[*out_slot] = now;
        trim_detile_pool(ring, ser, used, done_serial, *out_slot, now);
        return ring[*out_slot];
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < min_bytes) want = min_bytes;
    id<MTLBuffer> next = [device newBufferWithLength:want options:opts];
    if (!next) return nil;
    for (int i = 0; i < 16; i++) {
        if (!ring[i] || ser[i] <= done_serial) {
            if (ring[i]) unmake_resident(ring[i]);
            make_resident(next);
            ring[i] = next;
            ser[i] = reserve_serial;
            used[i] = now;
            *out_slot = i;
            break;
        }
    }
    trim_detile_pool(ring, ser, used, done_serial, *out_slot, now);
    return next;
}

// Non-pooled detile buffers need residency only for the command buffer that
// uses them. Keep them out of the global sets so aborted submissions do not
// leave permanent allocations behind.
static int detile_overflow_resident(id<MTLResidencySet> __strong *set, id<MTLBuffer> buffer)
{
    if (!*set) {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.label = @"macbox_detile_overflow";
        desc.initialCapacity = 8;
        NSError *err = nil;
        *set = [device newResidencySetWithDescriptor:desc error:&err];
        if (!*set) {
            fprintf(stderr, "macbox_metal: detile overflow residency failed: %s\n", err.localizedDescription.UTF8String ?: "?");
            return 0;
        }
    }
    [*set addAllocation:buffer];
    return 1;
}

// Compute kernels refreshing shadowed typed-buffer SRVs (`RGB32` widened 12->16B
// or unaligned `offset % 16 != 0` typed SRVs copied 1:1) directly on the GPU.
static const char *SHADOW_SYNC_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ShadowSyncArgs { uint count; uint w; uint byte_shift; uint src_len; };\n"
    "kernel void shadow_copy_bytes(device const uchar *src [[buffer(0)]],\n"
    "                              device uchar *dst [[buffer(1)]],\n"
    "                              constant ShadowSyncArgs &p [[buffer(2)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    uint base = gid * 16u;\n"
    "    if (base + 16u <= p.count && (p.byte_shift == 0u || base + 20u <= p.src_len)) {\n"
    "        device const uint *src_u32 = (device const uint *)src;\n"
    "        uint w = gid * 4u;\n"
    "        uint4 v;\n"
    "        if (p.byte_shift == 0u) {\n"
    "            v = uint4(src_u32[w], src_u32[w + 1u], src_u32[w + 2u], src_u32[w + 3u]);\n"
    "        } else {\n"
    "            uint sh = p.byte_shift * 8u, rsh = 32u - sh;\n"
    "            uint s0 = src_u32[w], s1 = src_u32[w + 1u], s2 = src_u32[w + 2u], s3 = src_u32[w + 3u], s4 = src_u32[w + 4u];\n"
    "            v = uint4((s0 >> sh) | (s1 << rsh), (s1 >> sh) | (s2 << rsh), (s2 >> sh) | (s3 << rsh), (s3 >> sh) | (s4 << rsh));\n"
    "        }\n"
    "        device uint4 *dst4 = (device uint4 *)dst;\n"
    "        if (any(v != dst4[gid])) dst4[gid] = v;\n"
    "    } else if (base < p.count) {\n"
    "        uint end = min(base + 16u, p.count);\n"
    "        for (uint k = base; k < end; k++) {\n"
    "            uchar b = src[k + p.byte_shift];\n"
    "            if (dst[k] != b) dst[k] = b;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void shadow_widen_rgb32(device const uchar *src [[buffer(0)]],\n"
    "                               device uint4 *dst [[buffer(1)]],\n"
    "                               constant ShadowSyncArgs &p [[buffer(2)]],\n"
    "                               uint i [[thread_position_in_grid]]) {\n"
    "    if (i >= p.count) return;\n"
    "    uint off = i * 12u + p.byte_shift;\n"
    "    uint x, y, z;\n"
    "    if ((off & 3u) == 0u) {\n"
    "        device const uint *u = (device const uint *)(src + off);\n"
    "        x = u[0]; y = u[1]; z = u[2];\n"
    "    } else {\n"
    "        x = uint(src[off]) | (uint(src[off + 1u]) << 8) | (uint(src[off + 2u]) << 16) | (uint(src[off + 3u]) << 24);\n"
    "        y = uint(src[off + 4u]) | (uint(src[off + 5u]) << 8) | (uint(src[off + 6u]) << 16) | (uint(src[off + 7u]) << 24);\n"
    "        z = uint(src[off + 8u]) | (uint(src[off + 9u]) << 8) | (uint(src[off + 10u]) << 16) | (uint(src[off + 11u]) << 24);\n"
    "    }\n"
    "    dst[i] = uint4(x, y, z, p.w);\n"
    "}\n";

struct shadow_sync_args { uint32_t count, w, byte_shift, src_len; };

static id<MTLComputePipelineState> shadow_sync_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SHADOW_SYNC_SOURCE] options:nil error:&e];
        static NSString *names[2] = { @"shadow_copy_bytes", @"shadow_widen_rgb32" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            if (f) made[i] = [device newComputePipelineStateWithFunction:f error:&e];
            if (!made[i]) fprintf(stderr, "macbox_metal: shadow_sync[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 2 ? made[mode] : nil;
}
// Header bit 32 on K_BARRIER: texture-only barrier that cannot synchronize
// indirect argument buffers, so clamp look-ahead may batch across it while
// the barrier itself still executes at its exact stream position.
static const u64 K_BARRIER_NO_IND = 1ull << 32;
static const u64 K_BARRIER_SCOPE_TEX_ONLY = 1ull << 33;
static const u64 K_BARRIER_SCOPE_BUF_ONLY = 1ull << 34;
static const u64 K_BARRIER_NO_COMPUTE = 1ull << 35;
static const u64 K_BARRIER_NO_RENDER = 1ull << 36;
static const u64 K_BARRIER_RENDER_FRAG_ONLY = 1ull << 37;
static const u64 K_BARRIER_TYPED_TEX = 1ull << 38;
// K_UPLOAD / K_DOWNLOAD: the copy moves the stencil plane of a combined
// depth-stencil texture (D3D12 subresource plane 1), not its depth plane.
static const u64 K_COPY_STENCIL_PLANE = 1ull << 32;
static const u64 K_DISPATCH_NO_IMP_BARRIER = 1ull << 32;
static const u64 K_DISPATCH_WRITE_BUF = 1ull << 33;
static const u64 K_DISPATCH_WRITE_TEX = 1ull << 34;
static const u64 K_DISPATCH_HAS_WRITE_MASK = 1ull << 35;
static const u64 K_DISPATCH_READ_TYPED = 1ull << 36;
static const u64 K_DISPATCH_WRITE_TYPED = 1ull << 37;

// A fence between encoders already orders every resource. Only consume a
// run of barriers if the next operation necessarily starts a fresh encoder.
// In particular a render pass can dispatch clamp/expansion work first.
static u64 compute_fence_run(const u64 *w, u64 n, int direct_mode, int wrote,
                             int saw_buffer_barrier, int render_prework)
{
    u64 at = 0;
    while (at < n && (w[at] & 0xffff) == K_BARRIER) {
        u64 len = (w[at] >> 16) & 0xffff;
        if (!len || len > 9 || len > n - at) return 0;
        if (!(w[at] & K_BARRIER_NO_IND)) saw_buffer_barrier = 1;
        at += len;
    }
    if (at == n) return at;
    u64 len = (w[at] >> 16) & 0xffff;
    if (len > n - at) return 0;
    switch (w[at] & 0xffff) {
    case K_UPLOAD: case K_DOWNLOAD: return len == 14 ? at : 0;
    case K_COPY_TEXTURE: return len == 16 ? at : 0;
    case K_PASS: return !render_prework && len == 53 ? at : 0;
    case K_INDIRECT:
        // Exactly the buffer-barrier split in the single dispatch path.
        // Counted, multi-record and render work may need a clamp first.
        return (direct_mode == 2 || direct_mode == 3) && wrote && saw_buffer_barrier
            && len == 17 && w[at + 1] == 2 && w[at + 2] && w[at + 5] == 1
            && !w[at + 6] ? at : 0;
    default: return 0;
    }
}

static int dispatch_may_write_buffers(u64 header)
{
    return !(header & K_DISPATCH_HAS_WRITE_MASK)
        || (header & (K_DISPATCH_WRITE_BUF | K_DISPATCH_WRITE_TYPED));
}

// Dispatch and mesh consume only xyz. Keep the five-word draw layout
// (also used by rectangle expansion) and both parts of geometry records.
static u64 clamp_record_bytes(u64 kind)
{
    return kind >= 4 ? 32 : (kind == 2 || kind == 3) ? 12 : 20;
}

static int direct_dispatch(const u64 *o, int mode)
{
    return mode > 0 && o[0] == 2 && o[1] && o[4] == 1 && !o[5];
}

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules but for a mesh
// record's y and z, which are no counts here): vertex and index counts to
// 2^24, instances to 2^26 vertex instances, groups to 65,535 a dimension
// (x up to `widest`) and 2^20 a dispatch, mesh dispatches one-dimensional
// (x groups, one in y and z), and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too, and so do draws of fewer vertices than one of
// their primitives (`primitive_vertices`). The clamped records go to the
// command buffer's scratch (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices, uint min_vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        if (count < min_vertices) count = 0;\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        g = uint3(min(g.x, 65535u), 1u, 1u);\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, min_vertices;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sl [[thread_index_in_simdgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint sg_sums[2];\n"
    "    threadgroup uint tile_left;\n"
    "    threadgroup uint tile_mode;\n"
    "    threadgroup uint sg_spent[2];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : r.kind >= 2 ? 3u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices, r.min_vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        if (tile * 64 >= walked) continue;\n"
    // A draw or dispatch costs at most 2^26, a mesh less than 2^23.
    // Even 32 maximum costs fit a uint. Widen before combining SIMD groups.
    "        uint p_sg = simd_prefix_inclusive_sum(cost);\n"
    "        if (sl == 31) sg_sums[sg] = p_sg;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            tile_left = left;\n"
    "            ulong total = (ulong)sg_sums[0] + (ulong)sg_sums[1];\n"
    "            tile_mode = total > (ulong)left ? 1u : 0u;\n"
    "            if (total && !tile_mode) atomic_fetch_add_explicit(budget, (uint)total, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tile_mode == 1u) {\n"
    "            ulong p = (ulong)p_sg + (sg == 1 ? (ulong)sg_sums[0] : 0ull);\n"
    "            uint left = tile_left;\n"
    "            bool ok = (p <= (ulong)left);\n"
    "            if (!ok && cost > 0) {\n"
    "                d[0] = 0;\n"
    "                if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "            }\n"
    "            uint accepted = simd_max(ok ? (uint)p : 0u);\n"
    "            if (sl == 0) sg_spent[sg] = accepted;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (lane == 0) {\n"
    "                uint spent = max(sg_spent[0], sg_spent[1]);\n"
    "                if (spent > 0) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/gdk-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// Serial-ring pool of private scratch MTLBuffers (never overwritten while in-flight on GPU).
static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    *out_slot = scratch_best_fit(ring, serials, cap_slots, bytes, done_serial);
    if (*out_slot >= 0) return ring[*out_slot];
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    return next;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void inline_copy_u32(const device uint *src [[buffer(0)]], device uint *dst [[buffer(1)]], constant uint &n [[buffer(2)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < n) dst[id] = src[id];\n"
    "}\n"
    "kernel void inline_fill_u32(device uint *dst [[buffer(0)]], constant uint2 &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.x) dst[id] = a.y;\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n"
    "kernel void clear_tex1d_f(texture1d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint p [[thread_position_in_grid]]) {\n"
    "    if (p < a.w) d.write(as_type<float4>(a.v), a.x0 + p);\n"
    "}\n"
    "kernel void clear_tex1d_u(texture1d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint p [[thread_position_in_grid]]) {\n"
    "    if (p < a.w) d.write(a.v, a.x0 + p);\n"
    "}\n"
    "kernel void clear_tex1d_i(texture1d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint p [[thread_position_in_grid]]) {\n"
    "    if (p < a.w) d.write(as_type<int4>(a.v), a.x0 + p);\n"
    "}\n"
    "kernel void clear_tex1da_f(texture1d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.slices) d.write(as_type<float4>(a.v), a.x0 + p.x, p.y);\n"
    "}\n"
    "kernel void clear_tex1da_u(texture1d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.slices) d.write(a.v, a.x0 + p.x, p.y);\n"
    "}\n"
    "kernel void clear_tex1da_i(texture1d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.slices) d.write(as_type<int4>(a.v), a.x0 + p.x, p.y);\n"
    "}\n";

static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static inline uint pack_rgb9e5(float3 v) {"
            "float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));"
            "float max_c = max(c.r, max(c.g, c.b));"
            "int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;"
            "float denom = exp2(float(exp_shared - 24));"
            "int max_m = int(floor(max_c / denom + 0.5f));"
            "if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }"
            "uint r = min(511u, uint(floor(c.r / denom + 0.5f)));"
            "uint g = min(511u, uint(floor(c.g / denom + 0.5f)));"
            "uint b = min(511u, uint(floor(c.b / denom + 0.5f)));"
            "return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u); }\n"
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[3];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline uint pack_rgb9e5(float3 v) {\n"
            "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
            "    float max_c = max(c.r, max(c.g, c.b));\n"
            "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
            "    float denom = exp2(float(exp_shared - 24));\n"
            "    int max_m = int(floor(max_c / denom + 0.5f));\n"
            "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
            "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
            "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
            "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
            "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
            "}\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(select(float3(0.0f), v, isfinite(v)), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (!isfinite(e) || e <= 0.0f) e = 1.0f;\n"
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[3] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure" };
        for (int i = 0; i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 3) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which setup.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
static int mfx_temporal_allowed(void)
{
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "macbox_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Run ./setup.sh to sign Wine's loader, or set MACBOX_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        unmake_resident(mfx_out);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

static id<MTLTexture> mfx_exp_one;
static id<MTLTexture> ensure_mfx_exp_one(void)
{
    if (mfx_exp_one) return mfx_exp_one;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    if (t) {
        uint16_t one = 0x3C00; // 1.0 in IEEE-754 binary16
        [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&one bytesPerRow:2];
        make_resident(t);
        mfx_exp_one = t;
    }
    return mfx_exp_one;
}

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[19];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[19] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f",
            @"inline_copy_u32", @"inline_fill_u32",
            @"clear_tex1d_f", @"clear_tex1d_u", @"clear_tex1d_i",
            @"clear_tex1da_f", @"clear_tex1da_u", @"clear_tex1da_i"
        };
        for (int i = 0; i < 19; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 19 ? made[mode] : nil;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts; uint records;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; uint records; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *all_args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rid = gid.x, rec = gid.y;\n"
    "    if (rec >= p.records) return;\n"
    "    const device uint *args = all_args + rec * 5u;\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = (rec * p.max_rects + rid) * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *all_args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]],\n"
    "                                  uint rec [[thread_position_in_grid]]) {\n"
    "    if (rec >= rw.records) return;\n"
    "    device uint *args = all_args + rec * 5u;\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = rec * rw.max_rects * 6u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts, records;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed, records; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "macbox_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, min_vertices;
};

// The vertices one primitive of Metal primitive type `p` takes. A draw of
// fewer makes nothing, as on D3D12, but Apple GPUs can fault on one with
// millions of instances (kIOGPUCommandBufferCallbackErrorHang, losing the
// command buffer), so such draws are skipped. Metal runs no vertex program
// for such a draw either, so the skip leaves no side effect out.
static uint32_t primitive_vertices(u64 p)
{
    switch (p) {
    case MTLPrimitiveTypeLine:
    case MTLPrimitiveTypeLineStrip:
        return 2;
    case MTLPrimitiveTypeTriangle:
    case MTLPrimitiveTypeTriangleStrip:
        return 3;
    default:
        return 1;
    }
}
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// The diagnostic owns its scratch until completion. A pooled buffer may
// already be reused after the event signal, before the handler runs.
static void report_mesh_activity(id<MTLBuffer> scratch, NSData *samples)
{
    const struct clamp_job *jobs = samples.bytes;
    u64 slots = 0, active = 0, groups = 0;
    for (NSUInteger j = 0; j < samples.length / sizeof(*jobs); j++) {
        if (jobs[j].kind != 3) continue;
        const uint32_t *xyz = (const uint32_t *)((const uint8_t *)scratch.contents + jobs[j].out_off);
        slots += jobs[j].records;
        for (u64 i = 0; i < jobs[j].records; i++) {
            uint32_t x = xyz[3 * i];
            active += x != 0;
            groups += x;
        }
    }
    if (slots) fprintf(stderr, "macbox_metal: mesh activity slots=%llu active=%llu groups=%llu\n",
                       (unsigned long long)slots, (unsigned long long)active, (unsigned long long)groups);
}

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

// Seven command words set five independent states. A fresh encoder needs all five.
static inline unsigned raster_changes(int valid, const u64 *prior, const u64 *next)
{
    if (!valid) return 31u;
    return (prior[0] != next[0] ? 1u : 0u)
         | (prior[1] != next[1] ? 2u : 0u)
         | (prior[2] != next[2] ? 4u : 0u)
         | ((prior[3] != next[3] || prior[4] != next[4] || prior[5] != next[5]) ? 8u : 0u)
         | (prior[6] != next[6] ? 16u : 0u);
}

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// Whether an integer pixel format's channels are signed, and how wide each
// is; 0 for a format that isn't an integer colour format.
static int integer_channels(MTLPixelFormat f, int *is_signed, int bits[4])
{
    int b;
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint: b = 8; *is_signed = 0; break;
    case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint: b = 8; *is_signed = 1; break;
    case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint: b = 16; *is_signed = 0; break;
    case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint: b = 16; *is_signed = 1; break;
    case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint: b = 32; *is_signed = 0; break;
    case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint: b = 32; *is_signed = 1; break;
    case MTLPixelFormatRGB10A2Uint:
        *is_signed = 0; bits[0] = bits[1] = bits[2] = 10; bits[3] = 2;
        return 1;
    default:
        return 0;
    }
    bits[0] = bits[1] = bits[2] = bits[3] = b;
    return 1;
}

// A float clear value for an integer channel, as the double Metal is given:
// the closest value in the channel's range, ties to even, NaN as 0 (D3D11.3
// functional spec 5.2.3.1, 3.2.2 and 5.2.3.3; `int_clear.rs` on the Rust
// side). Given the raw floats, the conversion seen here (x86_64 under
// Rosetta) truncates fractions and wraps or saturates out-of-range values by
// format: -1 cleared a UINT32 target to all ones, +inf a SINT32 target to its
// minimum. The rounding uses floor, so it doesn't depend on the thread's
// rounding mode.
static double integer_clear_value(float v, int is_signed, int bits)
{
    double hi = is_signed ? ldexp(1.0, bits - 1) - 1.0 : ldexp(1.0, bits) - 1.0;
    double lo = is_signed ? -ldexp(1.0, bits - 1) : 0.0;
    if (isnan(v)) return 0.0;
    if (isinf(v)) return v > 0 ? hi : lo;
    double f = floor((double)v), d = (double)v - f; // exact for any float
    double r = d > 0.5 ? f + 1.0 : d < 0.5 ? f : (fmod(f, 2.0) == 0.0 ? f : f + 1.0);
    return r < lo ? lo : r > hi ? hi : r;
}

// A standalone color clear immediately followed by a pass loading the same
// subresources can initialize those tiles directly. Never cross a barrier,
// draw, or other command. The source stream stays immutable for replay.
static int fold_color_clear(const u64 *clear, const u64 *next, u64 *out)
{
    if (clear[40] || clear[44] || memcmp(clear + 48, next + 48, 4 * sizeof(u64))) return 0;
    unsigned used = 0;
    int dst[8];
    for (int i = 0; i < 8; ++i) {
        const u64 *c = clear + 5 * i;
        if (!c[0]) continue;
        if (c[2] != 1) return 0; // clear + store
        int slot = -1;
        for (int j = 0; j < 8; ++j) {
            const u64 *n = next + 5 * j;
            if (n[0] != c[0]) continue;
            if (slot >= 0 || (used & (1u << j)) || n[1] != c[1] || n[2] != 0) return 0;
            slot = j;
        }
        if (slot < 0) return 0;
        dst[i] = slot;
        used |= 1u << slot;
    }
    if (!used) return 0;
    memcpy(out, next, 52 * sizeof(u64));
    for (int i = 0; i < 8; ++i) {
        if (clear[5 * i]) memcpy(out + 5 * dst[i] + 2, clear + 5 * i + 2, 3 * sizeof(u64));
    }
    return 1;
}

static MTLClearColor make_clear_color(MTLPixelFormat fmt, u64 w0, u64 w1)
{
    float cc[4] = {as_float(w0), as_float(w0 >> 32), as_float(w1), as_float(w1 >> 32)};
    int is_signed = 0, bits[4];
    if (integer_channels(fmt, &is_signed, bits)) {
        return MTLClearColorMake(
            integer_clear_value(cc[0], is_signed, bits[0]),
            integer_clear_value(cc[1], is_signed, bits[1]),
            integer_clear_value(cc[2], is_signed, bits[2]),
            integer_clear_value(cc[3], is_signed, bits[3])
        );
    }
    return MTLClearColorMake(cc[0], cc[1], cc[2], cc[3]);
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

static NSString *cpipe_debug_label(u64 handle, const char *tag)
{
    u64 h = 0;
    uint32_t dl = 0;
    uint16_t tx = 0, ty = 0, tz = 0;
    os_unfair_lock_lock(&gprof_hot_lock);
    for (u64 m = gprof_cmeta_n; m > 0; m--) {
        if (gprof_cmeta_tab[m - 1].handle == handle) {
            h = gprof_cmeta_tab[m - 1].hash;
            dl = gprof_cmeta_tab[m - 1].dxil_len;
            tx = gprof_cmeta_tab[m - 1].tx;
            ty = gprof_cmeta_tab[m - 1].ty;
            tz = gprof_cmeta_tab[m - 1].tz;
            break;
        }
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
    if (h) {
        return [NSString stringWithFormat:@"%s:%016llx(%ux%ux%u,%uB)",
                tag, (unsigned long long)h, (unsigned)tx, (unsigned)ty, (unsigned)tz, (unsigned)dl];
    }
    return [NSString stringWithFormat:@"%s:0x%llx", tag, (unsigned long long)handle];
}

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    gpu_error(e);
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    NSString *cbl = done.label;
    if (cbl.length) {
        fprintf(stderr, "macbox_metal: command buffer %llu (%s) failed: code %ld, %s\n",
                serial, cbl.UTF8String, (long)e.code, e.localizedDescription.UTF8String ?: "?");
    } else {
        fprintf(stderr, "macbox_metal: command buffer %llu failed: code %ld, %s\n",
                serial, (long)e.code, e.localizedDescription.UTF8String ?: "?");
    }
    log_encoder_infos(e);
}

OBJC
sh "$(dirname "$0")/metal-barrier-batch.sh"
sh "$(dirname "$0")/metal-bridge-submit.sh"
} | /usr/bin/clang -arch "$clang_arch" -mmacosx-version-min=15.0 -O3 -g -fobjc-arc -fvisibility=hidden \
    -I"$tmp_dir" -Wall -Wno-unused-function -dynamiclib -install_name @rpath/macbox_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit -framework GameController -framework CoreHaptics -framework IOKit -framework CoreFoundation
codesign -s "${WINE_SIGNING_IDENTITY:--}" -f "$so_tmp" 2>/dev/null || codesign -s - -f "$so_tmp" 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
mv -f "$so_tmp" "$so"
[ "$cc" = none ] && exit 0

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   macbox_metal.so to. MacBox finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
mv -f "$dll_tmp" "$dll"
