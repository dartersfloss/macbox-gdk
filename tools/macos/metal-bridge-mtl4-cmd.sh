#!/bin/sh
# Emits the native Metal 4 command encoding engine (`mtl4_cmd.h`), opt-in via
# `MACBOX_METAL4_CMD=1` on macOS 26+ Apple Silicon devices:
# - Native `MTL4CommandQueue` (direct + optional async compute)
# - Pooled `MTL4CommandAllocator` + `MTL4CommandBuffer` ring
# - Reusable per-stage `MTL4ArgumentTable` (with vertex attribute strides)
# - Unified `MTL4ComputeCommandEncoder` (compute + blit in one encoder)
# - Native `MTL4RenderCommandEncoder` (`MTL4RenderPassDescriptor`)
# - Inline `MTL4FXTemporalScaler` & `MTL4FXSpatialScaler` (zero extra CB split)
cat <<'MTL4_CMD_OBJC'
static int mtl4_cmd_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("MACBOX_METAL4_CMD");
        cached = (e && e[0] && strcmp(e, "0") != 0 && strcasecmp(e, "off") != 0 && strcasecmp(e, "false") != 0) ? 1 : 0;
    }
    return cached;
}

#if MACBOX_HAVE_MTL4
enum { MTL4_CMD_RING = 32 };

static int mtl4_sync_mode(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("MACBOX_MTL4_SYNC_MODE");
        if (e && e[0]) {
            if (strcmp(e, "queue") == 0 || strcmp(e, "0") == 0) cached = 0;
            else if (strcmp(e, "both") == 0 || strcmp(e, "2") == 0) cached = 2;
            else cached = 1;
        } else {
            cached = 1; // fence default
        }
    }
    return cached;
}

static int mtl4_mesh_war_mode(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("MACBOX_MTL4_MESH_WAR");
        cached = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return cached;
}

static int mtl4_wait_secs(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("MACBOX_MTL4_WAIT_SECS");
        int v = (e && e[0]) ? atoi(e) : 20;
        if (v < 6) v = 6;
        if (v > 60) v = 60;
        cached = v;
    }
    return cached;
}

static __strong id mtl4_q[2];
static __strong id mtl4_alloc[2][MTL4_CMD_RING];
static __strong id mtl4_cb[2][MTL4_CMD_RING];
static dispatch_semaphore_t mtl4_slot_sem[2][MTL4_CMD_RING];
static u64 mtl4_ring_idx[2];

static id<MTLFence> mtl4_fence[2];
static int mtl4_fence_armed[2];
static id<MTLFence> mtl4_rfence;
static int mtl4_rfence_armed;
static int mtl4_last_was_render[2];
static int mtl4_render_bar_pending[2];
static int mtl4_nonrender_pending[2];
static u64 mtl4_last_qseq;
static u64 mtl4_last_cseq;

static __strong id mtl4_at_c[2];
static __strong id mtl4_at_r[4];
static id<MTLBuffer> mtl4_mesh_war_buf;

static int mtl4_cmd_inited;
static int mtl4_cmd_failed;

#if MACBOX_HAVE_MTL4FX
static __strong id mfx4_compiler;
static __strong id mfx4_temporal;
static struct mfx_temporal_key mfx4_temporal_k;
static __strong id mfx4_spatial;
static struct mfx_spatial_key mfx4_spatial_k;
static int mfx4_comp_state; // 0 = untried, 1 = ready, -1 = failed

static int mfx4_ensure_compiler(void) API_AVAILABLE(macos(26.0))
{
    if (mfx4_comp_state != 0) return mfx4_comp_state > 0;
    int ok = [MTLFXTemporalScalerDescriptor supportsMetal4FX:device]
        || [MTLFXSpatialScalerDescriptor supportsMetal4FX:device];
    if (!ok) {
        mfx4_comp_state = -1;
        return 0;
    }
    NSError *err = nil;
    MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
    cd.label = @"macbox-mfx4-compiler";
    id<MTL4Compiler> comp = [device newCompilerWithDescriptor:cd error:&err];
    if (!comp) {
        fprintf(stderr, "macbox_metal: Metal4FX compiler init failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
        mfx4_comp_state = -1;
        return 0;
    }
    mfx4_compiler = comp;
    mfx4_comp_state = 1;
    return 1;
}
#endif

static void mtl4_check_gpu_revoked(NSError *e) API_AVAILABLE(macos(26.0))
{
    if (!e) return;
    if ([e.domain isEqualToString:MTL4CommandQueueErrorDomain]
        && e.code == MTL4CommandQueueErrorAccessRevoked
        && atomic_exchange(&gpu_revoked, 1) == 0) {
        atomic_store_explicit(&gpu_stopping, 1, memory_order_seq_cst);
        fprintf(stderr, "macbox_metal: macOS revoked this process's GPU access after repeated Metal 4 GPU errors; "
                "stopping submissions, unblocking events, and ending residency\n");
        fflush(stderr);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                teardown_gpu_state("Metal 4 GPU access revoked", 0, NULL, NULL, NULL);
            }
        });
        return;
    }
    gpu_error(e);
}

static id<MTL4ArgumentTable> mtl4_make_arg_table(
    NSUInteger bufs, NSUInteger texs, NSUInteger samps, BOOL strides) API_AVAILABLE(macos(26.0))
{
    MTL4ArgumentTableDescriptor *d = [MTL4ArgumentTableDescriptor new];
    d.maxBufferBindCount = bufs;
    d.maxTextureBindCount = texs;
    d.maxSamplerStateBindCount = samps;
    d.initializeBindings = YES;
    d.supportAttributeStrides = strides;
    NSError *err = nil;
    id<MTL4ArgumentTable> t = [device newArgumentTableWithDescriptor:d error:&err];
    if (!t) {
        fprintf(stderr, "macbox_metal: MTL4ArgumentTable creation failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return t;
}

// Workaround for a macOS 26/27 MTL4RenderCommandEncoder driver bug: for
// mesh-only pipelines (no object shader), consecutive calls to
// `drawMeshThreadgroupsWithIndirectBuffer:` (or an indirect call after a
// direct `drawMeshThreadgroups:`) while the same MTLRenderPipelineState
// remains bound reuse the previous indirect buffer address / grid count.
// Toggling to a rasterization-disabled dummy vertex PSO and restoring the
// bound mesh pipeline forces the encoder to emit the new indirect address
// with zero draws and zero Metal API/GPU validation warnings.
static id<MTLRenderPipelineState> mtl4_mesh_indirect_war_pso(void)
{
    static __strong id<MTLRenderPipelineState> pso = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (!device) return;
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@"#include <metal_stdlib>\nvertex void macbox_m4_noop() {}\n"
                                                  options:nil error:&err];
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"macbox_m4_noop"] : nil;
        if (!fn) return;
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = fn;
        d.rasterizationEnabled = NO;
        pso = [device newRenderPipelineStateWithDescriptor:d error:&err];
    });
    return pso;
}

static int mtl4_cmd_ensure_init(void)
{
    if (mtl4_cmd_inited) return 1;
    if (mtl4_cmd_failed || !device) return 0;
    if (@available(macOS 26.0, *)) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            if (![device supportsFamily:(MTLGPUFamily)5002]
                || ![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
                mtl4_cmd_failed = 1;
                return;
            }
            int nq = async_compute_on ? 2 : 1;
            int ok = 1;
            for (int q = 0; q < nq; q++) {
                NSError *err = nil;
                MTL4CommandQueueDescriptor *qd = [MTL4CommandQueueDescriptor new];
                qd.label = q ? @"macbox-mtl4-compute" : @"macbox-mtl4-direct";
                id<MTL4CommandQueue> q4 = [device newMTL4CommandQueueWithDescriptor:qd error:&err];
                if (!q4) {
                    fprintf(stderr, "macbox_metal: MTL4CommandQueue(%d) creation failed: %s\n",
                            q, err.localizedDescription.UTF8String ?: "?");
                    ok = 0;
                    break;
                }
                mtl4_q[q] = q4;
                if (!per_cb_residency) {
                    if (!residency_detach) {
                        if (residency) [q4 addResidencySet:residency];
                        if (residency_wraps) [q4 addResidencySet:residency_wraps];
                        if (residency_recent) [q4 addResidencySet:residency_recent];
                    }
                    if (residency_rt) [q4 addResidencySet:residency_rt];
                }
                for (int i = 0; i < MTL4_CMD_RING; i++) {
                    mtl4_alloc[q][i] = [device newCommandAllocator];
                    mtl4_cb[q][i] = [device newCommandBuffer];
                    mtl4_slot_sem[q][i] = dispatch_semaphore_create(1);
                    if (!mtl4_alloc[q][i] || !mtl4_cb[q][i]) { ok = 0; break; }
                }
                if (!ok) break;
                mtl4_fence[q] = [device newFence];
                if (!mtl4_fence[q]) { ok = 0; break; }
            }
            if (ok) {
                mtl4_rfence = [device newFence];
                if (!mtl4_rfence) ok = 0;
            }
            if (ok) {
                mtl4_mesh_war_buf = [device newBufferWithLength:64
                                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (mtl4_mesh_war_buf) make_resident(mtl4_mesh_war_buf);
                else ok = 0;
            }
            if (ok) {
                mtl4_at_c[0] = mtl4_make_arg_table(31, 16, 8, NO);
                if (nq > 1) mtl4_at_c[1] = mtl4_make_arg_table(31, 16, 8, NO);
                mtl4_at_r[0] = mtl4_make_arg_table(31, 16, 8, YES);
                mtl4_at_r[1] = mtl4_make_arg_table(31, 16, 8, NO);
                mtl4_at_r[2] = mtl4_make_arg_table(31, 8, 4, NO);
                mtl4_at_r[3] = mtl4_make_arg_table(31, 8, 4, NO);
                if (!mtl4_at_c[0] || (nq > 1 && !mtl4_at_c[1])
                    || !mtl4_at_r[0] || !mtl4_at_r[1] || !mtl4_at_r[2] || !mtl4_at_r[3]) {
                    ok = 0;
                }
            }
            if (ok) {
                mtl4_cmd_inited = 1;
                int sm = mtl4_sync_mode();
                fprintf(stderr, "macbox_metal: Metal 4 native command encoding active (queues=%d, ring=%d, sync=%s)\n",
                        nq, MTL4_CMD_RING, sm == 0 ? "queue" : (sm == 2 ? "both" : "fence"));
            } else {
                mtl4_cmd_failed = 1;
                fprintf(stderr, "macbox_metal: Metal 4 native command encoding init failed; falling back to Metal 3\n");
            }
        });
    } else {
        mtl4_cmd_failed = 1;
    }
    return mtl4_cmd_inited;
}

static int mtl4_cmd_active(void)
{
    return mtl4_cmd_enabled() && mtl4_cmd_ensure_init();
}

static void mtl4_cmd_teardown(void)
{
    if (!mtl4_cmd_inited) return;
    if (@available(macOS 26.0, *)) {
        if (atomic_load_explicit(&residency_ended, memory_order_acquire) == 0) {
            id<MTLResidencySet> sets[4] = { residency, residency_wraps, residency_recent, residency_rt };
            for (int q = 0; q < 2; q++) {
                id<MTL4CommandQueue> q4 = mtl4_q[q];
                if (!q4) continue;
                for (int si = 0; si < 4; si++) {
                    if (sets[si]) [q4 removeResidencySet:sets[si]];
                }
            }
        }
    }
}

static inline void mtl4_attach_residency(id<MTL4CommandBuffer> cb) API_AVAILABLE(macos(26.0))
{
    if (per_cb_residency && cb && !gpu_dead()
        && !atomic_load_explicit(&residency_ended, memory_order_acquire)) {
        if (residency) [cb useResidencySet:residency];
        if (residency_wraps) [cb useResidencySet:residency_wraps];
        if (residency_recent) [cb useResidencySet:residency_recent];
        if (residency_rt) [cb useResidencySet:residency_rt];
    }
}

static inline void mtl4_ensure_buf_resident(id<MTLBuffer> b)
{
    if (!b || b.heap || gpu_dead()) return;
    os_unfair_lock_lock(&residency_lock);
    BOOL hit = (residency && [residency containsAllocation:b])
            || (residency_wraps && [residency_wraps containsAllocation:b])
            || (residency_recent && [residency_recent containsAllocation:b]);
    if (!hit) {
        if (residency_recent) {
            [residency_recent addAllocation:b];
            residency_recent_added = 1;
        } else if (residency) {
            [residency addAllocation:b];
            residency_added = 1;
        }
    }
    os_unfair_lock_unlock(&residency_lock);
}

static int mtl4_wait_sem(dispatch_semaphore_t sem, const char *where, int qid)
{
    if (!sem) return 1;
    u64 deadline = now_ns() + (u64)mtl4_wait_secs() * 1000000000ull;
    while (!gpu_dead()) {
        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC)) == 0) {
            return 1;
        }
        if (now_ns() >= deadline) {
            fprintf(stderr, "macbox_metal: Metal 4 %s q%d timed out waiting for ring slot (%ds)\n",
                    where ? where : "?", qid, mtl4_wait_secs());
            fflush(stderr);
            return 0;
        }
    }
    return 0;
}

static MTLGPUAddress mtl4_tlab_push(
    uint8_t *tlab_ptr, MTLGPUAddress tlab_gpu, u64 *tlab_used, u64 tlab_cap,
    const void *data, u64 bytes,
    NSMutableArray *__strong *cb_retain, NSMutableArray *__strong *cb_unresident)
{
    if (!bytes || !data) return 0;
    u64 aligned = (bytes + 15ull) & ~15ull;
    if (tlab_ptr && (*tlab_used + aligned) <= tlab_cap) {
        u64 off = *tlab_used;
        memcpy(tlab_ptr + off, data, (size_t)bytes);
        *tlab_used = off + aligned;
        return tlab_gpu + off;
    }
    u64 alloc_sz = (aligned < 256ull) ? 256ull : aligned;
    id<MTLBuffer> tmp = [device newBufferWithLength:(NSUInteger)alloc_sz
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!tmp) return 0;
    memcpy(tmp.contents, data, (size_t)bytes);
    make_resident(tmp);
    if (!*cb_retain) *cb_retain = [NSMutableArray new];
    [*cb_retain addObject:tmp];
    if (!*cb_unresident) *cb_unresident = [NSMutableArray new];
    [*cb_unresident addObject:tmp];
    return tmp.gpuAddress;
}

static id<MTLBuffer> mtl4_acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot,
    NSMutableArray *__strong *cb_unresident)
{
    *out_slot = -1;
    for (int i = 0; i < cap_slots; i++) {
        if (ring[i] && serials[i] <= done_serial && ring[i].length >= bytes) {
            *out_slot = i;
            return ring[i];
        }
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:(NSUInteger)want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    make_resident(next);
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            if (ring[i]) unmake_resident(ring[i]);
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    if (*out_slot < 0) {
        if (!*cb_unresident) *cb_unresident = [NSMutableArray new];
        [*cb_unresident addObject:next];
    }
    return next;
}

static void dispatch_clamp_batch4(
    id<MTL4ComputeCommandEncoder> ce4, id<MTL4ArgumentTable> at_c,
    id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs) API_AVAILABLE(macos(26.0))
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    MTLGPUAddress sg = scratch.gpuAddress;
    [ce4 setComputePipelineState:p];
    [at_c setAddress:(sg + jobs_off) atIndex:0];
    [at_c setAddress:sg atIndex:1];
    [at_c setAddress:sg atIndex:2];
    [ce4 dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// Compact intra-encoder blit hazard tracker for unified MTL4ComputeCommandEncoder.
// Allows consecutive disjoint K_COPY / K_FILL / K_UPLOAD / K_DOWNLOAD / K_COPY_TEXTURE
// operations to run without redundant MTLStageBlit -> MTLStageBlit barriers.
enum {
    M4_UP_REC_CAP = 512,
    M4_UP_HT_SZ = 512,
    M4_BUF_REC_CAP = 2048,
    M4_BUF_NODE_CAP = 8192,
    M4_BUF_HT_BITS = 12,
    M4_BUF_HT_SZ = 1 << M4_BUF_HT_BITS,
    M4_BUF_PAGE_SHIFT = 16,
    M4_BUF_MAX_SMALL_PAGES = 16,
    M4_BUF_LARGE_CAP = 64,
};

struct m4_up_rec {
    uintptr_t base;
    uint16_t lvl, slc, next;
    uint8_t is_write, _pad;
    uint32_t x0, y0, z0, x1, y1, z1;
};
struct m4_buf_rec { u64 lo, hi; uint8_t is_write; };
struct m4_buf_node { uint16_t rec_idx, next; };
struct m4_buf_state {
    uint32_t rec_n, node_n, small_w_n, large_n, large_w_n;
    u64 small_any_lo, small_any_hi, small_w_lo, small_w_hi;
};

static struct m4_up_rec m4_up_recs[M4_UP_REC_CAP];
static uint16_t m4_up_ht_head[M4_UP_HT_SZ];
static uint32_t m4_up_ht_gen[M4_UP_HT_SZ];
static uint32_t m4_up_cur_gen = 1;

static struct m4_buf_rec m4_buf_recs[M4_BUF_REC_CAP];
static struct m4_buf_node m4_buf_nodes[M4_BUF_NODE_CAP];
static uint16_t m4_buf_ht_head[M4_BUF_HT_SZ];
static uint32_t m4_buf_ht_gen[M4_BUF_HT_SZ];
static uint32_t m4_buf_cur_gen = 1;
static struct m4_buf_rec m4_buf_large[M4_BUF_LARGE_CAP];

static inline void m4_buf_state_reset(struct m4_buf_state *st)
{
    st->rec_n = 0; st->node_n = 0; st->small_w_n = 0; st->large_n = 0; st->large_w_n = 0;
    st->small_any_lo = ~0ull; st->small_any_hi = 0;
    st->small_w_lo = ~0ull; st->small_w_hi = 0;
}

static inline uint32_t m4_buf_page_bucket(u64 p)
{
    return (uint32_t)((p * 11400714819323198485ull) >> (64 - M4_BUF_HT_BITS));
}

static inline int m4_buf_has_hazard(const struct m4_buf_state *st, u64 lo, u64 hi, int is_write)
{
    if (lo >= hi) return 0;
    if (st->large_n > 0 && (is_write || st->large_w_n > 0)) {
        for (uint32_t i = 0; i < st->large_n; i++) {
            const struct m4_buf_rec *r = &m4_buf_large[i];
            if ((is_write || r->is_write) && lo < r->hi && hi > r->lo) return 1;
        }
    }
    if (st->rec_n == 0) return 0;
    if (!is_write) {
        if (st->small_w_n == 0 || hi <= st->small_w_lo || lo >= st->small_w_hi) return 0;
    } else {
        if (hi <= st->small_any_lo || lo >= st->small_any_hi) return 0;
    }
    u64 p0 = lo >> M4_BUF_PAGE_SHIFT;
    u64 p1 = (hi - 1ull) >> M4_BUF_PAGE_SHIFT;
    if (p1 - p0 < (u64)M4_BUF_MAX_SMALL_PAGES) {
        for (u64 p = p0; p <= p1; p++) {
            uint32_t b = m4_buf_page_bucket(p);
            if (m4_buf_ht_gen[b] != m4_buf_cur_gen) continue;
            for (uint16_t ni = m4_buf_ht_head[b]; ni != 0xffffu; ) {
                const struct m4_buf_node *nd = &m4_buf_nodes[ni];
                const struct m4_buf_rec *r = &m4_buf_recs[nd->rec_idx];
                if ((is_write || r->is_write) && lo < r->hi && hi > r->lo) return 1;
                ni = nd->next;
            }
        }
        return 0;
    }
    if (st->rec_n <= 512u) {
        for (uint32_t i = 0; i < st->rec_n; i++) {
            const struct m4_buf_rec *r = &m4_buf_recs[i];
            if ((is_write || r->is_write) && lo < r->hi && hi > r->lo) return 1;
        }
        return 0;
    }
    return 1;
}

static inline int m4_buf_record(struct m4_buf_state *st, u64 lo, u64 hi, int is_write)
{
    if (lo >= hi) return 1;
    if (!is_write && st->large_n > 0) {
        for (uint32_t i = 0; i < st->large_n; i++) {
            const struct m4_buf_rec *r = &m4_buf_large[i];
            if (!r->is_write && lo >= r->lo && hi <= r->hi) return 1;
        }
    }
    u64 p0 = lo >> M4_BUF_PAGE_SHIFT;
    u64 p1 = (hi - 1ull) >> M4_BUF_PAGE_SHIFT;
    u64 npages = p1 - p0 + 1ull;
    if (npages > (u64)M4_BUF_MAX_SMALL_PAGES) {
        if (st->large_n >= (uint32_t)M4_BUF_LARGE_CAP) return 0;
        m4_buf_large[st->large_n++] = (struct m4_buf_rec){ lo, hi, (uint8_t)is_write };
        if (is_write) st->large_w_n++;
        return 1;
    }
    if (st->rec_n == 0) {
        if (++m4_buf_cur_gen == 0) {
            memset(m4_buf_ht_gen, 0, sizeof(m4_buf_ht_gen));
            m4_buf_cur_gen = 1;
        }
    }
    if (st->rec_n >= (uint32_t)M4_BUF_REC_CAP || st->node_n + (uint32_t)npages > (uint32_t)M4_BUF_NODE_CAP) return 0;
    uint16_t ri = (uint16_t)st->rec_n++;
    m4_buf_recs[ri] = (struct m4_buf_rec){ lo, hi, (uint8_t)is_write };
    if (lo < st->small_any_lo) st->small_any_lo = lo;
    if (hi > st->small_any_hi) st->small_any_hi = hi;
    if (is_write) {
        if (lo < st->small_w_lo) st->small_w_lo = lo;
        if (hi > st->small_w_hi) st->small_w_hi = hi;
        st->small_w_n++;
    }
    for (u64 p = p0; p <= p1; p++) {
        uint32_t b = m4_buf_page_bucket(p);
        uint16_t ni = (uint16_t)st->node_n++;
        uint16_t prev_h = (m4_buf_ht_gen[b] == m4_buf_cur_gen) ? m4_buf_ht_head[b] : 0xffffu;
        m4_buf_nodes[ni] = (struct m4_buf_node){ ri, prev_h };
        m4_buf_ht_head[b] = ni;
        m4_buf_ht_gen[b] = m4_buf_cur_gen;
    }
    return 1;
}

static inline int m4_buf_record_whole_read(struct m4_buf_state *st, u64 lo, u64 hi)
{
    if (lo >= hi) return 1;
    for (uint32_t i = 0; i < st->large_n; i++) {
        const struct m4_buf_rec *r = &m4_buf_large[i];
        if (!r->is_write && lo >= r->lo && hi <= r->hi) return 1;
    }
    if (st->large_n >= (uint32_t)M4_BUF_LARGE_CAP) return 0;
    m4_buf_large[st->large_n++] = (struct m4_buf_rec){ lo, hi, 0 };
    return 1;
}

static inline uint32_t m4_tex_bucket(uintptr_t base, uint16_t lvl, uint16_t slc)
{
    return (uint32_t)(((base >> 6) ^ ((u64)lvl * 2654435761ull) ^ ((u64)slc * 40503ull)) & (M4_UP_HT_SZ - 1));
}

static inline int m4_tex_has_hazard(uint32_t up_seen_n, uintptr_t base, uint16_t lvl, uint16_t slc,
                                    uint32_t x0, uint32_t y0, uint32_t z0, uint32_t x1, uint32_t y1, uint32_t z1,
                                    int is_write)
{
    if (up_seen_n == 0) return 0;
    uint32_t bucket = m4_tex_bucket(base, lvl, slc);
    if (m4_up_ht_gen[bucket] != m4_up_cur_gen) return 0;
    for (uint16_t idx = m4_up_ht_head[bucket]; idx != 0xffffu; ) {
        const struct m4_up_rec *r = &m4_up_recs[idx];
        if ((is_write || r->is_write)
            && r->base == base && r->lvl == lvl && r->slc == slc
            && x0 < r->x1 && x1 > r->x0 && y0 < r->y1 && y1 > r->y0 && z0 < r->z1 && z1 > r->z0) {
            return 1;
        }
        idx = r->next;
    }
    return 0;
}

static inline int m4_tex_record(uint32_t *up_seen_n, uintptr_t base, uint16_t lvl, uint16_t slc,
                                uint32_t x0, uint32_t y0, uint32_t z0, uint32_t x1, uint32_t y1, uint32_t z1,
                                int is_write)
{
    if (*up_seen_n == 0) {
        if (++m4_up_cur_gen == 0) {
            memset(m4_up_ht_gen, 0, sizeof(m4_up_ht_gen));
            m4_up_cur_gen = 1;
        }
    }
    if (*up_seen_n >= (uint32_t)M4_UP_REC_CAP) return 0;
    uint32_t bucket = m4_tex_bucket(base, lvl, slc);
    uint16_t ri = (uint16_t)(*up_seen_n)++;
    uint16_t prev = (m4_up_ht_gen[bucket] == m4_up_cur_gen) ? m4_up_ht_head[bucket] : 0xffffu;
    m4_up_recs[ri] = (struct m4_up_rec){ base, lvl, slc, prev, (uint8_t)is_write, 0, x0, y0, z0, x1, y1, z1 };
    m4_up_ht_head[bucket] = ri;
    m4_up_ht_gen[bucket] = m4_up_cur_gen;
    return 1;
}

static NTSTATUS submit_mtl4(struct submit_args *a)
{
    a->drains = 0;
    a->drain_empty = 0;
    a->drain_ns = 0;
    if (@available(macOS 26.0, *)) {
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        u64 sub_enter_ns = stats_enabled() ? now_ns() : 0;
        pthread_mutex_lock(&submit_lock);
        int locked = 1;
        if (gpu_dead()) {
            u64 dser = ++last_serial;
            last_direct_serial = dser;
            mark_serial_done(dser);
            pthread_mutex_unlock(&submit_lock);
            a->serial = dser;
            a->ok = 1;
            return 0;
        }
        int err_info = error_info_level();
        int use_compute = async_compute_on && mtl4_q[1] && compute_event && compute_order_event && ((a->flags & 1) != 0);
        int qid = use_compute ? 1 : 0;
        id<MTL4CommandQueue> q4 = mtl4_q[qid];
        id<MTL4ArgumentTable> at_c = mtl4_at_c[qid];
        id<MTLFence> qfence4 = mtl4_fence[qid];

        int sync_mode = mtl4_sync_mode();
        int use_qbar = (sync_mode != 1);
        int use_fence = (sync_mode != 0);
        const MTL4VisibilityOptions bar_vis = MTL4VisibilityOptionDevice;
        const MTL4VisibilityOptions q_vis = (MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias);
        int mesh_war = mtl4_mesh_war_mode();

        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("MACBOX_METAL_SERIAL_COMPUTE");
            if (!v || !v[0] || strcmp(v, "0") == 0) serial_compute = 0;
            else if (strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "pipeline") == 0) serial_compute = 2;
            else serial_compute = 1;
        }
        static int tbdr_pipeline = -1;
        if (tbdr_pipeline < 0) {
            const char *v = getenv("MACBOX_METAL_TBDR_PIPELINE");
            tbdr_pipeline = (!v || strcmp(v, "0") != 0);
        }
        static int merge_passes = -1;
        if (merge_passes < 0) {
            const char *v = getenv("MACBOX_METAL_MERGE_PASSES");
            merge_passes = (!v || strcmp(v, "0") != 0);
        }
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("MACBOX_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 3;
        }
        static id<MTLDepthStencilState> default_depth4 = nil;
        if (!default_depth4) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth4 = [device newDepthStencilStateWithDescriptor:dd];
        }

        int st_on = stats_enabled();
        u64 st_enc_t0 = st_on ? now_ns() : 0;
        u64 st_cenc = 0, st_renc = 0, st_benc = 0, st_rpipe = 0, st_rmerge = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0;
        u64 st_bc = 0, st_bc_imp = 0, st_bc_narrow = 0, st_bc_res = 0, st_bc_skip = 0, st_br = 0;
        u64 st_sdepth = 0, st_cuav = 0, st_rcom = 0, st_rcom_ns = 0, st_r_ns = 0, st_rw_ns = 0, st_rr_ns = 0, st_extra_cbs = 0;

        u64 dbg_step = 0, dbg_at = 0, dbg_kind = 0, dbg_len = 0;
        int sub_cb_committed = 0;
        id<MTL4ComputeCommandEncoder> ce4 = nil;
        id<MTL4RenderCommandEncoder> r4 = nil;
        id<MTL4CommandAllocator> alloc4 = nil;
        id<MTL4CommandBuffer> cb4 = nil;
        dispatch_semaphore_t slot_sem = nil;
        int slot_held = 0;
        u64 *clamped_at = NULL, *rect_offs = NULL;
        NSMutableArray *cb_retain = nil;
        NSMutableArray *cb_unresident = nil;
        NSMutableArray<id<MTLBuffer>> *detile_keep = nil;
        id<MTLResidencySet> detile_overflow = nil;
        int detile_overflow_requested = 0;
        int detile_used_slots[16], detile_used_n = 0;
        int detile_jobs_used_slots[16], detile_jobs_used_n = 0;
        u64 detile_done_serial = 0;
        int detile_done_loaded = 0;

        int fence_armed = mtl4_fence_armed[qid];
        int rfence_armed = (qid == 0) ? mtl4_rfence_armed : 0;
        int last_was_render = mtl4_last_was_render[qid];
        int render_bar_pending = mtl4_render_bar_pending[qid];
        int nonrender_pending = mtl4_nonrender_pending[qid];
        int saved_fence_armed = fence_armed;
        int saved_rfence_armed = rfence_armed;
        int saved_last_was_render = last_was_render;
        int saved_render_bar = render_bar_pending;
        int saved_nonrender = nonrender_pending;
        u64 saved_rt_event_waited = atomic_load_explicit(&rt_event_waited, memory_order_relaxed);
        int mfx_post_bar = 0;
        static int opt_cb_stores = -1;
        if (opt_cb_stores < 0) {
            const char *v = getenv("MACBOX_METAL_OPT_CB_STORES");
            opt_cb_stores = v && strcmp(v, "1") == 0;
        }
        u64 render_scan_end = 0;
        int cb_encoded = 0;
        int stream_waited = 0;

        MTLStages ce4_stages_dirty = 0;
        MTLStages ce4_bar_pend_s = 0;
        int compute_dirty = 0, typed_read_inval_pending = 0, buf_wrote_since_tex_bar = 0;
        int compute_wrote_since_enc = 0, ind_c_saw_barrier = 0;
        int render_dirty = 0, rect_expanded_next = 0, in_shadow_sync = 0, depth_scratch_dirty = 0;
        int r4_bound_mesh = 0, r4_bound_obj = 0, r4_mesh_drew = 0;
        uint32_t r4_mesh_tog = 0;

        uint32_t up_seen_n = 0;
        int blit_untracked = 0;
        struct m4_buf_state blit_buf;
        m4_buf_state_reset(&blit_buf);
        struct { u64 h; uintptr_t base; uint16_t rel_lvl, rel_slc; MTLBlitOption opt; uint8_t is_bb; } up_tex_cache[64] = {{0}};
        struct { u64 h, gpu, len; } buf_va_cache[16] = {{0}};

        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        MTLPixelFormat packed_color_target = MTLPixelFormatInvalid;
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        __unsafe_unretained id<MTLRenderPipelineState> cur_rpipe_obj = nil;
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        u64 cur_vp_n = 0, cur_vp[48] = {0}, cur_sc_n = 0, cur_sc[32] = {0};
        u64 cur_vb_buf[32] = {0}, cur_vb_off[32] = {0}, cur_vb_str[32] = {0};
        uint8_t cur_vb_set[32] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        u64 pass_w = 0, pass_h = 0;
        u64 cur_pass_o[52];
        int has_cur_pass = 0, skip_next_pass = 0, pass_waited_all_render = 1;

#define M4_DBG_MARK(st, pos, knd, ln) do { \
            dbg_step = (st); dbg_at = (pos); dbg_kind = (knd); dbg_len = (ln); \
            a->bad = (pos); \
            a->serial = 0xBEEF000000000000ull | (((u64)(st) & 0xffull) << 40) | (((u64)(pos) & 0xffffffull) << 16) | ((u64)(knd) & 0xffffull); \
        } while (0)
        @try {
        M4_DBG_MARK(1, 0, 0, 0);

        // Pre-scan stream to size resident scratch, TLAB, rect-expand, and depth-sync pools.
        u64 indirect = 0, scratch_bytes = 16;
        u64 tlab_bytes = a->words ? (256ull * 1024ull) : 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        u64 sync_depth_run_bytes = 0, sync_depth_run_count = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0 || i + l > a->words) break;
            int is_write_sdepth = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = clamp_record_bytes(w[i + 1]);
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
                else if (w[i + 1] >= 4) tlab_bytes += 64;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 rect_records = (w[i + 5] >> 32) ? (w[i + 5] >> 32) : 1;
                u64 out_b = rect_records * (w[i + 5] & 0xffffffffu) * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
                tlab_bytes += 512;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                tlab_bytes += 64;
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    is_write_sdepth = 1;
                    if (sync_depth_run_count >= 64) { sync_depth_run_bytes = 0; sync_depth_run_count = 0; }
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    sync_depth_run_bytes += sb;
                    sync_depth_run_count++;
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                }
            } else if (k == K_CLEAR_UAV || k == K_SHADOW_SYNC || k == K_DETILE_UPLOAD || k == K_SPATIAL_UPSCALE) {
                tlab_bytes += 64;
            } else if (k == K_DRAW_GEOMETRY || k == K_TEMPORAL_UPSCALE || k == K_METALFX_INTERPOLATE) {
                tlab_bytes += 128;
            }
            if (!is_write_sdepth) { sync_depth_run_bytes = 0; sync_depth_run_count = 0; }
            i += l;
        }

        static u64 rect4_serial[2][16], depth4_serial[2][16];
        static __strong id<MTLBuffer> rect4_buf[2][16], depth4_buf[2][16];
        static u64 scr4_serial[2][MTL4_CMD_RING], tlab4_serial[2][MTL4_CMD_RING];
        static __strong id<MTLBuffer> scr4_buf[2][MTL4_CMD_RING], tlab4_buf[2][MTL4_CMD_RING];

        u64 done_serial = (indirect || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes)
            ? (use_compute ? compute_event.signaledValue : event.signaledValue) : 0;
        int scr_slot = -1, tlab_slot = -1, rect_slot = -1, depth_slot = -1;
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? mtl4_acquire_private_scratch(rect4_buf[qid], rect4_serial[qid], 16, rect_scratch_bytes, done_serial, &rect_slot, &cb_unresident) : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? mtl4_acquire_private_scratch(depth4_buf[qid], depth4_serial[qid], 16, sync_depth_max_bytes, done_serial, &depth_slot, &cb_unresident) : nil;
        rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;

        id<MTLBuffer> scratch = nil;
        u64 scratch_used = 16, indirect_seen = 0;
        if (indirect) {
            for (int i = 0; i < MTL4_CMD_RING; i++) {
                if (scr4_buf[qid][i] && scr4_serial[qid][i] <= done_serial && scr4_buf[qid][i].length >= scratch_bytes) {
                    scratch = scr4_buf[qid][i]; scr_slot = i; break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535ull) & ~65535ull;
                scratch = [device newBufferWithLength:(NSUInteger)want
                                              options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    make_resident(scratch);
                    for (int i = 0; i < MTL4_CMD_RING; i++) {
                        if (!scr4_buf[qid][i] || scr4_serial[qid][i] <= done_serial) {
                            if (scr4_buf[qid][i]) unmake_resident(scr4_buf[qid][i]);
                            scr4_buf[qid][i] = scratch; scr_slot = i; break;
                        }
                    }
                    if (scr_slot < 0) {
                        if (!cb_unresident) cb_unresident = [NSMutableArray new];
                        [cb_unresident addObject:scratch];
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            clamped_at = calloc(indirect, sizeof(u64));
        }

        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        MTLGPUAddress tlab_gpu = 0;
        u64 tlab_cap = 0, tlab_used = 0;
        if (tlab_bytes) {
            for (int i = 0; i < MTL4_CMD_RING; i++) {
                if (tlab4_buf[qid][i] && tlab4_serial[qid][i] <= done_serial && tlab4_buf[qid][i].length >= tlab_bytes) {
                    tlab = tlab4_buf[qid][i]; tlab_slot = i; break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143ull) & ~262143ull;
                if (want < 1048576ull) want = 1048576ull;
                tlab = [device newBufferWithLength:(NSUInteger)want
                                           options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    make_resident(tlab);
                    for (int i = 0; i < MTL4_CMD_RING; i++) {
                        if (!tlab4_buf[qid][i] || tlab4_serial[qid][i] <= done_serial) {
                            if (tlab4_buf[qid][i]) unmake_resident(tlab4_buf[qid][i]);
                            tlab4_buf[qid][i] = tlab; tlab_slot = i; break;
                        }
                    }
                    if (tlab_slot < 0) {
                        if (!cb_unresident) cb_unresident = [NSMutableArray new];
                        [cb_unresident addObject:tlab];
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_gpu = tlab.gpuAddress;
                tlab_cap = tlab.length;
            }
        }

        int slot = (int)(mtl4_ring_idx[qid]++ % MTL4_CMD_RING);
        slot_sem = mtl4_slot_sem[qid][slot];
        if (!mtl4_wait_sem(slot_sem, "submit_slot", qid)) {
            free(clamped_at); clamped_at = NULL;
            free(rect_offs); rect_offs = NULL;
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            u64 dser = ++last_serial;
            if (use_compute) atomic_store_explicit(&last_compute_serial, dser, memory_order_release);
            else atomic_store_explicit(&last_direct_serial, dser, memory_order_release);
            bump_shared_event(use_compute ? compute_event : event, dser);
            mark_serial_done(dser);
            locked = 0; pthread_mutex_unlock(&submit_lock);
            a->serial = dser;
            a->ok = 1;
            return 0;
        }
        slot_held = 1;
        alloc4 = mtl4_alloc[qid][slot];
        cb4 = mtl4_cb[qid][slot];
        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        if (err_info) {
            cb4.label = [NSString stringWithFormat:@"mtl4-submit#%llu%s",
                         (unsigned long long)(last_serial + 1), use_compute ? ":compute" : ""];
        }

#define M4_TLAB(ptr, sz) mtl4_tlab_push(tlab_ptr, tlab_gpu, &tlab_used, tlab_cap, (ptr), (sz), &cb_retain, &cb_unresident)
#define M4_ALL_RENDER (MTLStageVertex | MTLStageFragment | MTLStageObject | MTLStageMesh)
#define M4_CE_ALL3 (MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
#define M4_ALL_GPU (M4_ALL_RENDER | M4_CE_ALL3)
#define M4_RESET_C() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; } while (0)
#define M4_RESET_R() do { cur_rpipe = 0; cur_rpipe_obj = nil; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_vp_n = 0; cur_sc_n = 0; memset(cur_vb_set, 0, sizeof(cur_vb_set)); r4_bound_mesh = 0; r4_bound_obj = 0; r4_mesh_drew = 0; } while (0)
#define M4_BLIT_RESET() do { up_seen_n = 0; blit_untracked = 0; m4_buf_state_reset(&blit_buf); } while (0)
#define M4_BLIT_MARK_UNTRACKED() do { up_seen_n = 0; blit_untracked = 1; m4_buf_state_reset(&blit_buf); } while (0)
#define M4_MESH_DIRTY_WAR(is_obj) do { \
            if (mesh_war && mtl4_mesh_war_buf) { \
                MTLGPUAddress _wa = mtl4_mesh_war_buf.gpuAddress + (((r4_mesh_tog++) & 1u) ? 16ull : 0ull); \
                [mtl4_at_r[2] setAddress:_wa atIndex:30]; \
                if (is_obj) [mtl4_at_r[3] setAddress:_wa atIndex:30]; \
            } \
        } while (0)
#define M4_BUF_INFO(bh, bobj, out_gpu, out_len) do { \
            u64 _bh = (bh); \
            unsigned _bslot = (unsigned)((_bh >> 4) & 15u); \
            if (buf_va_cache[_bslot].h == _bh) { \
                (out_gpu) = buf_va_cache[_bslot].gpu; \
                (out_len) = buf_va_cache[_bslot].len; \
            } else { \
                __unsafe_unretained id<MTLBuffer> _bo = (bobj); \
                mtl4_ensure_buf_resident(_bo); \
                (out_gpu) = _bo ? (u64)_bo.gpuAddress : 0ull; \
                (out_len) = _bo ? (u64)_bo.length : 0ull; \
                buf_va_cache[_bslot].h = _bh; \
                buf_va_cache[_bslot].gpu = (out_gpu); \
                buf_va_cache[_bslot].len = (out_len); \
            } \
        } while (0)
#define M4_TEX_INFO(th, tobj, out_base, out_rlvl, out_rslc, out_opt, out_bb) do { \
            u64 _th = (th); \
            unsigned _tslot = (unsigned)((_th >> 4) & 63u); \
            if (up_tex_cache[_tslot].h == _th) { \
                (out_base) = up_tex_cache[_tslot].base; \
                (out_rlvl) = up_tex_cache[_tslot].rel_lvl; \
                (out_rslc) = up_tex_cache[_tslot].rel_slc; \
                (out_opt) = up_tex_cache[_tslot].opt; \
                (out_bb) = up_tex_cache[_tslot].is_bb; \
            } else { \
                __unsafe_unretained id<MTLTexture> _to = (tobj); \
                __unsafe_unretained id<MTLTexture> _par = _to.parentTexture; \
                (out_base) = (uintptr_t)(__bridge void *)(_par ? _par : _to); \
                (out_rlvl) = _par ? (uint16_t)_to.parentRelativeLevel : 0u; \
                (out_rslc) = _par ? (uint16_t)_to.parentRelativeSlice : 0u; \
                (out_opt) = plane_option(_to, 0); \
                (out_bb) = (_to.buffer != nil || (_par && _par.buffer != nil)) ? 1u : 0u; \
                up_tex_cache[_tslot].h = _th; \
                up_tex_cache[_tslot].base = (out_base); \
                up_tex_cache[_tslot].rel_lvl = (out_rlvl); \
                up_tex_cache[_tslot].rel_slc = (out_rslc); \
                up_tex_cache[_tslot].opt = (out_opt); \
                up_tex_cache[_tslot].is_bb = (out_bb); \
            } \
        } while (0)
#define M4_CE_SYNC(after_s, before_s) do { \
            MTLStages _as = (after_s) | ce4_bar_pend_s; \
            ce4_bar_pend_s = 0; \
            [ce4 barrierAfterEncoderStages:_as beforeEncoderStages:(before_s) visibilityOptions:bar_vis]; \
        } while (0)
#define M4_FLUSH_CE_BAR(before_s) do { \
            if (ce4_bar_pend_s) { \
                MTLStages _ps = ce4_bar_pend_s; \
                ce4_bar_pend_s = 0; \
                [ce4 barrierAfterEncoderStages:_ps beforeEncoderStages:(before_s) visibilityOptions:bar_vis]; \
            } \
        } while (0)
#define M4_FLUSH_TYPED_READ_INVAL(hdr) do { \
            if (__builtin_expect(typed_read_inval_pending, 0) && ce4 \
                && (!((hdr) & K_DISPATCH_HAS_WRITE_MASK) || ((hdr) & K_DISPATCH_READ_TYPED))) { \
                ce4_bar_pend_s |= MTLStageDispatch; \
                M4_FLUSH_CE_BAR(M4_CE_ALL3); \
                st_bc++; st_bc_narrow++; \
                compute_dirty = 0; \
                typed_read_inval_pending = 0; \
                buf_wrote_since_tex_bar = 0; \
            } \
        } while (0)
#define M4_END_CE4 do { \
            if (ce4) { \
                ce4_bar_pend_s = 0; \
                if (use_fence) { \
                    [ce4 updateFence:qfence4 afterEncoderStages:M4_CE_ALL3]; \
                    fence_armed = 1; \
                    if (qid == 0) { rfence_armed = 0; render_bar_pending = 0; } \
                } \
                if (use_qbar) { \
                    [ce4 barrierAfterStages:M4_CE_ALL3 beforeQueueStages:M4_ALL_GPU visibilityOptions:q_vis]; \
                } \
                [ce4 endEncoding]; \
                ce4 = nil; \
                ce4_stages_dirty = 0; compute_dirty = 0; \
                buf_wrote_since_tex_bar = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; \
                depth_scratch_dirty = 0; M4_BLIT_RESET(); M4_RESET_C(); \
            } \
        } while (0)
#define M4_END_R4 do { \
            if (r4) { \
                if (use_fence) { \
                    if (qid == 0 && tbdr_pipeline) { \
                        [r4 updateFence:mtl4_rfence afterEncoderStages:M4_ALL_RENDER]; \
                        rfence_armed = 1; \
                    } else { \
                        [r4 updateFence:qfence4 afterEncoderStages:M4_ALL_RENDER]; \
                        fence_armed = 1; \
                    } \
                } \
                if (use_qbar) { \
                    [r4 barrierAfterStages:M4_ALL_RENDER beforeQueueStages:M4_ALL_GPU visibilityOptions:q_vis]; \
                } \
                [r4 endEncoding]; \
                r4 = nil; render_dirty = 0; rect_expanded_next = 0; \
                pass_w = 0; pass_h = 0; pass_waited_all_render = 1; has_cur_pass = 0; skip_next_pass = 0; \
                packed_color_target = MTLPixelFormatInvalid; \
                M4_RESET_R(); \
            } \
        } while (0)
#define M4_OPEN_CE4 do { \
            if (!ce4) { \
                M4_END_R4; \
                ce4 = [cb4 computeCommandEncoder]; \
                if (ce4) { \
                    st_cenc++; cb_encoded = 1; \
                    if (__builtin_expect(err_info > 0, 0)) \
                        ce4.label = [NSString stringWithFormat:@"mtl4-compute#%llu", (unsigned long long)st_cenc]; \
                    if (use_qbar || mfx_post_bar) { \
                        [ce4 barrierAfterQueueStages:(mfx_post_bar ? MTLStageAll : M4_ALL_GPU) \
                                        beforeStages:M4_CE_ALL3 visibilityOptions:q_vis]; \
                        mfx_post_bar = 0; \
                    } \
                    if (use_fence) { \
                        if (fence_armed) [ce4 waitForFence:qfence4 beforeEncoderStages:M4_CE_ALL3]; \
                        if (qid == 0 && rfence_armed) [ce4 waitForFence:mtl4_rfence beforeEncoderStages:M4_CE_ALL3]; \
                    } \
                    [ce4 setArgumentTable:at_c]; \
                    last_was_render = 0; render_bar_pending = 0; nonrender_pending = 1; \
                } \
            } \
        } while (0)
#define M4_PREP_DISPATCH do { \
            M4_OPEN_CE4; \
            M4_FLUSH_CE_BAR(M4_CE_ALL3); \
            if (ce4_stages_dirty & MTLStageBlit) { \
                M4_CE_SYNC(MTLStageBlit, M4_CE_ALL3); \
                ce4_stages_dirty &= ~MTLStageBlit; \
                M4_BLIT_RESET(); \
            } \
            if (serial_compute == 1 && compute_dirty) { \
                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3); \
                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0; \
            } \
        } while (0)
#define M4_PREP_BLIT do { \
            M4_OPEN_CE4; \
            M4_FLUSH_CE_BAR(M4_CE_ALL3); \
            if (ce4_stages_dirty & MTLStageDispatch) { \
                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3); \
                ce4_stages_dirty &= ~MTLStageDispatch; \
                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0; \
            } \
        } while (0)
#define M4_PRE_MFX_SYNC do { \
            if (ce4) { \
                if (use_qbar) [ce4 barrierAfterStages:M4_CE_ALL3 beforeQueueStages:MTLStageAll visibilityOptions:q_vis]; \
                M4_END_CE4; \
            } else if (r4) { \
                if (use_qbar) [r4 barrierAfterStages:M4_ALL_RENDER beforeQueueStages:MTLStageAll visibilityOptions:q_vis]; \
                M4_END_R4; \
            } \
        } while (0)
#define M4_WAIT_DEPS() do { \
            if (!stream_waited) { \
                if (!use_compute) { \
                    if (queue_order_event && queue_order_seq > mtl4_last_qseq) { \
                        id<MTLEvent> _wev = (queue_order_fast && !atomic_load_explicit(&order_fault_seen, memory_order_acquire)) \
                            ? queue_order_fast : (id<MTLEvent>)queue_order_event; \
                        [q4 waitForEvent:_wev value:queue_order_seq]; \
                    } \
                    if (a->wait_other > 0 && compute_event) { \
                        u64 _c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire); \
                        u64 _c_wait = a->wait_other < _c_max ? a->wait_other : _c_max; \
                        if (_c_wait > 0 && compute_event.signaledValue < _c_wait) { \
                            [q4 waitForEvent:compute_event value:_c_wait]; \
                        } \
                    } \
                    if (rt_event) { \
                        u64 _rt_cur = atomic_load_explicit(&rt_refit_event_val, memory_order_acquire); \
                        u64 _rt_waited = atomic_load_explicit(&rt_event_waited, memory_order_relaxed); \
                        if (_rt_cur > _rt_waited) { \
                            [q4 waitForEvent:rt_event value:_rt_cur]; \
                            atomic_store_explicit(&rt_event_waited, _rt_cur, memory_order_release); \
                        } \
                    } \
                } else { \
                    if (compute_order_event && compute_order_seq > mtl4_last_cseq) { \
                        [q4 waitForEvent:compute_order_event value:compute_order_seq]; \
                    } \
                    u64 _c_ser = atomic_load_explicit(&last_compute_serial, memory_order_relaxed); \
                    if (compute_event && _c_ser > 0 && compute_event.signaledValue < _c_ser) { \
                        [q4 waitForEvent:compute_event value:_c_ser]; \
                    } \
                    u64 _d_max = atomic_load_explicit(&last_direct_serial, memory_order_acquire); \
                    u64 _d_wait = a->wait_other < _d_max ? a->wait_other : _d_max; \
                    if (last_upload_serial > _d_wait && last_upload_serial > completed_serial()) { \
                        _d_wait = last_upload_serial; \
                    } \
                    if (_d_wait > 0 && event && event.signaledValue < _d_wait) { \
                        [q4 waitForEvent:event value:_d_wait]; \
                    } \
                    if (rt_tlas_event) { \
                        u64 _tv = atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire); \
                        if (_tv > 0 && rt_tlas_event.signaledValue < _tv) { \
                            [q4 waitForEvent:rt_tlas_event value:_tv]; \
                        } \
                    } \
                    if (rt_event) { \
                        u64 _rt_cur = atomic_load_explicit(&rt_refit_event_val, memory_order_acquire); \
                        if (_rt_cur > 0 && rt_event.signaledValue < _rt_cur) { \
                            [q4 waitForEvent:rt_event value:_rt_cur]; \
                        } \
                    } \
                } \
                stream_waited = 1; \
            } \
        } while (0)
#define M4_FLUSH_SUB_CB(drain_wait_v, wait_self_event) do { \
            M4_END_CE4; \
            M4_END_R4; \
            commit_residency_added(st_on, &st_rcom, &st_rcom_ns, &st_r_ns, &st_rw_ns, &st_rr_ns); \
            if (cb_encoded && !gpu_dead()) { \
                id<MTLResidencySet> _sub_ovf = detile_overflow; \
                if (_sub_ovf) { \
                    [_sub_ovf commit]; \
                    [_sub_ovf requestResidency]; \
                    detile_overflow_requested = 1; \
                    [cb4 useResidencySet:_sub_ovf]; \
                } \
                mtl4_attach_residency(cb4); \
                [cb4 endCommandBuffer]; \
                M4_WAIT_DEPS(); \
                id<MTL4CommandBuffer> _sub_cb = cb4; \
                dispatch_semaphore_t _sub_sem = slot_sem; \
                dispatch_semaphore_t _dr_wsem = (drain_wait_v) ? dispatch_semaphore_create(0) : nil; \
                NSMutableArray *_sub_retain = cb_retain; \
                cb_retain = nil; \
                id<MTLSharedEvent> _sub_ev = use_compute ? compute_order_event : queue_order_event; \
                u64 _sub_qseq = _sub_ev ? (use_compute ? ++compute_order_seq : ++queue_order_seq) : 0; \
                MTL4CommitOptions *_sub_opts = [MTL4CommitOptions new]; \
                [_sub_opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { \
                    (void)scratch; (void)tlab; (void)rect_scratch; (void)depth_scratch; \
                    (void)detile_keep; (void)_sub_retain; \
                    if (_sub_ovf) [_sub_ovf endResidency]; \
                    if (fb.error) { \
                        if (error_word) atomic_fetch_add(error_word, 1); \
                        mtl4_check_gpu_revoked(fb.error); \
                        if (_sub_qseq > 0) { \
                            if (!use_compute) order_release(_sub_qseq); \
                            else bump_shared_event(_sub_ev, _sub_qseq); \
                        } \
                        static _Atomic u64 m4_sub_err; \
                        if (atomic_fetch_add(&m4_sub_err, 1) < 8) { \
                            say_memory("a Metal 4 sub-CB GPU error"); \
                            fprintf(stderr, "macbox_metal: Metal 4 sub-CB failed: code %ld, %s\n", \
                                    (long)fb.error.code, fb.error.localizedDescription.UTF8String ?: "?"); \
                            log_encoder_infos(fb.error); \
                        } \
                    } else if (gpu_word && fb.GPUEndTime > fb.GPUStartTime && (fb.GPUEndTime - fb.GPUStartTime) < 60.0) { \
                        atomic_fetch_add(gpu_word, (u64)((fb.GPUEndTime - fb.GPUStartTime) * 1e9)); \
                        if (st_on) stats_note_gpu_span(fb.GPUStartTime, fb.GPUEndTime); \
                    } \
                    if (_dr_wsem) dispatch_semaphore_signal(_dr_wsem); \
                    dispatch_semaphore_signal(_sub_sem); \
                }]; \
                [q4 commit:&_sub_cb count:1 options:_sub_opts]; \
                if (_sub_qseq > 0) { \
                    if (!use_compute && queue_order_fast) [q4 signalEvent:queue_order_fast value:_sub_qseq]; \
                    [q4 signalEvent:_sub_ev value:_sub_qseq]; \
                    if (use_compute) mtl4_last_cseq = _sub_qseq; else mtl4_last_qseq = _sub_qseq; \
                    if (wait_self_event) { \
                        id<MTLEvent> _sev = (!use_compute && queue_order_fast && !atomic_load_explicit(&order_fault_seen, memory_order_acquire)) \
                            ? queue_order_fast : (id<MTLEvent>)_sub_ev; \
                        [q4 waitForEvent:_sev value:_sub_qseq]; \
                    } \
                } \
                if (_dr_wsem) (void)mtl4_wait_sem(_dr_wsem, "drain_wait", qid); \
                detile_overflow = nil; \
                detile_overflow_requested = 0; \
                sub_cb_committed = 1; \
                st_extra_cbs++; \
                slot_held = 0; \
                slot = (int)(mtl4_ring_idx[qid]++ % MTL4_CMD_RING); \
                slot_sem = mtl4_slot_sem[qid][slot]; \
                if (mtl4_wait_sem(slot_sem, "sub_cb_slot", qid)) { \
                    slot_held = 1; \
                    alloc4 = mtl4_alloc[qid][slot]; \
                    cb4 = mtl4_cb[qid][slot]; \
                    [alloc4 reset]; \
                    [cb4 beginCommandBufferWithAllocator:alloc4]; \
                } else { \
                    ok = 0; \
                } \
                cb_encoded = 0; \
            } \
        } while (0)
#define M4_FG_SNAP_RUN(req_) do { \
            struct fg_snap_plan _fgp; \
            if (!cb_retain) cb_retain = [NSMutableArray new]; \
            if (fg_snap_prepare(&(req_), cb_retain, &_fgp)) { \
                M4_PREP_DISPATCH; \
                if (compute_dirty) { \
                    M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3); \
                    typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0; \
                } \
                [ce4 setComputePipelineState:_fgp.pso]; M4_RESET_C(); \
                [at_c setTexture:(req_).depth.gpuResourceID atIndex:0]; \
                [at_c setTexture:(req_).motion.gpuResourceID atIndex:1]; \
                [at_c setTexture:_fgp.snap_d.gpuResourceID atIndex:2]; \
                [at_c setTexture:_fgp.snap_m.gpuResourceID atIndex:3]; \
                [at_c setAddress:M4_TLAB(&_fgp.sa, sizeof(_fgp.sa)) atIndex:0]; \
                [ce4 dispatchThreadgroups:MTLSizeMake((_fgp.dw + 15) / 16, (_fgp.dh + 15) / 16, 1) \
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)]; \
                ce4_stages_dirty |= MTLStageDispatch; \
                fg_snap_w = _fgp.dw; fg_snap_h = _fgp.dh; \
                fg_snap_mv_sx = (req_).mv_sx * ((float)_fgp.dw / (float)_fgp.sw); \
                fg_snap_mv_sy = (req_).mv_sy * ((float)_fgp.dh / (float)_fgp.sh); \
                fg_snap_near = (req_).near_p; fg_snap_far = (req_).far_p; \
                fg_snap_fov = (req_).fov; fg_snap_dt = (req_).dt; \
                fg_snap_depth_rev = (req_).depth_rev ? 1 : 0; \
                fg_snap_reset = (req_).reset ? 1 : 0; \
                fg_snap_auto = (req_).is_auto ? 1 : 0; \
                atomic_store_explicit(&fg_snap_cal, (req_).calibrating ? 1 : 0, memory_order_relaxed); \
                atomic_store_explicit(&fg_snap_valid, 1, memory_order_release); \
                atomic_store_explicit(&fg_snap_ever, 1, memory_order_relaxed); \
                atomic_fetch_add(&fg_snaps_taken, 1); \
            } \
        } while (0)

        static MTL4RenderPassDescriptor *reusable_pass4 = nil;
        static MTLRenderPassColorAttachmentDescriptor *reusable_c4[8];
        static MTLRenderPassDepthAttachmentDescriptor *reusable_d4;
        static MTLRenderPassStencilAttachmentDescriptor *reusable_s4;
        if (!reusable_pass4) {
            reusable_pass4 = [MTL4RenderPassDescriptor new];
            for (int ci = 0; ci < 8; ci++) reusable_c4[ci] = reusable_pass4.colorAttachments[ci];
            reusable_d4 = reusable_pass4.depthAttachment;
            reusable_s4 = reusable_pass4.stencilAttachment;
        }

        u64 at = 0;
        int ok = 1;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            M4_DBG_MARK(5, at, kind, len);
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            if (kind != K_SHADOW_SYNC) in_shadow_sync = 0;

            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    M4_PREP_DISPATCH;
                    if (direct_ind_c > 0 && o[5] == 0 && records == 1 && o[1]) {
                        if (compute_wrote_since_enc
                            && ((direct_ind_c == 2 && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8])))
                                || (direct_ind_c == 3 && ind_c_saw_barrier))) {
                            M4_END_CE4;
                            M4_PREP_DISPATCH;
                        } else if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                            M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                            st_bc_imp++;
                            compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                        }
                        M4_FLUSH_TYPED_READ_INVAL(header);
                        st_icu1++;
                        if (cur_cpipe != o[8]) {
                            [ce4 setComputePipelineState:OBJ(o[8])];
                            cur_cpipe = o[8];
                            if (__builtin_expect(err_info > 0, 0))
                                [ce4 insertDebugSignpost:cpipe_debug_label(o[8], "ind1")];
                        }
                        if (o[9] && cur_ch0 != o[9]) { [at_c setAddress:((id<MTLBuffer>)OBJ(o[9])).gpuAddress atIndex:0]; cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { [at_c setAddress:((id<MTLBuffer>)OBJ(o[10])).gpuAddress atIndex:1]; cur_ch1 = o[10]; }
                        if (o[12]) {
                            MTLGPUAddress a2 = M4_TLAB((const void *)(uintptr_t)o[11], o[12]);
                            [at_c setAddress:a2 atIndex:2];
                        }
                        __unsafe_unretained id<MTLBuffer> indb = OBJ(o[1]);
                        [ce4 dispatchThreadgroupsWithIndirectBuffer:(indb.gpuAddress + o[2])
                                              threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                        st_icc += 1;
                        ce4_stages_dirty |= MTLStageDispatch;
                        if (header & K_DISPATCH_HAS_WRITE_MASK) {
                            int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                                      | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0)
                                      | ((header & K_DISPATCH_WRITE_TYPED) ? 5 : 0);
                            compute_dirty |= wmask;
                            if (wmask & 1) buf_wrote_since_tex_bar = 1;
                            if (wmask) compute_wrote_since_enc = 1;
                        } else {
                            compute_dirty = 7; buf_wrote_since_tex_bar = 1; compute_wrote_since_enc = 1;
                        }
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                                if (dispatch_may_write_buffers(sh)) break;
                            } else if ((skind == K_DISPATCH && sl == 12 && !dispatch_may_write_buffers(sh))
                                       || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                       || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                            } else break;
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * clamp_record_bytes(2) + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off, .kind = 2,
                                            .stride = (uint32_t)co[3], .records = (uint32_t)co[4],
                                            .counted = co[5] != 0, .widest = (uint32_t)co[7],
                                            .vertices = 0, .min_vertices = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                    if (dispatch_may_write_buffers(sh)) break;
                                } else if ((skind == K_DISPATCH && sl == 12 && !dispatch_may_write_buffers(sh))
                                           || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                           || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                } else break;
                                si += sl;
                            }
                            if (compute_dirty & 5) {
                                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                            }
                            dispatch_clamp_batch4(ce4, at_c, scratch, jobs_off, ji);
                            st_icb++;
                            // End and reopen ce4 so indirect dispatch fetches wait on clamped args.
                            M4_END_CE4;
                            M4_PREP_DISPATCH;
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        st_bc_imp++;
                        compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                    }
                    M4_FLUSH_TYPED_READ_INVAL(header);
                    if (o[5] == 0 && records == 1) st_icu1++;
                    if (cur_cpipe != o[8]) {
                        [ce4 setComputePipelineState:OBJ(o[8])];
                        cur_cpipe = o[8];
                        if (__builtin_expect(err_info > 0, 0))
                            [ce4 insertDebugSignpost:cpipe_debug_label(o[8], "ind")];
                    }
                    if (o[9] && cur_ch0 != o[9]) { [at_c setAddress:((id<MTLBuffer>)OBJ(o[9])).gpuAddress atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [at_c setAddress:((id<MTLBuffer>)OBJ(o[10])).gpuAddress atIndex:1]; cur_ch1 = o[10]; }
                    if (o[12]) {
                        MTLGPUAddress a2 = M4_TLAB((const void *)(uintptr_t)o[11], o[12]);
                        [at_c setAddress:a2 atIndex:2];
                    }
                    MTLSize tg = MTLSizeMake(o[13], o[14], o[15]);
                    MTLGPUAddress scr_gpu = scratch.gpuAddress;
                    for (u64 r = 0; r < records; r++) {
                        if (r > 0 && serial_compute == 1) M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        [ce4 dispatchThreadgroupsWithIndirectBuffer:(scr_gpu + off + clamp_record_bytes(2) * r) threadsPerThreadgroup:tg];
                    }
                    st_icc += records;
                    ce4_stages_dirty |= MTLStageDispatch;
                    if (header & K_DISPATCH_HAS_WRITE_MASK) {
                        int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                                  | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0)
                                  | ((header & K_DISPATCH_WRITE_TYPED) ? 5 : 0);
                        compute_dirty |= wmask;
                        if (wmask & 1) buf_wrote_since_tex_bar = 1;
                        if (wmask) compute_wrote_since_enc = 1;
                    } else {
                        compute_dirty = 7; buf_wrote_since_tex_bar = 1; compute_wrote_since_enc = 1;
                    }
                    break;
                }
                if (!r4) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                render_dirty = 1;
                st_irc += records;
                MTLGPUAddress scr_gpu = scratch.gpuAddress;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3, .threads_per_patch = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .patches_per_object_group = (uint16_t)(vertices / 3), .control_points = 3,
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    if (!r4_bound_obj) { [r4 setArgumentTable:mtl4_at_r[3] atStages:MTLRenderStageObject]; r4_bound_obj = 1; }
                    if (!r4_bound_mesh) { [r4 setArgumentTable:mtl4_at_r[2] atStages:MTLRenderStageMesh]; r4_bound_mesh = 1; }
                    MTLGPUAddress ia = M4_TLAB(&info, sizeof(info));
                    [mtl4_at_r[3] setAddress:ia atIndex:5];
                    [mtl4_at_r[2] setAddress:ia atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [mtl4_at_r[3] setAddress:(scr_gpu + rec) atIndex:4];
                        [mtl4_at_r[2] setAddress:(scr_gpu + rec) atIndex:4];
                        M4_MESH_DIRTY_WAR(1);
                        [r4 drawMeshThreadgroupsWithIndirectBuffer:(scr_gpu + rec + 20)
                                       threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                         threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    break;
                }
                if (o[0] == 0 || (o[0] == 1 && rect_expanded_next)) {
                    MTLPrimitiveType prim = (MTLPrimitiveType)o[8];
                    for (u64 r = 0; r < records; r++)
                        [r4 drawPrimitives:prim indirectBuffer:(scr_gpu + off + 20 * r)];
                } else if (o[0] == 1) {
                    MTLPrimitiveType prim = (MTLPrimitiveType)o[8];
                    MTLIndexType itype = o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
                    __unsafe_unretained id<MTLBuffer> ibuf = OBJ(o[10]);
                    u64 ib_align = o[9] ? 3ull : 1ull;
                    u64 ib_len = (o[11] < ibuf.length) ? ((ibuf.length - o[11]) & ~ib_align) : 0;
                    if (ib_len) {
                        MTLGPUAddress ib_gpu = ibuf.gpuAddress + o[11];
                        for (u64 r = 0; r < records; r++)
                            [r4 drawIndexedPrimitives:prim indexType:itype indexBuffer:ib_gpu
                                    indexBufferLength:(NSUInteger)ib_len indirectBuffer:(scr_gpu + off + 20 * r)];
                    }
                } else {
                    if (!r4_bound_mesh) { [r4 setArgumentTable:mtl4_at_r[2] atStages:MTLRenderStageMesh]; r4_bound_mesh = 1; }
                    MTLSize obj_tg = MTLSizeMake(1, 1, 1);
                    MTLSize mesh_tg = MTLSizeMake(o[8], o[9], o[10]);
                    id<MTLRenderPipelineState> war_pso = (r4_mesh_drew || records > 1) ? mtl4_mesh_indirect_war_pso() : nil;
                    for (u64 r = 0; r < records; r++) {
                        if (r4_mesh_drew && war_pso && cur_rpipe_obj) {
                            [r4 setRenderPipelineState:war_pso];
                            [r4 setRenderPipelineState:cur_rpipe_obj];
                        }
                        M4_MESH_DIRTY_WAR(0);
                        [r4 drawMeshThreadgroupsWithIndirectBuffer:(scr_gpu + off + clamp_record_bytes(3) * r)
                                       threadsPerObjectThreadgroup:obj_tg threadsPerMeshThreadgroup:mesh_tg];
                        r4_mesh_drew = 1;
                    }
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH: {
                if (len != 12) { ok = 0; break; }
                M4_PREP_DISPATCH;
                if (compute_dirty && (serial_compute == 2 || serial_compute == 3) && cur_cpipe && cur_cpipe != o[0]) {
                    if (serial_compute == 3 && (header & K_DISPATCH_NO_IMP_BARRIER)) {
                        st_bc_skip++;
                    } else {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        st_bc_imp++;
                        compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                    }
                }
                M4_FLUSH_TYPED_READ_INVAL(header);
                if (cur_cpipe != o[0]) {
                    [ce4 setComputePipelineState:OBJ(o[0])];
                    cur_cpipe = o[0];
                    if (__builtin_expect(err_info > 0, 0))
                        [ce4 insertDebugSignpost:cpipe_debug_label(o[0], "disp")];
                }
                if (o[1] && cur_ch0 != o[1]) { [at_c setAddress:((id<MTLBuffer>)OBJ(o[1])).gpuAddress atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [at_c setAddress:((id<MTLBuffer>)OBJ(o[2])).gpuAddress atIndex:1]; cur_ch1 = o[2]; }
                if (o[4]) {
                    MTLGPUAddress a2 = M4_TLAB((const void *)(uintptr_t)o[3], o[4]);
                    [at_c setAddress:a2 atIndex:2];
                }
                [ce4 dispatchThreadgroups:MTLSizeMake(o[5], o[6], o[7]) threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                st_disp++;
                ce4_stages_dirty |= MTLStageDispatch;
                if (header & K_DISPATCH_HAS_WRITE_MASK) {
                    int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                              | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0)
                              | ((header & K_DISPATCH_WRITE_TYPED) ? 5 : 0);
                    compute_dirty |= wmask;
                    if (wmask & 1) buf_wrote_since_tex_bar = 1;
                    if (wmask) compute_wrote_since_enc = 1;
                } else {
                    compute_dirty = 7; buf_wrote_since_tex_bar = 1; compute_wrote_since_enc = 1;
                }
                break;
            }
            case K_BARRIER: {
                if (ce4) {
                    MTLStages need = (ce4_stages_dirty & MTLStageBlit);
                    if (compute_dirty || (header & K_BARRIER_TYPED_TEX)) {
                        if (header & K_BARRIER_NO_COMPUTE) {
                            st_bc_skip++;
                        } else if (header & K_BARRIER_SCOPE_TEX_ONLY) {
                            if (compute_dirty & 6) {
                                need |= MTLStageDispatch;
                                st_bc++; st_bc_narrow++;
                                compute_dirty &= ~6; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                            } else {
                                st_bc_skip++;
                            }
                        } else if (header & K_BARRIER_SCOPE_BUF_ONLY) {
                            if (compute_dirty & 4) {
                                need |= MTLStageDispatch;
                                st_bc++;
                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                            } else if (compute_dirty & 1) {
                                need |= MTLStageDispatch;
                                st_bc++; st_bc_narrow++;
                                compute_dirty &= ~1;
                                if (header & K_BARRIER_TYPED_TEX) typed_read_inval_pending = 1;
                            } else {
                                if ((header & K_BARRIER_TYPED_TEX) && buf_wrote_since_tex_bar)
                                    typed_read_inval_pending = 1;
                                st_bc_skip++;
                            }
                        } else {
                            if (compute_dirty) {
                                need |= MTLStageDispatch;
                                st_bc++;
                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                            } else {
                                st_bc_skip++;
                            }
                        }
                    }
                    if (need) {
                        ce4_bar_pend_s |= need;
                        if (need & MTLStageBlit) {
                            ce4_stages_dirty &= ~MTLStageBlit;
                            M4_BLIT_RESET();
                            depth_scratch_dirty = 0;
                        }
                        if (need & MTLStageDispatch) ce4_stages_dirty &= ~MTLStageDispatch;
                    }
                    if ((header & K_BARRIER_NO_IND) == 0) ind_c_saw_barrier = 1;
                }
                if (r4 && render_dirty && (header & K_BARRIER_NO_RENDER) == 0) {
                    int frag_only = (header & K_BARRIER_RENDER_FRAG_ONLY) != 0;
                    u64 peek = at + len;
                    while (peek < a->words && (w[peek] & 0xffff) == K_BARRIER) {
                        u64 pl = (w[peek] >> 16) & 0xffff;
                        if (!pl || peek + pl > a->words) break;
                        peek += pl;
                    }
                    int need_reopen = has_cur_pass && peek < a->words
                        && (w[peek] & 0xffff) != K_END_PASS && (w[peek] & 0xffff) != K_PASS;
                    if (!need_reopen) {
                        M4_END_R4;
                        st_br++;
                    } else {
                        // Metal 4 TBDR forbids waiting on Fragment inside an open render
                        // encoder; end and reopen with Load actions + fence/queue sync.
                        if (use_fence) {
                            if (qid == 0 && tbdr_pipeline) {
                                [r4 updateFence:mtl4_rfence afterEncoderStages:M4_ALL_RENDER];
                                rfence_armed = 1;
                            } else {
                                [r4 updateFence:qfence4 afterEncoderStages:M4_ALL_RENDER];
                                fence_armed = 1;
                            }
                        }
                        if (use_qbar) {
                            [r4 barrierAfterStages:M4_ALL_RENDER beforeQueueStages:M4_ALL_GPU visibilityOptions:q_vis];
                        }
                        [r4 endEncoding];
                        r4 = nil;
                        render_dirty = 0;
                        r4_mesh_drew = 0;

                        int more_splits = pass_has_inpass_render_split(w, a->words, at + len);
                        static const MTLStoreAction split_stores4[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                        unsigned used_cmask = 0;
                        for (int ci = 0; ci < 8; ci++) {
                            const u64 *c = cur_pass_o + 5 * ci;
                            if (!c[0]) continue;
                            used_cmask |= (1u << ci);
                            __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = reusable_c4[ci];
                            __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                            d.texture = ct;
                            d.level = c[1] & 0xffff;
                            if (ct.textureType == MTLTextureType3D) { d.depthPlane = (c[1] >> 16) & 0xffff; d.slice = 0; }
                            else { d.slice = (c[1] >> 16) & 0xffff; d.depthPlane = 0; }
                            d.loadAction = MTLLoadActionLoad;
                            d.storeAction = more_splits ? MTLStoreActionStore : split_stores4[((c[2] >> 8) & 0xff) % 2];
                        }
                        const u64 *dp = cur_pass_o + 40, *st = cur_pass_o + 44;
                        if (dp[0]) {
                            __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = reusable_d4;
                            da.texture = OBJ(dp[0]);
                            da.level = dp[1] & 0xffff;
                            da.slice = (dp[1] >> 16) & 0xffff;
                            da.loadAction = MTLLoadActionLoad;
                            da.storeAction = more_splits ? MTLStoreActionStore : split_stores4[((dp[2] >> 8) & 0xff) % 2];
                        }
                        if (st[0]) {
                            __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = reusable_s4;
                            sa.texture = OBJ(st[0]);
                            sa.level = st[1] & 0xffff;
                            sa.slice = (st[1] >> 16) & 0xffff;
                            sa.loadAction = MTLLoadActionLoad;
                            sa.storeAction = more_splits ? MTLStoreActionStore : split_stores4[((st[2] >> 8) & 0xff) % 2];
                        }
                        reusable_pass4.renderTargetWidth = cur_pass_o[48];
                        reusable_pass4.renderTargetHeight = cur_pass_o[49];
                        reusable_pass4.defaultRasterSampleCount = cur_pass_o[50] ? cur_pass_o[50] : 1;
                        reusable_pass4.renderTargetArrayLength = cur_pass_o[51] > 1 ? cur_pass_o[51] : 0;
                        r4 = [cb4 renderCommandEncoderWithDescriptor:reusable_pass4];
                        for (unsigned m = used_cmask; m; m &= m - 1) reusable_c4[__builtin_ctz(m)].texture = nil;
                        if (dp[0]) reusable_d4.texture = nil;
                        if (st[0]) reusable_s4.texture = nil;
                        if (!r4) { ok = 0; break; }
                        st_renc++; st_br++; cb_encoded = 1;
                        if (__builtin_expect(err_info > 0, 0)) {
                            r4.label = [NSString stringWithFormat:@"mtl4-render#%llu-split(%llux%llu)",
                                        (unsigned long long)st_renc, (unsigned long long)cur_pass_o[48], (unsigned long long)cur_pass_o[49]];
                        }
                        if (!frag_only) render_bar_pending = 1;
                        pass_waited_all_render = 1;
                        if (use_qbar) {
                            if (tbdr_pipeline && qid == 0 && !render_bar_pending) {
                                [r4 barrierAfterQueueStages:M4_ALL_RENDER beforeStages:MTLStageFragment visibilityOptions:q_vis];
                                pass_waited_all_render = 0;
                                if (!use_fence) st_rpipe++;
                            } else {
                                [r4 barrierAfterQueueStages:M4_ALL_GPU beforeStages:M4_ALL_RENDER visibilityOptions:q_vis];
                            }
                        }
                        last_was_render = 1;
                        if (use_fence) {
                            if (fence_armed) [r4 waitForFence:qfence4 beforeEncoderStages:M4_ALL_RENDER];
                            if (qid == 0 && rfence_armed) {
                                if (render_bar_pending || !tbdr_pipeline) {
                                    [r4 waitForFence:mtl4_rfence beforeEncoderStages:M4_ALL_RENDER];
                                    pass_waited_all_render = 1;
                                    render_bar_pending = 0;
                                } else {
                                    [r4 waitForFence:mtl4_rfence beforeEncoderStages:MTLStageFragment];
                                    pass_waited_all_render = 0;
                                    st_rpipe++;
                                }
                            } else {
                                render_bar_pending = 0;
                            }
                        } else {
                            render_bar_pending = 0;
                        }
                        [r4 setArgumentTable:mtl4_at_r[0] atStages:MTLRenderStageVertex];
                        [r4 setArgumentTable:mtl4_at_r[1] atStages:MTLRenderStageFragment];
                        if (r4_bound_mesh) [r4 setArgumentTable:mtl4_at_r[2] atStages:MTLRenderStageMesh];
                        if (r4_bound_obj) [r4 setArgumentTable:mtl4_at_r[3] atStages:MTLRenderStageObject];
                        if (cur_rpipe_obj) [r4 setRenderPipelineState:cur_rpipe_obj];
                        if (cur_rdstate != ~0ull) [r4 setDepthStencilState:(cur_rdstate ? OBJ(cur_rdstate) : default_depth4)];
                        if (cur_has_raster) {
                            [r4 setCullMode:(MTLCullMode)cur_raster[0]];
                            [r4 setFrontFacingWinding:(MTLWinding)cur_raster[1]];
                            [r4 setTriangleFillMode:(MTLTriangleFillMode)cur_raster[2]];
                            [r4 setDepthBias:as_float(cur_raster[3]) slopeScale:as_float(cur_raster[4]) clamp:as_float(cur_raster[5])];
                            [r4 setDepthClipMode:(MTLDepthClipMode)cur_raster[6]];
                        }
                        if (cur_vp_n) {
                            MTLViewport v[16];
                            for (u64 vi = 0; vi < cur_vp_n; vi++) {
                                const u64 *x = cur_vp + 3 * vi;
                                v[vi] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                                      as_float(x[2]), as_float(x[2] >> 32)};
                            }
                            [r4 setViewports:v count:cur_vp_n];
                        }
                        if (cur_sc_n) {
                            MTLScissorRect sr[16];
                            for (u64 si = 0; si < cur_sc_n; si++) {
                                const u64 *x = cur_sc + 2 * si;
                                NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                                NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                                if (pass_w && sx > pass_w) sx = pass_w;
                                if (pass_h && sy > pass_h) sy = pass_h;
                                if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                                if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                                sr[si] = (MTLScissorRect){sx, sy, sw, sh};
                            }
                            [r4 setScissorRects:sr count:cur_sc_n];
                        }
                        if (cur_has_blend) {
                            [r4 setBlendColorRed:as_float(cur_blend[0]) green:as_float(cur_blend[0] >> 32)
                                            blue:as_float(cur_blend[1]) alpha:as_float(cur_blend[1] >> 32)];
                        }
                        if (cur_has_sref) {
                            [r4 setStencilFrontReferenceValue:(uint32_t)cur_sref[0] backReferenceValue:(uint32_t)cur_sref[1]];
                        }
                    }
                } else if (r4 && !pass_waited_all_render
                           && (header & (K_BARRIER_NO_RENDER | K_BARRIER_RENDER_FRAG_ONLY)) == 0) {
                    if (use_qbar) {
                        [r4 barrierAfterQueueStages:M4_ALL_GPU beforeStages:M4_ALL_RENDER visibilityOptions:q_vis];
                    }
                    if (use_fence && qid == 0 && rfence_armed) {
                        [r4 waitForFence:mtl4_rfence beforeEncoderStages:M4_ALL_RENDER];
                    }
                    pass_waited_all_render = 1;
                    st_br++;
                }
                if (!r4 && rfence_armed && (header & (K_BARRIER_NO_RENDER | K_BARRIER_RENDER_FRAG_ONLY)) == 0) {
                    render_bar_pending = 1;
                }
                break;
            }
            case K_COPY: {
                if (len != 6) { ok = 0; break; }
                if (o[4] == 0) break;
                M4_PREP_BLIT;
                __unsafe_unretained id<MTLBuffer> sb = OBJ(o[0]), db = OBJ(o[2]);
                u64 sgpu = 0, slen = 0, dgpu = 0, dlen = 0;
                M4_BUF_INFO(o[0], sb, sgpu, slen);
                M4_BUF_INFO(o[2], db, dgpu, dlen);
                (void)slen; (void)dlen;
                u64 s0 = (sgpu + o[1]) & ~3ull, s1 = (sgpu + o[1] + o[4] + 3ull) & ~3ull;
                u64 d0 = (dgpu + o[3]) & ~3ull, d1 = (dgpu + o[3] + o[4] + 3ull) & ~3ull;
                if (!(ce4_stages_dirty & MTLStageBlit)) {
                    M4_BLIT_RESET();
                } else if (blit_untracked || !sgpu || !dgpu
                           || m4_buf_has_hazard(&blit_buf, s0, s1, 0)
                           || m4_buf_has_hazard(&blit_buf, d0, d1, 1)) {
                    M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    M4_BLIT_RESET();
                }
                if (!sgpu || !dgpu || !m4_buf_record(&blit_buf, s0, s1, 0) || !m4_buf_record(&blit_buf, d0, d1, 1)) {
                    M4_BLIT_MARK_UNTRACKED();
                }
                [ce4 copyFromBuffer:sb sourceOffset:o[1] toBuffer:db destinationOffset:o[3] size:o[4]];
                ce4_stages_dirty |= MTLStageBlit;
                st_benc++;
                break;
            }
            case K_FILL: {
                if (len != 5) { ok = 0; break; }
                if (o[2] == 0) break;
                M4_PREP_BLIT;
                __unsafe_unretained id<MTLBuffer> db = OBJ(o[0]);
                u64 dgpu = 0, dlen = 0;
                M4_BUF_INFO(o[0], db, dgpu, dlen);
                (void)dlen;
                u64 d0 = (dgpu + o[1]) & ~3ull, d1 = (dgpu + o[1] + o[2] + 3ull) & ~3ull;
                if (!(ce4_stages_dirty & MTLStageBlit)) {
                    M4_BLIT_RESET();
                } else if (blit_untracked || !dgpu || m4_buf_has_hazard(&blit_buf, d0, d1, 1)) {
                    M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    M4_BLIT_RESET();
                }
                if (!dgpu || !m4_buf_record(&blit_buf, d0, d1, 1)) {
                    M4_BLIT_MARK_UNTRACKED();
                }
                [ce4 fillBuffer:db range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                ce4_stages_dirty |= MTLStageBlit;
                st_benc++;
                break;
            }
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                if (skip_next_pass && r4) {
                    skip_next_pass = 0;
                    st_rmerge++;
                    break;
                }
                M4_END_R4;
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    u64 scan_i = at + len;
                    for (u64 k = indirect_seen; scan_i < a->words;) {
                        u64 h = w[scan_i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[scan_i + 1] == 2) break;
                            if (!clamped_at[k] && w[scan_i + 5] && w[scan_i + 2]) n_jobs++;
                            k++;
                        } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                   || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                   || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                   || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                   || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                   || sk == K_EXPAND_RECTS_INDIRECT
                                   || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                        } else break;
                        scan_i += l;
                    }
                    if (scan_i > render_scan_end) render_scan_end = scan_i;
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0) break;
                            if (sk == K_INDIRECT && l == 17) {
                                if (w[i + 1] == 2) break;
                                const u64 *c = w + i + 1;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    u64 rec_bytes = clamp_record_bytes(c[0]);
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off, .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3], .records = (uint32_t)c[4],
                                        .counted = c[5] != 0, .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        .min_vertices = c[0] <= 1 ? primitive_vertices(c[8]) : 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                       || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                       || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                       || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                       || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                       || sk == K_EXPAND_RECTS_INDIRECT
                                       || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                            } else break;
                            i += l;
                        }
                        M4_PREP_DISPATCH;
                        if (compute_dirty & 5) {
                            M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                            compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                        }
                        dispatch_clamp_batch4(ce4, at_c, scratch, jobs_off, ji);
                        st_irb++;
                        ce4_stages_dirty |= MTLStageDispatch;
                        M4_RESET_C();
                    }
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            M4_PREP_DISPATCH;
                            M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                            MTLGPUAddress sg = scratch.gpuAddress;
                            MTLGPUAddress rg = rect_scratch.gpuAddress;
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull, group_records = 1;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if ((w[group_end + 5] & 0xffffffffu) < min_max_rects) min_max_rects = w[group_end + 5] & 0xffffffffu;
                                        if ((w[group_end + 5] >> 32) > group_records) group_records = w[group_end + 5] >> 32;
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = min_max_rects, elen = ro[5];
                                        u64 records = (ro[4] >> 32) ? (ro[4] >> 32) : 1;
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (records * (ro[4] & 0xffffffffu) * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            prm.records = (uint32_t)records;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [ce4 setComputePipelineState:ep];
                                            [at_c setAddress:(sg + args_off) atIndex:0];
                                            [at_c setAddress:(((id<MTLBuffer>)OBJ(ro[1])).gpuAddress + ro[2]) atIndex:1];
                                            [at_c setAddress:(rg + out_off) atIndex:2];
                                            [at_c setAddress:M4_TLAB(&prm, sizeof(prm)) atIndex:3];
                                            [at_c setAddress:(is_idx ? (((id<MTLBuffer>)OBJ(ro[6])).gpuAddress + ro[7]) : sg) atIndex:4];
                                            [ce4 dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, records, 1)
                                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed, (uint32_t)group_records };
                                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                        [ce4 setComputePipelineState:rp];
                                        [at_c setAddress:(sg + args_off) atIndex:0];
                                        [at_c setAddress:M4_TLAB(&rw, sizeof(rw)) atIndex:1];
                                        [ce4 dispatchThreadgroups:MTLSizeMake((group_records + 63) / 64, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                    }
                                    M4_RESET_C();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                M4_END_CE4;
                packed_color_target = MTLPixelFormatInvalid;
                static const MTLLoadAction loads4[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores4[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                int force_store_for_split = pass_has_inpass_render_split(w, a->words, at + len);
                int drop_color_store = !force_store_for_split && opt_cb_stores
                    && adjacent_clear_kills_color_store(o, w, a->words, at + len,
                                                       clamped_at && scratch ? render_scan_end : a->words);
                unsigned used_cmask = 0;
                for (int ci = 0; ci < 8; ci++) {
                    const u64 *c = o + 5 * ci;
                    if (!c[0]) continue;
                    used_cmask |= (1u << ci);
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = reusable_c4[ci];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    if (ci == 0 && !o[40] && !o[44] && ct.sampleCount == 1 &&
                        (ct.pixelFormat == MTLPixelFormatRG11B10Float || ct.pixelFormat == MTLPixelFormatRGBA8Unorm)) {
                        packed_color_target = ct.pixelFormat;
                    } else {
                        packed_color_target = MTLPixelFormatInvalid;
                    }
                    d.level = c[1] & 0xffff;
                    if (ct.textureType == MTLTextureType3D) { d.depthPlane = (c[1] >> 16) & 0xffff; d.slice = 0; }
                    else { d.slice = (c[1] >> 16) & 0xffff; d.depthPlane = 0; }
                    d.loadAction = loads4[(c[2] & 0xff) % 3];
                    d.storeAction = force_store_for_split ? MTLStoreActionStore : stores4[((c[2] >> 8) & 0xff) % 2];
                    if (drop_color_store && ci == 0 && ct.textureType == MTLTextureType2D
                        && ct.sampleCount == 1 && o[48] == ct.width && o[49] == ct.height) {
                        d.storeAction = MTLStoreActionDontCare;
                    }
                    d.clearColor = make_clear_color(ct.pixelFormat, c[3], c[4]);
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = reusable_d4;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = (dp[1] >> 16) & 0xffff;
                    da.loadAction = loads4[(dp[2] & 0xff) % 3];
                    da.storeAction = force_store_for_split ? MTLStoreActionStore : stores4[((dp[2] >> 8) & 0xff) % 2];
                    double cd = as_float(dp[3]);
                    if (da.loadAction == MTLLoadActionClear
                        && da.texture.pixelFormat == MTLPixelFormatDepth16Unorm
                        && cd > 0.0 && cd < 1.0) {
                        cd = (floor(cd * 65535.0 + 0.5) + 0.25) / 65535.0;
                        if (cd > 1.0) cd = 1.0;
                    }
                    da.clearDepth = cd;
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = reusable_s4;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = (st[1] >> 16) & 0xffff;
                    sa.loadAction = loads4[(st[2] & 0xff) % 3];
                    sa.storeAction = force_store_for_split ? MTLStoreActionStore : stores4[((st[2] >> 8) & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                reusable_pass4.renderTargetWidth = o[48];
                reusable_pass4.renderTargetHeight = o[49];
                reusable_pass4.defaultRasterSampleCount = o[50] ? o[50] : 1;
                reusable_pass4.renderTargetArrayLength = o[51] > 1 ? o[51] : 0;
                r4 = [cb4 renderCommandEncoderWithDescriptor:reusable_pass4];
                for (unsigned m = used_cmask; m; m &= m - 1) reusable_c4[__builtin_ctz(m)].texture = nil;
                if (dp[0]) reusable_d4.texture = nil;
                if (st[0]) reusable_s4.texture = nil;
                if (!r4) { ok = 0; break; }
                st_renc++; cb_encoded = 1;
                if (__builtin_expect(err_info > 0, 0)) {
                    r4.label = [NSString stringWithFormat:@"mtl4-render#%llu(%llux%llu)",
                                (unsigned long long)st_renc, (unsigned long long)o[48], (unsigned long long)o[49]];
                }
                M4_RESET_R();
                pass_waited_all_render = 1;
                if (use_qbar || mfx_post_bar) {
                    if (!mfx_post_bar && tbdr_pipeline && qid == 0 && last_was_render && !render_bar_pending) {
                        if (nonrender_pending) {
                            [r4 barrierAfterQueueStages:M4_CE_ALL3 beforeStages:M4_ALL_RENDER visibilityOptions:q_vis];
                            nonrender_pending = 0;
                        }
                        [r4 barrierAfterQueueStages:M4_ALL_RENDER beforeStages:MTLStageFragment visibilityOptions:q_vis];
                        pass_waited_all_render = 0;
                        if (!use_fence) st_rpipe++;
                    } else {
                        [r4 barrierAfterQueueStages:(mfx_post_bar ? MTLStageAll : M4_ALL_GPU)
                                       beforeStages:M4_ALL_RENDER visibilityOptions:q_vis];
                        nonrender_pending = 0;
                        mfx_post_bar = 0;
                    }
                } else {
                    nonrender_pending = 0;
                }
                last_was_render = 1;
                if (use_fence) {
                    if (fence_armed) [r4 waitForFence:qfence4 beforeEncoderStages:M4_ALL_RENDER];
                    if (qid == 0 && rfence_armed) {
                        if (render_bar_pending || !tbdr_pipeline) {
                            [r4 waitForFence:mtl4_rfence beforeEncoderStages:M4_ALL_RENDER];
                            pass_waited_all_render = 1;
                            render_bar_pending = 0;
                        } else {
                            [r4 waitForFence:mtl4_rfence beforeEncoderStages:MTLStageFragment];
                            pass_waited_all_render = 0;
                            st_rpipe++;
                        }
                    } else {
                        render_bar_pending = 0;
                    }
                } else {
                    render_bar_pending = 0;
                }
                [r4 setArgumentTable:mtl4_at_r[0] atStages:MTLRenderStageVertex];
                [r4 setArgumentTable:mtl4_at_r[1] atStages:MTLRenderStageFragment];
                pass_w = o[48]; pass_h = o[49];
                memcpy(cur_pass_o, o, sizeof(cur_pass_o));
                has_cur_pass = 1;
                break;
            }
            case K_END_PASS: {
                if (merge_passes && r4 && has_cur_pass && at + len < a->words) {
                    u64 peek = at + len;
                    while (peek < a->words) {
                        u64 ph = w[peek], pl = (ph >> 16) & 0xffff, pk = ph & 0xffff;
                        if (pk == K_BARRIER && pl > 0 && peek + pl <= a->words
                            && (!render_dirty || (ph & K_BARRIER_NO_RENDER) != 0)) peek += pl;
                        else break;
                    }
                    if (peek < a->words) {
                        u64 nh = w[peek], nl = (nh >> 16) & 0xffff, nk = nh & 0xffff;
                        if (nk == K_PASS && nl == 53 && peek + nl <= a->words) {
                            const u64 *no = w + peek + 1;
                            int same = (no[48] == cur_pass_o[48] && no[49] == cur_pass_o[49]
                                        && no[50] == cur_pass_o[50] && no[51] == cur_pass_o[51]);
                            for (int ci = 0; same && ci < 8; ci++) {
                                const u64 *nc = no + 5 * ci, *cc = cur_pass_o + 5 * ci;
                                if (nc[0] != cc[0]) { same = 0; break; }
                                if (nc[0] && (nc[1] != cc[1]
                                              || (nc[2] & 0xff) % 3 == 1
                                              || ((nc[2] >> 8) & 0xff) % 2 != ((cc[2] >> 8) & 0xff) % 2)) {
                                    same = 0; break;
                                }
                            }
                            if (same) {
                                const u64 *nd = no + 40, *cd = cur_pass_o + 40;
                                if (nd[0] != cd[0] || (nd[0] && (nd[1] != cd[1]
                                    || (nd[2] & 0xff) % 3 == 1
                                    || ((nd[2] >> 8) & 0xff) % 2 != ((cd[2] >> 8) & 0xff) % 2))) same = 0;
                            }
                            if (same) {
                                const u64 *ns = no + 44, *cs = cur_pass_o + 44;
                                if (ns[0] != cs[0] || (ns[0] && (ns[1] != cs[1]
                                    || (ns[2] & 0xff) % 3 == 1
                                    || ((ns[2] >> 8) & 0xff) % 2 != ((cs[2] >> 8) & 0xff) % 2))) same = 0;
                            }
                            if (same && clamped_at) {
                                for (u64 i = peek + nl, k = indirect_seen; i < a->words;) {
                                    u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                                    if (l == 0 || sk == K_END_PASS || sk == K_PASS) break;
                                    if (sk == K_EXPAND_RECTS_INDIRECT) { same = 0; break; }
                                    if (sk == K_INDIRECT && l == 17) {
                                        if (w[i + 1] != 2 && !clamped_at[k] && w[i + 5] && w[i + 2]) { same = 0; break; }
                                        k++;
                                    }
                                    i += l;
                                }
                            }
                            if (same) { skip_next_pass = 1; break; }
                        }
                    }
                }
                M4_END_R4;
                break;
            }
            case K_RENDER_PIPELINE:
                if (len != 3 || !r4) { ok = 0; break; }
                if (cur_rpipe != o[0]) {
                    __unsafe_unretained id<MTLRenderPipelineState> pipeline = OBJ(o[0]);
                    if (__builtin_expect(packed_color_target != MTLPixelFormatInvalid, 0)) {
                        pipeline = pipeline_for_color_target(pipeline, packed_color_target);
                        if (!pipeline) { ok = 0; break; }
                    }
                    [r4 setRenderPipelineState:pipeline];
                    cur_rpipe = o[0];
                    cur_rpipe_obj = pipeline;
                    r4_mesh_drew = 0;
                }
                if (cur_rdstate != o[1]) {
                    [r4 setDepthStencilState:(o[1] ? OBJ(o[1]) : default_depth4)];
                    cur_rdstate = o[1];
                }
                break;
            case K_RASTER:
                if (len != 8 || !r4) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [r4 setCullMode:(MTLCullMode)o[0]];
                    [r4 setFrontFacingWinding:(MTLWinding)o[1]];
                    [r4 setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [r4 setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [r4 setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !r4 || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 vn = o[0];
                if (cur_vp_n == vn && memcmp(cur_vp, o + 1, vn * 3 * sizeof(u64)) == 0) break;
                cur_vp_n = vn;
                memcpy(cur_vp, o + 1, vn * 3 * sizeof(u64));
                MTLViewport v[16];
                for (u64 i = 0; i < vn; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [r4 setViewports:v count:vn];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !r4 || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 sn = o[0];
                if (cur_sc_n == sn && memcmp(cur_sc, o + 1, sn * 2 * sizeof(u64)) == 0) break;
                cur_sc_n = sn;
                memcpy(cur_sc, o + 1, sn * 2 * sizeof(u64));
                MTLScissorRect r[16];
                for (u64 i = 0; i < sn; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [r4 setScissorRects:r count:sn];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !r4) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [r4 setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !r4) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [r4 setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !r4) { ok = 0; break; }
                u64 st = o[0];
                if (st >= 4) { ok = 0; break; }
                if (st == 2 && !r4_bound_mesh) { [r4 setArgumentTable:mtl4_at_r[2] atStages:MTLRenderStageMesh]; r4_bound_mesh = 1; }
                if (st == 3 && !r4_bound_obj) { [r4 setArgumentTable:mtl4_at_r[3] atStages:MTLRenderStageObject]; r4_bound_obj = 1; }
                id<MTL4ArgumentTable> at_r = mtl4_at_r[st];
                if (o[3] && cur_rh[st][0] != o[3]) {
                    cur_rh[st][0] = o[3];
                    [at_r setAddress:((id<MTLBuffer>)OBJ(o[3])).gpuAddress atIndex:0];
                }
                if (o[4] && cur_rh[st][1] != o[4]) {
                    cur_rh[st][1] = o[4];
                    [at_r setAddress:((id<MTLBuffer>)OBJ(o[4])).gpuAddress atIndex:1];
                }
                if (o[2]) {
                    MTLGPUAddress a2 = M4_TLAB((const void *)(uintptr_t)o[1], o[2]);
                    [at_r setAddress:a2 atIndex:2];
                }
                break;
            }
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !r4 || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot_i = b[0];
                    if (slot_i + 6 >= 31) continue;
                    if (slot_i < 32 && cur_vb_set[slot_i] && cur_vb_buf[slot_i] == b[1]
                        && cur_vb_off[slot_i] == b[2] && cur_vb_str[slot_i] == b[3]) continue;
                    if (slot_i < 32) {
                        cur_vb_set[slot_i] = 1; cur_vb_buf[slot_i] = b[1]; cur_vb_off[slot_i] = b[2]; cur_vb_str[slot_i] = b[3];
                    }
                    __unsafe_unretained id<MTLBuffer> vb = OBJ(b[1]);
                    [mtl4_at_r[0] setAddress:(vb.gpuAddress + b[2]) attributeStride:(NSUInteger)b[3] atIndex:(NSUInteger)(6 + slot_i)];
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !r4) { ok = 0; break; }
                if (o[2] < primitive_vertices(o[0])) break;
                render_dirty = 1; st_draw++;
                if (o[2] && o[3])
                    [r4 drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED: {
                if (len != 9 || !r4) { ok = 0; break; }
                if (o[1] < primitive_vertices(o[0])) break;
                render_dirty = 1; st_draw++;
                if (o[1] && o[5]) {
                    __unsafe_unretained id<MTLBuffer> ib = OBJ(o[3]);
                    u64 ib_align = o[2] ? 3ull : 1ull;
                    u64 ib_len = (o[4] < ib.length) ? ((ib.length - o[4]) & ~ib_align) : 0;
                    if (ib_len) {
                        [r4 drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                        indexType:(o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16)
                                      indexBuffer:(ib.gpuAddress + o[4]) indexBufferLength:(NSUInteger)ib_len
                                    instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                    }
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !r4) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3, .threads_per_patch = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .patches_per_object_group = (uint16_t)(vertices / 3), .control_points = 3,
                    .index_buffer = o[1],
                };
                if (!r4_bound_obj) { [r4 setArgumentTable:mtl4_at_r[3] atStages:MTLRenderStageObject]; r4_bound_obj = 1; }
                if (!r4_bound_mesh) { [r4 setArgumentTable:mtl4_at_r[2] atStages:MTLRenderStageMesh]; r4_bound_mesh = 1; }
                MTLGPUAddress aa = M4_TLAB(args, sizeof(args));
                MTLGPUAddress ia = M4_TLAB(&info, sizeof(info));
                [mtl4_at_r[3] setAddress:aa atIndex:4];
                [mtl4_at_r[2] setAddress:aa atIndex:4];
                [mtl4_at_r[3] setAddress:ia atIndex:5];
                [mtl4_at_r[2] setAddress:ia atIndex:5];
                render_dirty = 1; st_mesh++;
                M4_MESH_DIRTY_WAR(1);
                [r4 drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
             threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
               threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !r4) { ok = 0; break; }
                render_dirty = 1; st_mesh++;
                if (o[0] && o[1] && o[2]) {
                    if (!r4_bound_mesh) { [r4 setArgumentTable:mtl4_at_r[2] atStages:MTLRenderStageMesh]; r4_bound_mesh = 1; }
                    M4_MESH_DIRTY_WAR(0);
                    [r4 drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                    r4_mesh_drew = 1;
                }
                break;
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !r4) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot + 6 < 31) {
                        if (rslot < 32) cur_vb_set[rslot] = 0;
                        [mtl4_at_r[0] setAddress:(rect_scratch.gpuAddress + rect_offs[rect_seen++])
                                 attributeStride:(NSUInteger)(o[3] & 0xffffffffu)
                                         atIndex:(NSUInteger)(6 + rslot)];
                        rect_expanded_next = 1;
                    }
                }
                break;
            }
            case K_UPLOAD: {
                if (len != 14) { ok = 0; break; }
                M4_PREP_BLIT;
                __unsafe_unretained id<MTLTexture> ut = OBJ(o[4]);
                __unsafe_unretained id<MTLBuffer> sb = OBJ(o[0]);
                uintptr_t base_tex; uint16_t rel_lvl, rel_slc; MTLBlitOption uopt; uint8_t is_bb;
                M4_TEX_INFO(o[4], ut, base_tex, rel_lvl, rel_slc, uopt, is_bb);
                u64 sgpu = 0, slen = 0;
                M4_BUF_INFO(o[0], sb, sgpu, slen);
                uint16_t eff_lvl = (uint16_t)(o[5] + rel_lvl), eff_slc = (uint16_t)(o[6] + rel_slc);
                uint32_t ox = (uint32_t)o[7], oy = (uint32_t)o[8], oz = (uint32_t)o[9];
                uint32_t sx = o[10] ? (uint32_t)o[10] : 1u, sy = o[11] ? (uint32_t)o[11] : 1u, sz = o[12] ? (uint32_t)o[12] : 1u;
                uint32_t x0 = ox & ~63u, y0 = oy & ~63u, x1 = (ox + sx + 63u) & ~63u, y1 = (oy + sy + 63u) & ~63u;
                u64 max_av = (o[1] < slen) ? (slen - o[1]) : 0ull;
                u64 approx = (o[3] > 0) ? (o[3] * (u64)sz) : (o[2] * (u64)sy * (u64)sz);
                if (approx == 0 || approx > max_av) approx = max_av;
                u64 s0 = (sgpu + o[1]) & ~3ull, s1 = (sgpu + o[1] + approx + 3ull) & ~3ull;
                if (!(ce4_stages_dirty & MTLStageBlit)) {
                    M4_BLIT_RESET();
                } else if (blit_untracked || is_bb || up_seen_n >= (uint32_t)M4_UP_REC_CAP
                           || m4_tex_has_hazard(up_seen_n, base_tex, eff_lvl, eff_slc, x0, y0, oz, x1, y1, oz + sz, 1)
                           || (sgpu && approx > 0 && m4_buf_has_hazard(&blit_buf, s0, s1, 0))) {
                    M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    M4_BLIT_RESET();
                }
                if (is_bb || !m4_tex_record(&up_seen_n, base_tex, eff_lvl, eff_slc, x0, y0, oz, x1, y1, oz + sz, 1)
                    || (sgpu && slen > 0 && !m4_buf_record_whole_read(&blit_buf, sgpu, sgpu + slen))) {
                    M4_BLIT_MARK_UNTRACKED();
                }
                [ce4 copyFromBuffer:sb sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                         sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:ut
                   destinationSlice:o[6] destinationLevel:o[5]
                  destinationOrigin:MTLOriginMake(o[7], o[8], o[9])
                            options:(header & K_COPY_STENCIL_PLANE) ? plane_option(ut, 1) : uopt];
                ce4_stages_dirty |= MTLStageBlit;
                st_benc++;
                break;
            }
            case K_COPY_TEXTURE: {
                if (len != 16) { ok = 0; break; }
                M4_PREP_BLIT;
                __unsafe_unretained id<MTLTexture> stt = OBJ(o[0]), dtt = OBJ(o[9]);
                uintptr_t sb_p, db_p; uint16_t srl, srs, drl, drs; MTLBlitOption _uo1, _uo2; uint8_t sbb, dbb;
                M4_TEX_INFO(o[0], stt, sb_p, srl, srs, _uo1, sbb);
                M4_TEX_INFO(o[9], dtt, db_p, drl, drs, _uo2, dbb);
                (void)_uo1; (void)_uo2;
                uint16_t slvl = (uint16_t)(o[2] + srl), sslc = (uint16_t)(o[1] + srs);
                uint16_t dlvl = (uint16_t)(o[11] + drl), dslc = (uint16_t)(o[10] + drs);
                uint32_t sx = o[6] ? (uint32_t)o[6] : 1u, sy = o[7] ? (uint32_t)o[7] : 1u, sz = o[8] ? (uint32_t)o[8] : 1u;
                uint32_t sx0 = (uint32_t)o[3] & ~63u, sy0 = (uint32_t)o[4] & ~63u;
                uint32_t sx1 = ((uint32_t)o[3] + sx + 63u) & ~63u, sy1 = ((uint32_t)o[4] + sy + 63u) & ~63u;
                uint32_t dx0 = (uint32_t)o[12] & ~63u, dy0 = (uint32_t)o[13] & ~63u;
                uint32_t dx1 = ((uint32_t)o[12] + sx + 63u) & ~63u, dy1 = ((uint32_t)o[13] + sy + 63u) & ~63u;
                if (!(ce4_stages_dirty & MTLStageBlit)) {
                    M4_BLIT_RESET();
                } else if (blit_untracked || sbb || dbb
                           || m4_tex_has_hazard(up_seen_n, sb_p, slvl, sslc, sx0, sy0, (uint32_t)o[5], sx1, sy1, (uint32_t)o[5] + sz, 0)
                           || m4_tex_has_hazard(up_seen_n, db_p, dlvl, dslc, dx0, dy0, (uint32_t)o[14], dx1, dy1, (uint32_t)o[14] + sz, 1)) {
                    M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    M4_BLIT_RESET();
                }
                if (sbb || dbb
                    || !m4_tex_record(&up_seen_n, sb_p, slvl, sslc, sx0, sy0, (uint32_t)o[5], sx1, sy1, (uint32_t)o[5] + sz, 0)
                    || !m4_tex_record(&up_seen_n, db_p, dlvl, dslc, dx0, dy0, (uint32_t)o[14], dx1, dy1, (uint32_t)o[14] + sz, 1)) {
                    M4_BLIT_MARK_UNTRACKED();
                }
                [ce4 copyFromTexture:stt sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                          sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:dtt destinationSlice:o[10]
                    destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                ce4_stages_dirty |= MTLStageBlit;
                st_benc++;
                break;
            }
            case K_DOWNLOAD: {
                if (len != 14) { ok = 0; break; }
                M4_PREP_BLIT;
                __unsafe_unretained id<MTLTexture> dt = OBJ(o[0]);
                __unsafe_unretained id<MTLBuffer> db = OBJ(o[9]);
                uintptr_t sb_p; uint16_t srl, srs; MTLBlitOption dopt; uint8_t sbb;
                M4_TEX_INFO(o[0], dt, sb_p, srl, srs, dopt, sbb);
                u64 dgpu = 0, dlen = 0;
                M4_BUF_INFO(o[9], db, dgpu, dlen);
                uint16_t slvl = (uint16_t)(o[1] + srl), sslc = (uint16_t)(o[2] + srs);
                uint32_t ox = (uint32_t)o[3], oy = (uint32_t)o[4], oz = (uint32_t)o[5];
                uint32_t sx = o[6] ? (uint32_t)o[6] : 1u, sy = o[7] ? (uint32_t)o[7] : 1u, sz = o[8] ? (uint32_t)o[8] : 1u;
                uint32_t x0 = ox & ~63u, y0 = oy & ~63u, x1 = (ox + sx + 63u) & ~63u, y1 = (oy + sy + 63u) & ~63u;
                u64 max_av = (o[10] < dlen) ? (dlen - o[10]) : 0ull;
                u64 approx = (o[12] > 0) ? (o[12] * (u64)sz) : (o[11] * (u64)sy * (u64)sz);
                if (approx == 0 || approx > max_av) approx = max_av;
                u64 d0 = (dgpu + o[10]) & ~3ull, d1 = (dgpu + o[10] + approx + 3ull) & ~3ull;
                if (!(ce4_stages_dirty & MTLStageBlit)) {
                    M4_BLIT_RESET();
                } else if (blit_untracked || sbb || !dgpu || approx == 0
                           || m4_tex_has_hazard(up_seen_n, sb_p, slvl, sslc, x0, y0, oz, x1, y1, oz + sz, 0)
                           || m4_buf_has_hazard(&blit_buf, d0, d1, 1)) {
                    M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    M4_BLIT_RESET();
                }
                if (sbb || !dgpu || approx == 0
                    || !m4_tex_record(&up_seen_n, sb_p, slvl, sslc, x0, y0, oz, x1, y1, oz + sz, 0)
                    || !m4_buf_record(&blit_buf, d0, d1, 1)) {
                    M4_BLIT_MARK_UNTRACKED();
                }
                [ce4 copyFromTexture:dt sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                          sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:db destinationOffset:o[10]
              destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                             options:(header & K_COPY_STENCIL_PLANE) ? plane_option(dt, 1) : dopt];
                ce4_stages_dirty |= MTLStageBlit;
                st_benc++;
                break;
            }
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], dw = o[3], dh = o[4];
                if (mode == 1 || mode == 3 || mode == 5) {
                    if (!o[1] || !o[2] || !dw || !dh) break;
                    st_sdepth++;
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    M4_PREP_DISPATCH;
                    if (compute_dirty) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                    }
                    [ce4 setComputePipelineState:sp]; M4_RESET_C();
                    [at_c setTexture:((id<MTLTexture>)OBJ(o[1])).gpuResourceID atIndex:0];
                    [at_c setTexture:((id<MTLTexture>)OBJ(o[2])).gpuResourceID atIndex:1];
                    [ce4 dispatchThreadgroups:MTLSizeMake((dw + 7) / 8, (dh + 7) / 8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    int next_read_sync = 0;
                    if (at + len < a->words) {
                        const u64 *nc = w + at + len;
                        u64 nh = nc[0];
                        if ((nh & 0xffff) == K_SYNC_DEPTH && ((nh >> 16) & 0xffff) == 6) {
                            u64 nm = nc[1];
                            next_read_sync = (nm == 1 || nm == 3 || nm == 5);
                        }
                    }
                    if (!next_read_sync) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        compute_dirty = 0;
                    } else {
                        ce4_stages_dirty |= MTLStageDispatch;
                        compute_dirty |= 2;
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    struct dsync_item4 {
                        __unsafe_unretained id<MTLTexture> sv, st, dt;
                        NSUInteger sl, ss, dl, ds;
                        u64 dw, dh, bpr, bytes, off;
                        MTLBlitOption bopt;
                        int upgraded;
                    };
                    struct dsync_item4 items[64];
                    u64 n_items = 0, run_off = 0, run_end = at;
                    int any_upgraded = 0, any_native = 0;
                    while (run_end < a->words && n_items < 64) {
                        u64 sh = w[run_end], sk = sh & 0xffff, slen = (sh >> 16) & 0xffff;
                        if (sk != K_SYNC_DEPTH || slen != 6 || run_end + slen > a->words) break;
                        const u64 *so = w + run_end + 1;
                        u64 sm = so[0], sw = so[3], shh = so[4];
                        if (sm != 0 && sm != 2 && sm != 4) break;
                        if (!so[1] || !so[2] || !sw || !shh) { run_end += slen; continue; }
                        __unsafe_unretained id<MTLTexture> sv = OBJ(so[1]), dv = OBJ(so[2]);
                        __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv, dt = dv.parentTexture ?: dv;
                        NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0, ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                        NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0, ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                        MTLPixelFormat dfmt = dt.pixelFormat;
                        MTLBlitOption bopt = (dfmt == MTLPixelFormatDepth32Float_Stencil8)
                            ? ((sm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil) : MTLBlitOptionNone;
                        int upgraded = (sm == 0 && dfmt != MTLPixelFormatDepth16Unorm);
                        u64 bpp = upgraded ? 4 : ((sm == 0) ? 2 : (sm == 2 ? 4 : 1));
                        u64 bpr = ((sw * bpp) + 255ull) & ~255ull, bytes = bpr * shh, aligned_bytes = (bytes + 255ull) & ~255ull;
                        if (!depth_scratch || run_off + bytes > depth_scratch.length) break;
                        items[n_items++] = (struct dsync_item4){ sv, st, dt, sl, ss, dl, ds, sw, shh, bpr, bytes, run_off, bopt, upgraded };
                        run_off += aligned_bytes;
                        if (upgraded) any_upgraded = 1; else any_native = 1;
                        st_sdepth++;
                        run_end += slen;
                    }
                    if (n_items > 0) {
                        __unsafe_unretained id<MTLComputePipelineState> sp_up = any_upgraded ? sync_depth_pipeline(0) : nil;
                        if (any_upgraded && sp_up) {
                            M4_PREP_DISPATCH;
                            if (compute_dirty) {
                                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                            }
                            [ce4 setComputePipelineState:sp_up]; M4_RESET_C();
                            MTLGPUAddress dsg = depth_scratch.gpuAddress;
                            for (u64 k = 0; k < n_items; k++) {
                                if (!items[k].upgraded) continue;
                                uint32_t stride = (uint32_t)(items[k].bpr / 4);
                                [at_c setTexture:items[k].sv.gpuResourceID atIndex:0];
                                [at_c setAddress:(dsg + items[k].off) atIndex:0];
                                [at_c setAddress:M4_TLAB(&stride, sizeof(stride)) atIndex:1];
                                [ce4 dispatchThreadgroups:MTLSizeMake((items[k].dw + 7) / 8, (items[k].dh + 7) / 8, 1)
                                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            }
                            ce4_stages_dirty |= MTLStageDispatch;
                        }
                        if (any_native) {
                            M4_PREP_BLIT;
                            if (depth_scratch_dirty) M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded) continue;
                                [ce4 copyFromTexture:items[k].st sourceSlice:items[k].ss sourceLevel:items[k].sl
                                        sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                            toBuffer:depth_scratch destinationOffset:items[k].off
                              destinationBytesPerRow:items[k].bpr destinationBytesPerImage:items[k].bytes];
                            }
                            ce4_stages_dirty |= MTLStageBlit;
                            M4_BLIT_MARK_UNTRACKED();
                        }
                        if (any_native || sp_up) {
                            M4_CE_SYNC((any_upgraded ? MTLStageDispatch : 0) | (any_native ? MTLStageBlit : 0), MTLStageBlit);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded && !sp_up) continue;
                                [ce4 copyFromBuffer:depth_scratch sourceOffset:items[k].off
                                  sourceBytesPerRow:items[k].bpr sourceBytesPerImage:items[k].bytes
                                         sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                          toTexture:items[k].dt destinationSlice:items[k].ds destinationLevel:items[k].dl
                                  destinationOrigin:MTLOriginMake(0, 0, 0) options:items[k].bopt];
                            }
                            depth_scratch_dirty = 1;
                            ce4_stages_dirty |= MTLStageBlit;
                            M4_BLIT_MARK_UNTRACKED();
                            st_benc++;
                        }
                    }
                    if (run_end > at) at = run_end - len;
                }
                break;
            }
            case K_DETILE_UPLOAD: {
                u64 run_end = at;
                while (run_end < a->words) {
                    u64 rh = w[run_end], rk = rh & 0xffff, rl = (rh >> 16) & 0xffff;
                    if (rk != K_DETILE_UPLOAD) break;
                    if (rl != 14 || run_end + rl > a->words) { ok = 0; break; }
                    run_end += rl;
                }
                if (!ok) break;
                static int detile_batch_on = -1;
                if (detile_batch_on < 0) {
                    const char *v = getenv("MACBOX_METAL_DETILE_BATCH");
                    detile_batch_on = !(v && strcmp(v, "0") == 0);
                }
                __unsafe_unretained id<MTLComputePipelineState> dp_batch = detile_batch_on ? detile_pipeline_kind(1) : nil;
                __unsafe_unretained id<MTLComputePipelineState> dp_single = dp_batch ? nil : detile_pipeline_kind(0);
                if (!dp_batch && !dp_single) { ok = 0; break; }
                if (!detile_done_loaded) {
                    os_unfair_lock_lock(&done_lock);
                    u64 cur_done = done_contiguous;
                    os_unfair_lock_unlock(&done_lock);
                    u64 ev_val = event.signaledValue;
                    u64 c_last = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                    detile_done_serial = (c_last > 0) ? cur_done : (cur_done > ev_val ? cur_done : ev_val);
                    detile_done_loaded = 1;
                }
                const u64 DETILE_CHUNK_MAX = 32ull << 20, DETILE_JOBS_MAX = 4096ull;
                u64 pos = at;
                while (pos < run_end) {
                    u64 chunk_end = pos, chunk_bytes = 0, chunk_valid = 0, chunk_tiles = 0;
                    while (chunk_end < run_end) {
                        const u64 *co = w + chunk_end + 1;
                        u64 meta = co[3];
                        uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                        uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu), elem_h = (uint32_t)(co[6] >> 32);
                        u64 dst_row_bytes = co[8], size_w = co[11], size_h = co[12];
                        __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                        __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                        if (sb && dt && elem_w && elem_h && size_w && size_h && elog2 <= 4u) {
                            u64 need = ((dst_row_bytes * (u64)elem_h) + 255ull) & ~255ull;
                            u64 nt = (u64)((elem_w + 7u) / 8u) * (u64)((elem_h + 7u) / 8u);
                            if (chunk_valid > 0 && (chunk_bytes + need > DETILE_CHUNK_MAX || chunk_valid >= DETILE_JOBS_MAX || chunk_tiles + nt > 0x7fffffffu)) break;
                            chunk_bytes += need; chunk_valid++; chunk_tiles += nt;
                        }
                        chunk_end += 14;
                    }
                    if (chunk_valid == 0) { pos = chunk_end; continue; }
                    int dslot = -1;
                    id<MTLBuffer> dscratch = acquire_detile_pool(
                        detile_ring_buf, detile_ring_serial, detile_ring_used, chunk_bytes, 4ull << 20,
                        MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked,
                        detile_done_serial, last_serial + 1, &dslot);
                    if (!dscratch) { ok = 0; break; }
                    if (dslot < 0 && !detile_overflow_resident(&detile_overflow, dscratch)) { ok = 0; break; }
                    if (dslot >= 0 && detile_used_n < 16) detile_used_slots[detile_used_n++] = dslot;
                    if (!detile_keep) detile_keep = [NSMutableArray new];
                    [detile_keep addObject:dscratch];

                    id<MTLBuffer> djobs = nil;
                    if (dp_batch) {
                        int jslot = -1;
                        djobs = acquire_detile_pool(
                            detile_jobs_buf, detile_jobs_serial, detile_jobs_used, chunk_valid * sizeof(struct detile_job), 65536ull,
                            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked,
                            detile_done_serial, last_serial + 1, &jslot);
                        if (djobs) {
                            if (jslot < 0 && !detile_overflow_resident(&detile_overflow, djobs)) { ok = 0; break; }
                            if (jslot >= 0 && detile_jobs_used_n < 16) detile_jobs_used_slots[detile_jobs_used_n++] = jslot;
                            [detile_keep addObject:djobs];
                        }
                    }
                    M4_PREP_DISPATCH;
                    if (compute_dirty & 1) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        compute_dirty &= ~1;
                    }
                    if (dp_batch && djobs && chunk_tiles > 0) {
                        struct detile_job *dj = (struct detile_job *)djobs.contents;
                        u64 off = 0, ji = 0, tile_acc = 0, prev_src_h = 0, prev_src_gpu = 0;
                        for (u64 cur = pos; cur < chunk_end; cur += 14) {
                            const u64 *co = w + cur + 1;
                            u64 meta = co[3];
                            uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                            uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu), elem_h = (uint32_t)(co[6] >> 32);
                            u64 dst_row_bytes = co[8], size_w = co[11], size_h = co[12];
                            __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                            __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                            if (!sb || !dt || !elem_w || !elem_h || !size_w || !size_h || elog2 > 4u) continue;
                            u64 need = ((dst_row_bytes * (u64)elem_h) + 255ull) & ~255ull;
                            uint32_t tx_n = (elem_w + 7u) / 8u, ty_n = (elem_h + 7u) / 8u;
                            tile_acc += (u64)tx_n * (u64)ty_n;
                            if (co[0] != prev_src_h) {
                                prev_src_h = co[0]; prev_src_gpu = sb.gpuAddress;
                                [detile_keep addObject:sb];
                            }
                            dj[ji++] = (struct detile_job){
                                .src_gpu = prev_src_gpu + co[1], .dst_off = (uint32_t)off, .tile_end = (uint32_t)tile_acc,
                                .tiles_x = tx_n, .meta = (uint32_t)(meta & 0x7ffffu), .pitch_blocks = (uint32_t)co[4],
                                .tail_x = (uint32_t)(co[5] & 0xffffffffu), .tail_y = (uint32_t)(co[5] >> 32),
                                .elem_w = elem_w, .elem_h = elem_h, .row_start = (uint32_t)co[7],
                                .dst_row_bytes = (uint32_t)dst_row_bytes, .page_off = (uint32_t)(meta >> 48),
                            };
                            off += need;
                        }
                        if (ji > 0 && tile_acc > 0) {
                            uint32_t tot = (uint32_t)tile_acc, gw = tot > 65535u ? 65535u : tot, gh = (tot + gw - 1u) / gw;
                            struct detile_batch_meta bm = { (uint32_t)ji, tot, gw, 0 };
                            [ce4 setComputePipelineState:dp_batch]; M4_RESET_C();
                            [at_c setAddress:djobs.gpuAddress atIndex:0];
                            [at_c setAddress:dscratch.gpuAddress atIndex:1];
                            [at_c setAddress:M4_TLAB(&bm, sizeof(bm)) atIndex:2];
                            [ce4 dispatchThreadgroups:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        }
                    } else {
                        __unsafe_unretained id<MTLComputePipelineState> dp = dp_single ?: detile_pipeline_kind(0);
                        if (!dp) { ok = 0; break; }
                        [ce4 setComputePipelineState:dp]; M4_RESET_C();
                        u64 off = 0;
                        for (u64 cur = pos; cur < chunk_end; cur += 14) {
                            const u64 *co = w + cur + 1;
                            u64 meta = co[3];
                            uint32_t kind_d = (uint32_t)(meta & 1u), elog2 = (uint32_t)((meta >> 1) & 7u);
                            uint32_t blog2 = (uint32_t)((meta >> 4) & 31u), bw_log2 = (uint32_t)((meta >> 9) & 15u);
                            uint32_t bh_log2 = (uint32_t)((meta >> 13) & 15u), in_tail = (uint32_t)((meta >> 17) & 1u);
                            uint32_t paged = (uint32_t)((meta >> 18) & 1u), page_off = (uint32_t)(meta >> 48);
                            uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu), elem_h = (uint32_t)(co[6] >> 32);
                            u64 dst_row_bytes = co[8], size_w = co[11], size_h = co[12];
                            __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                            __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                            if (!sb || !dt || !elem_w || !elem_h || !size_w || !size_h || elog2 > 4u) continue;
                            u64 need = ((dst_row_bytes * (u64)elem_h) + 255ull) & ~255ull;
                            struct detile_args da = {
                                kind_d, elog2, blog2, bw_log2, bh_log2, in_tail, (uint32_t)co[4],
                                (uint32_t)(co[5] & 0xffffffffu), (uint32_t)(co[5] >> 32),
                                elem_w, elem_h, (uint32_t)co[7], (uint32_t)dst_row_bytes, paged, page_off,
                            };
                            [at_c setAddress:(sb.gpuAddress + co[1]) atIndex:0];
                            [at_c setAddress:(dscratch.gpuAddress + off) atIndex:1];
                            [at_c setAddress:M4_TLAB(&da, sizeof(da)) atIndex:2];
                            [ce4 dispatchThreadgroups:MTLSizeMake((elem_w + 7u) / 8u, (elem_h + 7u) / 8u, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            off += need;
                        }
                    }
                    // Unified Metal 4 encoder: sync Dispatch -> Blit in place.
                    M4_CE_SYNC(MTLStageDispatch, MTLStageBlit);
                    u64 off = 0;
                    for (u64 cur = pos; cur < chunk_end; cur += 14) {
                        const u64 *co = w + cur + 1;
                        u64 meta = co[3];
                        uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                        u64 level = (meta >> 24) & 0xffull, slice = (meta >> 32) & 0xffffull;
                        uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu), elem_h = (uint32_t)(co[6] >> 32);
                        u64 dst_row_bytes = co[8], origin_x = co[9], origin_y = co[10], size_w = co[11], size_h = co[12];
                        __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                        __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                        if (!sb || !dt || !elem_w || !elem_h || !size_w || !size_h || elog2 > 4u) continue;
                        u64 sb_bytes = dst_row_bytes * (u64)elem_h, need = (sb_bytes + 255ull) & ~255ull;
                        [ce4 copyFromBuffer:dscratch sourceOffset:(NSUInteger)off
                          sourceBytesPerRow:(NSUInteger)dst_row_bytes sourceBytesPerImage:(NSUInteger)sb_bytes
                                 sourceSize:MTLSizeMake((NSUInteger)size_w, (NSUInteger)size_h, 1)
                                  toTexture:dt destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
                          destinationOrigin:MTLOriginMake((NSUInteger)origin_x, (NSUInteger)origin_y, 0)];
                        off += need;
                    }
                    ce4_stages_dirty |= MTLStageBlit;
                    M4_BLIT_MARK_UNTRACKED();
                    st_benc++;
                    pos = chunk_end;
                }
                if (ok) at = run_end - len;
                break;
            }
            case K_SHADOW_SYNC: {
                if (len != 7) { ok = 0; break; }
                u64 src_h = o[0], src_off = o[1], dst_h = o[2], dst_off = o[3], count = o[4];
                u64 mode = o[5] & 0xffffffffull;
                uint32_t w_bits = (uint32_t)(o[5] >> 32);
                if (!src_h || !dst_h || !count || mode > 1) break;
                __unsafe_unretained id<MTLComputePipelineState> sp = shadow_sync_pipeline(mode);
                if (!sp) break;
                __unsafe_unretained id<MTLBuffer> sb = OBJ(src_h), db = OBJ(dst_h);
                if (!sb || !db) break;
                M4_PREP_DISPATCH;
                if ((compute_dirty & 1) && !in_shadow_sync) {
                    M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                    compute_dirty &= ~1;
                }
                u64 aligned_off = src_off & ~3ull;
                uint32_t shift = (uint32_t)(src_off & 3ull);
                u64 src_need = mode ? (count * 12ull) : count, dst_need = mode ? (count * 16ull) : count;
                if (aligned_off + shift >= sb.length || dst_off >= db.length || dst_need > db.length - dst_off) break;
                u64 src_avail = sb.length - (aligned_off + shift);
                if (src_need > src_avail) { count = mode ? (src_avail / 12ull) : src_avail; if (!count) break; }
                u64 src_len_u64 = sb.length - aligned_off;
                uint32_t src_len = src_len_u64 > 0xffffffffull ? 0xffffffffu : (uint32_t)src_len_u64;
                struct shadow_sync_args sa = { (uint32_t)count, w_bits, shift, src_len };
                u64 sp_key = (u64)(uintptr_t)sp;
                if (cur_cpipe != sp_key) { [ce4 setComputePipelineState:sp]; M4_RESET_C(); cur_cpipe = sp_key; }
                else { cur_ch0 = 0; cur_ch1 = 0; }
                [at_c setAddress:(sb.gpuAddress + aligned_off) atIndex:0];
                [at_c setAddress:(db.gpuAddress + dst_off) atIndex:1];
                [at_c setAddress:M4_TLAB(&sa, sizeof(sa)) atIndex:2];
                if (mode == 0) {
                    u64 chunks = (count + 15ull) >> 4;
                    [ce4 dispatchThreadgroups:MTLSizeMake((chunks + 255ull) / 256ull, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [ce4 dispatchThreadgroups:MTLSizeMake((count + 63ull) / 64ull, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                ce4_stages_dirty |= MTLStageDispatch;
                compute_dirty |= 3; compute_wrote_since_enc = 1; in_shadow_sync = 1;
                break;
            }
            case K_DRAIN: {
                if (len != 2) { ok = 0; break; }
                u64 dr_t0 = now_ns();
                if (!cb_encoded) {
                    a->drain_empty++;
                } else {
                    M4_FLUSH_SUB_CB(o[0] != 0, 1);
                }
                a->drains++;
                a->drain_ns += now_ns() - dr_t0;
                break;
            }
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]), dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float] : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    make_resident(src_view);
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                    if (!cb_unresident) cb_unresident = [NSMutableArray new];
                    [cb_unresident addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                M4_PREP_DISPATCH;
                if (compute_dirty) M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                [ce4 setComputePipelineState:pipeline]; M4_RESET_C();
                [at_c setTexture:src_view.gpuResourceID atIndex:0];
                [at_c setTexture:dst_tex.gpuResourceID atIndex:1];
                [at_c setAddress:M4_TLAB(sizes, sizeof(sizes)) atIndex:0];
                [ce4 dispatchThreadgroups:MTLSizeMake((sizes[2] + 7) / 8, (sizes[3] + 7) / 8, 1)
                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                break;
            }
            case K_FG_SNAPSHOT: {
                if (len != 8 || !mfx_fg_enabled || !mfx_fg_ok) break;
                id<MTLTexture> depth_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> motion_tex = o[1] ? OBJ(o[1]) : nil;
                if (!depth_tex || !motion_tex) break;
                MTLPixelFormat mf = motion_tex.pixelFormat;
                struct fg_snap_req req = {
                    .depth = depth_tex,
                    .motion = motion_tex,
                    .in_w = (NSUInteger)(o[2] & 0xffffffffull),
                    .in_h = (NSUInteger)(o[2] >> 32),
                    .mv_sx = as_float(o[3] & 0xffffffffull),
                    .mv_sy = as_float(o[3] >> 32),
                    .near_p = as_float(o[4] & 0xffffffffull),
                    .far_p = as_float(o[4] >> 32),
                    .fov = as_float(o[5] & 0xffffffffull),
                    .dt = as_float(o[5] >> 32),
                    .depth_rev = (o[6] & 1ull) != 0,
                    .reset = (o[6] & 2ull) != 0,
                    .mv_decode = (o[6] & 4ull) != 0,
                    .snap_mfmt = (mf == MTLPixelFormatRG16Float || mf == MTLPixelFormatRG32Float)
                        ? MTLPixelFormatInvalid : MTLPixelFormatRG16Float,
                };
                req.is_auto = 1;
                if ((o[6] & 8ull) && !fg_mv_scale_custom) {
                    float csx = 1.0f, csy = 1.0f;
                    int st = fg_cal_snapshot(req.reset, &csx, &csy);
                    if (st == 3) break;
                    req.calibrating = st == 1;
                    req.mv_sx = csx;
                    req.mv_sy = csy;
                    req.in_w = 0;
                    req.in_h = 0;
                }
                if (!isfinite(req.mv_sx) || !isfinite(req.mv_sy)) break;
                u64 taken = atomic_load(&fg_snaps_taken);
                M4_FG_SNAP_RUN(req);
                static _Atomic int fg_auto_said4;
                if (atomic_load(&fg_snaps_taken) != taken && !atomic_exchange(&fg_auto_said4, 1)) {
                    fprintf(stderr, "macbox_metal: fg auto: first snapshot taken %lux%lu depth fmt=%lu motion fmt=%lu -> %lu mv_scale=%.1f,%.1f%s depth_rev=%d%s\n",
                            (unsigned long)depth_tex.width, (unsigned long)depth_tex.height,
                            (unsigned long)depth_tex.pixelFormat, (unsigned long)mf,
                            (unsigned long)(req.snap_mfmt != MTLPixelFormatInvalid ? req.snap_mfmt : mf),
                            fg_mv_scale_custom ? fg_mv_sx : req.mv_sx, fg_mv_scale_custom ? fg_mv_sy : req.mv_sy,
                            fg_mv_scale_custom ? " (MACBOX_METALFX_FG_MV_SCALE)" : "", req.depth_rev,
                            req.calibrating ? " (calibrating the motion units: no interpolation yet)" : "");
                }
                break;
            }
            case K_FG_PREUI: {
                if (len != 4 || !mfx_fg_enabled || !mfx_fg_ok || fg_ui_mode() != 0) break;
                id<MTLTexture> ptex = o[0] ? OBJ(o[0]) : nil;
                if (!ptex || ptex.textureType != MTLTextureType2D || ptex.sampleCount > 1
                    || ptex.width != (NSUInteger)(o[1] & 0xffffffffull) || ptex.height != (NSUInteger)(o[1] >> 32))
                    break;
                os_unfair_lock_lock(&fg_cal_lock);
                int rejected = fg_cal_state == 3;
                os_unfair_lock_unlock(&fg_cal_lock);
                if (rejected) break;
                int pi = (o[2] & 1ull) ? 1 : 0;
                if (fg_pre_forced() >= 0 && pi != fg_pre_forced()) break;
                if (!cb_retain) cb_retain = [NSMutableArray new];
                id<MTLTexture> pdst = mfx_ensure_private_tex(
                    &fg_preui_tex[pi], &fg_preui_w[pi], &fg_preui_h[pi], &fg_preui_fmt[pi], &fg_preui_usage[pi],
                    ptex.width, ptex.height, ptex.pixelFormat, MTLTextureUsageShaderRead, cb_retain);
                if (!pdst) break;
                M4_PREP_BLIT;
                M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                M4_BLIT_RESET();
                [ce4 copyFromTexture:ptex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(ptex.width, ptex.height, 1) toTexture:pdst destinationSlice:0
                    destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                ce4_stages_dirty |= MTLStageBlit;
                M4_BLIT_MARK_UNTRACKED();
                st_benc++;
                fg_preui_valid[pi] = 1;
                fg_preui_src[pi] = (o[2] & 2ull) ? 0 : (uintptr_t)(__bridge void *)ptex;
                static _Atomic int fg_preui_said4[2];
                if (!atomic_exchange(&fg_preui_said4[pi], 1))
                    fprintf(stderr, "macbox_metal: fg auto: first pre-UI copy %s the first pass %lux%lu fmt=%lu (ui=mask eps=%.3f)\n",
                            fg_pre_names[pi], (unsigned long)ptex.width, (unsigned long)ptex.height,
                            (unsigned long)ptex.pixelFormat, fg_ui_eps());
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 16) { ok = 0; break; }
                atomic_fetch_add_explicit(&fg_upscales_seen, 1, memory_order_relaxed);
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull), in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull), out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull), jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull), mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull), sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                float cam_near = as_float(o[13] & 0xffffffffull), cam_far = as_float(o[13] >> 32);
                float cam_fov = as_float(o[14] & 0xffffffffull), cam_dt = as_float(o[14] >> 32);
                int umode = (int)((uflags >> 18) & 3ull);
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init4 = 0;
                static float env_j_sx4 = 1.0f, env_j_sy4 = 1.0f, env_mv_sx4 = 1.0f, env_mv_sy4 = 1.0f, env_sharp4 = -1.0f;
                static int env_auto_exp4 = 0;
                if (!env_init4) {
                    env_init4 = 1;
                    const char *s = getenv("MACBOX_METALFX_SHARPNESS"); if (s && s[0]) env_sharp4 = strtof(s, NULL);
                    const char *js = getenv("MACBOX_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sx4 = -1.0f; env_j_sy4 = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sx4 = 1.0f; env_j_sy4 = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sx4 = -1.0f; env_j_sy4 = 1.0f; }
                    }
                    const char *ms = getenv("MACBOX_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sx4 = -1.0f; env_mv_sy4 = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sx4 = 1.0f; env_mv_sy4 = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sx4 = -1.0f; env_mv_sy4 = 1.0f; }
                    }
                    const char *ae = getenv("MACBOX_METALFX_AUTO_EXP");
                    env_auto_exp4 = (ae && strcmp(ae, "1") == 0) ? 1 : 0;
                }
                float use_sharp = (env_sharp4 >= 0.0f) ? env_sharp4 : (enable_sharpen ? sharpness : 0.0f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float] : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    make_resident(color_view);
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                    if (!cb_unresident) cb_unresident = [NSMutableArray new];
                    [cb_unresident addObject:color_view];
                }
                int did_mfx = 0;
#if MACBOX_HAVE_MTL4FX
                if (umode == 0 && depth_tex && motion_tex
                    && [MTLFXTemporalScalerDescriptor supportsMetal4FX:device]
                    && mfx_temporal_allowed() && mfx4_ensure_compiler()) {
                    int auto_exp = env_auto_exp4 && (((uflags & 0x20ull) != 0) || !exp_tex);
                    int disp_mv = (uflags & 0x2ull) != 0, jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    struct mfx_temporal_key want4 = {0};
                    want4.color_fmt = color_view.pixelFormat; want4.depth_fmt = depth_tex.pixelFormat;
                    want4.motion_fmt = motion_tex.pixelFormat;
                    want4.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want4.in_w = color_view.width; want4.in_h = color_view.height;
                    want4.out_w = out_w; want4.out_h = out_h;
                    want4.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx4_temporal || memcmp(&mfx4_temporal_k, &want4, sizeof(want4)) != 0) {
                        if (mfx4_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx4_temporal];
                            mfx4_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want4.color_fmt; md.depthTextureFormat = want4.depth_fmt;
                        md.motionTextureFormat = want4.motion_fmt; md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want4.in_w; md.inputHeight = want4.in_h;
                        md.outputWidth = want4.out_w; md.outputHeight = want4.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) { md.reactiveMaskTextureEnabled = YES; md.reactiveMaskTextureFormat = want4.reactive_fmt; }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)])
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)])
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        id<MTL4FXTemporalScaler> s4 = [md newTemporalScalerWithDevice:device compiler:mfx4_compiler];
                        if (s4) {
                            mfx4_temporal = s4; mfx4_temporal_k = want4; just_created = 1;
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (backend=metal4-inline cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d dyn=%d)\n",
                                    (unsigned long)want4.in_w, (unsigned long)want4.in_h, (unsigned long)want4.out_w, (unsigned long)want4.out_h,
                                    (unsigned long)want4.color_fmt, (unsigned long)want4.depth_fmt, (unsigned long)want4.motion_fmt,
                                    (unsigned long)want4.reactive_fmt, auto_exp, dyn_res);
                        }
                    }
                    id<MTL4FXTemporalScaler> ts4 = mfx4_temporal;
                    if (ts4) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([ts4 respondsToSelector:@selector(reactiveMaskTextureUsage)])
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(ts4, @selector(reactiveMaskTextureUsage));
                            else if ([ts4 respondsToSelector:@selector(reactiveTextureUsage)])
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(ts4, @selector(reactiveTextureUsage));
                        }
                        int usage_ok = ((color_view.usage & ts4.colorTextureUsage) == ts4.colorTextureUsage)
                            && ((depth_tex.usage & ts4.depthTextureUsage) == ts4.depthTextureUsage)
                            && ((motion_tex.usage & ts4.motionTextureUsage) == ts4.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, ts4.outputTextureUsage, cb_retain) : nil;
                        if (out_tex) {
                            id<MTLTexture> exp_r16 = nil;
                            if (!auto_exp) {
                                if (exp_tex) {
                                    if (exp_tex.pixelFormat == MTLPixelFormatR16Float) {
                                        exp_r16 = exp_tex;
                                    } else {
                                        exp_r16 = ensure_mfx_exp();
                                        id<MTLComputePipelineState> ep = mfx_finish_pipeline(2);
                                        if (exp_r16 && ep) {
                                            M4_PREP_DISPATCH;
                                            if (compute_dirty) {
                                                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                                            }
                                            [ce4 setComputePipelineState:ep]; M4_RESET_C();
                                            [at_c setTexture:exp_tex.gpuResourceID atIndex:0];
                                            [at_c setTexture:exp_r16.gpuResourceID atIndex:1];
                                            [ce4 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                            ce4_stages_dirty |= MTLStageDispatch;
                                            compute_dirty = 1;
                                        }
                                    }
                                } else {
                                    exp_r16 = ensure_mfx_exp_one();
                                }
                            }
                            // Encode MTL4FXTemporalScaler inline into cb4 (zero cross-queue hops).
                            M4_PRE_MFX_SYNC;
                            commit_residency_added(st_on, &st_rcom, &st_rcom_ns, &st_r_ns, &st_rw_ns, &st_rr_ns);
                            ts4.colorTexture = color_view;
                            ts4.depthTexture = depth_tex;
                            ts4.motionTexture = motion_tex;
                            ts4.outputTexture = out_tex;
                            ts4.exposureTexture = auto_exp ? nil : exp_r16;
                            ts4.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            ts4.inputContentWidth = in_w; ts4.inputContentHeight = in_h;
                            ts4.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sx4;
                            ts4.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sy4;
                            ts4.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sx4;
                            ts4.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sy4;
                            ts4.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            ts4.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            ts4.reset = (reset || just_created) ? YES : NO;
                            ts4.fence = (use_fence && ((qid == 0 && rfence_armed) || fence_armed))
                                ? ((qid == 0 && rfence_armed) ? mtl4_rfence : qfence4) : nil;
                            [ts4 encodeToCommandBuffer:cb4];
                            cb_encoded = 1;
                            mfx_post_bar = 1;
                            last_was_render = 0; render_bar_pending = 1; nonrender_pending = 1;
                            ts4.colorTexture = nil; ts4.depthTexture = nil; ts4.motionTexture = nil;
                            ts4.exposureTexture = nil; ts4.reactiveMaskTexture = nil; ts4.outputTexture = nil;
                            [cb_retain addObject:ts4]; [cb_retain addObject:out_tex];
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                M4_PREP_DISPATCH;
                                [ce4 setComputePipelineState:fp]; M4_RESET_C();
                                [at_c setTexture:out_tex.gpuResourceID atIndex:0];
                                [at_c setTexture:dst_tex.gpuResourceID atIndex:1];
                                [at_c setAddress:M4_TLAB(&fa, sizeof(fa)) atIndex:0];
                                [ce4 dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
#endif
                // Snapshot active-rect depth and motion vectors for live FG if enabled.
                if (mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex) {
                    struct fg_snap_req req = {
                        .depth = depth_tex,
                        .motion = motion_tex,
                        .in_w = in_w,
                        .in_h = in_h,
                        .mv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sx4,
                        .mv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sy4,
                        .near_p = cam_near,
                        .far_p = cam_far,
                        .fov = cam_fov,
                        .dt = cam_dt,
                        .depth_rev = (uflags & 0x8ull) != 0,
                        .reset = reset,
                        .mv_decode = 0,
                        .snap_mfmt = MTLPixelFormatInvalid,
                    };
                    M4_FG_SNAP_RUN(req);
                }
#if MACBOX_HAVE_MTL4FX
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsMetal4FX:device] && mfx4_ensure_compiler()) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want = {0};
                    want.color_fmt = color_view.pixelFormat; want.in_w = color_view.width; want.in_h = color_view.height;
                    want.out_w = out_w; want.out_h = out_h; want.mode = cm;
                    if (!mfx4_spatial || memcmp(&mfx4_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx4_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx4_spatial];
                            mfx4_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt; sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w; sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w; sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        id<MTL4FXSpatialScaler> ns4 = [sd newSpatialScalerWithDevice:device compiler:mfx4_compiler];
                        if (ns4) { mfx4_spatial = ns4; mfx4_spatial_k = want; }
                    }
                    id<MTL4FXSpatialScaler> ss4 = mfx4_spatial;
                    if (ss4 && (color_view.usage & ss4.colorTextureUsage) == ss4.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, ss4.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            M4_PRE_MFX_SYNC;
                            commit_residency_added(st_on, &st_rcom, &st_rcom_ns, &st_r_ns, &st_rw_ns, &st_rr_ns);
                            ss4.colorTexture = color_view;
                            ss4.outputTexture = out_tex;
                            ss4.inputContentWidth = in_w; ss4.inputContentHeight = in_h;
                            ss4.fence = (use_fence && ((qid == 0 && rfence_armed) || fence_armed))
                                ? ((qid == 0 && rfence_armed) ? mtl4_rfence : qfence4) : nil;
                            [ss4 encodeToCommandBuffer:cb4];
                            cb_encoded = 1;
                            mfx_post_bar = 1;
                            last_was_render = 0; render_bar_pending = 1; nonrender_pending = 1;
                            ss4.colorTexture = nil; ss4.outputTexture = nil;
                            [cb_retain addObject:ss4]; [cb_retain addObject:out_tex];
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                M4_PREP_DISPATCH;
                                [ce4 setComputePipelineState:fp]; M4_RESET_C();
                                [at_c setTexture:out_tex.gpuResourceID atIndex:0];
                                [at_c setTexture:dst_tex.gpuResourceID atIndex:1];
                                [at_c setAddress:M4_TLAB(&fa, sizeof(fa)) atIndex:0];
                                [ce4 dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
#endif
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    M4_PREP_DISPATCH;
                    if (compute_dirty) M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                    [ce4 setComputePipelineState:pipeline]; M4_RESET_C();
                    [at_c setTexture:color_view.gpuResourceID atIndex:0];
                    [at_c setTexture:dst_tex.gpuResourceID atIndex:1];
                    [at_c setAddress:M4_TLAB(sizes, sizeof(sizes)) atIndex:0];
                    [ce4 dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                    compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                }
                break;
            }
            case K_METALFX_INTERPOLATE: {
                if (len != 14) { ok = 0; break; }
                id<MTLTexture> color_t = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> out_t = o[6] ? OBJ(o[6]) : nil;
                if (!color_t || !out_t) { ok = 0; break; }
                int encoded = 0;
                id<MTLBuffer> status_t = o[12] ? OBJ(o[12]) : nil;
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    u64 fg_flags = o[0];
                    int reset_hist = (fg_flags & 1u) != 0;
                    int depth_rev = ((fg_flags >> 1) & 1u) != 0;
                    int ui_comp = ((fg_flags >> 2) & 1u) != 0;
                    id<MTLTexture> prev_t = o[2] ? OBJ(o[2]) : nil;
                    id<MTLTexture> depth_t = o[3] ? OBJ(o[3]) : nil;
                    id<MTLTexture> motion_t = o[4] ? OBJ(o[4]) : nil;
                    id<MTLTexture> ui_t = o[5] ? OBJ(o[5]) : nil;
                    if (mfx_fg_ok && prev_t && depth_t && motion_t
                        && prev_t.width == color_t.width && prev_t.height == color_t.height
                        && prev_t.pixelFormat == color_t.pixelFormat
                        && motion_t.width == depth_t.width && motion_t.height == depth_t.height
                        && out_t.storageMode == MTLStorageModePrivate) {
                        float cmd_mv_sx = as_float(o[7] & 0xffffffffu), cmd_mv_sy = as_float(o[7] >> 32);
                        id<MTLTexture> use_depth = depth_t, use_motion = motion_t;
                        int d_is_r32f = (depth_t.pixelFormat == MTLPixelFormatR32Float);
                        if ((d_is_r32f || mfx_is_depth_format(depth_t.pixelFormat))
                            && (depth_t.usage & MTLTextureUsageShaderRead) != 0
                            && (motion_t.usage & MTLTextureUsageShaderRead) != 0) {
                            id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(d_is_r32f);
                            if (spso) {
                                if (!cb_retain) cb_retain = [NSMutableArray new];
                                id<MTLTexture> sd = mfx_ensure_private_tex(
                                    &fg_cmd_depth, &fg_cmd_depth_w, &fg_cmd_depth_h, &fg_cmd_depth_fmt, &fg_cmd_depth_usage,
                                    depth_t.width, depth_t.height, MTLPixelFormatR32Float,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                                id<MTLTexture> sm = mfx_ensure_private_tex(
                                    &fg_cmd_motion, &fg_cmd_mv_w, &fg_cmd_mv_h, &fg_cmd_mv_fmt, &fg_cmd_mv_usage,
                                    motion_t.width, motion_t.height, motion_t.pixelFormat,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                                if (sd && sm) {
                                    struct fg_snap_args sa = {
                                        (uint32_t)depth_t.width, (uint32_t)depth_t.height,
                                        (uint32_t)depth_t.width, (uint32_t)depth_t.height,
                                        isfinite(cmd_mv_sx) ? cmd_mv_sx : 1.0f, isfinite(cmd_mv_sy) ? cmd_mv_sy : 1.0f,
                                        depth_rev ? 1u : 0u, 0u, 1u, 0u, 1u, 0u,
                                    };
                                    M4_PREP_DISPATCH;
                                    if (compute_dirty) {
                                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                                        typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                                    }
                                    [ce4 setComputePipelineState:spso]; M4_RESET_C();
                                    [at_c setTexture:depth_t.gpuResourceID atIndex:0];
                                    [at_c setTexture:motion_t.gpuResourceID atIndex:1];
                                    [at_c setTexture:sd.gpuResourceID atIndex:2];
                                    [at_c setTexture:sm.gpuResourceID atIndex:3];
                                    [at_c setAddress:M4_TLAB(&sa, sizeof(sa)) atIndex:0];
                                    [ce4 dispatchThreadgroups:MTLSizeMake((depth_t.width + 15) / 16, (depth_t.height + 15) / 16, 1)
                                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                    ce4_stages_dirty |= MTLStageDispatch;
                                    compute_dirty = 1;
                                    use_depth = sd; use_motion = sm;
                                }
                            }
                        }
                        MTLPixelFormat uifmt = ui_t ? ui_t.pixelFormat : MTLPixelFormatInvalid;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            color_t.pixelFormat, use_depth.pixelFormat, use_motion.pixelFormat,
                            uifmt, out_t.pixelFormat, use_depth.width, use_depth.height, out_t.width, out_t.height);
                        if (fg
                            && (color_t.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (use_depth.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (use_motion.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && (out_t.usage & fg.outputTextureUsage) == fg.outputTextureUsage
                            && (!ui_t || (ui_t.usage & fg.uiTextureUsage) == fg.uiTextureUsage)) {
                            M4_FLUSH_SUB_CB(0, 0);
                            if (ok) {
                                fg.colorTexture = color_t; fg.prevColorTexture = prev_t;
                                fg.depthTexture = use_depth; fg.motionTexture = use_motion;
                                if (ui_t) { fg.uiTexture = ui_t; fg.uiTextureComposited = ui_comp ? YES : NO; }
                                else { fg.uiTexture = nil; fg.uiTextureComposited = NO; }
                                fg.outputTexture = out_t;
                                fg.motionVectorScaleX = cmd_mv_sx; fg.motionVectorScaleY = cmd_mv_sy;
                                fg.jitterOffsetX = as_float(o[8] & 0xffffffffu); fg.jitterOffsetY = as_float(o[8] >> 32);
                                float dt = as_float(o[9] & 0xffffffffu), near_p = as_float(o[9] >> 32);
                                float far_p = as_float(o[10] & 0xffffffffu), fov = as_float(o[10] >> 32);
                                float aspect = as_float(o[11] & 0xffffffffu);
                                fg.deltaTime = dt > 0.0f ? dt : (1.0f / 30.0f);
                                fg.nearPlane = near_p > 0.0f ? near_p : 0.1f;
                                fg.farPlane = far_p > 0.0f ? far_p : 1000.0f;
                                fg.fieldOfView = fov > 0.0f ? fov : 60.0f;
                                fg.aspectRatio = aspect > 0.0f ? aspect : ((float)out_t.width / (float)out_t.height);
                                fg.shouldResetHistory = reset_hist ? YES : NO;
                                fg.depthReversed = depth_rev ? YES : NO;
                                fg.fence = nil;
                                id<MTLCommandBuffer> mfx_cb = new_command_buffer(queue, 1, @"mfx-fg");
                                if (queue_order_event && queue_order_seq > 0)
                                    order_wait(mfx_cb, queue_order_seq);
                                if (!use_compute && a->wait_other > 0 && compute_event) {
                                    u64 c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                                    u64 c_wait = a->wait_other < c_max ? a->wait_other : c_max;
                                    if (c_wait > 0 && compute_event.signaledValue < c_wait)
                                        [mfx_cb encodeWaitForEvent:compute_event value:c_wait];
                                }
                                if (use_compute && compute_order_event && compute_order_seq > 0)
                                    [mfx_cb encodeWaitForEvent:compute_order_event value:compute_order_seq];
                                [fg encodeToCommandBuffer:mfx_cb];
                                u64 mfx_fg_qseq = queue_order_event ? ++queue_order_seq : 0;
                                if (mfx_fg_qseq > 0) order_signal(mfx_cb, mfx_fg_qseq);
                                fg.colorTexture = nil; fg.prevColorTexture = nil; fg.depthTexture = nil;
                                fg.motionTexture = nil; fg.uiTexture = nil; fg.outputTexture = nil;
                                [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        gpu_error(done.error);
                                        if (mfx_fg_qseq > 0) order_release(mfx_fg_qseq);
                                    } else {
                                        mfx_note_gpu_time(done, st_on, nil);
                                    }
                                }];
                                attach_residency(mfx_cb);
                                [mfx_cb commit];
                                stream_waited = 0;
                                sub_cb_committed = 1;
                                st_extra_cbs++;
                                encoded = 1;
                            }
                        }
                    }
                }
#endif
                if (!encoded) {
                    if (color_t.pixelFormat == out_t.pixelFormat
                        && color_t.width == out_t.width && color_t.height == out_t.height) {
                        M4_PREP_BLIT;
                        if (ce4_stages_dirty & MTLStageBlit) M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                        [ce4 copyFromTexture:color_t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(color_t.width, color_t.height, 1)
                                   toTexture:out_t destinationSlice:0 destinationLevel:0
                           destinationOrigin:MTLOriginMake(0, 0, 0)];
                        ce4_stages_dirty |= MTLStageBlit;
                        M4_BLIT_MARK_UNTRACKED();
                    } else {
                        ok = 0;
                    }
                }
                if (status_t && status_t.storageMode != MTLStorageModePrivate
                    && status_t.length >= sizeof(uint32_t) && status_t.contents) {
                    *(uint32_t *)status_t.contents = encoded ? 1u : (ok ? 0u : 2u);
                }
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2], .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3], .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4], .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32), ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    M4_PREP_DISPATCH;
                    if (compute_dirty) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        compute_dirty = 0; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                    }
                    [ce4 setComputePipelineState:cp]; M4_RESET_C();
                    [at_c setAddress:(((id<MTLBuffer>)OBJ(o[1])).gpuAddress + o[2]) atIndex:0];
                    [at_c setAddress:M4_TLAB(&ca, sizeof(ca)) atIndex:1];
                    [ce4 dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                    ce4_stages_dirty |= MTLStageDispatch;
                    compute_dirty |= 1; compute_wrote_since_enc = 1; buf_wrote_since_tex_bar = 1;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    M4_PREP_DISPATCH;
                    if (compute_dirty & 6) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        compute_dirty &= ~6; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                    }
                    [ce4 setComputePipelineState:cp]; M4_RESET_C();
                    [at_c setTexture:((id<MTLTexture>)OBJ(o[1])).gpuResourceID atIndex:0];
                    [at_c setAddress:M4_TLAB(&ca, sizeof(ca)) atIndex:0];
                    [ce4 dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, mode <= 3 ? 1 : z)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                    ce4_stages_dirty |= MTLStageDispatch;
                    compute_dirty |= 2; compute_wrote_since_enc = 1;
                } else if (mode >= 13 && mode <= 18) {
                    if (!ca.w) break;
                    if (mode >= 16 && !ca.slices) ca.slices = 1;
                    u64 z = (mode >= 16) ? ca.slices : 1;
                    M4_PREP_DISPATCH;
                    if (compute_dirty & 6) {
                        M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                        compute_dirty &= ~6; typed_read_inval_pending = 0; buf_wrote_since_tex_bar = 0;
                    }
                    [ce4 setComputePipelineState:cp]; M4_RESET_C();
                    [at_c setTexture:((id<MTLTexture>)OBJ(o[1])).gpuResourceID atIndex:0];
                    [at_c setAddress:M4_TLAB(&ca, sizeof(ca)) atIndex:0];
                    [ce4 dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, mode <= 15 ? 1 : z, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    M4_CE_SYNC(MTLStageDispatch, M4_CE_ALL3);
                    ce4_stages_dirty |= MTLStageDispatch;
                    compute_dirty |= 2; compute_wrote_since_enc = 1;
                }
                break;
            }
            case K_RESOLVE: {
                if (len != 7) { ok = 0; break; }
                if (!o[0] || !o[2]) break;
                id<MTLTexture> src_t = OBJ(o[0]), dst_t = OBJ(o[2]);
                NSUInteger slvl = (NSUInteger)(o[1] & 0xffff), sslc = (NSUInteger)((o[1] >> 16) & 0xffff);
                NSUInteger dlvl = (NSUInteger)(o[3] & 0xffff), dslc = (NSUInteger)((o[3] >> 16) & 0xffff);
                if (slvl >= src_t.mipmapLevelCount || sslc >= src_t.arrayLength
                    || dlvl >= dst_t.mipmapLevelCount || dslc >= dst_t.arrayLength) break;
                NSUInteger sw = src_t.width >> slvl; if (!sw) sw = 1;
                NSUInteger sh = src_t.height >> slvl; if (!sh) sh = 1;
                NSUInteger dw = dst_t.width >> dlvl; if (!dw) dw = 1;
                NSUInteger dh = dst_t.height >> dlvl; if (!dh) dh = 1;
                if (src_t.sampleCount <= 1) {
                    id<MTLTexture> copy_src = src_t;
                    if (src_t.pixelFormat != dst_t.pixelFormat) {
                        if (src_t.usage & MTLTextureUsagePixelFormatView) {
                            id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                            if (!v) break;
                            make_resident(v);
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            if (!cb_unresident) cb_unresident = [NSMutableArray new];
                            [cb_unresident addObject:v];
                            copy_src = v;
                        } else break;
                    }
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    M4_PREP_BLIT;
                    if (ce4_stages_dirty & MTLStageBlit) M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    [ce4 copyFromTexture:copy_src sourceSlice:sslc sourceLevel:slvl sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(cw, ch, 1) toTexture:dst_t destinationSlice:dslc
                        destinationLevel:dlvl destinationOrigin:MTLOriginMake(0, 0, 0)];
                    ce4_stages_dirty |= MTLStageBlit;
                    M4_BLIT_MARK_UNTRACKED();
                    st_benc++;
                    break;
                }
                if (dst_t.sampleCount != 1 || !(src_t.usage & MTLTextureUsageRenderTarget)) break;
                M4_END_CE4; M4_END_R4;
                MTLPixelFormat fmt = o[4] ? (MTLPixelFormat)o[4] : src_t.pixelFormat;
                id<MTLTexture> src_v = src_t;
                if (src_t.pixelFormat != fmt && (src_t.usage & MTLTextureUsagePixelFormatView)) {
                    id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:fmt];
                    if (v) {
                        make_resident(v);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        [cb_retain addObject:v];
                        if (!cb_unresident) cb_unresident = [NSMutableArray new];
                        [cb_unresident addObject:v];
                        src_v = v;
                    } else fmt = src_t.pixelFormat;
                } else fmt = src_t.pixelFormat;
                id<MTLTexture> tmp_t = nil, blit_src = nil, target_dst = dst_t;
                NSUInteger target_lvl = dlvl, target_slc = dslc;
                int direct_ok = ((dst_t.usage & MTLTextureUsageRenderTarget) != 0) && (sw == dw && sh == dh);
                if (direct_ok && dst_t.pixelFormat != fmt) {
                    if (dst_t.usage & MTLTextureUsagePixelFormatView) {
                        id<MTLTexture> v = [dst_t newTextureViewWithPixelFormat:fmt];
                        if (v) {
                            make_resident(v);
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            if (!cb_unresident) cb_unresident = [NSMutableArray new];
                            [cb_unresident addObject:v];
                            target_dst = v;
                        } else direct_ok = 0;
                    } else direct_ok = 0;
                }
                if (!direct_ok) {
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:sw height:sh mipmapped:NO];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead
                        | (dst_t.pixelFormat != fmt ? MTLTextureUsagePixelFormatView : 0);
                    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    tmp_t = [device newTextureWithDescriptor:td];
                    if (!tmp_t) break;
                    make_resident(tmp_t);
                    commit_residency_added_now();
                    if (!cb_unresident) cb_unresident = [NSMutableArray new];
                    [cb_unresident addObject:tmp_t];
                    blit_src = tmp_t;
                    if (dst_t.pixelFormat != fmt) {
                        id<MTLTexture> v = [tmp_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                        if (!v) break;
                        make_resident(v);
                        commit_residency_added_now();
                        [cb_unresident addObject:v];
                        blit_src = v;
                    }
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:tmp_t];
                    if (blit_src != tmp_t) [cb_retain addObject:blit_src];
                    target_dst = tmp_t; target_lvl = 0; target_slc = 0;
                }
                MTL4RenderPassDescriptor *rpd = [MTL4RenderPassDescriptor new];
                if (o[5] & 1) {
                    rpd.depthAttachment.texture = src_v; rpd.depthAttachment.level = slvl; rpd.depthAttachment.slice = sslc;
                    rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    rpd.depthAttachment.resolveTexture = target_dst; rpd.depthAttachment.resolveLevel = target_lvl;
                    rpd.depthAttachment.resolveSlice = target_slc;
                    rpd.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                    rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rpd.colorAttachments[0].texture = src_v; rpd.colorAttachments[0].level = slvl; rpd.colorAttachments[0].slice = sslc;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    rpd.colorAttachments[0].resolveTexture = target_dst; rpd.colorAttachments[0].resolveLevel = target_lvl;
                    rpd.colorAttachments[0].resolveSlice = target_slc;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                id<MTL4RenderCommandEncoder> renc = [cb4 renderCommandEncoderWithDescriptor:rpd];
                if (!renc) { ok = 0; break; }
                if (__builtin_expect(err_info > 0, 0))
                    renc.label = [NSString stringWithFormat:@"mtl4-resolve#%llu(%lux%lu)",
                                  (unsigned long long)(st_renc + 1), (unsigned long)sw, (unsigned long)sh];
                if (use_qbar || mfx_post_bar) {
                    [renc barrierAfterQueueStages:(mfx_post_bar ? MTLStageAll : M4_ALL_GPU)
                                     beforeStages:MTLStageFragment visibilityOptions:q_vis];
                    mfx_post_bar = 0;
                }
                if (use_fence) {
                    if (fence_armed) [renc waitForFence:qfence4 beforeEncoderStages:MTLStageFragment];
                    if (qid == 0 && rfence_armed) [renc waitForFence:mtl4_rfence beforeEncoderStages:MTLStageFragment];
                    [renc updateFence:qfence4 afterEncoderStages:MTLStageFragment];
                    fence_armed = 1;
                    if (qid == 0) { rfence_armed = 0; render_bar_pending = 0; }
                }
                if (use_qbar) {
                    [renc barrierAfterStages:MTLStageFragment beforeQueueStages:M4_ALL_GPU visibilityOptions:q_vis];
                }
                [renc endEncoding];
                st_renc++; cb_encoded = 1;
                last_was_render = 1; render_bar_pending = 1;
                if (blit_src) {
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    M4_PREP_BLIT;
                    if (ce4_stages_dirty & MTLStageBlit) M4_CE_SYNC(MTLStageBlit, MTLStageBlit);
                    [ce4 copyFromTexture:blit_src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(cw, ch, 1) toTexture:dst_t destinationSlice:dslc
                        destinationLevel:dlvl destinationOrigin:MTLOriginMake(0, 0, 0)];
                    ce4_stages_dirty |= MTLStageBlit;
                    M4_BLIT_MARK_UNTRACKED();
                    st_benc++;
                }
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        M4_DBG_MARK(6, at, 0, 0);
        M4_END_CE4;
        M4_END_R4;
        free(clamped_at); clamped_at = NULL;
        free(rect_offs); rect_offs = NULL;

#undef M4_TLAB
#undef M4_ALL_RENDER
#undef M4_CE_ALL3
#undef M4_ALL_GPU
#undef M4_RESET_C
#undef M4_RESET_R
#undef M4_BLIT_RESET
#undef M4_BLIT_MARK_UNTRACKED
#undef M4_MESH_DIRTY_WAR
#undef M4_BUF_INFO
#undef M4_TEX_INFO
#undef M4_CE_SYNC
#undef M4_FLUSH_CE_BAR
#undef M4_FLUSH_TYPED_READ_INVAL
#undef M4_END_CE4
#undef M4_END_R4
#undef M4_OPEN_CE4
#undef M4_PREP_DISPATCH
#undef M4_PREP_BLIT
#undef M4_PRE_MFX_SYNC
#undef M4_WAIT_DEPS
#undef M4_FLUSH_SUB_CB
#undef M4_FG_SNAP_RUN

        if (!ok) {
            if (slot_held) {
                [cb4 endCommandBuffer];
                dispatch_semaphore_signal(slot_sem);
                slot_held = 0;
            }
            if (detile_overflow_requested) [detile_overflow endResidency];
            if (!sub_cb_committed) {
                mtl4_fence_armed[qid] = saved_fence_armed;
                if (qid == 0) mtl4_rfence_armed = saved_rfence_armed;
                mtl4_last_was_render[qid] = saved_last_was_render;
                mtl4_render_bar_pending[qid] = saved_render_bar;
                mtl4_nonrender_pending[qid] = saved_nonrender;
                atomic_store_explicit(&rt_event_waited, saved_rt_event_waited, memory_order_release);
                for (int di = 0; di < detile_used_n; di++) detile_ring_serial[detile_used_slots[di]] = 0;
                for (int ji = 0; ji < detile_jobs_used_n; ji++) detile_jobs_serial[detile_jobs_used_slots[ji]] = 0;
            }
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            u64 fh = (at < a->words) ? w[at] : 0;
            u64 fk = fh & 0xffff, fl = (fh >> 16) & 0xffff;
            static _Atomic u64 m4_decode_err_n;
            if (atomic_fetch_add(&m4_decode_err_n, 1) < 16) {
                fprintf(stderr, "macbox_metal: Metal 4 submit decode failed async=%d word=%llu/%llu hdr=0x%llx (kind=%llu len=%llu)\n",
                        use_compute, at, a->words, fh, fk, fl);
                fflush(stderr);
            }
            a->bad = at;
            a->serial = 0xDEAD000100000000ull | ((fl & 0xffull) << 16) | (fk & 0xffffull);
            if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
            return 0;
        }

        commit_residency_added(st_on, &st_rcom, &st_rcom_ns, &st_r_ns, &st_rw_ns, &st_rr_ns);
        if (detile_overflow) {
            [detile_overflow commit];
            [detile_overflow requestResidency];
            detile_overflow_requested = 1;
            [cb4 useResidencySet:detile_overflow];
        }
        mtl4_attach_residency(cb4);
        [cb4 endCommandBuffer];

        if (st_on) {
            gstats.cbs += 1 + st_extra_cbs;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.render_pipelined += st_rpipe;
            gstats.render_merged += st_rmerge;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_c_u1 += st_icu1;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.barriers_c += st_bc;
            gstats.barriers_c_imp += st_bc_imp;
            gstats.barriers_c_narrow += st_bc_narrow;
            gstats.barriers_c_res += st_bc_res;
            gstats.barriers_c_skip += st_bc_skip;
            gstats.barriers_r += st_br;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.res_commit_ns += st_rcom_ns;
            gstats.enc_cpu_ns += now_ns() - st_enc_t0;
        }

        u64 serial = ++last_serial;
        if (scr_slot >= 0) scr4_serial[qid][scr_slot] = serial;
        if (tlab_slot >= 0) tlab4_serial[qid][tlab_slot] = serial;
        if (rect_slot >= 0) rect4_serial[qid][rect_slot] = serial;
        if (depth_slot >= 0) depth4_serial[qid][depth_slot] = serial;

        if (gpu_dead()) {
            if (detile_overflow_requested) [detile_overflow endResidency];
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            mark_serial_done(serial);
            if (slot_held) { dispatch_semaphore_signal(slot_sem); slot_held = 0; }
            if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
            a->serial = serial;
            a->ok = 1;
            return 0;
        }

        if (!stream_waited) {
            if (!use_compute) {
                if (queue_order_event && queue_order_seq > mtl4_last_qseq) {
                    id<MTLEvent> _wev = (queue_order_fast && !atomic_load_explicit(&order_fault_seen, memory_order_acquire))
                        ? queue_order_fast : (id<MTLEvent>)queue_order_event;
                    [q4 waitForEvent:_wev value:queue_order_seq];
                }
                if (a->wait_other > 0 && compute_event) {
                    u64 c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                    u64 c_wait = a->wait_other < c_max ? a->wait_other : c_max;
                    if (c_wait > 0 && compute_event.signaledValue < c_wait) {
                        [q4 waitForEvent:compute_event value:c_wait];
                    }
                }
                if (rt_event) {
                    u64 rt_cur = atomic_load_explicit(&rt_refit_event_val, memory_order_acquire);
                    u64 rt_waited = atomic_load_explicit(&rt_event_waited, memory_order_relaxed);
                    if (rt_cur > rt_waited) {
                        [q4 waitForEvent:rt_event value:rt_cur];
                        atomic_store_explicit(&rt_event_waited, rt_cur, memory_order_release);
                    }
                }
            } else {
                if (compute_order_event && compute_order_seq > mtl4_last_cseq)
                    [q4 waitForEvent:compute_order_event value:compute_order_seq];
                u64 c_ser = atomic_load_explicit(&last_compute_serial, memory_order_relaxed);
                if (compute_event && c_ser > 0 && compute_event.signaledValue < c_ser)
                    [q4 waitForEvent:compute_event value:c_ser];
                u64 d_max = atomic_load_explicit(&last_direct_serial, memory_order_acquire);
                u64 d_wait = a->wait_other < d_max ? a->wait_other : d_max;
                if (last_upload_serial > d_wait && last_upload_serial > completed_serial())
                    d_wait = last_upload_serial;
                if (d_wait > 0 && event && event.signaledValue < d_wait)
                    [q4 waitForEvent:event value:d_wait];
                if (rt_tlas_event) {
                    u64 tv = atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire);
                    if (tv > 0 && rt_tlas_event.signaledValue < tv)
                        [q4 waitForEvent:rt_tlas_event value:tv];
                }
                if (rt_event) {
                    u64 rt_cur = atomic_load_explicit(&rt_refit_event_val, memory_order_acquire);
                    if (rt_cur > 0 && rt_event.signaledValue < rt_cur)
                        [q4 waitForEvent:rt_event value:rt_cur];
                }
            }
            stream_waited = 1;
        }

        id<MTLSharedEvent> sig_ev = use_compute ? compute_event : event;
        id<MTLSharedEvent> ord_ev = use_compute ? compute_order_event : queue_order_event;
        u64 qseq = ord_ev ? (use_compute ? ++compute_order_seq : ++queue_order_seq) : 0;
        id<MTLResidencySet> ovf_final = detile_overflow;
        double committed = CACurrentMediaTime();
        last_commit_at = committed;

        MTL4CommitOptions *opts4 = [MTL4CommitOptions new];
        [opts4 addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            (void)scratch; (void)tlab; (void)rect_scratch; (void)depth_scratch;
            (void)detile_keep; (void)cb_retain;
            if (ovf_final) [ovf_final endResidency];
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            if (fb.error) {
                if (error_word) atomic_fetch_add(error_word, 1);
                mtl4_check_gpu_revoked(fb.error);
                bump_shared_event(sig_ev, serial);
                if (qseq > 0) {
                    if (!use_compute) order_release(qseq);
                    else bump_shared_event(ord_ev, qseq);
                }
                static _Atomic u64 m4_err_said;
                if (atomic_fetch_add(&m4_err_said, 1) < 12) {
                    say_memory("a Metal 4 GPU error");
                    fprintf(stderr, "macbox_metal: Metal 4 command buffer %llu failed: code %ld, %s\n",
                            serial, (long)fb.error.code, fb.error.localizedDescription.UTF8String ?: "?");
                    log_encoder_infos(fb.error);
                }
            } else if (gpu_word && fb.GPUEndTime > fb.GPUStartTime && (fb.GPUEndTime - fb.GPUStartTime) < 60.0) {
                u64 cb_ns = (u64)((fb.GPUEndTime - fb.GPUStartTime) * 1e9);
                atomic_fetch_add(gpu_word, cb_ns);
                if (st_on) stats_note_gpu_span(fb.GPUStartTime, fb.GPUEndTime);
            }
            mark_serial_done(serial);
            dispatch_semaphore_signal(slot_sem);
        }];

        mtl4_fence_armed[qid] = fence_armed;
        if (qid == 0) mtl4_rfence_armed = rfence_armed;
        mtl4_last_was_render[qid] = last_was_render;
        mtl4_render_bar_pending[qid] = render_bar_pending;
        mtl4_nonrender_pending[qid] = nonrender_pending;

        [q4 commit:&cb4 count:1 options:opts4];
        [q4 signalEvent:sig_ev value:serial];
        if (qseq > 0) {
            if (!use_compute && queue_order_fast) [q4 signalEvent:queue_order_fast value:qseq];
            [q4 signalEvent:ord_ev value:qseq];
            if (use_compute) mtl4_last_cseq = qseq; else mtl4_last_qseq = qseq;
        }
        slot_held = 0;
        sub_cb_committed = 1;
        detile_overflow = nil;
        detile_overflow_requested = 0;

        if (use_compute) {
            atomic_store_explicit(&last_compute_serial, serial, memory_order_release);
        } else {
            atomic_store_explicit(&last_direct_serial, serial, memory_order_release);
            if (a->flags & 2) last_upload_serial = serial;
        }
        if (sub_enter_ns) {
            u64 sub_tot = now_ns() - sub_enter_ns;
            if (sub_tot >= 50000000ull) {
                fprintf(stderr, "macbox_metal: slow_submit_mtl4 serial=%llu total=%.1fms res=%.1fms words=%llu\n",
                        serial, sub_tot * 1e-6, st_rcom_ns * 1e-6, a->words);
            }
        }
        if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
        a->serial = serial;
        a->ok = 1;
        } @catch (NSException *ex) {
            if (detile_overflow_requested) [detile_overflow endResidency];
            fprintf(stderr, "macbox_metal: Metal 4 submit NSException step=%llu word=%llu/%llu kind=%llu len=%llu name=%s reason=%s\n",
                    dbg_step, dbg_at, a->words, dbg_kind, dbg_len,
                    ex.name.UTF8String ?: "?", ex.reason.UTF8String ?: "?");
            fflush(stderr);
            @try { if (ce4) [ce4 endEncoding]; } @catch (id _e) {}
            @try { if (r4) [r4 endEncoding]; } @catch (id _e) {}
            ce4 = nil; r4 = nil;
            if (slot_held) {
                @try { if (cb4) [cb4 endCommandBuffer]; } @catch (id _e) {}
                dispatch_semaphore_signal(slot_sem);
                slot_held = 0;
            }
            if (!sub_cb_committed) {
                mtl4_fence_armed[qid] = saved_fence_armed;
                if (qid == 0) mtl4_rfence_armed = saved_rfence_armed;
                mtl4_last_was_render[qid] = saved_last_was_render;
                mtl4_render_bar_pending[qid] = saved_render_bar;
                mtl4_nonrender_pending[qid] = saved_nonrender;
                atomic_store_explicit(&rt_event_waited, saved_rt_event_waited, memory_order_release);
                for (int di = 0; di < detile_used_n; di++) detile_ring_serial[detile_used_slots[di]] = 0;
                for (int ji = 0; ji < detile_jobs_used_n; ji++) detile_jobs_serial[detile_jobs_used_slots[ji]] = 0;
            }
            if (clamped_at) { free(clamped_at); clamped_at = NULL; }
            if (rect_offs) { free(rect_offs); rect_offs = NULL; }
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            a->bad = dbg_at;
            a->ok = 0;
            a->serial = 0xDEAD000200000000ull | ((dbg_step & 0xffull) << 24) | ((dbg_len & 0xffull) << 16) | (dbg_kind & 0xffffull);
            if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
            return 0;
        }
#undef M4_DBG_MARK
    }
    return 0;
    }
    return 0;
}
#else
static int mtl4_cmd_active(void) { return 0; }
static void mtl4_cmd_teardown(void) {}
static NTSTATUS submit_mtl4(struct submit_args *a) { (void)a; return 0; }
#endif
MTL4_CMD_OBJC
