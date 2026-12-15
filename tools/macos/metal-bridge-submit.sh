#!/bin/sh
# Part 2 of the Metal bridge Objective-C source (submit, wait, heaps, RT, teardown).
# Emitted to stdout for tools/macos/metal-bridge.sh so each script stays well under
# the repository asset-policy 512 KiB text-file limit.
cat <<'OBJC'
static inline void mfx_note_gpu_time(id<MTLCommandBuffer> done, int st_on, id<MTLCounterSampleBuffer> gprof_sb)
{
    if (gpu_word && done.status == MTLCommandBufferStatusCompleted
        && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
        atomic_fetch_add(gpu_word, cb_ns);
        if (gprof_sb) {
            atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
            atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
        }
        if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
    }
}

// Only look through commands that stay in the current render encoder.
static u64 direct_render_end(const u64 *w, u64 words, u64 at)
{
    for (; at < words;) {
        u64 h = w[at], len = (h >> 16) & 0xffff;
        if (!len || len > words - at) break;
        if (h == (K_END_PASS | (1ull << 16))) return at;
        switch (h & 0xffff) {
        case K_RENDER_PIPELINE: case K_RASTER: case K_VIEWPORTS: case K_SCISSORS:
        case K_BLEND_COLOR: case K_STENCIL_REF: case K_ARGS: case K_VERTEX_BUFFERS:
        case K_DRAW: case K_DRAW_INDEXED: case K_DRAW_GEOMETRY: case K_DRAW_MESH:
            at += len;
            break;
        default:
            return words;
        }
    }
    return words;
}

// A whole clear of the exact same sole color attachment kills the first
// store. No intervening commands, partial clears, alias guesses, or changes
// to depth/stencil. A possible separate encoder before that clear is a veto.
static int adjacent_clear_kills_color_store(const u64 *o, const u64 *w, u64 words,
                                           u64 first_body, u64 prepass_limit)
{
    if (!o[0] || o[1] || o[2] > 2 || o[40] || o[44] || o[50] > 1 || o[51] > 1) return 0;
    u64 end = direct_render_end(w, words, first_body);
    if (words - end < 55) return 0;
    u64 next = end + 1;
    if (next >= prepass_limit || w[next] != (K_PASS | (53ull << 16))) return 0;
    const u64 *n = w + next + 1;
    if (n[0] != o[0] || n[1] || n[2] != 1 || n[40] || n[44]
        || memcmp(o + 48, n + 48, 4 * sizeof(u64))) return 0;
    for (int i = 1; i < 8; i++)
        if (o[5 * i] || n[5 * i]) return 0;
    u64 next_body = next + 53;
    u64 next_end = direct_render_end(w, words, next_body);
    if (next_end == words) return 0;
    // Do not reason about an empty clear folded forward into a third pass.
    return next_end != next_body || next_end + 1 == words || (w[next_end + 1] & 0xffff) != K_PASS;
}

// Returns 1 if an in-pass K_BARRIER that orders render work appears before
// K_END_PASS and has non-barrier commands following it inside the same pass.
static int pass_has_inpass_render_split(const u64 *w, u64 words, u64 pos)
{
    while (pos < words) {
        u64 h = w[pos], l = (h >> 16) & 0xffff, k = h & 0xffff;
        if (l == 0 || pos + l > words || k == K_END_PASS || k == K_PASS) return 0;
        if (k == K_BARRIER && (h & K_BARRIER_NO_RENDER) == 0) {
            u64 nxt = pos + l;
            while (nxt < words && (w[nxt] & 0xffff) == K_BARRIER) {
                u64 nl = (w[nxt] >> 16) & 0xffff;
                if (!nl || nxt + nl > words) break;
                nxt += nl;
            }
            if (nxt < words && (w[nxt] & 0xffff) != K_END_PASS && (w[nxt] & 0xffff) != K_PASS)
                return 1;
        }
        pos += l;
    }
    return 0;
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad, flags, drains, drain_empty, drain_ns, wait_other; };
#include "mtl4_cmd.h"
static NTSTATUS submit(void *p)
{
    pcore_promote_thread_once();
    if (mtl4_cmd_active()) return submit_mtl4((struct submit_args *)p);
    struct submit_args *a = p;
    a->drains = 0;
    a->drain_empty = 0;
    a->drain_ns = 0;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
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
        u64 sub_locked_ns = sub_enter_ns ? now_ns() : 0;
        int err_info = error_info_level();
        int use_compute = async_compute_on && compute_queue && compute_event && compute_order_event && compute_fence && ((a->flags & 1) != 0);
        u64 dbg_step = 0, dbg_at = 0, dbg_kind = 0, dbg_len = 0;
        int sub_cb_committed = 0, gprof_handed_off = 0;
        int gprof_slot = -1;
        struct gprof_rec *gprof_recs = NULL;
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        u64 *clamped_at = NULL, *rect_offs = NULL;
        u64 saved_rt_event_waited = atomic_load_explicit(&rt_event_waited, memory_order_relaxed);
        int cb_fence_armed = 0;
        int rfence_armed = 0;
        int render_barrier_pending = 0;
        NSMutableArray *cb_unresident = nil;
        NSMutableArray<id<MTLBuffer>> *detile_keep = nil;
        id<MTLResidencySet> detile_overflow = nil;
        int detile_overflow_requested = 0;
        static u64 rect_ring_serial[16], depth_ring_serial[16];
        static __strong id<MTLBuffer> rect_ring_buf[16], depth_ring_buf[16];
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1, tlab_slot = -1;
        int detile_used_slots[16];
        int detile_used_n = 0;
        int detile_jobs_used_slots[16];
        int detile_jobs_used_n = 0;
        u64 detile_done_serial = 0;
        int detile_done_loaded = 0;
#define DBG_MARK(st, pos, knd, ln) do { \
            dbg_step = (st); dbg_at = (pos); dbg_kind = (knd); dbg_len = (ln); \
            a->bad = (pos); \
            a->serial = 0xBEEF000000000000ull | (((u64)(st) & 0xffull) << 40) | (((u64)(pos) & 0xffffffull) << 16) | ((u64)(knd) & 0xffffull); \
        } while (0)
        @try {
        DBG_MARK(1, 0, 0, 0);
        id<MTLCommandQueue> target_queue = use_compute ? compute_queue : queue;
        id<MTLFence> q_fence = use_compute ? compute_fence : fence;
        id<MTLCommandBuffer> commands = new_command_buffer(
            target_queue, 0,
            err_info ? [NSString stringWithFormat:@"submit#%llu%s", (unsigned long long)(last_serial + 1), use_compute ? ":compute" : ""] : nil);
        if (!use_compute) {
            if (queue_order_event && queue_order_seq > 0) {
                order_wait(commands, queue_order_seq);
            }
            if (a->wait_other > 0 && compute_event) {
                u64 c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                u64 c_wait = a->wait_other < c_max ? a->wait_other : c_max;
                if (c_wait > 0 && compute_event.signaledValue < c_wait) {
                    [commands encodeWaitForEvent:compute_event value:c_wait];
                }
            }
        } else {
            if (compute_order_event && compute_order_seq > 0) {
                compute_order_wait(commands, compute_order_seq);
            } else {
                u64 c_ser = atomic_load_explicit(&last_compute_serial, memory_order_relaxed);
                if (compute_event && c_ser > 0) {
                    [commands encodeWaitForEvent:compute_event value:c_ser];
                }
            }
            u64 d_max = atomic_load_explicit(&last_direct_serial, memory_order_acquire);
            u64 d_wait = a->wait_other < d_max ? a->wait_other : d_max;
            if (last_upload_serial > completed_serial()) {
                if (last_upload_serial > d_wait) d_wait = last_upload_serial;
            }
            if (d_wait > 0 && event && event.signaledValue < d_wait) {
                [commands encodeWaitForEvent:event value:d_wait];
            }
            if (rt_tlas_event) {
                u64 tv = atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire);
                if (tv > 0 && rt_tlas_event.signaledValue < tv) {
                    [commands encodeWaitForEvent:rt_tlas_event value:tv];
                }
            }
        }
        if (rt_event) {
            // Only wait on in-place BLAS refits that mutate an already-referenced
            // BLAS handle. New static BLAS builds and async compaction (`kind == 2/3`)
            // are never read until a TLAS build (`kind == 1`) references them, and
            // `kind == 1` already waits on `rt_event_val` on `queue`.
            u64 rt_cur = atomic_load_explicit(&rt_refit_event_val, memory_order_acquire);
            if (!use_compute) {
                u64 rt_waited = atomic_load_explicit(&rt_event_waited, memory_order_relaxed);
                if (rt_cur > rt_waited) {
                    [commands encodeWaitForEvent:rt_event value:rt_cur];
                    atomic_store_explicit(&rt_event_waited, rt_cur, memory_order_release);
                }
            } else if (rt_cur > 0 && rt_event.signaledValue < rt_cur) {
                [commands encodeWaitForEvent:rt_event value:rt_cur];
            }
        }
        NSMutableArray *cb_retain = nil;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0}, err_cenc_used = 0, render_used_tlab = 0;
        uint8_t cur_rarg_kind[4] = {0, 0, 0, 0};
        u64 cur_rarg_off[4] = {0, 0, 0, 0}, cur_rarg_len[4] = {0, 0, 0, 0};
        const void *cur_rarg_ptr[4] = {NULL, NULL, NULL, NULL};
        int pass_waited_all_render = 1;
        MTLPixelFormat packed_color_target = MTLPixelFormatInvalid;
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        u64 cur_vp_n = 0, cur_vp[48] = {0}, cur_sc_n = 0, cur_sc[32] = {0};
        u64 cur_vb_buf[32] = {0}, cur_vb_off[32] = {0}, cur_vb_str[32] = {0};
        uint8_t cur_vb_set[32] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        // `typed_read_inval_pending` outlives the compute encoder: the fence
        // between encoders orders the work but does not invalidate the texture
        // cache that typed-buffer views read through.
        int compute_dirty = 0, typed_read_inval_pending = 0, buf_wrote_since_tex_bar = 0, render_dirty = 0, rect_expanded_next = 0, in_shadow_sync = 0;
        // Compute encoder dispatch mode (`MACBOX_METAL_SERIAL_COMPUTE`):
        // - default (`0`): full `MTLDispatchTypeConcurrent` (only explicit
        //   D3D12 barriers synchronize dispatches; independent dispatches
        //   overlap on the GPU).
        // - `direct`: `MTLDispatchTypeConcurrent` with an automatic memory
        //   barrier on direct compute (`K_DISPATCH`) pipeline switches.
        // - `pipeline`: `MTLDispatchTypeConcurrent` with an automatic memory
        //   barrier on every compute pipeline switch (direct and indirect).
        // - `1`: strict `MTLDispatchTypeSerial` (drains after every dispatch).
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("MACBOX_METAL_SERIAL_COMPUTE");
            if (!v || !v[0] || strcmp(v, "0") == 0) serial_compute = 0;
            else if (strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "pipeline") == 0) serial_compute = 2;
            else serial_compute = 1;
        }
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        int st_on = stats_enabled();
        u64 st_enc_t0 = st_on ? now_ns() : 0;
        u64 st_cenc = 0, st_renc = 0, st_benc = 0, st_rpipe = 0, st_rmerge = 0, st_cfold = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0, st_igeom = 0, st_imesh = 0, st_fence_runs = 0;
        u64 st_icb_slots = 0, st_icb_batches = 0, st_mesh_calls = 0, st_mesh_single = 0;
        u64 st_bc = 0, st_bc_imp = 0, st_bc_narrow = 0, st_bc_res = 0, st_bc_skip = 0, st_br = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0, st_rcom_ns = 0, st_r_ns = 0, st_rw_ns = 0, st_rr_ns = 0, st_extra_cbs = 0;
        u64 pass_w = 0, pass_h = 0;
        int depth_scratch_dirty = 0, cb_encoded = 0, cb_wrote_buf_since_cut = 0;
        static int res_barrier = -1;
        if (res_barrier < 0) {
            const char *v = getenv("MACBOX_METAL_RES_BARRIER");
            res_barrier = (!v || strcmp(v, "0") != 0);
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
        static int opt_cb_stores = -1;
        if (opt_cb_stores < 0) {
            const char *v = getenv("MACBOX_METAL_OPT_CB_STORES");
            opt_cb_stores = v && strcmp(v, "1") == 0;
        }
        u64 cur_pass_o[52];
        int has_cur_pass = 0, skip_next_pass = 0;
        // Direct dispatch for uncounted single-record indirect compute (`o[5] == 0 && records == 1`):
        // avoids GPU clamp_batch overhead while synchronizing indirect argument buffers across
        // compute writes on Apple Silicon (`=3` default: fence split on dirty+barrier only,
        // `=2` fence split on dirty+barrier/pipe-switch, `=1` no fence split, `=0` off).
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("MACBOX_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 3;
        }
        // MACBOX_METAL_INDIRECT_COMPUTE_CUT=1: commit earlier GPU work before an
        // indirect compute dispatch fetches its arguments (default 0: keep it in
        // the current command buffer).
        static int indirect_compute_cut = -1;
        if (indirect_compute_cut < 0) {
            const char *v = getenv("MACBOX_METAL_INDIRECT_COMPUTE_CUT");
            indirect_compute_cut = v && strcmp(v, "1") == 0;
            if (indirect_compute_cut)
                fprintf(stderr, "macbox_metal: MACBOX_METAL_INDIRECT_COMPUTE_CUT=1: committing command buffers before indirect compute\n");
        }
        int compute_wrote_since_enc = 0;
        int ind_c_saw_barrier = 0;
        // An indirect-argument barrier (no K_BARRIER_NO_IND) since the last
        // MACBOX_METAL_INDIRECT_COMPUTE_CUT commit: only then can earlier work in
        // this command buffer have produced arguments the title wants ordered.
        int ind_cut_barrier = 0;
        u64 gprof_sb_cap = 0;
        id<MTLCounterSampleBuffer> gprof_sb = (st_on >= 2) ? gprof_acquire_sb(&gprof_slot, &gprof_sb_cap) : nil;
        MTLTimestamp gprof_min_ts = 0;
        if (gprof_sb) {
            MTLTimestamp _c = 0;
            [device sampleTimestamps:&_c gpuTimestamp:&gprof_min_ts];
        }
        gprof_recs = gprof_sb ? malloc(GPROF_MAX_RECS * sizeof(struct gprof_rec)) : NULL;
        if (gprof_sb && !gprof_recs) {
            if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        u64 gprof_rc = 0, gprof_nsamp = 0;
        int gprof_cur = -1;
        static Class c_imp_cls = Nil;
        static SEL sel_c_pipe, sel_c_buf, sel_c_boff, sel_c_bytes, sel_c_disp, sel_c_idisp, sel_c_bar, sel_c_rbar;
        static void (*fn_c_pipe)(id, SEL, id<MTLComputePipelineState>) = NULL;
        static void (*fn_c_buf)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger) = NULL;
        static void (*fn_c_boff)(id, SEL, NSUInteger, NSUInteger) = NULL;
        static void (*fn_c_bytes)(id, SEL, const void *, NSUInteger, NSUInteger) = NULL;
        static void (*fn_c_disp)(id, SEL, MTLSize, MTLSize) = NULL;
        static void (*fn_c_idisp)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize) = NULL;
        static void (*fn_c_bar)(id, SEL, MTLBarrierScope) = NULL;
        static void (*fn_c_rbar)(id, SEL, const __unsafe_unretained id<MTLResource> *, NSUInteger) = NULL;
        static Class r_imp_cls = Nil;
        static SEL sel_r_pipe, sel_r_dstate, sel_r_vboff, sel_r_fboff, sel_r_mboff, sel_r_oboff;
        static SEL sel_r_vbuf, sel_r_fbuf, sel_r_mbuf, sel_r_obuf, sel_r_vbufs;
        static SEL sel_r_draw, sel_r_idraw, sel_r_mesh, sel_r_ind_draw, sel_r_ind_idraw, sel_r_ind_mesh;
        static void (*fn_r_pipe)(id, SEL, id<MTLRenderPipelineState>) = NULL;
        static void (*fn_r_dstate)(id, SEL, id<MTLDepthStencilState>) = NULL;
        static void (*fn_r_vboff)(id, SEL, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_fboff)(id, SEL, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_mboff)(id, SEL, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_oboff)(id, SEL, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_vbuf)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_fbuf)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_mbuf)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_obuf)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_vbufs)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_draw)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger) = NULL;
        static void (*fn_r_idraw)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id<MTLBuffer>, NSUInteger, NSUInteger, NSInteger, NSUInteger) = NULL;
        static void (*fn_r_mesh)(id, SEL, MTLSize, MTLSize, MTLSize) = NULL;
        static void (*fn_r_ind_draw)(id, SEL, MTLPrimitiveType, id<MTLBuffer>, NSUInteger) = NULL;
        static void (*fn_r_ind_idraw)(id, SEL, MTLPrimitiveType, MTLIndexType, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, NSUInteger) = NULL;
        static void (*fn_r_ind_mesh)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize, MTLSize) = NULL;
        if (!sel_c_pipe) {
            sel_c_pipe = @selector(setComputePipelineState:);
            sel_c_buf = @selector(setBuffer:offset:atIndex:);
            sel_c_boff = @selector(setBufferOffset:atIndex:);
            sel_c_bytes = @selector(setBytes:length:atIndex:);
            sel_c_disp = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
            sel_c_idisp = @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
            sel_c_bar = @selector(memoryBarrierWithScope:);
            sel_c_rbar = @selector(memoryBarrierWithResources:count:);
            sel_r_pipe = @selector(setRenderPipelineState:);
            sel_r_dstate = @selector(setDepthStencilState:);
            sel_r_vboff = @selector(setVertexBufferOffset:atIndex:);
            sel_r_fboff = @selector(setFragmentBufferOffset:atIndex:);
            sel_r_mboff = @selector(setMeshBufferOffset:atIndex:);
            sel_r_oboff = @selector(setObjectBufferOffset:atIndex:);
            sel_r_vbuf = @selector(setVertexBuffer:offset:atIndex:);
            sel_r_fbuf = @selector(setFragmentBuffer:offset:atIndex:);
            sel_r_mbuf = @selector(setMeshBuffer:offset:atIndex:);
            sel_r_obuf = @selector(setObjectBuffer:offset:atIndex:);
            sel_r_vbufs = @selector(setVertexBuffer:offset:attributeStride:atIndex:);
            sel_r_draw = @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:);
            sel_r_idraw = @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:);
            sel_r_mesh = @selector(drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:);
            sel_r_ind_draw = @selector(drawPrimitives:indirectBuffer:indirectBufferOffset:);
            sel_r_ind_idraw = @selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:);
            sel_r_ind_mesh = @selector(drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:);
        }
#define GPROF_TAG(bit) do { if (gprof_cur >= 0) gprof_recs[gprof_cur].flags |= (uint16_t)(bit); } while (0)
#define GPROF_DISP(n) do { if (gprof_cur >= 0) gprof_recs[gprof_cur].disps += (uint32_t)(n); } while (0)
#define GPROF_CPIPE(h) do { if (gprof_cur >= 0 && (h)) { \
            u64 _cp = gprof_recs[gprof_cur].cpipe; \
            if (_cp == 0) gprof_recs[gprof_cur].cpipe = (h); \
            else if (_cp != (h)) gprof_recs[gprof_cur].cpipe = ~0ull; \
        } } while (0)
#define GPROF_SPLIT_COMPUTE(pipe) do { \
            if (__builtin_expect(st_on >= 3, 0) && compute && gprof_cur >= 0 \
                && ((gprof_recs[gprof_cur].cpipe && gprof_recs[gprof_cur].cpipe != (pipe)) \
                    || (gprof_recs[gprof_cur].flags & 6) != 0)) { \
                END_COMPUTE \
            } else if (__builtin_expect(err_info >= 2, 0) && compute && err_cenc_used && cur_cpipe != (pipe)) { \
                END_COMPUTE \
            } \
        } while (0)
#define ERR_AUX_COMPUTE(tag) do { \
            if (__builtin_expect(err_info > 0, 0)) { \
                if (err_info >= 2 && compute && err_cenc_used) { END_COMPUTE } \
                COMPUTE \
                if (err_info >= 2) compute.label = @(tag); \
                else [compute insertDebugSignpost:@(tag)]; \
                err_cenc_used = 1; \
            } \
        } while (0)
        struct metal_barrier_batch rbar_clean = {0};
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; if (compute) err_cenc_used = 1; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); memset(cur_rarg_kind, 0, sizeof(cur_rarg_kind)); render_used_tlab = 0; cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_vp_n = 0; cur_sc_n = 0; memset(cur_vb_set, 0, sizeof(cur_vb_set)); } while (0)
#define END_COMPUTE if (compute) { [compute updateFence:q_fence]; [compute endEncoding]; compute = nil; rbar_clean.count = 0; compute_dirty = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; cb_fence_armed = 1; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; RESET_COMPUTE_CACHE(); err_cenc_used = 0; }
#define FLUSH_TYPED_READ_INVAL(hdr) do { \
            if (__builtin_expect(typed_read_inval_pending, 0) && compute \
                && (!((hdr) & K_DISPATCH_HAS_WRITE_MASK) || ((hdr) & K_DISPATCH_READ_TYPED))) { \
                fn_c_bar(compute, sel_c_bar, MTLBarrierScopeTextures); \
                st_bc++; st_bc_narrow++; \
                compute_dirty &= ~6; \
                typed_read_inval_pending = 0; \
                buf_wrote_since_tex_bar = 0; \
            } \
        } while (0)
#define END_BLIT if (blit) { [blit updateFence:q_fence]; [blit endEncoding]; blit = nil; depth_scratch_dirty = 0; cb_fence_armed = 1; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; }
#define END_RENDER if (render) { [render updateFence:rfence afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; pass_waited_all_render = 1; has_cur_pass = 0; skip_next_pass = 0; rfence_armed = 1; gprof_cur = -1; RESET_RENDER_CACHE(); }
#define COMPUTE if (!compute) { END_BLIT END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 0, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0, .disps = 0, .cpipe = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1); \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
                gprof_cur = -1; \
            } \
            if (cb_fence_armed) [compute waitForFence:q_fence]; if (!use_compute && rfence_armed) [compute waitForFence:rfence]; st_cenc++; cb_encoded = 1; \
            if (__builtin_expect(err_info > 0, 0)) compute.label = [NSString stringWithFormat:@"compute#%llu", (unsigned long long)st_cenc]; \
            if (__builtin_expect(!fn_c_pipe || object_getClass(compute) != c_imp_cls, 0)) { \
                c_imp_cls = object_getClass(compute); \
                fn_c_pipe = (void (*)(id, SEL, id<MTLComputePipelineState>))[(id)compute methodForSelector:sel_c_pipe]; \
                fn_c_buf = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger))[(id)compute methodForSelector:sel_c_buf]; \
                fn_c_boff = (void (*)(id, SEL, NSUInteger, NSUInteger))[(id)compute methodForSelector:sel_c_boff]; \
                fn_c_bytes = (void (*)(id, SEL, const void *, NSUInteger, NSUInteger))[(id)compute methodForSelector:sel_c_bytes]; \
                fn_c_disp = (void (*)(id, SEL, MTLSize, MTLSize))[(id)compute methodForSelector:sel_c_disp]; \
                fn_c_idisp = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize))[(id)compute methodForSelector:sel_c_idisp]; \
                fn_c_bar = (void (*)(id, SEL, MTLBarrierScope))[(id)compute methodForSelector:sel_c_bar]; \
                fn_c_rbar = (void (*)(id, SEL, const __unsafe_unretained id<MTLResource> *, NSUInteger))[(id)compute methodForSelector:sel_c_rbar]; \
            } }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 2, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0, .disps = 0, .cpipe = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1); \
                blit = [commands blitCommandEncoder]; \
                gprof_cur = -1; \
            } \
            if (cb_fence_armed) [blit waitForFence:q_fence]; if (!use_compute && rfence_armed) [blit waitForFence:rfence]; st_benc++; cb_encoded = 1; \
            if (__builtin_expect(err_info > 0, 0)) blit.label = [NSString stringWithFormat:@"blit#%llu", (unsigned long long)st_benc]; }
#define FLUSH_RESIDENCY() do { commit_residency_added(st_on, &st_rcom, &st_rcom_ns, &st_r_ns, &st_rw_ns, &st_rr_ns); } while (0)
#define FLUSH_PRE_MFX() do { \
            END_COMPUTE END_BLIT END_RENDER \
            FLUSH_RESIDENCY(); \
            if (cb_encoded && !gpu_dead()) { \
                id<MTLCommandBuffer> _pre_cb = commands; \
                id<MTLResidencySet> _detile_overflow = detile_overflow; \
                if (_detile_overflow) { \
                    [_detile_overflow commit]; \
                    [_detile_overflow requestResidency]; \
                    detile_overflow_requested = 1; \
                    [_pre_cb useResidencySet:_detile_overflow]; \
                } \
                u64 _pre_ser = last_serial + 1; \
                id<MTLSharedEvent> _pre_ev = use_compute ? compute_order_event : queue_order_event; \
                u64 _pre_qseq = _pre_ev ? (use_compute ? ++compute_order_seq : ++queue_order_seq) : 0; \
                if (_pre_qseq > 0) { if (!use_compute) order_signal(_pre_cb, _pre_qseq); else compute_order_signal(_pre_cb, _pre_qseq); } \
                double _pre_at = CACurrentMediaTime(), _pre_prev = last_commit_at; \
                last_commit_at = _pre_at; \
                [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                    (void)scratch; \
                    (void)mesh_icb; \
                    (void)tlab; \
                    (void)rect_scratch; \
                    (void)depth_scratch; \
                    (void)detile_keep; \
                    (void)cb_retain; \
                    if (_detile_overflow) [_detile_overflow endResidency]; \
                    if (done.status == MTLCommandBufferStatusError) { \
                        if (error_word) atomic_fetch_add(error_word, 1); \
                        report_error(done, _pre_ser); \
                        if (_pre_qseq > 0) { if (!use_compute) order_release(_pre_qseq); else compute_order_release(_pre_qseq); } \
                    } \
                    if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                        && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) { \
                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9); \
                        atomic_fetch_add(gpu_word, cb_ns); \
                        if (gprof_sb) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns); \
                        if (st_on) note_gpu_gap(done, "serial", _pre_ser, _pre_at, _pre_prev); \
                    } \
                }]; \
                attach_residency(_pre_cb); \
                [_pre_cb commit]; \
                detile_overflow = nil; \
                detile_overflow_requested = 0; \
                sub_cb_committed = 1; \
                st_extra_cbs++; \
            } \
            commands = nil; \
            cb_encoded = 0; \
            cb_wrote_buf_since_cut = 0; \
            cb_fence_armed = 0; \
            rfence_armed = 0; \
            render_barrier_pending = 0; \
        } while (0)
#define WAIT_FOR_MFX_DEPS(cb) do { \
            if (!use_compute && queue_order_event && queue_order_seq > 0) { \
                order_wait((cb), queue_order_seq); \
            } \
            if (!use_compute && a->wait_other > 0 && compute_event) { \
                u64 _c_max = atomic_load_explicit(&last_compute_serial, memory_order_acquire); \
                u64 _c_wait = a->wait_other < _c_max ? a->wait_other : _c_max; \
                if (_c_wait > 0 && compute_event.signaledValue < _c_wait) { \
                    [(cb) encodeWaitForEvent:compute_event value:_c_wait]; \
                } \
            } \
            if (use_compute) { \
                if (compute_order_event && compute_order_seq > 0) { \
                    compute_order_wait((cb), compute_order_seq); \
                } else { \
                    u64 _c_ser = atomic_load_explicit(&last_compute_serial, memory_order_acquire); \
                    if (compute_event && _c_ser > 0) { \
                        [(cb) encodeWaitForEvent:compute_event value:_c_ser]; \
                    } \
                } \
            } \
        } while (0)
#define START_POST_MFX_CB() do { \
            commands = new_command_buffer(target_queue, 0, err_info ? [NSString stringWithFormat:@"submit#%llu:post-mfx", (unsigned long long)(last_serial + 1)] : nil); \
            WAIT_FOR_MFX_DEPS(commands); \
            cb_encoded = 0; \
            cb_wrote_buf_since_cut = 0; \
            cb_fence_armed = 0; \
            rfence_armed = 0; \
            render_barrier_pending = 0; \
        } while (0)
#define FG_SNAP_RUN(req_) do { \
            struct fg_snap_plan _fgp; \
            if (!cb_retain) cb_retain = [NSMutableArray new]; \
            if (fg_snap_prepare(&(req_), cb_retain, &_fgp)) { \
                ERR_AUX_COMPUTE("aux:fg-snap"); \
                COMPUTE \
                if (compute_dirty) { \
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures]; \
                    typed_read_inval_pending = 0; \
                    buf_wrote_since_tex_bar = 0; \
                } \
                fg_snap_encode(compute, &(req_), &_fgp); \
                RESET_COMPUTE_CACHE(); \
                GPROF_TAG(3); \
            } \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 ec_t0 = (st_on >= 2) ? mach_absolute_time() : 0;
        u64 ec_pre = 0, ec_pass = 0, ec_comp = 0, ec_bar = 0, ec_draw = 0, ec_args = 0, ec_other = 0;
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 direct_bytes = 0, mesh_capacity = 0, mesh_next = 0;
        id<MTLComputePipelineState> mesh_pack = use_compute ? nil : mesh_icb_pipeline();
        int clamp_compute = 0, has_mesh_jobs = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        u64 sync_depth_run_bytes = 0, sync_depth_run_count = 0;
        DBG_MARK(2, 0, 0, 0);
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            DBG_MARK(2, i, k, l);
            if (l == 0 || i + l > a->words) break;
            int is_write_sdepth = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                u64 arg_b = (w[i + 3] + 15) & ~15ull;
                tlab_bytes += mesh_pack ? (arg_b * 2) : arg_b;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = clamp_record_bytes(w[i + 1]);
                u64 need = ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (direct_dispatch(w + i + 1, direct_ind_c)) direct_bytes += need;
                else {
                    scratch_bytes += need;
                    if (mesh_pack) scratch_bytes += sizeof(struct mesh_icb_bind);
                    if (w[i + 1] == 2) clamp_compute = 1;
                    if (w[i + 1] == 3) has_mesh_jobs = 1;
                    if (mesh_pack && mesh_icb_job(w + i + 1)) {
                        mesh_capacity += w[i + 5];
                        scratch_bytes += 16; // GPU-written execution range
                    }
                }
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 rect_records = (w[i + 5] >> 32) ? (w[i + 5] >> 32) : 1;
                u64 out_b = rect_records * (w[i + 5] & 0xffffffffu) * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    is_write_sdepth = 1;
                    if (sync_depth_run_count >= 64) {
                        sync_depth_run_bytes = 0;
                        sync_depth_run_count = 0;
                    }
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    sync_depth_run_bytes += sb;
                    sync_depth_run_count++;
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                }
            }
            if (!is_write_sdepth) {
                sync_depth_run_bytes = 0;
                sync_depth_run_count = 0;
            }
            i += l;
        }
        DBG_MARK(4, 0, 0, 0);
        id<MTLBuffer> scratch = nil;
        u64 scratch_used = 16, indirect_seen = 0;
        // A counted compute job can pre-clamp later uncounted jobs in
        // its batch. Reserve their space only if that scan can run.
        if (clamp_compute) scratch_bytes += direct_bytes;
        int need_clamp = scratch_bytes > 16;
        u64 done_serial = 0;
        if (need_clamp || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes) {
            u64 c_last = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
            u64 cur_done = completed_serial();
            u64 ev_val = event.signaledValue;
            done_serial = (c_last > 0) ? cur_done : (cur_done > ev_val ? cur_done : ev_val);
        }
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_private_scratch(rect_ring_buf, rect_ring_serial, 16, rect_scratch_bytes, done_serial, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_private_scratch(depth_ring_buf, depth_ring_serial, 16, sync_depth_max_bytes, done_serial, &depth_slot)
            : nil;
        rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        static int mesh_probe = -1;
        if (mesh_probe < 0) {
            const char *v = getenv("MACBOX_METAL_MESH_ACTIVITY");
            mesh_probe = v && atoi(v) > 0;
        }
        NSMutableData *mesh_samples = mesh_probe && has_mesh_jobs ? [NSMutableData data] : nil;
        if (need_clamp) {
            if (!mesh_samples) scratch_slot = scratch_best_fit(scratch_buf, scratch_serial, 32, scratch_bytes, done_serial);
            if (scratch_slot >= 0) scratch = scratch_buf[scratch_slot];
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch && !mesh_samples) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            clamped_at = calloc(indirect, sizeof(u64));
        }
        id<MTLIndirectCommandBuffer> mesh_icb = scratch && clamped_at && scratch_bytes <= UINT32_MAX
            ? mesh_icb_for_slot(scratch_slot, mesh_capacity) : nil;
        u64 mesh_min_batch = mesh_icb ? mesh_icb_min_batch() : 0;
        if (mesh_icb) {
            MTLResourceID rid = mesh_icb.gpuResourceID;
            memcpy((uint8_t *)scratch.contents + 8, &rid, sizeof(rid));
        }
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0, tlab_gpu = 0;
        if (tlab_bytes) {
            tlab_slot = scratch_best_fit(tlab_buf, tlab_serial, 32, tlab_bytes, done_serial);
            if (tlab_slot >= 0) tlab = tlab_buf[tlab_slot];
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
                tlab_gpu = tlab.gpuAddress;
            }
        }
        struct mesh_run_restore { u64 m0_h, m1_h, m2_off, f0_h, f1_h, f2_off; uint8_t m2_set, f2_set; };
        u64 *mesh_run_len = NULL, *mesh_run_end = NULL, *mesh_run_k_end = NULL;
        struct mesh_run_restore *mesh_run_final = NULL;
        if (mesh_icb && (!tlab || !tlab_ptr)) mesh_icb = nil;
        if (mesh_icb && indirect) {
            mesh_run_len = calloc(indirect, sizeof(u64));
            mesh_run_end = calloc(indirect, sizeof(u64));
            mesh_run_k_end = calloc(indirect, sizeof(u64));
            mesh_run_final = calloc(indirect, sizeof(struct mesh_run_restore));
            if (!mesh_run_len || !mesh_run_end || !mesh_run_k_end || !mesh_run_final) mesh_icb = nil;
        }
        u64 at = 0, render_scan_end = 0;
        int ok = 1;
        u64 ec_prev = (st_on >= 2) ? mach_absolute_time() : 0;
        if (st_on >= 2) ec_pre = ec_prev - ec_t0;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            DBG_MARK(5, at, kind, len);
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            // Any non-barrier command may access resources or change encoders.
            // In particular, preserve write-after-read ordering across dispatches.
            if (kind != K_BARRIER) rbar_clean.count = 0;
            if (kind != K_SHADOW_SYNC) in_shadow_sync = 0;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    // Encoder fences alone can leave a stale GPU-generated work count:
                    // commit the producer on this queue before encoding the indirect fetch.
                    // Only after an indirect-argument barrier: a run of indirect
                    // dispatches behind one barrier commits once, not once each.
                    if (indirect_compute_cut && ind_cut_barrier && cb_wrote_buf_since_cut && cb_encoded && o[1]) {
                        ind_cut_barrier = 0;
                        FLUSH_PRE_MFX();
                        commands = new_command_buffer(
                            target_queue, 0,
                            err_info ? [NSString stringWithFormat:@"submit#%llu%s:indirect", (unsigned long long)(last_serial + 1), use_compute ? ":compute" : ""] : nil);
                        if (!use_compute) {
                            if (queue_order_event && queue_order_seq > 0) {
                                order_wait(commands, queue_order_seq);
                            }
                        } else if (compute_order_event && compute_order_seq > 0) {
                            compute_order_wait(commands, compute_order_seq);
                        }
                        cb_encoded = 0;
                        cb_wrote_buf_since_cut = 0;
                        cb_fence_armed = 0;
                        rfence_armed = 0;
                        render_barrier_pending = 0;
                    }
                    COMPUTE
                    if (direct_dispatch(o, direct_ind_c)) {
                        if (compute_wrote_since_enc
                            && ((direct_ind_c == 2 && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8])))
                                || (direct_ind_c == 3 && ind_c_saw_barrier))) {
                            END_COMPUTE
                            COMPUTE
                        } else if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                            fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
                            st_bc_imp++;
                            compute_dirty = 0;
                            typed_read_inval_pending = 0;
                            buf_wrote_since_tex_bar = 0;
                        }
                        GPROF_SPLIT_COMPUTE(o[8]);
                        COMPUTE
                        FLUSH_TYPED_READ_INVAL(header);
                        st_icu1++;
                        if (cur_cpipe != o[8]) {
                            fn_c_pipe(compute, sel_c_pipe, OBJ(o[8]));
                            cur_cpipe = o[8];
                            if (__builtin_expect(err_info > 0, 0)) {
                                NSString *cl = cpipe_debug_label(o[8], "ind1");
                                if (err_info >= 2) compute.label = cl;
                                else [compute insertDebugSignpost:cl];
                            }
                        }
                        err_cenc_used = 1;
                        if (o[9] && cur_ch0 != o[9]) { fn_c_buf(compute, sel_c_buf, OBJ(o[9]), 0, 0); cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { fn_c_buf(compute, sel_c_buf, OBJ(o[10]), 0, 1); cur_ch1 = o[10]; }
                        if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                            u64 toff = tlab_used;
                            memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                            tlab_used += (o[12] + 15) & ~15ull;
                            if (!cur_ctlab) { fn_c_buf(compute, sel_c_buf, tlab, (NSUInteger)toff, 2); cur_ctlab = 1; }
                            else fn_c_boff(compute, sel_c_boff, (NSUInteger)toff, 2);
                        } else if (o[12]) {
                            fn_c_bytes(compute, sel_c_bytes, (const void *)(uintptr_t)o[11], (NSUInteger)o[12], 2);
                            cur_ctlab = 0;
                        }
                        fn_c_idisp(compute, sel_c_idisp, OBJ(o[1]), (NSUInteger)o[2], MTLSizeMake(o[13], o[14], o[15]));
                        GPROF_TAG(1);
                        GPROF_CPIPE(o[8]);
                        GPROF_DISP(1);
                        st_icc += 1;
                        if (header & K_DISPATCH_HAS_WRITE_MASK) {
                            int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                                      | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0)
                                      | ((header & K_DISPATCH_WRITE_TYPED) ? 5 : 0);
                            compute_dirty |= wmask;
                            if (wmask & 1) { buf_wrote_since_tex_bar = 1; cb_wrote_buf_since_cut = 1; }
                            if (wmask) compute_wrote_since_enc = 1;
                        } else {
                            compute_dirty = 7;
                            buf_wrote_since_tex_bar = 1;
                            cb_wrote_buf_since_cut = 1;
                            compute_wrote_since_enc = 1;
                        }
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch indirect dispatches only until a command can write
                        // a later argument or count buffer. A buffer-writing
                        // indirect dispatch can still have its own records clamped.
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
                                // Cannot modify indirect argument buffers: safe to look past.
                            } else {
                                break;
                            }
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
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            .min_vertices = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                    if (dispatch_may_write_buffers(sh)) break;
                                } else if ((skind == K_DISPATCH && sl == 12 && !dispatch_may_write_buffers(sh))
                                           || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                           || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                    // Cannot modify indirect argument buffers: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            ERR_AUX_COMPUTE("aux:clamp-c");
                            if (compute_dirty & 4) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                                typed_read_inval_pending = 0;
                                buf_wrote_since_tex_bar = 0;
                            } else if (compute_dirty & 1) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                compute_dirty &= ~1;
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            GPROF_TAG(2);
                            st_icb++;
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            END_COMPUTE
                            COMPUTE
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    GPROF_SPLIT_COMPUTE(o[8]);
                    COMPUTE
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
                        st_bc_imp++;
                        compute_dirty = 0;
                        typed_read_inval_pending = 0;
                        buf_wrote_since_tex_bar = 0;
                    }
                    FLUSH_TYPED_READ_INVAL(header);
                    if (o[5] == 0 && records == 1) st_icu1++;
                    if (cur_cpipe != o[8]) {
                        fn_c_pipe(compute, sel_c_pipe, OBJ(o[8]));
                        cur_cpipe = o[8];
                        if (__builtin_expect(err_info > 0, 0)) {
                            NSString *cl = cpipe_debug_label(o[8], "ind");
                            if (err_info >= 2) compute.label = cl;
                            else [compute insertDebugSignpost:cl];
                        }
                    }
                    err_cenc_used = 1;
                    if (o[9] && cur_ch0 != o[9]) { fn_c_buf(compute, sel_c_buf, OBJ(o[9]), 0, 0); cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { fn_c_buf(compute, sel_c_buf, OBJ(o[10]), 0, 1); cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { fn_c_buf(compute, sel_c_buf, tlab, (NSUInteger)toff, 2); cur_ctlab = 1; }
                        else fn_c_boff(compute, sel_c_boff, (NSUInteger)toff, 2);
                    } else if (o[12]) {
                        fn_c_bytes(compute, sel_c_bytes, (const void *)(uintptr_t)o[11], (NSUInteger)o[12], 2);
                        cur_ctlab = 0;
                    }
                    MTLSize tg = MTLSizeMake(o[13], o[14], o[15]);
                    for (u64 r = 0; r < records; r++)
                        fn_c_idisp(compute, sel_c_idisp, scratch, (NSUInteger)(off + clamp_record_bytes(2) * r), tg);
                    GPROF_TAG(1);
                    GPROF_CPIPE(o[8]);
                    GPROF_DISP(records);
                    st_icc += records;
                    if (header & K_DISPATCH_HAS_WRITE_MASK) {
                        int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                                  | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0)
                                  | ((header & K_DISPATCH_WRITE_TYPED) ? 5 : 0);
                        compute_dirty |= wmask;
                        if (wmask & 1) { buf_wrote_since_tex_bar = 1; cb_wrote_buf_since_cut = 1; }
                        if (wmask) compute_wrote_since_enc = 1;
                    } else {
                        compute_dirty = 7;
                        buf_wrote_since_tex_bar = 1;
                        cb_wrote_buf_since_cut = 1;
                        compute_wrote_since_enc = 1;
                    }
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                render_dirty = 1;
                GPROF_TAG(RPROF_INDIRECT);
                st_irc += records;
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
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    // Every record in the batch uses the same scratch buffer.
                    // Bind both stages once, then advance only their offsets.
                    st_igeom += records;
                    MTLSize obj = MTLSizeMake(vertices, 1, 1), mesh = MTLSizeMake(prims, 1, 1);
                    fn_r_obuf(render, sel_r_obuf, scratch, off, 4);
                    fn_r_mbuf(render, sel_r_mbuf, scratch, off, 4);
                    fn_r_ind_mesh(render, sel_r_ind_mesh, scratch, off + 20, obj, mesh);
                    for (u64 r = 1; r < records; r++) {
                        u64 rec = off + 32 * r;
                        fn_r_oboff(render, sel_r_oboff, rec, 4);
                        fn_r_mboff(render, sel_r_mboff, rec, 4);
                        fn_r_ind_mesh(render, sel_r_ind_mesh, scratch, rec + 20, obj, mesh);
                    }
                    break;
                }
                if (o[0] == 0 || (o[0] == 1 && rect_expanded_next)) {
                    MTLPrimitiveType prim = (MTLPrimitiveType)o[8];
                    for (u64 r = 0; r < records; r++)
                        fn_r_ind_draw(render, sel_r_ind_draw, prim, scratch, (NSUInteger)(off + 20 * r));
                } else if (o[0] == 1) {
                    MTLPrimitiveType prim = (MTLPrimitiveType)o[8];
                    MTLIndexType itype = o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
                    __unsafe_unretained id<MTLBuffer> ibuf = OBJ(o[10]);
                    NSUInteger ioff = (NSUInteger)o[11];
                    for (u64 r = 0; r < records; r++)
                        fn_r_ind_idraw(render, sel_r_ind_idraw, prim, itype, ibuf, ioff, scratch, (NSUInteger)(off + 20 * r));
                } else {
                    if (mesh_icb && mesh_run_len && records == 1 && mesh_run_len[k] >= mesh_min_batch) {
                        u64 run_len = mesh_run_len[k];
                        u64 index = *(const u64 *)((const uint8_t *)scratch.contents + off - 16);
                        if (!render_used_tlab && tlab) {
                            [render useResource:tlab usage:MTLResourceUsageRead stages:MTLRenderStageMesh | MTLRenderStageFragment];
                            render_used_tlab = 1;
                        }
                        [render executeCommandsInBuffer:mesh_icb withRange:NSMakeRange(index, run_len)];
                        // executeCommandsInBuffer with inheritBuffers=NO leaves stage
                        // buffer bindings undefined; restore the final draw's state.
                        struct mesh_run_restore fin = mesh_run_final[k];
                        if (fin.m0_h) { fn_r_mbuf(render, sel_r_mbuf, OBJ(fin.m0_h), 0, 0); cur_rh[2][0] = fin.m0_h; } else cur_rh[2][0] = 0;
                        if (fin.m1_h) { fn_r_mbuf(render, sel_r_mbuf, OBJ(fin.m1_h), 0, 1); cur_rh[2][1] = fin.m1_h; } else cur_rh[2][1] = 0;
                        if (fin.m2_set) { fn_r_mbuf(render, sel_r_mbuf, tlab, (NSUInteger)fin.m2_off, 2); cur_rtlab[2] = 1; cur_rarg_kind[2] = 1; cur_rarg_off[2] = fin.m2_off; } else { cur_rtlab[2] = 0; cur_rarg_kind[2] = 0; }
                        if (fin.f0_h) { fn_r_fbuf(render, sel_r_fbuf, OBJ(fin.f0_h), 0, 0); cur_rh[1][0] = fin.f0_h; } else cur_rh[1][0] = 0;
                        if (fin.f1_h) { fn_r_fbuf(render, sel_r_fbuf, OBJ(fin.f1_h), 0, 1); cur_rh[1][1] = fin.f1_h; } else cur_rh[1][1] = 0;
                        if (fin.f2_set) { fn_r_fbuf(render, sel_r_fbuf, tlab, (NSUInteger)fin.f2_off, 2); cur_rtlab[1] = 1; cur_rarg_kind[1] = 1; cur_rarg_off[1] = fin.f2_off; } else { cur_rtlab[1] = 0; cur_rarg_kind[1] = 0; }
                        static dispatch_once_t noted_icb;
                        dispatch_once(&noted_icb, ^{ fprintf(stderr, "macbox_metal: executing compacted mesh commands\n"); });
                        st_imesh += run_len;
                        st_mesh_calls += run_len;
                        st_mesh_single += run_len;
                        st_icb_slots += run_len;
                        st_icb_batches++;
                        indirect_seen = mesh_run_k_end[k];
                        at = mesh_run_end[k] - len;
                        rect_expanded_next = 0;
                        break;
                    }
                    st_imesh += records;
                    st_mesh_calls++;
                    st_mesh_single += records == 1;
                    if (mesh_icb && records > 1 && mesh_icb_job(o) && cur_rpipe &&
                        [(id<MTLRenderPipelineState>)OBJ(cur_rpipe) supportIndirectCommandBuffers]) {
                        if (!render_used_tlab && tlab) {
                            [render useResource:tlab usage:MTLResourceUsageRead stages:MTLRenderStageMesh | MTLRenderStageFragment];
                            render_used_tlab = 1;
                        }
                        [render executeCommandsInBuffer:mesh_icb indirectBuffer:scratch indirectBufferOffset:off - 16];
                        struct mesh_run_restore fin = mesh_run_final[k];
                        if (fin.m0_h) { fn_r_mbuf(render, sel_r_mbuf, OBJ(fin.m0_h), 0, 0); cur_rh[2][0] = fin.m0_h; } else cur_rh[2][0] = 0;
                        if (fin.m1_h) { fn_r_mbuf(render, sel_r_mbuf, OBJ(fin.m1_h), 0, 1); cur_rh[2][1] = fin.m1_h; } else cur_rh[2][1] = 0;
                        if (fin.m2_set) { fn_r_mbuf(render, sel_r_mbuf, tlab, (NSUInteger)fin.m2_off, 2); cur_rtlab[2] = 1; cur_rarg_kind[2] = 1; cur_rarg_off[2] = fin.m2_off; } else { cur_rtlab[2] = 0; cur_rarg_kind[2] = 0; }
                        if (fin.f0_h) { fn_r_fbuf(render, sel_r_fbuf, OBJ(fin.f0_h), 0, 0); cur_rh[1][0] = fin.f0_h; } else cur_rh[1][0] = 0;
                        if (fin.f1_h) { fn_r_fbuf(render, sel_r_fbuf, OBJ(fin.f1_h), 0, 1); cur_rh[1][1] = fin.f1_h; } else cur_rh[1][1] = 0;
                        if (fin.f2_set) { fn_r_fbuf(render, sel_r_fbuf, tlab, (NSUInteger)fin.f2_off, 2); cur_rtlab[1] = 1; cur_rarg_kind[1] = 1; cur_rarg_off[1] = fin.f2_off; } else { cur_rtlab[1] = 0; cur_rarg_kind[1] = 0; }
                        static dispatch_once_t noted_icb_multi;
                        dispatch_once(&noted_icb_multi, ^{ fprintf(stderr, "macbox_metal: executing compacted mesh commands\n"); });
                        st_icb_slots += records;
                        st_icb_batches++;
                        rect_expanded_next = 0;
                        break;
                    }
                    MTLSize obj_tg = MTLSizeMake(1, 1, 1);
                    MTLSize mesh_tg = MTLSizeMake(o[8], o[9], o[10]);
                    for (u64 r = 0; r < records; r++)
                        fn_r_ind_mesh(render, sel_r_ind_mesh, scratch, (NSUInteger)(off + clamp_record_bytes(3) * r), obj_tg, mesh_tg);
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                GPROF_SPLIT_COMPUTE(o[0]);
                COMPUTE
                if (compute_dirty && (serial_compute == 2 || serial_compute == 3) && cur_cpipe && cur_cpipe != o[0]) {
                    if (serial_compute == 3 && (header & K_DISPATCH_NO_IMP_BARRIER)) {
                        st_bc_skip++;
                    } else {
                        MTLBarrierScope iscope = 0;
                        int reads_typed = !(header & K_DISPATCH_HAS_WRITE_MASK) || (header & K_DISPATCH_READ_TYPED);
                        if (compute_dirty & 5) iscope |= MTLBarrierScopeBuffers;
                        if ((compute_dirty & 6) || (reads_typed && (typed_read_inval_pending || (compute_dirty & 1)))) {
                            iscope |= MTLBarrierScopeTextures;
                        }
                        if (iscope != (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)) st_bc_narrow++;
                        fn_c_bar(compute, sel_c_bar, iscope);
                        st_bc_imp++;
                        compute_dirty = 0;
                        if (iscope & MTLBarrierScopeTextures) {
                            typed_read_inval_pending = 0;
                            buf_wrote_since_tex_bar = 0;
                        }
                    }
                }
                FLUSH_TYPED_READ_INVAL(header);
                if (cur_cpipe != o[0]) {
                    fn_c_pipe(compute, sel_c_pipe, OBJ(o[0]));
                    cur_cpipe = o[0];
                    if (__builtin_expect(err_info > 0, 0)) {
                        NSString *cl = cpipe_debug_label(o[0], "disp");
                        if (err_info >= 2) compute.label = cl;
                        else [compute insertDebugSignpost:cl];
                    }
                }
                err_cenc_used = 1;
                if (o[1] && cur_ch0 != o[1]) { fn_c_buf(compute, sel_c_buf, OBJ(o[1]), 0, 0); cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { fn_c_buf(compute, sel_c_buf, OBJ(o[2]), 0, 1); cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { fn_c_buf(compute, sel_c_buf, tlab, (NSUInteger)toff, 2); cur_ctlab = 1; }
                    else fn_c_boff(compute, sel_c_boff, (NSUInteger)toff, 2);
                } else if (o[4]) {
                    fn_c_bytes(compute, sel_c_bytes, (const void *)(uintptr_t)o[3], (NSUInteger)o[4], 2);
                    cur_ctlab = 0;
                }
                fn_c_disp(compute, sel_c_disp, MTLSizeMake(o[5], o[6], o[7]), MTLSizeMake(o[8], o[9], o[10]));
                GPROF_TAG(1);
                GPROF_CPIPE(o[0]);
                GPROF_DISP(1);
                st_disp++;
                if (header & K_DISPATCH_HAS_WRITE_MASK) {
                    int wmask = ((header & K_DISPATCH_WRITE_BUF) ? 1 : 0)
                              | ((header & K_DISPATCH_WRITE_TEX) ? 2 : 0)
                              | ((header & K_DISPATCH_WRITE_TYPED) ? 5 : 0);
                    compute_dirty |= wmask;
                    if (wmask & 1) { buf_wrote_since_tex_bar = 1; cb_wrote_buf_since_cut = 1; }
                    if (wmask) compute_wrote_since_enc = 1;
                } else {
                    compute_dirty = 7;
                    buf_wrote_since_tex_bar = 1;
                    cb_wrote_buf_since_cut = 1;
                    compute_wrote_since_enc = 1;
                }
                break;
            case K_BARRIER: {
                if (!(header & K_BARRIER_NO_IND) && cb_wrote_buf_since_cut) ind_cut_barrier = 1;
                if (compute && compute_dirty) {
                    u64 covered = compute_fence_run(w + at, a->words - at, direct_ind_c,
                        compute_wrote_since_enc, ind_c_saw_barrier, clamped_at || rect_offs);
                    if (covered) {
                        // Propagate ind_cut_barrier if any consumed barrier in the run
                        // lacks K_BARRIER_NO_IND (the leading barrier may be texture-only).
                        if (cb_wrote_buf_since_cut && !ind_cut_barrier) {
                            for (u64 bi = 0; bi < covered;) {
                                u64 bh = w[at + bi], bl = (bh >> 16) & 0xffff;
                                if (!bl) break;
                                if (!(bh & K_BARRIER_NO_IND)) {
                                    ind_cut_barrier = 1;
                                    break;
                                }
                                bi += bl;
                            }
                        }
                        // Perform the existing encoder transition here. COMPUTE
                        // and BLIT wait on this fence before issuing any work.
                        END_COMPUTE
                        len = covered;
                        st_fence_runs++;
                        break;
                    }
                }
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`), skip non-compute
                // transitions inside compute encoders, and prefer per-resource
                // `memoryBarrierWithResources:count:` when concrete handles are
                // supplied so unrelated concurrent waves keep overlapping.
                u64 n_res = (res_barrier && len > 1 && len <= 9) ? (len - 1) : 0;
                __unsafe_unretained id<MTLResource> bres[8];
                if (n_res) {
                    for (u64 ri = 0; ri < n_res; ri++) {
                        __unsafe_unretained id obj = OBJ(o[ri]);
                        if (!obj) { n_res = 0; break; }
                        bres[ri] = obj;
                    }
                }
                if (compute && (compute_dirty || (header & K_BARRIER_TYPED_TEX))) {
                    int rbar_scope = 0;
                    if (header & K_BARRIER_NO_COMPUTE) {
                        st_bc_skip++;
                    } else if (header & K_BARRIER_SCOPE_TEX_ONLY) {
                        if (compute_dirty & 6) {
                            if (n_res && !(compute_dirty & 4)) {
                                rbar_scope = 2;
                            } else {
                                fn_c_bar(compute, sel_c_bar, MTLBarrierScopeTextures);
                                st_bc++;
                                st_bc_narrow++;
                                compute_dirty &= ~6;
                                typed_read_inval_pending = 0;
                                buf_wrote_since_tex_bar = 0;
                            }
                        } else {
                            st_bc_skip++;
                        }
                    } else if (header & K_BARRIER_SCOPE_BUF_ONLY) {
                        if (n_res && (header & K_BARRIER_TYPED_TEX)) {
                            // Planner explicitly resolved both the backing MTLBuffer(s) and all
                            // live overlapping MTLTextureTypeTextureBuffer views into `bres`.
                            rbar_scope = (compute_dirty & 4) ? 3 : 1;
                            compute_dirty &= ~4;
                        } else if (compute_dirty & 4) {
                            // A prior typed-buffer UAV wrote via the texture cache: flush both
                            // caches unconditionally even if `K_BARRIER_TYPED_TEX` was missed at
                            // command-list recording time before `sync_heaps()` materialized the view.
                            fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
                            st_bc++;
                            compute_dirty = 0;
                            typed_read_inval_pending = 0;
                            buf_wrote_since_tex_bar = 0;
                        } else if (compute_dirty & 1) {
                            if (n_res && !(header & K_BARRIER_TYPED_TEX)) {
                                rbar_scope = 1;
                            } else {
                                fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                                st_bc++;
                                st_bc_narrow++;
                                compute_dirty &= ~1;
                            }
                            if (header & K_BARRIER_TYPED_TEX) {
                                // Defer texture-cache invalidation until a typed-buffer reader runs.
                                typed_read_inval_pending = 1;
                            }
                        } else {
                            if ((header & K_BARRIER_TYPED_TEX) && buf_wrote_since_tex_bar) {
                                typed_read_inval_pending = 1;
                            }
                            st_bc_skip++;
                        }
                    } else {
                        MTLBarrierScope scope = 0;
                        if (compute_dirty & 5) scope |= MTLBarrierScopeBuffers;
                        if (compute_dirty & 6) scope |= MTLBarrierScopeTextures;
                        if (scope == 0) {
                            st_bc_skip++;
                        } else if (n_res && (!(compute_dirty & 4) || (header & K_BARRIER_TYPED_TEX))) {
                            // Preserve per-resource narrowing even while `typed_read_inval_pending`
                            // is armed; `FLUSH_TYPED_READ_INVAL` still fires before typed readers.
                            rbar_scope = ((scope & MTLBarrierScopeBuffers) ? 1 : 0)
                                | ((scope & MTLBarrierScopeTextures) ? 2 : 0);
                            if (header & K_BARRIER_TYPED_TEX) compute_dirty &= ~4;
                        } else {
                            if (scope != (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)) st_bc_narrow++;
                            fn_c_bar(compute, sel_c_bar, scope);
                            st_bc++;
                            if (scope & MTLBarrierScopeBuffers) compute_dirty &= ~1;
                            if (scope & MTLBarrierScopeTextures) {
                                compute_dirty &= ~6;
                                typed_read_inval_pending = 0;
                                buf_wrote_since_tex_bar = 0;
                            } else if (scope & MTLBarrierScopeBuffers) {
                                // Global barrier narrowed to Buffers: defer texture-cache invalidation
                                // in case a later typed-buffer reader aliases a written buffer.
                                typed_read_inval_pending = 1;
                            }
                        }
                    }
                    if (rbar_scope) {
                        struct metal_barrier_batch batch = {0};
                        for (u64 ri = 0; ri < n_res; ri++)
                            metal_barrier_add(&batch, (uintptr_t)(__bridge void *)bres[ri]);
                        int batch_scope = rbar_scope;
                        int subsumed = 0;
                        // Only batch within an uninterrupted barrier run. Render, blit,
                        // and `K_BARRIER_TYPED_TEX` barriers have side effects outside this path.
                        if (!render && !blit) {
                            while (at + len < a->words) {
                                u64 nh = w[at + len], nl = (nh >> 16) & 0xffff;
                                if ((nh & 0xffff) != K_BARRIER || !nl ||
                                    nl > 9 || nl > a->words - (at + len)) break;
                                if (nh & K_BARRIER_TYPED_TEX) break;
                                if (!(nh & K_BARRIER_NO_COMPUTE)) {
                                    int nwanted = (nh & K_BARRIER_SCOPE_TEX_ONLY) ? 2
                                        : ((nh & K_BARRIER_SCOPE_BUF_ONLY) ? 1 : 3);
                                    int neff = (nwanted == 2)
                                        ? ((compute_dirty & 6) ? 2 : 0)
                                        : ((nwanted == 1)
                                            ? ((compute_dirty & 4) ? 3 : (compute_dirty & 1))
                                            : (((compute_dirty & 5) ? 1 : 0) | ((compute_dirty & 6) ? 2 : 0)));
                                    if (nl == 1) {
                                        // Leave the covering barrier in the stream so
                                        // its normal scope/dirty handling still runs.
                                        subsumed = metal_barrier_scope_covers(neff, batch_scope);
                                        break;
                                    }
                                    if (neff) {
                                        size_t prior_count = batch.count;
                                        const u64 *no = w + at + len + 1;
                                        int valid = 1;
                                        for (u64 ri = 0; ri < nl - 1; ri++) {
                                            __unsafe_unretained id obj = OBJ(no[ri]);
                                            if (!metal_barrier_add(&batch, (uintptr_t)(__bridge void *)obj)) {
                                                valid = 0;
                                                break;
                                            }
                                        }
                                        if (!valid) {
                                            batch.count = prior_count;
                                            break;
                                        }
                                        batch_scope |= nwanted;
                                    }
                                }
                                if (!(nh & K_BARRIER_NO_IND)) {
                                    ind_c_saw_barrier = 1;
                                    if (cb_wrote_buf_since_cut) ind_cut_barrier = 1;
                                }
                                if (rfence_armed && !(nh & (K_BARRIER_NO_RENDER | K_BARRIER_RENDER_FRAG_ONLY)))
                                    render_barrier_pending = 1;
                                len += nl;
                                st_bc_skip++;
                            }
                        }
                        __unsafe_unretained id<MTLResource> pending[METAL_BARRIER_BATCH_MAX];
                        size_t n_pending = 0;
                        if (!subsumed) {
                            for (size_t i = 0; i < batch.count; i++) {
                                uintptr_t resource = batch.resources[i];
                                if (metal_barrier_contains(&rbar_clean, resource)) continue;
                                pending[n_pending++] = (__bridge id<MTLResource>)(void *)resource;
                                metal_barrier_add(&rbar_clean, resource);
                            }
                        }
                        if (n_pending) {
                            fn_c_rbar(compute, sel_c_rbar, pending, (NSUInteger)n_pending);
                            st_bc++;
                            st_bc_res++;
                        } else {
                            st_bc_skip++;
                        }
                    }
                }
                if (compute && (header & K_BARRIER_NO_IND) == 0) ind_c_saw_barrier = 1;
                if (render && render_dirty && (header & K_BARRIER_NO_RENDER) == 0) {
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
                        END_RENDER
                        st_br++;
                    } else {
                        // Apple Silicon TBDR forbids waiting on Fragment inside an open
                        // render pass; end and reopen with Load actions + rfence sync.
                        [render updateFence:rfence afterStages:ALL_RENDER];
                        [render endEncoding];
                        render = nil;
                        render_dirty = 0;
                        rfence_armed = 1;
                        gprof_cur = -1;
                        int more_splits = pass_has_inpass_render_split(w, a->words, at + len);
                        static const MTLStoreAction split_stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                        MTLRenderPassDescriptor *reopen = [MTLRenderPassDescriptor renderPassDescriptor];
                        int has_color_att = 0;
                        for (int ci = 0; ci < 8; ci++) {
                            const u64 *c = cur_pass_o + 5 * ci;
                            if (!c[0]) continue;
                            __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = reopen.colorAttachments[ci];
                            __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                            d.texture = ct;
                            has_color_att = 1;
                            d.level = c[1] & 0xffff;
                            if (ct.textureType == MTLTextureType3D) d.depthPlane = (c[1] >> 16) & 0xffff;
                            else d.slice = (c[1] >> 16) & 0xffff;
                            d.loadAction = MTLLoadActionLoad;
                            d.storeAction = more_splits ? MTLStoreActionStore : split_stores[((c[2] >> 8) & 0xff) % 2];
                        }
                        const u64 *dp = cur_pass_o + 40, *st = cur_pass_o + 44;
                        if (dp[0]) {
                            __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = reopen.depthAttachment;
                            da.texture = OBJ(dp[0]);
                            da.level = dp[1] & 0xffff;
                            da.slice = (dp[1] >> 16) & 0xffff;
                            da.loadAction = MTLLoadActionLoad;
                            da.storeAction = more_splits ? MTLStoreActionStore : split_stores[((dp[2] >> 8) & 0xff) % 2];
                        }
                        if (st[0]) {
                            __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = reopen.stencilAttachment;
                            sa.texture = OBJ(st[0]);
                            sa.level = st[1] & 0xffff;
                            sa.slice = (st[1] >> 16) & 0xffff;
                            sa.loadAction = MTLLoadActionLoad;
                            sa.storeAction = more_splits ? MTLStoreActionStore : split_stores[((st[2] >> 8) & 0xff) % 2];
                        }
                        reopen.renderTargetWidth = cur_pass_o[48];
                        reopen.renderTargetHeight = cur_pass_o[49];
                        reopen.defaultRasterSampleCount = cur_pass_o[50] ? cur_pass_o[50] : 1;
                        if (cur_pass_o[51] > 1) reopen.renderTargetArrayLength = cur_pass_o[51];
                        if (gprof_sb && gprof_nsamp + 4 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) {
                            reopen.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                            reopen.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                            reopen.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                            reopen.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                            reopen.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                            gprof_cur = (int)gprof_rc;
                            gprof_recs[gprof_rc++] = (struct gprof_rec){
                                .kind = 1, .flags = (uint16_t)(has_color_att ? 0 : RPROF_DEPTH),
                                .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                                .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                                .rw = (uint16_t)cur_pass_o[48], .rh = (uint16_t)cur_pass_o[49], .disps = 0, .cpipe = 0,
                            };
                            gprof_nsamp += 4;
                        } else {
                            if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1);
                            gprof_cur = -1;
                        }
                        render = [commands renderCommandEncoderWithDescriptor:reopen];
                        if (!render) { ok = 0; break; }
                        if (__builtin_expect(err_info > 0, 0)) {
                            render.label = [NSString stringWithFormat:@"render#%llu-split(%llux%llu%s)",
                                            (unsigned long long)(st_renc + 1), (unsigned long long)cur_pass_o[48],
                                            (unsigned long long)cur_pass_o[49], has_color_att ? "c" : "d"];
                        }
                        st_renc++;
                        st_br++;
                        cb_encoded = 1;
                        cb_wrote_buf_since_cut = 1;
                        render_used_tlab = 0;
                        if (!frag_only || !tbdr_pipeline) {
                            [render waitForFence:rfence beforeStages:ALL_RENDER];
                            pass_waited_all_render = 1;
                            render_barrier_pending = 0;
                        } else {
                            [render waitForFence:rfence beforeStages:MTLRenderStageFragment];
                            pass_waited_all_render = 0;
                            st_rpipe++;
                        }
                        if (cur_rpipe) {
                            __unsafe_unretained id<MTLRenderPipelineState> pipeline = OBJ(cur_rpipe);
                            if (__builtin_expect(packed_color_target != MTLPixelFormatInvalid, 0)) {
                                pipeline = pipeline_for_color_target(pipeline, packed_color_target);
                                if (!pipeline) { ok = 0; break; }
                            }
                            fn_r_pipe(render, sel_r_pipe, pipeline);
                        }
                        if (cur_rdstate != ~0ull) {
                            fn_r_dstate(render, sel_r_dstate, cur_rdstate ? OBJ(cur_rdstate) : default_depth);
                        }
                        if (cur_has_raster) {
                            [render setCullMode:(MTLCullMode)cur_raster[0]];
                            [render setFrontFacingWinding:(MTLWinding)cur_raster[1]];
                            [render setTriangleFillMode:(MTLTriangleFillMode)cur_raster[2]];
                            [render setDepthBias:as_float(cur_raster[3]) slopeScale:as_float(cur_raster[4]) clamp:as_float(cur_raster[5])];
                            [render setDepthClipMode:(MTLDepthClipMode)cur_raster[6]];
                        }
                        if (cur_vp_n) {
                            MTLViewport v[16];
                            for (u64 vi = 0; vi < cur_vp_n; vi++) {
                                const u64 *x = cur_vp + 3 * vi;
                                v[vi] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                                      as_float(x[2]), as_float(x[2] >> 32)};
                            }
                            [render setViewports:v count:cur_vp_n];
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
                            [render setScissorRects:sr count:cur_sc_n];
                        }
                        if (cur_has_blend) {
                            [render setBlendColorRed:as_float(cur_blend[0]) green:as_float(cur_blend[0] >> 32)
                                                blue:as_float(cur_blend[1]) alpha:as_float(cur_blend[1] >> 32)];
                        }
                        if (cur_has_sref) {
                            [render setStencilFrontReferenceValue:(uint32_t)cur_sref[0] backReferenceValue:(uint32_t)cur_sref[1]];
                        }
                        if (cur_rh[0][0]) fn_r_vbuf(render, sel_r_vbuf, OBJ(cur_rh[0][0]), 0, 0);
                        if (cur_rh[0][1]) fn_r_vbuf(render, sel_r_vbuf, OBJ(cur_rh[0][1]), 0, 1);
                        if (cur_rarg_kind[0] == 1) { fn_r_vbuf(render, sel_r_vbuf, tlab, (NSUInteger)cur_rarg_off[0], 2); cur_rtlab[0] = 1; }
                        else if (cur_rarg_kind[0] == 2) { [render setVertexBytes:cur_rarg_ptr[0] length:cur_rarg_len[0] atIndex:2]; cur_rtlab[0] = 0; }
                        else cur_rtlab[0] = 0;
                        if (cur_rh[1][0]) fn_r_fbuf(render, sel_r_fbuf, OBJ(cur_rh[1][0]), 0, 0);
                        if (cur_rh[1][1]) fn_r_fbuf(render, sel_r_fbuf, OBJ(cur_rh[1][1]), 0, 1);
                        if (cur_rarg_kind[1] == 1) { fn_r_fbuf(render, sel_r_fbuf, tlab, (NSUInteger)cur_rarg_off[1], 2); cur_rtlab[1] = 1; }
                        else if (cur_rarg_kind[1] == 2) { [render setFragmentBytes:cur_rarg_ptr[1] length:cur_rarg_len[1] atIndex:2]; cur_rtlab[1] = 0; }
                        else cur_rtlab[1] = 0;
                        if (cur_rh[2][0]) fn_r_mbuf(render, sel_r_mbuf, OBJ(cur_rh[2][0]), 0, 0);
                        if (cur_rh[2][1]) fn_r_mbuf(render, sel_r_mbuf, OBJ(cur_rh[2][1]), 0, 1);
                        if (cur_rarg_kind[2] == 1) { fn_r_mbuf(render, sel_r_mbuf, tlab, (NSUInteger)cur_rarg_off[2], 2); cur_rtlab[2] = 1; }
                        else if (cur_rarg_kind[2] == 2) { [render setMeshBytes:cur_rarg_ptr[2] length:cur_rarg_len[2] atIndex:2]; cur_rtlab[2] = 0; }
                        else cur_rtlab[2] = 0;
                        if (cur_rh[3][0]) fn_r_obuf(render, sel_r_obuf, OBJ(cur_rh[3][0]), 0, 0);
                        if (cur_rh[3][1]) fn_r_obuf(render, sel_r_obuf, OBJ(cur_rh[3][1]), 0, 1);
                        if (cur_rarg_kind[3] == 1) { fn_r_obuf(render, sel_r_obuf, tlab, (NSUInteger)cur_rarg_off[3], 2); cur_rtlab[3] = 1; }
                        else if (cur_rarg_kind[3] == 2) { [render setObjectBytes:cur_rarg_ptr[3] length:cur_rarg_len[3] atIndex:2]; cur_rtlab[3] = 0; }
                        else cur_rtlab[3] = 0;
                        for (u64 vs = 0; vs < 32; vs++) {
                            if (cur_vb_set[vs]) {
                                fn_r_vbufs(render, sel_r_vbufs, OBJ(cur_vb_buf[vs]), (NSUInteger)cur_vb_off[vs],
                                           (NSUInteger)cur_vb_str[vs], (NSUInteger)(6 + vs));
                            }
                        }
                    }
                } else if (render && !pass_waited_all_render
                           && (header & (K_BARRIER_NO_RENDER | K_BARRIER_RENDER_FRAG_ONLY)) == 0) {
                    [render waitForFence:rfence beforeStages:ALL_RENDER];
                    pass_waited_all_render = 1;
                    st_br++;
                }
                if (!render && rfence_armed && (header & (K_BARRIER_NO_RENDER | K_BARRIER_RENDER_FRAG_ONLY)) == 0) {
                    render_barrier_pending = 1;
                }
                END_BLIT
                break;
            }
            case K_COPY:
                if (len != 6) { ok = 0; break; }
                cb_wrote_buf_since_cut = 1;
                // Keep up to 1 MiB of 4-byte-aligned non-overlapping buffer copies inside an
                // active compute encoder to avoid COMPUTE -> BLIT -> COMPUTE fence drains.
                if (compute && metal_inline_copy_fill_aligned(o[4], o[1] | o[3])
                    && (o[0] != o[2] || o[1] + o[4] <= o[3] || o[3] + o[4] <= o[1])) {
                    __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(11);
                    if (cp) {
                        ERR_AUX_COMPUTE("aux:copy");
                        __unsafe_unretained id<MTLBuffer> src_b = OBJ(o[0]);
                        __unsafe_unretained id<MTLBuffer> dst_b = OBJ(o[2]);
                        if (compute_dirty & 4) {
                            fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
                            compute_dirty = 0;
                            typed_read_inval_pending = 0;
                            buf_wrote_since_tex_bar = 0;
                        } else if (compute_dirty & 1) {
                            if (res_barrier && src_b) {
                                __unsafe_unretained id<MTLResource> sr = src_b;
                                fn_c_rbar(compute, sel_c_rbar, &sr, 1);
                            } else {
                                fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                                compute_dirty &= ~1;
                            }
                        }
                        uint32_t nw = (uint32_t)(o[4] >> 2);
                        fn_c_pipe(compute, sel_c_pipe, cp);
                        fn_c_buf(compute, sel_c_buf, src_b, (NSUInteger)o[1], 0);
                        fn_c_buf(compute, sel_c_buf, dst_b, (NSUInteger)o[3], 1);
                        fn_c_bytes(compute, sel_c_bytes, &nw, sizeof(nw), 2);
                        fn_c_disp(compute, sel_c_disp, MTLSizeMake((nw + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                        GPROF_TAG(4);
                        if (res_barrier && dst_b) {
                            __unsafe_unretained id<MTLResource> dr = dst_b;
                            fn_c_rbar(compute, sel_c_rbar, &dr, 1);
                        } else {
                            fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                            compute_dirty &= ~1;
                        }
                        buf_wrote_since_tex_bar = 1;
                        RESET_COMPUTE_CACHE();
                        compute_wrote_since_enc = 1;
                        break;
                    }
                }
                BLIT
                GPROF_TAG(2);
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                if (len != 5) { ok = 0; break; }
                cb_wrote_buf_since_cut = 1;
                // Keep up to 1 MiB of 4-byte-aligned buffer fills inside an active compute encoder.
                if (compute && metal_inline_copy_fill_aligned(o[2], o[1])) {
                    __unsafe_unretained id<MTLComputePipelineState> fp = clear_uav_pipeline(12);
                    if (fp) {
                        ERR_AUX_COMPUTE("aux:fill");
                        __unsafe_unretained id<MTLBuffer> dst_b = OBJ(o[0]);
                        if (compute_dirty & 4) {
                            fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers | MTLBarrierScopeTextures);
                            compute_dirty = 0;
                            typed_read_inval_pending = 0;
                            buf_wrote_since_tex_bar = 0;
                        } else if (compute_dirty & 1) {
                            if (res_barrier && dst_b) {
                                __unsafe_unretained id<MTLResource> dr = dst_b;
                                fn_c_rbar(compute, sel_c_rbar, &dr, 1);
                            } else {
                                fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                                compute_dirty &= ~1;
                            }
                        }
                        uint32_t b = (uint32_t)(o[3] & 0xffu);
                        uint32_t args[2] = { (uint32_t)(o[2] >> 2), b | (b << 8) | (b << 16) | (b << 24) };
                        fn_c_pipe(compute, sel_c_pipe, fp);
                        fn_c_buf(compute, sel_c_buf, dst_b, (NSUInteger)o[1], 0);
                        fn_c_bytes(compute, sel_c_bytes, args, sizeof(args), 1);
                        fn_c_disp(compute, sel_c_disp, MTLSizeMake((args[0] + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                        GPROF_TAG(4);
                        if (res_barrier && dst_b) {
                            __unsafe_unretained id<MTLResource> dr = dst_b;
                            fn_c_rbar(compute, sel_c_rbar, &dr, 1);
                        } else {
                            fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                            compute_dirty &= ~1;
                        }
                        buf_wrote_since_tex_bar = 1;
                        RESET_COMPUTE_CACHE();
                        compute_wrote_since_enc = 1;
                        break;
                    }
                }
                BLIT
                GPROF_TAG(2);
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                if (skip_next_pass && render) {
                    skip_next_pass = 0;
                    st_rmerge++;
                    break;
                }
                END_BLIT
                END_RENDER
                u64 folded[52];
                if (merge_passes && a->words - at >= 107
                    && w[at + 53] == (K_END_PASS | (1ull << 16))
                    && w[at + 54] == (K_PASS | (53ull << 16))
                    && fold_color_clear(o, w + at + 55, folded)) {
                    o = folded;
                    at += 54;
                    st_cfold++;
                }
                // Hoist indirect-draw clamping across all consecutive barrier-free render
                // passes (no intervening K_BARRIER / compute / blit), avoiding redundant
                // RENDER -> COMPUTE(clamp) -> RENDER pipeline drains between back-to-back
                // render passes and keeping TBDR vertex/fragment overlap intact.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    // Each region's first pass already scheduled all its clamps.
                    // Keep the expansion below per pass, including inside the region.
                    for (u64 i = at < render_scan_end ? a->words : at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0 || l > a->words - i) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[i + 1] == 2) break;
                            if (!clamped_at[k] && w[i + 5] && w[i + 2]) n_jobs++;
                            k++;
                        } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                   || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                   || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                   || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                   || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                   || sk == K_EXPAND_RECTS_INDIRECT
                                   || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                            // Barrier-free render pass or texture-only barrier: safe to hoist clamps across.
                        } else {
                            break;
                        }
                        i += l;
                        render_scan_end = i;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 binds_off = scratch_used;
                        struct mesh_icb_bind *binds = NULL;
                        if (mesh_icb) {
                            scratch_used += n_jobs * sizeof(struct mesh_icb_bind);
                            binds = (struct mesh_icb_bind *)((uint8_t *)scratch.contents + binds_off);
                            memset(binds, 0, n_jobs * sizeof(struct mesh_icb_bind));
                        }
                        u64 ji = 0, mesh_begin = mesh_next;
                        uint32_t single = 1;
                        // Track render-pass pipeline and K_ARGS bindings for adjacent mesh draw batching.
                        u64 scan_rpipe = 0, scan_rdstate = ~0ull;
                        int scan_rpipe_icb = 0;
                        struct mesh_icb_bind scan_bind = {0};
                        struct mesh_run_restore scan_rest = {0};
                        u64 run_count = 0, run_k_first = 0, run_first_ji = 0, run_last_end = 0, run_last_k = 0;
                        struct mesh_run_restore run_final_rest = {0};
#define FLUSH_MESH_RUN() do { \
                            if (mesh_icb && run_count > 0 && run_count >= mesh_min_batch) { \
                                mesh_run_len[run_k_first] = run_count; \
                                mesh_run_end[run_k_first] = run_last_end; \
                                mesh_run_k_end[run_k_first] = run_last_k + 1; \
                                mesh_run_final[run_k_first] = run_final_rest; \
                            } else if (run_count > 0) { \
                                for (u64 _ri = 0; _ri < run_count; _ri++) jobs[run_first_ji + _ri].min_vertices = 0; \
                            } \
                            run_count = 0; \
                        } while (0)
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0) break;
                            if (sk == K_INDIRECT && l == 17) {
                                if (w[i + 1] == 2) break;
                                const u64 *c = w + i + 1;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    int pack = mesh_icb && mesh_icb_job(c) && scan_rpipe && scan_rpipe_icb;
                                    if (pack) scratch_used += 16;
                                    u64 rec_bytes = clamp_record_bytes(c[0]);
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        .min_vertices = c[0] <= 1 ? primitive_vertices(c[8]) : 0,
                                    };
                                    if (pack) {
                                        jobs[ji - 1].widest = (uint32_t)(c[8] | (c[9] << 16));
                                        jobs[ji - 1].vertices = (uint32_t)c[10];
                                        jobs[ji - 1].min_vertices = (uint32_t)(mesh_next + 1);
                                        binds[ji - 1] = scan_bind;
                                        if (c[4] == 1) {
                                            *(u64 *)((uint8_t *)scratch.contents + out_off - 16) = mesh_next;
                                            if (run_count == 0) {
                                                run_k_first = k;
                                                run_first_ji = ji - 1;
                                            }
                                            run_count++;
                                            run_last_end = i + l;
                                            run_last_k = k;
                                            run_final_rest = scan_rest;
                                        } else {
                                            FLUSH_MESH_RUN();
                                            mesh_run_final[k] = scan_rest;
                                            single = 0;
                                        }
                                        mesh_next += c[4];
                                    } else {
                                        FLUSH_MESH_RUN();
                                    }
                                    clamped_at[k] = out_off;
                                } else {
                                    FLUSH_MESH_RUN();
                                }
                                k++;
                            } else if (sk == K_ARGS && l == 6) {
                                if (mesh_icb) {
                                    const u64 *ao = w + i + 1;
                                    if (ao[0] == 1 || ao[0] == 2) {
                                        const void *ab = (const void *)(uintptr_t)ao[1];
                                        u64 toff = 0;
                                        int copied = 0;
                                        if (ao[2] && tlab_used + ao[2] <= tlab_cap) {
                                            toff = tlab_used;
                                            memcpy(tlab_ptr + toff, ab, ao[2]);
                                            tlab_used += (ao[2] + 15) & ~15ull;
                                            copied = 1;
                                        }
                                        if (ao[0] == 2) {
                                            if (ao[3]) { scan_bind.m0 = ((id<MTLBuffer>)OBJ(ao[3])).gpuAddress; scan_rest.m0_h = ao[3]; }
                                            if (ao[4]) { scan_bind.m1 = ((id<MTLBuffer>)OBJ(ao[4])).gpuAddress; scan_rest.m1_h = ao[4]; }
                                            if (copied) { scan_bind.m2 = tlab_gpu + toff; scan_rest.m2_off = toff; scan_rest.m2_set = 1; }
                                            else if (ao[2]) { FLUSH_MESH_RUN(); scan_bind.m2 = 0; scan_rest.m2_set = 0; }
                                        } else {
                                            if (ao[3]) { scan_bind.f0 = ((id<MTLBuffer>)OBJ(ao[3])).gpuAddress; scan_rest.f0_h = ao[3]; }
                                            if (ao[4]) { scan_bind.f1 = ((id<MTLBuffer>)OBJ(ao[4])).gpuAddress; scan_rest.f1_h = ao[4]; }
                                            if (copied) { scan_bind.f2 = tlab_gpu + toff; scan_rest.f2_off = toff; scan_rest.f2_set = 1; }
                                            else if (ao[2]) { FLUSH_MESH_RUN(); scan_bind.f2 = 0; scan_rest.f2_set = 0; }
                                        }
                                    } else {
                                        FLUSH_MESH_RUN();
                                    }
                                }
                            } else if (sk == K_RENDER_PIPELINE && l == 3) {
                                if (mesh_icb) {
                                    const u64 *po = w + i + 1;
                                    if (po[0] != scan_rpipe || po[1] != scan_rdstate) {
                                        FLUSH_MESH_RUN();
                                        scan_rpipe = po[0];
                                        scan_rdstate = po[1];
                                        scan_rpipe_icb = scan_rpipe && [(id<MTLRenderPipelineState>)OBJ(scan_rpipe) supportIndirectCommandBuffers];
                                    }
                                }
                            } else if (sk == K_PASS || sk == K_END_PASS) {
                                FLUSH_MESH_RUN();
                                scan_rpipe = 0; scan_rdstate = ~0ull; scan_rpipe_icb = 0;
                                memset(&scan_bind, 0, sizeof(scan_bind));
                                memset(&scan_rest, 0, sizeof(scan_rest));
                            } else if (sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                       || sk == K_BLEND_COLOR || sk == K_STENCIL_REF
                                       || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                       || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                       || sk == K_EXPAND_RECTS_INDIRECT
                                       || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                                FLUSH_MESH_RUN();
                            } else {
                                break;
                            }
                            i += l;
                        }
                        FLUSH_MESH_RUN();
#undef FLUSH_MESH_RUN
                        ERR_AUX_COMPUTE("aux:clamp-r");
                        COMPUTE
                        if (compute_dirty & 4) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                            typed_read_inval_pending = 0;
                            buf_wrote_since_tex_bar = 0;
                        } else if (compute_dirty & 1) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            compute_dirty &= ~1;
                        }
                        if (mesh_samples) [mesh_samples appendBytes:jobs length:ji * sizeof(*jobs)];
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        GPROF_TAG(2);
                        if (mesh_next != mesh_begin) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [compute setComputePipelineState:mesh_pack];
                            // Buffer 0 still points to the clamp jobs, 1 to scratch.
                            [compute setBuffer:scratch offset:8 atIndex:2];
                            [compute useResource:mesh_icb usage:MTLResourceUsageWrite];
                            [compute setBytes:&single length:sizeof(single) atIndex:3];
                            [compute setBuffer:scratch offset:binds_off atIndex:4];
                            [compute dispatchThreads:MTLSizeMake(single ? ji : ji * 32, 1, 1)
                                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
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
                            ERR_AUX_COMPUTE("aux:rect-expand");
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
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
                                        // One pitch for the group: the rewrite gives record r the
                                        // vertex start r * pitch * 6 in every slot's output.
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
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, records, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed, (uint32_t)group_records };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake((group_records + 63) / 64, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                packed_color_target = MTLPixelFormatInvalid;
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                int has_color_att = 0;
                // If a next-pass clamp could hoist GPU reads ahead of its
                // clear, do not drop the store. A scanned region has already
                // emitted its clamps before this encoder.
                int force_store_for_split = pass_has_inpass_render_split(w, a->words, at + len);
                int drop_color_store = !force_store_for_split && opt_cb_stores
                    && adjacent_clear_kills_color_store(o, w, a->words, at + len,
                                                       clamped_at && scratch ? render_scan_end : a->words);
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    has_color_att = 1;
                    MTLLoadAction load = loads[(c[2] & 0xff) % 3];
                    MTLPixelFormat fmt = (load == MTLLoadActionClear || (i == 0 && !o[40] && !o[44]))
                        ? ct.pixelFormat : MTLPixelFormatInvalid;
                    if (i == 0 && !o[40] && !o[44] &&
                        (fmt == MTLPixelFormatRG11B10Float || fmt == MTLPixelFormatRGBA8Unorm) && ct.sampleCount == 1) {
                        packed_color_target = fmt;
                    } else {
                        packed_color_target = MTLPixelFormatInvalid;
                    }
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = load;
                    d.storeAction = force_store_for_split ? MTLStoreActionStore : stores[(c[2] >> 8 & 0xff) % 2];
                    if (drop_color_store && i == 0 && ct.textureType == MTLTextureType2D
                        && ct.sampleCount == 1 && o[48] == ct.width && o[49] == ct.height)
                        d.storeAction = MTLStoreActionDontCare;
                    if (load == MTLLoadActionClear) d.clearColor = make_clear_color(fmt, c[3], c[4]);
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = force_store_for_split ? MTLStoreActionStore : stores[(dp[2] >> 8 & 0xff) % 2];
                    double cd = as_float(dp[3]);
                    if (da.loadAction == MTLLoadActionClear
                        && da.texture.pixelFormat == MTLPixelFormatDepth16Unorm
                        && cd > 0.0 && cd < 1.0) {
                        // Snap with a quarter-unit margin so midpoint clears (e.g. 0.5 -> 32768)
                        // match shader D16 unorm quantization on Apple GPUs.
                        cd = (floor(cd * 65535.0 + 0.5) + 0.25) / 65535.0;
                        if (cd > 1.0) cd = 1.0;
                    }
                    da.clearDepth = cd;
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = force_store_for_split ? MTLStoreActionStore : stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                if (gprof_sb && gprof_nsamp + 4 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_cur = (int)gprof_rc;
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(has_color_att ? 0 : RPROF_DEPTH),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)o[48], .rh = (uint16_t)o[49], .disps = 0, .cpipe = 0,
                    };
                    gprof_nsamp += 4;
                } else {
                    if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1);
                    gprof_cur = -1;
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                if (__builtin_expect(err_info > 0, 0)) {
                    render.label = [NSString stringWithFormat:@"render#%llu(%llux%llu%s)",
                                    (unsigned long long)(st_renc + 1), (unsigned long long)o[48],
                                    (unsigned long long)o[49], has_color_att ? "c" : "d"];
                }
                if (__builtin_expect(!fn_r_pipe || object_getClass(render) != r_imp_cls, 0)) {
                    r_imp_cls = object_getClass(render);
                    fn_r_pipe = (void (*)(id, SEL, id<MTLRenderPipelineState>))[(id)render methodForSelector:sel_r_pipe];
                    fn_r_dstate = (void (*)(id, SEL, id<MTLDepthStencilState>))[(id)render methodForSelector:sel_r_dstate];
                    fn_r_vboff = (void (*)(id, SEL, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_vboff];
                    fn_r_fboff = (void (*)(id, SEL, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_fboff];
                    fn_r_mboff = (void (*)(id, SEL, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_mboff];
                    fn_r_oboff = (void (*)(id, SEL, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_oboff];
                    fn_r_vbuf = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_vbuf];
                    fn_r_fbuf = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_fbuf];
                    fn_r_mbuf = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_mbuf];
                    fn_r_obuf = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_obuf];
                    fn_r_vbufs = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_vbufs];
                    fn_r_draw = (void (*)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger))[(id)render methodForSelector:sel_r_draw];
                    fn_r_idraw = (void (*)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id<MTLBuffer>, NSUInteger, NSUInteger, NSInteger, NSUInteger))[(id)render methodForSelector:sel_r_idraw];
                    fn_r_mesh = (void (*)(id, SEL, MTLSize, MTLSize, MTLSize))[(id)render methodForSelector:sel_r_mesh];
                    fn_r_ind_draw = (void (*)(id, SEL, MTLPrimitiveType, id<MTLBuffer>, NSUInteger))[(id)render methodForSelector:sel_r_ind_draw];
                    fn_r_ind_idraw = (void (*)(id, SEL, MTLPrimitiveType, MTLIndexType, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, NSUInteger))[(id)render methodForSelector:sel_r_ind_idraw];
                    fn_r_ind_mesh = (void (*)(id, SEL, id<MTLBuffer>, NSUInteger, MTLSize, MTLSize))[(id)render methodForSelector:sel_r_ind_mesh];
                }
                st_renc++;
                cb_encoded = 1;
                cb_wrote_buf_since_cut = 1;
                RESET_RENDER_CACHE();
                if (cb_fence_armed) [render waitForFence:q_fence beforeStages:ALL_RENDER];
                pass_waited_all_render = 1;
                if (rfence_armed) {
                    if (render_barrier_pending || !tbdr_pipeline) {
                        [render waitForFence:rfence beforeStages:ALL_RENDER];
                        render_barrier_pending = 0;
                    } else {
                        [render waitForFence:rfence beforeStages:MTLRenderStageFragment];
                        pass_waited_all_render = 0;
                        st_rpipe++;
                    }
                }
                pass_w = o[48];
                pass_h = o[49];
                memcpy(cur_pass_o, o, sizeof(cur_pass_o));
                has_cur_pass = 1;
                break;
            }
            case K_END_PASS:
                if (merge_passes && render && has_cur_pass && at + len < a->words) {
                    // Peek past intervening K_BARRIER words (e.g. segment joins or
                    // non-target transitions) so consecutive same-target render passes
                    // stay in one Metal tile-memory encoder.
                    u64 peek = at + len;
                    while (peek < a->words) {
                        u64 ph = w[peek], pl = (ph >> 16) & 0xffff, pk = ph & 0xffff;
                        if (pk == K_BARRIER && pl > 0 && peek + pl <= a->words
                            && (!render_dirty || (ph & K_BARRIER_NO_RENDER) != 0)) {
                            peek += pl;
                        } else {
                            break;
                        }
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
                                // Expansion needs its own pre-pass even when already clamped.
                                if (sk == K_EXPAND_RECTS_INDIRECT) { same = 0; break; }
                                if (sk == K_INDIRECT && l == 17) {
                                    if (w[i + 1] != 2 && !clamped_at[k] && w[i + 5] && w[i + 2]) { same = 0; break; }
                                    k++;
                                }
                                i += l;
                            }
                        }
                        if (same) {
                            skip_next_pass = 1;
                            break;
                        }
                    }
                    }
                }
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) {
                    __unsafe_unretained id<MTLRenderPipelineState> pipeline = OBJ(o[0]);
                    if (__builtin_expect(packed_color_target != MTLPixelFormatInvalid, 0)) {
                        pipeline = pipeline_for_color_target(pipeline, packed_color_target);
                        if (!pipeline) { ok = 0; break; }
                    }
                    fn_r_pipe(render, sel_r_pipe, pipeline);
                    cur_rpipe = o[0];
                }
                if (cur_rdstate != o[1]) { fn_r_dstate(render, sel_r_dstate, o[1] ? OBJ(o[1]) : default_depth); cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                {
                    unsigned changed = raster_changes(cur_has_raster, cur_raster, o);
                    if (!changed) break;
                    if (changed & 1u) [render setCullMode:(MTLCullMode)o[0]];
                    if (changed & 2u) [render setFrontFacingWinding:(MTLWinding)o[1]];
                    if (changed & 4u) [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    if (changed & 8u) [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    if (changed & 16u) [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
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
                [render setViewports:v count:vn];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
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
                [render setScissorRects:r count:sn];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { fn_r_vbuf(render, sel_r_vbuf, OBJ(o[3]), 0, 0); cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { fn_r_vbuf(render, sel_r_vbuf, OBJ(o[4]), 0, 1); cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { fn_r_vbuf(render, sel_r_vbuf, tlab, (NSUInteger)toff, 2); cur_rtlab[0] = 1; }
                        else fn_r_vboff(render, sel_r_vboff, toff, 2);
                        cur_rarg_kind[0] = 1; cur_rarg_off[0] = toff;
                    } else if (o[2]) {
                        [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0;
                        cur_rarg_kind[0] = 2; cur_rarg_ptr[0] = bytes; cur_rarg_len[0] = o[2];
                    }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { fn_r_fbuf(render, sel_r_fbuf, OBJ(o[3]), 0, 0); cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { fn_r_fbuf(render, sel_r_fbuf, OBJ(o[4]), 0, 1); cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { fn_r_fbuf(render, sel_r_fbuf, tlab, (NSUInteger)toff, 2); cur_rtlab[1] = 1; }
                        else fn_r_fboff(render, sel_r_fboff, toff, 2);
                        cur_rarg_kind[1] = 1; cur_rarg_off[1] = toff;
                    } else if (o[2]) {
                        [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0;
                        cur_rarg_kind[1] = 2; cur_rarg_ptr[1] = bytes; cur_rarg_len[1] = o[2];
                    }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { fn_r_mbuf(render, sel_r_mbuf, OBJ(o[3]), 0, 0); cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { fn_r_mbuf(render, sel_r_mbuf, OBJ(o[4]), 0, 1); cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { fn_r_mbuf(render, sel_r_mbuf, tlab, (NSUInteger)toff, 2); cur_rtlab[2] = 1; }
                        else fn_r_mboff(render, sel_r_mboff, toff, 2);
                        cur_rarg_kind[2] = 1; cur_rarg_off[2] = toff;
                    } else if (o[2]) {
                        [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0;
                        cur_rarg_kind[2] = 2; cur_rarg_ptr[2] = bytes; cur_rarg_len[2] = o[2];
                    }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { fn_r_obuf(render, sel_r_obuf, OBJ(o[3]), 0, 0); cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { fn_r_obuf(render, sel_r_obuf, OBJ(o[4]), 0, 1); cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { fn_r_obuf(render, sel_r_obuf, tlab, (NSUInteger)toff, 2); cur_rtlab[3] = 1; }
                        else fn_r_oboff(render, sel_r_oboff, toff, 2);
                        cur_rarg_kind[3] = 1; cur_rarg_off[3] = toff;
                    } else if (o[2]) {
                        [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0;
                        cur_rarg_kind[3] = 2; cur_rarg_ptr[3] = bytes; cur_rarg_len[3] = o[2];
                    }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                if (o[2] < primitive_vertices(o[0])) break;
                render_dirty = 1;
                GPROF_TAG(RPROF_DIRECT);
                st_draw++;
                fn_r_draw(render, sel_r_draw, (MTLPrimitiveType)o[0], o[1], o[2], o[3], o[4]);
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                if (o[1] < primitive_vertices(o[0])) break;
                render_dirty = 1;
                GPROF_TAG(RPROF_DIRECT);
                st_draw++;
                fn_r_idraw(render, sel_r_idraw, (MTLPrimitiveType)o[0], o[1],
                           o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16,
                           OBJ(o[3]), o[4], o[5], (NSInteger)o[6], o[7]);
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                // A combined depth-stencil texture takes its depth plane
                // (D3D12 subresource plane 0), or its stencil plane (plane 1)
                // when the header says so.
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])
                             options:plane_option(OBJ(o[4]), (header & K_COPY_STENCIL_PLANE) != 0)];
                break;
            case K_COPY_TEXTURE:
                if (len != 16) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                cb_wrote_buf_since_cut = 1;
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                              options:plane_option(OBJ(o[0]), (header & K_COPY_STENCIL_PLANE) != 0)];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot = b[0];
                    if (slot < 32 && cur_vb_set[slot] && cur_vb_buf[slot] == b[1]
                        && cur_vb_off[slot] == b[2] && cur_vb_str[slot] == b[3]) {
                        continue;
                    }
                    if (slot < 32) {
                        cur_vb_set[slot] = 1;
                        cur_vb_buf[slot] = b[1];
                        cur_vb_off[slot] = b[2];
                        cur_vb_str[slot] = b[3];
                    }
                    fn_r_vbufs(render, sel_r_vbufs, OBJ(b[1]), (NSUInteger)b[2], (NSUInteger)b[3], (NSUInteger)(6 + slot));
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3, .threads_per_patch = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .patches_per_object_group = (uint16_t)(vertices / 3), .control_points = 3,
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setMeshBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                GPROF_TAG(RPROF_MESH);
                st_mesh++;
                fn_r_mesh(render, sel_r_mesh, MTLSizeMake((count + vertices - 1) / vertices, instances, 1),
                          MTLSizeMake(vertices, 1, 1), MTLSizeMake(prims, 1, 1));
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 1;
                GPROF_TAG(RPROF_MESH);
                st_mesh++;
                fn_r_mesh(render, sel_r_mesh, MTLSizeMake(o[0], o[1], o[2]),
                          MTLSizeMake(1, 1, 1), MTLSizeMake(o[3], o[4], o[5]));
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], dw = o[3], dh = o[4];
                if (mode == 1 || mode == 3 || mode == 5) {
                    if (!o[1] || !o[2] || !dw || !dh) break;
                    st_sdepth++;
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    ERR_AUX_COMPUTE("aux:sync-depth-r");
                    COMPUTE
                    if (compute_dirty) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        compute_dirty = 0;
                        typed_read_inval_pending = 0;
                        buf_wrote_since_tex_bar = 0;
                    }
                    [compute setComputePipelineState:sp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((dw + 7) / 8, (dh + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    GPROF_TAG(4);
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
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: batch consecutive write-syncs
                    // (e.g. 6-slice shadow cubemaps) into disjoint `depth_scratch` offsets
                    // so all source reads and all depth writes each share one encoder.
                    struct dsync_item {
                        __unsafe_unretained id<MTLTexture> sv, st, dt;
                        NSUInteger sl, ss, dl, ds;
                        u64 dw, dh, bpr, bytes, off;
                        MTLBlitOption bopt;
                        int upgraded;
                    };
                    struct dsync_item items[64];
                    u64 n_items = 0, run_off = 0, run_end = at;
                    int any_upgraded = 0, any_native = 0;
                    while (run_end < a->words && n_items < 64) {
                        u64 sh = w[run_end], sk = sh & 0xffff, slen = (sh >> 16) & 0xffff;
                        if (sk != K_SYNC_DEPTH || slen != 6 || run_end + slen > a->words) break;
                        const u64 *so = w + run_end + 1;
                        u64 sm = so[0], sw = so[3], shh = so[4];
                        if (sm != 0 && sm != 2 && sm != 4) break;
                        if (!so[1] || !so[2] || !sw || !shh) {
                            run_end += slen;
                            continue;
                        }
                        __unsafe_unretained id<MTLTexture> sv = OBJ(so[1]);
                        __unsafe_unretained id<MTLTexture> dv = OBJ(so[2]);
                        __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                        NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                        NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                        __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                        NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                        NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                        MTLPixelFormat dfmt = dt.pixelFormat;
                        MTLBlitOption bopt = MTLBlitOptionNone;
                        if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                            bopt = (sm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                        }
                        int upgraded = (sm == 0 && dfmt != MTLPixelFormatDepth16Unorm);
                        u64 bpp = upgraded ? 4 : ((sm == 0) ? 2 : (sm == 2 ? 4 : 1));
                        u64 bpr = ((sw * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * shh;
                        u64 aligned_bytes = (bytes + 255ull) & ~255ull;
                        if (!depth_scratch || run_off + bytes > depth_scratch.length) break;
                        items[n_items++] = (struct dsync_item){
                            .sv = sv, .st = st, .dt = dt,
                            .sl = sl, .ss = ss, .dl = dl, .ds = ds,
                            .dw = sw, .dh = shh, .bpr = bpr, .bytes = bytes, .off = run_off,
                            .bopt = bopt, .upgraded = upgraded,
                        };
                        run_off += aligned_bytes;
                        if (upgraded) any_upgraded = 1;
                        else any_native = 1;
                        st_sdepth++;
                        run_end += slen;
                    }
                    if (n_items > 0) {
                        __unsafe_unretained id<MTLComputePipelineState> sp_up = any_upgraded ? sync_depth_pipeline(0) : nil;
                        if (any_upgraded && sp_up) {
                            ERR_AUX_COMPUTE("aux:sync-depth-w");
                            COMPUTE
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                                typed_read_inval_pending = 0;
                                buf_wrote_since_tex_bar = 0;
                            }
                            [compute setComputePipelineState:sp_up];
                            RESET_COMPUTE_CACHE();
                            for (u64 k = 0; k < n_items; k++) {
                                if (!items[k].upgraded) continue;
                                uint32_t stride = (uint32_t)(items[k].bpr / 4);
                                [compute setTexture:items[k].sv atIndex:0];
                                [compute setBuffer:depth_scratch offset:items[k].off atIndex:0];
                                [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                                [compute dispatchThreadgroups:MTLSizeMake((items[k].dw + 7) / 8, (items[k].dh + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            }
                            GPROF_TAG(4);
                            compute_dirty = 1;
                        }
                        if (any_native) {
                            if (blit && depth_scratch_dirty) {
                                END_BLIT
                            }
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded) continue;
                                [blit copyFromTexture:items[k].st sourceSlice:items[k].ss sourceLevel:items[k].sl
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                             toBuffer:depth_scratch destinationOffset:items[k].off
                                 destinationBytesPerRow:items[k].bpr destinationBytesPerImage:items[k].bytes];
                            }
                            // Separate write and read on the untracked scratch buffer via a fence.
                            END_BLIT
                        }
                        if (any_native || sp_up) {
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded && !sp_up) continue;
                                [blit copyFromBuffer:depth_scratch sourceOffset:items[k].off
                                   sourceBytesPerRow:items[k].bpr sourceBytesPerImage:items[k].bytes
                                          sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                           toTexture:items[k].dt destinationSlice:items[k].ds destinationLevel:items[k].dl
                                   destinationOrigin:MTLOriginMake(0, 0, 0) options:items[k].bopt];
                            }
                            depth_scratch_dirty = 1;
                        }
                    }
                    if (run_end > at) at = run_end - len;
                }
                break;
            }
            case K_DETILE_UPLOAD: {
                // Batch every consecutive `K_DETILE_UPLOAD` into chunks (up to 32 MiB)
                // of ONE mega-dispatched compute pass (`detile_batch_2d_to_linear`)
                // followed by ONE blit encoder copying every detiled slice.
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
                const u64 DETILE_CHUNK_MAX = 32ull << 20;
                const u64 DETILE_JOBS_MAX = 4096ull;
                u64 pos = at;
                while (pos < run_end) {
                    u64 chunk_end = pos, chunk_bytes = 0, chunk_valid = 0, chunk_tiles = 0;
                    while (chunk_end < run_end) {
                        const u64 *co = w + chunk_end + 1;
                        u64 meta = co[3];
                        uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                        uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu);
                        uint32_t elem_h = (uint32_t)(co[6] >> 32);
                        u64 dst_row_bytes = co[8], size_w = co[11], size_h = co[12];
                        __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                        __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                        if (sb && dt && elem_w && elem_h && size_w && size_h && elog2 <= 4u) {
                            u64 need = ((dst_row_bytes * (u64)elem_h) + 255ull) & ~255ull;
                            u64 nt = (u64)((elem_w + 7u) / 8u) * (u64)((elem_h + 7u) / 8u);
                            if (chunk_valid > 0 && (chunk_bytes + need > DETILE_CHUNK_MAX || chunk_valid >= DETILE_JOBS_MAX || chunk_tiles + nt > 0x7fffffffu)) break;
                            chunk_bytes += need;
                            chunk_valid++;
                            chunk_tiles += nt;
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
                    ERR_AUX_COMPUTE("aux:detile");
                    COMPUTE
                    if (compute_dirty & 1) {
                        fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                        compute_dirty &= ~1;
                    }
                    if (dp_batch && djobs && chunk_tiles > 0) {
                        struct detile_job *dj = (struct detile_job *)djobs.contents;
                        u64 off = 0, ji = 0, tile_acc = 0, prev_src_h = 0, prev_src_gpu = 0;
                        for (u64 cur = pos; cur < chunk_end; cur += 14) {
                            const u64 *co = w + cur + 1;
                            u64 meta = co[3];
                            uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                            uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu);
                            uint32_t elem_h = (uint32_t)(co[6] >> 32);
                            u64 dst_row_bytes = co[8], size_w = co[11], size_h = co[12];
                            __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                            __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                            if (!sb || !dt || !elem_w || !elem_h || !size_w || !size_h || elog2 > 4u) continue;
                            u64 need = ((dst_row_bytes * (u64)elem_h) + 255ull) & ~255ull;
                            uint32_t tx_n = (elem_w + 7u) / 8u, ty_n = (elem_h + 7u) / 8u;
                            tile_acc += (u64)tx_n * (u64)ty_n;
                            if (co[0] != prev_src_h) {
                                prev_src_h = co[0];
                                prev_src_gpu = sb.gpuAddress;
                                [compute useResource:sb usage:MTLResourceUsageRead];
                                [detile_keep addObject:sb];
                            }
                            dj[ji++] = (struct detile_job){
                                .src_gpu = prev_src_gpu + co[1],
                                .dst_off = (uint32_t)off,
                                .tile_end = (uint32_t)tile_acc,
                                .tiles_x = tx_n,
                                .meta = (uint32_t)(meta & 0x7ffffu),
                                .pitch_blocks = (uint32_t)co[4],
                                .tail_x = (uint32_t)(co[5] & 0xffffffffu),
                                .tail_y = (uint32_t)(co[5] >> 32),
                                .elem_w = elem_w,
                                .elem_h = elem_h,
                                .row_start = (uint32_t)co[7],
                                .dst_row_bytes = (uint32_t)dst_row_bytes,
                                .page_off = (uint32_t)(meta >> 48),
                            };
                            off += need;
                        }
                        if (ji > 0 && tile_acc > 0) {
                            uint32_t gh;
                            struct detile_batch_meta bm = detile_grid((uint32_t)ji, (uint32_t)tile_acc, &gh);
                            fn_c_pipe(compute, sel_c_pipe, dp_batch);
                            RESET_COMPUTE_CACHE();
                            fn_c_buf(compute, sel_c_buf, djobs, 0, 0);
                            fn_c_buf(compute, sel_c_buf, dscratch, 0, 1);
                            fn_c_bytes(compute, sel_c_bytes, &bm, sizeof(bm), 2);
                            fn_c_disp(compute, sel_c_disp, MTLSizeMake(bm.grid_w, gh, 1), MTLSizeMake(8, 8, 1));
                            GPROF_TAG(4);
                        }
                    } else {
                        __unsafe_unretained id<MTLComputePipelineState> dp = dp_single ?: detile_pipeline_kind(0);
                        if (!dp) { ok = 0; break; }
                        fn_c_pipe(compute, sel_c_pipe, dp);
                        RESET_COMPUTE_CACHE();
                        u64 off = 0;
                        for (u64 cur = pos; cur < chunk_end; cur += 14) {
                            const u64 *co = w + cur + 1;
                            u64 meta = co[3];
                            uint32_t kind = (uint32_t)(meta & 1u);
                            uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                            uint32_t blog2 = (uint32_t)((meta >> 4) & 31u);
                            uint32_t bw_log2 = (uint32_t)((meta >> 9) & 15u);
                            uint32_t bh_log2 = (uint32_t)((meta >> 13) & 15u);
                            uint32_t in_tail = (uint32_t)((meta >> 17) & 1u);
                            uint32_t paged = (uint32_t)((meta >> 18) & 1u);
                            uint32_t page_off = (uint32_t)(meta >> 48);
                            uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu);
                            uint32_t elem_h = (uint32_t)(co[6] >> 32);
                            u64 dst_row_bytes = co[8], size_w = co[11], size_h = co[12];
                            __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                            __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                            if (!sb || !dt || !elem_w || !elem_h || !size_w || !size_h || elog2 > 4u) continue;
                            u64 need = ((dst_row_bytes * (u64)elem_h) + 255ull) & ~255ull;
                            struct detile_args da = {
                                kind, elog2, blog2, bw_log2, bh_log2, in_tail,
                                (uint32_t)co[4], (uint32_t)(co[5] & 0xffffffffu), (uint32_t)(co[5] >> 32),
                                elem_w, elem_h, (uint32_t)co[7], (uint32_t)dst_row_bytes, paged, page_off,
                            };
                            fn_c_buf(compute, sel_c_buf, sb, (NSUInteger)co[1], 0);
                            fn_c_buf(compute, sel_c_buf, dscratch, (NSUInteger)off, 1);
                            fn_c_bytes(compute, sel_c_bytes, &da, sizeof(da), 2);
                            fn_c_disp(compute, sel_c_disp, MTLSizeMake((elem_w + 7u) / 8u, (elem_h + 7u) / 8u, 1), MTLSizeMake(8, 8, 1));
                            GPROF_TAG(4);
                            off += need;
                        }
                    }

                    // Pass 2: one blit encoder copying every detiled slice to its texture.
                    BLIT
                    GPROF_TAG(2);
                    u64 off = 0;
                    for (u64 cur = pos; cur < chunk_end; cur += 14) {
                        const u64 *co = w + cur + 1;
                        u64 meta = co[3];
                        uint32_t elog2 = (uint32_t)((meta >> 1) & 7u);
                        u64 level = (meta >> 24) & 0xffull;
                        u64 slice = (meta >> 32) & 0xffffull;
                        uint32_t elem_w = (uint32_t)(co[6] & 0xffffffffu);
                        uint32_t elem_h = (uint32_t)(co[6] >> 32);
                        u64 dst_row_bytes = co[8], origin_x = co[9], origin_y = co[10], size_w = co[11], size_h = co[12];
                        __unsafe_unretained id<MTLBuffer> sb = co[0] ? OBJ(co[0]) : nil;
                        __unsafe_unretained id<MTLTexture> dt = co[2] ? OBJ(co[2]) : nil;
                        if (!sb || !dt || !elem_w || !elem_h || !size_w || !size_h || elog2 > 4u) continue;
                        u64 scratch_bytes = dst_row_bytes * (u64)elem_h;
                        u64 need = (scratch_bytes + 255ull) & ~255ull;
                        [blit copyFromBuffer:dscratch sourceOffset:(NSUInteger)off
                           sourceBytesPerRow:(NSUInteger)dst_row_bytes sourceBytesPerImage:(NSUInteger)scratch_bytes
                                  sourceSize:MTLSizeMake((NSUInteger)size_w, (NSUInteger)size_h, 1)
                                   toTexture:dt destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
                           destinationOrigin:MTLOriginMake((NSUInteger)origin_x, (NSUInteger)origin_y, 0)];
                        off += need;
                    }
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
                __unsafe_unretained id<MTLBuffer> sb = OBJ(src_h);
                __unsafe_unretained id<MTLBuffer> db = OBJ(dst_h);
                if (!sb || !db) break;
                ERR_AUX_COMPUTE("aux:shadow-sync");
                COMPUTE
                if ((compute_dirty & 1) && !in_shadow_sync) {
                    fn_c_bar(compute, sel_c_bar, MTLBarrierScopeBuffers);
                    compute_dirty &= ~1;
                }
                u64 aligned_off = src_off & ~3ull;
                uint32_t shift = (uint32_t)(src_off & 3ull);
                u64 src_need = mode ? (count * 12ull) : count;
                u64 dst_need = mode ? (count * 16ull) : count;
                if (aligned_off + shift >= sb.length || dst_off >= db.length || dst_need > db.length - dst_off) break;
                u64 src_avail = sb.length - (aligned_off + shift);
                if (src_need > src_avail) {
                    count = mode ? (src_avail / 12ull) : src_avail;
                    if (!count) break;
                }
                u64 src_len_u64 = sb.length - aligned_off;
                uint32_t src_len = src_len_u64 > 0xffffffffull ? 0xffffffffu : (uint32_t)src_len_u64;
                struct shadow_sync_args sa = { (uint32_t)count, w_bits, shift, src_len };
                u64 sp_key = (u64)(uintptr_t)sp;
                if (cur_cpipe != sp_key) {
                    fn_c_pipe(compute, sel_c_pipe, sp);
                    RESET_COMPUTE_CACHE();
                    cur_cpipe = sp_key;
                } else {
                    cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0;
                }
                fn_c_buf(compute, sel_c_buf, sb, (NSUInteger)aligned_off, 0);
                fn_c_buf(compute, sel_c_buf, db, (NSUInteger)dst_off, 1);
                fn_c_bytes(compute, sel_c_bytes, &sa, sizeof(sa), 2);
                if (mode == 0) {
                    u64 chunks = (count + 15ull) >> 4;
                    fn_c_disp(compute, sel_c_disp, MTLSizeMake((chunks + 255ull) / 256ull, 1, 1), MTLSizeMake(256, 1, 1));
                } else {
                    fn_c_disp(compute, sel_c_disp, MTLSizeMake((count + 63ull) / 64ull, 1, 1), MTLSizeMake(64, 1, 1));
                }
                GPROF_TAG(4);
                compute_dirty |= 3;
                compute_wrote_since_enc = 1;
                in_shadow_sync = 1;
                break;
            }
            case K_DRAIN: {
                // MACBOX_DRAIN_BEFORE (crates/gdk-gpu/src/drain_before.rs):
                // End active encoders, commit residency and the current CB with
                // MTLSharedEvent GPU-side ordering, and open a fresh ordered CB.
                if (len != 2) { ok = 0; break; }
                u64 dr_t0 = now_ns();
                if (!cb_encoded) {
                    a->drain_empty++;
                } else {
                    id<MTLCommandBuffer> dr_prev = commands;
                    FLUSH_PRE_MFX();
                    START_POST_MFX_CB();
                    if (o[0] && dr_prev) {
                        [dr_prev waitUntilCompleted];
                    }
                }
                a->drains++;
                a->drain_ns += now_ns() - dr_t0;
                break;
            }
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]);
                id<MTLTexture> dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                ERR_AUX_COMPUTE("aux:spatial-up");
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:pipeline];
                RESET_COMPUTE_CACHE();
                [compute setTexture:src_view atIndex:0];
                [compute setTexture:dst_tex atIndex:1];
                [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                [compute dispatchThreadgroups:MTLSizeMake((sizes[2]+7)/8, (sizes[3]+7)/8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                GPROF_TAG(4);
                compute_dirty = 0;
                typed_read_inval_pending = 0;
                buf_wrote_since_tex_bar = 0;
                break;
            }
            case K_FG_SNAPSHOT: {
                // `MACBOX_FG_AUTO=1`: the depth and velocity targets of the render
                // pass that just ended, for live frame interpolation without the
                // title's upscaler. Never fails the stream: a snapshot it cannot
                // take only leaves frame generation idle for this frame.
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
                    // MTLFXFrameInterpolator takes float motion: other formats are
                    // converted while they are copied.
                    .snap_mfmt = (mf == MTLPixelFormatRG16Float || mf == MTLPixelFormatRG32Float)
                        ? MTLPixelFormatInvalid : MTLPixelFormatRG16Float,
                };
                req.is_auto = 1;
                if ((o[6] & 8ull) && !fg_mv_scale_custom) {
                    // Motion units unknown: calibrate (`fg_cal_snapshot`).
                    float csx = 1.0f, csy = 1.0f;
                    int st = fg_cal_snapshot(req.reset, &csx, &csy);
                    if (st == 3) break;
                    req.calibrating = st == 1;
                    // The scale is in pixels of the whole motion texture.
                    req.mv_sx = csx;
                    req.mv_sy = csy;
                    req.in_w = 0;
                    req.in_h = 0;
                }
                if (!isfinite(req.mv_sx) || !isfinite(req.mv_sy)) break;
                u64 taken = atomic_load(&fg_snaps_taken);
                FG_SNAP_RUN(req);
                static _Atomic int fg_auto_said;
                if (atomic_load(&fg_snaps_taken) != taken && !atomic_exchange(&fg_auto_said, 1)) {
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
                // `MACBOX_FG_AUTO=1`, `MACBOX_FG_AUTO_UI=mask`: the presented texture
                // before (flags & 1) or after the first render pass into it since its
                // last present; flags & 2: found by shape, pairs with any presented
                // texture. Never fails the stream.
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
                // MACBOX_FG_AUTO_UI_PRE=before|after: that copy only (auto: both).
                if (fg_pre_forced() >= 0 && pi != fg_pre_forced()) break;
                if (!cb_retain) cb_retain = [NSMutableArray new];
                id<MTLTexture> pdst = mfx_ensure_private_tex(
                    &fg_preui_tex[pi], &fg_preui_w[pi], &fg_preui_h[pi], &fg_preui_fmt[pi], &fg_preui_usage[pi],
                    ptex.width, ptex.height, ptex.pixelFormat, MTLTextureUsageShaderRead, cb_retain);
                if (!pdst) break;
                // A fresh blit encoder: an open one may hold an untracked copy
                // into `ptex` from just before, with nothing ordering the two.
                END_BLIT
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:ptex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(ptex.width, ptex.height, 1) toTexture:pdst destinationSlice:0
                     destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                fg_preui_valid[pi] = 1;
                fg_preui_src[pi] = (o[2] & 2ull) ? 0 : (uintptr_t)(__bridge void *)ptex;
                static _Atomic int fg_preui_said[2];
                if (!atomic_exchange(&fg_preui_said[pi], 1))
                    fprintf(stderr, "macbox_metal: fg auto: first pre-UI copy %s the first pass %lux%lu fmt=%lu (ui=mask eps=%.3f)\n",
                            fg_pre_names[pi], (unsigned long)ptex.width, (unsigned long)ptex.height,
                            (unsigned long)ptex.pixelFormat, fg_ui_eps());
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 16) { ok = 0; break; }
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                atomic_fetch_add_explicit(&fg_upscales_seen, 1, memory_order_relaxed);
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull);
                uint32_t in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull);
                uint32_t out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull);
                float jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull);
                float mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull);
                float sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                float cam_near = as_float(o[13] & 0xffffffffull);
                float cam_far = as_float(o[13] >> 32);
                float cam_fov = as_float(o[14] & 0xffffffffull);
                float cam_dt = as_float(o[14] >> 32);
                int umode = (int)((uflags >> 18) & 3ull); // 0=temporal, 1=spatial, 2=bilinear
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init = 0;
                static float env_j_sign_x = 1.0f, env_j_sign_y = 1.0f;
                static float env_mv_sign_x = 1.0f, env_mv_sign_y = 1.0f;
                static float env_sharp = -1.0f;
                if (!env_init) {
                    env_init = 1;
                    const char *s = getenv("MACBOX_METALFX_SHARPNESS");
                    if (s && s[0]) env_sharp = strtof(s, NULL);
                    const char *js = getenv("MACBOX_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = 1.0f; }
                    }
                    const char *ms = getenv("MACBOX_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sign_x = 1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = 1.0f; }
                    }
                }
                float use_sharp = (env_sharp >= 0.0f) ? env_sharp : (enable_sharpen ? sharpness : 0.0f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                }
                int did_mfx = 0;
                // Prefer MetalFX Temporal when depth & motion vectors are supplied.
                if (umode == 0 && depth_tex && motion_tex && [MTLFXTemporalScalerDescriptor supportsDevice:device]
                    && mfx_temporal_allowed()) {
                    // MetalFX temporal auto-exposure blacks out or corrupts frames whenever
                    // the HDR color buffer contains a +Inf texel; prefer an explicit 1x1
                    // R16Float exposure texture (title's or constant 1.0) unless opted in.
                    static int env_auto_exp = -1;
                    if (env_auto_exp < 0) {
                        const char *ae = getenv("MACBOX_METALFX_AUTO_EXP");
                        env_auto_exp = (ae && strcmp(ae, "1") == 0) ? 1 : 0;
                    }
                    int auto_exp = env_auto_exp && (((uflags & 0x20ull) != 0) || !exp_tex);
                    int disp_mv = (uflags & 0x2ull) != 0;
                    int jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    struct mfx_temporal_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.depth_fmt = depth_tex.pixelFormat;
                    want.motion_fmt = motion_tex.pixelFormat;
                    want.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx_temporal || memcmp(&mfx_temporal_k, &want, sizeof(want)) != 0) {
                        if (mfx_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_temporal];
                            mfx_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want.color_fmt;
                        md.depthTextureFormat = want.depth_fmt;
                        md.motionTextureFormat = want.motion_fmt;
                        md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want.in_w;
                        md.inputHeight = want.in_h;
                        md.outputWidth = want.out_w;
                        md.outputHeight = want.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) {
                            md.reactiveMaskTextureEnabled = YES;
                            md.reactiveMaskTextureFormat = want.reactive_fmt;
                        }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        }
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        }
                        mfx_temporal = [md newTemporalScalerWithDevice:device];
                        if (mfx_temporal) {
                            mfx_temporal_k = want;
                            just_created = 1;
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d dyn=%d)\n",
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h,
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.reactive_fmt, auto_exp, dyn_res);
                        } else {
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler unsupported for cfmt=%lu dfmt=%lu mfmt=%lu %lux%lu->%lux%lu; falling back\n",
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h);
                        }
                    }
                    if (mfx_temporal) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([mfx_temporal respondsToSelector:@selector(reactiveMaskTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveMaskTextureUsage));
                            } else if ([mfx_temporal respondsToSelector:@selector(reactiveTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveTextureUsage));
                            }
                        }
                        int usage_ok = ((color_view.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage)
                            && ((depth_tex.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage)
                            && ((motion_tex.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, mfx_temporal.outputTextureUsage, cb_retain) : nil;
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
                                            ERR_AUX_COMPUTE("aux:mfx-exp");
                                            COMPUTE
                                            if (compute_dirty) {
                                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                                typed_read_inval_pending = 0;
                                                buf_wrote_since_tex_bar = 0;
                                            }
                                            [compute setComputePipelineState:ep];
                                            RESET_COMPUTE_CACHE();
                                            [compute setTexture:exp_tex atIndex:0];
                                            [compute setTexture:exp_r16 atIndex:1];
                                            [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                            compute_dirty = 1;
                                        }
                                    }
                                } else {
                                    exp_r16 = ensure_mfx_exp_one();
                                }
                            }
                            FLUSH_PRE_MFX();
                            mfx_temporal.colorTexture = color_view;
                            mfx_temporal.depthTexture = depth_tex;
                            mfx_temporal.motionTexture = motion_tex;
                            mfx_temporal.outputTexture = out_tex;
                            mfx_temporal.exposureTexture = auto_exp ? nil : exp_r16;
                            mfx_temporal.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            mfx_temporal.inputContentWidth = in_w;
                            mfx_temporal.inputContentHeight = in_h;
                            mfx_temporal.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sign_x;
                            mfx_temporal.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sign_y;
                            mfx_temporal.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                            mfx_temporal.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                            mfx_temporal.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            mfx_temporal.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            mfx_temporal.reset = (reset || just_created) ? YES : NO;
                            mfx_temporal.fence = nil;
                            // Encode MetalFX into its own retained command buffer so MetalFX's
                            // internal resources, ANE handoff, and completion handler are isolated
                            // from the title's unretained multi-pass command buffers.
                            id<MTLCommandBuffer> mfx_cb = new_command_buffer(queue, 1, @"mfx-temporal");
                            WAIT_FOR_MFX_DEPS(mfx_cb);
                            [mfx_temporal encodeToCommandBuffer:mfx_cb];
                            u64 mfx_qseq = queue_order_event ? ++queue_order_seq : 0;
                            if (mfx_qseq > 0) order_signal(mfx_cb, mfx_qseq);
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    gpu_error(done.error);
                                    if (mfx_qseq > 0) order_release(mfx_qseq);
                                    static _Atomic u64 mfx_err_said;
                                    if (atomic_fetch_add(&mfx_err_said, 1) < 8) {
                                        say_memory("a MetalFX temporal GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX temporal command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                        log_encoder_infos(done.error);
                                    }
                                } else {
                                    mfx_note_gpu_time(done, st_on, gprof_sb);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            START_POST_MFX_CB();
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            // Copy / sharpen / RGB9E5-pack MetalFX output into the title's destination texture.
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                ERR_AUX_COMPUTE("aux:mfx-finish");
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                typed_read_inval_pending = 0;
                                buf_wrote_since_tex_bar = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Snapshot active-rect depth (as R32Float) and sanitized motion vectors
                // in a single compute pass for live MetalFX Frame Interpolation
                // (`MACBOX_METALFX_FG=1`) before later passes can reuse or clear those
                // transient textures (`fg_snap_prepare`).
                if (mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex) {
                    struct fg_snap_req req = {
                        .depth = depth_tex,
                        .motion = motion_tex,
                        .in_w = in_w,
                        .in_h = in_h,
                        .mv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x,
                        .mv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y,
                        .near_p = cam_near,
                        .far_p = cam_far,
                        .fov = cam_fov,
                        .dt = cam_dt,
                        .depth_rev = (uflags & 0x8ull) != 0,
                        .reset = reset,
                        .mv_decode = 0,
                        .snap_mfmt = MTLPixelFormatInvalid,
                    };
                    FG_SNAP_RUN(req);
                }
                // MetalFX Spatial fallback (when mode == 1 or temporal unavailable/unsupported).
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR
                        : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.mode = cm;
                    if (!mfx_spatial || memcmp(&mfx_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_spatial];
                            mfx_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt;
                        sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w;
                        sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w;
                        sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        mfx_spatial = [sd newSpatialScalerWithDevice:device];
                        if (mfx_spatial) mfx_spatial_k = want;
                    }
                    if (mfx_spatial && (color_view.usage & mfx_spatial.colorTextureUsage) == mfx_spatial.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, mfx_spatial.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            FLUSH_PRE_MFX();
                            mfx_spatial.colorTexture = color_view;
                            mfx_spatial.outputTexture = out_tex;
                            mfx_spatial.inputContentWidth = in_w;
                            mfx_spatial.inputContentHeight = in_h;
                            mfx_spatial.fence = nil;
                            id<MTLCommandBuffer> mfx_cb = new_command_buffer(queue, 1, @"mfx-spatial");
                            WAIT_FOR_MFX_DEPS(mfx_cb);
                            [mfx_spatial encodeToCommandBuffer:mfx_cb];
                            u64 mfx_sp_qseq = queue_order_event ? ++queue_order_seq : 0;
                            if (mfx_sp_qseq > 0) order_signal(mfx_cb, mfx_sp_qseq);
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    gpu_error(done.error);
                                    if (mfx_sp_qseq > 0) order_release(mfx_sp_qseq);
                                    static _Atomic u64 mfx_sp_err_said;
                                    if (atomic_fetch_add(&mfx_sp_err_said, 1) < 8) {
                                        say_memory("a MetalFX spatial GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                        log_encoder_infos(done.error);
                                    }
                                } else {
                                    mfx_note_gpu_time(done, st_on, gprof_sb);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            START_POST_MFX_CB();
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                ERR_AUX_COMPUTE("aux:mfx-finish");
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                typed_read_inval_pending = 0;
                                buf_wrote_since_tex_bar = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Bilinear fallback if MetalFX could not run.
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    ERR_AUX_COMPUTE("aux:mfx-fallback");
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:pipeline];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:color_view atIndex:0];
                    [compute setTexture:dst_tex atIndex:1];
                    [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    GPROF_TAG(4);
                    compute_dirty = 0;
                    typed_read_inval_pending = 0;
                    buf_wrote_since_tex_bar = 0;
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
                        float cmd_mv_sx = as_float(o[7] & 0xffffffffu);
                        float cmd_mv_sy = as_float(o[7] >> 32);
                        id<MTLTexture> use_depth = depth_t;
                        id<MTLTexture> use_motion = motion_t;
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
                                        (uint32_t)depth_t.width,
                                        (uint32_t)depth_t.height,
                                        (uint32_t)depth_t.width,
                                        (uint32_t)depth_t.height,
                                        isfinite(cmd_mv_sx) ? cmd_mv_sx : 1.0f,
                                        isfinite(cmd_mv_sy) ? cmd_mv_sy : 1.0f,
                                        depth_rev ? 1u : 0u,
                                        0u,
                                        1u,
                                        0u,
                                        1u,
                                        0u,
                                    };
                                    ERR_AUX_COMPUTE("aux:fg-cmd-snap");
                                    COMPUTE
                                    if (compute_dirty) {
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                        typed_read_inval_pending = 0;
                                        buf_wrote_since_tex_bar = 0;
                                    }
                                    [compute setComputePipelineState:spso];
                                    RESET_COMPUTE_CACHE();
                                    [compute setTexture:depth_t atIndex:0];
                                    [compute setTexture:motion_t atIndex:1];
                                    [compute setTexture:sd atIndex:2];
                                    [compute setTexture:sm atIndex:3];
                                    [compute setBytes:&sa length:sizeof(sa) atIndex:0];
                                    [compute dispatchThreadgroups:MTLSizeMake((depth_t.width + 15) / 16, (depth_t.height + 15) / 16, 1)
                                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                    compute_dirty = 1;
                                    use_depth = sd;
                                    use_motion = sm;
                                }
                            }
                        }
                        MTLPixelFormat uifmt = ui_t ? ui_t.pixelFormat : MTLPixelFormatInvalid;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            color_t.pixelFormat, use_depth.pixelFormat, use_motion.pixelFormat,
                            uifmt, out_t.pixelFormat,
                            use_depth.width, use_depth.height, out_t.width, out_t.height);
                        if (fg
                            && (color_t.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (use_depth.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (use_motion.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && (out_t.usage & fg.outputTextureUsage) == fg.outputTextureUsage
                            && (!ui_t || (ui_t.usage & fg.uiTextureUsage) == fg.uiTextureUsage)) {
                            FLUSH_PRE_MFX();
                            fg.colorTexture = color_t;
                            fg.prevColorTexture = prev_t;
                            fg.depthTexture = use_depth;
                            fg.motionTexture = use_motion;
                            if (ui_t) {
                                fg.uiTexture = ui_t;
                                fg.uiTextureComposited = ui_comp ? YES : NO;
                            } else {
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                            }
                            fg.outputTexture = out_t;
                            fg.motionVectorScaleX = cmd_mv_sx;
                            fg.motionVectorScaleY = cmd_mv_sy;
                            fg.jitterOffsetX = as_float(o[8] & 0xffffffffu);
                            fg.jitterOffsetY = as_float(o[8] >> 32);
                            float dt = as_float(o[9] & 0xffffffffu);
                            float near_p = as_float(o[9] >> 32);
                            float far_p = as_float(o[10] & 0xffffffffu);
                            float fov = as_float(o[10] >> 32);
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
                            WAIT_FOR_MFX_DEPS(mfx_cb);
                            [fg encodeToCommandBuffer:mfx_cb];
                            u64 mfx_fg_qseq = queue_order_event ? ++queue_order_seq : 0;
                            if (mfx_fg_qseq > 0) order_signal(mfx_cb, mfx_fg_qseq);
                            fg.colorTexture = nil;
                            fg.prevColorTexture = nil;
                            fg.depthTexture = nil;
                            fg.motionTexture = nil;
                            fg.uiTexture = nil;
                            fg.outputTexture = nil;
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                (void)fg;
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    gpu_error(done.error);
                                    if (mfx_fg_qseq > 0) order_release(mfx_fg_qseq);
                                    static _Atomic u64 fg_err_said;
                                    if (atomic_fetch_add(&fg_err_said, 1) < 8) {
                                        say_memory("a MetalFX frame interpolator GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX frame interpolator failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                        log_encoder_infos(done.error);
                                    }
                                } else {
                                    mfx_note_gpu_time(done, st_on, gprof_sb);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            START_POST_MFX_CB();
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            encoded = 1;
                        }
                    }
                }
#endif
                if (!encoded) {
                    if (color_t.pixelFormat == out_t.pixelFormat
                        && color_t.width == out_t.width && color_t.height == out_t.height) {
                        BLIT
                        [blit copyFromTexture:color_t sourceSlice:0 sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(color_t.width, color_t.height, 1)
                                    toTexture:out_t destinationSlice:0 destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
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
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    cb_wrote_buf_since_cut = 1;
                    ERR_AUX_COMPUTE("aux:clear-uav-buf");
                    COMPUTE
                    __unsafe_unretained id<MTLResource> r = OBJ(o[1]);
                    if (compute_dirty & 4) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        compute_dirty = 0;
                        typed_read_inval_pending = 0;
                        buf_wrote_since_tex_bar = 0;
                    } else if (compute_dirty & 1) {
                        [compute memoryBarrierWithResources:&r count:1];
                    }
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:(id<MTLBuffer>)r offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    GPROF_TAG(4);
                    [compute memoryBarrierWithResources:&r count:1];
                    compute_dirty |= 1;
                    compute_wrote_since_enc = 1;
                    buf_wrote_since_tex_bar = 1;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    ERR_AUX_COMPUTE("aux:clear-uav-tex");
                    COMPUTE
                    __unsafe_unretained id<MTLResource> r = OBJ(o[1]);
                    if (compute_dirty & 4) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                        compute_dirty &= ~6;
                        typed_read_inval_pending = 0;
                        buf_wrote_since_tex_bar = 0;
                    } else if (compute_dirty & 2) {
                        [compute memoryBarrierWithResources:&r count:1];
                    }
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:(id<MTLTexture>)r atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    GPROF_TAG(4);
                    [compute memoryBarrierWithResources:&r count:1];
                    compute_dirty |= 2;
                    compute_wrote_since_enc = 1;
                } else if (mode >= 13 && mode <= 18) {
                    if (!ca.w) break;
                    if (mode >= 16 && !ca.slices) ca.slices = 1;
                    u64 z = (mode >= 16) ? ca.slices : 1;
                    ERR_AUX_COMPUTE("aux:clear-uav-tex1d");
                    COMPUTE
                    __unsafe_unretained id<MTLResource> r = OBJ(o[1]);
                    if (compute_dirty & 2) [compute memoryBarrierWithResources:&r count:1];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:(id<MTLTexture>)r atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 15) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, z, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    GPROF_TAG(4);
                    [compute memoryBarrierWithResources:&r count:1];
                    compute_dirty |= 2;
                    compute_wrote_since_enc = 1;
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot < 32) cur_vb_set[rslot] = 0;
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + rslot];
                    rect_expanded_next = 1;
                }
                break;
            }
            case K_RESOLVE: {
                if (len != 7) { ok = 0; break; }
                if (!o[0] || !o[2]) break;
                END_COMPUTE
                END_BLIT
                END_RENDER
                id<MTLTexture> src_t = OBJ(o[0]);
                id<MTLTexture> dst_t = OBJ(o[2]);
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
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            copy_src = v;
                        } else {
                            break;
                        }
                    }
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:copy_src sourceSlice:sslc sourceLevel:slvl
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                    break;
                }
                if (dst_t.sampleCount != 1 || !(src_t.usage & MTLTextureUsageRenderTarget)) break;
                MTLPixelFormat fmt = o[4] ? (MTLPixelFormat)o[4] : src_t.pixelFormat;
                id<MTLTexture> src_v = src_t;
                if (src_t.pixelFormat != fmt && (src_t.usage & MTLTextureUsagePixelFormatView)) {
                    id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:fmt];
                    if (v) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        [cb_retain addObject:v];
                        src_v = v;
                    } else {
                        fmt = src_t.pixelFormat;
                    }
                } else {
                    fmt = src_t.pixelFormat;
                }
                id<MTLTexture> tmp_t = nil;
                id<MTLTexture> blit_src = nil;
                id<MTLTexture> target_dst = dst_t;
                NSUInteger target_lvl = dlvl, target_slc = dslc;
                int direct_ok = ((dst_t.usage & MTLTextureUsageRenderTarget) != 0) && (sw == dw && sh == dh);
                if (direct_ok && dst_t.pixelFormat != fmt) {
                    if (dst_t.usage & MTLTextureUsagePixelFormatView) {
                        id<MTLTexture> v = [dst_t newTextureViewWithPixelFormat:fmt];
                        if (v) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            target_dst = v;
                        } else {
                            direct_ok = 0;
                        }
                    } else {
                        direct_ok = 0;
                    }
                }
                if (!direct_ok) {
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                                  width:sw height:sh mipmapped:NO];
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
                    target_dst = tmp_t;
                    target_lvl = 0;
                    target_slc = 0;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                if (o[5] & 1) {
                    rpd.depthAttachment.texture = src_v;
                    rpd.depthAttachment.level = slvl;
                    rpd.depthAttachment.slice = sslc;
                    rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    rpd.depthAttachment.resolveTexture = target_dst;
                    rpd.depthAttachment.resolveLevel = target_lvl;
                    rpd.depthAttachment.resolveSlice = target_slc;
                    rpd.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                    rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rpd.colorAttachments[0].texture = src_v;
                    rpd.colorAttachments[0].level = slvl;
                    rpd.colorAttachments[0].slice = sslc;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    rpd.colorAttachments[0].resolveTexture = target_dst;
                    rpd.colorAttachments[0].resolveLevel = target_lvl;
                    rpd.colorAttachments[0].resolveSlice = target_slc;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                if (gprof_sb && gprof_nsamp + 4 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) {
                    rpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(o[5] & 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)sw, .rh = (uint16_t)sh, .disps = 0, .cpipe = 0,
                    };
                    gprof_nsamp += 4;
                } else if (gprof_sb) {
                    atomic_fetch_add(&gprof_dropped, 1);
                }
                id<MTLRenderCommandEncoder> renc = [commands renderCommandEncoderWithDescriptor:rpd];
                if (!renc) { ok = 0; break; }
                if (__builtin_expect(err_info > 0, 0)) {
                    renc.label = [NSString stringWithFormat:@"resolve#%llu(%lux%lu)",
                                  (unsigned long long)(st_renc + 1), (unsigned long)sw, (unsigned long)sh];
                }
                if (cb_fence_armed) [renc waitForFence:q_fence beforeStages:ALL_RENDER];
                if (rfence_armed) [renc waitForFence:rfence beforeStages:ALL_RENDER];
                [renc updateFence:q_fence afterStages:ALL_RENDER];
                [renc endEncoding];
                cb_fence_armed = 1;
                rfence_armed = 0;
                render_barrier_pending = 0;
                st_renc++;
                cb_encoded = 1;
                cb_wrote_buf_since_cut = 1;
                if (blit_src) {
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:blit_src sourceSlice:0 sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                }
                break;
            }
            default:
                ok = 0;
            }
            if (__builtin_expect(st_on >= 2, 0)) {
                u64 ec_now = mach_absolute_time();
                u64 ec_dt = ec_now - ec_prev;
                ec_prev = ec_now;
                switch (kind) {
                case K_PASS: case K_END_PASS: ec_pass += ec_dt; break;
                case K_DISPATCH: ec_comp += ec_dt; break;
                case K_INDIRECT: if (o[0] == 2) ec_comp += ec_dt; else ec_draw += ec_dt; break;
                case K_BARRIER: ec_bar += ec_dt; break;
                case K_DRAW: case K_DRAW_INDEXED: case K_DRAW_GEOMETRY: case K_DRAW_MESH: ec_draw += ec_dt; break;
                case K_ARGS: case K_RENDER_PIPELINE: case K_VERTEX_BUFFERS: case K_RASTER:
                case K_VIEWPORTS: case K_SCISSORS: case K_BLEND_COLOR: case K_STENCIL_REF: ec_args += ec_dt; break;
                default: ec_other += ec_dt; break;
                }
            }
            if (!ok) break;
            at += len;
        }
        DBG_MARK(6, at, 0, 0);
        int fail_render = !ok && (render != nil), fail_compute = !ok && (compute != nil), fail_cb = !ok && (commands != nil);
        END_COMPUTE
        END_BLIT
        END_RENDER
        free(clamped_at); clamped_at = NULL;
        free(rect_offs); rect_offs = NULL;
        free(mesh_run_len); mesh_run_len = NULL;
        free(mesh_run_end); mesh_run_end = NULL;
        free(mesh_run_k_end); mesh_run_k_end = NULL;
        free(mesh_run_final); mesh_run_final = NULL;
#undef GPROF_SPLIT_COMPUTE
#undef ERR_AUX_COMPUTE
#undef GPROF_DISP
#undef GPROF_CPIPE
#undef GPROF_TAG
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef FLUSH_TYPED_READ_INVAL
#undef END_BLIT
#undef END_RENDER
#undef START_POST_MFX_CB
#undef WAIT_FOR_MFX_DEPS
#undef FLUSH_PRE_MFX
#undef FG_SNAP_RUN
#undef FLUSH_RESIDENCY
#undef COMPUTE
#undef BLIT
        if (!ok) {
            u64 fh = (at < a->words) ? w[at] : 0;
            u64 fk = fh & 0xffff, fl = (fh >> 16) & 0xffff;
            static _Atomic u64 decode_err_n;
            if (atomic_fetch_add(&decode_err_n, 1) < 16) {
                u64 fo0 = (at + 1 < a->words) ? w[at + 1] : 0;
                u64 fo1 = (at + 2 < a->words) ? w[at + 2] : 0;
                u64 fo2 = (at + 3 < a->words) ? w[at + 3] : 0;
                fprintf(stderr, "macbox_metal: submit decode failed async=%d word=%llu/%llu hdr=0x%llx (kind=%llu len=%llu) o=[0x%llx, 0x%llx, 0x%llx] render=%d compute=%d cb=%d sub=%d\n",
                        use_compute, at, a->words, fh, fk, fl, fo0, fo1, fo2, fail_render, fail_compute, fail_cb, sub_cb_committed);
                fflush(stderr);
            }
            if (!sub_cb_committed) {
                atomic_store_explicit(&rt_event_waited, saved_rt_event_waited, memory_order_release);
                for (int di = 0; di < detile_used_n; di++) detile_ring_serial[detile_used_slots[di]] = 0;
                for (int ji = 0; ji < detile_jobs_used_n; ji++) detile_jobs_serial[detile_jobs_used_slots[ji]] = 0;
            } else {
                if (scratch_slot >= 0) scratch_serial[scratch_slot] = last_serial + 1;
                if (tlab_slot >= 0) { tlab_buf[tlab_slot] = nil; tlab_serial[tlab_slot] = 0; }
                if (rect_slot >= 0) { rect_ring_buf[rect_slot] = nil; rect_ring_serial[rect_slot] = 0; }
                if (depth_slot >= 0) { depth_ring_buf[depth_slot] = nil; depth_ring_serial[depth_slot] = 0; }
            }
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            free(gprof_recs); gprof_recs = NULL;
            if (gprof_slot >= 0) { atomic_store(&gprof_ring_busy[gprof_slot], 0); gprof_slot = -1; }
            gprof_handed_off = 1;
            a->bad = at;
            a->serial = 0xDEAD000100000000ull
                | (((u64)((fail_render << 3) | (fail_compute << 2) | (fail_cb << 1) | (sub_cb_committed ? 1 : 0)) & 0xffull) << 24)
                | ((fl & 0xffull) << 16)
                | (fk & 0xffffull);
            if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
            return 0;
        }
        DBG_MARK(8, at, 0, 0);
        commit_residency_added(st_on, &st_rcom, &st_rcom_ns, &st_r_ns, &st_rw_ns, &st_rr_ns);
        if (detile_overflow) {
            [detile_overflow commit];
            [detile_overflow requestResidency];
            detile_overflow_requested = 1;
            [commands useResidencySet:detile_overflow];
        }
        if (st_on) {
            gstats.cbs += 1 + st_extra_cbs;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.render_pipelined += st_rpipe;
            gstats.render_merged += st_rmerge;
            gstats.color_folds += st_cfold;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_c_u1 += st_icu1;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.ind_geometry += st_igeom;
            gstats.ind_mesh += st_imesh;
            gstats.icb_batches += st_icb_batches;
            gstats.mesh_calls += st_mesh_calls;
            gstats.mesh_single += st_mesh_single;
            gstats.icb_slots += st_icb_slots;
            gstats.fence_runs += st_fence_runs;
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
            if (st_on >= 2) {
                ec_other += mach_absolute_time() - ec_prev;
                gstats.enc_pre_ticks += ec_pre;
                gstats.enc_pass_ticks += ec_pass;
                gstats.enc_comp_ticks += ec_comp;
                gstats.enc_bar_ticks += ec_bar;
                gstats.enc_draw_ticks += ec_draw;
                gstats.enc_args_ticks += ec_args;
                gstats.enc_other_ticks += ec_other;
            }
        }
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rect_slot >= 0) rect_ring_serial[rect_slot] = serial;
        if (depth_slot >= 0) depth_ring_serial[depth_slot] = serial;
        struct gprof_rec *recs_heap = NULL;
        if (gprof_sb && gprof_recs && gprof_rc > 0 && gprof_nsamp > 0) {
            recs_heap = gprof_recs;
            gprof_recs = NULL;
        } else {
            free(gprof_recs);
            gprof_recs = NULL;
        }
        if (gprof_slot >= 0 && !recs_heap) {
            atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        gprof_handed_off = 1;
        u64 recs_count = recs_heap ? gprof_rc : 0;
        u64 nsamp_cap = recs_heap ? gprof_nsamp : 0;
        if (gpu_dead()) {
            if (detile_overflow_requested) [detile_overflow endResidency];
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            mark_serial_done(serial);
            if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
            a->serial = serial;
            a->ok = 1;
            return 0;
        }
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        if (use_compute) {
            [commands encodeSignalEvent:compute_event value:serial];
        } else {
            [commands encodeSignalEvent:event value:serial];
        }
        u64 qseq = (!use_compute && queue_order_event) ? ++queue_order_seq : 0;
        u64 cseq = (use_compute && compute_order_event) ? ++compute_order_seq : 0;
        if (qseq > 0) order_signal(commands, qseq);
        if (cseq > 0) compute_order_signal(commands, cseq);
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch, TLAB, rect-expand, depth-sync, and transient view objects alive until the GPU finishes.
            (void)scratch;
            (void)mesh_icb;
            if (mesh_samples && done.status == MTLCommandBufferStatusCompleted)
                report_mesh_activity(scratch, mesh_samples);
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            (void)detile_keep;
            if (detile_overflow) [detile_overflow endResidency];
            (void)cb_retain;
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            if (done.status == MTLCommandBufferStatusError) {
                if (error_word) atomic_fetch_add(error_word, 1);
                report_error(done, serial);
                bump_shared_event(use_compute ? compute_event : event, serial);
                if (qseq > 0) order_release(qseq);
                if (cseq > 0) compute_order_release(cseq);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                atomic_fetch_add(gpu_word, cb_ns);
                if (gprof_sb && recs_heap) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                if (st_on) note_gpu_gap(done, "serial", serial, committed, prev_committed);
            }
            if (gprof_sb && recs_heap) {
                if (done.status == MTLCommandBufferStatusCompleted && nsamp_cap > 0) {
                    NSData *resolved = [gprof_sb resolveCounterRange:NSMakeRange(0, (NSUInteger)nsamp_cap)];
                    if (resolved && resolved.length >= nsamp_cap * sizeof(MTLCounterResultTimestamp)) {
                        const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)resolved.bytes;
                        u64 loc[GPROF_BUCKETS] = {0};
                        struct gprof_chot lchot[512];
                        struct gprof_rhot lrhot[32];
                        u64 lcn = 0, lrn = 0;
                        for (u64 ri = 0; ri < recs_count; ri++) {
                            struct gprof_rec rec = recs_heap[ri];
                            if (rec.kind == 0) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    u64 dt = a1 - a0;
                                    int b = GPROF_COMP_AUX;
                                    if ((rec.flags & 3) == 3) b = GPROF_COMP_MIX;
                                    else if (rec.flags & 1) b = GPROF_COMP_TITLE;
                                    else if (rec.flags & 2) b = GPROF_COMP_CLAMP;
                                    loc[b] += dt;
                                    if (rec.cpipe) {
                                        u64 found = lcn;
                                        for (u64 ci = 0; ci < lcn; ci++) if (lchot[ci].cpipe == rec.cpipe) { found = ci; break; }
                                        if (found < lcn) { lchot[found].ticks += dt; lchot[found].encs++; lchot[found].disps += rec.disps; }
                                        else if (lcn < 512) lchot[lcn++] = (struct gprof_chot){ rec.cpipe, dt, 1, rec.disps };
                                    }
                                }
                            } else if (rec.kind == 1) {
                                u64 v0 = ts[rec.s0].timestamp, v1 = ts[rec.s1].timestamp;
                                u64 f0 = ts[rec.s2].timestamp, f1 = ts[rec.s3].timestamp;
                                int v_ok = (v0 != 0 && v1 != 0 && v0 != MTLCounterErrorValue && v1 != MTLCounterErrorValue
                                            && v0 >= gprof_min_ts && v1 >= v0);
                                int f_ok = (f0 != 0 && f1 != 0 && f0 != MTLCounterErrorValue && f1 != MTLCounterErrorValue
                                            && f0 >= gprof_min_ts && f1 >= f0);
                                if (v_ok) loc[GPROF_REND_VTX] += (v1 - v0);
                                if (f_ok) loc[GPROF_REND_FRAG] += (f1 - f0);
                                u64 span = 0;
                                if (v_ok && f_ok) {
                                    u64 lo = v0 < f0 ? v0 : f0;
                                    u64 hi = v1 > f1 ? v1 : f1;
                                    if (hi >= lo) span = hi - lo;
                                } else if (v_ok) span = v1 - v0;
                                else if (f_ok) span = f1 - f0;
                                uint16_t d_only = (uint16_t)(rec.flags & RPROF_DEPTH);
                                loc[d_only ? GPROF_REND_DEPTH : GPROF_REND_COLOR] += span;
                                if (!d_only) {
                                    // Count a mixed pass once, with indirect taking priority.
                                    int bucket = (rec.flags & RPROF_INDIRECT) ? GPROF_COLOR_INDIRECT
                                               : (rec.flags & RPROF_MESH) ? GPROF_COLOR_MESH
                                               : (rec.flags & RPROF_DIRECT) ? GPROF_COLOR_DIRECT
                                               : GPROF_COLOR_OTHER;
                                    loc[bucket] += span;
                                }
                                if (span && rec.rw && rec.rh) {
                                    u64 found = lrn;
                                    for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                        if (lrhot[ri2].w == rec.rw && lrhot[ri2].h == rec.rh && lrhot[ri2].depth_only == d_only) {
                                            found = ri2; break;
                                        }
                                    }
                                    if (found < lrn) { lrhot[found].ticks += span; lrhot[found].encs++; }
                                    else if (lrn < 32) lrhot[lrn++] = (struct gprof_rhot){ rec.rw, rec.rh, d_only, span, 1 };
                                }
                            } else if (rec.kind == 2) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    loc[(rec.flags & 1) ? GPROF_BLIT_SDEPTH : GPROF_BLIT_OTHER] += (a1 - a0);
                                }
                            }
                        }
                        for (int b = 0; b < GPROF_CB_WALL_NS; b++) {
                            if (loc[b]) atomic_fetch_add(&gprof_accum[b], loc[b]);
                        }
                        if (lcn || lrn) {
                            os_unfair_lock_lock(&gprof_hot_lock);
                            for (u64 ci = 0; ci < lcn; ci++) {
                                u64 f2 = gprof_chot_n;
                                for (u64 g = 0; g < gprof_chot_n; g++) if (gprof_chot_tab[g].cpipe == lchot[ci].cpipe) { f2 = g; break; }
                                if (f2 < gprof_chot_n) {
                                    gprof_chot_tab[f2].ticks += lchot[ci].ticks;
                                    gprof_chot_tab[f2].encs += lchot[ci].encs;
                                    gprof_chot_tab[f2].disps += lchot[ci].disps;
                                }
                                else if (gprof_chot_n < GPROF_CHOT_MAX) gprof_chot_tab[gprof_chot_n++] = lchot[ci];
                            }
                            for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                u64 f2 = gprof_rhot_n;
                                for (u64 g = 0; g < gprof_rhot_n; g++) {
                                    if (gprof_rhot_tab[g].w == lrhot[ri2].w && gprof_rhot_tab[g].h == lrhot[ri2].h && gprof_rhot_tab[g].depth_only == lrhot[ri2].depth_only) {
                                        f2 = g; break;
                                    }
                                }
                                if (f2 < gprof_rhot_n) { gprof_rhot_tab[f2].ticks += lrhot[ri2].ticks; gprof_rhot_tab[f2].encs += lrhot[ri2].encs; }
                                else if (gprof_rhot_n < GPROF_RHOT_MAX) gprof_rhot_tab[gprof_rhot_n++] = lrhot[ri2];
                            }
                            os_unfair_lock_unlock(&gprof_hot_lock);
                        }
                    }
                }
                free(recs_heap);
                if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            }
            mark_serial_done(serial);
        }];
        attach_residency(commands);
        DBG_MARK(9, at, 0, 0);
        u64 sub_pre_commit_ns = sub_enter_ns ? now_ns() : 0;
        [commands commit];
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
            u64 sub_done_ns = now_ns();
            u64 sub_tot = sub_done_ns - sub_enter_ns;
            if (sub_tot >= 50000000ull) {
                fprintf(stderr,
                        "macbox_metal: slow_submit serial=%llu total=%.1fms (lock=%.1fms enc=%.1fms res=%.1fms[r=%.1f rw=%.1f rr=%.1f] commit=%.1fms words=%llu)\n",
                        serial, sub_tot * 1e-6, (sub_locked_ns - sub_enter_ns) * 1e-6,
                        (sub_pre_commit_ns - sub_locked_ns) * 1e-6, st_rcom_ns * 1e-6,
                        st_r_ns * 1e-6, st_rw_ns * 1e-6, st_rr_ns * 1e-6,
                        (sub_done_ns - sub_pre_commit_ns) * 1e-6, a->words);
            }
        }
        if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
        a->serial = serial;
        a->ok = 1;
        } @catch (NSException *ex) {
            if (detile_overflow_requested) [detile_overflow endResidency];
            NSArray<NSString *> *syms = ex.callStackSymbols;
            fprintf(stderr, "macbox_metal: submit NSException async=%d step=%llu word=%llu/%llu kind=%llu len=%llu name=%s reason=%s\n",
                    use_compute, dbg_step, dbg_at, a->words, dbg_kind, dbg_len,
                    ex.name.UTF8String ?: "?", ex.reason.UTF8String ?: "?");
            for (NSUInteger si = 0; si < syms.count && si < 6; si++) {
                fprintf(stderr, "  #%lu %s\n", (unsigned long)si, syms[si].UTF8String ?: "?");
            }
            fflush(stderr);
            @try { if (compute) [compute endEncoding]; } @catch (id _e) {}
            @try { if (blit) [blit endEncoding]; } @catch (id _e) {}
            @try { if (render) [render endEncoding]; } @catch (id _e) {}
            compute = nil; blit = nil; render = nil;
            if (!sub_cb_committed) {
                atomic_store_explicit(&rt_event_waited, saved_rt_event_waited, memory_order_release);
                for (int di = 0; di < detile_used_n; di++) detile_ring_serial[detile_used_slots[di]] = 0;
                for (int ji = 0; ji < detile_jobs_used_n; ji++) detile_jobs_serial[detile_jobs_used_slots[ji]] = 0;
            } else {
                if (scratch_slot >= 0) scratch_serial[scratch_slot] = last_serial + 1;
                if (tlab_slot >= 0) { tlab_buf[tlab_slot] = nil; tlab_serial[tlab_slot] = 0; }
                if (rect_slot >= 0) { rect_ring_buf[rect_slot] = nil; rect_ring_serial[rect_slot] = 0; }
                if (depth_slot >= 0) { depth_ring_buf[depth_slot] = nil; depth_ring_serial[depth_slot] = 0; }
            }
            if (!gprof_handed_off) {
                if (gprof_recs) { free(gprof_recs); gprof_recs = NULL; }
                if (gprof_slot >= 0) { atomic_store(&gprof_ring_busy[gprof_slot], 0); gprof_slot = -1; }
            }
            if (clamped_at) { free(clamped_at); clamped_at = NULL; }
            if (rect_offs) { free(rect_offs); rect_offs = NULL; }
            for (id<MTLAllocation> al in cb_unresident) unmake_resident(al);
            a->bad = dbg_at;
            a->ok = 0;
            a->serial = 0xDEAD000200000000ull
                | ((dbg_step & 0xffull) << 24)
                | ((dbg_len & 0xffull) << 16)
                | (dbg_kind & 0xffffull);
            if (locked) { locked = 0; pthread_mutex_unlock(&submit_lock); }
            return 0;
        }
#undef DBG_MARK
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        if (gpu_dead()) {
            mark_serial_done(a->serial);
            a->done = a->serial;
            return 0;
        }
        pthread_mutex_lock(&submit_lock);
        u64 d_target = a->serial < last_direct_serial ? a->serial : last_direct_serial;
        u64 compute_at_wait = last_compute_serial;
        u64 c_target = a->serial < compute_at_wait ? a->serial : compute_at_wait;
        pthread_mutex_unlock(&submit_lock);
        if (d_target > 0) {
            [event waitUntilSignaledValue:d_target timeoutMS:a->timeout_ms];
        }
        if (compute_event && c_target > 0) {
            [compute_event waitUntilSignaledValue:c_target timeoutMS:a->timeout_ms];
        }
        u64 wait_goal = d_target > c_target ? d_target : c_target;
        u64 cur = completed_serial();
        if (compute_at_wait > 0 && cur < wait_goal && a->timeout_ms > 0
            && (d_target == 0 || event.signaledValue >= d_target)
            && (c_target == 0 || !compute_event || compute_event.signaledValue >= c_target)) {
            u64 deadline = now_ns() + a->timeout_ms * 1000000ull;
            while (cur < wait_goal && now_ns() < deadline && !gpu_dead()) {
                usleep(100);
                cur = completed_serial();
            }
        }
        u64 ev_val = event.signaledValue;
        a->done = (compute_at_wait > 0) ? cur : (cur > ev_val ? cur : ev_val);
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps), streamed large textures (32 MiB heaps), and small/trimmed textures
// (<= 256 KiB in 8 MiB heaps) so small textures never pin or fragment 32 MiB heaps.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *tex_heaps_small;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps_small;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger TEX_HEAP_BYTES = 8ull << 20;
static const NSUInteger TEX_SMALL_HEAP_BYTES = 4ull << 20;
static const NSUInteger TEX_SMALL_MAX_ALLOC = 512ull << 10;
static const NSUInteger RT_HEAP_BYTES = 8ull << 20;
static const NSUInteger RT_SMALL_HEAP_BYTES = 2ull << 20;
static const NSUInteger RT_SMALL_MAX_ALLOC = 512ull << 10;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p)
{
    if (!pool) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            if (pool.count > keep) {
                u64 sz = (u64)eh.allocatedSize;
                atomic_fetch_sub(cnt_p, 1);
                atomic_fetch_sub(bytes_p, sz);
                unmake_resident(eh);
                [pool removeObjectAtIndex:(NSUInteger)k];
            } else {
                // Mark kept spare empty heaps volatile so macOS can reclaim their
                // backing pages immediately under memory pressure on 16 GiB Macs.
                [eh setPurgeableState:MTLPurgeableStateVolatile];
            }
        }
    }
}

static void tex_heap_used_bytes(u64 *th_out, u64 *rh_out)
{
    u64 th = 0, rh = 0;
    os_unfair_lock_lock(&tex_heap_lock);
    for (id<MTLHeap> h in tex_heaps) th += (u64)h.usedSize;
    for (id<MTLHeap> h in tex_heaps_small) th += (u64)h.usedSize;
    for (id<MTLHeap> h in rt_heaps) rh += (u64)h.usedSize;
    for (id<MTLHeap> h in rt_heaps_small) rh += (u64)h.usedSize;
    os_unfair_lock_unlock(&tex_heap_lock);
    *th_out = th;
    *rh_out = rh;
}

static void heap_pool_usage(u64 used[3], u64 size[3])
{
    for (int k = 0; k < 3; k++) used[k] = size[k] = 0;
    os_unfair_lock_lock(&tex_heap_lock);
    for (id<MTLHeap> h in tex_heaps) { used[0] += (u64)h.usedSize; size[0] += (u64)h.allocatedSize; }
    for (id<MTLHeap> h in tex_heaps_small) { used[0] += (u64)h.usedSize; size[0] += (u64)h.allocatedSize; }
    for (id<MTLHeap> h in rt_heaps) { used[1] += (u64)h.usedSize; size[1] += (u64)h.allocatedSize; }
    for (id<MTLHeap> h in rt_heaps_small) { used[1] += (u64)h.usedSize; size[1] += (u64)h.allocatedSize; }
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    for (id<MTLHeap> h in buf_heaps) { used[2] += (u64)h.usedSize; size[2] += (u64)h.allocatedSize; }
    os_unfair_lock_unlock(&buf_heap_lock);
}

// Memory policy: `MACBOX_METAL_BUDGET_GB` overrides the automatic pressure cap
// (default `min(70% recommendedMaxWorkingSetSize, 24 GiB)` so 48–64+ GiB Macs
// prune empty heaps before macOS IOGPU unwire/rewire stalls; `off`/`0` disables).
static double metal_budget_gb(void)
{
    static double cached = -2.0;
    if (cached == -2.0) {
        const char *e = getenv("MACBOX_METAL_BUDGET_GB");
        if (!e || !e[0]) {
            cached = 0.0;
        } else if (strcasecmp(e, "off") == 0 || strcmp(e, "0") == 0) {
            cached = -1.0;
        } else {
            char *end = NULL;
            double v = strtod(e, &end);
            if (end && end != e && isfinite(v) && v > 0.0) cached = v;
            else if (end && end != e && v == 0.0) cached = -1.0;
            else cached = 0.0;
        }
    }
    return cached;
}

// What the device allocated for us beyond title memory. currentAllocatedSize
// counts a buffer wrapping memory without a copy (title memory, physical
// sections) at its whole length, written or not, and evicting textures
// cannot lower it: measured against the budget, it would keep the pressure
// on while the RAM it stands for is mostly never touched.
static u64 metal_owned_bytes(void)
{
    if (!device) return 0;
    u64 alloc = (u64)device.currentAllocatedSize;
    u64 wrapped = atomic_load(&res_wrap_bytes) + atomic_load(&res_od_bytes);
    return alloc > wrapped ? alloc - wrapped : 0;
}

// The RAM macOS charges the process for: the written pages of title memory
// and every GPU allocation, which the owned bytes above leave out in part.
static u64 phys_footprint_bytes(void)
{
    task_vm_info_data_t vm;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &n) != KERN_SUCCESS) return 0;
    return (u64)vm.phys_footprint;
}

// Kept in step with `under_memory_pressure` (`metal/texture.rs`).
static int metal_over_budget(void)
{
    if (!device) return 0;
    double b = metal_budget_gb();
    if (b < 0.0) return 0;
    u64 owned = metal_owned_bytes();
    if (b > 0.0) return (double)owned >= b * 1073741824.0;
    u64 ws = (u64)device.recommendedMaxWorkingSetSize;
    if (ws == 0) return 0;
    u64 cap = (ws * 7) / 10;
    const u64 max_def = 24ull << 30;
    if (cap > max_def) cap = max_def;
    return owned >= cap || phys_footprint_bytes() >= ws;
}

static void prune_empty_tex_heaps(void)
{
    u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
    NSUInteger keep_tex = ((ws > 0 && ws <= (14ull << 30)) || metal_over_budget()) ? 0 : 1;
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, keep_tex, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(tex_heaps_small, 0, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(rt_heaps, 0, &res_rh_cnt, &res_rh_bytes);
    prune_heap_pool_locked(rt_heaps_small, 0, &res_rh_cnt, &res_rh_bytes);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 0, &res_bh_cnt, &res_bh_bytes);
    os_unfair_lock_unlock(&buf_heap_lock);
}

static int tight_heaps(void)
{
    static int cached;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("MACBOX_TIGHT_HEAPS");
        cached = (e && e[0] == '1') ? 1 : 0;
    });
    return cached;
}

// Textures the GPU writes (render targets, shader writes) get allocations of
// their own: a heap gives a freed texture's range to the next texture, and a
// write still bound to the freed one then lands in that texture.
// `MACBOX_METAL_WRITABLE_TEX_HEAPS=1` puts them in heaps again.
static int writable_tex_heaps(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("MACBOX_METAL_WRITABLE_TEX_HEAPS");
        cached = (e && e[0] == '1') ? 1 : 0;
    }
    return cached;
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    if (!writable_tex_heaps() && (d.usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) != 0) return nil;
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    // Under MACBOX_TIGHT_HEAPS=1, keep 2 MiB small-texture heap packing for
    // <=512 KiB textures (avoiding 16 KiB/texture page padding & residency bloat),
    // while allocating large (>512 KiB) textures/RTs standalone so eviction
    // returns their wired pages to macOS immediately.
    if (tight_heaps() && sa.size > TEX_SMALL_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    int is_rt_small = is_rt && sa.size <= RT_SMALL_MAX_ALLOC;
    int is_small = !is_rt && sa.size <= TEX_SMALL_MAX_ALLOC;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!tex_heaps_small) tex_heaps_small = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    if (!rt_heaps_small) rt_heaps_small = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt
        ? (is_rt_small ? rt_heaps_small : rt_heaps)
        : (is_small ? tex_heaps_small : tex_heaps);
    int compact_heaps = device && device.recommendedMaxWorkingSetSize <= (20ull << 30);
    NSUInteger rt_sz = is_rt_small ? RT_SMALL_HEAP_BYTES : (compact_heaps ? (4ull << 20) : RT_HEAP_BYTES);
    NSUInteger tex_sz = is_small
        ? (compact_heaps ? (2ull << 20) : TEX_SMALL_HEAP_BYTES)
        : (compact_heaps ? (4ull << 20) : TEX_HEAP_BYTES);
    NSUInteger heap_bytes = is_rt ? rt_sz : tex_sz;
    id<MTLTexture> t = nil;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < pool.count; ) {
        id<MTLHeap> h = pool[k];
        if (h.usedSize == 0) {
            if ([h setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty) {
                // OS reclaimed this spare volatile heap under memory pressure; drop it.
                u64 sz = (u64)h.allocatedSize;
                atomic_fetch_sub(is_rt ? &res_rh_cnt : &res_th_cnt, 1);
                atomic_fetch_sub(is_rt ? &res_rh_bytes : &res_th_bytes, sz);
                unmake_resident(h);
                [pool removeObjectAtIndex:k];
                continue;
            }
        }
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
        k++;
    }
    int new_tex_heap = 0;
    if (!t) {
        prune_heap_pool_locked(pool, is_rt ? 1 : (is_small ? 1 : 2), is_rt ? &res_rh_cnt : &res_th_cnt, is_rt ? &res_rh_bytes : &res_th_bytes);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        NSUInteger req_sz = sa.size > heap_bytes ? sa.size : heap_bytes;
        // Round MTLHeap.size up to a 16 KiB multiple to match Apple Silicon
        // physical page granularity under Rosetta 2.
        hd.size = (req_sz + 16383ull) & ~16383ull;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            new_tex_heap = 1;
            if (is_rt) {
                atomic_fetch_add(&res_rh_cnt, 1);
                atomic_fetch_add(&res_rh_bytes, (u64)h.allocatedSize);
            } else {
                atomic_fetch_add(&res_th_cnt, 1);
                atomic_fetch_add(&res_th_bytes, (u64)h.allocatedSize);
            }
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    if (new_tex_heap) commit_residency_added_now();
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id; };

static int format_supports_shader_atomic(MTLPixelFormat fmt)
{
    if (fmt == MTLPixelFormatR32Uint || fmt == MTLPixelFormatR32Sint) return 1;
    if (gpu_family >= 1009 && (fmt == MTLPixelFormatRG32Uint || fmt == MTLPixelFormatRG32Sint)) return 1;
    return 0;
}

static inline int is_depth_stencil_format(MTLPixelFormat fmt)
{
    switch (fmt) {
    case MTLPixelFormatDepth16Unorm:
    case MTLPixelFormatDepth32Float:
    case MTLPixelFormatStencil8:
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatX32_Stencil8:
        return 1;
    default:
        return 0;
    }
}

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        MTLTextureUsage u = (MTLTextureUsage)a->usage;
        const MTLTextureUsage kAtomic = (MTLTextureUsage)0x20;
        if (u & kAtomic) {
            int ok_atomic = 0;
            if (@available(macOS 14.0, *)) {
                ok_atomic = d.sampleCount == 1
                    && d.textureType != MTLTextureTypeTextureBuffer
                    && format_supports_shader_atomic(d.pixelFormat);
            }
            if (!ok_atomic) u &= ~kAtomic;
        }
        d.usage = u;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        // Keep persistent depth/stencil textures on dedicated device allocations
        // rather than MTLHeap pools to avoid Metal driver stability issues.
        if (a->storage == MTLStorageModePrivate && !is_depth_stencil_format(d.pixelFormat)) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t && (d.usage & kAtomic)) {
            static _Atomic uint32_t atomic_fb_warn = 0;
            if (atomic_fetch_add(&atomic_fb_warn, 1) < 8) {
                fprintf(stderr, "macbox_metal: make_texture rejected ShaderAtomic fmt=%lu type=%lu %lux%lu; retrying without\n",
                        (unsigned long)d.pixelFormat, (unsigned long)d.textureType,
                        (unsigned long)d.width, (unsigned long)d.height);
            }
            d.usage &= ~kAtomic;
            t = [device newTextureWithDescriptor:d];
        }
        if (!t) return 0;
        if (!pooled) {
            make_resident(t);
            commit_residency_added_now();
            atomic_fetch_add(&res_stex_cnt, 1);
            atomic_fetch_add(&res_stex_bytes, (u64)t.allocatedSize);
        }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id, reduction; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        // Min/max filtering (depth pyramids); macOS 26 and later.
        // Use objc_msgSend so the bridge still builds against macOS 15 SDKs
        // where MTLSamplerReductionMode / reductionMode are not declared.
        if (a->reduction) {
            if (@available(macOS 26.0, *)) {
                SEL sel = @selector(setReductionMode:);
                if ([d respondsToSelector:sel]) {
                    ((void (*)(id, SEL, NSUInteger))objc_msgSend)(d, sel, (NSUInteger)a->reduction);
                }
            }
        }
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        if (!t) return 0;
        id<MTLTexture> v = nil;
        if (!a->swizzle && (MTLPixelFormat)a->format == t.pixelFormat && (MTLTextureType)a->type == t.textureType) {
            v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                          levels:NSMakeRange(a->level, a->levels)
                                          slices:NSMakeRange(a->slice, a->slices)];
        } else {
            if ((t.usage & MTLTextureUsagePixelFormatView) == 0) {
                static _Atomic u64 logged = 0;
                if (atomic_fetch_add(&logged, 1) < 8)
                    fprintf(stderr, "macbox_metal: refusing texture view without PixelFormatView (src fmt=%lu type=%lu -> view fmt=%llu type=%llu swz=%#llx)\n",
                            (unsigned long)t.pixelFormat, (unsigned long)t.textureType, a->format, a->type, a->swizzle);
                return 0;
            }
            MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
            if (a->swizzle)
                s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
            v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                          levels:NSMakeRange(a->level, a->levels)
                                          slices:NSMakeRange(a->slice, a->slices)
                                         swizzle:s];
        }
        if (!v) return 0;
        // An argument buffer names the view itself by resource ID.
        make_resident(v);
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        const MTLTextureUsage kAtomic = (MTLTextureUsage)0x20;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            if (@available(macOS 14.0, *)) {
                if (format_supports_shader_atomic((MTLPixelFormat)a->format)) {
                    usage |= kAtomic;
                }
            }
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & kAtomic)) {
            static _Atomic uint32_t bv_atomic_fb = 0;
            if (atomic_fetch_add(&bv_atomic_fb, 1) < 8) {
                fprintf(stderr, "macbox_metal: make_buffer_view rejected ShaderAtomic fmt=%llu width=%llu; retrying without\n",
                        a->format, a->width);
            }
            usage &= ~kAtomic;
            d.usage = usage;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        // An argument buffer names the typed buffer view itself by resource ID.
        make_resident(t);
        commit_residency_added_now();
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES_TIGHT = 8ull << 20;
static const NSUInteger BUF_HEAP_BYTES_DEFAULT = 64ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed unless
// `flags & 1`, for overwrite-only staging/copy buffers) for backing a
// physical-page section or staging chunk, made resident (directly or via its heap).
struct new_buffer_args { u64 len, flags, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        int no_resident = (a->flags & 2) != 0;
        // `flags & 4`: pages on demand. newBufferWithLength takes its whole
        // length from the machine at once, touched or not; anonymous memory
        // wrapped without a copy costs only the pages something writes, so
        // a large XMem physical section the title fills gradually does not
        // claim all of its RAM up front. Fresh anonymous pages read as zero.
        if (a->flags & 4) {
            if ((a->len & 0x3fffull) != 0) return 0;
            size_t len = (size_t)a->len;
            void *mem = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (mem == MAP_FAILED) return 0;
            b = [device newBufferWithBytesNoCopy:mem length:len options:opts
                                     deallocator:^(void *at, NSUInteger n) { munmap(at, n); }];
            if (!b) {
                munmap(mem, len);
                return 0;
            }
            b.label = ON_DEMAND_LABEL;
            if (!no_resident) {
                make_resident(b);
                commit_residency_added_now();
            }
            atomic_fetch_add(&res_od_cnt, 1);
            atomic_fetch_add(&res_od_bytes, (u64)b.allocatedSize);
            a->handle = hand_out(b);
            a->gpu = b.gpuAddress;
            a->cpu = (u64)(uintptr_t)b.contents;
            a->ok = 1;
            return 0;
        }
        // Suballocate 64 KiB-multiple sections up to 32 MiB from shared heaps
        // (64 MiB default, 8 MiB under tight_heaps); verify 16 KiB page
        // alignment required by mach_vm_remap. Lazy-resident physical chunks
        // (`flags & 2`) bypass shared heaps so they stay unresident until GPU touch.
        const NSUInteger buf_heap_bytes = tight_heaps() ? BUF_HEAP_BYTES_TIGHT : BUF_HEAP_BYTES_DEFAULT;
        if (!no_resident && a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= buf_heap_bytes) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                for (NSUInteger k = 0; k < buf_heaps.count; ) {
                    id<MTLHeap> h = buf_heaps[k];
                    if (h.usedSize == 0) {
                        if ([h setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty) {
                            u64 sz = (u64)h.allocatedSize;
                            atomic_fetch_sub(&res_bh_cnt, 1);
                            atomic_fetch_sub(&res_bh_bytes, sz);
                            unmake_resident(h);
                            [buf_heaps removeObjectAtIndex:k];
                            continue;
                        }
                    }
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                    k++;
                }
                int new_buf_heap = 0;
                if (!b) {
                    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = buf_heap_bytes;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        new_buf_heap = 1;
                        atomic_fetch_add(&res_bh_cnt, 1);
                        atomic_fetch_add(&res_bh_bytes, (u64)h.allocatedSize);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
                if (new_buf_heap) commit_residency_added_now();
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal; skip
            // zero-fill when the caller will overwrite all bytes (`flags & 1`).
            if ((a->flags & 1) == 0) {
                memset(b.contents, 0, a->len);
            }
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            if (!no_resident) {
                make_resident(b);
                commit_residency_added_now();
            }
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)b.allocatedSize);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// 17: the pipeline archive's counters; with `flush`, first waits for queued
// registrations and writes the shard if it changed.
struct archive_stats_args { u64 flush, enabled, hits, misses, shards_loaded, shards_written, add_failures, save_failures, rename_failures; };
static NTSTATUS archive_stats(void *p)
{
    struct archive_stats_args *a = p;
    if (a->flush && archive_save_queue) {
        if (archive_save_group) {
            dispatch_group_wait(archive_save_group, DISPATCH_TIME_FOREVER);
        }
        dispatch_barrier_sync(archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
        });
    }
    if (a->flush && prebuild_mode() && !mtl4_compiler_active) {
        prebuild_flush_all_slots();
    }
    a->enabled = archive_write_enabled();
    a->hits = atomic_load(&archive_hits);
    a->misses = atomic_load(&archive_misses);
    a->shards_loaded = atomic_load(&archive_shards_loaded);
    a->shards_written = atomic_load(&archive_shards_written);
    a->add_failures = atomic_load(&archive_add_failures);
    a->save_failures = atomic_load(&archive_save_failures);
    a->rename_failures = atomic_load(&archive_rename_failures);
    return 0;
}

// 18: polls accumulated native AppKit relative mouse motion, scroll wheel,
// and latched mouse buttons (LMB=bit0, RMB=bit1).
struct poll_mouse_args { double dx, dy, scroll_y; u64 buttons, captured, ok; };
static NTSTATUS poll_mouse(void *p)
{
    struct poll_mouse_args *a = p;
    os_unfair_lock_lock(&mouse_lock);
    a->dx = mouse_dx;
    a->dy = mouse_dy;
    a->scroll_y = mouse_scroll_y;
    a->buttons = (u64)(mouse_held | mouse_pressed);
    a->captured = (u64)atomic_load(&mouse_captured);
    mouse_dx = 0.0;
    mouse_dy = 0.0;
    mouse_scroll_y = 0.0;
    mouse_pressed = 0;
    os_unfair_lock_unlock(&mouse_lock);
    a->ok = mouse_monitor_installed ? 1 : 0;
    return 0;
}

// GameInput serializes the bridge's input and output calls. Keep the controller
// returned by the last poll so rumble cannot pick a different device from a
// fresh enumeration. Core Haptics runs on its own queue so starting an engine
// or updating a player cannot block input.
enum { GAMEPAD_SLOTS = 4 };
static GCController *gamepad_slots[GAMEPAD_SLOTS];

struct gamepad_motor {
    CHHapticEngine *__strong engine;
    id<CHHapticPatternPlayer> __strong player;
    NSTimeInterval start_time;
    u64 speed;
};
static struct gamepad_motor gamepad_motors[GAMEPAD_SLOTS][2];

static dispatch_queue_t gamepad_haptics_queue(void)
{
    static dispatch_once_t once;
    static dispatch_queue_t queue;
    dispatch_once(&once, ^{
        // Each block drains its own autorelease pool: rumble can arrive every
        // frame, and a queue that never idles would keep Core Haptics' objects.
        queue = dispatch_queue_create("macbox.gamepad.haptics", DISPATCH_QUEUE_SERIAL_WITH_AUTORELEASE_POOL);
    });
    return queue;
}

static void stop_gamepad_motor(struct gamepad_motor *motor)
{
    CHHapticEngine *engine = motor->engine;
    motor->player = nil;
    motor->engine = nil;
    motor->speed = 0;
    [engine stopWithCompletionHandler:nil];
}

static const NSTimeInterval gamepad_rumble_duration = 30.0;

static BOOL play_gamepad_motor(struct gamepad_motor *motor, BOOL start)
{
    if (start) {
        // Schedule the initial level with the start to avoid a full-power pulse.
        motor->start_time = motor->engine.currentTime + 0.01;
        if (![motor->player startAtTime:motor->start_time error:nil]) return NO;
    }
    NSTimeInterval time = motor->start_time > motor->engine.currentTime
        ? motor->start_time : CHHapticTimeImmediate;
    CHHapticDynamicParameter *level = [[CHHapticDynamicParameter alloc]
        initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
        value:(float)motor->speed / UINT16_MAX relativeTime:0];
    return [motor->player sendParameters:@[level] atTime:time error:nil];
}

static void renew_gamepad_motor(struct gamepad_motor *motor)
{
    // Controller engines can reject advanced players. Renew the standard
    // player's finite pattern while the game is still requesting vibration.
    __weak id<CHHapticPatternPlayer> player = motor->player;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (gamepad_rumble_duration - 1) * NSEC_PER_SEC),
                   gamepad_haptics_queue(), ^{ @autoreleasepool {
        if (!motor->player || motor->player != player) return;
        if (play_gamepad_motor(motor, YES))
            renew_gamepad_motor(motor);
        else
            stop_gamepad_motor(motor);
    } });
}

static void set_gamepad_motor(struct gamepad_motor *motor, GCDeviceHaptics *haptics,
                              GCHapticsLocality locality, u64 speed)
{
    if (speed == motor->speed) return;
    if (!speed) {
        if (![motor->player cancelAndReturnError:nil])
            stop_gamepad_motor(motor);
        motor->player = nil;
        motor->speed = 0;
        return;
    }

    if (!motor->engine) {
        CHHapticEngine *engine = [haptics createEngineWithLocality:locality];
        if (!engine) return;
        engine.playsHapticsOnly = YES;
        engine.autoShutdownEnabled = YES;
        __weak CHHapticEngine *weak_engine = engine;
        void (^invalidate)(void) = ^{
            dispatch_async(gamepad_haptics_queue(), ^{
                CHHapticEngine *invalidated = weak_engine;
                if (invalidated && motor->engine == invalidated) {
                    motor->player = nil;
                    motor->engine = nil;
                    motor->speed = 0;
                }
            });
        };
        engine.resetHandler = invalidate;
        engine.stoppedHandler = ^(CHHapticEngineStoppedReason reason) { invalidate(); };
        motor->engine = engine;
    }

    BOOL start = !motor->player;
    if (start) {
        CHHapticEventParameter *intensity = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticIntensity value:1.0f];
        CHHapticEvent *event = [[CHHapticEvent alloc]
            initWithEventType:CHHapticEventTypeHapticContinuous
            parameters:@[intensity] relativeTime:0 duration:gamepad_rumble_duration];
        CHHapticPattern *pattern = [[CHHapticPattern alloc]
            initWithEvents:@[event] parameters:@[] error:nil];
        if (pattern && [motor->engine startAndReturnError:nil]) {
            motor->player = [motor->engine createPlayerWithPattern:pattern error:nil];
        }
    }

    motor->speed = speed;
    if (play_gamepad_motor(motor, start)) {
        if (start) renew_gamepad_motor(motor);
    } else {
        stop_gamepad_motor(motor);
    }
}

struct rumble_gamepad_args { u64 slot, low, high, native; };
// The last speeds sent to each slot's controller: titles set rumble every
// frame, and unchanged speeds need no work on the haptics queue.
static GCController *__weak gamepad_rumble_for[GAMEPAD_SLOTS];
static u64 gamepad_rumble_sent[GAMEPAD_SLOTS][2];
static double gamepad_rumble_at[GAMEPAD_SLOTS];
static NTSTATUS rumble_gamepad(void *p)
{
    struct rumble_gamepad_args *a = p;
    const u64 slot = a->slot, low = a->low, high = a->high;
    a->native = 0;
    if (slot >= GAMEPAD_SLOTS) return 0;
    @autoreleasepool {
        GCController *controller = gamepad_slots[slot];
        if (!controller) return 0;
        // A pad GameController cannot drive rumble through (its `haptics`
        // is nil) must not own its slot: the caller then falls through to
        // XInput, whose SDL path can still reach the motors.
        if (!controller.haptics) return 0;
        a->native = 1;
        // Resent twice a second anyway, so a motor whose engine Core Haptics
        // stopped (reset, interruption) starts again at the same speed.
        const double now = CACurrentMediaTime();
        if (gamepad_rumble_for[slot] == controller && now - gamepad_rumble_at[slot] < 0.5
            && gamepad_rumble_sent[slot][0] == low && gamepad_rumble_sent[slot][1] == high) return 0;
        gamepad_rumble_for[slot] = controller;
        gamepad_rumble_at[slot] = now;
        gamepad_rumble_sent[slot][0] = low;
        gamepad_rumble_sent[slot][1] = high;
        dispatch_async(gamepad_haptics_queue(), ^{
            GCDeviceHaptics *haptics = controller.haptics;
            if (!haptics) return;
            struct gamepad_motor *motors = gamepad_motors[slot];
            NSSet<GCHapticsLocality> *localities = haptics.supportedLocalities;
            if ([localities containsObject:GCHapticsLocalityLeftHandle] &&
                [localities containsObject:GCHapticsLocalityRightHandle]) {
                set_gamepad_motor(&motors[0], haptics, GCHapticsLocalityLeftHandle, low);
                set_gamepad_motor(&motors[1], haptics, GCHapticsLocalityRightHandle, high);
            } else {
                set_gamepad_motor(&motors[0], haptics, GCHapticsLocalityDefault, MAX(low, high));
            }
        });
    }
    return 0;
}


// A pad effect beyond the two motors, for every connected controller that has
// the part: `target` 0 and 1 are the left and right adaptive trigger of a
// DualSense, 2 is a controller's light. Positions, strengths, amplitudes and
// the frequency arrive as GameController takes them, 0 to 1.
// Trigger kinds: 0 off, 1 feedback (start, strength), 2 weapon (start, end,
// strength), 3 vibration (start, amplitude, frequency), 4 feedback by position
// (ten strengths), 5 vibration by position (frequency, ten amplitudes),
// 6 slope (start, end, start strength, end strength). Light: red, green, blue.
// Called from the title's own thread, so it takes its controllers from the
// framework and not from the slots `poll_gamepad` keeps.
struct gamepad_effect_args { u64 target, kind, native; double v[12]; };
static NTSTATUS gamepad_effect(void *p)
{
    struct gamepad_effect_args *a = p;
    const u64 target = a->target, kind = a->kind;
    float v[12];
    for (int i = 0; i < 12; i++) {
        const double x = a->v[i];
        v[i] = x > 0.0 ? (x < 1.0 ? (float)x : 1.0f) : 0.0f;
    }
    a->native = 0;
    if (target > 2) return 0;
    @autoreleasepool {
        for (GCController *controller in [GCController controllers]) {
            if (target == 2) {
                GCDeviceLight *light = controller.light;
                if (!light) continue;
                light.color = [[GCColor alloc] initWithRed:v[0] green:v[1] blue:v[2]];
                a->native = 1;
                continue;
            }
            GCExtendedGamepad *gp = controller.extendedGamepad;
            if (![gp isKindOfClass:[GCDualSenseGamepad class]]) continue;
            GCDualSenseGamepad *pad = (GCDualSenseGamepad *)gp;
            GCDualSenseAdaptiveTrigger *trigger = target == 0 ? pad.leftTrigger : pad.rightTrigger;
            if (!trigger) continue;
            a->native = 1;
            switch (kind) {
            case 1:
                [trigger setModeFeedbackWithStartPosition:v[0] resistiveStrength:v[1]];
                break;
            case 2:
                [trigger setModeWeaponWithStartPosition:v[0] endPosition:v[1] resistiveStrength:v[2]];
                break;
            case 3:
                [trigger setModeVibrationWithStartPosition:v[0] amplitude:v[1] frequency:v[2]];
                break;
            case 4: {
                GCDualSenseAdaptiveTriggerPositionalResistiveStrengths strengths;
                for (int i = 0; i < GCDualSenseAdaptiveTriggerDiscretePositionCount; i++) strengths.values[i] = v[i];
                [trigger setModeFeedbackWithResistiveStrengths:strengths];
                break;
            }
            case 5: {
                GCDualSenseAdaptiveTriggerPositionalAmplitudes amplitudes;
                for (int i = 0; i < GCDualSenseAdaptiveTriggerDiscretePositionCount; i++) amplitudes.values[i] = v[1 + i];
                [trigger setModeVibrationWithAmplitudes:amplitudes frequency:v[0]];
                break;
            }
            case 6:
                [trigger setModeSlopeFeedbackWithStartPosition:v[0] endPosition:v[1] startStrength:v[2] endStrength:v[3]];
                break;
            default:
                [trigger setModeOff];
                break;
            }
        }
    }
    return 0;
}

// Polls native macOS GameController.framework (DualShock 4, DualSense, Xbox)
// over Bluetooth or USB for slot `a->slot`.
struct poll_gamepad_args {
    u64 slot, buttons, connected;
    double lt, rt, lx, ly, rx, ry;
};
static int gc_inited = 0;
static _Atomic uint32_t gc_connected_mask;
static NTSTATUS poll_gamepad(void *p)
{
    struct poll_gamepad_args *a = p;
    a->connected = 0;
    a->buttons = 0;
    a->lt = a->rt = a->lx = a->ly = a->rx = a->ry = 0.0;
    @autoreleasepool {
        if (!gc_inited) {
            gc_inited = 1;
            if ([GCController respondsToSelector:@selector(setShouldMonitorBackgroundEvents:)]) {
                GCController.shouldMonitorBackgroundEvents = YES;
            }
        }
        NSArray<GCController *> *list = [GCController controllers];
        u64 idx = 0;
        GCController *matched = nil;
        NSString *matched_name = nil;
        for (GCController *ctrl in list) {
            GCExtendedGamepad *gp = ctrl.extendedGamepad;
            if (!gp) continue;
            if (idx++ != a->slot) continue;
            matched = ctrl;
            matched_name = ctrl.vendorName ?: ctrl.productCategory ?: @"controller";
            u64 b = 0;
            if (gp.buttonMenu.pressed) b |= 0x1;
            if (gp.buttonOptions.pressed) b |= 0x2;
            if ([gp isKindOfClass:[GCDualShockGamepad class]]) {
                if (((GCDualShockGamepad *)gp).touchpadButton.pressed) b |= 0x2;
            } else if ([gp isKindOfClass:[GCDualSenseGamepad class]]) {
                if (((GCDualSenseGamepad *)gp).touchpadButton.pressed) b |= 0x2;
            }
            if (gp.buttonA.pressed) b |= 0x4;
            if (gp.buttonB.pressed) b |= 0x8;
            if (gp.buttonX.pressed) b |= 0x10;
            if (gp.buttonY.pressed) b |= 0x20;
            if (gp.dpad.up.pressed) b |= 0x40;
            if (gp.dpad.down.pressed) b |= 0x80;
            if (gp.dpad.left.pressed) b |= 0x100;
            if (gp.dpad.right.pressed) b |= 0x200;
            if (gp.leftShoulder.pressed) b |= 0x400;
            if (gp.rightShoulder.pressed) b |= 0x800;
            if (gp.leftThumbstickButton.pressed) b |= 0x1000;
            if (gp.rightThumbstickButton.pressed) b |= 0x2000;
            a->buttons = b;
            a->lt = (double)gp.leftTrigger.value;
            a->rt = (double)gp.rightTrigger.value;
            a->lx = (double)gp.leftThumbstick.xAxis.value;
            a->ly = (double)gp.leftThumbstick.yAxis.value;
            a->rx = (double)gp.rightThumbstick.xAxis.value;
            a->ry = (double)gp.rightThumbstick.yAxis.value;
            a->connected = 1;
            break;
        }
        const u64 slot = a->slot;
        if (slot < GAMEPAD_SLOTS && gamepad_slots[slot] != matched) {
            if (gamepad_slots[slot]) {
                dispatch_async(gamepad_haptics_queue(), ^{
                    stop_gamepad_motor(&gamepad_motors[slot][0]);
                    stop_gamepad_motor(&gamepad_motors[slot][1]);
                });
            }
            gamepad_slots[slot] = matched;
        }
        if (a->slot < 32) {
            uint32_t bit = 1u << (uint32_t)a->slot;
            uint32_t prev = atomic_load_explicit(&gc_connected_mask, memory_order_relaxed);
            if (a->connected && !(prev & bit)) {
                if ((atomic_fetch_or(&gc_connected_mask, bit) & bit) == 0) {
                    fprintf(stderr, "macbox_metal: gamepad slot %llu connected (%s)\n",
                            (unsigned long long)a->slot, matched_name.UTF8String ?: "controller");
                }
            } else if (!a->connected && (prev & bit)) {
                if ((atomic_fetch_and(&gc_connected_mask, ~bit) & bit) != 0) {
                    fprintf(stderr, "macbox_metal: gamepad slot %llu disconnected\n",
                            (unsigned long long)a->slot);
                }
            }
        }
    }
    return 0;
}

// Hardware ray tracing: Metal BLAS/TLAS prebuild + build + IRRaytracingAccelerationStructureGPUHeader.
struct rt_geom_desc {
    u64 vertex_buf;
    u64 vertex_offset;
    u64 vertex_stride;
    u64 vertex_count;
    u64 index_buf;
    u64 index_offset;
    u64 index_count;
    u64 index_type; // 0 = none, 1 = uint16, 2 = uint32
    u64 transform_buf;
    u64 transform_offset;
    u64 opaque; // bit 0 = opaque, bit 1 = no_duplicate_anyhit
    u64 vertex_format; // 0=Float3, 1=Half3, 2=Short3Norm, 3=UShort3Norm, 4=Float2, 5=Half2, 6=Short2Norm, 7=UShort2Norm
};

struct rt_blas_job {
    u64 geoms_ptr; // const struct rt_geom_desc*
    u64 geom_count;
    u64 flags; // bit 1: allow_refit, bit 2: do_refit
    u64 handle; // in (do_refit) / out (build)
    u64 gpu_resource_id;
    u64 as_size;
    u64 ok;
};

struct rt_compact_job {
    u64 src_handle;
    u64 compact_size; // in: target bytes from writeCompactedAccelerationStructureSize
    u64 dst_handle; // out
    u64 gpu_resource_id; // out
    u64 ok; // out
};

struct rt_prebuild_args {
    u64 kind; // 0 = BLAS, 1 = TLAS
    u64 count; // num_geoms for BLAS, instance_count for TLAS
    u64 geoms_ptr; // const struct rt_geom_desc* for BLAS
    u64 flags;
    u64 supported;
    u64 as_size;
    u64 build_scratch;
    u64 update_scratch;
    u64 ok;
};

struct rt_build_args {
    u64 kind; // 0=BLAS, 1=TLAS, 2=compact_query, 3=compact_copy, 4=blas_batch, 5=rt_sync
    u64 count; // num_geoms / instance_count / job_count
    u64 geoms_ptr; // const rt_geom_desc* (kind 0), rt_blas_job* (kind 4), rt_compact_job* (kind 3)
    u64 instance_buf; // MTLBuffer handle (TLAS instances or compact-size output buffer)
    u64 instance_offset;
    u64 blas_handles_ptr; // const u64* of BLAS handles (TLAS or compact_query)
    u64 blas_count;
    u64 contrib_ptr; // const uint32_t* of length count for addressOfInstanceContributions
    u64 flags; // bit 0: sync wait, bit 1: allow_refit, bit 2: do_refit
    u64 handle; // out (or in/out for refit): MTLAccelerationStructure handle
    u64 header_handle; // out (TLAS): 64-byte IRRaytracingAccelerationStructureGPUHeader MTLBuffer handle
    u64 header_gpu_va; // out (TLAS): GPU VA of header buffer for IRDescriptorTableSetAccelerationStructure
    u64 gpu_resource_id; // out: accelerationStructure.gpuResourceID._impl
    u64 as_size; // out: allocated size in bytes (or rt_event serial for kind 2/5)
    u64 ok;
};

static MTLAttributeFormat rt_vertex_format(u64 fmt, NSUInteger *default_stride_out)
{
    switch (fmt) {
        case 1: *default_stride_out = 6; return MTLAttributeFormatHalf3;
        case 2: *default_stride_out = 6; return MTLAttributeFormatShort3Normalized;
        case 3: *default_stride_out = 6; return MTLAttributeFormatUShort3Normalized;
        case 4: *default_stride_out = 8; return MTLAttributeFormatFloat2;
        case 5: *default_stride_out = 4; return MTLAttributeFormatHalf2;
        case 6: *default_stride_out = 4; return MTLAttributeFormatShort2Normalized;
        case 7: *default_stride_out = 4; return MTLAttributeFormatUShort2Normalized;
        default: *default_stride_out = 12; return MTLAttributeFormatFloat3;
    }
}

static MTLAccelerationStructureUsage rt_static_blas_usage(void)
{
    static int fast_intersect = -1;
    if (fast_intersect < 0) {
        const char *v = getenv("MACBOX_METAL_RT_FAST_INTERSECT");
        fast_intersect = (!v || strcmp(v, "0") != 0) ? 1 : 0;
    }
#if defined(__MAC_26_0)
    if (fast_intersect) {
        if (@available(macOS 26.0, *)) {
            return MTLAccelerationStructureUsagePreferFastIntersection;
        }
    }
#endif
    return MTLAccelerationStructureUsageNone;
}

static MTLAccelerationStructureUsage rt_tlas_usage(u64 flags)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("MACBOX_METAL_RT_TLAS_USAGE");
        if (v && strcmp(v, "fast") == 0) mode = 1;
        else if (v && strcmp(v, "none") == 0) mode = 0;
        else mode = 2; // default: PreferFastIntersection on macOS 26+, UsageNone on macOS 15
    }
    MTLAccelerationStructureUsage u = MTLAccelerationStructureUsageNone;
    if (mode == 1) {
        u = MTLAccelerationStructureUsagePreferFastBuild;
    } else if (mode == 2) {
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            u = MTLAccelerationStructureUsagePreferFastIntersection;
        }
#endif
    }
    if (flags & 2) u |= MTLAccelerationStructureUsageRefit;
    return u;
}

static MTLAccelerationStructureUsage rt_refit_blas_usage(void)
{
    static int fast_build = -1;
    if (fast_build < 0) {
        const char *v = getenv("MACBOX_METAL_RT_REFIT_FAST_BUILD");
        fast_build = (v && strcmp(v, "1") == 0) ? 1 : 0;
    }
    return fast_build
        ? (MTLAccelerationStructureUsageRefit | MTLAccelerationStructureUsagePreferFastBuild)
        : MTLAccelerationStructureUsageRefit;
}

static MTLAccelerationStructureUsage rt_dynamic_blas_usage(void)
{
    static int fast_build = -1;
    if (fast_build < 0) {
        const char *v = getenv("MACBOX_METAL_RT_REFIT_FAST_BUILD");
        fast_build = (v && strcmp(v, "1") == 0) ? 1 : 0;
    }
    return fast_build
        ? MTLAccelerationStructureUsagePreferFastBuild
        : MTLAccelerationStructureUsageNone;
}

static MTLPrimitiveAccelerationStructureDescriptor *make_blas_desc(const struct rt_geom_desc *geoms, u64 count, u64 flags)
{
    NSMutableArray<MTLAccelerationStructureTriangleGeometryDescriptor *> *arr = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
    for (u64 i = 0; i < count; i++) {
        const struct rt_geom_desc *g = &geoms[i];
        MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        if (g->vertex_buf) {
            d.vertexBuffer = OBJ(g->vertex_buf);
            d.vertexBufferOffset = (NSUInteger)g->vertex_offset;
        }
        NSUInteger nat_stride = 12;
        d.vertexFormat = rt_vertex_format(g->vertex_format, &nat_stride);
        d.vertexStride = (NSUInteger)(g->vertex_stride ? g->vertex_stride : nat_stride);
        if (g->index_buf && g->index_count > 0 && g->index_type != 0) {
            d.indexBuffer = OBJ(g->index_buf);
            d.indexBufferOffset = (NSUInteger)g->index_offset;
            d.indexType = (g->index_type == 1) ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
            d.triangleCount = (NSUInteger)(g->index_count / 3);
        } else {
            d.triangleCount = (NSUInteger)(g->vertex_count / 3);
        }
        if (g->transform_buf) {
            d.transformationMatrixBuffer = OBJ(g->transform_buf);
            d.transformationMatrixBufferOffset = (NSUInteger)g->transform_offset;
            if (@available(macOS 15.0, *)) {
                d.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
            }
        }
        d.opaque = (g->opaque & 1) ? YES : NO;
        d.allowDuplicateIntersectionFunctionInvocation = (g->opaque & 2) ? NO : YES;
        [arr addObject:d];
    }
    MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    desc.geometryDescriptors = arr;
    if (flags & 2) {
        desc.usage = rt_refit_blas_usage();
    } else if (flags & 16) {
        desc.usage = rt_dynamic_blas_usage();
    } else {
        desc.usage = rt_static_blas_usage();
    }
    return desc;
}

static os_unfair_lock rt_queue_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock rt_scratch_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLBuffer> rt_blas_scratch = nil;
static id<MTLBuffer> rt_tlas_scratch = nil;

static void ensure_rt_queue_locked(void)
{
    if (!rt_queue) {
        rt_queue = [device newCommandQueue];
        // Acceleration structures stay attached in every mode; main resource
        // residency sets follow `residency_detach` just like `queue` so
        // `rt_queue` never triggers macOS wired-memory double-counting stalls.
        if (rt_queue && residency_rt) [rt_queue addResidencySet:residency_rt];
        if (rt_queue && !per_cb_residency && !residency_detach) {
            if (residency) [rt_queue addResidencySet:residency];
            if (residency_wraps) [rt_queue addResidencySet:residency_wraps];
            if (residency_recent) [rt_queue addResidencySet:residency_recent];
        }
    }
    if (!rt_event) rt_event = [device newSharedEvent];
    if (!rt_tlas_event) rt_tlas_event = [device newSharedEvent];
}

static void ensure_rt_queue(void)
{
    if (!rt_queue || !rt_event || !rt_tlas_event) {
        pthread_mutex_lock(&submit_lock);
        ensure_rt_queue_locked();
        pthread_mutex_unlock(&submit_lock);
    }
}

/* MACBOX_METAL_RT_SCRATCH_PER_JOB=1 (experimental, default off): each build of a
 * BLAS batch gets its own scratch range instead of all sharing offset 0, so
 * Metal can run them side by side rather than one after another. The ranges of
 * one batch may add up to rt_scratch_per_job_cap(); above that, or with the
 * switch off, every build uses offset 0 as before. This caps the ranges, not the memory: a single
 * larger build still grows the buffer, and a replaced buffer lives until the
 * batches that use it complete. */
static int rt_scratch_per_job(void)
{
    static _Atomic int on = -1;
    int v = atomic_load_explicit(&on, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("MACBOX_METAL_RT_SCRATCH_PER_JOB");
        v = (e && strcmp(e, "1") == 0) ? 1 : 0;
        atomic_store_explicit(&on, v, memory_order_relaxed);
    }
    return v;
}

/* Cap in MiB on the summed scratch ranges of one batch, from the GPU working
 * set `ws` in bytes and the text of MACBOX_METAL_RT_SCRATCH_PER_JOB_MIB:
 * 16 up to 12 GiB, 32 up to 20 GiB (the compact-heap tier, e.g. a 24 GB Mac),
 * 64 above or when the working set is unknown; an override of 1..256 wins. */
static u64 rt_scratch_cap_mib(u64 ws, const char *e)
{
    u64 v = (ws && ws <= (12ULL << 30)) ? 16 : (ws && ws <= (20ULL << 30)) ? 32 : 64;
    if (e) {
        long m = strtol(e, NULL, 10);
        if (m >= 1 && m <= 256) v = (u64)m;
    }
    return v;
}

/* With the switch on, the summed scratch ranges of one batch may not exceed
 * this; a larger batch shares offset 0, as without the switch. The scratch
 * buffer only grows, so this bounds what the switch adds to it. Worked out on
 * first use and kept in an atomic; concurrent first calls compute the same
 * value. */
static u64 rt_scratch_per_job_cap(void)
{
    static _Atomic u64 cap;
    u64 v = atomic_load_explicit(&cap, memory_order_relaxed);
    if (!v) {
        u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
        v = rt_scratch_cap_mib(ws, getenv("MACBOX_METAL_RT_SCRATCH_PER_JOB_MIB")) << 20;
        atomic_store_explicit(&cap, v, memory_order_relaxed);
    }
    return v;
}

/* Lays one job of a BLAS batch out in the scratch buffer: returns its offset
 * and moves *total past its range, rounded up to 256 bytes. A job that needs
 * no scratch (a refit on the M5 we tested) gets offset 0, so it never starts at
 * the end of a buffer that its batch fills exactly. Checked without a GPU by
 * tools/macos/tests/metal-rt-scratch.sh. */
static u64 rt_scratch_place(u64 *total, u64 scratch_sz)
{
    u64 off = scratch_sz ? *total : 0;
    *total += (scratch_sz + 255) & ~255ULL;
    return off;
}

static id<MTLBuffer> ensure_rt_scratch(int is_tlas, u64 need)
{
    if (need < 256) need = 256;
    os_unfair_lock_lock(&rt_scratch_lock);
    __strong id<MTLBuffer> *slot = is_tlas ? &rt_tlas_scratch : &rt_blas_scratch;
    if (!*slot || (*slot).length < (NSUInteger)need) {
        u64 alloc = need < (4ULL << 20) ? (4ULL << 20) : ((need + ((1ULL << 20) - 1)) & ~((1ULL << 20) - 1));
        *slot = [device newBufferWithLength:(NSUInteger)alloc options:MTLResourceStorageModePrivate];
    }
    id<MTLBuffer> out = *slot;
    os_unfair_lock_unlock(&rt_scratch_lock);
    return out;
}

static NTSTATUS rt_prebuild(void *p)
{
    struct rt_prebuild_args *a = p;
    a->ok = 0;
    a->supported = 0;
    if (!device || !device.supportsRaytracing) return 0;
    a->supported = 1;
    @autoreleasepool {
        MTLAccelerationStructureDescriptor *desc = nil;
        if (a->kind == 0) {
            const struct rt_geom_desc *geoms = (const struct rt_geom_desc *)(uintptr_t)a->geoms_ptr;
            if (a->count > 0 && !geoms) return 0;
            desc = make_blas_desc(geoms, a->count, a->flags);
        } else {
            MTLInstanceAccelerationStructureDescriptor *inst_desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            inst_desc.instanceCount = (NSUInteger)a->count;
            inst_desc.usage = rt_tlas_usage(a->flags);
            desc = inst_desc;
        }
        MTLAccelerationStructureSizes sz = [device accelerationStructureSizesWithDescriptor:desc];
        a->as_size = (u64)sz.accelerationStructureSize;
        a->build_scratch = (u64)sz.buildScratchBufferSize;
        a->update_scratch = (u64)sz.refitScratchBufferSize;
        a->ok = 1;
    }
    return 0;
}

static NTSTATUS rt_build(void *p)
{
    struct rt_build_args *a = p;
    a->ok = 0;
    if (!device || !queue || !device.supportsRaytracing || gpu_dead()) return 0;
    @autoreleasepool {
        ensure_rt_queue();
        if (gpu_dead()) return 0;
        int rt_err_info = error_info_level();

        // kind == 5: RT synchronization helper.
        // flags == 0: non-blocking poll of `rt_event.signaledValue` (in `a->as_size`)
        //             and `rt_tlas_event.signaledValue` (in `a->header_gpu_va`).
        // flags & 1:  wait for all pending BLAS (`rt_event`) and TLAS (`rt_tlas_event`) work.
        // flags & 2:  wait for `rt_event` to reach `a->count` (or `rt_event_val` if 0).
        // flags & 4:  wait for `rt_tlas_event` to reach `a->count` (or `rt_tlas_event_val` if 0).
        if (a->kind == 5) {
            if (a->flags & 1) {
                u64 rv = atomic_load_explicit(&rt_event_val, memory_order_acquire);
                if (rt_event && rv > 0 && rt_event.signaledValue < rv) {
                    [rt_event waitUntilSignaledValue:rv timeoutMS:500];
                }
                u64 tv = atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire);
                if (rt_tlas_event && tv > 0 && rt_tlas_event.signaledValue < tv) {
                    [rt_tlas_event waitUntilSignaledValue:tv timeoutMS:500];
                }
            } else {
                if (a->flags & 2) {
                    u64 rv = a->count ? a->count : atomic_load_explicit(&rt_event_val, memory_order_acquire);
                    if (rt_event && rv > 0 && rt_event.signaledValue < rv) {
                        [rt_event waitUntilSignaledValue:rv timeoutMS:500];
                    }
                }
                if (a->flags & 4) {
                    u64 tv = a->count ? a->count : atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire);
                    if (rt_tlas_event && tv > 0 && rt_tlas_event.signaledValue < tv) {
                        [rt_tlas_event waitUntilSignaledValue:tv timeoutMS:500];
                    }
                }
            }
            a->as_size = rt_event ? rt_event.signaledValue : 0;
            a->header_gpu_va = rt_tlas_event ? rt_tlas_event.signaledValue : 0;
            a->ok = 1;
            return 0;
        }

        // kind == 2: async batch writeCompactedAccelerationStructureSize query.
        if (a->kind == 2) {
            if (!a->blas_count || !a->blas_handles_ptr || !a->instance_buf) return 0;
            const u64 *bh = (const u64 *)(uintptr_t)a->blas_handles_ptr;
            id<MTLBuffer> sz_buf = OBJ(a->instance_buf);
            if (!sz_buf) return 0;
            os_unfair_lock_lock(&rt_queue_lock);
            id<MTLCommandQueue> bq = rt_queue ? rt_queue : queue;
            id<MTLCommandBuffer> cb = new_command_buffer(bq, 1, @"rt-blas-compact-query");
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            if (rt_err_info > 0) enc.label = @"rt-blas-compact-query";
            for (u64 i = 0; i < a->blas_count; i++) {
                id<MTLAccelerationStructure> src_as = OBJ(bh[i]);
                if (src_as) {
                    [enc writeCompactedAccelerationStructureSize:src_as
                                                        toBuffer:sz_buf
                                                          offset:(NSUInteger)(a->instance_offset + i * 8)
                                                    sizeDataType:MTLDataTypeULong];
                }
            }
            [enc endEncoding];
            u64 sig = 0;
            if (rt_event) {
                sig = atomic_fetch_add_explicit(&rt_event_val, 1, memory_order_acq_rel) + 1;
                [cb encodeSignalEvent:rt_event value:sig];
            }
            atomic_fetch_add_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _cb) {
                if (_cb.status == MTLCommandBufferStatusError) {
                    if (error_word) atomic_fetch_add(error_word, 1);
                    if (sig) bump_shared_event(rt_event, sig);
                    gpu_error(_cb.error);
                    if (rt_err_info > 0) {
                        static _Atomic u64 rcsaid;
                        if (atomic_fetch_add(&rcsaid, 1) < 4) {
                            fprintf(stderr, "macbox_metal: rt compact-query failed: code %ld, %s\n",
                                    (long)_cb.error.code, _cb.error.localizedDescription.UTF8String ?: "?");
                            log_encoder_infos(_cb.error);
                        }
                    }
                }
                atomic_fetch_sub_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            }];
            attach_residency(cb);
            [cb commit];
            os_unfair_lock_unlock(&rt_queue_lock);
            if (a->flags & 1) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    gpu_error(cb.error);
                    return 0;
                }
            }
            a->as_size = sig;
            a->ok = 1;
            return 0;
        }

        // kind == 3: async batch copyAndCompactAccelerationStructure.
        if (a->kind == 3) {
            if (!a->count || !a->geoms_ptr) return 0;
            struct rt_compact_job *jobs = (struct rt_compact_job *)(uintptr_t)a->geoms_ptr;
            NSMutableArray *srcs = [NSMutableArray arrayWithCapacity:(NSUInteger)a->count];
            NSMutableArray *dsts = [NSMutableArray arrayWithCapacity:(NSUInteger)a->count];
            for (u64 i = 0; i < a->count; i++) {
                jobs[i].ok = 0;
                jobs[i].dst_handle = 0;
                jobs[i].gpu_resource_id = 0;
                id<MTLAccelerationStructure> src_as = OBJ(jobs[i].src_handle);
                if (!src_as || jobs[i].compact_size == 0) continue;
                id<MTLAccelerationStructure> dst_as = [device newAccelerationStructureWithSize:(NSUInteger)jobs[i].compact_size];
                if (!dst_as) continue;
                make_resident_rt(dst_as);
                jobs[i].dst_handle = (u64)(uintptr_t)(__bridge_retained void *)dst_as;
                jobs[i].gpu_resource_id = dst_as.gpuResourceID._impl;
                jobs[i].ok = 1;
                [srcs addObject:src_as];
                [dsts addObject:dst_as];
            }
            if (srcs.count == 0) return 0;
            commit_residency_rt();
            os_unfair_lock_lock(&rt_queue_lock);
            id<MTLCommandQueue> bq = rt_queue ? rt_queue : queue;
            id<MTLCommandBuffer> cb = new_command_buffer(bq, 1, @"rt-blas-compact-copy");
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            if (rt_err_info > 0) enc.label = @"rt-blas-compact-copy";
            for (NSUInteger i = 0; i < srcs.count; i++) {
                [enc copyAndCompactAccelerationStructure:srcs[i] toAccelerationStructure:dsts[i]];
            }
            [enc endEncoding];
            u64 sig = 0;
            if (rt_event) {
                sig = atomic_fetch_add_explicit(&rt_event_val, 1, memory_order_acq_rel) + 1;
                [cb encodeSignalEvent:rt_event value:sig];
            }
            atomic_fetch_add_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _cb) {
                if (_cb.status == MTLCommandBufferStatusError) {
                    if (error_word) atomic_fetch_add(error_word, 1);
                    if (sig) bump_shared_event(rt_event, sig);
                    gpu_error(_cb.error);
                    if (rt_err_info > 0) {
                        static _Atomic u64 rccsaid;
                        if (atomic_fetch_add(&rccsaid, 1) < 4) {
                            fprintf(stderr, "macbox_metal: rt compact-copy failed: code %ld, %s\n",
                                    (long)_cb.error.code, _cb.error.localizedDescription.UTF8String ?: "?");
                            log_encoder_infos(_cb.error);
                        }
                    }
                }
                atomic_fetch_sub_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            }];
            attach_residency(cb);
            [cb commit];
            os_unfair_lock_unlock(&rt_queue_lock);
            if (a->flags & 1) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    gpu_error(cb.error);
                    return 0;
                }
            }
            a->as_size = sig;
            a->ok = 1;
            return 0;
        }

        // kind == 4: batched BLAS build/refit (1 CB + 1 encoder + 1 rt_event signal).
        if (a->kind == 4) {
            if (!a->count || !a->geoms_ptr) return 0;
            struct rt_blas_job *jobs = (struct rt_blas_job *)(uintptr_t)a->geoms_ptr;
            NSMutableArray *descs = [NSMutableArray arrayWithCapacity:(NSUInteger)a->count];
            NSMutableArray *asses = [NSMutableArray arrayWithCapacity:(NSUInteger)a->count];
            uint8_t *refits = calloc((size_t)a->count, 1);
            if (!refits) return 0;
            /* Only with the switch on; if this fails, every build uses offset 0. */
            int per_job_on = rt_scratch_per_job();
            u64 *scratch_offs = per_job_on ? calloc((size_t)a->count, sizeof(u64)) : NULL;
            u64 scratch_total = 0;
            u64 max_scratch = 256;
            int any_dynamic = 0;
            int any_refit = 0;
            int any_new = 0;
            NSUInteger valid_n = 0;
            for (u64 i = 0; i < a->count; i++) {
                jobs[i].ok = 0;
                if (!jobs[i].geom_count || !jobs[i].geoms_ptr) continue;
                const struct rt_geom_desc *geoms = (const struct rt_geom_desc *)(uintptr_t)jobs[i].geoms_ptr;
                MTLPrimitiveAccelerationStructureDescriptor *desc = make_blas_desc(geoms, jobs[i].geom_count, jobs[i].flags);
                MTLAccelerationStructureSizes sz = [device accelerationStructureSizesWithDescriptor:desc];
                int do_refit = ((jobs[i].flags & 4) != 0) && (jobs[i].handle != 0);
                u64 need = (u64)sz.accelerationStructureSize;
                if (need == 0) need = 256;
                u64 scratch_sz = do_refit ? (u64)sz.refitScratchBufferSize : (u64)sz.buildScratchBufferSize;
                if (scratch_sz > max_scratch) max_scratch = scratch_sz;
                id<MTLAccelerationStructure> as = nil;
                if (do_refit) {
                    as = OBJ(jobs[i].handle);
                    if (!as) continue;
                } else {
                    as = [device newAccelerationStructureWithSize:(NSUInteger)need];
                    if (!as) continue;
                    make_resident_rt(as);
                    any_new = 1;
                    jobs[i].handle = (u64)(uintptr_t)(__bridge_retained void *)as;
                }
                jobs[i].gpu_resource_id = as.gpuResourceID._impl;
                jobs[i].as_size = need;
                jobs[i].ok = 1;
                if (jobs[i].flags & (2 | 8)) any_dynamic = 1;
                if (do_refit) any_refit = 1;
                refits[valid_n] = (uint8_t)do_refit;
                if (scratch_offs) scratch_offs[valid_n] = rt_scratch_place(&scratch_total, scratch_sz);
                valid_n++;
                [descs addObject:desc];
                [asses addObject:as];
            }
            if (valid_n == 0) {
                free(refits);
                free(scratch_offs);
                return 0;
            }
            int per_job = scratch_offs && scratch_total <= rt_scratch_per_job_cap();
            commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
            if (any_new) commit_residency_rt();
            id<MTLBuffer> scratch = ensure_rt_scratch(0, per_job ? scratch_total : max_scratch);
            if (!scratch) {
                for (u64 i = 0; i < a->count; i++) {
                    if (jobs[i].ok && !(jobs[i].flags & 4) && jobs[i].handle) {
                        id<MTLAccelerationStructure> old_as = (id<MTLAccelerationStructure>)CFBridgingRelease((void *)(uintptr_t)jobs[i].handle);
                        unmake_resident(old_as);
                        jobs[i].handle = 0;
                    }
                    jobs[i].ok = 0;
                }
                free(refits);
                free(scratch_offs);
                return 0;
            }
            os_unfair_lock_lock(&rt_queue_lock);
            id<MTLCommandQueue> bq = rt_queue ? rt_queue : queue;
            id<MTLCommandBuffer> cb = new_command_buffer(bq, 1, @"rt-blas-batch");
            if (any_dynamic && event) {
                u64 d_ser = atomic_load_explicit(&last_direct_serial, memory_order_acquire);
                if (d_ser > 0 && event.signaledValue < d_ser) {
                    [cb encodeWaitForEvent:event value:d_ser];
                }
            }
            if (any_dynamic && compute_event) {
                u64 c_ser = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                if (c_ser > 0 && compute_event.signaledValue < c_ser) {
                    [cb encodeWaitForEvent:compute_event value:c_ser];
                }
            }
            /* With the switch on the buffer grows more often. A batch on a new
             * buffer shares no scratch with the previous batch, so Metal may run
             * the two side by side; wait for the last RT signal so that this
             * batch cannot signal rt_event first. */
            if (per_job_on && rt_event) {
                static void *last_scratch; /* under rt_queue_lock */
                u64 r_ser = atomic_load_explicit(&rt_event_val, memory_order_acquire);
                if ((__bridge void *)scratch != last_scratch && r_ser > 0 && rt_event.signaledValue < r_ser) {
                    [cb encodeWaitForEvent:rt_event value:r_ser];
                }
                last_scratch = (__bridge void *)scratch;
            }
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            if (rt_err_info > 0) enc.label = @"rt-blas-batch";
            for (NSUInteger i = 0; i < valid_n; i++) {
                if (refits[i]) {
                    [enc refitAccelerationStructure:asses[i] descriptor:descs[i] destination:asses[i] scratchBuffer:scratch scratchBufferOffset:(NSUInteger)(per_job ? scratch_offs[i] : 0)];
                } else {
                    [enc buildAccelerationStructure:asses[i] descriptor:descs[i] scratchBuffer:scratch scratchBufferOffset:(NSUInteger)(per_job ? scratch_offs[i] : 0)];
                }
            }
            [enc endEncoding];
            u64 sig = 0;
            if (rt_event) {
                sig = atomic_fetch_add_explicit(&rt_event_val, 1, memory_order_acq_rel) + 1;
                if (any_refit) {
                    u64 cur_r = atomic_load_explicit(&rt_refit_event_val, memory_order_relaxed);
                    while (sig > cur_r && !atomic_compare_exchange_weak_explicit(&rt_refit_event_val, &cur_r, sig, memory_order_release, memory_order_relaxed)) {}
                }
                [cb encodeSignalEvent:rt_event value:sig];
            }
            atomic_fetch_add_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _cb) {
                if (_cb.status == MTLCommandBufferStatusError) {
                    if (error_word) atomic_fetch_add(error_word, 1);
                    if (sig) bump_shared_event(rt_event, sig);
                    gpu_error(_cb.error);
                    if (rt_err_info > 0) {
                        static _Atomic u64 rbsaid;
                        if (atomic_fetch_add(&rbsaid, 1) < 4) {
                            fprintf(stderr, "macbox_metal: rt BLAS batch command buffer failed: code %ld, %s\n",
                                    (long)_cb.error.code, _cb.error.localizedDescription.UTF8String ?: "?");
                            log_encoder_infos(_cb.error);
                        }
                    }
                }
                atomic_fetch_sub_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            }];
            attach_residency(cb);
            [cb commit];
            os_unfair_lock_unlock(&rt_queue_lock);
            free(refits);
            free(scratch_offs);
            if (a->flags & 1) {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    gpu_error(cb.error);
                    return 0;
                }
            }
            a->as_size = sig;
            a->ok = 1;
            return 0;
        }

        MTLAccelerationStructureDescriptor *desc = nil;
        if (a->kind == 0) {
            const struct rt_geom_desc *geoms = (const struct rt_geom_desc *)(uintptr_t)a->geoms_ptr;
            if (a->count > 0 && !geoms) return 0;
            desc = make_blas_desc(geoms, a->count, a->flags);
        } else {
            MTLInstanceAccelerationStructureDescriptor *inst_desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            inst_desc.instanceCount = (NSUInteger)a->count;
            if (a->instance_buf) {
                inst_desc.instanceDescriptorBuffer = OBJ(a->instance_buf);
                inst_desc.instanceDescriptorBufferOffset = (NSUInteger)a->instance_offset;
            }
            inst_desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
            if (a->blas_count > 0 && a->blas_handles_ptr) {
                const u64 *bh = (const u64 *)(uintptr_t)a->blas_handles_ptr;
                NSMutableArray<id<MTLAccelerationStructure>> *blases = [NSMutableArray arrayWithCapacity:(NSUInteger)a->blas_count];
                for (u64 i = 0; i < a->blas_count; i++) {
                    id<MTLAccelerationStructure> b = OBJ(bh[i]);
                    if (!b) return 0; // Never shift subsequent BLAS indices on a nil handle.
                    [blases addObject:b];
                }
                inst_desc.instancedAccelerationStructures = blases;
            }
            inst_desc.usage = rt_tlas_usage(a->flags);
            desc = inst_desc;
        }
        MTLAccelerationStructureSizes sz = [device accelerationStructureSizesWithDescriptor:desc];
        int do_refit = ((a->flags & 4) != 0) && (a->handle != 0);
        id<MTLAccelerationStructure> as = nil;
        u64 need = (u64)sz.accelerationStructureSize;
        if (need == 0) need = 256;
        u64 scratch_sz = do_refit ? (u64)sz.refitScratchBufferSize : (u64)sz.buildScratchBufferSize;
        if (scratch_sz == 0) scratch_sz = 256;
        id<MTLBuffer> scratch = ensure_rt_scratch(a->kind == 1, scratch_sz);
        if (!scratch) return 0;

        if (do_refit) {
            as = OBJ(a->handle);
            if (!as) return 0;
            a->gpu_resource_id = as.gpuResourceID._impl;
            a->as_size = need;
        } else {
            as = [device newAccelerationStructureWithSize:(NSUInteger)need];
            if (!as) return 0;
            make_resident_rt(as);
            a->handle = (u64)(uintptr_t)(__bridge_retained void *)as;
            a->gpu_resource_id = as.gpuResourceID._impl;
            a->as_size = need;
        }

        if (a->kind == 1 && !do_refit) {
            // Allocate 64-byte IRRaytracingAccelerationStructureGPUHeader + trailing
            // uint32_t[count] instance contribution array in one resident MTLBuffer.
            u64 n_contrib = (a->contrib_ptr && a->count > 0) ? a->count : 0;
            u64 hdr_size = 64 + ((n_contrib * 4 + 15) & ~15ULL);
            id<MTLBuffer> hdr = [device newBufferWithLength:(NSUInteger)hdr_size options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (!hdr) {
                if (a->handle) {
                    id<MTLAccelerationStructure> old_as = (id<MTLAccelerationStructure>)CFBridgingRelease((void *)(uintptr_t)a->handle);
                    unmake_resident(old_as);
                    a->handle = 0;
                }
                return 0;
            }
            memset(hdr.contents, 0, (size_t)hdr_size);
            u64 *words = (u64 *)hdr.contents;
            words[0] = as.gpuResourceID._impl;
            if (n_contrib > 0) {
                memcpy((uint8_t *)hdr.contents + 64, (const void *)(uintptr_t)a->contrib_ptr, (size_t)(n_contrib * 4));
                words[1] = hdr.gpuAddress + 64; // addressOfInstanceContributions
            } else {
                words[1] = 0;
            }
            make_resident_rt(hdr);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)hdr.allocatedSize);
            a->header_handle = hand_out(hdr);
            a->header_gpu_va = hdr.gpuAddress;
            commit_residency_rt();
        } else if (a->kind == 0 && !do_refit) {
            commit_residency_rt();
        }

        commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
        id<MTLCommandBuffer> cb = nil;
        if (a->kind == 1) {
            pthread_mutex_lock(&submit_lock);
            u64 wait_val = atomic_load_explicit(&rt_event_val, memory_order_acquire);
            cb = new_command_buffer(queue, 1, do_refit ? @"rt-tlas-refit" : @"rt-tlas-build");
            if (queue_order_event && queue_order_seq > 0) {
                order_wait(cb, queue_order_seq);
            }
            if (rt_event && wait_val > 0 && rt_event.signaledValue < wait_val) {
                [cb encodeWaitForEvent:rt_event value:wait_val];
            }
            atomic_store_explicit(&rt_event_waited, wait_val, memory_order_release);
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            if (rt_err_info > 0) enc.label = do_refit ? @"rt-tlas-refit" : @"rt-tlas-build";
            if (do_refit) {
                [enc refitAccelerationStructure:as descriptor:desc destination:as scratchBuffer:scratch scratchBufferOffset:0];
            } else {
                [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
            }
            [enc endEncoding];
            u64 rt_qseq = queue_order_event ? ++queue_order_seq : 0;
            if (rt_qseq > 0) order_signal(cb, rt_qseq);
            u64 tsig = 0;
            if (rt_tlas_event) {
                tsig = atomic_fetch_add_explicit(&rt_tlas_event_val, 1, memory_order_acq_rel) + 1;
                [cb encodeSignalEvent:rt_tlas_event value:tsig];
            }
            a->count = tsig;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusError) {
                    if (error_word) atomic_fetch_add(error_word, 1);
                    if (rt_qseq > 0) order_release(rt_qseq);
                    if (tsig) bump_shared_event(rt_tlas_event, tsig);
                    gpu_error(done.error);
                    if (rt_err_info > 0) {
                        static _Atomic u64 rtsaid;
                        if (atomic_fetch_add(&rtsaid, 1) < 4) {
                            fprintf(stderr, "macbox_metal: rt TLAS command buffer failed: code %ld, %s\n",
                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                            log_encoder_infos(done.error);
                        }
                    }
                }
            }];
            attach_residency(cb);
            [cb commit];
            pthread_mutex_unlock(&submit_lock);
        } else {
            os_unfair_lock_lock(&rt_queue_lock);
            id<MTLCommandQueue> bq = rt_queue ? rt_queue : queue;
            cb = new_command_buffer(bq, 1, do_refit ? @"rt-blas-refit" : @"rt-blas-build");
            if ((a->flags & (2 | 8)) && event) {
                u64 d_ser = atomic_load_explicit(&last_direct_serial, memory_order_acquire);
                if (d_ser > 0 && event.signaledValue < d_ser) {
                    [cb encodeWaitForEvent:event value:d_ser];
                }
            }
            if ((a->flags & (2 | 8)) && compute_event) {
                u64 c_ser = atomic_load_explicit(&last_compute_serial, memory_order_acquire);
                if (c_ser > 0 && compute_event.signaledValue < c_ser) {
                    [cb encodeWaitForEvent:compute_event value:c_ser];
                }
            }
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            if (rt_err_info > 0) enc.label = do_refit ? @"rt-blas-refit" : @"rt-blas-build";
            if (do_refit) {
                [enc refitAccelerationStructure:as descriptor:desc destination:as scratchBuffer:scratch scratchBufferOffset:0];
            } else {
                [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
            }
            [enc endEncoding];
            u64 sig = 0;
            if (rt_event) {
                sig = atomic_fetch_add_explicit(&rt_event_val, 1, memory_order_acq_rel) + 1;
                if (do_refit) {
                    u64 cur_r = atomic_load_explicit(&rt_refit_event_val, memory_order_relaxed);
                    while (sig > cur_r && !atomic_compare_exchange_weak_explicit(&rt_refit_event_val, &cur_r, sig, memory_order_release, memory_order_relaxed)) {}
                }
                [cb encodeSignalEvent:rt_event value:sig];
            }
            atomic_fetch_add_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _cb) {
                if (_cb.status == MTLCommandBufferStatusError) {
                    if (error_word) atomic_fetch_add(error_word, 1);
                    if (sig) bump_shared_event(rt_event, sig);
                    gpu_error(_cb.error);
                    if (rt_err_info > 0) {
                        static _Atomic u64 rbsaid;
                        if (atomic_fetch_add(&rbsaid, 1) < 4) {
                            fprintf(stderr, "macbox_metal: rt BLAS command buffer failed: code %ld, %s\n",
                                    (long)_cb.error.code, _cb.error.localizedDescription.UTF8String ?: "?");
                            log_encoder_infos(_cb.error);
                        }
                    }
                }
                atomic_fetch_sub_explicit(&rt_blas_inflight, 1, memory_order_relaxed);
            }];
            attach_residency(cb);
            [cb commit];
            os_unfair_lock_unlock(&rt_queue_lock);
        }
        if (a->flags & 1) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                gpu_error(cb.error);
                return 0;
            }
        }
        a->ok = 1;
    }
    return 0;
}

// Fast Unix-side SIGSEGV/SIGBUS + direct mprotect write-watch path.
// Bypasses Wine's Win64 CONTEXT / KiUserExceptionDispatcher / VEH / VirtualProtect
// round-trip on guarded 64 KiB pages while chaining all other faults to Wine.
#define WATCH_L1_LEN (1u << 16)
#define WATCH_L2_WORDS 1024u
#define WATCH_RING_LEN (1u << 17)
#define WATCH_RING_MASK (WATCH_RING_LEN - 1u)

static _Atomic(atomic_uint_fast64_t *) watch_l1[WATCH_L1_LEN];
static _Atomic(atomic_uint_fast64_t *) watch_opened_l1[WATCH_L1_LEN];
static atomic_uint_fast64_t watch_dirty_ring[WATCH_RING_LEN];
static atomic_uint_fast64_t watch_dirty_tail;
static atomic_uint_fast64_t watch_unix_faults;
static os_unfair_lock watch_alloc_lock = OS_UNFAIR_LOCK_INIT;
static int watch_installed = 0;
static struct sigaction watch_prev_segv;
static struct sigaction watch_prev_bus;

static atomic_uint_fast64_t *watch_get_or_alloc(_Atomic(atomic_uint_fast64_t *) *table, u64 l1_idx)
{
    if (l1_idx >= WATCH_L1_LEN) return NULL;
    atomic_uint_fast64_t *p = atomic_load_explicit(&table[l1_idx], memory_order_acquire);
    if (__builtin_expect(p != NULL, 1)) return p;
    os_unfair_lock_lock(&watch_alloc_lock);
    p = atomic_load_explicit(&table[l1_idx], memory_order_relaxed);
    if (!p) {
        p = (atomic_uint_fast64_t *)calloc(WATCH_L2_WORDS, sizeof(atomic_uint_fast64_t));
        if (p) atomic_store_explicit(&table[l1_idx], p, memory_order_release);
    }
    os_unfair_lock_unlock(&watch_alloc_lock);
    return p;
}

static inline void watch_chain_prev(int sig, siginfo_t *si, void *uctx)
{
    struct sigaction *prev = (sig == SIGBUS) ? &watch_prev_bus : &watch_prev_segv;
    if ((prev->sa_flags & SA_SIGINFO) && prev->sa_sigaction) {
        prev->sa_sigaction(sig, si, uctx);
    } else if (prev->sa_handler && prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN) {
        prev->sa_handler(sig);
    } else {
        signal(sig, SIG_DFL);
        raise(sig);
    }
}

static void watch_unix_sig_handler(int sig, siginfo_t *si, void *uctx)
{
    if (!si || !si->si_addr) {
        watch_chain_prev(sig, si, uctx);
        return;
    }
    uintptr_t addr = (uintptr_t)si->si_addr;
    u64 page = (u64)(addr >> 16);
    u64 l1_idx = page >> 16;
    if (l1_idx < WATCH_L1_LEN) {
        atomic_uint_fast64_t *l2 = atomic_load_explicit(&watch_l1[l1_idx], memory_order_acquire);
        if (l2) {
            u64 widx = (page >> 6) & (WATCH_L2_WORDS - 1u);
            u64 mask = 1ull << (page & 63u);
            u64 old = atomic_fetch_and_explicit(&l2[widx], ~mask, memory_order_acq_rel);
            if (old & mask) {
                atomic_uint_fast64_t *ol2 = atomic_load_explicit(&watch_opened_l1[l1_idx], memory_order_acquire);
                if (ol2) atomic_fetch_or_explicit(&ol2[widx], mask, memory_order_release);
                u64 slot = atomic_fetch_add_explicit(&watch_dirty_tail, 1, memory_order_acq_rel);
                atomic_store_explicit(&watch_dirty_ring[slot & WATCH_RING_MASK], page, memory_order_release);
                mprotect((void *)(uintptr_t)(page << 16), 65536, PROT_READ | PROT_WRITE);
                atomic_fetch_add_explicit(&watch_unix_faults, 1, memory_order_relaxed);
                return;
            }
        }
        atomic_uint_fast64_t *ol2 = atomic_load_explicit(&watch_opened_l1[l1_idx], memory_order_acquire);
        if (ol2) {
            u64 widx = (page >> 6) & (WATCH_L2_WORDS - 1u);
            u64 mask = 1ull << (page & 63u);
            if (atomic_load_explicit(&ol2[widx], memory_order_acquire) & mask) {
                if (mprotect((void *)(uintptr_t)(page << 16), 65536, PROT_READ | PROT_WRITE) == 0) {
                    return;
                }
                atomic_fetch_and_explicit(&ol2[widx], ~mask, memory_order_release);
            }
        }
    }
    watch_chain_prev(sig, si, uctx);
}

struct watch_op_args {
    u64 op;         // 0 = init, 1 = protect_ro, 2 = protect_rw
    u64 from;       // 64 KiB page index start
    u64 to;         // 64 KiB page index end (exclusive)
    u64 ring_ptr;   // out (op=0)
    u64 tail_ptr;   // out (op=0)
    u64 faults_ptr; // out (op=0)
    u64 l1_ptr;     // out (op=0)
    u64 ok;         // out
};

static NTSTATUS watch_op(void *p)
{
    struct watch_op_args *a = p;
    a->ok = 0;
    if (a->op == 0) {
        const char *env = getenv("MACBOX_UNIX_WATCH");
        if (env && strcmp(env, "0") == 0) return 0;
        os_unfair_lock_lock(&watch_alloc_lock);
        if (!watch_installed) {
            struct sigaction cur_segv, cur_bus;
            memset(&cur_segv, 0, sizeof(cur_segv));
            memset(&cur_bus, 0, sizeof(cur_bus));
            sigaction(SIGSEGV, NULL, &cur_segv);
            sigaction(SIGBUS, NULL, &cur_bus);
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_sigaction = watch_unix_sig_handler;
            sa.sa_flags = SA_SIGINFO | (cur_segv.sa_flags & SA_ONSTACK);
            sigemptyset(&sa.sa_mask);
            if (sigaction(SIGSEGV, &sa, &watch_prev_segv) == 0) {
                sa.sa_flags = SA_SIGINFO | (cur_bus.sa_flags & SA_ONSTACK);
                sigaction(SIGBUS, &sa, &watch_prev_bus);
                watch_installed = 1;
            }
        }
        os_unfair_lock_unlock(&watch_alloc_lock);
        if (!watch_installed) return 0;
        a->ring_ptr = (u64)(uintptr_t)watch_dirty_ring;
        a->tail_ptr = (u64)(uintptr_t)&watch_dirty_tail;
        a->faults_ptr = (u64)(uintptr_t)&watch_unix_faults;
        a->l1_ptr = (u64)(uintptr_t)watch_l1;
        a->ok = 1;
        return 0;
    }
    if (!watch_installed || a->from >= a->to) return 0;
    if (a->op == 1) {
        // Protect RO: arm bitmap BEFORE mprotect(PROT_READ) so no fault arrives unguarded.
        for (u64 pg = a->from; pg < a->to; pg++) {
            u64 l1_idx = pg >> 16;
            atomic_uint_fast64_t *l2 = watch_get_or_alloc(watch_l1, l1_idx);
            atomic_uint_fast64_t *ol2 = watch_get_or_alloc(watch_opened_l1, l1_idx);
            if (!l2 || !ol2) return 0;
            u64 widx = (pg >> 6) & (WATCH_L2_WORDS - 1u);
            u64 mask = 1ull << (pg & 63u);
            atomic_fetch_and_explicit(&ol2[widx], ~mask, memory_order_release);
            atomic_fetch_or_explicit(&l2[widx], mask, memory_order_release);
        }
        size_t bytes = (size_t)((a->to - a->from) << 16);
        if (mprotect((void *)(uintptr_t)(a->from << 16), bytes, PROT_READ) == 0) {
            a->ok = 1;
            return 0;
        }
        // Failed (e.g. unmapped page in run): disarm bits and restore RW on partial run.
        for (u64 pg = a->from; pg < a->to; pg++) {
            u64 l1_idx = pg >> 16;
            atomic_uint_fast64_t *l2 = atomic_load_explicit(&watch_l1[l1_idx], memory_order_acquire);
            if (l2) {
                u64 widx = (pg >> 6) & (WATCH_L2_WORDS - 1u);
                u64 mask = 1ull << (pg & 63u);
                atomic_fetch_and_explicit(&l2[widx], ~mask, memory_order_release);
            }
        }
        if (a->to - a->from > 1) {
            for (u64 pg = a->from; pg < a->to; pg++) {
                mprotect((void *)(uintptr_t)(pg << 16), 65536, PROT_READ | PROT_WRITE);
            }
        }
        return 0;
    }
    if (a->op == 2) {
        // Protect RW: mark opened, clear guarded, mprotect(RW), then clear opened.
        for (u64 pg = a->from; pg < a->to; pg++) {
            u64 l1_idx = pg >> 16;
            atomic_uint_fast64_t *ol2 = atomic_load_explicit(&watch_opened_l1[l1_idx], memory_order_acquire);
            atomic_uint_fast64_t *l2 = atomic_load_explicit(&watch_l1[l1_idx], memory_order_acquire);
            u64 widx = (pg >> 6) & (WATCH_L2_WORDS - 1u);
            u64 mask = 1ull << (pg & 63u);
            if (ol2) atomic_fetch_or_explicit(&ol2[widx], mask, memory_order_release);
            if (l2) atomic_fetch_and_explicit(&l2[widx], ~mask, memory_order_release);
        }
        size_t bytes = (size_t)((a->to - a->from) << 16);
        int rc = mprotect((void *)(uintptr_t)(a->from << 16), bytes, PROT_READ | PROT_WRITE);
        for (u64 pg = a->from; pg < a->to; pg++) {
            u64 l1_idx = pg >> 16;
            atomic_uint_fast64_t *ol2 = atomic_load_explicit(&watch_opened_l1[l1_idx], memory_order_acquire);
            if (ol2) {
                u64 widx = (pg >> 6) & (WATCH_L2_WORDS - 1u);
                u64 mask = 1ull << (pg & 63u);
                atomic_fetch_and_explicit(&ol2[widx], ~mask, memory_order_release);
            }
        }
        a->ok = (rc == 0) ? 1 : 0;
        return 0;
    }
    return 0;
}

// 23: CPU memory wiring (mlock/munlock) for deferred CPU-only title commits,
// preventing macOS VM compression and swap while enforcing a hard wired-RAM
// headroom cap so the host OS always retains breathing room.
// op: 0 = lock [va, va + len), 1 = unlock [va, va + len), 2 = query stats,
// 3 = the device's allocated size, 4 = the process's physical footprint,
// 5 = the bytes the memory budget measures (`metal_owned_bytes`) and the footprint.
struct mlock_op_args { u64 op, va, len, ok, locked_bytes, budget_bytes; };

static u64 mlock_total_wire_cap(void)
{
    u64 cap = 0;
    if (host_mem_bytes > 0) {
        u64 reserve = host_mem_bytes >= (16ull << 30) ? (4ull << 30) : (host_mem_bytes / 4);
        cap = host_mem_bytes > reserve ? (host_mem_bytes - reserve) : 0;
    }
    if (host_wire_limit_bytes > 0) {
        u64 wire_cap = host_wire_limit_bytes > (2ull << 30)
            ? (host_wire_limit_bytes - (2ull << 30))
            : (host_wire_limit_bytes * 3 / 4);
        if (cap == 0 || wire_cap < cap) cap = wire_cap;
    }
    return cap;
}

static u64 mlock_env_max_bytes(void)
{
    static u64 cached = UINT64_MAX;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *e = getenv("MACBOX_MLOCK_MAX_MB");
        if (e && e[0]) {
            char *end = NULL;
            unsigned long long mb = strtoull(e, &end, 10);
            if (end && end != e && mb > 0) {
                cached = (u64)mb << 20;
            }
        }
    });
    return cached;
}

static NTSTATUS mlock_op(void *p)
{
    struct mlock_op_args *a = p;
    a->ok = 0;
    u64 total_cap = mlock_total_wire_cap();
    u64 gpu_wired = device ? (u64)device.currentAllocatedSize : 0;
    u64 avail = total_cap > gpu_wired ? (total_cap - gpu_wired) : 0;
    u64 max_mlock = mlock_env_max_bytes();
    if (max_mlock < avail) avail = max_mlock;
    a->budget_bytes = avail;

    if (a->op == 2) {
        a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        a->ok = 1;
        return 0;
    }
    if (a->op == 3) {
        a->budget_bytes = gpu_wired;
        a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        a->ok = 1;
        return 0;
    }
    if (a->op == 4) {
        a->budget_bytes = phys_footprint_bytes();
        a->ok = a->budget_bytes != 0;
        return 0;
    }
    if (a->op == 5) {
        a->budget_bytes = metal_owned_bytes();
        a->locked_bytes = phys_footprint_bytes();
        a->ok = 1;
        return 0;
    }

    if (a->va == 0 || a->len == 0) {
        a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        return 0;
    }

    long ps = sysconf(_SC_PAGESIZE);
    u64 page = ps > 0 ? (u64)ps : 4096ull;
    u64 start = a->va & ~(page - 1);
    u64 end = (a->va + a->len + page - 1) & ~(page - 1);
    if (end <= start) {
        a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        return 0;
    }
    u64 alen = end - start;

    if (a->op == 0) {
        // Reserve budget atomically before calling mlock() so concurrent
        // allocations cannot overshoot the wired headroom cap.
        u64 cur = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        for (;;) {
            if (alen > avail || cur > avail - alen) {
                if (atomic_fetch_add_explicit(&mlock_capped_total, 1, memory_order_relaxed) == 0) {
                    fprintf(stderr,
                            "macbox_metal: mlock headroom cap reached (locked %.1f GiB, gpu %.1f GiB, cap %.1f GiB); "
                            "leaving further CPU commits pageable\n",
                            cur / 1073741824.0, gpu_wired / 1073741824.0, total_cap / 1073741824.0);
                }
                a->locked_bytes = cur;
                return 0;
            }
            if (atomic_compare_exchange_weak_explicit(&mlock_locked_bytes, &cur, cur + alen,
                                                      memory_order_acq_rel, memory_order_relaxed)) {
                break;
            }
        }
        if (mlock((const void *)(uintptr_t)start, (size_t)alen) == 0) {
            a->ok = 1;
            a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        } else {
            // Roll back reservation on failure (e.g., PROT_NONE or kernel limit).
            u64 now = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
            while (!atomic_compare_exchange_weak_explicit(
                       &mlock_locked_bytes, &now, now > alen ? (now - alen) : 0,
                       memory_order_acq_rel, memory_order_relaxed)) {}
            a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        }
        return 0;
    }

    if (a->op == 1) {
        int rc = munlock((const void *)(uintptr_t)start, (size_t)alen);
        u64 now = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        while (!atomic_compare_exchange_weak_explicit(
                   &mlock_locked_bytes, &now, now > alen ? (now - alen) : 0,
                   memory_order_acq_rel, memory_order_relaxed)) {}
        a->ok = (rc == 0) ? 1 : 0;
        a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
        return 0;
    }

    a->locked_bytes = atomic_load_explicit(&mlock_locked_bytes, memory_order_relaxed);
    return 0;
}

struct thread_qos_args {
    u64 qos_class;
    u64 relative;
    u64 rt_period_ns;
    u64 rt_comp_ns;
    u64 rt_constraint_ns;
    u64 ok;
    u64 qos_rc;
    u64 rt_kr;
};

static NTSTATUS set_thread_qos(void *p)
{
    struct thread_qos_args *a = p;
    int rc = pthread_set_qos_class_self_np((qos_class_t)a->qos_class, (int)(int64_t)a->relative);
    a->qos_rc = (u64)(int64_t)rc;
    a->rt_kr = 0;
    int ok = (rc == 0);
    if (a->rt_period_ns > 0) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        double ns_to_abs = (double)tb.denom / (double)tb.numer;
        thread_time_constraint_policy_data_t tc;
        tc.period = (uint32_t)((double)a->rt_period_ns * ns_to_abs);
        tc.computation = (uint32_t)((double)a->rt_comp_ns * ns_to_abs);
        tc.constraint = (uint32_t)((double)a->rt_constraint_ns * ns_to_abs);
        tc.preemptible = 1;
        kern_return_t kr = thread_policy_set(
            pthread_mach_thread_np(pthread_self()),
            THREAD_TIME_CONSTRAINT_POLICY,
            (thread_policy_t)&tc,
            THREAD_TIME_CONSTRAINT_POLICY_COUNT
        );
        a->rt_kr = (u64)(int64_t)kr;
        if (kr == KERN_SUCCESS) ok = 1;
    } else if (!ok) {
        thread_precedence_policy_data_t prec;
        prec.importance = 31;
        kern_return_t kr = thread_policy_set(
            pthread_mach_thread_np(pthread_self()),
            THREAD_PRECEDENCE_POLICY,
            (thread_policy_t)&prec,
            THREAD_PRECEDENCE_POLICY_COUNT
        );
        a->rt_kr = (u64)(int64_t)kr;
        if (kr == KERN_SUCCESS) ok = 1;
    }
    a->ok = ok ? 1 : 0;
    return 0;
}

static int cold_pageout_enabled(void)
{
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("MACBOX_COLD_PAGEOUT");
        cached = !(e && (!strcmp(e, "0") || !strcasecmp(e, "off") || !strcasecmp(e, "false")));
    }
    return cached;
}

// 25: puts a wrap in (`resident=1`) or takes it out (`resident=0`) of the
// residency set (`MACBOX_COLD_UNRESIDENT`), letting macOS compress/reclaim
// untouched title memory (Copy-1 wraps whose textures are already mirrored in
// Copy-2 MTLTextures) instead of doubling physical RAM usage.
struct residency_args { u64 handle, resident; };
static NTSTATUS set_residency(void *p)
{
    if (gpu_dead()) return 0;
    struct residency_args *a = p;
    if (!a->handle) return 0;
    id<MTLAllocation> b = OBJ(a->handle);
    if (!b) return 0;
    if (a->resident) {
        make_resident_wrap(b);
        commit_residency_recent_now();
    } else {
        unmake_resident_wrap(b);
        os_unfair_lock_lock(&residency_lock);
        residency_flush_removals = 1;
        os_unfair_lock_unlock(&residency_lock);
#ifdef MADV_PAGEOUT
        if (cold_pageout_enabled() && [b conformsToProtocol:@protocol(MTLBuffer)]) {
            id<MTLBuffer> mb = (id<MTLBuffer>)b;
            void *ptr = mb.contents;
            size_t len = (size_t)mb.length;
            if (ptr && len >= 65536) {
                (void)madvise(ptr, len, MADV_PAGEOUT);
            }
        }
#endif
    }
    return 0;
}

// 26: clean GPU teardown before process exit or after macOS revokes GPU access.
// Drains healthy in-flight work briefly, CPU-signals all MTLSharedEvents so
// cross-queue barriers never wedge AGXDeviceUserClient in kernel P_WEXIT, and
// ends residency on all residency sets so wired GPU memory is released.
struct shutdown_args { u64 flags, drained, events_bumped, residency_ended; };

static int trylock_mutex_ms(pthread_mutex_t *m, u64 timeout_ms)
{
    u64 deadline = now_ns() + timeout_ms * 1000000ull;
    for (;;) {
        if (pthread_mutex_trylock(m) == 0) return 1;
        if (now_ns() >= deadline) return 0;
        usleep(1000);
    }
}

static int trylock_unfair_ms(os_unfair_lock *l, u64 timeout_ms)
{
    u64 deadline = now_ns() + timeout_ms * 1000000ull;
    for (;;) {
        if (os_unfair_lock_trylock(l)) return 1;
        if (now_ns() >= deadline) return 0;
        usleep(1000);
    }
}

static void teardown_gpu_state(const char *why, int for_exit, u64 *out_drained, u64 *out_bumped, u64 *out_res)
{
    if (!device) {
        if (out_drained) *out_drained = 0;
        if (out_bumped) *out_bumped = 0;
        if (out_res) *out_res = 0;
        return;
    }
    atomic_store_explicit(&gpu_stopping, 1, memory_order_seq_cst);
    int have_submit = trylock_mutex_ms(&submit_lock, 300);

    u64 s0 = last_serial;
    u64 d0 = last_direct_serial;
    u64 c0 = last_compute_serial;
    u64 rt0 = atomic_load_explicit(&rt_event_val, memory_order_acquire);
    u64 rtt0 = atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire);

    int revoked = atomic_load_explicit(&gpu_revoked, memory_order_acquire);
    int all_drained = 0;
    if (for_exit && !revoked) {
        if (event && d0 > 0 && event.signaledValue < d0) [event waitUntilSignaledValue:d0 timeoutMS:2500];
        if (compute_event && c0 > 0 && compute_event.signaledValue < c0) [compute_event waitUntilSignaledValue:c0 timeoutMS:2500];
        if (rt_event && rt0 > 0 && rt_event.signaledValue < rt0) [rt_event waitUntilSignaledValue:rt0 timeoutMS:300];
        if (rt_tlas_event && rtt0 > 0 && rt_tlas_event.signaledValue < rtt0) [rt_tlas_event waitUntilSignaledValue:rtt0 timeoutMS:300];
        if (ap_done_ev && ap_done_seq > 0 && ap_done_ev.signaledValue < ap_done_seq) [ap_done_ev waitUntilSignaledValue:ap_done_seq timeoutMS:500];
        all_drained = 1;
        if (event && d0 > 0 && event.signaledValue < d0) all_drained = 0;
        if (compute_event && c0 > 0 && compute_event.signaledValue < c0) all_drained = 0;
        if (rt_event && rt0 > 0 && rt_event.signaledValue < rt0) all_drained = 0;
        if (rt_tlas_event && rtt0 > 0 && rt_tlas_event.signaledValue < rtt0) all_drained = 0;
        if (ap_done_ev && ap_done_seq > 0 && ap_done_ev.signaledValue < ap_done_seq) all_drained = 0;
    }

    // Ensure async present worker is idle before ending residency so it cannot
    // submit a command buffer referencing unresident allocations during exit.
    if (for_exit && ap_started && trylock_mutex_ms(&ap_lock, 300)) {
        u64 ap_deadline = now_ns() + 300000000ull;
        while (ap_working && now_ns() < ap_deadline) {
            pthread_mutex_unlock(&ap_lock);
            usleep(2000);
            if (!trylock_mutex_ms(&ap_lock, 50)) goto ap_done_wait;
        }
        ap_has_job = 0;
        ap_pending.out_c = nil;
        ap_pending.cur_c = nil;
        ap_pending.ov_c = nil;
        ap_pending.pov_c = nil;
        ap_pending.pipe = nil;
        pthread_mutex_unlock(&ap_lock);
    }
ap_done_wait:

    s0 = last_serial;
    d0 = last_direct_serial;
    c0 = last_compute_serial;
    rt0 = atomic_load_explicit(&rt_event_val, memory_order_acquire);
    rtt0 = atomic_load_explicit(&rt_tlas_event_val, memory_order_acquire);
    u64 max_d = s0 > d0 ? s0 : d0;
    u64 max_c = s0 > c0 ? s0 : c0;
    u64 bumped = 0;
    bumped += (u64)bump_shared_event(event, max_d + 1024);
    // During process exit, never submit a fresh `order_recovery_queue` command
    // buffer via `order_release` right before ending residency and exiting:
    // an unwaited CB on exit can wedge AGXDeviceUserClient in kernel `?E`.
    if (!for_exit && (!all_drained || revoked)) {
        bumped += (u64)order_release(queue_order_seq + 1024);
    } else {
        bumped += (u64)bump_shared_event(queue_order_event, queue_order_seq + 1024);
    }
    if (!for_exit && (!all_drained || revoked)) {
        bumped += (u64)compute_order_release(compute_order_seq + 1024);
    } else {
        bumped += (u64)bump_shared_event(compute_order_event, compute_order_seq + 1024);
    }
    bumped += (u64)bump_shared_event(compute_event, max_c + 1024);
    bumped += (u64)bump_shared_event(rt_event, rt0 + 1024);
    bumped += (u64)bump_shared_event(rt_tlas_event, rtt0 + 1024);
    bumped += (u64)bump_shared_event(ap_ready_ev, ap_ready_seq + 1024);
    bumped += (u64)bump_shared_event(ap_done_ev, ap_done_seq + 1024);
    if (s0 > 0) mark_serial_done(s0);

    if (for_exit && !all_drained && !revoked) {
        // Give any CBs unblocked by the event bumps a chance to retire cleanly
        // before detaching residency sets or dropping heap references.
        usleep(100000);
        all_drained = 1;
        if (event && d0 > 0 && event.signaledValue < d0) all_drained = 0;
        if (compute_event && c0 > 0 && compute_event.signaledValue < c0) all_drained = 0;
    } else if ((!all_drained || revoked) && bumped > 0) {
        usleep(25000);
    }

    mtl4_cmd_teardown();
    if (atomic_load_explicit(&residency_ended, memory_order_acquire) == 0) {
        id<MTLCommandQueue> queues[4] = { queue, compute_queue, rt_queue, ap_queue };
        id<MTLResidencySet> sets[4] = { residency, residency_wraps, residency_recent, residency_rt };
        for (int qi = 0; qi < 4; qi++) {
            if (!queues[qi]) continue;
            for (int si = 0; si < 4; si++) {
                if (sets[si]) [queues[qi] removeResidencySet:sets[si]];
            }
        }
    }

    int ended_res = 0;
    int have_res = trylock_unfair_ms(&residency_lock, 500);
    if (have_res) {
        if (atomic_exchange(&residency_ended, 1) == 0) {
            id<MTLResidencySet> sets[4] = { residency, residency_wraps, residency_recent, residency_rt };
            for (int si = 0; si < 4; si++) {
                if (sets[si]) {
                    [sets[si] endResidency];
                    if (all_drained || !for_exit) {
                        [sets[si] removeAllAllocations];
                        [sets[si] commit];
                    }
                }
            }
            residency_added = 0;
            residency_removed = 0;
            residency_wraps_added = 0;
            residency_wraps_removed = 0;
            residency_recent_added = 0;
            residency_recent_removed = 0;
            residency_rt_added = 0;
            residency_rt_removed = 0;
            ended_res = 1;
        }
        os_unfair_lock_unlock(&residency_lock);
    }
    if (for_exit && all_drained) {
        if (trylock_unfair_ms(&tex_heap_lock, 200)) {
            [tex_heaps removeAllObjects];
            [tex_heaps_small removeAllObjects];
            [rt_heaps removeAllObjects];
            [rt_heaps_small removeAllObjects];
            os_unfair_lock_unlock(&tex_heap_lock);
        }
        if (trylock_unfair_ms(&buf_heap_lock, 200)) {
            [buf_heaps removeAllObjects];
            os_unfair_lock_unlock(&buf_heap_lock);
        }
    }

    static _Atomic int app_nap_ended;
    if (for_exit && app_nap_activity && atomic_exchange(&app_nap_ended, 1) == 0) {
        [[NSProcessInfo processInfo] endActivity:app_nap_activity];
        app_nap_activity = nil;
    }

    if (have_submit) pthread_mutex_unlock(&submit_lock);

    if (out_drained) *out_drained = (u64)all_drained;
    if (out_bumped) *out_bumped = bumped;
    if (out_res) *out_res = (u64)ended_res;

    static _Atomic int rev_logged, exit_logged;
    int should_log = for_exit ? (atomic_exchange(&exit_logged, 1) == 0) : (atomic_exchange(&rev_logged, 1) == 0);
    if (should_log) {
        fprintf(stderr, "macbox_metal: teardown (%s): drained=%d events_bumped=%llu residency_ended=%d locked=%d/%d\n",
                why ? why : "?", all_drained, bumped, ended_res, have_submit, have_res);
        fflush(stderr);
    }
}

static NTSTATUS shutdown_gpu(void *p)
{
    @autoreleasepool {
        struct shutdown_args *a = p;
        int for_exit = (!a) || ((a->flags & 1ull) == 0);
        if (for_exit) {
            // A pad keeps a trigger effect after the process that set it ends.
            struct gamepad_effect_args off = {0};
            gamepad_effect(&off);
            off.target = 1;
            gamepad_effect(&off);
        }
        u64 drained = 0, bumped = 0, res = 0;
        teardown_gpu_state(for_exit ? "process shutdown" : "requested teardown", for_exit, &drained, &bumped, &res);
        if (a) {
            a->drained = drained;
            a->events_bumped = bumped;
            a->residency_ended = res;
        }
    }
    return 0;
}

__attribute__((destructor))
static void metal_bridge_destructor(void)
{
    if (device) {
        @autoreleasepool {
            teardown_gpu_state("library unload", 1, NULL, NULL, NULL);
        }
    }
}

// Async-signal-safe SIGTERM/SIGINT/SIGHUP GPU teardown: Wine's default signal
// path terminates without running destructors, which leaves active Metal
// residency sets and MTLSharedEvent waits wedged in AGXDeviceUserClient (?E).
// Catching termination signals via a self-pipe lets a normal thread drain
// in-flight work, bump all shared events, and end residency cleanly before exit.
static int teardown_sig_pipe[2] = { -1, -1 };
static _Atomic int teardown_sig_installed;

static void teardown_sig_handler(int sig)
{
    unsigned char b = (unsigned char)(sig & 0xff);
    int fd = teardown_sig_pipe[1];
    if (fd >= 0) {
        ssize_t ignored = write(fd, &b, 1);
        (void)ignored;
    }
}

static void *teardown_sig_thread(void *arg)
{
    (void)arg;
    pthread_setname_np("macbox metal sigwait");
    unsigned char sig = 0;
    for (;;) {
        ssize_t n = read(teardown_sig_pipe[0], &sig, 1);
        if (n == 1) break;
        if (n < 0 && errno == EINTR) continue;
        return NULL;
    }
    @autoreleasepool {
        teardown_gpu_state("signal", 1, NULL, NULL, NULL);
    }
    _exit(128 + (int)sig);
}

static void install_signal_teardown_once(void)
{
    if (atomic_exchange(&teardown_sig_installed, 1) != 0) return;
    if (pipe(teardown_sig_pipe) != 0) {
        teardown_sig_pipe[0] = teardown_sig_pipe[1] = -1;
        return;
    }
    fcntl(teardown_sig_pipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(teardown_sig_pipe[1], F_SETFD, FD_CLOEXEC);
    int fl = fcntl(teardown_sig_pipe[1], F_GETFL, 0);
    if (fl >= 0) fcntl(teardown_sig_pipe[1], F_SETFL, fl | O_NONBLOCK);
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &attr, teardown_sig_thread, NULL) == 0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = teardown_sig_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        sigaction(SIGTERM, &sa, NULL);
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGHUP, &sa, NULL);
    }
    pthread_attr_destroy(&attr);
}

// 27: alias `[src, src + size)` onto `[target, target + size)` in this task via mach_vm_remap.
struct vm_remap_args { u64 target, src, size, flags, ok, kr, out_addr; };
static NTSTATUS bridge_vm_remap(void *p)
{
    struct vm_remap_args *a = p;
    mach_vm_address_t dst = (mach_vm_address_t)a->target;
    vm_prot_t cur_prot = 0, max_prot = 0;
    kern_return_t kr = mach_vm_remap(
        mach_task_self(), &dst, (mach_vm_size_t)a->size, 0, (int)a->flags,
        mach_task_self(), (mach_vm_address_t)a->src, FALSE,
        &cur_prot, &max_prot, VM_INHERIT_COPY);
    a->kr = (u64)(uint32_t)kr;
    a->out_addr = (u64)dst;
    a->ok = (kr == KERN_SUCCESS && dst == (mach_vm_address_t)a->target) ? 1 : 0;
    return 0;
}

// 28: replace `[target, target + size)` with fresh private zeroed anonymous pages.
struct vm_detach_args { u64 target, size, ok; };
static NTSTATUS vm_detach(void *p)
{
    struct vm_detach_args *a = p;
    void *res = mmap((void *)(uintptr_t)a->target, (size_t)a->size,
                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED | MAP_ANON, -1, 0);
    a->ok = (res != MAP_FAILED && (uintptr_t)res == (uintptr_t)a->target) ? 1 : 0;
    return 0;
}

// 29: macOS host memory counters via sysctlbyname (hw.memsize, kern.memorystatus_level,
// vm.compressor_bytes_used, vm.swapusage).
struct host_memory_args { u64 ok, total, level, has_compressor, compressor, has_swap, swap; };
static NTSTATUS host_memory(void *p)
{
    struct host_memory_args *a = p;
    u64 total = 0, comp = 0;
    uint32_t level = 0;
    struct xsw_usage xsu;
    memset(&xsu, 0, sizeof(xsu));
    size_t sz = sizeof(total);
    int got_total = sysctlbyname("hw.memsize", &total, &sz, NULL, 0) == 0 && sz == sizeof(total) && total > 0;
    sz = sizeof(level);
    int got_level = sysctlbyname("kern.memorystatus_level", &level, &sz, NULL, 0) == 0 && sz == sizeof(level);
    if (!got_total || !got_level) {
        a->ok = 0;
        return 0;
    }
    a->total = total;
    a->level = level > 100 ? 100 : (u64)level;
    sz = sizeof(comp);
    if (sysctlbyname("vm.compressor_bytes_used", &comp, &sz, NULL, 0) == 0 && sz == sizeof(comp)) {
        a->has_compressor = 1;
        a->compressor = comp;
    } else {
        a->has_compressor = 0;
        a->compressor = 0;
    }
    sz = sizeof(xsu);
    if (sysctlbyname("vm.swapusage", &xsu, &sz, NULL, 0) == 0 && sz == sizeof(xsu)) {
        a->has_swap = 1;
        a->swap = (u64)xsu.xsu_used;
    } else {
        a->has_swap = 0;
        a->swap = 0;
    }
    a->ok = 1;
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
    archive_stats,
    poll_mouse,
    poll_gamepad,
    rt_prebuild,
    rt_build,
    watch_op,
    mlock_op,
    set_thread_qos,
    set_residency,
    shutdown_gpu,
    bridge_vm_remap,
    vm_detach,
    host_memory,
    rumble_gamepad,
    gamepad_effect,
};
OBJC
