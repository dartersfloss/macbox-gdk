//! mac: the plain command stream the Metal library encodes
//! (tools/macos/metal-bridge.sh, `submit`): 64-bit words, each command a
//! header word (kind in bits 0-15, its length in words, header included, in
//! bits 16-31) and its operands. One stream becomes one Metal command
//! buffer, with one bridge call.
//!
//! A dispatch's root arguments (the converter's top-level argument buffer)
//! are copied into the stream's own byte area as it is recorded; their
//! addresses are written into the commands when the stream is sealed, so
//! the area may grow while recording.

/// Command kinds; tools/macos/metal-bridge.sh has the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum Kind {
    /// pipeline, resource heap, sampler heap, arguments address, argument
    /// bytes, groups x y z, threads x y z.
    Dispatch = 1,
    /// Earlier writes are visible to later commands.
    Barrier = 2,
    /// source buffer, source offset, destination buffer, destination offset, bytes.
    Copy = 3,
    /// buffer, offset, bytes, byte value.
    Fill = 4,
    /// A render pass ([`Stream::pass`]).
    Pass = 5,
    EndPass = 6,
    /// pipeline, depth-stencil state (0: none).
    RenderPipeline = 7,
    /// cull, winding, fill, depth bias, slope, clamp (float bits), depth clip.
    Raster = 8,
    Viewports = 9,
    Scissors = 10,
    BlendColor = 11,
    StencilRef = 12,
    /// stage (0 vertex, 1 fragment, 2 mesh, 3 object), arguments
    /// address, bytes, resource heap, sampler heap.
    Args = 13,
    /// primitive, vertex start, vertex count, instances, base instance.
    Draw = 14,
    /// primitive, index count, index type (0 16-bit, 1 32-bit), index
    /// buffer, index offset, instances, base vertex, base instance.
    DrawIndexed = 15,
    /// groups x y z, threads per mesh group x y z.
    DrawMesh = 16,
    /// A buffer's rows into a texture region ([`Stream::upload`]).
    Upload = 17,
    /// A texture region into a buffer's rows ([`Stream::download`]).
    Download = 18,
    /// A draw through a geometry pipeline ([`Stream::draw_geometry`]).
    DrawGeometry = 19,
    /// A texture region into another texture ([`Stream::copy_texture`]).
    CopyTexture = 20,
    /// ExecuteIndirect of one argument ([`Stream::indirect`]).
    Indirect = 21,
    /// The title's vertex buffers ([`Stream::vertex_buffers`]).
    VertexBuffers = 22,
    /// Depth-twin sync between a depth/stencil texture and its compute UAV twin.
    SyncDepth = 23,
    /// Clear a UAV buffer (u32 pattern) or writable texture (2D/2DArray/3D float/uint/sint).
    ClearUav = 25,
    /// GPU-side rectangle-list vertex expansion for an indirect non-indexed draw.
    ExpandRectsIndirect = 26,
    /// Source, destination, active input size and output size.
    SpatialUpscale = 27,
    /// MetalFX temporal (or spatial) upscaling with depth, motion vectors,
    /// exposure, reactive mask, jitter, motion scale, and sharpening.
    TemporalUpscale = 28,
    /// Hardware MSAA ResolveSubresource (color or depth, with non-RT fallback).
    Resolve = 29,
    /// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+):
    /// generates an intermediate frame from `prev_color` and `color` using
    /// depth, motion vectors, and an optional crisp UI overlay.
    #[cfg(test)]
    MetalfxInterpolate = 31,
    /// GPU compute-shader detile from wrapped title memory (or a 64 KiB page
    /// address table for multi-wrap textures) into private linear scratch,
    /// followed by a blit copy into a destination texture subresource.
    DetileUpload = 32,
}

/// Parameters for [`Stream::detile_upload`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DetileUploadArgs {
    /// Wrapped zero-copy title memory `MTLBuffer` handle (or page-table buffer when `paged`).
    pub(crate) src_buf: Handle,
    /// Byte offset inside `src_buf` (16-byte aligned).
    pub(crate) src_offset: u64,
    /// Title virtual address of `src_buf + src_offset` (0 skips fixup recording).
    pub(crate) src_va: u64,
    /// Byte span read from `src_va` by the GPU detile pass.
    pub(crate) src_len: u64,
    /// Destination `MTLTexture` handle.
    pub(crate) dst_tex: Handle,
    /// `0` = Standard (`_S`), `1` = Display (`_D`).
    pub(crate) kind: u32,
    /// `log2(element_bytes)` (`0..=4`).
    pub(crate) elog2: u32,
    /// `log2(block_bytes)` (`8`, `12`, or `16`).
    pub(crate) blog2: u32,
    /// `log2(block_width)` in elements.
    pub(crate) bw_log2: u32,
    /// `log2(block_height)` in elements.
    pub(crate) bh_log2: u32,
    /// `true` when the mip lives inside the mip-tail block.
    pub(crate) in_tail: bool,
    /// Destination mip level (`mip - base_mip`).
    pub(crate) level: u32,
    /// Destination array slice.
    pub(crate) slice: u32,
    /// Padded blocks per block-row (`m.pitch / bw`, or `0` in tail).
    pub(crate) pitch_blocks: u32,
    /// Mip-tail X/Y origin in elements (`0` outside the tail).
    pub(crate) tail_x: u32,
    pub(crate) tail_y: u32,
    /// Width/height to detile in elements (BC blocks for compressed formats).
    pub(crate) elem_w: u32,
    pub(crate) elem_h: u32,
    /// Starting element row (`0` for a full subresource, `rows.start` for a band).
    pub(crate) row_start: u32,
    /// Linear scratch row pitch in bytes (16-byte aligned).
    pub(crate) dst_row_bytes: u64,
    /// Destination texel origin `[x, y]`.
    pub(crate) origin: [u32; 2],
    /// Destination texel extent `[w, h]`.
    pub(crate) size: [u32; 2],
    /// When `true`, `src_buf + src_offset` holds a `u64` table of 64 KiB page
    /// GPU base addresses covering the tiled subresource instead of raw bytes.
    pub(crate) paged: bool,
    /// Byte offset (`start_va & 0xFFFF`) within the first 64 KiB page when `paged` is true.
    pub(crate) page_off: u16,
}

impl DetileUploadArgs {
    /// Packs `kind`, `elog2`, `blog2`, `bw_log2`, `bh_log2`, `in_tail`, `paged`,
    /// `level`, `slice`, and `page_off` into operand word 3 of `K_DETILE_UPLOAD`.
    pub(crate) fn packed_meta(&self) -> u64 {
        u64::from(self.kind & 1)
            | (u64::from(self.elog2 & 7) << 1)
            | (u64::from(self.blog2 & 31) << 4)
            | (u64::from(self.bw_log2 & 15) << 9)
            | (u64::from(self.bh_log2 & 15) << 13)
            | (u64::from(self.in_tail) << 17)
            | (u64::from(self.paged) << 18)
            | (u64::from(self.level & 0xff) << 24)
            | (u64::from(self.slice & 0xffff) << 32)
            | (u64::from(self.page_off) << 48)
    }
}

/// Parameters for [`Stream::metalfx_interpolate`].
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetalfxInterpolate {
    pub(crate) color: Handle,
    pub(crate) prev_color: Handle,
    pub(crate) depth: Handle,
    pub(crate) motion: Handle,
    pub(crate) ui: Handle,
    pub(crate) output: Handle,
    /// Motion vector scale in input-depth/motion pixel units (NOT output/input).
    pub(crate) motion_scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) delta_time: f32,
    pub(crate) near_plane: f32,
    pub(crate) far_plane: f32,
    pub(crate) fov_deg: f32,
    pub(crate) aspect_ratio: f32,
    pub(crate) reset_history: bool,
    pub(crate) depth_reversed: bool,
    pub(crate) ui_composited: bool,
}

/// What an indirect execution runs per record ([`Stream::indirect`]).
pub(crate) enum Indirect<'a> {
    Draw { primitive: u64 },
    Indexed { primitive: u64, wide: bool, index: (Handle, u64) },
    Dispatch { pipeline: Handle, threads: [u64; 3], heaps: (Handle, Handle), arguments: &'a [u8] },
    Mesh { threads: [u64; 3] },
    Geometry { sizes: GeometrySizes, indices: Option<GeometryIndices> },
}

/// A render pass attachment: texture, mip level, array slice, load (0 load,
/// 1 clear, 2 don't care) and store (0 store, 1 don't care).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Attachment {
    pub(crate) texture: Handle,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    pub(crate) load: u8,
    pub(crate) store: u8,
}

impl Attachment {
    fn place(&self) -> u64 {
        u64::from(self.level) | u64::from(self.slice) << 16
    }

    fn actions(&self) -> u64 {
        u64::from(self.load) | u64::from(self.store) << 8
    }
}

/// A Metal shader stage of a render pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum RenderStage {
    Vertex = 0,
    Fragment = 1,
    Mesh = 2,
    /// A geometry pipeline's vertex program (the converter's emulation).
    Object = 3,
}

/// A geometry pipeline's draw sizes (`Metal::render_pipeline`): vertices per
/// object thread group, input triangles per mesh thread group, instances of
/// the geometry program.
pub(crate) type GeometrySizes = [u64; 3];

/// A geometry draw's indices: 16-bit or 32-bit (`wide`), at a GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeometryIndices {
    pub(crate) wide: bool,
    pub(crate) address: u64,
}

/// Two floats as one word, the first in the low half.
fn pair(a: f32, b: f32) -> u64 {
    u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32
}

/// A handle the library handed out (a retained object), as it sees it.
pub(crate) type Handle = u64;

/// Where a title address resolved when the stream was recorded went in it,
/// to resolve again when it is submitted ([`Stream::resolved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fix {
    /// `words[handle]` a buffer, `words[offset]` the byte offset in it.
    Place { handle: usize, offset: usize },
    /// `words[word]` a buffer handle (e.g. a per-resource barrier operand).
    Handle { word: usize },
    /// `words[word]` a GPU address.
    Gpu { word: usize },
    /// The 8 bytes at byte `byte` of argument unit `unit`: a GPU address.
    Bytes { unit: usize, byte: usize },
    /// The 4 bytes at byte `byte` of argument unit `unit`: a root view's
    /// heap pair index (`pages::pair_index_of(first, id) + uav`).
    PairIndex { unit: usize, byte: usize, first: u32, uav: bool },
    /// The 4 bytes at byte `byte` of argument unit `unit`: a root view's
    /// byte offset in its wrap.
    WrapOffset { unit: usize, byte: usize },
}

/// One argument-buffer fixup collected while building a stage's arguments.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ArgFix {
    Gpu { byte: usize, va: u64, len: u64 },
    PairIndex { byte: usize, va: u64, first: u32, uav: bool },
    WrapOffset { byte: usize, va: u64 },
}

/// A title address (`va`, `len` bytes from it) and where it went.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fixup {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) fix: Fix,
}

/// A recorded stream.
#[derive(Default)]
pub(crate) struct Stream {
    words: Vec<u64>,
    /// Root-argument bytes, 16-byte aligned per dispatch.
    bytes: Vec<u128>,
    /// (word index of an argument address, its offset in `bytes` in units of 16 bytes).
    patches: Vec<(usize, usize)>,
    commands: usize,
    /// Title addresses its commands name. A title records a list once and
    /// may execute it frames on, after remapping pages behind those
    /// addresses: as on D3D12, an address means what is mapped there when
    /// the GPU runs it, so each is resolved again at submission (resolved
    /// once, a list kept GPU addresses of pages the title had given to
    /// other data: the GPU wrote into it and the title crashed, and
    /// released ones faulted the GPU).
    fixups: Vec<Fixup>,
    /// The first operand word of the last command recorded.
    last_op: usize,
    /// The argument unit the last command kept.
    last_kept: usize,
    /// Whether the most recently pushed command was a barrier (deduplicates consecutive barriers).
    last_barrier: bool,
}

impl Stream {
    /// Encoded header word of a standalone `Kind::Barrier` command.
    pub(crate) const BARRIER_WORD: u64 = Kind::Barrier as u64 | (1u64 << 16);
    /// Header flag on `Kind::Barrier`: texture-only barrier that cannot
    /// synchronize indirect argument buffers (`metal-bridge.sh::K_BARRIER_NO_IND`).
    pub(crate) const BARRIER_NO_INDIRECT_BIT: u64 = 1u64 << 32;
    /// Header flag on `Kind::Barrier`: narrow compute barrier scope to textures only.
    pub(crate) const BARRIER_SCOPE_TEX_ONLY_BIT: u64 = 1u64 << 33;
    /// Header flag on `Kind::Barrier`: narrow compute barrier scope to buffers only.
    pub(crate) const BARRIER_SCOPE_BUF_ONLY_BIT: u64 = 1u64 << 34;
    /// Header flag on `Kind::Barrier`: non-compute transition (no UAV/COMMON
    /// involvement); skip compute-to-compute memoryBarrierWithScope.
    pub(crate) const BARRIER_NO_COMPUTE_BIT: u64 = 1u64 << 35;
    /// Header flag on `Kind::Barrier`: non-render transition (no render sync
    /// involvement); skip render-pass memoryBarrierWithScope.
    pub(crate) const BARRIER_NO_RENDER_BIT: u64 = 1u64 << 36;
    /// Header flag on `Kind::Barrier`: render-to-render transition whose consumer
    /// only reads in the Fragment / attachment stage (`PIXEL_SHADER_RESOURCE`,
    /// `DEPTH_READ`, `RENDER_TARGET`, `DEPTH_WRITE`), allowing Apple Silicon TBDR
    /// to overlap the next pass's Vertex/Mesh tiling with the prior pass's Fragment
    /// stage (`waitForFence:beforeStages:MTLRenderStageFragment`).
    pub(crate) const BARRIER_RENDER_FRAG_ONLY_BIT: u64 = 1u64 << 37;
    #[cfg(test)]
    pub(crate) const BARRIER_NO_INDIRECT_WORD: u64 = Self::BARRIER_WORD | Self::BARRIER_NO_INDIRECT_BIT;

    /// Combines the render-barrier hint bits of two coalesced barriers, keeping
    /// only hints valid for the union of both.
    #[inline]
    pub(crate) fn merge_render_barrier_flags(old: u64, new: u64) -> u64 {
        let no_rend = (old & new) & Self::BARRIER_NO_RENDER_BIT;
        if no_rend != 0 {
            return no_rend;
        }
        let frag_ok = Self::BARRIER_NO_RENDER_BIT | Self::BARRIER_RENDER_FRAG_ONLY_BIT;
        if (old & frag_ok) != 0 && (new & frag_ok) != 0 {
            Self::BARRIER_RENDER_FRAG_ONLY_BIT
        } else {
            0
        }
    }

    fn push(&mut self, kind: Kind, operands: &[u64]) {
        self.last_barrier = matches!(kind, Kind::Barrier);
        self.last_op = self.words.len() + 1;
        let len = operands.len() as u64 + 1;
        self.words.push(kind as u64 | len << 16);
        self.words.extend_from_slice(operands);
        self.commands += 1;
    }

    /// Copies `arguments` into the stream's bytes; their place, for a patch.
    fn keep(&mut self, arguments: &[u8]) -> usize {
        let at = self.bytes.len();
        self.last_kept = at;
        let units = arguments.len().div_ceil(16);
        self.bytes.resize(at + units, 0);
        // SAFETY: `bytes` has `units * 16` bytes from `at`; u128 has no
        // invalid bit patterns.
        unsafe {
            std::ptr::copy_nonoverlapping(arguments.as_ptr(), self.bytes.as_mut_ptr().add(at).cast::<u8>(), arguments.len());
        }
        at
    }

    /// Header flags for `Kind::Dispatch` (upper 32 bits):
    /// - `DISPATCH_NO_IMP_BARRIER_BIT`: wave planner proved this direct dispatch
    ///   has no hazard with earlier dispatches in the active compute wave.
    /// - `DISPATCH_WRITE_BUF_BIT` / `DISPATCH_WRITE_TEX_BIT` / `DISPATCH_HAS_WRITE_MASK_BIT`:
    ///   exact domains this compute pipeline may write (so read-only or single-domain
    ///   dispatches don't dirty untouched domains).
    pub(crate) const DISPATCH_NO_IMP_BARRIER_BIT: u64 = 1u64 << 32;
    pub(crate) const DISPATCH_WRITE_BUF_BIT: u64 = 1u64 << 33;
    pub(crate) const DISPATCH_WRITE_TEX_BIT: u64 = 1u64 << 34;
    pub(crate) const DISPATCH_HAS_WRITE_MASK_BIT: u64 = 1u64 << 35;

    /// A compute dispatch of `pipeline` (its thread-group size `threads`)
    /// with the heaps bound at buffers 0 and 1 and `arguments` at 2.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn dispatch(
        &mut self,
        pipeline: Handle,
        threads: [u64; 3],
        heaps: (Handle, Handle),
        arguments: &[u8],
        groups: [u32; 3],
    ) {
        self.dispatch_with_flags(pipeline, threads, heaps, arguments, groups, 0);
    }

    pub(crate) fn dispatch_with_flags(
        &mut self,
        pipeline: Handle,
        threads: [u64; 3],
        heaps: (Handle, Handle),
        arguments: &[u8],
        groups: [u32; 3],
        header_flags: u64,
    ) {
        let at = self.keep(arguments);
        self.patches.push((self.words.len() + 4, at));
        let head_idx = self.words.len();
        self.push(
            Kind::Dispatch,
            &[
                pipeline,
                heaps.0,
                heaps.1,
                0,
                arguments.len() as u64,
                u64::from(groups[0]),
                u64::from(groups[1]),
                u64::from(groups[2]),
                threads[0],
                threads[1],
                threads[2],
            ],
        );
        if header_flags != 0 {
            self.words[head_idx] |= header_flags;
        }
    }

    pub(crate) fn barrier(&mut self) {
        self.barrier_scoped(0);
    }

    /// Texture-only memory barrier: executes identically to [`Stream::barrier`]
    /// at its stream position, while signalling to the Metal encoder that
    /// indirect argument buffers are unaffected so clamp batches may span it.
    #[cfg(test)]
    pub(crate) fn barrier_no_indirect(&mut self) {
        self.barrier_scoped(Self::BARRIER_NO_INDIRECT_BIT);
    }

    /// Memory barrier with optional header scope/elision hint bits. When
    /// coalescing with an immediately preceding barrier, keeps only hints that
    /// remain valid for the union of both barriers.
    pub(crate) fn barrier_scoped(&mut self, flags: u64) {
        if !self.last_barrier {
            self.last_barrier = true;
            self.last_op = self.words.len() + 1;
            self.words.push(Self::BARRIER_WORD | flags);
            self.commands += 1;
        } else if let Some(last) = self.words.last_mut() {
            let old = *last;
            let no_ind = (old & flags) & Self::BARRIER_NO_INDIRECT_BIT;
            let no_comp = (old & flags) & Self::BARRIER_NO_COMPUTE_BIT;
            let rend_hints = Self::merge_render_barrier_flags(old, flags);
            let scope_mask = Self::BARRIER_SCOPE_TEX_ONLY_BIT | Self::BARRIER_SCOPE_BUF_ONLY_BIT;
            let old_scope = old & scope_mask;
            let new_scope = flags & scope_mask;
            let scope = if old_scope == new_scope { old_scope } else { 0 };
            *last = Self::BARRIER_WORD | no_ind | no_comp | rend_hints | scope;
        }
    }

    /// Resource-scoped memory barrier for 1..=8 concrete Metal resource handles
    /// (`memoryBarrierWithResources:count:`). Falls back to [`Self::barrier_scoped`]
    /// if `handles` is empty or exceeds 8 resources.
    pub(crate) fn barrier_resources(&mut self, flags: u64, handles: &[Handle]) {
        if handles.is_empty() || handles.len() > 8 {
            self.barrier_scoped(flags);
            return;
        }
        self.last_barrier = false;
        self.last_op = self.words.len() + 1;
        let len = handles.len() as u64 + 1;
        self.words.push(Kind::Barrier as u64 | (len << 16) | flags);
        self.words.extend_from_slice(handles);
        self.commands += 1;
    }

    pub(crate) fn copy(&mut self, from: (Handle, u64), to: (Handle, u64), bytes: u64) {
        self.push(Kind::Copy, &[from.0, from.1, to.0, to.1, bytes]);
    }

    /// ExecuteIndirect of one argument: `records` records `stride` bytes
    /// apart at `at` (buffer, offset), or as many of them as the count word
    /// at `count` says; the library clamps them on the GPU before they run
    /// (`widest`: the most groups in x a dispatch runs).
    pub(crate) fn indirect(
        &mut self,
        what: Indirect<'_>,
        at: (Handle, u64),
        stride: u32,
        records: u32,
        count: Option<(Handle, u64)>,
        widest: u32,
    ) {
        self.indirect_with_flags(what, at, stride, records, count, widest, 0);
    }

    pub(crate) fn indirect_with_flags(
        &mut self,
        what: Indirect<'_>,
        at: (Handle, u64),
        stride: u32,
        records: u32,
        count: Option<(Handle, u64)>,
        widest: u32,
        header_flags: u64,
    ) {
        let (kind, rest) = match what {
            Indirect::Draw { primitive } => (0, [primitive, 0, 0, 0, 0, 0, 0, 0]),
            Indirect::Indexed { primitive, wide, index } => (1, [primitive, u64::from(wide), index.0, index.1, 0, 0, 0, 0]),
            Indirect::Dispatch { pipeline, threads, heaps, arguments } => {
                let keep = self.keep(arguments);
                // The arguments' address: operand 11, after the header.
                self.patches.push((self.words.len() + 12, keep));
                (2, [pipeline, heaps.0, heaps.1, 0, arguments.len() as u64, threads[0], threads[1], threads[2]])
            }
            Indirect::Mesh { threads } => (3, [threads[0], threads[1], threads[2], 0, 0, 0, 0, 0]),
            Indirect::Geometry { sizes, indices } => match indices {
                None => (4, [sizes[0], sizes[1], sizes[2], 0, 0, 0, 0, 0]),
                Some(i) => (5, [sizes[0], sizes[1], sizes[2], if i.wide { 2 } else { 1 }, i.address, 0, 0, 0]),
            },
        };
        let (count, count_at) = count.unwrap_or((0, 0));
        let words = [
            kind,
            at.0,
            at.1,
            u64::from(stride),
            u64::from(records),
            count,
            count_at,
            u64::from(widest),
            rest[0],
            rest[1],
            rest[2],
            rest[3],
            rest[4],
            rest[5],
            rest[6],
            rest[7],
        ];
        let head_idx = self.words.len();
        self.push(Kind::Indirect, &words);
        self.words[head_idx] |= header_flags;
    }

    /// Binds vertex buffers for a pipeline with an input layout: per title
    /// slot, the buffer, offset and stride.
    pub(crate) fn vertex_buffers(&mut self, buffers: &[(u32, Handle, u64, u32)]) {
        let mut words = [0u64; 1 + 4 * 16];
        let n = buffers.len().min(16);
        words[0] = n as u64;
        for (i, &(slot, handle, offset, stride)) in buffers[..n].iter().enumerate() {
            let base = 1 + 4 * i;
            words[base] = u64::from(slot);
            words[base + 1] = handle;
            words[base + 2] = offset;
            words[base + 3] = u64::from(stride);
        }
        self.push(Kind::VertexBuffers, &words[..1 + 4 * n]);
    }

    /// Copies `size` texels of `from` (texture, level, slice) at `origin`
    /// into `to` (texture, level, slice) at `at`; same pixel format.
    pub(crate) fn copy_texture(&mut self, from: (Handle, u32, u32), origin: [u32; 3], size: [u32; 3], to: (Handle, u32, u32), at: [u32; 3]) {
        let w = |v: u32| u64::from(v);
        self.push(
            Kind::CopyTexture,
            &[
                from.0,
                w(from.2),
                w(from.1),
                w(origin[0]),
                w(origin[1]),
                w(origin[2]),
                w(size[0]),
                w(size[1]),
                w(size[2]),
                to.0,
                w(to.2),
                w(to.1),
                w(at[0]),
                w(at[1]),
                w(at[2]),
            ],
        );
    }

    pub(crate) fn fill(&mut self, buffer: Handle, offset: u64, bytes: u64, value: u8) {
        self.push(Kind::Fill, &[buffer, offset, bytes, u64::from(value)]);
    }

    pub(crate) fn spatial_upscale(&mut self, src: Handle, dst: Handle, input: [u32; 2], output: [u32; 2]) {
        self.push(Kind::SpatialUpscale, &[src, dst, input[0].into(), input[1].into(), output[0].into(), output[1].into()]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn temporal_upscale(
        &mut self,
        color: Handle,
        depth: Handle,
        motion: Handle,
        exposure: Handle,
        reactive: Handle,
        dst: Handle,
        input: [u32; 2],
        output: [u32; 2],
        max_render: [u32; 2],
        jitter: [f32; 2],
        mv_scale: [f32; 2],
        pre_exposure: f32,
        sharpness: f32,
        camera: [f32; 4],
        flags: u64,
    ) {
        let pack_u32 = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let pack_f32 = |lo: f32, hi: f32| pack_u32(lo.to_bits(), hi.to_bits());
        self.push(
            Kind::TemporalUpscale,
            &[
                color,
                depth,
                motion,
                exposure,
                reactive,
                dst,
                pack_u32(input[0], input[1]),
                pack_u32(output[0], output[1]),
                pack_u32(max_render[0], max_render[1]),
                pack_f32(jitter[0], jitter[1]),
                pack_f32(mv_scale[0], mv_scale[1]),
                pack_f32(pre_exposure, sharpness),
                flags,
                pack_f32(camera[0], camera[1]),
                pack_f32(camera[2], camera[3]),
            ],
        );
    }

    /// `ResolveSubresource`: resolves multisampled `src` (`src_level`, `src_slice`)
    /// into single-sampled `dst` (`dst_level`, `dst_slice`). `format` is an optional
    /// Metal pixel format override (`0` keeps `src`'s format).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve(
        &mut self,
        src: Handle,
        src_level: u32,
        src_slice: u32,
        dst: Handle,
        dst_level: u32,
        dst_slice: u32,
        format: u64,
        depth: bool,
    ) {
        self.push(
            Kind::Resolve,
            &[
                src,
                u64::from(src_level) | (u64::from(src_slice) << 16),
                dst,
                u64::from(dst_level) | (u64::from(dst_slice) << 16),
                format,
                u64::from(depth),
            ],
        );
    }

    /// Generates an intermediate frame via `MTLFXFrameInterpolator` (macOS 26+),
    /// falling back to a color copy when frame interpolation is unavailable.
    #[cfg(test)]
    pub(crate) fn metalfx_interpolate(&mut self, desc: &MetalfxInterpolate) {
        let flags = u64::from(desc.reset_history)
            | (u64::from(desc.depth_reversed) << 1)
            | (u64::from(desc.ui_composited) << 2);
        self.push(
            Kind::MetalfxInterpolate,
            &[
                flags,
                desc.color,
                desc.prev_color,
                desc.depth,
                desc.motion,
                desc.ui,
                desc.output,
                pair(desc.motion_scale[0], desc.motion_scale[1]),
                pair(desc.jitter[0], desc.jitter[1]),
                pair(desc.delta_time, desc.near_plane),
                pair(desc.far_plane, desc.fov_deg),
                u64::from(desc.aspect_ratio.to_bits()),
                0,
            ],
        );
    }

    /// GPU compute-shader detile from wrapped title memory (or a 64 KiB page
    /// address table when `args.paged`) into GPU-private scratch, followed by
    /// a blit copy into `args.dst_tex`.
    pub(crate) fn detile_upload(&mut self, args: &DetileUploadArgs) {
        let packed_tail = u64::from(args.tail_x) | (u64::from(args.tail_y) << 32);
        let packed_elem = u64::from(args.elem_w) | (u64::from(args.elem_h) << 32);
        self.push(
            Kind::DetileUpload,
            &[
                args.src_buf,
                args.src_offset,
                args.dst_tex,
                args.packed_meta(),
                u64::from(args.pitch_blocks),
                packed_tail,
                packed_elem,
                u64::from(args.row_start),
                args.dst_row_bytes,
                u64::from(args.origin[0]),
                u64::from(args.origin[1]),
                u64::from(args.size[0]),
                u64::from(args.size[1]),
            ],
        );
        if args.src_va != 0 && args.src_len != 0 {
            self.fix_place(0, 1, args.src_va, args.src_len);
        }
    }

    /// Begins a render pass on up to 8 colour targets (their clear colours
    /// beside them), a depth and a stencil target; `size` and `samples` (and
    /// `layers`) matter when it has no target.
    pub(crate) fn pass(
        &mut self,
        colors: &[(Attachment, [f32; 4])],
        depth: Option<(Attachment, f32)>,
        stencil: Option<(Attachment, u8)>,
        size: (u32, u32),
        samples: u32,
        layers: u32,
    ) {
        let mut o = [0u64; 52];
        for (i, (a, c)) in colors.iter().take(8).enumerate() {
            o[5 * i..5 * i + 5].copy_from_slice(&[a.texture, a.place(), a.actions(), pair(c[0], c[1]), pair(c[2], c[3])]);
        }
        if let Some((a, clear)) = depth {
            o[40..44].copy_from_slice(&[a.texture, a.place(), a.actions(), u64::from(clear.to_bits())]);
        }
        if let Some((a, clear)) = stencil {
            o[44..48].copy_from_slice(&[a.texture, a.place(), a.actions(), u64::from(clear)]);
        }
        o[48..52].copy_from_slice(&[u64::from(size.0), u64::from(size.1), u64::from(samples), u64::from(layers)]);
        self.push(Kind::Pass, &o);
    }

    pub(crate) fn end_pass(&mut self) {
        self.push(Kind::EndPass, &[]);
    }

    pub(crate) fn render_pipeline(&mut self, pipeline: Handle, depth_stencil: Handle) {
        self.push(Kind::RenderPipeline, &[pipeline, depth_stencil]);
    }

    /// Cull (`MTLCullMode`), winding (`MTLWinding`), fill
    /// (`MTLTriangleFillMode`), depth bias, slope and clamp, depth clip
    /// (`MTLDepthClipMode`).
    pub(crate) fn raster(&mut self, cull: u64, winding: u64, fill: u64, bias: [f32; 3], clip: u64) {
        let b = bias.map(|f| u64::from(f.to_bits()));
        self.push(Kind::Raster, &[cull, winding, fill, b[0], b[1], b[2], clip]);
    }

    /// Viewports: x, y, width, height, near, far each.
    pub(crate) fn viewports(&mut self, viewports: &[[f32; 6]]) {
        if viewports.len() <= 16 {
            let mut o = [0u64; 1 + 16 * 3];
            o[0] = viewports.len() as u64;
            let mut pos = 1;
            for v in viewports {
                o[pos] = pair(v[0], v[1]);
                o[pos + 1] = pair(v[2], v[3]);
                o[pos + 2] = pair(v[4], v[5]);
                pos += 3;
            }
            self.push(Kind::Viewports, &o[..pos]);
        } else {
            let mut o = Vec::with_capacity(1 + viewports.len() * 3);
            o.push(viewports.len() as u64);
            for v in viewports {
                o.extend([pair(v[0], v[1]), pair(v[2], v[3]), pair(v[4], v[5])]);
            }
            self.push(Kind::Viewports, &o);
        }
    }

    /// Scissor rectangles: x, y, width, height each.
    pub(crate) fn scissors(&mut self, rects: &[[u32; 4]]) {
        if rects.len() <= 16 {
            let mut o = [0u64; 1 + 16 * 2];
            o[0] = rects.len() as u64;
            let mut pos = 1;
            for r in rects {
                o[pos] = u64::from(r[0]) | u64::from(r[1]) << 32;
                o[pos + 1] = u64::from(r[2]) | u64::from(r[3]) << 32;
                pos += 2;
            }
            self.push(Kind::Scissors, &o[..pos]);
        } else {
            let mut o = Vec::with_capacity(1 + rects.len() * 2);
            o.push(rects.len() as u64);
            for r in rects {
                o.extend([u64::from(r[0]) | u64::from(r[1]) << 32, u64::from(r[2]) | u64::from(r[3]) << 32]);
            }
            self.push(Kind::Scissors, &o);
        }
    }

    pub(crate) fn blend_color(&mut self, c: [f32; 4]) {
        self.push(Kind::BlendColor, &[pair(c[0], c[1]), pair(c[2], c[3])]);
    }

    pub(crate) fn stencil_ref(&mut self, front: u32, back: u32) {
        self.push(Kind::StencilRef, &[u64::from(front), u64::from(back)]);
    }

    /// One stage's root arguments (at buffer 2) and heaps (at 0 and 1).
    pub(crate) fn args(&mut self, stage: RenderStage, heaps: (Handle, Handle), arguments: &[u8]) {
        let at = self.keep(arguments);
        self.patches.push((self.words.len() + 2, at));
        self.push(Kind::Args, &[stage as u64, 0, arguments.len() as u64, heaps.0, heaps.1]);
    }

    /// Non-indexed draw: `MTLPrimitiveType`, first vertex, vertices,
    /// instances, first instance.
    pub(crate) fn draw(&mut self, primitive: u64, start: u32, count: u32, instances: u32, base_instance: u32) {
        self.push(
            Kind::Draw,
            &[primitive, u64::from(start), u64::from(count), u64::from(instances), u64::from(base_instance)],
        );
    }

    /// Indexed draw from `index` (buffer, byte offset), 32-bit indices when
    /// `wide`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_indexed(
        &mut self,
        primitive: u64,
        count: u32,
        wide: bool,
        index: (Handle, u64),
        instances: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        self.push(
            Kind::DrawIndexed,
            &[
                primitive,
                u64::from(count),
                u64::from(wide),
                index.0,
                index.1,
                u64::from(instances),
                base_vertex as i64 as u64,
                u64::from(base_instance),
            ],
        );
    }

    /// Mesh thread groups, each of `threads` (the program's group size).
    /// A triangle-list draw through a geometry pipeline with `sizes`:
    /// `count` vertices (or indices) per instance from `first`; indexed
    /// draws add `base_vertex`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_geometry(
        &mut self,
        sizes: GeometrySizes,
        indices: Option<GeometryIndices>,
        count: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        let (kind, address) = indices.map_or((0, 0), |i| (if i.wide { 2 } else { 1 }, i.address));
        self.push(
            Kind::DrawGeometry,
            &[
                kind,
                address,
                u64::from(count),
                u64::from(instances),
                u64::from(first),
                base_vertex as i64 as u64,
                u64::from(base_instance),
                sizes[0],
                sizes[1],
                sizes[2],
            ],
        );
    }

    pub(crate) fn draw_mesh(&mut self, groups: [u32; 3], threads: [u64; 3]) {
        self.push(
            Kind::DrawMesh,
            &[u64::from(groups[0]), u64::from(groups[1]), u64::from(groups[2]), threads[0], threads[1], threads[2]],
        );
    }

    /// Converts/copies between a 2D depth/stencil view and its compute-writable twin.
    /// `mode`: 0 u16->depth, 1 depth->u16, 2 u32->depth, 3 depth->u32, 4 u8->stencil, 5 stencil->u8.
    pub(crate) fn sync_depth(&mut self, mode: u64, src: Handle, dst: Handle, width: u32, height: u32) {
        self.push(Kind::SyncDepth, &[mode, src, dst, u64::from(width), u64::from(height)]);
    }

    /// Clears a UAV buffer (`mode == 0`) or writable texture view (`mode 1..=9`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clear_uav(&mut self, mode: u64, handle: Handle, p2: u64, p3: u64, p4: u64, values: [u32; 4]) {
        self.push(
            Kind::ClearUav,
            &[
                mode,
                handle,
                p2,
                p3,
                p4,
                u64::from(values[0]) | (u64::from(values[1]) << 32),
                u64::from(values[2]) | (u64::from(values[3]) << 32),
            ],
        );
    }

    /// Schedules GPU-side rectangle-list vertex expansion before the open pass
    /// for the immediately following indirect draw (indexed or non-indexed), and
    /// binds the expanded vertex buffer at `slot` during the pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand_rects_indirect(
        &mut self,
        slot: u32,
        src_buf: Handle,
        src_off: u64,
        stride: u32,
        src_verts: u32,
        max_rects: u32,
        index: Option<(Handle, u64, bool)>,
        elems: &[u64],
    ) {
        let n = elems.len().min(16);
        let mut words = [0u64; 8 + 16];
        let (idx_buf, idx_off, flags) = match index {
            Some((h, off, wide)) => (h, off, (1u64 << 33) | (u64::from(wide) << 32)),
            None => (0, 0, 0),
        };
        words[0] = u64::from(slot) | flags;
        words[1] = src_buf;
        words[2] = src_off;
        words[3] = u64::from(stride) | (u64::from(src_verts) << 32);
        words[4] = u64::from(max_rects);
        words[5] = n as u64;
        words[6] = idx_buf;
        words[7] = idx_off;
        words[8..8 + n].copy_from_slice(&elems[..n]);
        self.push(Kind::ExpandRectsIndirect, &words[..8 + n]);
    }

    /// Copies rows from `buffer` at `offset` (`row` bytes apart, `image`
    /// bytes per depth slice) into `size` texels of `texture`'s level and
    /// slice at `origin`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        &mut self,
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        self.push(
            Kind::Upload,
            &[buffer, offset, row, image, texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2]],
        );
    }

    /// Copies `size` texels of `texture`'s level and slice at `origin` into
    /// `buffer` at `offset`, `row` bytes apart (`image` per depth slice).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download(
        &mut self,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        self.push(
            Kind::Download,
            &[texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2], buffer, offset, row, image],
        );
    }

    /// Commands recorded.
    #[cfg(test)]
    pub(crate) fn commands(&self) -> usize {
        self.commands
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.commands == 0
    }

    /// The last command's operands `handle` and `offset` (a buffer and an
    /// offset in it) hold where title address `va` (`len` bytes) is.
    pub(crate) fn fix_place(&mut self, handle: usize, offset: usize, va: u64, len: u64) {
        let fix = Fix::Place { handle: self.last_op + handle, offset: self.last_op + offset };
        self.fixups.push(Fixup { va, len, fix });
    }

    /// The last command's operand `operand` holds title address `va`'s buffer
    /// handle.
    pub(crate) fn fix_handle(&mut self, operand: usize, va: u64, len: u64) {
        self.fixups.push(Fixup { va, len, fix: Fix::Handle { word: self.last_op + operand } });
    }

    /// The last command's operand `operand` holds title address `va`'s GPU
    /// address.
    pub(crate) fn fix_gpu(&mut self, operand: usize, va: u64, len: u64) {
        self.fixups.push(Fixup { va, len, fix: Fix::Gpu { word: self.last_op + operand } });
    }

    /// The last command's argument bytes hold these title-address fixups.
    pub(crate) fn fix_bytes(&mut self, fixes: &[ArgFix]) {
        let unit = self.last_kept;
        for &f in fixes {
            let (va, len, fix) = match f {
                ArgFix::Gpu { byte, va, len } => (va, len, Fix::Bytes { unit, byte }),
                ArgFix::PairIndex { byte, va, first, uav } => (va, 1, Fix::PairIndex { unit, byte, first, uav }),
                ArgFix::WrapOffset { byte, va } => (va, 1, Fix::WrapOffset { unit, byte }),
            };
            self.fixups.push(Fixup { va, len, fix });
        }
    }

    /// The stream as it runs now: when a title address it names resolves
    /// elsewhere than recorded (`resolve`: `(va, len, root_view)` -> buffer,
    /// buffer offset, offset within its wrap/span, GPU address, and page-table
    /// pair id), its words and argument bytes with every one written in, the
    /// argument addresses sealed to those bytes; `None` when nothing moved.
    /// Valid while the returned bytes live.
    pub(crate) fn resolved(&self, resolve: impl Fn(u64, u64, bool) -> (Handle, u64, u64, u64, Option<u32>)) -> Option<(Vec<u64>, Vec<u128>)> {
        if self.fixups.is_empty() {
            return None;
        }
        let read_u64 = |bytes: &[u128], unit: usize, byte: usize| -> u64 {
            // SAFETY: inside the unit run the command kept (8 bytes at a
            // root parameter's offset).
            unsafe { bytes.as_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u64>().read_unaligned() }
        };
        let read_u32 = |bytes: &[u128], unit: usize, byte: usize| -> u32 {
            // SAFETY: inside the unit run the command kept (4 bytes at a
            // root constant's offset).
            unsafe { bytes.as_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u32>().read_unaligned() }
        };
        let mut last_root: Option<(u64, (Handle, u64, u64, u64, Option<u32>))> = None;
        let now: Vec<(Handle, u64, u64, u64, Option<u32>)> = self
            .fixups
            .iter()
            .map(|f| {
                if matches!(f.fix, Fix::PairIndex { .. } | Fix::WrapOffset { .. }) {
                    if let Some((va, res)) = last_root
                        && va == f.va
                    {
                        return res;
                    }
                    let res = resolve(f.va, f.len, true);
                    last_root = Some((f.va, res));
                    res
                } else {
                    resolve(f.va, f.len, false)
                }
            })
            .collect();
        let moved = self.fixups.iter().zip(&now).any(|(f, &(handle, offset, wrap_offset, gpu, id))| match f.fix {
            Fix::Place { handle: h, offset: o } => self.words[h] != handle || self.words[o] != offset,
            Fix::Handle { word } => self.words[word] != handle,
            Fix::Gpu { word } => self.words[word] != gpu,
            Fix::Bytes { unit, byte } => read_u64(&self.bytes, unit, byte) != gpu,
            Fix::PairIndex { unit, byte, first, uav } => {
                read_u32(&self.bytes, unit, byte) != super::pages::pair_index_of(first, id) + u32::from(uav)
            }
            Fix::WrapOffset { unit, byte } => read_u32(&self.bytes, unit, byte) != wrap_offset as u32,
        });
        if !moved {
            return None;
        }
        let (mut words, mut bytes) = (self.words.clone(), self.bytes.clone());
        for (f, &(handle, offset, wrap_offset, gpu, id)) in self.fixups.iter().zip(&now) {
            match f.fix {
                Fix::Place { handle: h, offset: o } => (words[h], words[o]) = (handle, offset),
                Fix::Handle { word } => words[word] = handle,
                Fix::Gpu { word } => words[word] = gpu,
                // SAFETY: as in `read_u64`.
                Fix::Bytes { unit, byte } => unsafe {
                    bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u64>().write_unaligned(gpu);
                },
                // SAFETY: as in `read_u32`.
                Fix::PairIndex { unit, byte, first, uav } => unsafe {
                    let value = super::pages::pair_index_of(first, id) + u32::from(uav);
                    bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u32>().write_unaligned(value);
                },
                // SAFETY: as in `read_u32`.
                Fix::WrapOffset { unit, byte } => unsafe {
                    bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u32>().write_unaligned(wrap_offset as u32);
                },
            }
        }
        let base = bytes.as_ptr() as u64;
        for &(word, at) in &self.patches {
            words[word] = base + at as u64 * 16;
        }
        Some((words, bytes))
    }

    /// The words as they are: sealed once [`Stream::sealed`] ran and nothing
    /// was recorded since.
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    /// The words, with the argument addresses written in: valid while
    /// `self` lives unchanged (its buffers do not move when it does).
    pub(crate) fn sealed(&mut self) -> &[u64] {
        let base = self.bytes.as_ptr() as u64;
        for &(word, at) in &self.patches {
            self.words[word] = base + at as u64 * 16;
        }
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_addresses_resolve_again_at_submission() {
        let mut s = Stream::default();
        s.copy((7, 0x10), (8, 0x20), 32);
        s.fix_place(0, 1, 0x1000, 32);
        s.fix_place(2, 3, 0x2000, 32);
        let mut args = [0u8; 24];
        args[8..16].copy_from_slice(&0xaaaa_0000u64.to_le_bytes());
        s.dispatch(9, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
        s.fix_bytes(&[ArgFix::Gpu { byte: 8, va: 0x3000, len: 4 }]);
        // Where they were recorded: nothing to patch.
        let same = |va: u64, _len: u64, _root: bool| match va {
            0x1000 => (7, 0x10, 0x10, 0, None),
            0x2000 => (8, 0x20, 0x20, 0, None),
            _ => (0, 0, 0, 0xaaaa_0000, None),
        };
        assert!(s.resolved(same).is_none());
        // The destination remapped: its place and the root view move.
        let moved = |va: u64, _len: u64, _root: bool| match va {
            0x1000 => (7, 0x10, 0x10, 0, None),
            0x2000 => (11, 0x40, 0x40, 0, None),
            _ => (0, 0, 0, 0xbbbb_0000, None),
        };
        let (words, bytes) = s.resolved(moved).expect("patched");
        assert_eq!(&words[1..5], &[7, 0x10, 11, 0x40], "the copy's destination");
        // The dispatch's argument address points into the patched bytes.
        let dispatch = 6;
        assert_eq!(words[dispatch + 4], bytes.as_ptr() as u64);
        // SAFETY: the first unit's 8 bytes at byte 8.
        let gpu = unsafe { bytes.as_ptr().cast::<u8>().add(8).cast::<u64>().read_unaligned() };
        assert_eq!(gpu, 0xbbbb_0000, "the root view's GPU address");
    }

    #[test]
    fn root_view_pair_and_offset_resolve_again_at_submission() {
        let mut s = Stream::default();
        let mut args = [0u8; 16];
        // Pair index for id=5 (first=100, uav=true -> 100 + 2*5 + 1 = 111) and offset 0x40.
        args[0..4].copy_from_slice(&111u32.to_le_bytes());
        args[4..8].copy_from_slice(&0x40u32.to_le_bytes());
        s.dispatch(9, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
        s.fix_bytes(&[
            ArgFix::PairIndex { byte: 0, va: 0x4000, first: 100, uav: true },
            ArgFix::WrapOffset { byte: 4, va: 0x4000 },
        ]);
        assert!(s.resolved(|_, _, root| { assert!(root); (1, 0x10040, 0x40, 0, Some(5)) }).is_none());
        let (_, bytes) = s.resolved(|_, _, root| { assert!(root); (2, 0x20080, 0x80, 0, Some(9)) }).expect("patched");
        // SAFETY: the first unit's two dwords at bytes 0 and 4.
        let pair = unsafe { bytes.as_ptr().cast::<u32>().read_unaligned() };
        let offset = unsafe { bytes.as_ptr().cast::<u32>().add(1).read_unaligned() };
        assert_eq!((pair, offset), (119, 0x80));
    }

    #[test]
    fn commands_are_framed_and_argument_addresses_sealed_in() {
        let mut s = Stream::default();
        s.fill(7, 64, 128, 0xab);
        s.dispatch(9, [64, 1, 1], (3, 4), &[1u8; 20], [2, 1, 1]);
        s.barrier();
        s.copy((7, 0), (8, 16), 32);
        assert_eq!(s.commands(), 4);
        let base = s.bytes.as_ptr() as u64;
        let w = s.sealed().to_vec();
        assert_eq!(w[0], 4 | 5 << 16);
        assert_eq!(&w[1..5], &[7, 64, 128, 0xab]);
        assert_eq!(w[5], 1 | 12 << 16);
        assert_eq!(&w[6..9], &[9, 3, 4]);
        assert_eq!(w[9], base);
        assert_eq!(w[10], 20);
        assert_eq!(&w[11..17], &[2, 1, 1, 64, 1, 1]);
        assert_eq!(w[17], 2 | 1 << 16);
        assert_eq!(w[18], 3 | 6 << 16);
        // SAFETY: the sealed address points at the stream's own bytes.
        let copied = unsafe { std::slice::from_raw_parts(w[9] as *const u8, 20) };
        assert_eq!(copied, &[1u8; 20]);
    }

    #[test]
    fn barrier_no_indirect_flag_and_upgrade() {
        let mut s = Stream::default();
        s.barrier_no_indirect();
        s.barrier_no_indirect();
        assert_eq!(s.words(), &[Stream::BARRIER_NO_INDIRECT_WORD]);
        // A full barrier immediately following upgrades the word in place.
        s.barrier();
        assert_eq!(s.words(), &[Stream::BARRIER_WORD]);
        // A texture-only barrier after a full barrier does not downgrade it.
        s.barrier_no_indirect();
        assert_eq!(s.words(), &[Stream::BARRIER_WORD]);
        // After another command, a fresh texture-only barrier carries the bit.
        s.fill(7, 0, 16, 0);
        s.barrier_no_indirect();
        assert_eq!(s.words().last().copied(), Some(Stream::BARRIER_NO_INDIRECT_WORD));
        // Coalescing render barrier hints preserves FRAG_ONLY when paired with NO_RENDER or FRAG_ONLY,
        // and upgrades to full render (0) when paired with an unconstrained barrier.
        s.fill(7, 0, 16, 0);
        s.barrier_scoped(Stream::BARRIER_NO_RENDER_BIT);
        s.barrier_scoped(Stream::BARRIER_RENDER_FRAG_ONLY_BIT);
        assert_eq!(s.words().last().copied(), Some(Stream::BARRIER_WORD | Stream::BARRIER_RENDER_FRAG_ONLY_BIT));
        s.barrier_scoped(Stream::BARRIER_NO_RENDER_BIT);
        assert_eq!(s.words().last().copied(), Some(Stream::BARRIER_WORD | Stream::BARRIER_RENDER_FRAG_ONLY_BIT));
        s.barrier_scoped(0);
        assert_eq!(s.words().last().copied(), Some(Stream::BARRIER_WORD));
    }

    #[test]
    fn barrier_resources_encodes_handles_and_resolves_fix_handle() {
        let mut s = Stream::default();
        s.barrier_resources(Stream::BARRIER_SCOPE_BUF_ONLY_BIT, &[101, 202]);
        s.fix_handle(0, 0x1000, 64);
        assert_eq!(s.words(), &[Kind::Barrier as u64 | (3u64 << 16) | Stream::BARRIER_SCOPE_BUF_ONLY_BIT, 101, 202]);
        let (words, _bytes) = s
            .resolved(|va, _len, _root| {
                assert_eq!(va, 0x1000);
                (999, 0, 0, 0, None)
            })
            .expect("moved handle should re-resolve");
        assert_eq!(words, vec![Kind::Barrier as u64 | (3u64 << 16) | Stream::BARRIER_SCOPE_BUF_ONLY_BIT, 999, 202]);
    }
}
