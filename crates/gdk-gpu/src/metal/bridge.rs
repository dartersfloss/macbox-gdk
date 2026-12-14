//! mac: the calls into `macbox_metal.so`, the unix side of the Metal
//! backend (built with the stub DLL by tools/macos/metal-bridge.sh).
//!
//! Wine loads the stub `macbox_metal.dll` as a builtin DLL and binds the
//! library to it, when the library's folder is on `WINEDLLPATH`. The stub
//! has to be found first: by its full path in `MACBOX_METAL_DLL`, else
//! beside gdk-run.exe (Wine does not search `WINEDLLPATH` for a builtin it
//! is asked for by name). `NtQueryVirtualMemory` with class 1000 gives the
//! library's handle, and ntdll's `__wine_unix_call` (or Wine 12's
//! `*__wine_unix_call_dispatcher`) runs entry `code` of its
//! `__wine_unix_call_funcs` with `args`.
//!
//! The argument structs below hold only 64-bit words and byte arrays, so
//! Win64 and SysV lay them out alike. They must match the library's; [`ABI`]
//! is checked at [`Call::Init`].

use std::ffi::c_void;

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

/// The library's version of the entries, structs and stream commands;
/// raised with any change (tools/macos/metal-bridge.sh has the same).
pub(crate) const ABI: u64 = 41;

/// The library's entries, by their index in `__wine_unix_call_funcs`.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum Call {
    Init = 0,
    Nop = 1,
    Layer = 2,
    Present = 3,
    Wrap = 4,
    Release = 5,
    Pipeline = 6,
    Submit = 7,
    Wait = 8,
    Texture = 9,
    Sampler = 10,
    Region = 11,
    Graphics = 12,
    Depth = 13,
    View = 14,
    BufferView = 15,
    NewBuffer = 16,
    ArchiveStats = 17,
    PollMouse = 18,
    PollGamepad = 19,
    #[allow(dead_code)]
    RtPrebuild = 20,
    #[allow(dead_code)]
    RtBuild = 21,
    WatchOp = 22,
    MlockOp = 23,
    ThreadQos = 24,
    SetResidency = 25,
    Shutdown = 26,
    VmRemap = 27,
    VmDetach = 28,
    HostMemory = 29,
    RumbleGamepad = 30,
    GamepadEffect = 31,
}

/// Request to drain/unblock Metal queues and end residency before process exit
/// (`shutdown_gpu`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ShutdownArgs {
    pub(crate) flags: u64,
    pub(crate) drained: u64,
    pub(crate) events_bumped: u64,
    pub(crate) residency_ended: u64,
}

/// Alias `[src, src + size)` onto `[target, target + size)` in this task (`vm_remap`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct VmRemapArgs {
    pub(crate) target: u64,
    pub(crate) src: u64,
    pub(crate) size: u64,
    pub(crate) flags: u64,
    pub(crate) ok: u64,
    pub(crate) kr: u64,
    pub(crate) out_addr: u64,
}

/// Detach `[target, target + size)` back to fresh anonymous RW pages (`vm_detach`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct VmDetachArgs {
    pub(crate) target: u64,
    pub(crate) size: u64,
    pub(crate) ok: u64,
}

/// macOS host memory counters via `sysctlbyname` (`host_memory`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct HostMemoryArgs {
    pub(crate) ok: u64,
    pub(crate) total: u64,
    pub(crate) level: u64,
    pub(crate) has_compressor: u64,
    pub(crate) compressor: u64,
    pub(crate) has_swap: u64,
    pub(crate) swap: u64,
}

/// Puts a wrap handle in (`resident = 1`) or takes it out (`resident = 0`) of
/// the Metal residency set (`set_residency`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ResidencyArgs {
    pub(crate) handle: u64,
    pub(crate) resident: u64,
}

/// Request to set the calling Darwin thread's QoS class and optional Mach
/// real-time time-constraint policy (`set_thread_qos`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ThreadQosArgs {
    pub(crate) qos_class: u64,
    pub(crate) relative: u64,
    pub(crate) rt_period_ns: u64,
    pub(crate) rt_comp_ns: u64,
    pub(crate) rt_constraint_ns: u64,
    pub(crate) ok: u64,
    pub(crate) qos_rc: u64,
    pub(crate) rt_kr: u64,
}

/// CPU memory wiring (`mlock`/`munlock`) arguments (`mlock_op`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct MlockOpArgs {
    /// `0` = lock `[va, va + len)`, `1` = unlock `[va, va + len)`, `2` = stats,
    /// `3` = the device's allocated size, `4` = the process's physical
    /// footprint (both in `budget_bytes`).
    pub(crate) op: u64,
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) ok: u64,
    pub(crate) locked_bytes: u64,
    pub(crate) budget_bytes: u64,
}

/// Fast Unix-side SIGSEGV/SIGBUS + direct `mprotect` write-watch arguments (`watch_op`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct WatchOpArgs {
    /// `0` = init, `1` = protect_ro, `2` = protect_rw.
    pub(crate) op: u64,
    pub(crate) from: u64,
    pub(crate) to: u64,
    pub(crate) ring_ptr: u64,
    pub(crate) tail_ptr: u64,
    pub(crate) faults_ptr: u64,
    pub(crate) l1_ptr: u64,
    pub(crate) ok: u64,
}

/// Triangle geometry descriptor for `RtPrebuild` / `RtBuild` (BLAS).
#[allow(dead_code)]
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct RtGeomDesc {
    pub(crate) vertex_buf: u64,
    pub(crate) vertex_offset: u64,
    pub(crate) vertex_stride: u64,
    pub(crate) vertex_count: u64,
    pub(crate) index_buf: u64,
    pub(crate) index_offset: u64,
    pub(crate) index_count: u64,
    /// `0` = non-indexed, `1` = uint16, `2` = uint32.
    pub(crate) index_type: u64,
    pub(crate) transform_buf: u64,
    pub(crate) transform_offset: u64,
    /// Bit 0: opaque; bit 1: `NO_DUPLICATE_ANYHIT_INVOCATION`.
    pub(crate) opaque: u64,
    /// `0` = Float3, `1` = Half3, `2` = Short3Normalized, `3` = UShort3Normalized,
    /// `4` = Float2, `5` = Half2, `6` = Short2Normalized, `7` = UShort2Normalized.
    pub(crate) vertex_format: u64,
}

/// One BLAS build/refit job for `RtBuild` `kind == 4` (batched BLAS build).
#[allow(dead_code)]
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct RtBlasJob {
    pub(crate) geoms_ptr: u64,
    pub(crate) geom_count: u64,
    /// Bit 1: allow_refit; bit 2: do_refit existing `handle`.
    pub(crate) flags: u64,
    pub(crate) handle: u64,
    pub(crate) gpu_resource_id: u64,
    pub(crate) as_size: u64,
    pub(crate) ok: u64,
}

/// One BLAS compaction copy job for `RtBuild` `kind == 3`.
#[allow(dead_code)]
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct RtCompactJob {
    pub(crate) src_handle: u64,
    pub(crate) compact_size: u64,
    pub(crate) dst_handle: u64,
    pub(crate) gpu_resource_id: u64,
    pub(crate) ok: u64,
}

/// Hardware raytracing acceleration structure prebuild query (`rt_prebuild`).
#[allow(dead_code)]
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct RtPrebuildArgs {
    /// `0` = BLAS, `1` = TLAS.
    pub(crate) kind: u64,
    pub(crate) count: u64,
    pub(crate) geoms_ptr: u64,
    pub(crate) flags: u64,
    pub(crate) supported: u64,
    pub(crate) as_size: u64,
    pub(crate) build_scratch: u64,
    pub(crate) update_scratch: u64,
    pub(crate) ok: u64,
}

/// Hardware raytracing BLAS/TLAS build (`rt_build`).
#[allow(dead_code)]
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct RtBuildArgs {
    /// `0` = BLAS, `1` = TLAS.
    pub(crate) kind: u64,
    pub(crate) count: u64,
    pub(crate) geoms_ptr: u64,
    pub(crate) instance_buf: u64,
    pub(crate) instance_offset: u64,
    pub(crate) blas_handles_ptr: u64,
    pub(crate) blas_count: u64,
    /// Optional `const u32*` of length `count` holding per-instance 24-bit
    /// `InstanceContributionToHitGroupIndex` values for `IRRaytracingAccelerationStructureGPUHeader`.
    pub(crate) contrib_ptr: u64,
    /// Bit 0: wait for completion; bit 1: allow refit.
    pub(crate) flags: u64,
    pub(crate) handle: u64,
    pub(crate) header_handle: u64,
    pub(crate) header_gpu_va: u64,
    pub(crate) gpu_resource_id: u64,
    pub(crate) as_size: u64,
    pub(crate) ok: u64,
}

/// Native macOS GameController.framework reading (`poll_gamepad`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct PollGamepadArgs {
    pub(crate) slot: u64,
    pub(crate) buttons: u64,
    pub(crate) connected: u64,
    pub(crate) lt: f64,
    pub(crate) rt: f64,
    pub(crate) lx: f64,
    pub(crate) ly: f64,
    pub(crate) rx: f64,
    pub(crate) ry: f64,
}

/// Native controller motor speeds and whether the slot belongs to GameController.
#[repr(C)]
pub(crate) struct RumbleGamepadArgs {
    pub(crate) slot: u64,
    pub(crate) low: u64,
    pub(crate) high: u64,
    pub(crate) native: u64,
}

/// A native controller's adaptive trigger or light (`gamepad_effect`), and
/// whether any connected controller has that part.
#[repr(C)]
pub(crate) struct GamepadEffectArgs {
    pub(crate) target: u64,
    pub(crate) kind: u64,
    pub(crate) native: u64,
    pub(crate) v: [f64; 12],
}

/// Accumulated native AppKit relative mouse input (`poll_mouse`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct PollMouseArgs {
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) scroll_y: f64,
    pub(crate) buttons: u64,
    pub(crate) captured: u64,
    pub(crate) ok: u64,
}

/// A shared, untracked Metal buffer (`make_buffer`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct NewBufferArgs {
    pub(crate) len: u64,
    /// Bit 0 (`1`): skip zero-filling reused heap memory (caller overwrites).
    /// Bit 1 (`2`): left out of Metal's residency set until first GPU use.
    /// Bit 2 (`4`): pages on demand (anonymous memory wrapped without a
    /// copy), for large buffers filled gradually; the length must be a
    /// multiple of 16 KiB.
    pub(crate) flags: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) gpu: u64,
    pub(crate) cpu: u64,
}

/// A typed buffer view: a texture buffer over a buffer (`make_buffer_view`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct BufferViewArgs {
    pub(crate) buffer: u64,
    pub(crate) offset: u64,
    pub(crate) width: u64,
    pub(crate) format: u64,
    pub(crate) bytes_per_texel: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

/// A texture view: format, `MTLTextureType`, levels and slices, and a
/// swizzle (`MTLTextureSwizzle` per channel in bytes 0-3; 0: identity).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ViewArgs {
    pub(crate) texture: u64,
    pub(crate) format: u64,
    pub(crate) kind: u64,
    pub(crate) level: u64,
    pub(crate) levels: u64,
    pub(crate) slice: u64,
    pub(crate) slices: u64,
    pub(crate) swizzle: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

#[repr(C)]
pub(crate) struct InitArgs {
    pub(crate) abi: u64,
    pub(crate) ok: u64,
    /// PE words the library writes: the last serial finished, and the count
    /// of command buffers that ended in an error.
    pub(crate) completion: u64,
    pub(crate) errors: u64,
    /// A PE word the library adds each command buffer's GPU time to (ns).
    pub(crate) gpu_ns: u64,
    pub(crate) max_buffer: u64,
    pub(crate) working_set: u64,
    pub(crate) unified: u64,
    pub(crate) max_samplers: u64,
    /// Test switches (bit 0: the next shard save fails once); zero otherwise.
    pub(crate) test_hooks: u64,
    /// Host architecture/translation flags: bit 0 = native arm64 Unix library,
    /// bit 1 = process running under Rosetta 2 (`sysctl.proc_translated == 1`).
    pub(crate) host_flags: u64,
    /// The pipeline cache folder (`MACBOX_METAL_CACHE`, else
    /// `MACBOX_CACHE_DIR`; a POSIX or Wine `Z:` path), NUL-ended; empty: none.
    pub(crate) cache: [u8; 1024],
    pub(crate) name: [u8; 64],
    pub(crate) err: [u8; 128],
    /// Bit 0: enable archive writes (`MACBOX_METAL_ARCHIVE_WRITE != 0`).
    /// Bit 1: offline prebuild archive-only mode (`MACBOX_PREBUILD=1`).
    pub(crate) archive_write: u64,
    /// Highest `MTLGPUFamilyApple*` supported by the device (`gpu_family`, e.g. 1009 = Apple9).
    pub(crate) gpu_family: u64,
}

#[repr(C)]
pub(crate) struct LayerArgs {
    pub(crate) hwnd: u64,
    pub(crate) ok: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) err: [u8; 128],
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct PresentArgs {
    pub(crate) frame: u64,
    pub(crate) refit: u64,
    /// A texture handle to show, or 0 for the placeholder clear.
    pub(crate) texture: u64,
    /// A texture blended over it by its alpha, or 0.
    pub(crate) overlay: u64,
    /// An optional plugin overlay texture blended on top of `overlay`, or 0.
    pub(crate) plugin_overlay: u64,
    pub(crate) ok: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) cpu_ns: u64,
    pub(crate) waited_ns: u64,
    /// Optional async-compute serial on `compute_event` that present must wait on.
    pub(crate) wait_compute: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct WrapArgs {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) gpu: u64,
    pub(crate) flags: u64,
}

#[repr(C)]
pub(crate) struct ReleaseArgs {
    pub(crate) handle: u64,
}

#[repr(C)]
pub(crate) struct PipelineArgs {
    /// 0: compute; bit 32: keep its bounds checks.
    pub(crate) kind: u64,
    pub(crate) dxil: u64,
    pub(crate) len: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) threads: [u64; 3],
    pub(crate) convert_us: u64,
    pub(crate) build_us: u64,
    pub(crate) err: [u8; 256],
}

/// A render pipeline: `kind` 1, vertex and fragment programs; 2, mesh and
/// fragment. Formats are `MTLPixelFormat` values; each `blend` word packs
/// one target (see [`blend_word`]); `topology` is a vertex pipeline's
/// `MTLPrimitiveTopologyClass`. `threads` returns a mesh program's group size.
/// One vertex input of an input layout (`graphics_args.input`): the
/// converter's name for it (semantic in lower case, then its index),
/// `MTLVertexFormat`, byte offset, the title's slot, per instance, step rate.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct VertexInput {
    pub(crate) name: [u8; 40],
    pub(crate) format: u64,
    pub(crate) offset: u64,
    pub(crate) slot: u64,
    pub(crate) instanced: u64,
    pub(crate) step_rate: u64,
}

impl Default for VertexInput {
    fn default() -> Self {
        VertexInput { name: [0; 40], format: 0, offset: 0, slot: 0, instanced: 0, step_rate: 0 }
    }
}

#[repr(C)]
pub(crate) struct GraphicsArgs {
    pub(crate) kind: u64,
    pub(crate) first: u64,
    pub(crate) first_len: u64,
    pub(crate) geometry: u64,
    pub(crate) geometry_len: u64,
    pub(crate) fragment: u64,
    pub(crate) fragment_len: u64,
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: u64,
    pub(crate) topology: u64,
    pub(crate) blend: [u64; 8],
    pub(crate) inputs: u64,
    pub(crate) input: [VertexInput; 16],
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) threads: [u64; 3],
    pub(crate) convert_us: u64,
    pub(crate) build_us: u64,
    pub(crate) err: [u8; 256],
}

/// One render target's blend state as the library reads it: enabled,
/// source, destination and operation for colour, then for alpha
/// (`MTLBlendFactor`, `MTLBlendOperation`), and the `MTLColorWriteMask`.
pub(crate) fn blend_word(enabled: bool, color: [u64; 3], alpha: [u64; 3], mask: u64) -> u64 {
    u64::from(enabled)
        | color[0] << 1
        | color[1] << 6
        | color[2] << 11
        | alpha[0] << 14
        | alpha[1] << 19
        | alpha[2] << 24
        | (mask & 15) << 27
}

/// A depth-stencil state: `MTLCompareFunction` values; per face (front,
/// back) the `MTLStencilOperation`s for stencil fail, depth fail and pass,
/// and the stencil compare.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct DepthArgs {
    pub(crate) compare: u64,
    pub(crate) write: u64,
    pub(crate) stencil: u64,
    pub(crate) front: [u64; 4],
    pub(crate) back: [u64; 4],
    pub(crate) read_mask: u64,
    pub(crate) write_mask: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct SubmitArgs {
    pub(crate) stream: u64,
    pub(crate) words: u64,
    pub(crate) ok: u64,
    pub(crate) serial: u64,
    pub(crate) bad: u64,
    pub(crate) flags: u64,
    /// `MACBOX_DRAIN_BEFORE`: drains met, empty drains skipped, and CPU ns spent.
    pub(crate) drains: u64,
    pub(crate) drain_empty: u64,
    pub(crate) drain_ns: u64,
    /// Cross-queue dependency serial on the opposite Metal queue's shared event
    /// (`compute_event` for direct submits; `event` for async compute submits).
    pub(crate) wait_other: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct WaitArgs {
    pub(crate) serial: u64,
    pub(crate) timeout_ms: u64,
    pub(crate) done: u64,
}

/// `MTLTextureType`, `MTLPixelFormat`, `MTLTextureUsage` and `MTLStorageMode`
/// values as the library passes them on.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct TextureArgs {
    pub(crate) kind: u64,
    pub(crate) format: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) depth: u64,
    pub(crate) layers: u64,
    pub(crate) levels: u64,
    pub(crate) samples: u64,
    pub(crate) usage: u64,
    pub(crate) storage: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
}

/// `MTLSamplerMinMagFilter`, `MTLSamplerMipFilter`, `MTLSamplerAddressMode`,
/// `MTLCompareFunction` and `MTLSamplerBorderColor` values; LOD clamps as
/// float bits.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct SamplerArgs {
    pub(crate) min: u64,
    pub(crate) mag: u64,
    pub(crate) mip: u64,
    pub(crate) u: u64,
    pub(crate) v: u64,
    pub(crate) w: u64,
    pub(crate) compare: u64,
    pub(crate) anisotropy: u64,
    pub(crate) lod_min: u64,
    pub(crate) lod_max: u64,
    pub(crate) border: u64,
    pub(crate) normalized: u64,
    pub(crate) ok: u64,
    pub(crate) handle: u64,
    pub(crate) resource_id: u64,
    /// `MTLSamplerReductionMode`: weighted average 0, minimum 1, maximum 2.
    pub(crate) reduction: u64,
}

/// The pipeline archive's counters (`archive_stats`); `flush` first waits
/// for queued registrations and writes the shard if it changed.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct ArchiveStatsArgs {
    pub(crate) flush: u64,
    /// Whether new pipelines are recorded into a shard at all.
    pub(crate) enabled: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    /// Shards read at start, and shards written since.
    pub(crate) shards_loaded: u64,
    pub(crate) shards_written: u64,
    pub(crate) add_failures: u64,
    pub(crate) save_failures: u64,
    pub(crate) rename_failures: u64,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct RegionArgs {
    pub(crate) texture: u64,
    /// 1 uploads from `memory`, 0 reads into it.
    pub(crate) write: u64,
    pub(crate) level: u64,
    pub(crate) slice: u64,
    pub(crate) x: u64,
    pub(crate) y: u64,
    pub(crate) z: u64,
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) depth: u64,
    pub(crate) memory: u64,
    pub(crate) row_bytes: u64,
    pub(crate) image_bytes: u64,
    pub(crate) ok: u64,
}

/// A NUL-ended byte array as text.
pub(crate) fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

type UnixCall = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;
type QueryMemory = unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;

/// The loaded library.
#[derive(Clone, Copy)]
pub(crate) struct Bridge {
    handle: u64,
    unix_call: UnixCall,
}

static SHARED: std::sync::OnceLock<Bridge> = std::sync::OnceLock::new();

/// Promotes the calling macOS thread to `QOS_CLASS_USER_INTERACTIVE` (0x21)
/// and optionally Mach `THREAD_TIME_CONSTRAINT_POLICY` (when `realtime` is
/// true) through the Metal Unix bridge so Apple Silicon keeps it on P-cores.
/// Returns `(ok, status, qos_rc, rt_kr)`.
pub(crate) fn promote_current_thread_qos(realtime: bool) -> (bool, i32, i64, i64) {
    const QOS_CLASS_USER_INTERACTIVE: u64 = 0x21;
    let bridge = if let Some(&b) = SHARED.get() {
        b
    } else if let Ok(b) = Bridge::load() {
        let _ = SHARED.set(b);
        b
    } else {
        return (false, -1, -1, -1);
    };
    let mut args = ThreadQosArgs {
        qos_class: QOS_CLASS_USER_INTERACTIVE,
        relative: 0,
        rt_period_ns: if realtime { 5_333_333 } else { 0 },
        rt_comp_ns: if realtime { 4_800_000 } else { 0 },
        rt_constraint_ns: if realtime { 5_200_000 } else { 0 },
        ok: 0,
        qos_rc: 0,
        rt_kr: 0,
    };
    // SAFETY: `ThreadQosArgs` matches `struct thread_qos_args` in `metal-bridge.sh`.
    let status = unsafe { bridge.call(Call::ThreadQos, &mut args) };
    (status == 0 && args.ok != 0, status, args.qos_rc as i64, args.rt_kr as i64)
}

/// `NtQueryVirtualMemory`'s class for a module's unix library (Wine's
/// `MemoryWineUnixFuncs`).
const WINE_UNIX_FUNCS: i32 = 1000;

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

impl Bridge {
    /// Loads the stub and finds its unix library.
    pub(crate) fn load() -> Result<Bridge, String> {
        let path = std::env::var("MACBOX_METAL_DLL").unwrap_or_else(|_| "macbox_metal.dll".into());
        // SAFETY: plain loader calls with NUL-ended names; the function
        // pointers have the types of Wine's exports.
        unsafe {
            let module = LoadLibraryW(wide(&path).as_ptr());
            if module.is_null() {
                return Err(format!(
                    "{path} did not load (set MACBOX_METAL_DLL to the stub's path, and put its folder's parent on WINEDLLPATH)"
                ));
            }
            let ntdll = GetModuleHandleW(wide("ntdll.dll").as_ptr());
            let query = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast());
            let call: Option<UnixCall> =
                if let Some(direct) = GetProcAddress(ntdll, c"__wine_unix_call".as_ptr().cast()) {
                    Some(std::mem::transmute(direct))
                } else if let Some(slot) =
                    GetProcAddress(ntdll, c"__wine_unix_call_dispatcher".as_ptr().cast())
                {
                    let ptr = *(slot as *const *const c_void);
                    if ptr.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(ptr))
                    }
                } else {
                    None
                };
            let (Some(query), Some(unix_call)) = (query, call) else {
                return Err(
                    "ntdll has no __wine_unix_call or __wine_unix_call_dispatcher (not under Wine?)"
                        .into(),
                );
            };
            let query: QueryMemory = std::mem::transmute(query);
            let mut handle = 0u64;
            // The current process: the pseudo-handle -1.
            let status = query(
                -1isize as *mut c_void,
                module.cast_const(),
                WINE_UNIX_FUNCS,
                (&raw mut handle).cast(),
                size_of::<u64>(),
                std::ptr::null_mut(),
            );
            if status != 0 || handle == 0 {
                return Err(format!(
                    "{path} loaded without its unix library (status {status:#x}): is it the stamped stub, and is \
                     macbox_metal.so in x86_64-unix or aarch64-unix beside its folder on WINEDLLPATH?"
                ));
            }
            let bridge = Bridge { handle, unix_call };
            let _ = SHARED.set(bridge);
            Ok(bridge)
        }
    }

    /// Runs entry `call` with `args`; its status (0 when the call ran; the
    /// struct says how it went).
    ///
    /// # Safety
    /// `T` is the struct entry `call` reads and writes, and every address
    /// in it is valid for what the entry does with it.
    pub(crate) unsafe fn call<T>(&self, call: Call, args: &mut T) -> i32 {
        // SAFETY: the caller passes the entry's struct.
        unsafe { (self.unix_call)(self.handle, call as u32, (args as *mut T).cast()) }
    }

    /// Runs [`Call::Nop`]: the cost of a call.
    pub(crate) fn nop(&self) {
        // SAFETY: the entry reads nothing.
        unsafe { (self.unix_call)(self.handle, Call::Nop as u32, std::ptr::null_mut()) };
    }
}
