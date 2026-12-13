//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! a console title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen. Shader
//! containers are shared by content hash and translated once, on first
//! use.
//!
//! shortcut: only vertex or mesh plus pixel pipelines from streams and
//! compute pipelines get host pipelines; amplification, tessellation and
//! geometry stages, and the plain graphics description, keep their
//! containers only. The 32-byte packet after the header stays zero: titles
//! only copy it inline, which our null command-list limits keep from
//! running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
#[cfg(windows)]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

#[cfg(any(windows, test))]
pub(crate) mod cadence;

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    #[cfg(windows)]
    cadence: Option<cadence::Cadence>,
    /// Optional embedded shader name extracted only when `MACBOX_SNAP_DIR` is active.
    #[cfg(windows)]
    pub(crate) debug_name: Option<String>,
    #[cfg(windows)]
    full_hash: [u8; 32],
    /// The container's length, as logged once its bytes are gone.
    size: usize,
    /// Released after translation unless an experimental mesh/pixel pair may need it.
    #[cfg(any(windows, test))]
    container: Mutex<Vec<u8>>,
    /// Its full BLAKE3 once the container is on disk instead
    /// (`MACBOX_SPILL_SHADERS`, [`spill`]).
    #[cfg(windows)]
    spilled: OnceLock<[u8; 32]>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// How it is translated, if not as this run's settings say: the BVH
    /// builder's own forms under `MACBOX_BVH_BUILDER=1` ([`builder`]).
    #[cfg(windows)]
    options: Option<gdk_shader::emit::Options>,
    #[cfg(windows)]
    counted: OnceLock<Option<builder::ThreadForm>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut created = false;
    let shader = {
        let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        shaders
            .get_or_insert_with(HashMap::new)
            .entry(*full.as_bytes())
            .or_insert_with(|| {
                created = true;
                // mac: upscaler programs (`crate::render_size`; nothing
                // while `MACBOX_RENDER_SIZE_LOG` is off).
                #[cfg(windows)]
                crate::render_size::note_program(stage, &full.to_hex()[..16], bytes);
                Arc::new(Shader::with_hash(stage, bytes, full))
            })
            .clone()
    };
    // Written outside the lock every pipeline creation takes.
    #[cfg(windows)]
    if created {
        // With the frame recorder asked for (`MACBOX_RECORD`), the
        // container is kept beside its captures, so that a replay can
        // translate it again (one look at a flag without it).
        crate::replay::record::container(&full.to_hex()[..16], bytes);
        if matches!(stage, "compute" | "vertex" | "pixel" | "mesh") {
            blueprints::record_container(*full.as_bytes(), bytes);
        }
        spill(&shader, full.as_bytes());
    }
    #[cfg(not(windows))]
    let _ = created;
    shader
}

/// Folder for shader containers kept on disk until translated
/// (`MACBOX_SPILL_SHADERS=1`): the title passes tens of thousands of
/// distinct containers and draws with a few hundred, and holding them all
/// was ~700 MB of an 8 GB Mac's memory .
#[cfg(windows)]
static SPILL_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

/// The file a container with BLAKE3 `full` is kept in.
#[cfg(windows)]
fn spill_path(dir: &std::path::Path, full: &[u8; 32]) -> std::path::PathBuf {
    let hex = blake3::Hash::from(*full).to_hex();
    dir.join(&hex[..2]).join(format!("{hex}.bin"))
}

/// Moves `shader`'s container to disk if spilling is on: written under a
/// temporary name and renamed, so a file found there is whole; one already
/// there from an earlier run is kept.
#[cfg(windows)]
fn spill(shader: &Shader, full: &[u8; 32]) {
    if let Some(dir) = SPILL_DIR.get() {
        spill_to(dir, shader, full);
    }
}

/// [`spill`] into `dir`.
#[cfg(windows)]
fn spill_to(dir: &std::path::Path, shader: &Shader, full: &[u8; 32]) {
    let path = spill_path(dir, full);
    let there = std::fs::File::open(&path).is_ok();
    if !there {
        let Some(shard) = path.parent() else { return };
        let mut container = shader.container.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let ok = crate::make_dir(shard).is_ok()
            && std::fs::write(&tmp, &*container).is_ok()
            && std::fs::rename(&tmp, &path).is_ok();
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        *container = Vec::new();
    } else {
        *shader.container.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
    }
    let _ = shader.spilled.set(*full);
}

impl Shader {
    #[cfg(windows)]
    fn new(stage: &'static str, bytes: &[u8]) -> Shader {
        Self::with_hash(stage, bytes, blake3::hash(bytes))
    }

    fn with_hash(stage: &'static str, bytes: &[u8], digest: blake3::Hash) -> Shader {
        let hash = digest.to_hex()[..16].to_owned();
        Shader {
            stage,
            #[cfg(windows)]
            cadence: cadence::for_shader(stage, &hash, bytes),
            hash,
            #[cfg(windows)]
            debug_name: if crate::snap::enabled() {
                crate::snap::extract_shader_name(bytes)
            } else {
                None
            },
            #[cfg(windows)]
            full_hash: *digest.as_bytes(),
            size: bytes.len(),
            #[cfg(any(windows, test))]
            container: Mutex::new(bytes.to_vec()),
            #[cfg(windows)]
            spilled: OnceLock::new(),
            #[cfg(windows)]
            translated: OnceLock::new(),
            #[cfg(windows)]
            options: None,
            #[cfg(windows)]
            counted: OnceLock::new(),
        }
    }

    /// Lightweight shader stub with hash metadata only (no container bytes),
    /// for computing `Prebuild` keys without disk I/O.
    #[cfg(windows)]
    fn stub(stage: &'static str, full_hash: [u8; 32]) -> Shader {
        let digest = blake3::Hash::from(full_hash);
        let hash = digest.to_hex()[..16].to_owned();
        Shader {
            stage,
            cadence: None,
            hash,
            debug_name: None,
            full_hash,
            size: 0,
            container: Mutex::new(Vec::new()),
            spilled: OnceLock::new(),
            translated: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        }
    }

    /// A variant with its own translation options and translation result.
    #[cfg(windows)]
    fn own(stage: &'static str, bytes: &[u8], options: gdk_shader::emit::Options) -> Arc<Shader> {
        Arc::new(Shader {
            options: Some(options),
            ..Shader::new(stage, bytes)
        })
    }

    #[cfg(all(test, windows))]
    pub(crate) fn for_test(stage: &'static str, translated: Translated) -> Arc<Shader> {
        let shader = Shader::new(stage, b"");
        let _ = shader.translated.set(Some(translated));
        Arc::new(shader)
    }
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: gdk_shader::emit::HostShader,
    pub(crate) used: Vec<gdk_shader::UsedResource>,
    /// True when the native RDNA2 shader executes any formatted/typed buffer
    /// load (`buffer_load_format_*` / `tbuffer_load_format_*`), which is the
    /// only path that can sample a shadowed typed-buffer SRV.
    pub(crate) reads_typed_buffer: bool,
}

#[cfg(windows)]
impl Shader {
    /// A shared compute shader can be dispatched in groups or in individual
    /// threads. Compile the second variant only when a command needs it.
    fn counted_form(&self) -> Option<&builder::ThreadForm> {
        self.counted.get_or_init(|| {
            let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
            self.reload_container(&mut container);
            let form = builder::group_size(&container).map(|group| {
                let options = gdk_shader::emit::Options {
                    thread_counts: true,
                    ..crate::runtime_options()
                };
                let shader = Shader::own("compute", &container, options);
                builder::ThreadForm {
                    group,
                    pending: Arc::new(make::Pending::new(vec![shader], None, skip_hashes())),
                }
            });
            if self.translated.get().is_some() || self.spilled.get().is_some() {
                *container = Vec::new();
            }
            form
        }).as_ref()
    }

    fn reload_container(&self, container: &mut Vec<u8>) {
        if container.is_empty()
            && let (Some(full), Some(dir)) = (self.spilled.get(), SPILL_DIR.get())
        {
            *container = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
        }
    }

    /// The translation, made on first use (or taken from the cache); a
    /// shader that does not translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let (started, cpu) = (std::time::Instant::now(), thread_cpu());
                let (done, cached) = {
                    let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
                    self.reload_container(&mut container);
                    let _ = gdk_shader::emit::code_table_loads();
                    let _ = gdk_shader::emit::halves_order_sites();
                    let _ = gdk_shader::emit::walk_partial_kept();
                    // Local fix (`gdk_shader::emit::walk`, a form opened in part): with
                    // `MACBOX_WALK_PARTIAL=auto` a compute program without atomics or LDS
                    // whose walk is not exact everywhere is opened only around the reads that
                    // opening makes exact, where that hands a lane's value over and leaves the
                    // walked code exact. `all`, or a list of hashes, allows it with atomics
                    // and LDS too (for tests).
                    static LISTED: OnceLock<Vec<String>> = OnceLock::new();
                    let listed = LISTED.get_or_init(|| {
                        let v = std::env::var("MACBOX_WALK_PARTIAL").unwrap_or_default();
                        let list: Vec<String> = v.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
                        if !list.is_empty() {
                            tracing::info!(setting = %v.trim(), "MACBOX_WALK_PARTIAL: walks not exact everywhere are opened in part where that hands a value over");
                        }
                        list
                    });
                    let hash = self.hash.to_string();
                    let mode = if listed.iter().any(|h| h == "all" || *h == hash) {
                        1
                    } else if listed.iter().any(|h| h == "auto") {
                        2
                    } else {
                        0
                    };
                    gdk_shader::emit::set_walk_partial(mode);
                    let done = translate(&container, self.options);
                    gdk_shader::emit::set_walk_partial(0);
                    dump_refused(&self.hash, &container, &done);
                    if gdk_shader::emit::walk_partial_kept() {
                        tracing::info!(hash = %self.hash, "halves: opened in part, half-local reads left where no hand-over can go (local fix)");
                    }
                    note_code_table_loads(&self.hash, &done);
                    note_halves_order(&self.hash, &done);
                    // After the translation, not before: if it panics, the
                    // bytes are still there for the next try.
                    let keep = link_mesh_outputs() && done.0.as_ref().is_ok_and(|t| {
                        self.stage == "pixel"
                            || (self.stage == "mesh"
                                && gdk_shader::emit::mesh_outputs(&t.host.dxil)
                                    .is_some_and(|o| o.bytes().max(o.metal_bytes()) > link_mesh_over()))
                    });
                    let need_counted_source = self.stage == "compute"
                        && self.options.is_none() && self.counted.get().is_none()
                        && self.spilled.get().is_none()
                        && (done.0.is_ok() || builder::group_size(&container).is_some());
                    if !keep && !need_counted_source {
                        *container = Vec::new();
                    }
                    done
                };
                let ms = started.elapsed().as_millis() as u64;
                let (user_ms, kernel_ms) = thread_cpu_since(cpu);
                match &done {
                    Ok(t) => {
                        tracing::info!(
                            stage = self.stage,
                            hash = %self.hash,
                            user_data = t.host.user_data.len(),
                            samplers = t.host.samplers.len(),
                            cached,
                            ms,
                            user_ms,
                            kernel_ms,
                            "shader translated"
                        );
                        // D3DMetal makes such a pipeline and marks it a no-op:
                        // its draws are dropped without an error .
                        // When mesh-output linking is active, linked pipelines
                        // strip unused outputs down to Metal's limit, so log
                        // the standalone pre-link check at debug level instead.
                        use gdk_shader::emit::{METAL_MESH_OUTPUT_BYTES, mesh_outputs};
                        if let Some(o) = mesh_outputs(&t.host.dxil)
                            .filter(|o| o.bytes() > METAL_MESH_OUTPUT_BYTES)
                            .filter(|_| crate::under_wine())
                        {
                            if link_mesh_outputs() {
                                tracing::debug!(
                                    hash = %self.hash,
                                    bytes = o.bytes(),
                                    limit = METAL_MESH_OUTPUT_BYTES,
                                    vertices = o.vertices,
                                    primitives = o.primitives,
                                    vertex_components = o.vertex_components,
                                    primitive_components = o.primitive_components,
                                    "standalone mesh shader outputs exceed Metal's limit; will strip on link"
                                );
                            } else {
                                tracing::warn!(
                                    hash = %self.hash,
                                    bytes = o.bytes(),
                                    limit = METAL_MESH_OUTPUT_BYTES,
                                    vertices = o.vertices,
                                    primitives = o.primitives,
                                    vertex_components = o.vertex_components,
                                    primitive_components = o.primitive_components,
                                    "mesh shader outputs exceed Metal's limit; its draws are likely dropped"
                                );
                            }
                        }
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        cached,
                        ms,
                        user_ms,
                        kernel_ms,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

/// `MACBOX_REFUSED_DUMP=<dir>`: the container of each shader that does not
/// translate is written to `<dir>/<hash>.dxbc`, for `gdk-run translate` to
/// run offline; with `MACBOX_REFUSED_DUMP_ALL=1`, of every shader. Game
/// data: the folder must be outside the repository.
#[cfg(windows)]
fn dump_refused(
    hash: &impl std::fmt::Display,
    container: &[u8],
    done: &(Result<Translated, String>, bool),
) {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| {
        let dir = std::path::PathBuf::from(std::env::var_os("MACBOX_REFUSED_DUMP")?);
        gdk_core::ensure_outside_repo(&dir).ok()?;
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    }) else {
        return;
    };
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let all = *ALL.get_or_init(|| crate::switch::on("MACBOX_REFUSED_DUMP_ALL"));
    if (all || done.0.is_err()) && !container.is_empty() {
        let _ = std::fs::write(dir.join(format!("{hash}.dxbc")), container);
    }
}

/// Mac (`MACBOX_CODE_TABLE_LOADS`): a program that loads from its own
/// constant table through a buffer descriptor is named once, when it is
/// translated (not when its translation comes from the cache): without the
/// switch such a load is a missing value (upstream/macOS Metal port
/// , a display LUT of one value).
#[cfg(windows)]
fn note_code_table_loads(
    hash: &impl std::fmt::Display,
    done: &(Result<Translated, String>, bool),
) {
    let loads = gdk_shader::emit::code_table_loads();
    if loads > 0 {
        tracing::info!(
            hash = %hash,
            loads,
            read = crate::mac_switches::code_table_loads(),
            translated = done.0.is_ok(),
            "a buffer load through a descriptor around the code's constant table (MACBOX_CODE_TABLE_LOADS=1 reads it)"
        );
    }
}

/// Mac (trustno1, `gdk_shader::emit::halves_order_sites`): a
/// wave64 compute program of more than 32 threads that loads a UAV after a
/// UAV store with no group barrier between is named once, when it is
/// translated (not when its translation comes from the cache): the
/// console's lockstep orders that, 32-lane host waves do not. `barriers`:
/// group barriers that order it (`MACBOX_HALVES_ORDER=1` places them);
/// `unordered`: loads in divergent code no barrier can order. Addresses are
/// not looked at, so it is an upper bound on the programs that race.
#[cfg(windows)]
fn note_halves_order(hash: &impl std::fmt::Display, done: &(Result<Translated, String>, bool)) {
    if let Some([barriers, unordered]) = gdk_shader::emit::halves_order_sites() {
        tracing::info!(
            hash = %hash,
            barriers,
            unordered,
            translated = done.0.is_ok(),
            "UAV order across 32-lane halves: a load after another lane's store with no barrier between"
        );
    }
}

/// This thread's processor time so far, user and kernel, in 100 ns units.
#[cfg(windows)]
fn thread_cpu() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut t = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let [created, exited, kernel, user] = &mut t;
    // SAFETY: four times of our own thread into our own variables.
    unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
    let v = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    (v(user), v(kernel))
}

/// This thread's processor time since `then` ([`thread_cpu`]): user and
/// kernel milliseconds. Against the wall time, it tells work from waiting
/// (for a processor, a lock, the disk).
#[cfg(windows)]
fn thread_cpu_since(then: (u64, u64)) -> (u64, u64) {
    let now = thread_cpu();
    ((now.0 - then.0) / 10_000, (now.1 - then.1) / 10_000)
}

/// The translation, and whether it came from the cache.
#[cfg(windows)]
fn translate(
    container: &[u8],
    options: Option<gdk_shader::emit::Options>,
) -> (Result<Translated, String>, bool) {
    let (host, cached) = match options {
        Some(options) => crate::shader_cache::host_shader_with(container, options),
        None => crate::shader_cache::host_shader_with(container, crate::runtime_options()),
    };
    (host.and_then(|host| with_resources(container, host)), cached)
}

#[cfg(windows)]
fn with_resources(
    container: &[u8],
    host: gdk_shader::emit::HostShader,
) -> Result<Translated, String> {
    use gdk_shader::{Container, FourCC, HwStage};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let (used, reads_typed_buffer) = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => gdk_shader::native_programs(part.data)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|p| {
                matches!(
                    p.stage,
                    HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
                )
            })
            .map(|p| {
                let reads_typed = gdk_shader::gfx10::decode(&p.code)
                    .map(|insts| {
                        insts.iter().any(|i| {
                            i.name().is_some_and(|n| {
                                n.starts_with("buffer_load_format_")
                                    || n.starts_with("tbuffer_load_format_")
                            })
                        })
                    })
                    .unwrap_or(true);
                (p.used, reads_typed)
            })
            .unwrap_or((Vec::new(), false)),
        None => (Vec::new(), false),
    };
    Ok(Translated { host, used, reads_typed_buffer })
}

#[cfg(windows)]
fn link_mesh_outputs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On by default under Wine (D3DMetal): an over-limit mesh pipeline there
    // is made, draws nothing and its submission never completes .
    // mac: and whenever the rows of a linked pair are merged
    // (`merge_mesh_rows`), which is a way of linking.
    *ON.get_or_init(|| {
        merge_mesh_rows() != 0
            || match std::env::var_os("MACBOX_LINK_MESH_OUTPUTS") {
                Some(v) => crate::switch::value_is_on(Some(&v)),
                None => crate::under_wine(),
            }
    })
}

/// macOS port, `MACBOX_MERGE_MESH_ROWS`: a linked mesh and pixel pair also
/// gets each output row that holds several elements as one element (1), or
/// every row as a whole `float4` (2), or as 1 with the rows reordered (3), or
/// as 3 with the clip and cull distances in the last registers (4, a test),
/// or as 4 with the three-component rows first, `float4` rows last (5, a test),
/// or in the order that is smallest by the measured rule, with components
/// the pixel shader never reads left out of the elements around them (6),
/// or as 6 with the clip distances the mesh program writes as a constant
/// that is not negative, which clip nothing, left out (8, exact: the last
/// two ground pairs then fit with the clipper), or as 8 with the clip
/// distances of a pair still over Metal's limit passed as an ordinary
/// element that the pixel shader discards by (7, not exact, and costly
/// where it applies: such a pixel shader loses its early depth test);
/// see `gdk_shader::emit::translate_linked`.
#[cfg(windows)]
pub(crate) fn merge_mesh_rows() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        // On under D3DMetal, whose limit this is for, at level 8: the
        // measured smallest order, and clip distances a mesh program writes
        // as a constant that clips nothing left out of the pair. Exact; all
        // four pairs that were no-ops draw, with the early depth test kept
        // (run 17:47: no size error, 270 to 350 ms of GPU time
        // in dense geometry scenes, as at level 6). `=7` adds a pixel-shader clip
        // for a pair still over the limit (none now), `=6` is the order
        // alone, `=3` the reorder before the measured rule, `=0` off.
        let default = if crate::under_wine() { 8 } else { 0 };
        std::env::var("MACBOX_MERGE_MESH_ROWS").ok().and_then(|v| v.parse().ok()).filter(|m| *m <= 8).unwrap_or(default)
    })
}

/// The output size, as MacBox counts it, above which a mesh shader is
/// translated again with its pixel shader: Metal's 32 KiB limit on native
/// Metal (`MACBOX_LINK_MESH_OVER` overrides), or 24576 on D3DMetal where
/// multi-element rows are counted larger.
#[cfg(windows)]
pub(crate) fn link_mesh_over() -> u32 {
    static OVER: OnceLock<u32> = OnceLock::new();
    *OVER.get_or_init(|| {
        if merge_mesh_rows() == 0 {
            return gdk_shader::emit::METAL_MESH_OUTPUT_BYTES;
        }
        let default = if crate::metal::on() { gdk_shader::emit::METAL_MESH_OUTPUT_BYTES } else { 24576 };
        std::env::var("MACBOX_LINK_MESH_OVER").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Whether a mesh pipeline whose outputs are still over Metal's 32 KiB after
/// linking is refused rather than made. On by default under Wine: on
/// D3DMetal (3.0 and 4.0 beta 3) such a pipeline hangs the queue for good,
/// and the title's watchdog then ends the run . Its draws are
/// dropped instead. `MACBOX_MESH_OVER_LIMIT=1` makes it anyway.
#[cfg(windows)]
pub(crate) fn refuse_over_limit_mesh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("MACBOX_MESH_OVER_LIMIT") {
        Some(v) => !crate::switch::value_is_on(Some(&v)),
        None => crate::under_wine(),
    })
}

#[cfg(windows)]
struct LinkedPair {
    mesh: Arc<Shader>,
    pixel: Option<Arc<Shader>>,
}

#[cfg(windows)]
type LinkedKey = ([u8; 32], Option<[u8; 32]>);

#[cfg(windows)]
impl Shader {
    fn with_translation(&self, translated: Translated) -> Arc<Shader> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        Arc::new(Shader {
            stage: self.stage,
            hash: self.hash.clone(),
            cadence: self.cadence,
            debug_name: self.debug_name.clone(),
            full_hash: self.full_hash,
            size: self.size,
            container: Mutex::new(Vec::new()),
            spilled: OnceLock::new(),
            translated: cell,
            options: self.options,
            counted: OnceLock::new(),
        })
    }
}

/// Re-translates a mesh shader together with its paired pixel shader (if any)
/// so arbitrary mesh outputs unread by the pixel shader are pruned under
/// Metal's 32 KiB mesh output limit (`gdk_shader::emit::METAL_MESH_OUTPUT_BYTES`).
#[cfg(windows)]
pub(crate) fn translate_linked(
    ms: &Shader,
    ps: Option<&Shader>,
) -> Option<(Arc<Shader>, Option<Arc<Shader>>)> {
    static LINKED: Mutex<Option<HashMap<LinkedKey, Option<LinkedPair>>>> = Mutex::new(None);
    let key = (ms.full_hash, ps.map(|p| p.full_hash));
    if let Some(hit) = LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return hit
            .as_ref()
            .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    }
    let options = crate::runtime_options();
    let (translated, from_cache) = crate::shader_cache::host_linked(
        &ms.full_hash,
        ps.map(|p| &p.full_hash),
        options,
        merge_mesh_rows(),
        || {
            let load = |s: &Shader| {
                let mut c = s.container.lock().unwrap_or_else(|e| e.into_inner());
                if c.is_empty()
                    && let (Some(full), Some(dir)) = (s.spilled.get(), SPILL_DIR.get())
                {
                    *c = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
                }
                c.clone()
            };
            let mesh_bytes = load(ms);
            let pixel_bytes = ps.map(load);
            (mesh_bytes, pixel_bytes)
        },
    );
    let result = match translated {
        Ok((ms_host, ps_host)) => {
            let outputs = gdk_shader::emit::mesh_outputs(&ms_host.dxil);
            let ms_bytes = outputs.map(|o| o.bytes());
            // Metal's own count (`MeshOutputs::metal_bytes`, measured):
            // what D3DMetal refuses the pipeline for when it is over.
            let metal_bytes = outputs.map(|o| o.metal_bytes());
            let ms_t = ms.translated()?;
            let ms_used = ms_t.used.clone();
            let ms_reads_typed = ms_t.reads_typed_buffer;
            let mesh = ms.with_translation(Translated {
                host: ms_host,
                used: ms_used,
                reads_typed_buffer: ms_reads_typed,
            });
            let pixel = match (ps, ps_host) {
                (Some(p), Some(host)) => {
                    let pt = p.translated()?;
                    Some(p.with_translation(Translated {
                        host,
                        used: pt.used.clone(),
                        reads_typed_buffer: pt.reads_typed_buffer,
                    }))
                }
                _ => None,
            };
            tracing::info!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                bytes = ms_bytes,
                metal_bytes,
                from_cache,
                "mesh and pixel linked under 32 KiB output budget"
            );
            if metal_bytes.is_some_and(|b| b > gdk_shader::emit::METAL_MESH_OUTPUT_BYTES) {
                tracing::warn!(
                    mesh = %ms.hash,
                    pixel = ps.map_or("none", |p| p.hash.as_str()),
                    metal_bytes,
                    "linked mesh outputs are over Metal's 32768 bytes: under D3DMetal the pipeline draws nothing"
                );
            }
            Some(LinkedPair { mesh, pixel })
        }
        Err(e) => {
            tracing::warn!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                error = %e,
                "linked mesh/pixel translation failed; using standalone translation"
            );
            None
        }
    };
    let out = result
        .as_ref()
        .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, result);
    out
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// Whether it is one of the title's acceleration-structure builder's
    /// ([`builder`]).
    #[cfg(windows)]
    builder: bool,
    /// A builder pipeline's form for dispatches counted in threads
    /// (`MACBOX_BVH_BUILDER=1`, [`builder::forms`]); None otherwise.
    #[cfg(windows)]
    threads: Option<builder::ThreadForm>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// Metal cadence is never applied to a builder or to graphics pipelines.
#[cfg(windows)]
pub(crate) fn compute_cadence(this: This) -> Option<cadence::Cadence> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if p.builder {
        return None;
    }
    p.shaders.iter().find(|shader| shader.stage == "compute")?.cadence
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.size, hash = %shader.hash, "first bind");
    }
}

/// mac (`MACBOX_MASK_COUNT`, `crate::mask_count`): the hash of `this`'s
/// `stage` shader as the pipeline lines print it, as a number; `None` for a
/// null pipeline or a stage it does not have.
pub(crate) fn stage_hash(this: This, stage: &str) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    let shader = pipeline(this).shaders.iter().find(|s| s.stage == stage)?;
    u64::from_str_radix(&shader.hash, 16).ok()
}

/// All `(stage, hash_u64)` pairs of `this` pipeline (works on both D3D12 and
/// Metal without `feature = "diagnostics"`).
#[cfg(windows)]
pub(crate) fn all_stage_hashes(this: This) -> Vec<(&'static str, u64)> {
    if this.is_null() {
        return Vec::new();
    }
    pipeline(this)
        .shaders
        .iter()
        .filter_map(|s| u64::from_str_radix(&s.hash, 16).ok().map(|h| (s.stage, h)))
        .collect()
}

/// Human-readable label of `this` pipeline's stages (`stage:name_or_hash`
/// joined by `+`).
#[cfg(windows)]
pub(crate) fn stage_label(this: This) -> String {
    if this.is_null() {
        return "null".to_owned();
    }
    pipeline(this)
        .shaders
        .iter()
        .map(|s| {
            let name = s.debug_name.as_deref().unwrap_or(s.hash.as_str());
            format!("{}:{name}", s.stage)
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// The host pipeline of a title pipeline; `None` if it is skipped, one of its
/// shaders does not translate, the host refuses it, or it is still being made
/// (its first use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The Metal pipeline of a title pipeline (`MACBOX_GPU=metal`).
#[cfg(windows)]
pub(crate) fn metal_pipeline<'a>(this: This) -> Option<&'a metal::MetalPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready_metal(&pipeline(this).host)
}

/// The variant whose entry mask excludes lanes past the requested thread grid.
#[cfg(windows)]
fn thread_form<'a>(this: This) -> Option<&'a builder::ThreadForm> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    p.threads.as_ref().or_else(|| match &p.shaders[..] {
        [shader] if shader.stage == "compute" => shader.counted_form(),
        _ => None,
    })
}

#[cfg(windows)]
fn refused_thread_form(this: This, form: &builder::ThreadForm) {
    if pipeline(this).builder && make::state(&form.pending) == Some(false) {
        builder::trip("a compute pipeline refused thread-counted dispatch".into());
    }
}

#[cfg(windows)]
pub(crate) fn counted<'a>(this: This) -> Option<(&'a host::HostPipeline, [u32; 3])> {
    let form = thread_form(this)?;
    let p = make::ready(&form.pending);
    if p.is_none() {
        refused_thread_form(this, form);
    }
    p.map(|p| (p, form.group))
}

#[cfg(windows)]
pub(crate) fn metal_counted<'a>(this: This) -> Option<(&'a metal::MetalPipeline, [u32; 3])> {
    let form = thread_form(this)?;
    let p = make::ready_metal(&form.pending);
    if p.is_none() {
        refused_thread_form(this, form);
    }
    p.map(|p| (p, form.group))
}

/// The host GPU ended a submission before it finished: under
/// `MACBOX_BVH_BUILDER=1` the builder stops if it ran this frame or the
/// last (`builder::submission_lost`).
#[cfg(windows)]
pub(crate) fn submission_lost() {
    builder::submission_lost();
}

/// Whether a dispatch with the title pipeline is held back: it is the
/// acceleration-structure builder's, which does not run this frame
/// ([`builder::runs`]).
#[cfg(windows)]
pub(crate) fn held_back(this: This) -> bool {
    !this.is_null() && pipeline(this).builder && !builder::runs()
}

/// mac: the title pipeline's shader hashes, as logged
/// (`crate::render_size`).
#[cfg(windows)]
pub(crate) fn shader_hashes<'a>(this: This) -> impl Iterator<Item = &'a str> {
    (!this.is_null())
        .then(|| pipeline(this))
        .into_iter()
        .flat_map(|p: &'a Pipeline| p.shaders.iter().map(|s| s.hash.as_str()))
}

/// A title DLL was mapped at `base`, `size` bytes (the acceleration-
/// structure builder's pipelines are known by its image).
#[cfg(windows)]
pub fn note_title_dll(file: &str, base: usize, size: usize) {
    builder::note_title_dll(file, base, size);
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Pipeline uses skipped since the last call because the pipeline was still
/// compiling when the per-frame wait budget expired.
#[cfg(windows)]
pub(crate) fn take_pending_skips() -> u64 {
    make::take_pending_skips()
}

/// Pipeline backlog for callers outside the GPU layer: the frame line's
/// "being made" count, one atomic load.
#[cfg(windows)]
pub fn waiting() -> u64 {
    making()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics and by `shader
/// translated` lines.
#[cfg(any(windows, test))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "MACBOX_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

/// `MACBOX_SKIP_PIPELINES=<hash>,...`: a pipeline with any of these shaders
/// gets no host pipeline, so its draws and dispatches are dropped as those of
/// a shader that does not translate are. Read once; in every build (it was a
/// diagnostics switch), to leave the title's costly passes out of a normal
/// run. Unset, the list is empty and [`skipped_shader`] returns at its first
/// line: once per pipeline the title creates, nothing per draw.
#[cfg(windows)]
fn skip_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("MACBOX_SKIP_PIPELINES").unwrap_or_default();
        let hashes = parse_skip_hashes(&value);
        if let Some(line) = skip_line(&value, hashes.len()) {
            tracing::info!("{line}");
        }
        hashes
    })
}

/// The line logged once when `MACBOX_SKIP_PIPELINES` is set to `value` and
/// `hashes` of its entries are shader hashes; none when it is unset or empty.
#[cfg(any(windows, test))]
fn skip_line(value: &str, hashes: usize) -> Option<String> {
    (!value.trim().is_empty()).then(|| {
        format!(
            "MACBOX_SKIP_PIPELINES: pipelines with any of {hashes} shader hashes get no host pipeline; \
             their draws and dispatches are dropped"
        )
    })
}

/// Reads `MACBOX_SKIP_PIPELINES` now (the host device is ready), so that its
/// line is logged at start and not with the title's first pipeline.
#[cfg(windows)]
pub(crate) fn note_skips() {
    let _ = skip_hashes();
}

#[cfg(windows)]
fn skipped_shader<'a>(shaders: &'a [Arc<Shader>], hashes: &[String]) -> Option<&'a str> {
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && pipeline(this).host.skipped_shader.is_some()
}

/// The shaders of `this`, as host pipelines are named (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn shaders_of(this: This) -> String {
    if this.is_null() {
        return "no pipeline".into();
    }
    format!("{:?}", pipeline(this).shaders)
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        p.host
            .skipped_shader
            .as_deref()
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    // SAFETY: the title passes `size` bytes of shader code.
    code_of(code).map(|bytes| shader(stage, unsafe { &*bytes }))
}

/// The bytes a stage's bytecode names, if any.
fn code_of(code: &Bytecode) -> Option<*const [u8]> {
    (!code.code.is_null() && code.size != 0)
        .then(|| std::ptr::slice_from_raw_parts(code.code, code.size))
}

/// `code`: the title's bytecode pointers (by which a pipeline of the
/// acceleration-structure builder is known, [`builder`]).
fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    code: &[*const u8],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let builder = !code.is_empty() && builder::created_by_builder(code);
    #[cfg(not(windows))]
    let _ = code;
    // Mac (`MACBOX_BVH_BUILDER=1`): a builder compute pipeline runs from
    // forms of its own (`builder::forms`); otherwise from the shared shaders.
    #[cfg(windows)]
    let forms = (builder && graphics.is_none())
        .then(|| builder::forms(&shaders, code))
        .flatten();
    #[cfg(windows)]
    let (host, threads) = match forms {
        Some(f) => (f.plain, Some(f.threads)),
        None => (
            Arc::new(make::Pending::new(shaders.clone(), graphics, skip_hashes())),
            None,
        ),
    };
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    if builder {
        builder::note(&host, threads.is_some());
        if let Some(t) = &threads {
            builder::note_threads(t);
        }
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        threads,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        &[],
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let shaders: Vec<Arc<Shader>> = copy("compute", &desc.stage).into_iter().collect();
    #[cfg(windows)]
    blueprints::record_compute(&shaders);
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        &[desc.stage.code],
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a whole stream.
    let stream = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    #[allow(unused_variables, unused_mut)]
    let (shaders, mut graphics) = read_stream_raw(stream, copy);
    #[cfg(windows)]
    blueprints::record_graphics(&shaders, &graphics);
    #[cfg(windows)]
    no_depth_write::apply(&shaders, &mut graphics);
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        &[],
        iid,
        out,
    )
}

#[cfg(windows)]
type Graphics = host::GraphicsState;
#[cfg(not(windows))]
type Graphics = ();

/// A stream's shaders (each made by `shader` from its stage and bytecode)
/// and graphics state, before `no_depth_write` overrides.
fn read_stream_raw(
    stream: &[u8],
    shader: impl Fn(&'static str, &Bytecode) -> Option<Arc<Shader>>,
) -> (Vec<Arc<Shader>>, Graphics) {
    let mut shaders = Vec::new();
    #[allow(unused_mut, clippy::let_unit_value)]
    let mut graphics = Graphics::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32::from_le_bytes(stream[at..at + 4].try_into().expect("4 bytes"));
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at + size > stream.len() {
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8, which the
            // slice does not promise to be aligned.
            let code = unsafe { stream.as_ptr().add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(shader(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, stream.as_ptr().add(at))
        };
        at += size;
    }
    (shaders, graphics)
}

/// A stream's shaders (each made by `shader` from its stage and bytecode)
/// and graphics state. Its pointers (shader code, input elements) must be
/// valid: the title's own, or the pre-build's.
#[cfg(any(windows, test))]
fn read_stream(
    stream: &[u8],
    shader: impl Fn(&'static str, &Bytecode) -> Option<Arc<Shader>>,
) -> (Vec<Arc<Shader>>, Graphics) {
    #[allow(unused_mut)]
    let (shaders, mut graphics) = read_stream_raw(stream, shader);
    // mac (`MACBOX_NO_DEPTH_WRITE`, off by default): listed pixel shaders'
    // pipelines get no depth write.
    #[cfg(windows)]
    no_depth_write::apply(&shaders, &mut graphics);
    (shaders, graphics)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub mod blueprints;
#[cfg(windows)]
mod builder;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(any(windows, test))]
pub(crate) mod layout;
#[cfg(windows)]
pub(crate) mod metal;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod no_depth_write;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod screen;
#[cfg(all(test, windows, feature = "diagnostics"))]
mod placed_uav_tests;

#[cfg(windows)]
static PREBUILD_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enables offline archive-only prebuild mode for this process (must be called
/// before the Metal bridge initializes).
#[cfg(windows)]
pub fn enable_prebuild_mode() {
    PREBUILD_MODE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether offline archive-only prebuild mode is active (via
/// [`enable_prebuild_mode`] or `MACBOX_PREBUILD=1`).
#[cfg(windows)]
pub(crate) fn prebuild_mode() -> bool {
    PREBUILD_MODE.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var("MACBOX_PREBUILD").as_deref() == Ok("1")
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    if std::env::var_os("MACBOX_SPILL_SHADERS").is_some_and(|v| v != "0") {
        let spill = dir.with_file_name("shader-containers");
        if crate::make_dir(&spill).is_ok() {
            tracing::info!(dir = %spill.display(), "shader containers kept on disk until translated");
            let _ = SPILL_DIR.set(spill);
        }
    }
    blueprints::init(dir.clone());
    library::use_pipeline_cache(dir);
}

#[cfg(windows)]
static METAL_UNFLUSHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static METAL_FLUSH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Flushes Metal binary archive shards and persists `prebuilt-metal-pipelines.txt`.
/// With `force == false`, flushes every 256 newly prebuilt pipelines (blocking at 512+
/// for backpressure so `metal-bridge.sh`'s 4096-entry `archive_pending` queue never drops).
#[cfg(windows)]
fn flush_metal_archives(force: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if !force && prebuild_mode() {
        // In `MACBOX_PREBUILD=1` mode, `metal-bridge.sh`'s parallel archive
        // builder slots self-serialize full 200-pipeline shards automatically;
        // skip mid-run force flushes so we don't stall workers or write tiny shards.
        return;
    }
    let _guard = if force {
        METAL_FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        let n = METAL_UNFLUSHED.fetch_add(1, Relaxed) + 1;
        if n < 256 {
            return;
        }
        if n < 512 {
            match METAL_FLUSH_LOCK.try_lock() {
                Ok(g) => g,
                Err(_) => return,
            }
        } else {
            METAL_FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    if !force && METAL_UNFLUSHED.load(Relaxed) == 0 {
        return;
    }
    METAL_UNFLUSHED.store(0, Relaxed);
    if let Some(m) = crate::metal::metal_if_loaded() {
        let s = m.archive_stats(true);
        if force {
            tracing::info!(
                enabled = s.enabled,
                hits = s.hits,
                misses = s.misses,
                shards_loaded = s.shards_loaded,
                shards_written = s.shards_written,
                add_failures = s.add_failures,
                save_failures = s.save_failures,
                rename_failures = s.rename_failures,
                "metal binary archive flushed"
            );
        }
    }
    library::save_metal_prebuilt();
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    blueprints::flush();
    if crate::metal::on() {
        flush_metal_archives(true);
    }
    library::save(true);
}

/// Scoped shader deduplication pool for offline prebuilds: shares one
/// `Arc<Shader>` (and therefore one `OnceLock<Option<Translated>>`) across all
/// pipelines referencing the same `(stage, blake3)` container, then evicts the
/// entry as soon as its last pipeline finishes so memory stays bounded.
#[cfg(windows)]
pub struct PrebuildShaderPool {
    entries: Mutex<HashMap<(&'static str, [u8; 32]), (Option<Arc<Shader>>, usize)>>,
}

#[cfg(windows)]
impl PrebuildShaderPool {
    pub fn new(use_counts: HashMap<(&'static str, [u8; 32]), usize>) -> Self {
        let entries = use_counts
            .into_iter()
            .filter(|&(_, n)| n > 0)
            .map(|(k, n)| (k, (None, n)))
            .collect();
        Self {
            entries: Mutex::new(entries),
        }
    }

    fn get_or_init(
        &self,
        stage: &'static str,
        hash: [u8; 32],
        load: impl FnOnce() -> Option<Vec<u8>>,
    ) -> Option<Arc<Shader>> {
        let key = (stage, hash);
        {
            let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((Some(arc), _)) = guard.get(&key) {
                return Some(arc.clone());
            }
        }
        let bytes = load()?;
        let digest = blake3::Hash::from(hash);
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((slot, _)) = guard.get_mut(&key) {
            return Some(
                slot.get_or_insert_with(|| Arc::new(Shader::with_hash(stage, &bytes, digest)))
                    .clone(),
            );
        }
        Some(Arc::new(Shader::with_hash(stage, &bytes, digest)))
    }

    /// Decrements remaining uses for each shader in `p`, dropping shaders whose
    /// final queued pipeline has finished.
    pub fn release(&self, p: &Prebuild) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        for s in &p.shaders {
            let key = (s.stage, s.full_hash);
            if let Some((_, rem)) = guard.get_mut(&key) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    guard.remove(&key);
                }
            }
        }
    }

    #[cfg(test)]
    fn active_entries(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// The pre-build: a title pipeline made ahead of a run into the pipeline
/// library (`use_pipeline_cache`), by the code a run makes it with, so the
/// run finds it there under the same name.
#[cfg(windows)]
pub struct Prebuild {
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<host::GraphicsState>>,
}

// SAFETY: as `make::Pending`: the graphics state's input elements point
// into its own names, and it is only read.
#[cfg(windows)]
unsafe impl Send for Prebuild {}

#[cfg(windows)]
impl Prebuild {
    /// The pipeline a creation stream describes, as the title passes it to
    /// the device.
    ///
    /// # Safety
    /// The stream's pointers point at live shader code and input elements.
    pub unsafe fn graphics(stream: &[u8]) -> Prebuild {
        // Shaders of their own: a pre-build must not keep every container.
        let own = |stage, code: &Bytecode| {
            // SAFETY: the caller's pointers.
            code_of(code).map(|b| Arc::new(Shader::new(stage, unsafe { &*b })))
        };
        let (shaders, graphics) = read_stream(stream, own);
        Prebuild {
            shaders,
            graphics: Some(Box::new(graphics)),
        }
    }

    /// The compute pipeline of a container.
    pub fn compute(container: &[u8]) -> Prebuild {
        Prebuild {
            shaders: vec![Arc::new(Shader::new("compute", container))],
            graphics: None,
        }
    }

    /// Fast key computation for a compute pipeline without reading its container.
    pub fn compute_key(hash: [u8; 32]) -> String {
        let stub = Arc::new(Shader::stub("compute", hash));
        make::key(&[stub], None)
    }

    /// Fast key computation for a graphics blueprint without reading its shader
    /// containers (reconstructs `GraphicsState` and applies `no_depth_write`).
    pub fn graphics_blueprint_key(
        stages: &[(&'static str, [u8; 32])],
        state_bytes: &[u8],
    ) -> Option<String> {
        let stubs: Vec<Arc<Shader>> = stages
            .iter()
            .map(|&(stage, hash)| Arc::new(Shader::stub(stage, hash)))
            .collect();
        let mut graphics = host::GraphicsState::decode(state_bytes)?;
        no_depth_write::apply(&stubs, &mut graphics);
        Some(make::key(&stubs, Some(&graphics)))
    }

    /// Builds a compute `Prebuild` sharing its `Arc<Shader>` through `pool`.
    pub fn compute_pooled(
        hash: [u8; 32],
        load: impl FnOnce() -> Option<Vec<u8>>,
        pool: &PrebuildShaderPool,
    ) -> Option<Prebuild> {
        let cs = pool.get_or_init("compute", hash, load)?;
        Some(Prebuild {
            shaders: vec![cs],
            graphics: None,
        })
    }

    /// Builds a graphics `Prebuild` from a recorded blueprint, sharing its
    /// `Arc<Shader>`s through `pool`.
    pub fn graphics_blueprint_pooled(
        stages: &[(&'static str, [u8; 32])],
        state_bytes: &[u8],
        mut load: impl FnMut([u8; 32]) -> Option<Vec<u8>>,
        pool: &PrebuildShaderPool,
    ) -> Option<Prebuild> {
        let mut shaders = Vec::with_capacity(stages.len());
        for &(stage, hash) in stages {
            shaders.push(pool.get_or_init(stage, hash, || load(hash))?);
        }
        let mut graphics = host::GraphicsState::decode(state_bytes)?;
        no_depth_write::apply(&shaders, &mut graphics);
        Some(Prebuild {
            shaders,
            graphics: Some(Box::new(graphics)),
        })
    }

    /// What a run lists the pipeline by (its early list).
    pub fn key(&self) -> String {
        make::key(&self.shaders, self.graphics.as_deref())
    }

    /// Its shaders and state as a diagnostics build logs them.
    pub fn describe(&self) -> String {
        let state = self.graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
        format!("{:?}\t{state}", self.shaders)
    }

    /// Makes the host pipeline, or finds it in the library; why not if it
    /// gets none.
    pub fn make(&self) -> Result<(), String> {
        let key = self.key();
        library::keep_early_list();
        // Without the run's log lines per shader and pipeline: tens of
        // thousands of them would bury the pre-build's own report.
        let quiet = tracing::Dispatch::none();
        if crate::metal::on() {
            let made = tracing::dispatcher::with_default(&quiet, || {
                metal::MetalPipeline::new_for_prebuild(&self.shaders, self.graphics.as_deref())
            });
            return match made {
                Some(p) => {
                    p.release_now();
                    #[cfg(feature = "diagnostics")]
                    make::log_built(&key);
                    library::note_prebuilt(key);
                    flush_metal_archives(false);
                    Ok(())
                }
                None => Err(match self.shaders.iter().find(|s| s.translated().is_none()) {
                    Some(s) => format!("{} shader does not translate", s.stage),
                    None => "Metal refuses it".into(),
                }),
            };
        }
        let made = tracing::dispatcher::with_default(&quiet, || {
            host::HostPipeline::new(&self.shaders, self.graphics.as_deref())
        });
        #[cfg(feature = "diagnostics")]
        make::log_built(&key);
        if made.is_some() {
            // shortcut: a pipeline the library refused to store is listed
            // too; a run then makes it at first use.
            library::note_prebuilt(key);
        }
        library::save(false);
        match made {
            Some(_) => Ok(()),
            None => Err(match self.shaders.iter().find(|s| s.translated().is_none()) {
                Some(s) => format!("{} shader does not translate", s.stage),
                None => "the host refuses it".into(),
            }),
        }
    }
}

/// Host pipelines made, and loaded from the library, since the start.
#[cfg(windows)]
pub fn pipeline_counts() -> (u64, u64) {
    if crate::metal::on() {
        let total: u64 = metal::made().into_iter().sum();
        let hits = crate::metal::metal_if_loaded().map_or(0, |m| m.archive_stats(false).hits);
        return (total.saturating_sub(hits), hits);
    }
    use std::sync::atomic::Ordering::Relaxed;
    (library::MADE.load(Relaxed), library::LOADED.load(Relaxed))
}

/// Summary of the Metal binary archive counters, if the Metal backend was used.
#[cfg(windows)]
pub fn metal_archive_summary() -> Option<String> {
    if !crate::metal::on() {
        return None;
    }
    let s = crate::metal::metal_if_loaded()?.archive_stats(false);
    Some(format!(
        "enabled={} hits={} misses={} shards_loaded={} shards_written={} failures=(add={},save={},rename={})",
        s.enabled,
        s.hits,
        s.misses,
        s.shards_loaded,
        s.shards_written,
        s.add_failures,
        s.save_failures,
        s.rename_failures,
    ))
}

/// Whether a pre-build has put the title pipeline `key` in the library
/// (a second pre-build skips it without translating or loading anything).
#[cfg(windows)]
pub fn prebuilt(key: &str) -> bool {
    library::prebuilt(key)
}

/// Whether an earlier run drew or dispatched with the title pipeline `key`.
#[cfg(windows)]
pub fn wanted_early(key: &str) -> bool {
    library::wanted_early(key)
}

/// Number of pipeline keys currently recorded as prebuilt for the active tag.
#[cfg(windows)]
pub fn prebuilt_count() -> usize {
    library::prebuilt_count()
}

/// Number of pipeline keys listed in `early-pipelines.txt`.
#[cfg(windows)]
pub fn early_count() -> usize {
    library::early_count()
}

#[cfg(test)]
mod tests {
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    /// Unset or empty, `MACBOX_SKIP_PIPELINES` gives no hashes and no line;
    /// set, one line with the count of hashes taken (0 if none was one).
    #[test]
    fn skip_line_only_when_set() {
        assert!(super::parse_skip_hashes("").is_empty());
        assert_eq!(super::skip_line("", 0), None);
        assert_eq!(super::skip_line("  ", 0), None);
        let value = "0123456789abcdef,0011223344556677,xyz";
        let hashes = super::parse_skip_hashes(value);
        let line = super::skip_line(value, hashes.len()).expect("a line when set");
        assert!(line.starts_with("MACBOX_SKIP_PIPELINES: ") && line.contains(" 2 shader hashes "), "{line}");
        let none = super::skip_line("xyz", 0).expect("a line when set");
        assert!(none.contains(" 0 shader hashes "), "{none}");
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// The slice a title's stream (or a pre-build's) is in need not be
    /// 8-aligned: its bytecode is read as it lies.
    #[test]
    fn a_stream_of_any_alignment_is_read() {
        let mut backing = [0u64; 5];
        // SAFETY: the 40 bytes of `backing`, one off its (aligned) start.
        let stream = unsafe { std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>().add(1), 32) };
        stream[..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader
        stream[8..16].copy_from_slice(&0x1000usize.to_le_bytes());
        stream[16..24].copy_from_slice(&7usize.to_le_bytes());
        assert_ne!(stream.as_ptr() as usize % 8, 0);
        let seen = std::cell::RefCell::new(Vec::new());
        read_stream(stream, |stage, code| {
            seen.borrow_mut().push((stage, code.code as usize, code.size));
            None
        });
        assert_eq!(*seen.borrow(), [("vertex", 0x1000, 7)]);
    }

    /// A spilled container leaves memory, is on disk whole, and one already
    /// there is kept rather than written again.
    #[cfg(windows)]
    #[test]
    fn spilled_containers_round_trip_through_their_file() {
        let dir = tempfile::tempdir().unwrap();
        let bytes: Vec<u8> = (0..5000u32).map(|i| (i * 31) as u8).collect();
        let full = *blake3::hash(&bytes).as_bytes();
        let s = Shader::new("pixel", &bytes);
        spill_to(dir.path(), &s, &full);
        assert!(s.container.lock().unwrap().is_empty(), "left memory");
        assert_eq!(s.spilled.get(), Some(&full));
        assert_eq!(crate::read_file(&spill_path(dir.path(), &full)).unwrap(), bytes);
        let again = Shader::new("pixel", &bytes);
        spill_to(dir.path(), &again, &full);
        assert!(again.container.lock().unwrap().is_empty() && again.spilled.get() == Some(&full));
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.lock().unwrap().clone()))
            .collect()
    }

    /// A compute pipeline the acceleration-structure builder creates (its
    /// bytecode in the builder's image) is known as the builder's, and its
    /// dispatches are held back while its host pipeline is not made: here
    /// never, as its bytes are no shader container. Pipelines of other
    /// code are never held back.
    #[cfg(windows)]
    #[test]
    fn builder_dispatches_wait_for_every_builder_pipeline() {
        let _one = builder::test_lock();
        let code = [0xB0u8; 64];
        let create = |code: &[u8]| {
            let desc = ComputeHead {
                root: std::ptr::null(),
                stage: Bytecode {
                    code: code.as_ptr(),
                    size: code.len(),
                },
            };
            let mut p: This = std::ptr::null();
            assert_eq!(
                create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
                S_OK
            );
            p
        };
        builder::note_title_dll("xboxbvhbuilder.DLL", code.as_ptr() as usize, code.len());
        let p = create(&code);
        let other_code = [0xC0u8; 64];
        let other = create(&other_code);
        builder::note_title_dll("XboxBvhBuilder.dll", 0, 0);
        assert!(
            pipeline(p).builder,
            "its bytecode is in the builder's image"
        );
        assert!(!pipeline(other).builder);
        // Its host pipeline is started at once and refused.
        let refused = (0..500).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            make::state(&pipeline(p).host).is_some()
        });
        assert!(refused, "the builder's pipeline was started");
        assert_eq!(make::state(&pipeline(p).host), Some(false));
        assert!(
            held_back(p),
            "one builder pipeline missing: the builder waits"
        );
        assert!(!held_back(other));
        for q in [p, other] {
            slot::<extern "system" fn(This) -> u32>(q, 0x10)(q);
        }
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    #[cfg(windows)]
    #[test]
    fn translation_lets_the_container_go() {
        // Not a container: it does not translate, and goes all the same.
        let s = Shader::new("compute", &[1, 2, 3]);
        assert!(s.translated().is_none());
        assert!(s.container.lock().unwrap().is_empty());
        assert_eq!(s.size, 3);
    }

    /// The stream layout a console title builds: root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// The pre-build reads a stream as the title's creation does: the same
    /// shaders and state, so the same key and the same host pipeline name.
    #[cfg(windows)]
    #[test]
    fn a_prebuild_is_the_pipeline_the_title_creates() {
        let (vs, ps) = ([7u8; 9], [5u8; 6]);
        let name = c"TEXCOORD";
        // One input element: name, index 2, format 16, slot 1, offset 8.
        let mut element = [0u8; 32];
        element[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
        for (i, w) in [2u32, 16, 1, 8, 0, 0].iter().enumerate() {
            element[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        let mut stream = vec![0u8; 0x2b0];
        let put = |s: &mut Vec<u8>, at: usize, v: u64| {
            s[at..at + 8].copy_from_slice(&v.to_le_bytes())
        };
        let kinds = [(0x10, 1), (0x28, 2), (0x40, 3), (0x58, 4), (0x70, 5), (0x88, 8)];
        for (at, kind) in kinds.into_iter().chain([(0x210, 21), (0x250, 17)]) {
            put(&mut stream, at, kind);
        }
        put(&mut stream, 0x18, vs.as_ptr() as u64);
        put(&mut stream, 0x20, vs.len() as u64);
        put(&mut stream, 0x30, ps.as_ptr() as u64);
        put(&mut stream, 0x38, ps.len() as u64);
        put(&mut stream, 0x8c, 1 << 32); // independent blend
        put(&mut stream, 0x1d8, 9 | 0xffff_ffff << 32);
        put(&mut stream, 0x1e0, 10 | 3 << 32); // solid fill
        put(&mut stream, 0x254, 1);
        put(&mut stream, 0x260, 12);
        put(&mut stream, 0x268, element.as_ptr() as u64);
        put(&mut stream, 0x270, 1);
        put(&mut stream, 0x278, 14 | 4 << 32);
        put(&mut stream, 0x280, 15 | 87 << 32);
        put(&mut stream, 0x2a0, 1 << 32);
        put(&mut stream, 0x2a8, 16 | 40 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        // SAFETY: the stream points at live code and elements.
        let pre = unsafe { Prebuild::graphics(&stream) };
        let title = pipeline(p);
        assert_eq!(pre.key(), title.host.key);
        let state = title.host.graphics.as_deref().unwrap().describe();
        assert!(state.contains(r#"\"TEXCOORD\" 2 16 1 8 0 0"#), "{state}");
        assert_eq!(pre.describe(), format!("{:?}\t{state}", title.shaders));
        // Another state is another pipeline.
        put(&mut stream, 0x1e0, 10 | 2 << 32);
        // SAFETY: as above.
        assert_ne!(unsafe { Prebuild::graphics(&stream) }.key(), title.host.key);
    }

    /// `GraphicsState::encode` / `decode` and `Prebuild::graphics_blueprint_*`
    /// preserve every field so offline blueprint prebuilds produce the exact
    /// same `describe()` and key as live `create_stream`.
    #[cfg(windows)]
    #[test]
    fn graphics_state_round_trips_through_blueprint_with_identical_key_and_describe() {
        let (vs, ps) = (b"DXBC_VS_ROUNDTRIP_TEST_BYTES", b"DXBC_PS_ROUNDTRIP_TEST_BYTES");
        let name = c"TEXCOORD";
        let mut element = [0u8; 32];
        element[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
        for (i, w) in [2u32, 16, 1, 8, 1, 4].iter().enumerate() {
            element[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        let mut stream = vec![0u8; 0x2b0];
        let put = |s: &mut Vec<u8>, at: usize, v: u64| {
            s[at..at + 8].copy_from_slice(&v.to_le_bytes())
        };
        let kinds = [(0x10, 1), (0x28, 2), (0x88, 8)];
        for (at, kind) in kinds.into_iter().chain([(0x210, 21), (0x250, 17)]) {
            put(&mut stream, at, kind);
        }
        put(&mut stream, 0x18, vs.as_ptr() as u64);
        put(&mut stream, 0x20, vs.len() as u64);
        put(&mut stream, 0x30, ps.as_ptr() as u64);
        put(&mut stream, 0x38, ps.len() as u64);
        put(&mut stream, 0x8c, 1 << 32); // independent blend
        put(&mut stream, 0x1d8, 9 | 0xffff_ffff << 32);
        put(&mut stream, 0x1e0, 10 | 3 << 32); // solid fill
        put(&mut stream, 0x254, 1);
        put(&mut stream, 0x260, 12);
        put(&mut stream, 0x268, element.as_ptr() as u64);
        put(&mut stream, 0x270, 1);
        put(&mut stream, 0x278, 14 | 3 << 32); // triangle
        put(&mut stream, 0x280, 15 | 87 << 32); // BGRA8
        put(&mut stream, 0x2a0, 1 << 32); // 1 RT
        put(&mut stream, 0x2a8, 16 | 40 << 32); // D32_FLOAT

        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        let title = pipeline(p);
        let orig_state = title.host.graphics.as_deref().unwrap();

        let mut encoded = Vec::new();
        orig_state.encode(&mut encoded);
        let decoded = host::GraphicsState::decode(&encoded).expect("decode GraphicsState");
        assert_eq!(decoded.describe(), orig_state.describe());
        // Truncated or padded buffers must be rejected cleanly.
        assert!(host::GraphicsState::decode(&encoded[..encoded.len() - 1]).is_none());
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(host::GraphicsState::decode(&extra).is_none());

        let vs_hash = *blake3::hash(vs).as_bytes();
        let ps_hash = *blake3::hash(ps).as_bytes();
        let stages = [("vertex", vs_hash), ("pixel", ps_hash)];
        let fast_key = Prebuild::graphics_blueprint_key(&stages, &encoded).expect("fast key");
        assert_eq!(fast_key, title.host.key);

        let mut counts = HashMap::new();
        counts.insert(("vertex", vs_hash), 1);
        counts.insert(("pixel", ps_hash), 1);
        let pool = PrebuildShaderPool::new(counts);
        let pre = Prebuild::graphics_blueprint_pooled(
            &stages,
            &encoded,
            |h| {
                if h == vs_hash {
                    Some(vs.to_vec())
                } else if h == ps_hash {
                    Some(ps.to_vec())
                } else {
                    None
                }
            },
            &pool,
        )
        .expect("pooled graphics prebuild");
        assert_eq!(pre.key(), title.host.key);
        assert_eq!(pre.describe(), format!("{:?}\t{}", title.shaders, orig_state.describe()));
        pool.release(&pre);
        assert_eq!(pool.active_entries(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn prebuild_shader_pool_deduplicates_and_evicts_on_last_release() {
        let bytes = b"DXBC_SHARED_SHADER_CONTAINER".to_vec();
        let hash = *blake3::hash(&bytes).as_bytes();
        let mut counts = HashMap::new();
        counts.insert(("compute", hash), 2);
        let pool = PrebuildShaderPool::new(counts);

        let loads = std::sync::atomic::AtomicUsize::new(0);
        let load = || {
            loads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(bytes.clone())
        };
        let p1 = Prebuild::compute_pooled(hash, load, &pool).expect("p1");
        let p2 = Prebuild::compute_pooled(hash, load, &pool).expect("p2");
        assert_eq!(loads.load(std::sync::atomic::Ordering::Relaxed), 1, "shared shader loaded once");
        assert!(Arc::ptr_eq(&p1.shaders[0], &p2.shaders[0]));
        assert_eq!(pool.active_entries(), 1);
        pool.release(&p1);
        assert_eq!(pool.active_entries(), 1);
        pool.release(&p2);
        assert_eq!(pool.active_entries(), 0);
    }
}

#[cfg(all(test, windows))]
mod depth_bounds_test;
#[cfg(all(test, windows))]
mod thread_dispatch_tests;
