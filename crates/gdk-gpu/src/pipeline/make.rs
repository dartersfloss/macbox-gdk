//! Workers translate and compile pipelines outside the recording thread.
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Full-screen passes can opt into separate workers and a longer wait (see
//! [`screen`], from upstream 18e57db).
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a pass the title runs only once and whose pipeline takes longer
//! is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use super::screen;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    /// Whether it went into the queue of pipelines a draw waits for, and
    /// whether a worker took it (it may be in both queues).
    now: AtomicBool,
    taken: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`MACBOX_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `MACBOX_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// First title frame on which a draw waited for this pipeline (`u64::MAX`
    /// before any wait), so quiet-queue first-use waits do not repeat across
    /// frames for multi-second outlier shaders.
    first_wait_frame: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe_cached()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            made,
            metal: OnceLock::new(),
            skipped_shader,
            used: AtomicBool::new(false),
            first_wait_frame: AtomicU64::new(u64::MAX),
        }
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics.as_deref())
                })) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| e.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("?");
                        tracing::error!(shaders = ?self.shaders, panic = msg, "metal pipeline panicked");
                        None
                    }
                };
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                let _ = self.metal.set(made);
                return None;
            }
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe_cached()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `MACBOX_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("MACBOX_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        if let Err(error) = gdk_core::ensure_outside_repo(std::path::Path::new(path)) {
            tracing::warn!(%error, "pipeline log refused");
            return;
        }
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const BUDGET: Duration = Duration::from_millis(500);

/// Default live-gameplay (`frame >= 300`) wait budgets in ms when no explicit
/// override is set:
/// - Quiet/streaming first frame (`waiting <= BURST_QUEUE`): wait longer so
///   single or small parallel batches of new pipelines finish in-frame instead
///   of dropping geometry for one frame.
/// - Compile burst (`waiting > BURST_QUEUE`) or subsequent frames of a slow
///   outlier shader: fall back to the tight floor so gameplay stays responsive
///   while background workers drain the queue.
const GRAPHICS_QUIET_MS: u64 = 4;
const COMPUTE_QUIET_MS: u64 = 6;
const GRAPHICS_BURST_MS: u64 = 2;
const COMPUTE_BURST_MS: u64 = 4;
const BURST_QUEUE: u64 = 8;

/// Optional user override for non-screen graphics pipelines during live
/// gameplay (`MACBOX_GRAPHICS_BUDGET_MS`).
fn graphics_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("MACBOX_GRAPHICS_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Optional user override for compute pipelines during live gameplay
/// (`MACBOX_COMPUTE_BUDGET_MS`).
fn compute_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("MACBOX_COMPUTE_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Longest wait for one pipeline when uses are not skipped: past it, the
/// use is skipped after all, so a worker that never finishes cannot hang
/// the title.
const NO_SKIP_CAP: Duration = Duration::from_secs(120);

/// Longest one live frame (`frame >= 300`) waits for pipelines by the clock
/// when uses are not skipped, from its first wait on. [`NO_SKIP_CAP`] counts
/// the waits of every recording thread together, so by the clock a frame
/// whose threads all wait ends only after 120 s over their number: 24 to
/// 33 s when a few hundred pipelines are first used in one frame with none
/// of them made (translations or the pipeline archive cold after a new
/// build). A title that takes a frame that long for a hung GPU ends itself.
/// Past this the frame's remaining uses are skipped, as they were at the cap,
/// and the workers go on making the pipelines for the frames after it.
const NO_SKIP_FRAME: Duration = Duration::from_secs(10);

/// What is left of a no-skip wait: of [`NO_SKIP_CAP`] after `waited` (every
/// thread's waits this frame), and in a live frame of [`NO_SKIP_FRAME`] after
/// `since_first` (the time since the frame's first wait).
fn no_skip_left(frame: u64, waited: Duration, since_first: Duration) -> Duration {
    let left = NO_SKIP_CAP.saturating_sub(waited);
    if frame < 300 {
        return left;
    }
    left.min(NO_SKIP_FRAME.saturating_sub(since_first))
}

/// Whether a use may be skipped when its pipeline is not made within the
/// frame's budget (`MACBOX_PIPELINE_SKIP=1`, or a budget set with
/// `MACBOX_GRAPHICS_BUDGET_MS` / `MACBOX_COMPUTE_BUDGET_MS`). By default a
/// use waits until its pipeline is made: a title draws some passes only
/// once (tables at load), and a skipped one stays missing for the session.
fn skips_allowed(override_ms: Option<u64>) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    override_ms.is_some()
        || *ON.get_or_init(|| std::env::var("MACBOX_PIPELINE_SKIP").is_ok_and(|v| v.trim() == "1"))
}

/// Per-frame wait budget for a non-screen pipeline.
fn live_budget(
    graphics: bool,
    frame: u64,
    first_frame: bool,
    waiting: u64,
    override_ms: Option<u64>,
) -> Duration {
    if frame < 300 {
        return BUDGET;
    }
    if let Some(ms) = override_ms {
        return Duration::from_millis(ms);
    }
    let ms = if first_frame && waiting <= BURST_QUEUE {
        if graphics { GRAPHICS_QUIET_MS } else { COMPUTE_QUIET_MS }
    } else if graphics {
        GRAPHICS_BURST_MS
    } else {
        COMPUTE_BURST_MS
    };
    Duration::from_millis(ms)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Uses skipped because the pipeline was still compiling when the frame's wait
/// budget ran out (not refused or explicitly skipped via `MACBOX_SKIP_PIPELINES`).
static PENDING_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Pending-compile skips since the last call (for the frame summary).
pub(crate) fn take_pending_skips() -> u64 {
    PENDING_SKIPS.swap(0, Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Listed for an early start in later runs from its first use, made or
    // not: one a run never got made is the one it should start early.
    if !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, String::new);
    }
    if p.made.get().is_none() {
        start(p, true);
        wait(p, crate::frame::current());
        if p.made.get().is_none() {
            PENDING_SKIPS.fetch_add(1, Ordering::Relaxed);
            if !skips_allowed(None) {
                tracing::warn!(key = %p.key, "pipeline not made within the wait limit: its use is skipped");
            }
        }
    }
    p.made.get()?.as_ref()
}

/// The Metal pipeline (`MACBOX_GPU=metal`), queued on first use and waited for
/// within the per-frame budget just like [`ready`].
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    let trace = crate::metal::frame_trace::counters().and_then(|counts| {
        counts.pipeline_request();
        p.made.get().is_none().then(|| (counts, Instant::now()))
    });
    let _ = ready(p);
    if let Some((counts, start)) = trace {
        counts.pending_pipeline(start.elapsed());
    }
    p.metal.get()?.as_ref()
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, false);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// Queues `p` for the workers: once, and once more ahead of the early
/// starts if a draw waits for it (`now`) while it is still queued.
fn start(p: &Arc<Pending>, now: bool) {
    if let Some(now) = enqueue(p, now) {
        queue(p.clone(), now);
    }
}

/// Which queue `p` goes into now (true: the one draws wait for), if any.
fn enqueue(p: &Pending, now: bool) -> Option<bool> {
    let first = !p.queued.swap(true, Ordering::Relaxed);
    if first {
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
    }
    let ahead = now && !p.now.swap(true, Ordering::Relaxed);
    (first || ahead && !p.taken.load(Ordering::Relaxed)).then_some(ahead)
}

/// `MACBOX_PREWARM_ALL=1`: queue every created pipeline for background
/// translation and Metal binary-archive compilation at creation time (used by
/// `tools/macos/prewarm.sh` to populate the on-disk caches before playing).
fn prewarm_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_PREWARM_ALL").is_ok_and(|v| v == "1"))
}

/// `MACBOX_PSO_CAPTURE_ONLY=1`: skip eager creation-time compilation so a
/// fast capture pass can record PSO blueprints and hand off compilation to
/// offline `gdk-run prebuild` (`MACBOX_PREBUILD=1`) without stalling in-game.
fn capture_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_PSO_CAPTURE_ONLY").is_ok_and(|v| v == "1"))
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or whenever `MACBOX_PREWARM_ALL=1` is set.
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    if capture_only() {
        return;
    }
    let prewarm_compute = crate::metal::on() && p.graphics.is_none() && p.shaders.len() == 1;
    if p.made.get().is_none()
        && !p.shaders.is_empty()
        && (prewarm_all() || prewarm_compute || super::library::wanted_early(&p.key))
    {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, false);
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    if p.screen && wait_long(p) {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        WAITED_US.store(0, Ordering::Relaxed);
    }
    let first_frame = match p.first_wait_frame.compare_exchange(
        u64::MAX,
        frame,
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        Ok(_) => true,
        Err(prev) => prev == frame,
    };
    let graphics = p.graphics.is_some();
    let override_ms = if graphics { graphics_budget_override() } else { compute_budget_override() };
    let waited = Duration::from_micros(WAITED_US.load(Ordering::Relaxed));
    let left = if skips_allowed(override_ms) {
        live_budget(graphics, frame, first_frame, WAITING.load(Ordering::Relaxed), override_ms).saturating_sub(waited)
    } else {
        // When this frame's first wait began, whichever thread's it was.
        static FIRST: Mutex<(u64, Option<Instant>)> = Mutex::new((u64::MAX, None));
        let first = {
            let mut first = FIRST.lock().unwrap_or_else(|e| e.into_inner());
            if first.0 != frame {
                *first = (frame, None);
            }
            *first.1.get_or_insert_with(Instant::now)
        };
        no_skip_left(frame, waited, first.elapsed())
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    WAITED_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let made = p.made.get().is_some();
    if !made {
        screen::ran_out();
    }
    let ms = started.elapsed().as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: those draws wait for, then those started
/// early. The second pair is the screen passes' (see [`screen`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 2]>, Condvar);
static QUEUES: [Queues; 2] = [
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
    (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new()),
];

/// Hands `p` to the workers (half the logical processors, 2 to 8, and
/// [`screen::WORKERS`] for screen passes), started on first use.
fn queue(p: Arc<Pending>, now: bool) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            tracing::info!(
                workers = screen::WORKERS,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            screen::WORKERS
        } else {
            // Below-normal background workers yield automatically to gameplay threads.
            // On <=12 GiB Metal working sets (16-18 GiB Macs), cap concurrency to 4
            // (or MACBOX_PIPELINE_WORKERS) to avoid 1+ GiB parallel compiler RAM spikes.
            let env_workers = std::env::var("MACBOX_PIPELINE_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0);
            if let Some(n) = env_workers {
                n.clamp(1, 16)
            } else {
                #[cfg(windows)]
                let low_mem_metal = crate::metal::on() && {
                    let ws = crate::metal::working_set();
                    ws > 0 && ws <= (12 << 30)
                };
                #[cfg(not(windows))]
                let low_mem_metal = false;
                let max_workers = if low_mem_metal {
                    4
                } else if crate::metal::on() {
                    16
                } else {
                    8
                };
                std::thread::available_parallelism().map_or(2, |n| {
                    let want = if crate::metal::on() { n.get().saturating_sub(1) } else { n.get() * 2 / 3 };
                    want.clamp(2, max_workers)
                })
            }
        };
        let name = if p.screen { "gdk-pipelines-screen" } else { "gdk-pipelines" };
        (0..n)
            .filter(|i| {
                let spawned = std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || work(kind));
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count()
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::Relaxed) {
            p.make();
            WAITING.fetch_sub(1, Ordering::Relaxed);
            if p.screen {
                screen::made();
            }
        }
        return;
    }
    let (lock, work) = &QUEUES[kind];
    lock.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!now)].push_back(p);
    work.notify_one();
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), those draws wait for first, and saves the cache when idle
/// (first uses of pipelines made before).
fn work(kind: usize) {
    // Keep non-screen background workers below the title's threads, but leave
    // screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    if kind == 0 || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::Relaxed) {
            continue; // its other queue entry
        }
        p.make();
        if p.screen {
            screen::made();
        }
        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An early start is queued once; a draw waiting for it puts it ahead,
    /// once, unless a worker has taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&p, false), Some(false));
        assert_eq!(enqueue(&p, false), None);
        assert_eq!(enqueue(&p, true), Some(true));
        assert_eq!(enqueue(&p, true), None);
        let q = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&q, false), Some(false));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, true), None);
        let r = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&r, true), Some(true));
        assert_eq!(enqueue(&r, false), None);
        // Counted as waiting by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                cadence: None,
                debug_name: None,
                full_hash: [0; 32],
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
                counted: OnceLock::new(),
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            cadence: None,
            debug_name: None,
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.queued.load(Ordering::Relaxed),
                warm.queued.load(Ordering::Relaxed)
            ),
            (false, false)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }

    #[test]
    fn a_live_frame_without_skips_stops_waiting_by_the_clock_not_by_the_threads_sum() {
        let s = Duration::from_secs;
        // Loading frames (< 300) keep the whole cap: passes drawn once wait.
        assert_eq!(no_skip_left(299, s(0), s(60)), NO_SKIP_CAP);
        assert_eq!(no_skip_left(299, s(100), s(60)), s(20));
        // A live frame's first wait has the frame's limit, not the cap.
        assert_eq!(no_skip_left(300, s(0), s(0)), NO_SKIP_FRAME);
        // Five threads waiting side by side: 4 s by the clock is 20 s of the
        // cap, and the frame still ends with the clock.
        assert_eq!(no_skip_left(1371, s(20), s(4)), NO_SKIP_FRAME - s(4));
        assert_eq!(no_skip_left(1371, s(50), NO_SKIP_FRAME), Duration::ZERO);
        assert_eq!(no_skip_left(1371, s(1), NO_SKIP_FRAME + s(15)), Duration::ZERO);
        // One thread that waited the cap alone has none left either way.
        assert_eq!(no_skip_left(1371, NO_SKIP_CAP, s(1)), Duration::ZERO);
        // The limit has to end a frame well before a frame of 24 s, the
        // shortest stall that ended a title, whatever the thread count.
        assert!(NO_SKIP_FRAME <= s(12));
    }

    #[test]
    fn adaptive_live_budget_waits_longer_on_quiet_first_use_and_drops_on_bursts_or_repeats() {
        // Boot frames (< 300) always keep the 500 ms startup budget.
        assert_eq!(live_budget(true, 100, true, 1, None), BUDGET);
        assert_eq!(live_budget(false, 299, false, 50, Some(0)), BUDGET);
        // Explicit user overrides always win during live gameplay.
        assert_eq!(live_budget(true, 500, true, 1, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(true, 500, false, 50, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(false, 500, true, 1, Some(0)), Duration::ZERO);
        // Quiet queue on a pipeline's first waited frame gets the higher budget.
        assert_eq!(live_budget(true, 500, true, 1, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE, None), Duration::from_millis(COMPUTE_QUIET_MS));
        // Compile burst (> BURST_QUEUE) drops to the tight floor.
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(COMPUTE_BURST_MS));
        // Subsequent frames of a still-compiling slow outlier drop to the tight floor.
        assert_eq!(live_budget(true, 501, false, 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 501, false, 1, None), Duration::from_millis(COMPUTE_BURST_MS));
    }

    #[test]
    fn skipped_shader_does_not_increment_pending_skips() {
        let _ = take_pending_skips();
        let hashes = crate::pipeline::parse_skip_hashes("fedcba9876543210");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "fedcba9876543210".into(),
            cadence: None,
            debug_name: None,
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let p = Arc::new(Pending::new(vec![shader], None, &hashes));
        assert!(ready(&p).is_none());
        assert_eq!(take_pending_skips(), 0);
    }
}
