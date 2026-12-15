//! mac: the title's queues on Metal (`MACBOX_GPU=metal`).
//!
//! What the title submits is held per queue in order, behind the memory
//! values its segments wait for (`crate::hold`, as on the D3D12 path).
//! What may run is submitted to the one Metal queue at once, a command
//! buffer per segment, with no CPU wait: the title's work runs while it
//! records the next. Each submission owes, once the GPU has run it, its
//! segments' bottom-of-pipe writes and query values, and the fence Signals
//! queued behind it; a thread of ours waits for each serial in turn and pays
//! what it owes, then runs what that let run ([`completion`]). Every
//! submission goes to the same Metal queue, so a serial is run after every
//! smaller one: a Signal behind anything submitted is owed at the last
//! serial submitted.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::hold::{Held, Item, LaneSync, World};
use crate::list::metal::SubmittedSegment;
use crate::object::This;
use crate::queue::Written;

/// Whether D3D12 compute queues route to a dedicated Metal async-compute queue
/// (`MACBOX_METAL_ASYNC_COMPUTE=1`, matching `metal-bridge.sh`).
fn async_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_METAL_ASYNC_COMPUTE").as_deref() == Ok("1"))
}

#[inline]
fn merge_clock(dst: &mut [u64; 2], src: [u64; 2]) {
    dst[0] = dst[0].max(src[0]);
    dst[1] = dst[1].max(src[1]);
}

/// Maps per-lane `ENQUEUED_SEQ` tokens to committed Metal command-buffer
/// serials so cross-queue waits (`SubmitArgs::wait_other`,
/// `PresentArgs::wait_compute`) resolve to the exact GPU serial.
struct LaneSerialMap {
    last_serial: [u64; 2],
    pruned_max_seq: [u64; 2],
    entries: [VecDeque<(u64, u64)>; 2],
}

impl LaneSerialMap {
    const fn new() -> Self {
        Self {
            last_serial: [0; 2],
            pruned_max_seq: [0; 2],
            entries: [VecDeque::new(), VecDeque::new()],
        }
    }

    fn record(&mut self, lane: usize, end_seq: u64, serial: u64) {
        if end_seq == 0 {
            return;
        }
        self.last_serial[lane] = self.last_serial[lane].max(serial);
        self.entries[lane].push_back((end_seq, serial));
    }

    fn record_empty(&mut self, lane: usize, seq: u64) {
        if seq == 0 {
            return;
        }
        let serial = self.last_serial[lane];
        self.entries[lane].push_back((seq, serial));
    }

    fn resolve(&self, lane: usize, seq: u64) -> u64 {
        if seq == 0 || seq <= self.pruned_max_seq[lane] {
            return 0;
        }
        if let Some(&(_, serial)) = self.entries[lane].iter().find(|&&(end_seq, _)| end_seq >= seq) {
            serial
        } else {
            self.last_serial[lane]
        }
    }

    fn prune(&mut self, completed: u64) {
        for lane in 0..2 {
            while let Some(&(end_seq, serial)) = self.entries[lane].front() {
                if serial <= completed {
                    self.pruned_max_seq[lane] = self.pruned_max_seq[lane].max(end_seq);
                    self.entries[lane].pop_front();
                } else {
                    break;
                }
            }
        }
    }
}

static LANE_SERIALS: Mutex<LaneSerialMap> = Mutex::new(LaneSerialMap::new());

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    /// Highest `ENQUEUED_SEQ` submission token included in this completion entry.
    max_seq: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
    /// IDs in [`PENDING`] cleared once `pay` has written `writes` and `signals`.
    pending_ids: Vec<u64>,
    /// The segments, kept until then (their streams' argument bytes and
    /// textures).
    segments: Vec<SubmittedSegment>,
    /// Wraps resolved anew at submission time, pinned until the GPU finishes.
    pins: super::memory::Pins,
    /// Staging memory of texture uploads.
    staging: Vec<super::texture::Staging>,
    /// Shadowed typed-buffer SRVs refreshed by submission-order preludes, kept
    /// alive until the GPU finishes running this batch.
    shadows: Vec<Arc<crate::descriptor::metal::TypedView>>,
}

impl Owed {
    // Both worker coalescing and same-serial completion must retain every GPU dependency.
    fn append(&mut self, other: Self) {
        self.max_seq = self.max_seq.max(other.max_seq);
        self.writes.extend(other.writes);
        self.signals.extend(other.signals);
        self.pending_ids.extend(other.pending_ids);
        self.segments.extend(other.segments);
        self.pins.extend_from(other.pins);
        self.staging.extend(other.staging);
        self.shadows.extend(other.shadows);
    }
}

/// Bottom-of-pipe writes, CPU-side completion copy-backs, and fence signals
/// already submitted to Metal's single FIFO command queue but not yet paid to
/// CPU memory / `crate::fence`. Visible to `pump`'s GPU-to-GPU dependency
/// checks and to `memory::unwrap*` so unmapping/remapping a VA drains any
/// pending CPU write targeting that VA first.
struct PendingEntry {
    id: u64,
    /// Submission token assigned by `enqueue_submit` (`u64::MAX` while being
    /// enqueued under `BUILDING.read`, `0` for fence-only signals).
    seq: u64,
    /// Causal `[direct_seq, compute_seq]` vector clock that must complete on
    /// Metal before this entry's writes/signals are visible across lanes.
    clock: [u64; 2],
    writes: Vec<(u64, Written, usize)>,
    /// Title-memory virtual address ranges `[start, end)` that `pay()` will
    /// write on the CPU (`write32`/`write64`/`resolve_queries`,
    /// `buffer_downloads`, `texbacks`).
    cpu_ranges: Vec<(usize, usize)>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING_CPU_WRITE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

fn record_pending(
    writes: Vec<(u64, Written, usize)>,
    cpu_ranges: Vec<(usize, usize)>,
    signals: Vec<(usize, u64)>,
    seq: u64,
    clock: [u64; 2],
) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    let has_cpu = !cpu_ranges.is_empty();
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.push_back(PendingEntry { id, seq, clock, writes, cpu_ranges, signals });
    if has_cpu {
        PENDING_CPU_WRITE_ENTRIES.fetch_add(1, Ordering::Release);
    }
    id
}

fn set_pending_seq_and_clock(id: u64, seq: u64, clock: [u64; 2]) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = p.iter_mut().rev().find(|e| e.id == id) {
        entry.seq = seq;
        entry.clock = clock;
    }
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let mut removed_cpu = 0usize;
    p.retain(|e| {
        if ids.contains(&e.id) {
            if !e.cpu_ranges.is_empty() {
                removed_cpu += 1;
            }
            false
        } else {
            true
        }
    });
    if removed_cpu != 0 {
        PENDING_CPU_WRITE_ENTRIES.fetch_sub(removed_cpu, Ordering::Release);
    }
}

/// Whether any submitted batch currently has an unpaid CPU write targeting
/// title memory (lock-free fast path for `memory::unwrap*`).
pub(crate) fn has_pending_cpu_writes() -> bool {
    PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0
}

/// Highest submission token with an unpaid CPU write (`write32`/`write64`/
/// `resolve_queries`, `buffer_downloads`, or `texbacks`) targeting any address
/// in `intervals`, or `None` if no pending CPU write overlaps `intervals`.
pub(crate) fn pending_cpu_write_token(intervals: &[(usize, usize)]) -> Option<u64> {
    if intervals.is_empty() || PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) == 0 {
        return None;
    }
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let mut max_seq = 0u64;
    for entry in p.iter() {
        if entry.cpu_ranges.is_empty() {
            continue;
        }
        let overlaps = entry
            .cpu_ranges
            .iter()
            .any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1));
        if overlaps {
            let seq = if entry.seq == u64::MAX {
                ENQUEUED_SEQ.load(Ordering::Acquire)
            } else {
                entry.seq
            };
            max_seq = max_seq.max(seq);
        }
    }
    (max_seq != 0).then_some(max_seq)
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if let Some(&(at, what, bytes)) = e.writes.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64)) {
            return Some(match what {
                Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
                _ => None,
            });
        }
    }
    None
}

fn pending_fence_value(f: usize) -> u64 {
    let mut v = crate::fence::value(f as This);
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    v
}

/// Causal clock of the earliest unpaid `PENDING` signal meeting `(fence, value)`.
fn pending_fence_clock(fence: usize, value: u64) -> Option<[u64; 2]> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        if e.signals.iter().any(|&(pf, pv)| pf == fence && pv >= value) {
            return Some(e.clock);
        }
    }
    None
}

/// Causal clock of the latest unpaid `PENDING` bottom-of-pipe write overlapping `wait`.
fn pending_value_clock(wait: &crate::hold::ValueWait) -> Option<[u64; 2]> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if e.writes.iter().rev().any(|&(at, _, n)| wait.reads(at, n as u64)) {
            return Some(e.clock);
        }
    }
    None
}

/// Per-title-queue and cross-lane shared-state causal clocks (`[direct_seq, compute_seq]`)
/// used under `MACBOX_METAL_ASYNC_COMPUTE=1` to derive `wait_other_seq`.
struct LaneClocks {
    queue: BTreeMap<usize, [u64; 2]>,
    /// Highest `ENQUEUED_SEQ` per lane that marked shadowed typed SRVs dirty.
    shadow_dirty: [u64; 2],
    /// Highest `ENQUEUED_SEQ` per lane that emitted `shadow_sync` commands.
    shadow_sync: [u64; 2],
    /// Highest `ENQUEUED_SEQ` per lane that accessed or synced a depth texture
    /// with a compute-writable twin, keyed by `MetalTexture::handle`.
    twin: BTreeMap<u64, [u64; 2]>,
}

impl LaneClocks {
    const fn new() -> Self {
        Self {
            queue: BTreeMap::new(),
            shadow_dirty: [0, 0],
            shadow_sync: [0, 0],
            twin: BTreeMap::new(),
        }
    }

    /// Computes the causal `[direct_seq, compute_seq]` clock for a chunk on
    /// `lane` (0 = direct, 1 = compute), merging any cross-lane shadow-sync or
    /// depth-twin dependencies into the opposite lane's slot.
    fn merge_chunk_deps(
        &self,
        queue_id: Option<usize>,
        lane: usize,
        shadow_emitted: bool,
        reads_live_shadows: bool,
        twin_handles: &[u64],
    ) -> [u64; 2] {
        let mut c = queue_id.and_then(|q| self.queue.get(&q).copied()).unwrap_or([0, 0]);
        let other = 1 - lane;
        if shadow_emitted {
            c[other] = c[other].max(self.shadow_dirty[other]).max(self.shadow_sync[other]);
        } else if reads_live_shadows {
            c[other] = c[other].max(self.shadow_sync[other]);
        }
        for &h in twin_handles {
            if let Some(tc) = self.twin.get(&h) {
                c[other] = c[other].max(tc[other]);
            }
        }
        c
    }

    /// Records the assigned `seq` for a chunk on `lane` into the queue, shadow,
    /// and depth-twin clocks, pruning completed depth-twin entries if the map
    /// grows past its cap.
    fn record_chunk(
        &mut self,
        queue_id: Option<usize>,
        lane: usize,
        seq: u64,
        clock: &mut [u64; 2],
        shadow_dirtied: bool,
        shadow_emitted: bool,
        twin_handles: &[u64],
        paid_seq: u64,
    ) {
        clock[lane] = clock[lane].max(seq);
        if let Some(q) = queue_id {
            self.queue.insert(q, *clock);
        }
        if shadow_dirtied {
            self.shadow_dirty[lane] = self.shadow_dirty[lane].max(seq);
        }
        if shadow_emitted {
            self.shadow_sync[lane] = self.shadow_sync[lane].max(seq);
        }
        for &h in twin_handles {
            let entry = self.twin.entry(h).or_default();
            entry[lane] = entry[lane].max(seq);
        }
        if self.twin.len() > 512 {
            self.twin.retain(|_, tc| tc[0] > paid_seq || tc[1] > paid_seq);
        }
    }
}

struct State {
    /// The frame whose viewed textures were brought up to date.
    refreshed: u64,
    held: Held<SubmittedSegment>,
    /// Per-title-queue and cross-lane causal `[direct_seq, compute_seq]` clocks
    /// for dual-queue Metal async compute (`MACBOX_METAL_ASYNC_COMPUTE=1`).
    clocks: LaneClocks,
}

/// Jobs handed from `execute` / `pump` / `upload_viewed` / `signal` to the
/// dedicated Metal submit worker in strict FIFO submission order.
enum SubmitJob {
    Batch {
        seq: u64,
        words: Vec<u64>,
        keep_bytes: Vec<Vec<u128>>,
        owed: Owed,
        is_compute: bool,
        has_uploads: bool,
        wait_other_seq: u64,
    },
    Uploads {
        seq: u64,
        stream: super::Stream,
        staging: Vec<super::texture::Staging>,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
    },
    Present {
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Option<Arc<super::texture::MetalTexture>>,
        overlay: Option<Arc<super::texture::MetalTexture>>,
        wait_compute_seq: u64,
    },
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

/// Lock-free submission token tracking so deferred unmaps (`memory::unwrap_deferred`)
/// capture an exact FIFO ordering token without stalling on `flush_submits`.
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static FINISHED_SEQ: AtomicU64 = AtomicU64::new(0);
/// Highest submission token whose GPU work AND CPU `pay()` obligations
/// (`finish_downloads`, `texbacks`, `owed.writes`, `signals`) have completed.
static PAID_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_MAP: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

fn record_committed_token(seq: u64, serial: u64) {
    if seq == 0 {
        return;
    }
    COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner()).push_back((seq, serial));
    COMMITTED_SEQ.fetch_max(seq, Ordering::Release);
}

/// Advances [`FINISHED_SEQ`] for all committed submission tokens whose Metal
/// command buffer serial has completed on the GPU.
pub(crate) fn advance_finished_tokens() {
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    let mut advanced = 0u64;
    {
        let mut map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
        while map.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((seq, _)) = map.pop_front() {
                advanced = advanced.max(seq);
            }
        }
    }
    if advanced != 0 {
        FINISHED_SEQ.fetch_max(advanced, Ordering::Release);
    }
}

/// Monotonic token covering every GPU submission enqueued so far (zero locks/stalls).
pub(crate) fn pending_token() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

/// Whether all GPU work covered by `token` has completed on the GPU.
pub(crate) fn token_finished(token: u64) -> bool {
    if token == 0 || FINISHED_SEQ.load(Ordering::Acquire) >= token {
        return true;
    }
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire) >= token
}

/// Whether all GPU work AND CPU `pay()` obligations covered by `token` have completed.
pub(crate) fn token_paid(token: u64) -> bool {
    token == 0 || PAID_SEQ.load(Ordering::Acquire) >= token
}

/// Ensures any GPU-completed CPU `pay()` obligations up through `token` have
/// finished executing on the CPU before returning.
pub(crate) fn wait_paid(token: u64) {
    if token_paid(token) {
        return;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if !token_paid(token) {
        complete();
    }
}

/// Resolves `token` to the Metal command-buffer serial that must complete before
/// all work up to `token` is done, flushing the submit queue only if `token` has
/// not yet been committed. Returns `None` if already finished.
pub(crate) fn serial_for_token(token: u64) -> Option<u64> {
    if token_finished(token) {
        return None;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if token_finished(token) {
        return None;
    }
    let map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
    map.iter().find(|&&(seq, _)| seq >= token).map(|&(_, serial)| serial)
}

struct CompletionState {
    /// By serial, in order.
    owed: VecDeque<(u64, Owed)>,
    last: u64,
    /// True while a thread has popped entries from `owed` (or took the
    /// immediate-pay fast path) and is executing `pay()` / `fence::set` outside
    /// `COMPLETION`. Serializes FIFO completion so later fences and batches
    /// never overtake earlier CPU writes.
    paying: bool,
    paid_seq: u64,
}

static STATE: Mutex<State> =
    Mutex::new(State { refreshed: u64::MAX, held: Held::new(), clocks: LaneClocks::new() });
static SUBMIT: Mutex<VecDeque<SubmitJob>> = Mutex::new(VecDeque::new());
static SUBMIT_CV: Condvar = Condvar::new();
static PENDING_PRESENTS: Mutex<u64> = Mutex::new(0);
static PRESENT_CV: Condvar = Condvar::new();
static COMPLETION: Mutex<CompletionState> =
    Mutex::new(CompletionState { owed: VecDeque::new(), last: 0, paying: false, paid_seq: 0 });
/// Wakes the completion thread when something is owed, or work stays held.
static OWING: Condvar = Condvar::new();
/// Wakes threads waiting for an in-flight `pay()` to finish.
static PAID_CV: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

/// While work stays held, the completion thread tests it again this often: a
/// title's CPU store may let it go with no call of ours (titles wait for the GPU
/// by reading a fence's memory), as the D3D12 path's 2 ms timer does.
const HELD_POLL: Duration = Duration::from_millis(1);
const IDLE_POLL: Duration = Duration::from_millis(50);
static HOLDING: AtomicBool = AtomicBool::new(false);
static POLL_RUNS: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_state() -> Option<std::sync::MutexGuard<'static, State>> {
    match STATE.try_lock() {
        Ok(s) => Some(s),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// At a present of frame `frame` (called on `macbox metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
fn note_present_on_submit(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let t0 = stats_timing_on().then(std::time::Instant::now);
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    super::memory::reap(frame, last);
    if let Some(t0) = t0 {
        REAP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Enqueues a present onto the async Metal submit worker so `PresentX` never
/// stalls the title's render thread waiting for command-buffer encoding or
/// drawable acquisition; runs synchronously only when attaching or refitting
/// the window layer (`macdrv->on_main_thread`) and caps async presents at 1.
pub(crate) fn present(
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    overlay: Option<Arc<super::texture::MetalTexture>>,
) {
    crate::snap::poll_trigger(frame);
    crate::snap::tick_metal_deferred_free(frame);
    let Some(m) = super::metal() else {
        return;
    };
    // A plane no descriptor names that the drains left out and never uploaded
    // (`MACBOX_TEX_SKIP_UNNAMED`) is uploaded before it is shown (`forced=present`).
    let skipped = |t: &Option<Arc<super::texture::MetalTexture>>| t.as_ref().is_some_and(|t| t.skipped_unuploaded());
    if skipped(&texture) || skipped(&overlay) {
        let mut uploads = super::Stream::default();
        let mut staging = Vec::new();
        for t in [texture.as_ref(), overlay.as_ref()].into_iter().flatten() {
            if t.skipped_unuploaded() {
                staging.extend(t.refresh_now(crate::frame::current(), &mut uploads));
                if !t.skipped_unuploaded() {
                    crate::follow_mip::forced(crate::follow_mip::Forced::Present);
                }
            }
        }
        if !uploads.is_empty() {
            enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging });
        }
    }
    let wait_compute_seq = if async_compute_enabled() {
        state()
            .clocks
            .queue
            .iter()
            .filter(|&(&q, _)| !cfg!(test) && !crate::queue::is_compute(q as This))
            .map(|(_, c)| c[1])
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let needs_refit = !m.has_layer() || (frame.is_multiple_of(super::REFIT) && m.window_changed());
    if crate::snap::needs_sync() || needs_refit {
        flush_submits();
        note_present_on_submit(frame);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        let wait_compute = if wait_compute_seq > 0 {
            LANE_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).resolve(1, wait_compute_seq)
        } else {
            0
        };
        m.present_with_wait(frame, size, tex_h, ov_h, needs_refit, wait_compute);
        if crate::snap::needs_sync() {
            super::memory::wait_for_gpu();
            crate::snap::on_metal_present(frame, texture.as_ref());
        }
        return;
    }
    {
        static MAX_PENDING: OnceLock<u64> = OnceLock::new();
        let cap = *MAX_PENDING.get_or_init(|| {
            std::env::var("MACBOX_MAX_PENDING_PRESENTS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&n| (1..=3).contains(&n))
                .unwrap_or(2)
        });
        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        while *pending >= cap {
            pending = PRESENT_CV.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay, wait_compute_seq });
}

/// Diagnostic (`MACBOX_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MACBOX_METAL_SYNC"))
}

/// A memory value the title's waits read.
fn read(address: u64, bytes: u8) -> Option<u64> {
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

fn enqueue_submit(mut job: SubmitJob) -> u64 {
    workers();
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    let assigned = match &mut job {
        SubmitJob::Batch { seq, .. } | SubmitJob::Uploads { seq, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
            *seq
        }
        _ => 0,
    };
    q.push_back(job);
    SUBMIT_CV.notify_one();
    assigned
}

/// Waits until all queued submissions have been committed to the Metal command queue.
pub(crate) fn flush_submits() {
    if super::metal().is_none() {
        return;
    }
    workers();
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    {
        let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SubmitJob::Sync(pair.clone()));
        SUBMIT_CV.notify_one();
    }
    let (lock, cv) = &*pair;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// RAII guard that releases `COMPLETION.paying`, advances `PAID_SEQ`, and wakes
/// any waiters even if a panic unwinds while paying.
struct PayingGuard(u64);

impl Drop for PayingGuard {
    fn drop(&mut self) {
        let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
        if self.0 > c.paid_seq {
            c.paid_seq = self.0;
        }
        if c.owed.is_empty() {
            let fin = FINISHED_SEQ.load(Ordering::Acquire);
            if fin > c.paid_seq {
                c.paid_seq = fin;
            }
        }
        PAID_SEQ.fetch_max(c.paid_seq, Ordering::Release);
        c.paying = false;
        PAID_CV.notify_all();
    }
}

/// Pays what every finished serial owes outside any queue lock, serialized in
/// strict FIFO order; returns whether anything was finished.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    let (finished, max_seq) = {
        let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
        while c.paying {
            c = PAID_CV.wait(c).unwrap_or_else(|e| e.into_inner());
        }
        let done = m.completed();
        let mut out = Vec::new();
        let mut max_seq = 0u64;
        while c.owed.front().is_some_and(|(serial, _)| *serial <= done) {
            let entry = c.owed.pop_front().unwrap().1;
            max_seq = max_seq.max(entry.max_seq);
            out.push(entry);
        }
        if out.is_empty() {
            if c.owed.is_empty() {
                let fin = FINISHED_SEQ.load(Ordering::Acquire);
                if fin > c.paid_seq {
                    c.paid_seq = fin;
                    PAID_SEQ.fetch_max(c.paid_seq, Ordering::Release);
                }
            }
            return false;
        }
        c.paying = true;
        (out, max_seq)
    };
    let _paying = PayingGuard(max_seq);
    for owed in finished {
        pay(owed);
    }
    true
}

fn pay(owed: Owed) {
    let mut texbacks = Vec::new();
    for seg in &owed.segments {
        seg.finish_downloads();
        texbacks.extend_from_slice(&seg.texbacks);
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for (address, what, bytes) in owed.writes {
        what.write(address as *mut u8, bytes);
    }
    for (fence, value) in owed.signals {
        crate::fence::set(fence as This, value);
    }
    finish_pending(&owed.pending_ids);
}

/// Runs what may run, queueing ready batches to the async Metal submit worker:
/// the pieces it ran.
fn pump(s: &mut State) -> u32 {
    if super::metal().is_none() {
        return 0;
    }
    let State { held, clocks, .. } = s;
    let async_compute = async_compute_enabled();
    let clocks = std::cell::RefCell::new(clocks);
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk =
        |items: Vec<(SubmittedSegment, bool)>, word_count: usize, is_compute: bool, queue_id: Option<usize>| {
            let capacity = if word_count == 0 { 0 } else { word_count + items.len() - 1 };
            let mut batch_words: Vec<u64> = Vec::with_capacity(capacity);
            let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
            let mut o = Owed::default();
            let mut any_commands = false;
            let mut pending_barrier = false;
            let mut prev_wrote_buf = false;
            let mut chunk_shadow_emitted = false;
            let mut chunk_reads_live_shadows = false;
            let mut chunk_shadow_dirtied = false;
            let mut chunk_twin_handles: Vec<u64> = Vec::new();
            // Hold `BUILDING.read` across `move_epoch` / address resolution AND
            // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
            // `BUILDING.write` before sampling `pending_token`) is guaranteed to
            // capture a token >= this batch's `seq`.
            let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            let _wrap_cache = super::memory::WrapCacheGuard::enter();
            for (segment, need_barrier) in items {
                o.writes.extend_from_slice(&segment.after);
                let has_commands = !segment.stream.is_empty();
                if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                    batch_words.push(if prev_wrote_buf { JOIN_BARRIER } else { JOIN_BARRIER_NO_IND });
                    prev_wrote_buf = false;
                }
                if has_commands {
                    // Depth/stencil textures with compute-writable twins and dirty
                    // shadowed typed-buffer SRVs: bring them up to date once in
                    // GPU submission order (only when this segment actually reads
                    // formatted/typed buffers).
                    let mut prelude = super::Stream::default();
                    if segment.reads_typed_buffer && crate::descriptor::metal::has_live_shadow_typed() {
                        chunk_reads_live_shadows = true;
                        let dirty = crate::descriptor::metal::take_dirty_shadow_typed();
                        if !dirty.is_empty() {
                            let mut shadow_emitted = false;
                            let mut keep_shadows = Vec::with_capacity(dirty.len());
                            super::memory::collecting_into(&mut o.pins, || {
                                for tv in dirty {
                                    let Some(sh) = tv.shadow.as_ref() else { continue };
                                    let Some(pl) = super::memory::translate(sh.address, sh.src_bytes) else {
                                        continue;
                                    };
                                    if (pl.left as u64) < sh.src_bytes {
                                        continue;
                                    }
                                    prelude.shadow_sync(
                                        (pl.handle, pl.offset),
                                        sh.address,
                                        sh.src_bytes,
                                        sh.dst_buf,
                                        sh.dst_offset,
                                        sh.count,
                                        sh.widen_w,
                                    );
                                    keep_shadows.push(tv);
                                    shadow_emitted = true;
                                }
                            });
                            if shadow_emitted {
                                chunk_shadow_emitted = true;
                                prelude.barrier_scoped(super::Stream::BARRIER_NO_INDIRECT_BIT);
                                o.shadows.extend(keep_shadows);
                            }
                        }
                    }
                    for u in &segment.twin_uses {
                        let Some(newer) = u.depth.twin_newer() else { continue };
                        if async_compute && !chunk_twin_handles.contains(&u.depth.handle) {
                            chunk_twin_handles.push(u.depth.handle);
                        }
                        let was = newer.load(Ordering::Relaxed);
                        let (to_depth, after) =
                            crate::list::metal::twin_submitted(u.first, u.late, u.last, was);
                        newer.store(after, Ordering::Relaxed);
                        if crate::snap::trace_queue_twin_on() && crate::snap::is_traced_shadow(&u.depth) {
                            crate::snap::trace_queue_twin(format!(
                                "queue_twin h={:#x} {}x{}x{} first={} late={:?} last={:?} was={} to_depth={:?} after={}",
                                u.depth.handle,
                                u.depth.width,
                                u.depth.height,
                                u.depth.depth_or_layers,
                                u.first,
                                u.late,
                                u.last,
                                was,
                                to_depth,
                                after,
                            ));
                        }
                        if let Some(to_depth) = to_depth {
                            u.depth.record_twin_sync(to_depth, &mut prelude);
                        }
                    }
                    if !prelude.is_empty() {
                        batch_words.extend_from_slice(prelude.sealed());
                    }
                    // The title addresses it names, where they are mapped now;
                    // skip re-resolution when none of this segment's pinned wraps
                    // were unmapped since recording (and no clipped root view saw
                    // an adjacent wrap arrive).
                    let valid = {
                        let pins = segment.pins.lock().unwrap_or_else(|e| e.into_inner());
                        super::memory::segment_valid(&pins, segment.unmap_epoch, segment.grow_epoch)
                    };
                    let resolved = if valid {
                        None
                    } else {
                        let t0 = stats_timing_on().then(std::time::Instant::now);
                        let (res, resolved_pins) = super::memory::collecting(|| {
                            segment.stream.resolved(|va, len, root_view| {
                                if root_view { super::memory::resolve_root_view(va) } else { super::memory::resolve(va, len) }
                            })
                        });
                        if let Some(t0) = t0 {
                            RESOLVE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            RESOLVE_SEGS.fetch_add(1, Ordering::Relaxed);
                        }
                        o.pins.extend_from(resolved_pins);
                        res
                    };
                    segment.expand_rects();
                    if let Some((w, b)) = resolved {
                        segment.stream.append_for_frame(&w, &mut batch_words, || segment.cadence_frame);
                        keep_bytes.push(b);
                    } else {
                        segment.stream.append_for_frame(segment.stream.words(), &mut batch_words, || segment.cadence_frame);
                    }
                    if segment.shadow_dirty_all {
                        prev_wrote_buf = true;
                        chunk_shadow_dirtied = true;
                        crate::descriptor::metal::mark_shadows_dirty_all_except(&segment.shadows_synced_clean);
                    } else {
                        if segment.shadow_dirty_uav {
                            prev_wrote_buf = true;
                            chunk_shadow_dirtied = true;
                            crate::descriptor::metal::mark_shadows_dirty_uav_except(&segment.shadows_synced_clean);
                        }
                        if !segment.shadow_dirty_ranges.is_empty() {
                            prev_wrote_buf = true;
                            chunk_shadow_dirtied = true;
                            crate::descriptor::metal::mark_shadows_dirty_ranges_except(
                                &segment.shadow_dirty_ranges,
                                &segment.shadows_synced_clean,
                            );
                        }
                    }
                    any_commands = true;
                }
                o.segments.push(segment);
            }
            let mut cpu_ranges: Vec<(usize, usize)> = Vec::new();
            for &(at, _, bytes) in &o.writes {
                let start = at as usize;
                let end = start.saturating_add(bytes);
                if end > start {
                    cpu_ranges.push((start, end));
                }
            }
            for seg in &o.segments {
                seg.cpu_write_ranges(&mut cpu_ranges);
            }
            let lane = usize::from(is_compute);
            let mut c = if async_compute {
                clocks.borrow().merge_chunk_deps(
                    queue_id,
                    lane,
                    chunk_shadow_emitted,
                    chunk_reads_live_shadows,
                    &chunk_twin_handles,
                )
            } else {
                [0, 0]
            };
            let wait_other_seq = if async_compute { c[1 - lane] } else { 0 };
            let pid = if !o.writes.is_empty() || !cpu_ranges.is_empty() {
                let pid = record_pending(o.writes.clone(), cpu_ranges, Vec::new(), u64::MAX, c);
                o.pending_ids.push(pid);
                Some(pid)
            } else {
                None
            };
            let seq = enqueue_submit(SubmitJob::Batch {
                seq: 0,
                words: batch_words,
                keep_bytes,
                owed: o,
                is_compute,
                has_uploads: false,
                wait_other_seq,
            });
            if async_compute {
                clocks.borrow_mut().record_chunk(
                    queue_id,
                    lane,
                    seq,
                    &mut c,
                    chunk_shadow_dirtied,
                    chunk_shadow_emitted,
                    &chunk_twin_handles,
                    PAID_SEQ.load(Ordering::Acquire),
                );
            }
            if let Some(pid) = pid {
                set_pending_seq_and_clock(pid, seq, c);
            }
        };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `macbox metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(SubmittedSegment, bool)>, is_compute: bool, queue_id: Option<usize>| {
        const FIRST_MAX_SEGS: usize = 24;
        const FIRST_MAX_WORDS: usize = 28_000;
        const NEXT_MAX_SEGS: usize = 128;
        const NEXT_MAX_WORDS: usize = 160_000;
        let mut chunk: Vec<(SubmittedSegment, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.stream.words().len();
            let (max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            if w > 0 && non_empty > 0 && (non_empty >= max_segs || words + w > max_words) {
                submit_chunk(std::mem::take(&mut chunk), words, is_compute, queue_id);
                non_empty = 0;
                words = 0;
                first = false;
            }
            if w > 0 {
                non_empty += 1;
                words += w;
            }
            chunk.push((seg, barrier));
        }
        if !chunk.is_empty() {
            submit_chunk(chunk, words, is_compute, queue_id);
        }
    };
    let mut run = |queue_id: usize, segments: Vec<SubmittedSegment>| {
        // Order separate command-list segments when concatenated into one
        // Metal command buffer (a no-op unless the previous segment ended in
        // dirty compute work, needed under concurrent compute encoders).
        let is_compute = !cfg!(test) && crate::queue::is_compute(queue_id as This);
        submit_batch(segments.into_iter().map(|s| (s, true)).collect(), is_compute, Some(queue_id));
    };
    let mut run_joined = |queue_id: Option<usize>, segments: Vec<(SubmittedSegment, bool)>| {
        let is_compute = !cfg!(test) && queue_id.is_some_and(|id| crate::queue::is_compute(id as This));
        submit_batch(segments.into_iter().map(|(s, _)| (s, true)).collect(), is_compute, queue_id);
    };
    let leaves = |s: &SubmittedSegment, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.after.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64))?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(SubmittedSegment, bool)], _next: &SubmittedSegment| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(f, value)], 0, [0, 0]);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    let mut on_fence_wait = |q: usize, f: usize, value: u64| {
        if crate::fence::value(f as This) < value
            && let Some(src) = pending_fence_clock(f, value)
        {
            let mut c = clocks.borrow_mut();
            merge_clock(c.queue.entry(q).or_insert([0, 0]), src);
        }
    };
    let mut on_pending_value_wait = |q: usize, wait: &crate::hold::ValueWait| {
        if let Some(src) = pending_value_clock(wait) {
            let mut c = clocks.borrow_mut();
            merge_clock(c.queue.entry(q).or_insert([0, 0]), src);
        }
    };
    let mut signal_from = |q: usize, f: usize, value: u64| {
        let c = clocks.borrow().queue.get(&q).copied().unwrap_or([0, 0]);
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(f, value)], 0, c);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&SubmittedSegment]| false;
    let lane_sync = async_compute.then(|| LaneSync {
        on_fence_wait: &mut on_fence_wait,
        on_pending_value_wait: &mut on_pending_value_wait,
        signal_from: &mut signal_from,
    });
    let pumped = held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        joining: Some(crate::hold::Joining {
            leaves: &leaves,
            pending_leaves: Some(&pending_leaves_check),
            can_join: &can_join,
            run: &mut run_joined,
            lane_sync,
        }),
    });
    let holding = !held.is_empty();
    if holding != HOLDING.swap(holding, Ordering::Relaxed) && holding {
        OWING.notify_one();
    }
    pumped.pieces
}

/// Adds `o` to what `serial` owes (after what it owes already).
fn owe(owed: &mut VecDeque<(u64, Owed)>, serial: u64, o: Owed) {
    match owed.back_mut() {
        Some((s, last)) if *s == serial => {
            last.append(o);
        }
        _ => owed.push_back((serial, o)),
    }
}

/// `ExecuteCommandLists` on queue `queue`: the lists' segments, held in
/// order behind their waits, then what may run.
pub(crate) fn execute(queue: This, lists: &[This]) {
    workers();
    let timed = stats_timing_on();
    if timed {
        EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // Pay completed GPU work first so `finish_downloads` / `texback` writes
    // are visible to `sync_heaps` and `upload_viewed` on this same frame.
    let t0 = timed.then(std::time::Instant::now);
    complete();
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    super::pages::drain_bitmap();
    if let Some(t0) = t0 {
        COMPLETE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    let t1 = timed.then(std::time::Instant::now);
    crate::descriptor::sync_heaps();
    if let Some(t1) = t1 {
        SYNC_HEAPS_NS.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    upload_viewed();
    let mut s = state();
    let mut cadence_frame = None;
    for &list in lists {
        for mut segment in crate::list::metal::segments(list) {
            if segment.stream.has_dispatch_cadence() {
                segment.cadence_frame = *cadence_frame.get_or_insert_with(crate::frame::current);
            }
            let waits = segment.waits.clone();
            s.held.push(queue as usize, Item::Segment(segment, waits));
        }
    }
    pump(&mut s);
}

/// CPU time in [`upload_viewed`] (ns).
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static COMPLETE_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_HEAPS_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_FULL_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_CALLS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_NS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_SEGS: AtomicU64 = AtomicU64::new(0);
static REAP_NS: AtomicU64 = AtomicU64::new(0);
static EXEC_CALLS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_WAIT_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn stats_timing_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_STATS").is_some_and(|v| v != "0"))
}

/// Takes per-frame CPU phase timings (only meaningful when `MACBOX_METAL_STATS` is set).
pub(crate) fn take_phase_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let comp = COMPLETE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let sync = SYNC_HEAPS_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_full = UPLOAD_FULL_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_un = UPLOAD_UNTRIED_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_un_n = UPLOAD_UNTRIED_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let res = RESOLVE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let res_n = RESOLVE_SEGS.swap(0, Ordering::Relaxed) as f64 / f;
    let reap = REAP_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let exec_n = EXEC_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let sub_wait = SUBMIT_WAIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let held_poll = POLL_RUNS.swap(0, Ordering::Relaxed) as f64 / f;
    format!(
        "exec={exec_n:.1} comp={comp:.2}ms sync={sync:.2}ms up_full={up_full:.2}ms up_un={up_un:.2}ms({up_un_n:.1}) resolve={res:.2}ms({res_n:.1}segs) reap={reap:.2}ms sub_wait={sub_wait:.2}ms held_poll={held_poll:.1}"
    )
}

/// The phase counters as they stand (ns): the submit worker's idle time,
/// full uploads, heap syncs, reaps, resolves and completions.
pub(crate) fn phase_sums() -> [u64; 6] {
    [&SUBMIT_WAIT_NS, &UPLOAD_FULL_NS, &SYNC_HEAPS_NS, &REAP_NS, &RESOLVE_NS, &COMPLETE_NS]
        .map(|c| c.load(Ordering::Relaxed))
}

/// The CPU time spent bringing viewed textures up to date since the last call.
pub(crate) fn take_upload_ns() -> u64 {
    UPLOAD_NS.swap(0, Ordering::Relaxed)
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame.
/// Serializes `upload_viewed` so a concurrent `execute` thread waits until
/// the frame's `SubmitJob::Uploads` is enqueued before submitting its batch.
static UPLOAD_LOCK: Mutex<()> = Mutex::new(());

fn upload_viewed() {
    let _guard = UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    let full = {
        let mut s = state();
        if s.refreshed == frame {
            false
        } else {
            s.refreshed = frame;
            true
        }
    };
    if !full && !super::texture::has_untried() && !crate::descriptor::metal::has_late() {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uploads = super::Stream::default();
    let (staging, _building) = drain_uploads_into(full, frame, &mut uploads);
    let elapsed = started.elapsed().as_nanos() as u64;
    UPLOAD_NS.fetch_add(elapsed, Ordering::Relaxed);
    if stats_timing_on() {
        if full {
            UPLOAD_FULL_NS.fetch_add(elapsed, Ordering::Relaxed);
        } else {
            UPLOAD_UNTRIED_NS.fetch_add(elapsed, Ordering::Relaxed);
            UPLOAD_UNTRIED_CALLS.fetch_add(1, Ordering::Relaxed);
        }
    }
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging });
}

/// The drain's uploads and late descriptor entries for frame `frame` (`full`:
/// the frame's first, `refresh_viewed_prepared`; else `refresh_untried_prepared`)
/// recorded into `uploads`, returning the staging guards and the `BUILDING.read()`
/// guard held through `enqueue_submit`.
///
/// With `MACBOX_TEX_SKIP_UNNAMED=1` (one relaxed load without it), late entries
/// are taken BEFORE the upload passes, a second `refresh_untried_prepared` runs
/// outside `BUILDING.read()` to upload textures named during the first pass, and
/// `take_late_skipping` holds back any slot whose last entry still views a
/// skipped, never-uploaded texture.
fn drain_uploads_into(
    full: bool,
    frame: u64,
    uploads: &mut super::Stream,
) -> (Vec<super::texture::Staging>, std::sync::RwLockReadGuard<'static, ()>) {
    // Snapshot `LATE` *before* draining `UNTRIED` / `VIEWED`: writers always
    // push `UNTRIED` before `LATE`, so taking `LATE` first guarantees no
    // descriptor written mid-detile is ever published to the live GPU heap
    // before its texture upload is emitted in the same stream.
    let skip_on = crate::follow_mip::skip_on();
    let late = crate::descriptor::metal::take_late_entries();
    let mut prepared = if full {
        super::texture::refresh_viewed_prepared(frame)
    } else {
        super::texture::refresh_untried_prepared(frame)
    };
    if skip_on {
        prepared.extend(super::texture::refresh_untried_prepared(frame));
    }
    // Hold `BUILDING.read` only AFTER Phase 2 detiling (never across `refresh_*`,
    // which runs on the global Rayon pool alongside `descriptor::metal` workers
    // taking `BUILDING.read` and would deadlock against a waiting `BUILDING.write`
    // on writer-preferring RwLocks). Validate zero-copy title-wrap pins under this
    // single `BUILDING.read` guard before emitting commands and calling
    // `enqueue_submit`; on the rare concurrent-unmap race, drop `BUILDING.read`,
    // re-upload only the affected zero-copy textures via staging, and re-acquire.
    let mut staging;
    let building = {
        let guard = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        if prepared.zc_pins_valid() {
            staging = prepared.emit_all(uploads);
            guard
        } else {
            drop(guard);
            prepared.fallback_zero_copy_to_staged();
            let guard = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
            staging = prepared.emit_all(uploads);
            guard
        }
    };
    if skip_on {
        staging.extend(crate::descriptor::metal::take_late_skipping(late, uploads));
    } else {
        staging.extend(crate::descriptor::metal::publish_late_entries(late, uploads));
    }
    (staging, building)
}

#[cfg(test)]
pub(crate) fn drain_uploads(full: bool, frame: u64, uploads: &mut super::Stream) -> Vec<super::texture::Staging> {
    drain_uploads_into(full, frame, uploads).0
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    let mut s = state();
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s);
    } else {
        let c = if async_compute_enabled() {
            s.clocks.queue.get(&(queue as usize)).copied().unwrap_or([0, 0])
        } else {
            [0, 0]
        };
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(fence as usize, value)], 0, c);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s);
}

/// Runs what may run now (PresentX, a fence's CPU Signal).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s);
}

/// [`run_ready`]'s pump unless another thread is at it (a title polling a fence).
pub(crate) fn run_ready_if_free() {
    if let Some(mut s) = try_state() {
        pump(&mut s);
    }
}

/// Tests: `segment` held on `queue` behind its waits, then a pump.
#[cfg(test)]
pub(crate) fn hold(queue: usize, segment: Arc<crate::list::metal::Segment>) {
    workers();
    let mut s = state();
    let waits = segment.waits.clone();
    s.held.push(queue, Item::Segment(SubmittedSegment::new(segment), waits));
    pump(&mut s);
}

/// Tests: whether `queue` holds work.
#[cfg(test)]
pub(crate) fn holds(queue: usize) -> bool {
    state().held.holds_work(queue)
}

fn log_submit_failure(words: &[u64], is_compute: bool, uploads: bool, fail: super::SubmitFail) {
    if STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let bad = fail.bad as usize;
    let hdr = words.get(bad).copied().unwrap_or(0);
    let o0 = words.get(bad + 1).copied().unwrap_or(0);
    let o1 = words.get(bad + 2).copied().unwrap_or(0);
    let o2 = words.get(bad + 3).copied().unwrap_or(0);
    let mut entries: Vec<(usize, u64, u64, u64)> = Vec::new();
    let mut at = 0usize;
    while at < words.len() {
        let h = words[at];
        let k = h & 0xffff;
        let l = ((h >> 16) & 0xffff) as usize;
        if l == 0 || at + l > words.len() {
            break;
        }
        let arg0 = if l > 1 { words[at + 1] } else { 0 };
        entries.push((at, k, l as u64, arg0));
        at += l;
    }
    let fmt_slice = |slice: &[(usize, u64, u64, u64)]| -> String {
        let mut s = String::new();
        for (i, &(pos, k, l, a0)) in slice.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            use std::fmt::Write;
            let _ = write!(s, "{pos}:{k}/{l}({a0:#x})");
        }
        s
    };
    let head = fmt_slice(&entries[..entries.len().min(12)]);
    let around = if bad > 0 || at < words.len() {
        let target = if bad > 0 { bad } else { at };
        let idx = entries.partition_point(|&(pos, _, _, _)| pos < target);
        let lo = idx.saturating_sub(3);
        let hi = (idx + 5).min(entries.len());
        fmt_slice(&entries[lo..hi])
    } else {
        String::new()
    };
    tracing::error!(
        uploads,
        is_compute,
        status = format_args!("{:#x}", fail.status as u32),
        tag = format_args!("{:#x}", fail.tag),
        word = fail.bad,
        total_words = words.len(),
        hdr = format_args!("{hdr:#x}"),
        kind = hdr & 0xffff,
        len = (hdr >> 16) & 0xffff,
        o0 = format_args!("{o0:#x}"),
        o1 = format_args!("{o1:#x}"),
        o2 = format_args!("{o2:#x}"),
        cmds = entries.len(),
        walk_end = at,
        head = %head,
        around = %around,
        "metal: a recorded stream did not decode"
    );
}

// These implicit boundaries order compute and indirect argument work.
// Actual resource transitions carry their own render synchronization.
const JOIN_BARRIER: u64 = super::Stream::BARRIER_WORD | super::Stream::BARRIER_NO_RENDER_BIT;
const JOIN_BARRIER_NO_IND: u64 = JOIN_BARRIER | super::Stream::BARRIER_NO_INDIRECT_BIT;
const MAX_MERGED_WORDS: usize = 256_000;
const SUBMIT_GAP_WAIT: Duration = Duration::from_micros(1_200);
const SUBMIT_WAIT_CAP: Duration = Duration::from_millis(3);

fn coalesce_wait(front: Option<&SubmitJob>, serials: (u64, u64), sync: bool, remaining: Duration) -> Option<Duration> {
    let (completed, submitted) = serials;
    // A control job at the front cuts the wait immediately. Never look
    // around Present/Signal/Sync or stall an otherwise idle GPU.
    if front.is_some() || sync || completed >= submitted || remaining.is_zero() {
        None
    } else {
        Some(remaining.min(SUBMIT_GAP_WAIT))
    }
}

static SUBMIT_STAGE: AtomicUsize = AtomicUsize::new(0);
static PAY_STAGE: AtomicUsize = AtomicUsize::new(0);

fn observer_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

#[derive(Default)]
struct StallWindow {
    ticks: u32,
}

impl StallWindow {
    fn sample(&mut self, frame: u64, changed: bool) -> (bool, bool) {
        if changed {
            let resumed = frame >= 300 && self.ticks >= 4;
            self.ticks = 0;
            return (false, resumed);
        }
        self.ticks = self.ticks.saturating_add(1);
        (frame >= 300 && matches!(self.ticks, 4 | 8 | 12), false)
    }
}

fn try_observe<T, R>(mutex: &Mutex<T>, inspect: impl FnOnce(&T) -> R) -> Option<R> {
    mutex.try_lock().ok().map(|value| inspect(&value))
}

// The observer does not wait for queue locks or issue GPU work. Its
// independent measurements are approximate; None means unavailable.
fn observe_queues() {
    let mut frame = crate::frame::current();
    let mut window = StallWindow::default();
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let now = crate::frame::current();
        let (snapshot, resumed) = window.sample(frame, now != frame);
        if resumed {
            eprintln!("macbox queue observer frame advanced previous={frame} current={now}");
        }
        frame = now;
        if !snapshot {
            continue;
        }
        let queued = try_observe(&SUBMIT, VecDeque::len);
        let pending = try_observe(&PENDING_PRESENTS, |n| *n);
        let owed = try_observe(&COMPLETION, |c| (c.owed.len(), c.last, c.paying));
        let state_busy = try_observe(&STATE, |_| ()).is_none();
        let uploads_busy = try_observe(&UPLOAD_LOCK, |_| ()).is_none();
        let submit = ["idle", "batch", "uploads", "signal", "present", "sync"][SUBMIT_STAGE.load(Ordering::Relaxed)];
        let completion = ["idle", "gpu_wait", "retire", "pump"][PAY_STAGE.load(Ordering::Relaxed)];
        eprintln!(
            "macbox queue observer frame unchanged frame={frame} ticks={} submit={submit} completion={completion} jobs={queued:?} presents={pending:?} owed={owed:?} state_busy={state_busy} upload_busy={uploads_busy} holding={} enqueued={} committed={} finished={} paid={} pending_cpu={}",
            window.ticks, HOLDING.load(Ordering::Relaxed), ENQUEUED_SEQ.load(Ordering::Relaxed),
            COMMITTED_SEQ.load(Ordering::Relaxed), FINISHED_SEQ.load(Ordering::Relaxed),
            PAID_SEQ.load(Ordering::Relaxed), PENDING_CPU_WRITE_ENTRIES.load(Ordering::Relaxed),
        );
    }
}

#[test]
fn observer_is_opt_in() {
    for value in [None, Some("0"), Some("true"), Some(""), Some("01")] {
        assert!(!observer_enabled(value));
    }
    assert!(observer_enabled(Some("1")));
}

#[test]
fn observer_snapshots_are_bounded_and_reset_on_progress() {
    let mut window = StallWindow::default();
    for _ in 0..20 {
        assert_eq!(window.sample(299, false), (false, false));
    }
    assert_eq!(window.sample(299, true), (false, false));
    assert_eq!((1..=100).filter(|_| window.sample(300, false).0).collect::<Vec<_>>(), [4, 8, 12]);
    assert_eq!(window.sample(300, true), (false, true));
    for _ in 0..3 {
        assert_eq!(window.sample(301, false), (false, false));
    }
    assert_eq!(window.sample(301, true), (false, false));
    for _ in 0..3 {
        assert_eq!(window.sample(302, false), (false, false));
    }
    assert_eq!(window.sample(302, false), (true, false));
}

#[test]
fn observer_does_not_wait_for_a_locked_snapshot() {
    let mutex = Mutex::new(7);
    let held = mutex.lock().unwrap();
    assert_eq!(try_observe(&mutex, |n| *n), None);
    drop(held);
    assert_eq!(try_observe(&mutex, |n| *n), Some(7));
}

/// Starts, once, the dedicated Metal submit worker and completion worker.
fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let observe = observer_enabled(std::env::var("MACBOX_QUEUE_OBSERVER").ok().as_deref());
        let observe = observe && match std::thread::Builder::new().name("macbox queue observer".into()).spawn(observe_queues) {
            Ok(_) => true,
            Err(err) => {
                eprintln!("macbox queue observer unavailable: {err}");
                false
            }
        };
        let _ = std::thread::Builder::new().name("macbox metal submit".into()).spawn(move || {
            let Some(m) = super::metal() else { return };
            let mut last_submitted = 0;
            loop {
                if observe {
                    SUBMIT_STAGE.store(0, Ordering::Relaxed);
                }
                let job = {
                    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    if q.is_empty() {
                        let tw = stats_timing_on().then(std::time::Instant::now);
                        while q.is_empty() {
                            q = SUBMIT_CV.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        if let Some(tw) = tw {
                            SUBMIT_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                    let first = q.pop_front().unwrap();
                    let deadline = Instant::now() + SUBMIT_WAIT_CAP;
                    let synchronous = sync();
                    // Uploads may precede their graphics batch, but avoid an
                    // unconditional wait when the GPU is ready for work.
                    if matches!(first, SubmitJob::Uploads { .. }) && q.is_empty()
                        && let Some(wait) = coalesce_wait(q.front(), (m.completed(), last_submitted), synchronous, SUBMIT_WAIT_CAP)
                    {
                        q = SUBMIT_CV.wait_timeout(q, wait).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    let mut job = match first {
                        SubmitJob::Uploads { seq: up_seq, stream, staging }
                            if matches!(q.front(), Some(SubmitJob::Batch { words, is_compute: false, .. })
                                if !words.is_empty() && stream.words().len().saturating_add(words.len()) <= MAX_MERGED_WORDS) =>
                        {
                            let Some(SubmitJob::Batch {
                                seq: b_seq,
                                words,
                                mut keep_bytes,
                                mut owed,
                                wait_other_seq,
                                ..
                            }) = q.pop_front()
                            else {
                                unreachable!()
                            };
                            // The upload blit closes and signals its own fence;
                            // the following compute or render encoder already waits on it.
                            let (combined, bytes) = stream.into_prefixed_batch(words);
                            if !bytes.is_empty() {
                                keep_bytes.push(bytes);
                            }
                            owed.staging.extend(staging);
                            SubmitJob::Batch {
                                seq: up_seq.max(b_seq),
                                words: combined,
                                keep_bytes,
                                owed,
                                is_compute: false,
                                has_uploads: true,
                                wait_other_seq,
                            }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch {
                        ref mut seq,
                        ref mut words,
                        ref mut keep_bytes,
                        ref mut owed,
                        is_compute,
                        ref mut has_uploads,
                        ref mut wait_other_seq,
                    } = job
                        && !words.is_empty()
                    {
                        while words.len() < MAX_MERGED_WORDS {
                            if q.is_empty() {
                                let remaining = deadline.saturating_duration_since(Instant::now());
                                let Some(wait) = coalesce_wait(q.front(), (m.completed(), last_submitted), synchronous, remaining) else {
                                    break;
                                };
                                q = SUBMIT_CV.wait_timeout(q, wait).unwrap_or_else(|e| e.into_inner()).0;
                                if q.is_empty() {
                                    break;
                                }
                            }
                            match q.front() {
                                Some(SubmitJob::Batch { words: next, is_compute: next_c, .. })
                                    if *next_c == is_compute && !next.is_empty()
                                        && words.len().saturating_add(next.len()).saturating_add(1) <= MAX_MERGED_WORDS =>
                                {
                                    let Some(SubmitJob::Batch {
                                        seq: next_seq,
                                        words: next_words,
                                        keep_bytes: next_keep,
                                        owed: next_owed,
                                        has_uploads: next_uploads,
                                        wait_other_seq: next_wait,
                                        ..
                                    }) = q.pop_front()
                                    else {
                                        unreachable!()
                                    };
                                    *seq = (*seq).max(next_seq);
                                    *has_uploads |= next_uploads;
                                    *wait_other_seq = (*wait_other_seq).max(next_wait);
                                    words.push(JOIN_BARRIER);
                                    words.extend_from_slice(&next_words);
                                    keep_bytes.extend(next_keep);
                                    owed.append(next_owed);
                                }
                                // Uploads run on the graphics queue, not an independent
                                // compute queue. Appending a blit keeps its ordering fence.
                                Some(SubmitJob::Uploads { stream, .. })
                                    if !is_compute && words.len().saturating_add(stream.words().len()) <= MAX_MERGED_WORDS =>
                                {
                                    let Some(SubmitJob::Uploads { seq: up_seq, mut stream, staging }) = q.pop_front() else {
                                        unreachable!()
                                    };
                                    *seq = (*seq).max(up_seq);
                                    *has_uploads = true;
                                    words.extend_from_slice(stream.sealed());
                                    owed.staging.extend(staging);
                                }
                                _ => break,
                            }
                        }
                    }
                    job
                };
                if observe {
                    SUBMIT_STAGE.store(match &job {
                        SubmitJob::Batch { .. } => 1,
                        SubmitJob::Uploads { .. } => 2,
                        SubmitJob::Signal { .. } => 3,
                        SubmitJob::Present { .. } => 4,
                        SubmitJob::Sync(_) => 5,
                    }, Ordering::Relaxed);
                }
                match job {
                    SubmitJob::Batch { seq, words, keep_bytes, mut owed, is_compute, has_uploads, wait_other_seq } => {
                        owed.max_seq = owed.max_seq.max(seq);
                        let lane = usize::from(is_compute);
                        if words.is_empty() {
                            LANE_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).record_empty(lane, seq);
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let p = if can_pay_immediately(&c.owed, c.paying, m.completed(), last) {
                                    c.paying = true;
                                    Some(owed)
                                } else {
                                    owe(&mut c.owed, last, owed);
                                    OWING.notify_one();
                                    None
                                };
                                (p, last)
                            };
                            record_committed_token(seq, last);
                            if let Some(owed) = pay_now {
                                {
                                    let _paying = PayingGuard(seq);
                                    pay(owed);
                                }
                                let mut s = state();
                                pump(&mut s);
                            }
                            continue;
                        }
                        let wait_other = if async_compute_enabled() && wait_other_seq > 0 {
                            LANE_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).resolve(1 - lane, wait_other_seq)
                        } else {
                            0
                        };
                        let flags = u64::from(is_compute) | if has_uploads { 2 } else { 0 };
                        let trace = super::frame_trace::counters().map(|counts| (counts, std::time::Instant::now()));
                        let res = m.submit_words_with_wait_detailed(&words, flags, wait_other);
                        if let Some((counts, started)) = trace {
                            counts.submit(started.elapsed());
                        }
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                last_submitted = last_submitted.max(serial);
                                {
                                    let mut ls = LANE_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
                                    ls.record(lane, seq, serial);
                                    ls.prune(m.completed());
                                }
                                if sync() {
                                    m.wait(serial, Duration::from_secs(2));
                                }
                                Some(serial)
                            }
                            Err(fail) => {
                                log_submit_failure(&words, is_compute, false, fail);
                                None
                            }
                        };
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            let s = match serial {
                                Some(s) => {
                                    c.last = c.last.max(s);
                                    s
                                }
                                None => c.last,
                            };
                            owed.serial = s;
                            owe(&mut c.owed, s, owed);
                            OWING.notify_one();
                            s
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging } => {
                        let res = m.submit_opts_detailed(&mut stream, 2);
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Ok(serial) => {
                                    last_submitted = last_submitted.max(serial);
                                    LANE_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).record(0, seq, serial);
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { max_seq: seq, staging, ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                Err(fail) => {
                                    log_submit_failure(stream.sealed(), false, true, fail);
                                    let last = c.last;
                                    owe(&mut c.owed, last, Owed { max_seq: seq, ..Default::default() });
                                    OWING.notify_one();
                                    last
                                }
                            }
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Signal { fence, value, pending_id } => {
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            if can_pay_immediately(&c.owed, c.paying, m.completed(), c.last) {
                                c.paying = true;
                                true
                            } else {
                                let last = c.last;
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        ..Default::default()
                                    },
                                );
                                OWING.notify_one();
                                false
                            }
                        };
                        if immediate {
                            let _paying = PayingGuard(0);
                            crate::fence::set(fence as This, value);
                            finish_pending(&[pending_id]);
                        }
                    }
                    SubmitJob::Present { frame, size, texture, overlay, wait_compute_seq } => {
                        note_present_on_submit(frame);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        let wait_compute = if async_compute_enabled() && wait_compute_seq > 0 {
                            LANE_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).resolve(1, wait_compute_seq)
                        } else {
                            0
                        };
                        m.present_with_wait(frame, size, tex_h, ov_h, false, wait_compute);
                        drop(texture);
                        drop(overlay);
                        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        *pending = pending.saturating_sub(1);
                        PRESENT_CV.notify_all();
                    }
                    SubmitJob::Sync(pair) => {
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("macbox metal completion".into()).spawn(move || {
            let Some(m) = super::metal() else { return };
            loop {
                if observe {
                    PAY_STAGE.store(0, Ordering::Relaxed);
                }
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.owed.is_empty() {
                        let poll = if HOLDING.load(Ordering::Relaxed) { HELD_POLL } else { IDLE_POLL };
                        c = OWING.wait_timeout(c, poll).unwrap_or_else(|e| e.into_inner()).0;
                        if c.owed.is_empty() && HOLDING.load(Ordering::Relaxed) {
                            drop(c);
                            // Held work whose waits a title store may meet.
                            if let Some(mut s) = try_state() {
                                POLL_RUNS.fetch_add(u64::from(pump(&mut s)), Ordering::Relaxed);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    c.owed.front().map_or(0, |(serial, _)| *serial)
                };
                if observe {
                    PAY_STAGE.store(1, Ordering::Relaxed);
                }
                m.wait(next, Duration::from_millis(100));
                if observe {
                    PAY_STAGE.store(2, Ordering::Relaxed);
                }
                if complete() {
                    if observe {
                        PAY_STAGE.store(3, Ordering::Relaxed);
                    }
                    let mut s = state();
                    pump(&mut s);
                }
            }
        });
    });
}

/// Carries a segment boundary's `need_barrier` across empty segments so a
/// barrier requested on an empty segment still fires before the next non-empty
/// segment in the same batch.
fn step_barrier(any_commands: bool, pending_barrier: &mut bool, need_barrier: bool, has_commands: bool) -> bool {
    if need_barrier {
        *pending_barrier = true;
    }
    if !has_commands {
        return false;
    }
    let emit = any_commands && *pending_barrier;
    *pending_barrier = false;
    emit
}

/// Empty batches and fence signals may pay immediately only once the GPU has
/// reached `last`, no earlier serial's writes/signals remain queued in `owed`,
/// and no thread is currently executing `pay()` for an earlier entry.
fn can_pay_immediately(owed: &VecDeque<(u64, Owed)>, paying: bool, completed: u64, last: u64) -> bool {
    !paying && owed.is_empty() && completed >= last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_segment_carries_barrier_to_next_non_empty_segment() {
        let mut any_commands = false;
        let mut pending = false;

        // First non-empty segment: no prior commands -> no barrier emitted.
        assert!(!step_barrier(any_commands, &mut pending, true, true));
        any_commands = true;
        assert!(!pending);

        // Empty segment requests a barrier: nothing emitted yet, carried forward.
        assert!(!step_barrier(any_commands, &mut pending, true, false));
        assert!(pending);

        // Second empty segment without its own barrier keeps pending set.
        assert!(!step_barrier(any_commands, &mut pending, false, false));
        assert!(pending);

        // Next non-empty segment (even with need_barrier=false) emits the carried barrier.
        assert!(step_barrier(any_commands, &mut pending, false, true));
        assert!(!pending);

        // Following non-empty segment without a barrier emits none.
        assert!(!step_barrier(any_commands, &mut pending, false, true));
    }

    #[test]
    fn merged_batches_retain_shadow_views_until_completion() {
        let view = crate::descriptor::metal::test_live_shadow(0x10000, 0);
        crate::descriptor::metal::test_remove_live_shadow(&view);
        let weak = Arc::downgrade(&view);
        let mut batch = Owed::default();
        batch.append(Owed { shadows: vec![view], ..Default::default() });
        assert!(weak.upgrade().is_some());
        drop(batch);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn implicit_joins_skip_render_but_keep_compute_and_indirect_ordering() {
        assert_eq!(JOIN_BARRIER & 0xffff_ffff, super::super::Stream::BARRIER_WORD);
        assert_eq!(JOIN_BARRIER >> 32, super::super::Stream::BARRIER_NO_RENDER_BIT >> 32);
    }

    #[test]
    fn busy_gpu_coalescing_does_not_wait_for_control_jobs_or_idle_gpu() {
        let control = [
            SubmitJob::Present { frame: 1, size: None, texture: None, overlay: None, wait_compute_seq: 0 },
            SubmitJob::Signal { fence: 0, value: 1, pending_id: 0 },
            SubmitJob::Sync(Arc::new((Mutex::new(false), Condvar::new()))),
        ];
        for job in &control {
            assert_eq!(coalesce_wait(Some(job), (4, 5), false, SUBMIT_WAIT_CAP), None);
        }
        assert_eq!(coalesce_wait(None, (5, 5), false, SUBMIT_WAIT_CAP), None);
        assert_eq!(coalesce_wait(None, (4, 5), true, SUBMIT_WAIT_CAP), None);
        assert_eq!(coalesce_wait(None, (4, 5), false, Duration::ZERO), None);
        assert_eq!(coalesce_wait(None, (4, 5), false, SUBMIT_WAIT_CAP), Some(SUBMIT_GAP_WAIT));
        let remaining = Duration::from_micros(500);
        assert_eq!(coalesce_wait(None, (4, 5), false, remaining), Some(remaining));
    }

    #[test]
    fn fifo_completion_waits_while_earlier_owed_entries_remain_unpaid() {
        let mut owed = VecDeque::new();
        assert!(can_pay_immediately(&owed, false, 5, 5));
        assert!(!can_pay_immediately(&owed, false, 4, 5));

        // While another thread is mid-way through `pay()`, a signal or empty
        // batch must NOT jump ahead of the in-flight CPU writes.
        assert!(!can_pay_immediately(&owed, true, 5, 5));
        assert!(!can_pay_immediately(&owed, true, 99, 5));

        // Even once GPU completed >= last, queued unpaid writes/signals must go first.
        owe(&mut owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(!can_pay_immediately(&owed, false, 5, 5));
        assert!(!can_pay_immediately(&owed, false, 99, 5));

        owed.pop_front();
        assert!(can_pay_immediately(&owed, false, 5, 5));
    }

    #[test]
    fn owed_append_keeps_max_seq() {
        let mut a = Owed { max_seq: 4, writes: vec![(0x1000, Written::Value(1), 4)], ..Default::default() };
        let b = Owed { max_seq: 9, signals: vec![(1, 2)], pending_ids: vec![7], ..Default::default() };
        a.append(b);
        assert_eq!(a.max_seq, 9);
        assert_eq!(a.writes.len(), 1);
        assert_eq!(a.signals, vec![(1, 2)]);
        assert_eq!(a.pending_ids, vec![7]);
    }

    #[test]
    fn pending_cpu_write_token_matches_overlapping_ranges_only() {
        let pid_a = record_pending(vec![(0x10004, Written::Value(0x200c), 4)], vec![(0x10004, 0x10008)], Vec::new(), 41, [0, 0]);
        let pid_b = record_pending(Vec::new(), vec![(0x30000, 0x31000)], Vec::new(), 42, [0, 0]);
        assert_eq!(pending_cpu_write_token(&[(0x20000, 0x21000)]), None);
        assert_eq!(pending_cpu_write_token(&[(0x10000, 0x20000)]), Some(41));
        assert_eq!(pending_cpu_write_token(&[(0x10000, 0x20000), (0x30800, 0x30900)]), Some(42));
        finish_pending(&[pid_a, pid_b]);
        assert_eq!(pending_cpu_write_token(&[(0x10000, 0x40000)]), None);
    }

    #[test]
    fn remap_cannot_redirect_a_queued_write32_to_the_next_heap_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if super::super::metal().is_none() || !crate::watch::wine_darwin() {
            println!("SKIPPED remap_cannot_redirect_a_queued_write32_to_the_next_heap_page: requires macOS Metal");
            return;
        }
        const PAGE: usize = 64 << 10;
        const POINTER: u64 = 0x1234_5678_9abc_def0;
        const MARKER: u32 = 0x200c;
        let heap = crate::alias::MetalPhysicalHeap::new(2 * PAGE).unwrap();
        // SAFETY: private test reservation. Both physical pages outlive the view.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: the destination is committed and the offsets lie inside the test heap.
        unsafe {
            assert!(heap.alias_view(base, 0, PAGE));
            ((heap.cpu_address() + PAGE) as *mut u64).write(POINTER);
        }
        let (handle, offset, gpu) = heap.slice(0);
        super::super::memory::wrap_slice(base, PAGE, handle, offset, gpu);

        // Pause submission, then enqueue just a bottom-of-pipe write. It never
        // translates the destination, so the wrap's GPU touch bit stays clear.
        let pause = Arc::new((Mutex::new(false), Condvar::new()));
        let guard = pause.0.lock().unwrap();
        enqueue_submit(SubmitJob::Sync(pause.clone()));
        let mut segment = crate::list::metal::Segment::default();
        segment.after.push((base as u64 + 4, Written::Value(u64::from(MARKER)), 4));
        hold(base, Arc::new(segment));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                super::super::memory::unwrap_deferred_batch(&[(base, PAGE)]);
                // SAFETY: replace the test view with its second physical page.
                assert!(unsafe { heap.alias_view(base, PAGE, PAGE) });
                tx.send(()).unwrap();
            });
            // Give a premature remap a chance to finish before the write runs.
            let _ = rx.recv_timeout(Duration::from_millis(100));
            drop(guard);
        });
        flush_submits();
        super::super::memory::wait_for_gpu();
        // SAFETY: the queue has drained and both heap pages are still live.
        let (old, new) = unsafe {
            let old = ((heap.cpu_address() + 4) as *const u32).read();
            let new = (base as *const u64).read();
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            (old, new)
        };
        assert_eq!(new, POINTER, "a late write32 changed the replacement page");
        assert_eq!(old, MARKER, "the original page must receive the write");
    }

    #[test]
    fn fence_signal_waits_while_an_earlier_pay_is_in_flight() {
        if super::super::metal().is_none() || !crate::watch::wine_darwin() {
            println!("SKIPPED fence_signal_waits_while_an_earlier_pay_is_in_flight: requires macOS Metal");
            return;
        }
        let mut fence_ptr = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence_ptr),
            crate::object::S_OK
        );
        // Drain any prior work so `m.completed() >= c.last` and `c.owed.is_empty()`.
        flush_submits();
        super::super::memory::wait_for_gpu();
        {
            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
            while c.paying {
                c = PAID_CV.wait(c).unwrap_or_else(|e| e.into_inner());
            }
            c.paying = true;
        }
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(fence_ptr as usize, 77)], 0, [0, 0]);
        enqueue_submit(SubmitJob::Signal { fence: fence_ptr as usize, value: 77, pending_id });
        // Let the submit worker process the Signal job while `paying` is true.
        flush_submits();
        assert_eq!(
            crate::fence::value(fence_ptr),
            0,
            "a fence Signal must not jump ahead of an in-flight pay()"
        );
        // Release `paying` and let completion drain the queued Signal.
        {
            let _guard = PayingGuard(0);
        }
        complete();
        assert_eq!(crate::fence::value(fence_ptr), 77, "queued Signal must fire once pay() finishes");
        // SAFETY: test-created COM fence released after use.
        unsafe {
            let vtbl = *(fence_ptr as *const *const *const ());
            let release: extern "system" fn(This) -> u32 = std::mem::transmute(*vtbl.add(2));
            release(fence_ptr);
        }
    }

    #[test]
    fn upload_viewed_does_not_deadlock_against_building_writer_and_rayon_readers() {
        use rayon::prelude::*;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = stop.clone();
        let stop_r = stop.clone();
        let writer = std::thread::spawn(move || {
            while !stop_w.load(Ordering::Relaxed) {
                let _w = super::super::memory::BUILDING.write().unwrap_or_else(|e| e.into_inner());
                std::hint::spin_loop();
            }
        });
        let rayon_readers = std::thread::spawn(move || {
            while !stop_r.load(Ordering::Relaxed) {
                (0..16usize).into_par_iter().for_each(|_| {
                    let _r = super::super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                });
            }
        });
        for _ in 0..128 {
            state().refreshed = u64::MAX;
            upload_viewed();
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().expect("writer thread");
        rayon_readers.join().expect("rayon reader thread");
    }

    #[test]
    fn lane_serial_map_resolves_coalesced_empty_and_pruned_seqs() {
        let mut map = LaneSerialMap::new();
        assert_eq!(map.resolve(0, 0), 0);
        // Coalesced direct batches seq 10..=11 -> serial 50
        map.record(0, 11, 50);
        // Empty direct batch seq 12 -> inherits last serial 50
        map.record_empty(0, 12);
        // Standalone direct batch seq 14 -> serial 52
        map.record(0, 14, 52);
        // Compute batch seq 13 -> serial 51
        map.record(1, 13, 51);

        assert_eq!(map.resolve(0, 10), 50, "coalesced first seq must resolve to combined serial");
        assert_eq!(map.resolve(0, 11), 50);
        assert_eq!(map.resolve(0, 12), 50, "empty batch must resolve to prior serial");
        assert_eq!(map.resolve(0, 14), 52);
        assert_eq!(map.resolve(1, 13), 51);

        // Pruning up to completed=50 retires seq <= 12 on lane 0.
        map.prune(50);
        assert_eq!(map.resolve(0, 10), 0, "pruned completed seq needs no GPU wait");
        assert_eq!(map.resolve(0, 12), 0);
        assert_eq!(map.resolve(0, 14), 52);
        assert_eq!(map.resolve(1, 13), 51);
    }

    #[test]
    fn pending_clock_lookup_propagates_cross_lane_dependencies() {
        let fence_a = 0x1234_5600usize;
        let addr_a = 0x7000_0000u64;
        let pid1 = record_pending(
            vec![(addr_a, Written::Value(42), 8)],
            Vec::new(),
            vec![(fence_a, 3)],
            10,
            [4, 10],
        );
        let pid2 = record_pending(Vec::new(), Vec::new(), vec![(fence_a, 5)], 12, [6, 12]);
        assert_eq!(pending_fence_clock(fence_a, 3), Some([4, 10]));
        assert_eq!(pending_fence_clock(fence_a, 5), Some([6, 12]));
        let w = crate::hold::ValueWait {
            address: addr_a,
            bytes: 8,
            comparison: 7,
            reference: 42,
            mask: u64::MAX,
        };
        assert_eq!(pending_value_clock(&w), Some([4, 10]));
        let mut dst = [1, 2];
        merge_clock(&mut dst, [4, 10]);
        assert_eq!(dst, [4, 10]);
        finish_pending(&[pid1, pid2]);
    }

    #[test]
    fn lane_clocks_order_cross_lane_shadow_sync_and_depth_twins() {
        let mut clocks = LaneClocks::new();
        let q_direct = 1usize;
        let q_compute = 2usize;

        // Direct marks shadows dirty at seq 10.
        let mut c0 = clocks.merge_chunk_deps(Some(q_direct), 0, false, false, &[]);
        assert_eq!(c0[1], 0);
        clocks.record_chunk(Some(q_direct), 0, 10, &mut c0, true, false, &[], 0);

        // Independent compute batch drains dirty shadows and emits shadow_sync at seq 11:
        // must wait on direct seq 10.
        let mut c1 = clocks.merge_chunk_deps(Some(q_compute), 1, true, true, &[]);
        assert_eq!(c1[0], 10, "compute shadow_sync must wait on direct shadow dirty write");
        clocks.record_chunk(Some(q_compute), 1, 11, &mut c1, false, true, &[], 0);

        // Next direct batch reads live shadows (already clean, no shadow_sync emitted):
        // must still wait on compute seq 11 that ran shadow_sync.
        let mut c2 = clocks.merge_chunk_deps(Some(q_direct), 0, false, true, &[]);
        assert_eq!(c2[1], 11, "direct typed read must wait on compute shadow_sync");
        clocks.record_chunk(Some(q_direct), 0, 12, &mut c2, false, false, &[], 0);

        // Depth twin handle H touched on direct at seq 20, then compute at seq 21, then direct at seq 22.
        let h = 0x5555u64;
        let mut t0 = clocks.merge_chunk_deps(Some(q_direct), 0, false, false, &[h]);
        clocks.record_chunk(Some(q_direct), 0, 20, &mut t0, false, false, &[h], 0);

        let mut t1 = clocks.merge_chunk_deps(Some(q_compute), 1, false, false, &[h]);
        assert_eq!(t1[0], 20, "compute depth-twin use must wait on direct depth-twin write");
        clocks.record_chunk(Some(q_compute), 1, 21, &mut t1, false, false, &[h], 0);

        let mut t2 = clocks.merge_chunk_deps(Some(q_direct), 0, false, false, &[h]);
        assert_eq!(t2[1], 21, "direct depth-twin use must wait on compute depth-twin write");
        clocks.record_chunk(Some(q_direct), 0, 22, &mut t2, false, false, &[h], 0);

        // Pruning retired twin handles once map exceeds 512 entries.
        for i in 1..=520u64 {
            let mut tc = [0, 0];
            clocks.record_chunk(None, 0, 100 + i, &mut tc, false, false, &[0x1000 + i], 500);
        }
        assert!(clocks.twin.len() <= 512, "completed depth-twin entries should be pruned");
        assert!(!clocks.twin.contains_key(&h), "completed entry seq <= paid_seq should be pruned");
    }
}
