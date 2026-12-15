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

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::hold::{Held, Item, World};
use crate::list::metal::SubmittedSegment;
use crate::object::This;
use crate::queue::Written;

/// Outcome of draining CPU-side completion writes targeting an unmapped/remapped VA range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainOutcome {
    /// All overlapping pending and held CPU completion writes finished before returning.
    Drained,
    /// A wait deadline elapsed; overlapping pre-existing pending/held CPU writes were
    /// cancelled and deregistered so a late completion cannot touch a remapped VA.
    TimedOutCancelled,
}

/// Per-segment cancellation guard preventing a late completion (`pay()`) from
/// writing into a virtual address range after an unmap timed out and cancelled it.
///
/// Lock order: `CpuWriteCancel::ranges` is a leaf lock acquired below
/// `STATE`, `BUILDING`, and `PENDING` (and outside `HELD_CPU_WRITES` and
/// `COMPLETION`). Inside `pay()`, `run_if_live` holds `ranges` across the
/// individual title-memory write (`watch::writing` + copy/write, never
/// acquiring queue or memory locks) so `cancel()` cannot return while a
/// cancelled write is still mid-flight on another thread.
#[derive(Default)]
pub(crate) struct CpuWriteCancel {
    ranges: Mutex<Vec<(usize, usize)>>,
}

impl CpuWriteCancel {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn cancel(&self, intervals: &[(usize, usize)]) {
        if intervals.is_empty() {
            return;
        }
        let mut guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        for &(s, e) in intervals {
            if e > s {
                guard.push((s, e));
            }
        }
    }

    pub(crate) fn is_cancelled(&self, start: usize, end: usize) -> bool {
        if end <= start {
            return false;
        }
        let guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().any(|&(s, e)| start < e && s < end)
    }

    pub(crate) fn subtract_from(&self, ranges: &mut Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        let guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_empty() {
            subtract_intervals(ranges, &guard);
        }
    }

    pub(crate) fn run_if_live<F: FnOnce()>(&self, start: usize, end: usize, write: F) -> bool {
        if end <= start {
            return false;
        }
        let guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|&(s, e)| start < e && s < end) {
            return false;
        }
        write();
        true
    }
}

fn subtract_intervals(ranges: &mut Vec<(usize, usize)>, cancelled: &[(usize, usize)]) {
    if ranges.is_empty() || cancelled.is_empty() {
        return;
    }
    let mut current = std::mem::take(ranges);
    let mut next = Vec::with_capacity(current.len());
    for &(cs, ce) in cancelled {
        if ce <= cs {
            continue;
        }
        next.clear();
        for (r0, r1) in current.drain(..) {
            if r1 <= cs || ce <= r0 {
                next.push((r0, r1));
            } else {
                if r0 < cs {
                    next.push((r0, cs));
                }
                if ce < r1 {
                    next.push((ce, r1));
                }
            }
        }
        std::mem::swap(&mut current, &mut next);
        if current.is_empty() {
            break;
        }
    }
    *ranges = current;
}

#[derive(Clone)]
struct OwedWrite {
    address: u64,
    what: Written,
    bytes: usize,
    cancel: Option<Arc<CpuWriteCancel>>,
}

impl OwedWrite {
    fn is_cancelled(&self) -> bool {
        let start = self.address as usize;
        let end = start.saturating_add(self.bytes);
        self.cancel.as_ref().is_some_and(|c| c.is_cancelled(start, end))
    }
}

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    /// Highest `ENQUEUED_SEQ` submission token included in this completion entry.
    max_seq: u64,
    writes: Vec<OwedWrite>,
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
/// Per-segment CPU completion write ranges paired with that segment's
/// cancellation guard inside [`PendingEntry`].
struct PendingCpuWrite {
    ranges: Vec<(usize, usize)>,
    cancel: Arc<CpuWriteCancel>,
}

struct PendingEntry {
    id: u64,
    /// Submission token assigned by `enqueue_submit` (`u64::MAX` while being
    /// enqueued under `BUILDING.read`, `0` for fence-only signals).
    seq: u64,
    writes: Vec<OwedWrite>,
    /// Per-segment title-memory virtual address ranges `[start, end)` that
    /// `pay()` will write on the CPU (`write32`/`write64`/`resolve_queries`,
    /// `buffer_downloads`, `texbacks`), paired with each segment's cancel guard.
    cpu_writes: Vec<PendingCpuWrite>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING_CPU_WRITE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

/// Leaf registry of CPU-side completion write ranges belonging to segments
/// currently waiting inside `STATE.held` (not yet pumped into `PENDING`).
/// Kept outside `STATE` so `memory::unwrap*` can inspect it under
/// `BUILDING.write()` without inverting `STATE -> BUILDING`.
struct HeldCpuWrite {
    id: u64,
    cpu_ranges: Vec<(usize, usize)>,
    cancel: Arc<CpuWriteCancel>,
}

static NEXT_HELD_CPU_ID: AtomicU64 = AtomicU64::new(1);
static HELD_CPU_WRITE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static HELD_CPU_WRITES: Mutex<Vec<HeldCpuWrite>> = Mutex::new(Vec::new());

fn record_held_cpu_writes(cpu_ranges: Vec<(usize, usize)>, cancel: Arc<CpuWriteCancel>) -> u64 {
    if cpu_ranges.is_empty() {
        return 0;
    }
    let id = NEXT_HELD_CPU_ID.fetch_add(1, Ordering::Relaxed);
    let mut h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    h.push(HeldCpuWrite { id, cpu_ranges, cancel });
    HELD_CPU_WRITE_ENTRIES.fetch_add(1, Ordering::Release);
    id
}

pub(crate) fn finish_held_cpu_writes(ids: &[u64]) {
    if ids.is_empty() || HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let before = h.len();
    h.retain(|e| !ids.contains(&e.id));
    let removed = before - h.len();
    if removed != 0 {
        HELD_CPU_WRITE_ENTRIES.fetch_sub(removed, Ordering::Release);
    }
}

/// Whether any submitted or held segment currently has an unpaid CPU write
/// targeting title memory (lock-free fast path for `memory::unwrap*`).
pub(crate) fn has_pending_or_held_cpu_writes() -> bool {
    PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0
        || HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0
}

/// Whether any segment currently waiting in `STATE.held` has a CPU-side
/// completion write overlapping `intervals`.
pub(crate) fn has_held_cpu_write_overlap(intervals: &[(usize, usize)]) -> bool {
    if intervals.is_empty() || HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) == 0 {
        return false;
    }
    let h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    h.iter().any(|entry| {
        entry
            .cpu_ranges
            .iter()
            .any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1))
    })
}

/// Cancels and deregisters all pre-existing held and pending CPU completion
/// writes overlapping `intervals`.
///
/// Linearizes with `pump()` (`record_pending` -> `finish_held_cpu_writes`) by
/// collecting `HELD_CPU_WRITES` first and `PENDING` second, applying
/// `CpuWriteCancel::cancel` with zero registry locks held (synchronizing with
/// any concurrent `pay()`), and finally pruning ONLY entries matching the
/// collected `Arc<CpuWriteCancel>` instances by `Arc::ptr_eq`. That way, even
/// if `pump()` moves a segment from `HELD_CPU_WRITES` to `PENDING` between
/// Pass 1 and Pass 2, Pass 3 still prunes only that segment's ranges without
/// touching co-batched or post-remap segments.
pub(crate) fn cancel_overlapping_cpu_writes(intervals: &[(usize, usize)]) {
    if intervals.is_empty() || !has_pending_or_held_cpu_writes() {
        return;
    }
    let mut to_cancel: Vec<Arc<CpuWriteCancel>> = Vec::new();
    let mut push_unique = |c: &Arc<CpuWriteCancel>| {
        if !to_cancel.iter().any(|existing| Arc::ptr_eq(existing, c)) {
            to_cancel.push(Arc::clone(c));
        }
    };

    if HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        for entry in h.iter() {
            if entry
                .cpu_ranges
                .iter()
                .any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1))
            {
                push_unique(&entry.cancel);
            }
        }
    }
    if PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        for entry in p.iter() {
            for cw in &entry.cpu_writes {
                if cw
                    .ranges
                    .iter()
                    .any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1))
                {
                    push_unique(&cw.cancel);
                }
            }
        }
    }

    if to_cancel.is_empty() {
        return;
    }
    for c in &to_cancel {
        c.cancel(intervals);
    }

    if HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let mut h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let before = h.len();
        h.retain_mut(|entry| {
            if to_cancel.iter().any(|tc| Arc::ptr_eq(&entry.cancel, tc)) {
                subtract_intervals(&mut entry.cpu_ranges, intervals);
                !entry.cpu_ranges.is_empty()
            } else {
                true
            }
        });
        let removed = before - h.len();
        if removed != 0 {
            HELD_CPU_WRITE_ENTRIES.fetch_sub(removed, Ordering::Release);
        }
    }
    if PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let mut cleared_cpu = 0usize;
        for entry in p.iter_mut() {
            if entry.cpu_writes.is_empty() {
                continue;
            }
            entry.cpu_writes.retain_mut(|cw| {
                if to_cancel.iter().any(|tc| Arc::ptr_eq(&cw.cancel, tc)) {
                    subtract_intervals(&mut cw.ranges, intervals);
                    !cw.ranges.is_empty()
                } else {
                    true
                }
            });
            if entry.cpu_writes.is_empty() {
                cleared_cpu += 1;
            }
        }
        if cleared_cpu != 0 {
            PENDING_CPU_WRITE_ENTRIES.fetch_sub(cleared_cpu, Ordering::Release);
        }
    }
}

/// Drains held segments whose CPU-side completion writes overlap `intervals`.
/// Must be called ONLY after releasing `BUILDING` / `WRAPS` locks. Bounded to
/// 200 ms so a segment waiting on a CPU store from the calling thread cannot
/// self-deadlock; on timeout, cancels and deregisters all overlapping stale
/// CPU writes so subsequent remaps cannot be corrupted by a late completion.
pub(crate) fn drain_held_cpu_writes(intervals: &[(usize, usize)]) -> DrainOutcome {
    drain_held_cpu_writes_with_timeout(intervals, Duration::from_millis(200))
}

pub(crate) fn drain_held_cpu_writes_with_timeout(
    intervals: &[(usize, usize)],
    timeout: Duration,
) -> DrainOutcome {
    if intervals.is_empty() {
        return DrainOutcome::Drained;
    }
    let deadline = Instant::now() + timeout;
    let mut first = true;
    loop {
        if first || pending_cpu_write_token(intervals).is_some() {
            if !super::memory::wait_for_gpu() {
                cancel_overlapping_cpu_writes(intervals);
                return DrainOutcome::TimedOutCancelled;
            }
            first = false;
        }
        run_ready();
        if let Some(tok) = pending_cpu_write_token(intervals) {
            if !super::memory::wait_for_serial(tok) {
                cancel_overlapping_cpu_writes(intervals);
                return DrainOutcome::TimedOutCancelled;
            }
            run_ready();
        }
        if !has_held_cpu_write_overlap(intervals) && pending_cpu_write_token(intervals).is_none() {
            return DrainOutcome::Drained;
        }
        let now = Instant::now();
        if now >= deadline {
            cancel_overlapping_cpu_writes(intervals);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    ?intervals,
                    "metal: held CPU write still waiting after timeout during unmap; cancelled stale writes"
                );
            }
            return DrainOutcome::TimedOutCancelled;
        }
        let sleep_for = deadline.saturating_duration_since(now).min(Duration::from_millis(1));
        if !sleep_for.is_zero() {
            std::thread::sleep(sleep_for);
        }
    }
}

fn record_pending(
    writes: Vec<OwedWrite>,
    cpu_writes: Vec<PendingCpuWrite>,
    signals: Vec<(usize, u64)>,
    seq: u64,
) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    let has_cpu = !cpu_writes.is_empty();
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.push_back(PendingEntry { id, seq, writes, cpu_writes, signals });
    if has_cpu {
        PENDING_CPU_WRITE_ENTRIES.fetch_add(1, Ordering::Release);
    }
    id
}

fn set_pending_seq(id: u64, seq: u64) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = p.iter_mut().rev().find(|e| e.id == id) {
        entry.seq = seq;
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
            if !e.cpu_writes.is_empty() {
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
        if entry.cpu_writes.is_empty() {
            continue;
        }
        let overlaps = entry.cpu_writes.iter().any(|cw| {
            cw.ranges
                .iter()
                .any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1))
        });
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
        if let Some(w) = e
            .writes
            .iter()
            .rev()
            .find(|w| wait.reads(w.address, w.bytes as u64) && !w.is_cancelled())
        {
            return Some(match w.what {
                Written::Value(v) if w.address == wait.address && w.bytes >= usize::from(wait.bytes) => {
                    wait.holds_for(v)
                }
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

struct State {
    /// The frame whose viewed textures were brought up to date.
    refreshed: u64,
    held: Held<SubmittedSegment>,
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
/// finished executing on the CPU before returning. Returns `true` if paid
/// within the deadline, `false` on timeout.
pub(crate) fn wait_paid(token: u64) -> bool {
    wait_paid_with_timeout(token, Duration::from_secs(2))
}

pub(crate) fn wait_paid_with_timeout(token: u64, timeout: Duration) -> bool {
    if token_paid(token) {
        return true;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    let deadline = Instant::now() + timeout;
    loop {
        try_complete_nonblocking();
        if token_paid(token) {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(token, "metal: wait_paid timed out waiting for completion");
            }
            return false;
        }
        let remaining = deadline.saturating_duration_since(now);
        let mut waited_cv = false;
        {
            let c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
            if token_paid(token) {
                return true;
            }
            if c.paying {
                let _ = PAID_CV.wait_timeout(c, remaining.min(Duration::from_millis(5)));
                waited_cv = true;
            }
        }
        if token_paid(token) {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(token, "metal: wait_paid timed out waiting for completion");
            }
            return false;
        }
        if !waited_cv {
            let sleep_for = deadline.saturating_duration_since(now).min(Duration::from_micros(200));
            if !sleep_for.is_zero() {
                std::thread::sleep(sleep_for);
            }
        }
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

static STATE: Mutex<State> = Mutex::new(State { refreshed: u64::MAX, held: Held::new() });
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
    let needs_refit = !m.has_layer() || (frame.is_multiple_of(super::REFIT) && m.window_changed());
    if crate::snap::needs_sync() || needs_refit {
        flush_submits();
        note_present_on_submit(frame);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        m.present(frame, size, tex_h, ov_h, needs_refit);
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
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay });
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
    complete_inner(true)
}

/// Non-blocking variant for [`wait_paid_with_timeout`]: returns `false`
/// immediately if another thread already holds `c.paying`, so bounded waits
/// never block past their deadline on a stalled `pay()`.
fn try_complete_nonblocking() -> bool {
    complete_inner(false)
}

fn complete_inner(wait_if_paying: bool) -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    let (finished, max_seq) = {
        let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
        if !wait_if_paying && c.paying {
            return false;
        }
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
        seg.finish_downloads(seg.cpu_cancel.as_deref());
        for b in &seg.texbacks {
            texbacks.push((Arc::clone(b), seg.cpu_cancel.clone()));
        }
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for w in owed.writes {
        let start = w.address as usize;
        let end = start.saturating_add(w.bytes);
        let do_write = || {
            let _writing = crate::watch::writing(start, w.bytes);
            w.what.write(w.address as *mut u8, w.bytes);
        };
        match w.cancel {
            Some(ref cancel) => {
                cancel.run_if_live(start, end, do_write);
            }
            None => do_write(),
        }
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
    let State { held, .. } = s;
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk = |items: Vec<(SubmittedSegment, bool)>, word_count: usize, is_compute: bool| {
        let capacity = if word_count == 0 { 0 } else { word_count + items.len() - 1 };
        let mut batch_words: Vec<u64> = Vec::with_capacity(capacity);
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        let mut prev_wrote_buf = false;
        // Hold `BUILDING.read` across `move_epoch` / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write` before sampling `pending_token`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        let _wrap_cache = super::memory::WrapCacheGuard::enter();
        let mut held_ids: Vec<u64> = Vec::new();
        let mut cpu_writes: Vec<PendingCpuWrite> = Vec::new();
        for (mut segment, need_barrier) in items {
            let hid = segment.take_held_cpu_id();
            if hid != 0 {
                held_ids.push(hid);
            }
            let mut seg_ranges = segment.all_cpu_write_ranges();
            if !seg_ranges.is_empty() {
                let cancel = segment
                    .cpu_cancel
                    .get_or_insert_with(|| Arc::new(CpuWriteCancel::new()))
                    .clone();
                cancel.subtract_from(&mut seg_ranges);
                if !seg_ranges.is_empty() {
                    cpu_writes.push(PendingCpuWrite { ranges: seg_ranges, cancel });
                }
            }
            for &(address, what, bytes) in &segment.after {
                o.writes.push(OwedWrite {
                    address,
                    what,
                    bytes,
                    cancel: segment.cpu_cancel.clone(),
                });
            }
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
                            prelude.barrier_scoped(super::Stream::BARRIER_NO_INDIRECT_BIT);
                            o.shadows.extend(keep_shadows);
                        }
                    }
                }
                for u in &segment.twin_uses {
                    let Some(newer) = u.depth.twin_newer() else { continue };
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
                    crate::descriptor::metal::mark_shadows_dirty_all_except(&segment.shadows_synced_clean);
                } else {
                    if segment.shadow_dirty_uav {
                        prev_wrote_buf = true;
                        crate::descriptor::metal::mark_shadows_dirty_uav_except(&segment.shadows_synced_clean);
                    }
                    if !segment.shadow_dirty_ranges.is_empty() {
                        prev_wrote_buf = true;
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
        let pid = if !o.writes.is_empty() || !cpu_writes.is_empty() {
            let pid = record_pending(o.writes.clone(), cpu_writes, Vec::new(), u64::MAX);
            o.pending_ids.push(pid);
            Some(pid)
        } else {
            None
        };
        // Publish into `PENDING` BEFORE removing from `HELD_CPU_WRITES` (all
        // while holding `BUILDING.read()`) so concurrent `unwrap*` under
        // `BUILDING.write()` never observes a gap between the two sets.
        finish_held_cpu_writes(&held_ids);
        let seq = enqueue_submit(SubmitJob::Batch { seq: 0, words: batch_words, keep_bytes, owed: o, is_compute });
        if let Some(pid) = pid {
            set_pending_seq(pid, seq);
        }
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `macbox metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(SubmittedSegment, bool)>, is_compute: bool| {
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
                submit_chunk(std::mem::take(&mut chunk), words, is_compute);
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
            submit_chunk(chunk, words, is_compute);
        }
    };
    let mut run = |queue_id: usize, segments: Vec<SubmittedSegment>| {
        // Order separate command-list segments when concatenated into one
        // Metal command buffer (a no-op unless the previous segment ended in
        // dirty compute work, needed under concurrent compute encoders).
        let is_compute = !cfg!(test) && crate::queue::is_compute(queue_id as This);
        submit_batch(segments.into_iter().map(|s| (s, true)).collect(), is_compute);
    };
    let mut run_joined = |queue_id: Option<usize>, segments: Vec<(SubmittedSegment, bool)>| {
        let is_compute = !cfg!(test) && queue_id.is_some_and(|id| crate::queue::is_compute(id as This));
        submit_batch(segments.into_iter().map(|(s, _)| (s, true)).collect(), is_compute);
    };
    let leaves = |s: &SubmittedSegment, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.after.iter().rev().find(|&&(at, _, n)| {
            wait.reads(at, n as u64)
                && !s
                    .cpu_cancel
                    .as_ref()
                    .is_some_and(|c| c.is_cancelled(at as usize, (at as usize).saturating_add(n)))
        })?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(SubmittedSegment, bool)], _next: &SubmittedSegment| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(f, value)], 0);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&SubmittedSegment]| false;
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
            let held_ranges = segment.all_cpu_write_ranges();
            if !held_ranges.is_empty() {
                let cancel = Arc::new(CpuWriteCancel::new());
                segment.held_cpu_id = record_held_cpu_writes(held_ranges, Arc::clone(&cancel));
                segment.cpu_cancel = Some(cancel);
            }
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
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(fence as usize, value)], 0);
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
    let mut submitted = SubmittedSegment::new(segment);
    let held_ranges = submitted.all_cpu_write_ranges();
    if !held_ranges.is_empty() {
        let cancel = Arc::new(CpuWriteCancel::new());
        submitted.held_cpu_id = record_held_cpu_writes(held_ranges, Arc::clone(&cancel));
        submitted.cpu_cancel = Some(cancel);
    }
    s.held.push(queue, Item::Segment(submitted, waits));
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
                            let Some(SubmitJob::Batch { seq: b_seq, words, mut keep_bytes, mut owed, .. }) = q.pop_front() else {
                                unreachable!()
                            };
                            // The upload blit closes and signals its own fence;
                            // the following compute or render encoder already waits on it.
                            let (combined, bytes) = stream.into_prefixed_batch(words);
                            if !bytes.is_empty() {
                                keep_bytes.push(bytes);
                            }
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), words: combined, keep_bytes, owed, is_compute: false }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, ref mut words, ref mut keep_bytes, ref mut owed, is_compute } = job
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
                                    let Some(SubmitJob::Batch { seq: next_seq, words: next_words, keep_bytes: next_keep, owed: next_owed, .. }) =
                                        q.pop_front() else { unreachable!() };
                                    *seq = (*seq).max(next_seq);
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
                    SubmitJob::Batch { seq, words, keep_bytes, mut owed, is_compute } => {
                        owed.max_seq = owed.max_seq.max(seq);
                        if words.is_empty() {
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
                        let trace = super::frame_trace::counters().map(|counts| (counts, std::time::Instant::now()));
                        let res = m.submit_words_opts_detailed(&words, u64::from(is_compute));
                        if let Some((counts, started)) = trace {
                            counts.submit(started.elapsed());
                        }
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                last_submitted = last_submitted.max(serial);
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
                    SubmitJob::Present { frame, size, texture, overlay } => {
                        note_present_on_submit(frame);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        m.present(frame, size, tex_h, ov_h, false);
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
            SubmitJob::Present { frame: 1, size: None, texture: None, overlay: None },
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
        let mut a = Owed {
            max_seq: 4,
            writes: vec![OwedWrite { address: 0x1000, what: Written::Value(1), bytes: 4, cancel: None }],
            ..Default::default()
        };
        let b = Owed { max_seq: 9, signals: vec![(1, 2)], pending_ids: vec![7], ..Default::default() };
        a.append(b);
        assert_eq!(a.max_seq, 9);
        assert_eq!(a.writes.len(), 1);
        assert_eq!(a.signals, vec![(1, 2)]);
        assert_eq!(a.pending_ids, vec![7]);
    }

    #[test]
    fn pending_cpu_write_token_matches_overlapping_ranges_only() {
        let pid_a = record_pending(
            vec![OwedWrite { address: 0x10004, what: Written::Value(0x200c), bytes: 4, cancel: None }],
            vec![PendingCpuWrite { ranges: vec![(0x10004, 0x10008)], cancel: Arc::new(CpuWriteCancel::new()) }],
            Vec::new(),
            41,
        );
        let pid_b = record_pending(
            Vec::new(),
            vec![PendingCpuWrite { ranges: vec![(0x30000, 0x31000)], cancel: Arc::new(CpuWriteCancel::new()) }],
            Vec::new(),
            42,
        );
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
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(fence_ptr as usize, 77)], 0);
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
    fn held_cpu_write_registry_detects_overlaps_and_clears_on_finish_or_drop() {
        let addr_a = 0x7100_0000usize;
        let id = record_held_cpu_writes(vec![(addr_a, addr_a + 8)], Arc::new(CpuWriteCancel::new()));
        assert_ne!(id, 0);
        assert!(has_pending_or_held_cpu_writes());
        assert!(has_held_cpu_write_overlap(&[(addr_a, addr_a + 4)]));
        assert!(has_held_cpu_write_overlap(&[(addr_a + 4, addr_a + 16)]));
        assert!(!has_held_cpu_write_overlap(&[(addr_a + 8, addr_a + 16)]));
        finish_held_cpu_writes(&[id]);
        assert!(!has_held_cpu_write_overlap(&[(addr_a, addr_a + 8)]));

        // Verify `SubmittedSegment::drop` cleans up an abandoned held_cpu_id.
        let seg = Arc::new(crate::list::metal::Segment::default());
        {
            let mut sub = SubmittedSegment::new(seg);
            let cancel = Arc::new(CpuWriteCancel::new());
            sub.held_cpu_id = record_held_cpu_writes(vec![(addr_a + 0x100, addr_a + 0x108)], Arc::clone(&cancel));
            sub.cpu_cancel = Some(cancel);
            assert!(has_held_cpu_write_overlap(&[(addr_a + 0x100, addr_a + 0x108)]));
        }
        assert!(
            !has_held_cpu_write_overlap(&[(addr_a + 0x100, addr_a + 0x108)]),
            "dropping a SubmittedSegment must release its held CPU write entry"
        );
    }

    #[test]
    fn wait_paid_respects_deadline_while_paying_is_held() {
        // Acquire `c.paying = true` (restored via RAII guard even on panic) and
        // verify `wait_paid_with_timeout` returns `false` within its deadline
        // rather than looping forever in the `c.paying` branch.
        {
            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
            while c.paying {
                c = PAID_CV.wait(c).unwrap_or_else(|e| e.into_inner());
            }
            c.paying = true;
        }
        let _guard = PayingGuard(0);
        let unpaid_token = PAID_SEQ.load(Ordering::Acquire).max(ENQUEUED_SEQ.load(Ordering::Acquire)) + 1;
        let started = Instant::now();
        let paid = wait_paid_with_timeout(unpaid_token, Duration::from_millis(40));
        let elapsed = started.elapsed();
        assert!(!paid, "wait_paid_with_timeout must report timeout while c.paying is held");
        assert!(
            elapsed < Duration::from_millis(500),
            "wait_paid_with_timeout exceeded deadline while c.paying was held: {elapsed:?}"
        );
    }

    #[test]
    fn cancel_overlapping_cpu_writes_subtracts_partial_and_full_intervals() {
        let base = 0x7200_0000usize;
        let held_cancel = Arc::new(CpuWriteCancel::new());
        let hid = record_held_cpu_writes(vec![(base, base + 0x2000)], Arc::clone(&held_cancel));
        let pend_cancel = Arc::new(CpuWriteCancel::new());
        let pid = record_pending(
            vec![OwedWrite {
                address: (base + 0x4000) as u64,
                what: Written::Value(0x55),
                bytes: 8,
                cancel: Some(Arc::clone(&pend_cancel)),
            }],
            vec![PendingCpuWrite {
                ranges: vec![(base + 0x4000, base + 0x6000)],
                cancel: Arc::clone(&pend_cancel),
            }],
            Vec::new(),
            999,
        );

        // Partial cancel of first half shrinks registered range while keeping second half live.
        cancel_overlapping_cpu_writes(&[(base, base + 0x1000), (base + 0x4000, base + 0x5000)]);
        assert!(!has_held_cpu_write_overlap(&[(base, base + 0x1000)]));
        assert!(has_held_cpu_write_overlap(&[(base + 0x1000, base + 0x2000)]));
        assert_eq!(pending_cpu_write_token(&[(base + 0x4000, base + 0x5000)]), None);
        assert_eq!(pending_cpu_write_token(&[(base + 0x5000, base + 0x6000)]), Some(999));

        // Cancelled range suppresses writes via `run_if_live`; uncancelled half still runs.
        let mut ran_cancelled = false;
        assert!(!held_cancel.run_if_live(base, base + 8, || ran_cancelled = true));
        assert!(!ran_cancelled);
        let mut ran_live = false;
        assert!(held_cancel.run_if_live(base + 0x1000, base + 0x1008, || ran_live = true));
        assert!(ran_live);

        // Full cancel of remaining half clears both registries completely.
        cancel_overlapping_cpu_writes(&[(base + 0x1000, base + 0x2000), (base + 0x5000, base + 0x6000)]);
        assert!(!has_held_cpu_write_overlap(&[(base, base + 0x2000)]));
        assert_eq!(pending_cpu_write_token(&[(base + 0x4000, base + 0x6000)]), None);

        // A freshly registered post-cancel entry at the same VA is untouched.
        let fresh_cancel = Arc::new(CpuWriteCancel::new());
        let fid = record_held_cpu_writes(vec![(base, base + 0x1000)], Arc::clone(&fresh_cancel));
        assert!(has_held_cpu_write_overlap(&[(base, base + 0x1000)]));
        assert!(!fresh_cancel.is_cancelled(base, base + 8));

        finish_held_cpu_writes(&[hid, fid]);
        finish_pending(&[pid]);
    }

    #[test]
    fn held_write_past_deadline_remap_then_release_leaves_new_allocation_untouched() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if super::super::metal().is_none() || !crate::watch::wine_darwin() {
            println!(
                "SKIPPED held_write_past_deadline_remap_then_release_leaves_new_allocation_untouched: requires macOS Metal"
            );
            return;
        }
        const PAGE: usize = 64 << 10;
        const NEW_SENTINEL: u64 = 0x1122_3344_5566_7788;
        const STALE_MARKER: u64 = 0xDEAD_BEEF_CAFE_BABE;
        const FRESH_MARKER: u64 = 0x55AA_55AA_1234_5678;

        let heap = crate::alias::MetalPhysicalHeap::new(2 * PAGE).unwrap();
        // SAFETY: private test reservation. Both physical pages outlive the view.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        let flag_mem =
            unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        assert_ne!(flag_mem, 0);
        // SAFETY: committed test pages inside our heap and reservation.
        unsafe {
            assert!(heap.alias_view(base, 0, PAGE));
            (base as *mut u64).write_volatile(0);
            ((heap.cpu_address() + PAGE) as *mut u64).write_volatile(NEW_SENTINEL);
            (flag_mem as *mut u64).write_volatile(0);
        }
        let (handle, offset, gpu) = heap.slice(0);
        super::super::memory::wrap_slice(base, PAGE, handle, offset, gpu);

        // Hold a segment behind an unsatisfied ValueWait targeting `base` (page 0).
        let q = base + 0x500;
        let wait = crate::hold::ValueWait {
            address: flag_mem as u64,
            bytes: 8,
            comparison: 7,
            reference: 1,
            mask: u64::MAX,
        };
        let mut stale_seg = crate::list::metal::Segment::default();
        stale_seg.waits = vec![wait];
        stale_seg.after.push((base as u64, Written::Value(STALE_MARKER), 8));
        hold(q, Arc::new(stale_seg));
        assert!(holds(q), "stale segment must be held behind ValueWait");
        assert!(has_held_cpu_write_overlap(&[(base, base + PAGE)]));

        // Unmap while the dependency remains unsatisfied past the 200 ms deadline.
        let (_, outcome) = super::super::memory::unwrap_deferred_batch(&[(base, PAGE)]);
        assert_eq!(
            outcome,
            DrainOutcome::TimedOutCancelled,
            "unmap must report timeout cancellation when held dependency outlives deadline"
        );
        assert!(
            !has_held_cpu_write_overlap(&[(base, base + PAGE)]),
            "timed-out overlap must be deregistered after cancellation"
        );

        // Remap `base` to the second physical page (`NEW_SENTINEL`).
        // SAFETY: replace `base` with page 1 of our live heap.
        unsafe {
            assert!(heap.alias_view(base, PAGE, PAGE));
            assert_eq!((base as *const u64).read_volatile(), NEW_SENTINEL);
        }

        // Now release the held dependency and drain the queue to completion.
        // SAFETY: test-owned ValueWait flag.
        unsafe { (flag_mem as *mut u64).write_volatile(1) };
        run_ready();
        flush_submits();
        assert!(super::super::memory::wait_for_gpu());
        assert!(!holds(q), "stale segment must have pumped and completed after release");

        // The remapped allocation at `base` must remain completely untouched.
        // SAFETY: page 1 is mapped at `base`.
        let after_stale = unsafe { (base as *const u64).read_volatile() };
        assert_eq!(
            after_stale, NEW_SENTINEL,
            "stale late CPU write corrupted the remapped allocation"
        );

        // A brand-new segment targeting the remapped VA must still land normally.
        let mut fresh_seg = crate::list::metal::Segment::default();
        fresh_seg.after.push((base as u64, Written::Value(FRESH_MARKER), 8));
        hold(q, Arc::new(fresh_seg));
        flush_submits();
        assert!(super::super::memory::wait_for_gpu());
        // SAFETY: page 1 is still mapped at `base`.
        let after_fresh = unsafe { (base as *const u64).read_volatile() };
        assert_eq!(after_fresh, FRESH_MARKER, "new post-remap CPU write must still land");

        // SAFETY: test-owned reservations.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(flag_mem as *mut _, 0, MEM_RELEASE);
        }
        drop(heap);
    }

    #[test]
    fn cancelled_cpu_writes_suppress_downloads_too() {
        let mut dst = [0xAAu8; 16];
        let src = [0x55u8; 16];
        let mut seg = crate::list::metal::Segment::default();
        seg.push_test_buffer_download(dst.as_mut_ptr() as u64, src.as_ptr(), dst.len());
        let cancel = CpuWriteCancel::new();
        let start = dst.as_ptr() as usize;
        cancel.cancel(&[(start, start + dst.len())]);
        seg.finish_downloads(Some(&cancel));
        assert_eq!(dst, [0xAAu8; 16], "cancelled buffer download must not overwrite destination");
    }
}
