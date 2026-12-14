//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

/// Returns true if `this` is a `D3D12_COMMAND_LIST_TYPE_COMPUTE` (2) queue.
#[cfg(windows)]
pub(crate) fn is_compute(this: This) -> bool {
    !this.is_null() && queue(this).kind == 2
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Queue>(this)
}

/// Queues the lists' host lists behind what the queue holds, and runs what
/// may run.
extern "system" fn execute(
    #[cfg(windows)] this: This,
    #[cfg(not(windows))] _: This,
    count: u32,
    lists: *const This,
) {
    if lists.is_null() {
        return;
    }
    #[cfg(windows)]
    if crate::metal::on() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        crate::metal::queue::execute(this, lists);
        return;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() {
        let _inside = crate::flights::threads::Inside::enter();
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        let mut held = held();
        for &l in lists {
            for segment in crate::list::segments(l) {
                let waits = segment.waits();
                held.push(this as usize, Item::Segment(segment, waits));
            }
        }
        account().submissions += 1;
        pump(&mut held, Why::Submission);
        return;
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// What ran held work: the title's submission, a queue's Signal or Wait, a
/// CPU fence call, PresentX, or our timer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    #[cfg(windows)]
    Submission,
    #[cfg(windows)]
    Signal,
    #[cfg(windows)]
    Wait,
    Fence,
    Present,
    #[cfg(windows)]
    Timer,
}

#[cfg(windows)]
use crate::hold::Item;
#[cfg(windows)]
use crate::host::unwaited;

/// Every queue's held work.
#[cfg(windows)]
type Holding = crate::hold::Held<std::sync::Arc<crate::host::HostList>>;

#[cfg(windows)]
static HELD: std::sync::Mutex<Holding> = std::sync::Mutex::new(crate::hold::Held::new());

#[cfg(windows)]
fn held() -> std::sync::MutexGuard<'static, Holding> {
    // mac: its wait, per thread (E1, `crate::flights::threads`).
    let at = std::time::Instant::now();
    let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    crate::flights::threads::add(crate::flights::threads::Spent::Held, at.elapsed().as_micros() as u64);
    held
}

/// Runs held work that may run now (`why` for the frame line).
pub(crate) fn pump_held(why: Why) {
    #[cfg(windows)]
    if crate::metal::on() {
        crate::metal::queue::run_ready();
    } else {
        pump(&mut held(), why);
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// The same unless another thread is at it (calls that poll: a fence's
/// value, our timer).
pub(crate) fn pump_held_if_free(why: Why) {
    #[cfg(windows)]
    if crate::metal::on() {
        crate::metal::queue::run_ready_if_free();
    } else if let Ok(mut held) = HELD.try_lock() {
        pump(&mut held, why);
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// Tests: `segment` held on `queue` behind `waits`, then a pump; whether
/// the queue still holds work.
#[cfg(all(test, windows))]
pub(crate) fn hold_and_pump(
    queue: This,
    segment: std::sync::Arc<crate::host::HostList>,
    waits: Vec<crate::hold::ValueWait>,
) -> bool {
    let mut held = held();
    held.push(queue as usize, Item::Segment(segment, waits));
    pump(&mut held, Why::Submission);
    held.holds_work(queue as usize)
}

/// Tests: whether `queue` holds work.
#[cfg(all(test, windows))]
pub(crate) fn holds(queue: This) -> bool {
    held().holds_work(queue as usize)
}

/// Tests: a graphics queue of ours (kept for the run).
#[cfg(all(test, windows))]
pub(crate) fn test_queue() -> This {
    let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
    let mut q = std::ptr::null();
    assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q), S_OK);
    q
}

/// How long a queue's head may wait before it runs anyway.
// shortcut: a safety valve against a wait nothing satisfies (a write we do
// not make), which would hold the title's fences until its 30 s watchdog
// ends the run; counted and logged, remove once runs show it never fires.
#[cfg(windows)]
const VALVE: std::time::Duration = std::time::Duration::from_secs(10);

#[cfg(windows)]
fn pump(held: &mut Holding, why: Why) {
    if held.is_empty() {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    // mac: with flights, a value the submission left to the host GPU will
    // write counts as there (`unwaited::pending_value`): the work behind
    // the wait goes to the GPU behind it.
    let read = |address: u64, bytes: u8| unwaited::pending_value(address, bytes).or_else(|| read_value(address, bytes));
    for (queue, waits) in held.force_older_than(VALVE) {
        account().forced += 1;
        tracing::warn!(queue = kind(queue), ?waits, "held work runs without its waits after {VALVE:?} (safety valve)");
    }
    let fence = |f: usize| crate::fence::value(f as This);
    let started = std::time::Instant::now();
    // In host submissions, and waiting for one the host GPU was left with
    // (`crate::host::unwaited`).
    let ran = std::cell::Cell::new(std::time::Duration::ZERO);
    let mut run = |queue: usize, segments: Vec<std::sync::Arc<crate::host::HostList>>| {
        // One host submission, or with `MACBOX_COPY_ORDER=split` one more
        // for each title copy in the piece that changes what its earlier
        // lists read: the part before it has run when the copy is made.
        let parts = crate::host::copy_order_parts(segments);
        crate::host::joined::count_run(parts.len(), 0);
        for part in parts {
            let at = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::PumpExecutes, 1);
            // The lists that have run: these, unless the host GPU was left
            // with them (then they come back with a later piece).
            let done = host.execute_title(queue, part);
            ran.set(ran.get() + at.elapsed());
            done.into_iter().for_each(crate::list::recycle);
        }
    };
    // The title's fence moves once the work before the Signal has run.
    let mut signal = |f: usize, value: u64| {
        // Left to whoever finishes the submission the host GPU has, with
        // the hold on the fence (`MACBOX_ASYNC_SIGNALS`).
        if unwaited::signal_after(f, value) {
            return;
        }
        let at = std::time::Instant::now();
        if unwaited::settle(unwaited::By::Signal) {
            ran.set(ran.get() + at.elapsed());
        }
        crate::fence::set(f as This, value);
        crate::fence::let_go(f as This);
    };
    // A wait may be for a bottom-of-pipe write of a submission the host
    // GPU was left with: that one is finished before a head is held.
    let mut seen = unwaited::finished();
    let mut owed = |waits: &[crate::hold::ValueWait], next: &[&std::sync::Arc<crate::host::HostList>]| {
        let at = std::time::Instant::now();
        let finished = unwaited::settle_waits(waits, next, &mut seen);
        if finished {
            ran.set(ran.get() + at.elapsed());
        }
        finished
    };
    // mac: `MACBOX_COALESCE_PIECES=1`: ready heads of
    // every queue join one piece (`crate::hold::joined`).
    type Joined = (std::sync::Arc<crate::host::HostList>, bool);
    let leaves = |s: &std::sync::Arc<crate::host::HostList>, wait: &crate::hold::ValueWait| s.leaves(wait);
    // What each list does on the CPU, asked once a pump.
    let flags = std::cell::RefCell::new(Vec::<(usize, crate::hold::joined::JoinFlags)>::new());
    let flags_of = |s: &std::sync::Arc<crate::host::HostList>| {
        let key = std::sync::Arc::as_ptr(s) as usize;
        if let Some(&(_, f)) = flags.borrow().iter().find(|(k, _)| *k == key) {
            return f;
        }
        let f = s.join_flags();
        flags.borrow_mut().push((key, f));
        f
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[Joined], next: &std::sync::Arc<crate::host::HostList>| {
        piece.len() < cap
            && crate::hold::joined::may_join(
                piece.iter().fold(Default::default(), |all, (s, _)| flags_of(s).merge(all)),
                flags_of(next),
            )
    };
    let mut run_joined = |queue: Option<usize>, segments: Vec<Joined>| {
        let queue = queue.unwrap_or(unwaited::MIXED);
        let parts = crate::host::joined::copy_order_parts(segments);
        let barriers = parts.iter().map(|(_, b)| b.iter().filter(|&&b| b).count()).sum();
        crate::host::joined::count_run(parts.len(), barriers);
        for (part, barriers) in parts {
            let at = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::PumpExecutes, 1);
            let done = host.execute_title_with(queue, part, &barriers);
            ran.set(ran.get() + at.elapsed());
            done.into_iter().for_each(crate::list::recycle);
        }
    };
    let joining = crate::hold::joined::on().then_some(crate::hold::Joining {
        leaves: &leaves,
        pending_leaves: None,
        can_join: &can_join,
        run: &mut run_joined,
        lane_sync: None,
    });
    let pumped = held.pump(&mut crate::hold::World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut owed,
        ahead: unwaited::prewarms(),
        // mac (`MACBOX_LANDER=2`): a value a flight's landing will leave
        // there meets it (from staged-copy's `late_met`).
        met_ahead: &|wait| crate::host::relay::on() && crate::host::relay::met_ahead(wait),
        joining,
    });
    crate::host::joined::count(&pumped);
    let ran = ran.get();
    if pumped.segments > 0 || pumped.unknown > 0 {
        let mut a = account();
        a.pump += started.elapsed().saturating_sub(ran);
        a.pieces += pumped.pieces;
        a.segments += pumped.segments;
        a.unknown += pumped.unknown;
        for (queue, waited) in pumped.waited {
            a.released.push((kind(queue), waited, why));
        }
    }
    // Once work stays held, a timer tests it every 2 ms: memory the title
    // writes from the CPU, or the valve, may let it go with no call of ours.
    if held.is_empty() {
        return;
    }
    static TIMER: std::sync::Once = std::sync::Once::new();
    TIMER.call_once(|| {
        let _ = std::thread::Builder::new().name("macbox held work".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(2));
            pump_held_if_free(Why::Timer);
        });
    });
}

/// The value a wait tests (4 or 8 bytes), if the memory can be read.
#[cfg(windows)]
fn read_value(address: u64, bytes: u8) -> Option<u64> {
    let mut value = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut value[..usize::from(bytes.min(8))]).then(|| u64::from_le_bytes(value))
}

/// A queue's type, for logs (0 graphics, 2 compute, 3 copy). Titles do not
/// release queues that hold work.
#[cfg(windows)]
fn kind(queue: usize) -> u32 {
    self::queue(queue as This).kind
}

/// What queues did with held work since the last presented frame.
#[cfg(windows)]
#[derive(Default)]
struct Account {
    submissions: u32,
    pieces: u32,
    segments: u32,
    /// Segments that waited: queue type, how long, what ran them.
    released: Vec<(u32, std::time::Duration, Why)>,
    unknown: u32,
    forced: u32,
    mappings: u32,
    /// Time in the pump outside host submissions.
    pump: std::time::Duration,
}

#[cfg(windows)]
fn account() -> std::sync::MutexGuard<'static, Account> {
    static ACCOUNT: std::sync::OnceLock<std::sync::Mutex<Account>> = std::sync::OnceLock::new();
    ACCOUNT.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The frame line of held work: what waited, how long and what released it,
/// and what is still held at the present, with the waits that do not hold.
#[cfg(windows)]
fn account_frame(frame: u64) {
    let (cuts, early) = crate::list::take_cuts();
    let (copy_cuts, copy_splits) = (crate::list::take_copy_cuts(), crate::host::take_copy_splits());
    let (fence_waits, fence_waited) = crate::fence::take_waited();
    let a = std::mem::take(&mut *account());
    let blocked = held().blocked(&read_value);
    // `MACBOX_COPY_ORDER=split`: what it did this frame, on a line of its
    // own (the line below is only written when work was held).
    if copy_cuts > 0 || copy_splits > 0 {
        tracing::info!(
            frame,
            copy_cuts,
            copy_splits,
            pieces = a.pieces,
            "copy order this frame: title lists cut at a copy that changes what their earlier commands read; \
             host submissions added for such copies (the cuts, and copies that change what an earlier list of \
             the piece reads); the queues' pieces before the splits"
        );
    }
    if a.released.is_empty() && blocked.is_empty() && a.forced == 0 && a.unknown == 0 && a.mappings == 0 {
        return;
    }
    let longest = a.released.iter().map(|r| r.1).max().unwrap_or_default();
    let mut by = [0u32; 6];
    for r in &a.released {
        by[r.2 as usize] += 1;
    }
    tracing::info!(
        frame,
        // mac: with `MACBOX_AB` only (`crate::ab`): the frame's side.
        ab = crate::ab::label(),
        submissions = a.submissions,
        pieces = a.pieces,
        segments = a.segments,
        cuts,
        early_resets = early,
        waited = a.released.len(),
        longest_ms = longest.as_secs_f64() * 1e3,
        pump_ms = a.pump.as_secs_f64() * 1e3,
        fence_waits,
        fence_wait_ms = fence_waited.as_secs_f64() * 1e3,
        "held work this frame (submissions; host submissions, segments; lists cut at waits; lists reset or released \
         while held, each keeping its own host list; segments that waited, released by \
         submission/signal/wait/fence/present/timer {by:?}; time in the pump outside host submissions; events the          title waited on for fence values and their summed waits); held at the present: {}",
        blocked.len()
    );
    tracing::debug!(
        frame,
        "held work released this frame (queue type, ms, by): {:?}",
        a.released.iter().map(|(k, d, w)| (k, d.as_secs_f64() * 1e3, w)).collect::<Vec<_>>()
    );
    for (queue, items, waited, unmet) in &blocked {
        let level_warn = blocked.len() > 1;
        let unmet: Vec<String> = unmet
            .iter()
            .map(|w| format!("{:#x} cmp {} {:#x} (is {:?})", w.address, w.comparison, w.reference, read_value(w.address, w.bytes)))
            .collect();
        if level_warn {
            tracing::warn!(frame, queue = kind(*queue), items, waited_ms = waited.as_millis(), ?unmet, "two or more queues hold work at the present");
        } else {
            tracing::info!(frame, queue = kind(*queue), items, waited_ms = waited.as_millis(), ?unmet, "a queue holds work at the present");
        }
    }
    if a.forced > 0 || a.unknown > 0 || a.mappings > 0 {
        tracing::warn!(
            frame,
            forced = a.forced,
            unknown = a.unknown,
            mappings = a.mappings,
            "held work: run without its waits (valve), waits with an unknown comparison (taken as holding), \
             page mappings done ahead of held work"
        );
    }
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, token: u64, flags: u32) {
    crate::sync_census::note(crate::sync_census::Site::Execute2, flags, u32::from(token != 0), 0, 0);
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they run, so it signals as Signal does.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    bottom: *const crate::sync_census::SyncParams,
    top: *const crate::sync_census::SyncParams,
) -> HRESULT {
    crate::sync_census::note_params(crate::sync_census::Site::Signal2Bottom, bottom);
    crate::sync_census::note_params(crate::sync_census::Site::Signal2Top, top);
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
/// At once, or behind the work the queue holds (its fence, and the memory
/// the title reads it at, move only once that work has run).
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if crate::metal::on() {
        crate::metal::queue::signal(this, fence, value);
        return S_OK;
    }
    #[cfg(windows)]
    {
        let _inside = crate::flights::threads::Inside::enter();
        let mut held = held();
        if held.holds_work(this as usize) {
            crate::fence::keep(fence);
            held.push(this as usize, Item::Signal(fence as usize, value));
        } else if unwaited::signal_behind(this as usize, fence as usize, value) {
            // The fence moves when the queue's work the host GPU was left
            // with is finished, by whoever finishes it
            // (`MACBOX_ASYNC_SIGNALS`).
        } else {
            // The queue's work the host GPU was left with has run first.
            unwaited::settle_signal(this as usize);
            crate::fence::set(fence, value);
        }
        // Another queue may wait for this fence.
        pump(&mut held, Why::Signal);
    }
    #[cfg(not(windows))]
    {
        let _ = this;
        crate::fence::set(fence, value);
    }
    S_OK
}
/// The queue's later work waits until the fence reaches `value`.
///
/// shortcut: the fence is not kept alive while the queue waits for it;
/// a console title makes no queue wait for a fence.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if crate::metal::on() {
        crate::metal::queue::wait(this, fence, value);
        return S_OK;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() && crate::fence::value(fence) < value {
        let _inside = crate::flights::threads::Inside::enter();
        let mut held = held();
        held.push(this as usize, Item::FenceWait(fence as usize, value));
        pump(&mut held, Why::Wait);
    }
    #[cfg(not(windows))]
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// A synchronous observer at the title's PresentX boundary. There is only
/// one host per process. Dropping its token detaches it and waits for any
/// in-flight call before the host may unload its plugins.
#[must_use]
pub struct PresentObserver(());

type Observer = Box<dyn FnMut(u64) + Send>;
static OBSERVER: std::sync::OnceLock<std::sync::Mutex<Option<Observer>>> =
    std::sync::OnceLock::new();

/// Returns None if another observer is installed. The callback runs on the
/// presenting thread and must not re-enter PresentX or change registration.
pub fn observe_presents(callback: impl FnMut(u64) + Send + 'static) -> Option<PresentObserver> {
    let slot = OBSERVER.get_or_init(|| std::sync::Mutex::new(None));
    let mut current = slot.lock().unwrap_or_else(|e| e.into_inner());
    if current.is_some() {
        return None;
    }
    *current = Some(Box::new(callback));
    Some(PresentObserver(()))
}

impl Drop for PresentObserver {
    fn drop(&mut self) {
        if let Some(slot) = OBSERVER.get() {
            let removed = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            drop(removed);
        }
    }
}

fn notify_present(frame: u64) {
    if let Some(slot) = OBSERVER.get() {
        let mut current = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(callback) = current.as_mut() {
            callback(frame);
        }
    }
}

#[test]
fn present_observer_detaches_before_unload() {
    use std::sync::mpsc;
    let (tx, rx) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let observer = observe_presents(move |frame| {
        tx.send(frame).unwrap();
        wait.recv().unwrap();
    })
    .unwrap();
    assert!(observe_presents(|_| {}).is_none());
    let worker = std::thread::spawn(|| notify_present(42));
    assert_eq!(rx.recv().unwrap(), 42);
    assert!(OBSERVER.get().unwrap().try_lock().is_err());
    release.send(()).unwrap();
    drop(observer);
    worker.join().unwrap();
    notify_present(43);
    assert!(rx.try_recv().is_err());
    let second = observe_presents(|_| {}).unwrap();
    drop(second);
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// The last presented frame: its number (high 40 bits) and the draws run on the host
/// since the frame before (low 24 bits, saturated), in one word so a reader
/// never pairs one frame's number with another frame's draws.
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
const LAST_FRAME_DRAWS: u64 = (1 << 24) - 1;

/// mac: notes frame `frame`'s draws (`drawn`: the host's draws so far).
#[cfg(windows)]
fn note_last_frame(frame: u64, drawn: u64) {
    static DRAWN: AtomicU64 = AtomicU64::new(0);
    let draws = drawn.saturating_sub(DRAWN.swap(drawn, Ordering::Relaxed));
    LAST_FRAME.store((frame << 24) | draws.min(LAST_FRAME_DRAWS), Ordering::Relaxed);
}

/// mac: frames the title presented so far and the draws the last of them
/// ran on the host (the frame line's count, per frame); (0, 0) before the
/// first. One atomic load, no lock: cheap to ask at any rate.
pub fn last_presented() -> (u64, u64) {
    let word = LAST_FRAME.load(Ordering::Relaxed);
    (word >> 24, word & LAST_FRAME_DRAWS)
}

/// Every plane's resources. Only the start of a plane description is
/// known (token, count, resources), so the planes after the first are
/// found by their stride: the first offset past the first plane where the
/// same frame token is followed by a count of 1 to 16 and a list whose
/// first entry is one of our resources. All reads there are checked.
#[cfg(windows)]
fn plane_resources(planes: u32, plane: *const Plane) -> Vec<Vec<This>> {
    let read_u64 = |at: usize| {
        let mut b = [0u8; 8];
        crate::host::read_into(at as *const u8, &mut b).then(|| u64::from_le_bytes(b))
    };
    let list = |at: usize| -> Option<Vec<This>> {
        let count = read_u64(at + 8)? as u32;
        let resources = read_u64(at + 16)? as usize;
        if !(1..=16).contains(&count) || resources == 0 {
            return None;
        }
        let all: Option<Vec<This>> = (0..count as usize)
            .map(|i| read_u64(resources + 8 * i).map(|r| r as This))
            .collect();
        all.filter(|r| r.iter().all(|&r| crate::resource::is_resource(r)))
    };
    let base = plane as usize;
    if planes == 0 || base == 0 {
        return Vec::new();
    }
    let Some(first) = list(base) else {
        return Vec::new();
    };
    let mut all = vec![first];
    if planes > 1
        && let Some(token) = read_u64(base)
        && let Some(stride) = (24..=256)
            .step_by(8)
            .find(|&o| read_u64(base + o) == Some(token) && list(base + o).is_some())
    {
        for k in 1..planes.min(4) as usize {
            match list(base + k * stride) {
                Some(r) => all.push(r),
                None => break,
            }
        }
    }
    all
}

/// Size and DXGI format of a presented resource, from the active backend.
#[cfg(windows)]
fn presented_texture(r: This) -> Option<(u64, u32, i32)> {
    if crate::metal::on() {
        return crate::resource::texture_kind(r).map(|(w, h, fmt)| (w, h, fmt as i32));
    }
    let texture = crate::resource::host_resource(r)?;
    // SAFETY: texture is a live D3D12 resource.
    let d = unsafe { texture.GetDesc() };
    Some((d.Width, d.Height, d.Format.0))
}

/// Logs each plane's dimensions and format whenever the presentation layout
/// (plane count or any plane's resource shapes) changes, also mid-run (e.g.
/// a separate UI plane that appears only in gameplay), with whether overlay
/// compositing (`MACBOX_PRESENT_COMPOSITE`) is on and used for this layout and
/// how many frames the previous layout was held. At most
/// [`PLANE_LOG_CAP`] lines, so a layout that alternates every frame cannot
/// flood the log.
#[cfg(windows)]
fn log_planes(frame: u64, planes: u32, found: &[Vec<This>], shown: usize) {
    use std::sync::Mutex;
    /// A resource's width, height and host format.
    type Shown = (u64, u32, i32);
    /// The last layout, the frame it began, and the lines written.
    static LAST: Mutex<(Option<(u32, Vec<Vec<Shown>>)>, u64, u32)> = Mutex::new((None, 0, 0));
    let sizes: Vec<Vec<Shown>> = found
        .iter()
        .map(|plane| {
            plane
                .iter()
                .map(|&r| presented_texture(r).unwrap_or((0, 0, -1)))
                .collect()
        })
        .collect();
    let now = Some((planes, sizes));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.0 != now {
        let held = frame.saturating_sub(last.1);
        last.1 = frame;
        last.2 = last.2.saturating_add(1);
        let lines = last.2;
        let (planes, sizes) = now.as_ref().expect("just set");
        if lines <= PLANE_LOG_CAP {
            let composite = crate::composite::wanted();
            tracing::info!(
                frame,
                planes,
                found = sizes.len(),
                shown,
                resources = ?sizes,
                composite,
                composited = composite && sizes.len() == 2,
                previous_held_frames = held,
                change = lines,
                "presented planes: each plane's resources as (width, height, format); the first resource of plane `shown` is shown"
            );
            if lines == PLANE_LOG_CAP {
                tracing::info!("presented planes: further layout changes are not logged");
            }
        }
        last.0 = now;
    }
}

/// Most `presented planes` lines per run.
#[cfg(windows)]
const PLANE_LOG_CAP: u32 = 64;

/// The plane whose first resource is shown: `MACBOX_PRESENT_PLANE=<n>`
/// (counted from 0) when that plane was found, else plane 0 on Series S
/// multi-plane presents (primary scene under a higher-resolution overlay),
/// else the plane whose first resource has the most pixels. Ties keep the
/// earlier plane.
#[cfg(windows)]
fn shown_plane(found: &[Vec<This>]) -> usize {
    static PLANE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let want = *PLANE.get_or_init(|| {
        std::env::var("MACBOX_PRESENT_PLANE").ok().and_then(|v| v.parse().ok())
    });
    let areas: Vec<u64> = found
        .iter()
        .map(|plane| {
            plane.first().and_then(|&r| presented_texture(r))
                .map_or(0, |(w, h, _)| w * u64::from(h))
        })
        .collect();
    pick_plane_for(want, crate::console::current(), &areas)
}

/// The plane to show given an override, the active console profile, and each
/// plane's first resource area (0 when unknown).
#[cfg(any(windows, test))]
fn pick_plane_for(want: Option<usize>, console: crate::console::Console, areas: &[u64]) -> usize {
    let want = want.or_else(|| {
        (console == crate::console::Console::SeriesS && areas.len() >= 2 && areas[0] > 0)
            .then_some(0)
    });
    pick_plane(want, areas)
}

/// The plane to show given an override and each plane's first resource
/// area (0 when unknown): the override when in range, else the largest.
#[cfg(any(windows, test))]
fn pick_plane(want: Option<usize>, areas: &[u64]) -> usize {
    if let Some(w) = want
        && w < areas.len()
    {
        return w;
    }
    let mut best = 0;
    for (i, &a) in areas.iter().enumerate() {
        if a > areas.get(best).copied().unwrap_or(0) {
            best = i;
        }
    }
    best
}

/// Shows the first resource of one plane in our window (the largest
/// plane unless `MACBOX_PRESENT_PLANE` picks another).
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    let _inside = crate::flights::threads::Inside::enter();
    // What may run before the frame is shown does.
    // shortcut: PresentX does not wait behind work the queue still holds (it
    // shows the frame as far as it ran); the frame line names such work.
    pump_held(Why::Present);
    // What ran is finished, before the picture and its state are looked at.
    // mac (`MACBOX_LANDER=2`): with the relay only where
    // something at the present reads what the flights write; else the
    // picture's copy goes behind them on the GPU (`Host::present`).
    #[cfg(windows)]
    if !crate::metal::on() {
        crate::snap::poll_trigger(FRAMES.load(Ordering::Relaxed) + 1);
    }
    #[cfg(windows)]
    crate::host::present_ahead::settle_for_present(FRAMES.load(Ordering::Relaxed) + 1);
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    notify_present(frame);
    // Publish the draw count alongside the frame number.
    #[cfg(windows)]
    note_last_frame(
        frame,
        if crate::metal::on() { crate::list::title_draws() } else { crate::draw::drawn() },
    );
    // mac: `MACBOX_RENDER_SIZE_LOG=1` (`crate::render_size`): its 5 s line.
    crate::render_size::presented(frame);
    // mac: `MACBOX_AB` (`crate::ab`): the frame's lines name the side its
    // work ran on, and the side may flip here for the frames after.
    #[cfg(windows)]
    crate::ab::present(frame, crate::draw::drawn, crate::mac_switches::ab_blocked);
    #[cfg(windows)]
    account_frame(frame);
    #[cfg(windows)]
    crate::shadow::trim_pool();
    #[cfg(feature = "diagnostics")]
    crate::frame::presented();
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    // The draws run so far, for the frame recorder's world frame
    // (`MACBOX_RECORD_AT=w<n>`): read where `capture::presented` reads
    // them, so that both tell the same frame as the world's first.
    #[cfg(windows)]
    let drawn = crate::draw::drawn();
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::presented(frame);
        if crate::capture::listed(frame) || crate::capture::has_targets() {
            // mac (`MACBOX_LANDER=2`): the targets as the flights left them.
            crate::host::present_ahead::settle_late(crate::host::present_ahead::S_CAPTURE);
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    let found = plane_resources(planes, plane_parameters);
    #[cfg(windows)]
    let shown = shown_plane(&found);
    #[cfg(windows)]
    log_planes(frame, planes, &found, shown);
    #[cfg(windows)]
    if crate::metal::on() {
        let plane = |i: usize| found.get(i).and_then(|p| p.first()).copied();
        let size = plane(shown)
            .and_then(crate::resource::texture_kind)
            .map(|(w, h, _)| (w as u32, h));
        let texture = plane(shown).and_then(crate::metal::texture::texture);
        if let Some(t) = texture.as_ref()
            && crate::fg_auto::enabled()
        {
            crate::fg_auto::presented(t.handle, t.width, t.height, t.format);
        }
        let overlay = (found.len() == 2 && crate::composite::wanted())
            .then(|| plane(1 - shown))
            .flatten()
            .filter(|&o| Some(o) != plane(shown))
            .and_then(crate::metal::texture::texture);
        crate::metal::queue::present(frame, size, texture, overlay);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if present_target(frame) {
        // A frame's end for the frame recorder too, without its picture.
        crate::replay::record::present(frame, None, drawn);
        return S_OK;
    }
    #[cfg(windows)]
    if let Some(&resource) = found.get(shown).and_then(|p| p.first())
        && let Some(texture) = crate::resource::host_resource(resource)
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        // The other plane's first resource, blended over the picture when
        // `MACBOX_PRESENT_COMPOSITE=1`.
        let other = (found.len() == 2)
            .then(|| found[1 - shown].first().copied())
            .flatten()
            .filter(|&o| o != resource && crate::composite::wanted())
            .and_then(|o| Some((o, crate::resource::host_resource(o)?)));
        let overlay_state = other.as_ref().map(|(o, _)| {
            crate::resource::host_transition(*o, COPY_SOURCE).map_or(COPY_SOURCE, |(_, before)| before)
        });
        let overlay = other.as_ref().zip(overlay_state).map(|((_, t), s)| (t, s));
        let shown = host.present(&texture, state, overlay, frame);
        if let Some(((o, _), s)) = other.as_ref().zip(overlay_state) {
            crate::resource::host_transition(*o, s);
        }
        crate::resource::host_transition(resource, state);
        if crate::snap::needs_sync() {
            crate::host::present_ahead::settle_late(crate::host::present_ahead::S_CAPTURE);
            crate::snap::on_d3d12_present(frame, host, &texture, state);
        }
        // The frame recorder's end of a frame (`MACBOX_RECORD`): the
        // picture is in `state` again.
        crate::replay::record::present(frame, Some((&texture, state)), drawn);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    } else {
        crate::replay::record::present(frame, None, drawn);
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    S_OK
}
/// Diagnostics, `MACBOX_PRESENT_TARGET`: shows the render target it names
/// in place of the shown plane, if frame `frame` used one and the window
/// takes it. False (always, unless the variable is set): the plane is shown
/// as usual. No overlay is blended over a target.
#[cfg(all(windows, feature = "diagnostics"))]
fn present_target(frame: u64) -> bool {
    let Some(target) = crate::capture::present_override(frame) else {
        return false;
    };
    let Some(host) = crate::host::host() else {
        return false;
    };
    let state = crate::host::legal_state(&target.texture, target.state.load(Ordering::Relaxed));
    if host.present(&target.texture, state, None, frame).is_none() {
        return false;
    }
    // The draws traced for `blinks`, which is not asked about this frame.
    crate::draw::take_frame();
    true
}

/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. a console title streams textures into pool pages
/// and maps them into its tiled heap this way (, ranges of
/// one constant page or of unmapped pages). Done at once.
///
/// shortcut: done ahead of work the queue still holds (counted in the frame
/// line); queue it as an item like Signal if that count is not 0.
///
/// The flags (the console SDK's header, `cargo xtask gdk-slots`) are 1 "no
/// hazard" and 2 "2 MiB pages". shortcut: pages are taken as 64 KiB
/// whatever the flags say; a title that passes 2 is logged once, as its
/// ranges would then map a 32nd of what it asks.
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HRESULT {
    if flags & 2 != 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(flags, "page mappings in 2 MiB pages, mapped as 64 KiB ones")
        });
    }
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if held().holds_work(this as usize) {
        account().mappings += 1;
    }
    // The queue's work before it has run: what it owes title memory goes
    // where the pages still are.
    #[cfg(windows)]
    {
        // mac: the flags, and the settle's time (`MACBOX_SYNC_CENSUS`).
        // The clock is read only with the census on.
        let census = crate::sync_census::on();
        let held = census && held().holds_work(this as usize);
        let started = census.then(std::time::Instant::now);
        unwaited::settle(unwaited::By::Mapping);
        if let Some(started) = started {
            crate::sync_census::note_us(
                crate::sync_census::Site::PageMappings,
                flags,
                held.into(),
                started.elapsed().as_micros() as u64,
            );
        }
    }
    #[cfg(not(windows))]
    let _ = this;
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed")
        });
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from a console title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90, suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)`.
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// 48 slots: the newest console SDK's queue has 38 (`cargo xtask
/// gdk-slots`), and a call past the table's end would jump into whatever
/// follows it instead of logging.
const fn queue_table(newer: bool) -> [*const (); 48] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 48>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<48> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<48> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Which plane gets shown: the one `MACBOX_PRESENT_PLANE` names when
    /// it names one, else the plane whose first resource has the most
    /// pixels. It only weighs the areas it is handed, so it runs on every
    /// host.
    #[test]
    fn the_largest_plane_is_shown_unless_one_is_named() {
        // A smaller overlay is followed by a larger picture.
        let series_s = [1920 * 1080, 3840 * 2160];
        assert_eq!(pick_plane(None, &series_s), 1);
        assert_eq!(pick_plane(Some(0), &series_s), 0);
        // An override past the planes found falls back to the largest.
        assert_eq!(pick_plane(Some(5), &series_s), 1);
        // Series X: one plane. Ties and unknown sizes keep the first.
        assert_eq!(pick_plane(None, &[3840 * 2160]), 0);
        assert_eq!(pick_plane(None, &[0, 0]), 0);
        assert_eq!(pick_plane(None, &[100, 100]), 0);
        assert_eq!(pick_plane(None, &[]), 0);
        // Series S multi-plane presents default to plane 0 unless overridden.
        assert_eq!(pick_plane_for(None, crate::console::Console::SeriesS, &series_s), 0);
        assert_eq!(pick_plane_for(Some(1), crate::console::Console::SeriesS, &series_s), 1);
        assert_eq!(pick_plane_for(None, crate::console::Console::SeriesX, &series_s), 1);
    }

    /// Two planes 64 bytes apart (as a longer plane description would
    /// place them), each listing one of our textures, are both found; a
    /// list naming something else is not taken for a plane. This reads
    /// title memory through the host, so it runs where a host exists.
    #[cfg(windows)]
    #[test]
    fn planes_after_the_first_are_found_by_their_stride() {
        let texture = || {
            let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
            // SAFETY: a non-zero size; leaked, as title memory outlives a test.
            let address = unsafe { std::alloc::alloc_zeroed(layout) } as u64;
            let words: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0x105, 0, 0];
            let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
            let mut out = std::ptr::null();
            let made = crate::resource::create_at_address(std::ptr::null(), address, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut out);
            assert_eq!(made, S_OK);
            out
        };
        let (a, b) = (texture(), texture());
        let (list_a, list_b) = (Box::new([a]), Box::new([b]));
        let mut planes = [0u64; 16];
        planes[0] = 7;
        planes[1] = 1;
        planes[2] = list_a.as_ptr() as u64;
        planes[8] = 7;
        planes[9] = 1;
        planes[10] = list_b.as_ptr() as u64;
        let found = plane_resources(2, planes.as_ptr().cast());
        assert_eq!(found, vec![vec![a], vec![b]]);
        // The second plane names a list of something that is not ours.
        let bogus = Box::new([planes.as_ptr() as This]);
        planes[10] = bogus.as_ptr() as u64;
        assert_eq!(plane_resources(2, planes.as_ptr().cast()), vec![vec![a]]);
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// a console title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}
