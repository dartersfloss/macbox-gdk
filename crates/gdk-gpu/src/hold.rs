//! Work a queue holds back.
//!
//! The console's lists wait on memory values (`Wait32BitValueX`,
//! `Wait64BitValueX`) that lists on other queues write at their end
//! (`Write32/64BitValueBottomOfPipeX`): a console title's four compute
//! queues start each list with a wait for the frame's value of a word that
//! a graphics list writes, and some lists wait again after their first
//! commands. Our submissions run to completion when the title makes them,
//! so a queue here is a FIFO of what the title submitted to it: segments of
//! lists (a list is cut where it waits after commands, `crate::list`), its
//! Signals and its fence Waits, in their order. The head of a queue runs
//! once its waits hold; consecutive heads that may run go to the host GPU
//! together (a piece); after every piece the heads of all queues are tested
//! again until none can move. Order within a queue never changes, only the
//! interleaving across queues.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A wait for a memory value, as a list records it: the value at `address`
/// (`bytes` 4 or 8, the 32-bit form masked) compared with `reference` by a
/// D3D12 comparison function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValueWait {
    pub(crate) address: u64,
    pub(crate) bytes: u8,
    pub(crate) comparison: u32,
    pub(crate) reference: u64,
    pub(crate) mask: u64,
}

/// D3D12 comparison functions (`D3D12_COMPARISON_FUNC`).
const NEVER: u32 = 1;
const LESS: u32 = 2;
const EQUAL: u32 = 3;
const LESS_EQUAL: u32 = 4;
const GREATER: u32 = 5;
const NOT_EQUAL: u32 = 6;
const GREATER_EQUAL: u32 = 7;
const ALWAYS: u32 = 8;

impl ValueWait {
    /// Whether the value it tests lies in the `bytes` bytes at `at` (even
    /// in part): a write there can change what it sees.
    pub(crate) fn reads(&self, at: u64, bytes: u64) -> bool {
        at < self.address.saturating_add(u64::from(self.bytes))
            && self.address < at.saturating_add(bytes)
    }

    /// Whether it holds with `read` giving the memory's value: `None` for a
    /// comparison we do not know (counted by the caller, taken as holding)
    /// and for memory that cannot be read (taken as not holding).
    pub(crate) fn holds(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Option<bool> {
        if !(NEVER..=ALWAYS).contains(&self.comparison) {
            return None;
        }
        self.holds_for(read(self.address, self.bytes)?)
    }

    /// Whether it holds for the memory value `raw` (masked here): `None` for
    /// a comparison we do not know.
    pub(crate) fn holds_for(&self, raw: u64) -> Option<bool> {
        if !(NEVER..=ALWAYS).contains(&self.comparison) {
            return None;
        }
        let value = raw & self.mask;
        let reference = self.reference;
        Some(match self.comparison {
            NEVER => false,
            LESS => value < reference,
            EQUAL => value == reference,
            LESS_EQUAL => value <= reference,
            GREATER => value > reference,
            NOT_EQUAL => value != reference,
            GREATER_EQUAL => value >= reference,
            _ => true,
        })
    }
}

/// What a queue holds, in its order.
pub(crate) enum Item<S> {
    /// A list segment and the waits at its start.
    Segment(S, Vec<ValueWait>),
    /// A fence Signal: the fence and its value.
    Signal(usize, u64),
    /// A fence Wait: until the fence reaches the value.
    FenceWait(usize, u64),
}

/// What a pump did, for the frame's accounting.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Pumped {
    /// Pieces given to the host GPU, and the segments in them.
    pub(crate) pieces: u32,
    pub(crate) segments: u32,
    /// Of those, segments that had waited (not run when submitted): their
    /// queue and how long.
    pub(crate) waited: Vec<(usize, Duration)>,
    /// Waits with a comparison we do not know (taken as holding).
    pub(crate) unknown: u32,
    /// mac: with pieces joined across queues ([`Joining`], else 0): the
    /// segments that joined a piece of another queue's; of their waits,
    /// those met by a bottom-of-pipe write of the piece, and fence waits met
    /// by a Signal behind it; pieces given early, as the next segment could
    /// not join them (an order the submission cannot keep, or the cap).
    pub(crate) crossed: u32,
    pub(crate) met_by_piece: u32,
    pub(crate) fences_by_piece: u32,
    pub(crate) splits: u32,
}

/// Every queue's held work.
pub(crate) struct Held<S> {
    queues: Vec<(usize, Fifo<S>)>,
}

/// A queue's items, each with when it was pushed and whether it is fresh
/// (not yet found waiting).
type Fifo<S> = VecDeque<(Item<S>, Instant, bool)>;

impl<S> Default for Held<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Held<S> {
    pub(crate) const fn new() -> Self {
        Held { queues: Vec::new() }
    }
}

/// What the pump needs from the outside world.
pub(crate) struct World<'a, S> {
    /// A memory value (address, bytes).
    pub(crate) read: &'a dyn Fn(u64, u8) -> Option<u64>,
    /// A fence's value.
    pub(crate) fence: &'a dyn Fn(usize) -> u64,
    /// Runs a piece (a queue, its segments in order) to completion, the
    /// bottom-of-pipe writes included.
    pub(crate) run: &'a mut dyn FnMut(usize, Vec<S>),
    /// Signals a fence.
    pub(crate) signal: &'a mut dyn FnMut(usize, u64),
    /// Finishes what `run` left unfinished (a piece given to the host GPU
    /// and not waited for still owes its bottom-of-pipe writes), which may
    /// be what a segment's waits are for: whether anything was finished
    /// since they were tested. Always `false` where `run` runs every piece
    /// to completion. With `ahead`, it is also given what runs next if the
    /// waits come to hold: the queue's piece so far, the segment, and the
    /// segments right behind it that wait for nothing (else nothing).
    pub(crate) owed: FinishOwed<'a, S>,
    /// Whether `owed` wants to know what runs next.
    pub(crate) ahead: bool,
    /// mac (`MACBOX_LANDER=2`, `crate::host::relay::met_ahead`): whether a
    /// wait memory does not meet is met by what work in the air will leave
    /// there: the segment then goes to the GPU behind that work.
    pub(crate) met_ahead: &'a dyn Fn(&ValueWait) -> bool,
    /// mac: pieces joined across queues (`MACBOX_COALESCE_PIECES=1`, from
    /// macOS port), else `None`: each queue's piece runs alone.
    pub(crate) joining: Option<Joining<'a, S>>,
}

type FinishOwed<'a, S> = &'a mut dyn FnMut(&[ValueWait], &[&S]) -> bool;

/// Optional cross-lane synchronization hooks used by the Metal dual-queue
/// (`MACBOX_METAL_ASYNC_COMPUTE=1`) path to keep joined pieces per-queue
/// and propagate cross-lane fence/value dependencies.
pub(crate) struct LaneSync<'a> {
    /// Called when `queue` consumes a `FenceWait(fence, value)` satisfied outside
    /// `piece` (via `World::fence`, not `piece.signals`).
    pub(crate) on_fence_wait: &'a mut dyn FnMut(usize, usize, u64),
    /// Called when `queue` consumes a `ValueWait` not satisfied by `piece.segments`
    /// (e.g., satisfied by `pending_leaves` on another lane).
    pub(crate) on_pending_value_wait: &'a mut dyn FnMut(usize, &ValueWait),
    /// Delivers a `Signal(fence, value)` attributed to title `queue`.
    pub(crate) signal_from: &'a mut dyn FnMut(usize, usize, u64),
}

/// mac: what the pump needs to join ready segments of several queues into
/// one host submission ([`joined`]).
pub(crate) struct Joining<'a, S> {
    /// What a segment's bottom-of-pipe writes leave where a wait reads, by
    /// the last of them that reaches its bytes: `None` if none does,
    /// `Some(Some(holds))` if that one stores all of them as a known value,
    /// else `Some(None)` (a timestamp, or part of the bytes).
    pub(crate) leaves: SegmentLeaves<'a, S>,
    /// Optional lookahead into writes already submitted ahead on the same FIFO
    /// GPU queue (consulted when `leaves` returns `None`, before CPU memory).
    pub(crate) pending_leaves: Option<PendingLeaves<'a>>,
    /// Whether a segment may join a piece (not empty) that holds segments of
    /// another queue, or that it joins through the piece's writes or
    /// Signals: the order of what the submission does on the CPU, and a cap.
    pub(crate) can_join: CanJoin<'a, S>,
    /// Runs a joined piece (its queue, or `None` for several), each segment
    /// with whether a barrier goes before it (it joined through the piece's
    /// writes or Signals), the bottom-of-pipe writes included.
    pub(crate) run: &'a mut dyn FnMut(Option<usize>, Vec<(S, bool)>),
    /// Optional cross-lane synchronization hooks (dual-queue Metal async compute).
    pub(crate) lane_sync: Option<LaneSync<'a>>,
}

type SegmentLeaves<'a, S> = &'a dyn Fn(&S, &ValueWait) -> Option<Option<bool>>;
type PendingLeaves<'a> = &'a dyn Fn(&ValueWait) -> Option<Option<bool>>;

/// [`Joining::can_join`]: the piece so far, the segment.
pub(crate) type CanJoin<'a, S> = &'a dyn Fn(&[(S, bool)], &S) -> bool;

/// mac: the pump that joins pieces across queues.
pub(crate) mod joined;

impl<S> Held<S> {
    /// Appends `item` to `queue`'s FIFO, marked fresh: whether it waited is
    /// decided by its first test.
    pub(crate) fn push(&mut self, queue: usize, item: Item<S>) {
        let now = Instant::now();
        match self.queues.iter_mut().find(|(q, _)| *q == queue) {
            Some((_, items)) => items.push_back((item, now, true)),
            None => self.queues.push((queue, VecDeque::from([(item, now, true)]))),
        }
    }

    /// Runs every queue's heads that may run, until none can.
    pub(crate) fn pump(&mut self, w: &mut World<S>) -> Pumped {
        if w.joining.is_some() {
            return self.pump_joined(w);
        }
        let mut done = Pumped::default();
        loop {
            let mut moved = false;
            for (queue, items) in &mut self.queues {
                let mut piece = Vec::new();
                loop {
                    let mut behind = items.iter_mut();
                    let ready = match behind.next() {
                        None => false,
                        Some((Item::Segment(head, waits), since, fresh)) => {
                            // Earlier segments of this queue run before its
                            // waits are tested: their bottom-of-pipe writes
                            // can change what the waits read.
                            if !waits.is_empty() && !piece.is_empty() {
                                (w.run)(*queue, std::mem::take(&mut piece));
                                done.pieces += 1;
                            }
                            let mut ok = true;
                            for wait in waits.iter() {
                                match wait.holds(w.read) {
                                    Some(true) => {}
                                    Some(false) if (w.met_ahead)(wait) => {}
                                    Some(false) => ok = false,
                                    None => done.unknown += 1,
                                }
                            }
                            // What they wait for may be owed by a piece not
                            // waited for: that is finished first, and they
                            // are looked at again.
                            if !ok {
                                let next: Vec<&S> = if w.ahead {
                                    let after = behind.map_while(|(item, ..)| match item {
                                        Item::Segment(s, none) if none.is_empty() => Some(&*s),
                                        _ => None,
                                    });
                                    piece.iter().chain([&*head]).chain(after).collect()
                                } else {
                                    Vec::new()
                                };
                                if (w.owed)(waits.as_slice(), &next) {
                                    ok = waits.iter().all(|wait| wait.holds(w.read) != Some(false) || (w.met_ahead)(wait));
                                }
                            }
                            if !ok {
                                *fresh = false;
                            } else if !*fresh {
                                done.waited.push((*queue, since.elapsed()));
                            }
                            ok
                        }
                        // A Signal or Wait keeps its place: the piece before
                        // it runs first.
                        Some((Item::Signal(..), ..)) => {
                            if !piece.is_empty() {
                                (w.run)(*queue, std::mem::take(&mut piece));
                                done.pieces += 1;
                            }
                            true
                        }
                        Some((Item::FenceWait(fence, value), _, fresh)) => {
                            let ok = (w.fence)(*fence) >= *value;
                            if !ok {
                                *fresh = false;
                            }
                            ok
                        }
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match items.pop_front().map(|(item, ..)| item) {
                        Some(Item::Segment(s, _)) => {
                            piece.push(s);
                            done.segments += 1;
                        }
                        Some(Item::Signal(fence, value)) => (w.signal)(fence, value),
                        Some(Item::FenceWait(..)) | None => {}
                    }
                }
                if !piece.is_empty() {
                    (w.run)(*queue, piece);
                    done.pieces += 1;
                }
            }
            if !moved {
                break;
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        done
    }

    /// The queues still holding work: (queue, items, how long the head
    /// waited, the head's waits that do not hold).
    pub(crate) fn blocked(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Vec<(usize, usize, Duration, Vec<ValueWait>)> {
        self.queues
            .iter()
            .filter_map(|(q, items)| {
                let (head, since, _) = items.front()?;
                let unmet = match head {
                    Item::Segment(_, waits) => waits.iter().filter(|w| w.holds(read) == Some(false)).copied().collect(),
                    _ => Vec::new(),
                };
                Some((*q, items.len(), since.elapsed(), unmet))
            })
            .collect()
    }

    /// Whether no queue holds anything.
    pub(crate) fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    /// Whether `queue` holds anything.
    pub(crate) fn holds_work(&self, queue: usize) -> bool {
        self.queues.iter().any(|(q, items)| *q == queue && !items.is_empty())
    }

    /// Releases work held longer than `limit` at the heads of blocked
    /// queues, as if its waits held: the count of segments forced.
    // shortcut: a safety valve against waits nothing will satisfy (a write
    // we do not emulate), which would hold the title's fences back until
    // its 30 s watchdog ends the run; remove once runs show it never fires.
    pub(crate) fn force_older_than(&mut self, limit: Duration) -> Vec<(usize, Vec<ValueWait>)> {
        let mut forced = Vec::new();
        for (q, items) in &mut self.queues {
            if let Some((Item::Segment(_, waits), since, _)) = items.front_mut()
                && since.elapsed() >= limit
            {
                forced.push((*q, std::mem::take(waits)));
            }
        }
        forced
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Memory, fences and a log of what ran, for a recording executor.
    #[derive(Default)]
    struct Fake {
        memory: HashMap<u64, u64>,
        fences: HashMap<usize, u64>,
        log: Vec<String>,
        /// Bottom-of-pipe writes of each segment: (address, value).
        writes: HashMap<&'static str, Vec<(u64, u64)>>,
        /// Pieces are not waited for: their writes are owed until finished.
        unwaited: bool,
        owed: Vec<(u64, u64)>,
        /// What each head whose waits did not hold was told runs next.
        next: Vec<Vec<&'static str>>,
    }

    fn ge(address: u64, reference: u64) -> ValueWait {
        ValueWait { address, bytes: 8, comparison: GREATER_EQUAL, reference, mask: u64::MAX }
    }

    fn pump(held: &mut Held<&'static str>, fake: &RefCell<Fake>) -> Pumped {
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        let fence = |f: usize| *fake.borrow().fences.get(&f).unwrap_or(&0);
        let mut run = |q: usize, segments: Vec<&'static str>| {
            let mut f = fake.borrow_mut();
            for s in &segments {
                for (a, v) in f.writes.get(s).cloned().unwrap_or_default() {
                    if f.unwaited {
                        f.owed.push((a, v));
                    } else {
                        f.memory.insert(a, v);
                    }
                }
            }
            f.log.push(format!("q{q}: {}", segments.join(" ")));
        };
        let mut owed = |_: &[ValueWait], next: &[&&'static str]| {
            let mut f = fake.borrow_mut();
            f.next.push(next.iter().map(|s| **s).collect());
            let owed = std::mem::take(&mut f.owed);
            for &(a, v) in &owed {
                f.memory.insert(a, v);
            }
            if !owed.is_empty() {
                f.log.push("finished".into());
            }
            !owed.is_empty()
        };
        let mut signal = |fence: usize, value: u64| {
            let mut f = fake.borrow_mut();
            f.fences.insert(fence, value);
            f.log.push(format!("signal {fence} {value}"));
        };
        held.pump(&mut World {
            read: &read,
            fence: &fence,
            run: &mut run,
            signal: &mut signal,
            owed: &mut owed,
            ahead: true,
            met_ahead: &|_| false,
            joining: None,
        })
    }

    #[test]
    fn comparisons_test_the_masked_value() {
        let read = |_, _| Some(0x1_0000_0005);
        let w = |comparison, reference| ValueWait { address: 8, bytes: 4, comparison, reference, mask: 0xffff_ffff };
        let expect = [(NEVER, false), (LESS, false), (EQUAL, true), (LESS_EQUAL, true), (GREATER, false), (NOT_EQUAL, false), (GREATER_EQUAL, true), (ALWAYS, true)];
        for (cmp, holds) in expect {
            assert_eq!(w(cmp, 5).holds(&read), Some(holds), "comparison {cmp}");
            assert_eq!(w(cmp, 5).holds_for(0x1_0000_0005), Some(holds), "holds_for {cmp}");
        }
        assert_eq!(w(0, 5).holds_for(5), None);
        assert_eq!(w(LESS, 6).holds(&read), Some(true));
        assert_eq!(w(GREATER, 4).holds(&read), Some(true));
        assert_eq!(w(0, 5).holds(&read), None, "unknown comparison");
        assert_eq!(w(9, 5).holds(&read), None);
        assert_eq!(w(EQUAL, 5).holds(&|_, _| None), None, "unreadable memory");
    }

    #[test]
    fn a_wait_reads_the_bytes_of_its_value_only() {
        let w = ValueWait { address: 0x100, bytes: 4, comparison: EQUAL, reference: 1, mask: 0xffff_ffff };
        assert!(w.reads(0x100, 4));
        assert!(w.reads(0x100, 8), "a 64-bit write over a 32-bit value");
        assert!(w.reads(0xfc, 8), "a write that ends inside it");
        assert!(w.reads(0x103, 1));
        assert!(!w.reads(0xfc, 4), "the word before");
        assert!(!w.reads(0x104, 4), "the word after");
        assert!(!w.reads(0x100, 0));
        let last = ValueWait { address: u64::MAX - 3, ..w };
        assert!(last.reads(u64::MAX - 7, 8));
        assert!(!last.reads(0, 8));
    }

    /// A wait is tested after the earlier segments of its own queue ran:
    /// one that sets the value back holds the next segment's wait.
    #[test]
    fn a_wait_reads_what_earlier_segments_of_its_queue_wrote() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().memory.insert(0x100, 1);
        fake.borrow_mut().writes.insert("reset", vec![(0x100, 0)]);
        let eq = |reference| ValueWait { address: 0x100, bytes: 8, comparison: EQUAL, reference, mask: u64::MAX };
        let mut held = Held::default();
        held.push(1, Item::Segment("reset", vec![]));
        held.push(1, Item::Segment("after", vec![eq(1)]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: reset"], "the wait reads the 0 the reset wrote");
        assert!(held.holds_work(1));
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: reset", "q1: after"]);
    }

    /// The compute queue's list waits for a value the graphics queue's list
    /// writes at its end: it runs after it.
    #[test]
    fn a_list_waits_for_another_queues_write() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().writes.insert("draw", vec![(0x100, 7)]);
        let mut held = Held::default();
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.pieces, p.segments), (0, 0), "held: the value is not there");
        assert!(held.holds_work(2));
        held.push(1, Item::Segment("draw", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: draw", "q2: depth"]);
        assert_eq!((p.pieces, p.segments, p.waited.len()), (2, 2, 1));
        assert_eq!(p.waited[0].0, 2);
        assert!(!held.holds_work(2));
    }

    /// The graphics piece was not waited for, so its write is still owed
    /// when the compute queue's wait is tested: it is finished first, and
    /// the compute list runs in the same pump without counting as held.
    #[test]
    fn a_wait_for_what_an_unwaited_piece_owes_finishes_it_first() {
        let fake = RefCell::new(Fake { unwaited: true, ..Fake::default() });
        fake.borrow_mut().writes.insert("draw", vec![(0x100, 7)]);
        let mut held = Held::default();
        held.push(1, Item::Segment("draw", vec![]));
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: draw", "finished", "q2: depth"]);
        assert_eq!((p.pieces, p.segments, p.waited.len()), (2, 2, 0));
        assert!(held.is_empty());
    }

    /// Nothing is owed that could meet the wait: the list is held as
    /// before, and runs (counted as having waited) once the value is there.
    #[test]
    fn a_wait_nothing_owed_meets_holds_its_queue() {
        let fake = RefCell::new(Fake { unwaited: true, ..Fake::default() });
        fake.borrow_mut().writes.insert("draw", vec![(0x200, 1)]);
        let mut held = Held::default();
        held.push(1, Item::Segment("draw", vec![]));
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        let p = pump(&mut held, &fake);
        // The piece's write was finished for the test, and did not meet it.
        assert_eq!(fake.borrow().log, ["q1: draw", "finished"]);
        assert_eq!((p.pieces, p.segments), (1, 1));
        assert!(held.holds_work(2));
        fake.borrow_mut().memory.insert(0x100, 7);
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: draw", "finished", "q2: depth"]);
        assert_eq!(p.waited.len(), 1);
    }

    /// A head whose wait does not hold is told what runs with it once it
    /// does: the piece gathered before it, itself, and the segments behind
    /// it up to the next one that waits.
    #[test]
    fn a_held_head_knows_what_runs_next() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("a", vec![]));
        held.push(2, Item::Segment("b", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("c", vec![]));
        held.push(2, Item::Segment("d", vec![ge(0x200, 1)]));
        held.push(2, Item::Segment("e", vec![]));
        pump(&mut held, &fake);
        // Asked twice, after the piece before it ran (: a segment's
        // waits are tested only once the earlier segments of its queue ran).
        assert_eq!(fake.borrow().next, [vec!["b", "c"], vec!["b", "c"]]);
        assert_eq!(fake.borrow().log, ["q2: a"]);
        // Held again with nothing gathered before it; a Signal ends the run.
        let mut held = Held::default();
        held.push(3, Item::Segment("f", vec![ge(0x100, 1)]));
        held.push(3, Item::Signal(5, 1));
        held.push(3, Item::Segment("g", vec![]));
        fake.borrow_mut().next.clear();
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().next, [["f"]]);
    }

    #[test]
    fn a_wait_that_holds_defers_nothing() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().memory.insert(0x100, 9);
        let mut held = Held::default();
        held.push(2, Item::Segment("a", vec![ge(0x100, 7)]));
        held.push(2, Item::Segment("b", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: a b"], "one piece");
        assert_eq!((p.pieces, p.waited.len()), (1, 0));
    }

    /// A list's second segment waits for a value the other queue writes
    /// after reading what the first segment wrote: the cut is what lets
    /// both make progress.
    #[test]
    fn chained_waits_across_two_queues() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.writes.insert("c1", vec![(0x10, 1)]);
            f.writes.insert("g1", vec![(0x20, 1)]);
            f.writes.insert("c2", vec![(0x30, 1)]);
        }
        let mut held = Held::default();
        // Compute: [wait 0x08][c1, writes 0x10][wait 0x20][c2, writes 0x30].
        held.push(2, Item::Segment("c1", vec![ge(0x08, 1)]));
        held.push(2, Item::Segment("c2", vec![ge(0x20, 1)]));
        // Graphics: [g0, writes 0x08], [wait 0x10][g1, writes 0x20], [wait 0x30][g2].
        held.push(1, Item::Segment("g0", vec![]));
        fake.borrow_mut().writes.insert("g0", vec![(0x08, 1)]);
        held.push(1, Item::Segment("g1", vec![ge(0x10, 1)]));
        held.push(1, Item::Segment("g2", vec![ge(0x30, 1)]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: g0", "q2: c1", "q1: g1", "q2: c2", "q1: g2"]);
        assert!(held.blocked(&|_, _| Some(0)).is_empty());
    }

    /// Order within a queue never changes: a later segment whose waits hold
    /// does not pass a held one.
    #[test]
    fn a_queue_keeps_its_order() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("first", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("second", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: first second"]);
    }

    /// A Signal behind held work is delivered after it: the title's fence
    /// (and its memory) does not move before the work ran.
    #[test]
    fn a_signal_waits_for_the_work_before_it() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("work", vec![ge(0x100, 1)]));
        held.push(2, Item::Signal(5, 3));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().fences.get(&5), None, "not signalled yet");
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: work", "signal 5 3", "q2: after"]);
    }

    #[test]
    fn a_fence_wait_holds_its_queue() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::FenceWait(5, 2));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        held.push(1, Item::Signal(5, 2));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["signal 5 2", "q2: after"]);
    }

    /// The frame ends with work held: it stays held (and is reported), and
    /// the next frame's write releases it.
    #[test]
    fn work_held_at_the_frames_end_stays_held() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("late", vec![ge(0x100, 2)]));
        held.push(2, Item::Signal(5, 1));
        pump(&mut held, &fake);
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        assert!(!held.is_empty());
        let blocked = held.blocked(&read);
        assert_eq!(blocked.len(), 1);
        assert_eq!((blocked[0].0, blocked[0].1, blocked[0].3.clone()), (2, 2, vec![ge(0x100, 2)]));
        fake.borrow_mut().memory.insert(0x100, 2);
        let p = pump(&mut held, &fake);
        assert_eq!(p.waited.len(), 1);
        assert!(held.is_empty());
        assert_eq!(fake.borrow().log, ["q2: late", "signal 5 1"]);
    }

    #[test]
    fn unknown_comparisons_are_counted_and_do_not_hold_work() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        let odd = ValueWait { address: 0x100, bytes: 4, comparison: 12, reference: 1, mask: 0xffff_ffff };
        held.push(2, Item::Segment("odd", vec![odd]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.segments, p.unknown), (1, 1));
    }

    #[test]
    fn the_valve_releases_only_old_heads() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("stuck", vec![ge(0x100, 1)]));
        assert!(held.force_older_than(Duration::from_secs(60)).is_empty());
        let forced = held.force_older_than(Duration::ZERO);
        assert_eq!(forced, [(2, vec![ge(0x100, 1)])]);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: stuck"]);
    }
}
