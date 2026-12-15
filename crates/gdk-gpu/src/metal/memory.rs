//! mac: title memory as Metal buffers, with no copy (`MACBOX_GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock, RwLock};

use super::Handle;

/// One wrapped range.
const NO_PAGE_ID: u32 = u32::MAX;

/// Whether large commits (`>= 64 MiB`) are split into `32 MiB` steps wrapped
/// without residency until GPU work first touches each step
/// (`MACBOX_METAL_LAZY_RESIDENCY=1`, default on). Keeps untouched pages of
/// large title commits out of Metal's wired residency set.
pub(crate) fn lazy_residency() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("MACBOX_METAL_LAZY_RESIDENCY")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
        if on {
            tracing::info!(
                min_mib = LAZY_MIN >> 20,
                step_mib = LAZY_STEP >> 20,
                "MACBOX_METAL_LAZY_RESIDENCY=1: wrapping large commits in 32 MiB lazy-resident steps"
            );
        }
        on
    })
}

const LAZY_MIN: usize = 64 << 20;
const LAZY_STEP: usize = 32 << 20;

#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (`NO_PAGE_ID`: none / not yet registered).
    pub(crate) id: AtomicU32,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// True while a canonical owned span in `SPANS` covers this wrap's virtual
    /// range so all translations inside it resolve to the span's single GPU VA.
    pub(crate) covered_by_owned_span: AtomicBool,
    /// True once `translate` or `span` handed out this wrap to GPU work
    /// other than a texture upload's detile, which only reads it once into
    /// a texture of ours: memory only detiled from stays evictable
    /// ([`evict_cold_unexposed_wraps`]).
    pub(crate) touched: AtomicBool,
    /// True once a texture upload's detile was handed this wrap: its memory
    /// may be read by GPU work in flight, which its release waits for.
    pub(crate) detiled: AtomicBool,
    /// Serializes first-use residency and page-table registration for lazy wraps.
    promotion: Option<Once>,
    /// Frame when this wrap or span was last returned to GPU work (for cold span eviction).
    pub(crate) last_used: AtomicU64,
}

impl Wrap {
    fn promote_if_lazy(&self, register: impl FnOnce()) {
        if let Some(promotion) = &self.promotion {
            promotion.call_once(register);
        }
    }

    #[inline]
    fn is_lazy(&self) -> bool {
        self.promotion.as_ref().is_some_and(|p| !p.is_completed())
    }

    #[inline]
    fn new_page_id(id: Option<u32>) -> AtomicU32 {
        AtomicU32::new(id.unwrap_or(NO_PAGE_ID))
    }

    #[inline]
    pub(crate) fn page_id(&self) -> Option<u32> {
        let v = self.id.load(Ordering::Acquire);
        (v != NO_PAGE_ID).then_some(v)
    }

    #[inline]
    fn set_page_id(&self, id: Option<u32>) {
        self.id.store(id.unwrap_or(NO_PAGE_ID), Ordering::Release);
    }
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// 64 KiB page-indexed 2-level directory paired with `BTreeMap<usize, Box<Wrap>>`
/// under the same `WRAPS` lock. Gives O(1) lookups for aligned 64 KiB+ wraps
/// (99%+ of XMem physical-page views) without traversing a 100K-node B-tree,
/// falling back to `map` only on sub-page multi-wrap collisions (`MULTI_PTR`).
const DIR_PAGE_SHIFT: usize = 16;
const DIR_CHUNK_SHIFT: usize = 10; // 1024 * 64 KiB = 64 MiB per chunk
const DIR_CHUNK_PAGES: usize = 1 << DIR_CHUNK_SHIFT;
const DIR_CHUNK_MASK: usize = DIR_CHUNK_PAGES - 1;
const MULTI_PTR: *const Wrap = 1 as *const Wrap;

#[derive(Clone, Copy)]
struct DirSlot {
    start: usize,
    ptr: *const Wrap,
}

impl DirSlot {
    const EMPTY: Self = Self { start: 0, ptr: std::ptr::null() };
}

// SAFETY: `DirSlot::ptr` only ever points to a live `Box<Wrap>` owned by
// `WrapsTable::map` under the same `WRAPS` `RwLock`, or is null / `MULTI_PTR`.
unsafe impl Send for DirSlot {}
unsafe impl Sync for DirSlot {}

struct DirChunk {
    slots: [DirSlot; DIR_CHUNK_PAGES],
    live: u16,
}

impl DirChunk {
    fn new_boxed() -> Box<Self> {
        Box::new(Self { slots: [DirSlot::EMPTY; DIR_CHUNK_PAGES], live: 0 })
    }
}

struct WrapsTable {
    map: BTreeMap<usize, Box<Wrap>>,
    dir: Option<crate::fx::FxHashMap<usize, Box<DirChunk>>>,
}

impl WrapsTable {
    const fn new() -> Self {
        Self { map: BTreeMap::new(), dir: None }
    }

    fn insert(&mut self, at: usize, w: Wrap) {
        let len = w.len;
        let boxed = Box::new(w);
        let raw: *const Wrap = &*boxed;
        if let Some(prev) = self.map.insert(at, boxed) {
            self.clear_dir(at, prev.len, &*prev as *const Wrap);
        }
        if len == 0 {
            return;
        }
        let p0 = at >> DIR_PAGE_SHIFT;
        let p1 = at.saturating_add(len - 1) >> DIR_PAGE_SHIFT;
        let dir = self.dir.get_or_insert_with(Default::default);
        let mut p = p0;
        while p <= p1 {
            let cid = p >> DIR_CHUNK_SHIFT;
            let chunk_end = (((cid + 1) << DIR_CHUNK_SHIFT) - 1).min(p1);
            let chunk = dir.entry(cid).or_insert_with(DirChunk::new_boxed);
            for page in p..=chunk_end {
                let slot = &mut chunk.slots[page & DIR_CHUNK_MASK];
                if slot.ptr.is_null() {
                    slot.start = at;
                    slot.ptr = raw;
                    chunk.live += 1;
                } else if slot.ptr != raw {
                    slot.start = 0;
                    slot.ptr = MULTI_PTR;
                }
            }
            p = chunk_end.saturating_add(1);
            if chunk_end == usize::MAX {
                break;
            }
        }
    }

    fn clear_dir(&mut self, start: usize, len: usize, raw: *const Wrap) {
        if len == 0 {
            return;
        }
        let Some(dir) = self.dir.as_mut() else { return };
        let p0 = start >> DIR_PAGE_SHIFT;
        let p1 = start.saturating_add(len - 1) >> DIR_PAGE_SHIFT;
        let mut p = p0;
        while p <= p1 {
            let cid = p >> DIR_CHUNK_SHIFT;
            let chunk_end = (((cid + 1) << DIR_CHUNK_SHIFT) - 1).min(p1);
            let mut empty = false;
            if let Some(chunk) = dir.get_mut(&cid) {
                for page in p..=chunk_end {
                    let slot = &mut chunk.slots[page & DIR_CHUNK_MASK];
                    if slot.ptr == raw {
                        *slot = DirSlot::EMPTY;
                        chunk.live = chunk.live.saturating_sub(1);
                    }
                }
                empty = chunk.live == 0;
            }
            if empty {
                dir.remove(&cid);
            }
            p = chunk_end.saturating_add(1);
            if chunk_end == usize::MAX {
                break;
            }
        }
    }

    fn remove(&mut self, start: &usize) -> Option<Wrap> {
        let boxed = self.map.remove(start)?;
        let raw: *const Wrap = &*boxed;
        let len = boxed.len;
        self.clear_dir(*start, len, raw);
        Some(*boxed)
    }

    #[inline]
    fn find_wrap(&self, va: usize) -> Option<(usize, &Wrap)> {
        let dir = self.dir.as_ref()?;
        let page = va >> DIR_PAGE_SHIFT;
        let chunk = dir.get(&(page >> DIR_CHUNK_SHIFT))?;
        let slot = chunk.slots[page & DIR_CHUNK_MASK];
        if slot.ptr.is_null() {
            return None;
        }
        if slot.ptr != MULTI_PTR {
            // SAFETY: `self` holds `WRAPS.read()` (or `&self`), and every non-null,
            // non-`MULTI_PTR` entry points to a live `Box<Wrap>` stored in `self.map`.
            let w = unsafe { &*slot.ptr };
            return (va >= slot.start && va - slot.start < w.len).then_some((slot.start, w));
        }
        let (&start, w) = self.map.range(..=va).next_back()?;
        (va - start < w.len).then_some((start, &**w))
    }

    #[inline]
    fn get_start(&self, at: usize) -> Option<&Wrap> {
        let (s, w) = self.find_wrap(at)?;
        (s == at).then_some(w)
    }
}

impl std::ops::Deref for WrapsTable {
    type Target = BTreeMap<usize, Box<Wrap>>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

/// Wraps by their start, paired with an O(1) 64 KiB page directory.
static WRAPS: RwLock<WrapsTable> = RwLock::new(WrapsTable::new());
/// CPU-only committed title ranges (`flags & 3 == 1` or `PAGE_GRAPHICS_NOACCESS`)
/// held back from eager `newBufferWithBytesNoCopy` wiring until GPU work actually
/// touches them (`MACBOX_METAL_LAZY_CPU_WRAPS=1`, default on). Each entry stores
/// `(len, mlocked)`.
static DEFERRED_WRAPS: RwLock<BTreeMap<usize, (usize, bool)>> = RwLock::new(BTreeMap::new());
static DEFERRED_COUNT: AtomicU64 = AtomicU64::new(0);
static DEFERRED_PROMOTED: AtomicU64 = AtomicU64::new(0);

fn lazy_cpu_wraps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("MACBOX_METAL_LAZY_CPU_WRAPS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
        if on {
            tracing::info!("MACBOX_METAL_LAZY_CPU_WRAPS=1: deferring Metal wiring of CPU-only XMem commits until GPU access");
        }
        on
    })
}

fn mlock_xmem() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_MLOCK_XMEM")
            .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        if on {
            tracing::info!(
                "MACBOX_MLOCK_XMEM=1: wiring deferred CPU-only XMem commits with mlock (headroom-capped)"
            );
        }
        on
    })
}

fn remove_deferred_in(map: &mut BTreeMap<usize, (usize, bool)>, at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len.max(1));
    let mut keys = Vec::new();
    if let Some((&s, &(l, _))) = map.range(..at).next_back()
        && s.saturating_add(l) > at
    {
        keys.push(s);
    }
    for (&s, _) in map.range(at..end) {
        keys.push(s);
    }
    let mut to_unlock = Vec::new();
    for k in keys {
        if let Some((l, true)) = map.remove(&k) {
            to_unlock.push((k, l));
        }
    }
    DEFERRED_COUNT.store(map.len() as u64, Ordering::Relaxed);
    to_unlock
}

fn take_deferred_covering(va: usize) -> Option<(usize, usize, bool)> {
    if DEFERRED_COUNT.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let chunk = split_chunk_bytes();
    let mut map = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let taken = take_deferred_covering_in(&mut map, va, chunk);
    DEFERRED_COUNT.store(map.len() as u64, Ordering::Relaxed);
    taken
}

/// Promotes any deferred or pressure-unwired range covering `va` back into
/// `WRAPS`. Called on GPU pointer-page bitmap misses before `learn_missed_pages`.
pub(crate) fn promote_deferred_at(va: u64) -> bool {
    if DEFERRED_COUNT.load(Ordering::Relaxed) != 0
        && let Some((ds, dl, locked)) = take_deferred_covering(va as usize)
    {
        DEFERRED_PROMOTED.fetch_add(1, Ordering::Relaxed);
        wrap_one(ds, dl);
        if locked && let Some(m) = super::metal() {
            m.munlock_range(ds, dl);
        }
        return true;
    }
    if COLD_OUT_COUNT.load(Ordering::Acquire) != 0 {
        let table = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        if let Some((_, w)) = table.find_wrap(va as usize) {
            ensure_resident(w.handle);
        }
    }
    false
}

/// [`take_deferred_covering`] on `map` with split chunk `chunk` (0: off).
fn take_deferred_covering_in(
    map: &mut BTreeMap<usize, (usize, bool)>,
    va: usize,
    chunk: usize,
) -> Option<(usize, usize, bool)> {
    let (&s, &(l, locked)) = map.range(..=va).next_back()?;
    let end = s.saturating_add(l);
    if va < end {
        map.remove(&s);
        // When `MACBOX_SPLIT_WRAPS_MB` is enabled and the deferred commit is larger
        // than one chunk (and 64 KiB aligned), promote only the aligned chunk
        // containing `va` and leave untouched prefix/suffix slices deferred so
        // they stay out of Metal's wired residency set.
        if splits_into_chunks(s, l, chunk) {
            let rel = (va - s) & !(chunk - 1);
            let cs = s.saturating_add(rel);
            let ce = cs.saturating_add(chunk).min(end);
            if cs > s {
                map.insert(s, (cs - s, locked));
            }
            if ce < end {
                map.insert(ce, (end - ce, locked));
            }
            return Some((cs, ce - cs, locked));
        }
        Some((s, l, locked))
    } else {
        None
    }
}

/// Records a CPU-only committed range `[at, at + len)` without wiring it into
/// Metal unless GPU work actually translates an address inside it. When
/// `MACBOX_MLOCK_XMEM=1`, pins the range in wired physical RAM via `mlock`
/// (subject to the bridge's host headroom cap) so macOS cannot compress or
/// swap it.
pub(crate) fn defer_wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else {
        return;
    };
    if len == 0 {
        return;
    }
    if !lazy_cpu_wraps() {
        wrap(at, len);
        return;
    }
    let to_unlock = {
        let mut map = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let removed = remove_deferred_in(&mut map, at, len);
        map.insert(at, (len, false));
        DEFERRED_COUNT.store(map.len() as u64, Ordering::Relaxed);
        removed
    };
    // Promotion may wrap only one chunk of it (`take_deferred_covering`):
    // keep the whole length so `unwrap(at, 0)` still covers every piece.
    let mut splits = SPLITS.lock().unwrap_or_else(|e| e.into_inner());
    record_split(&mut splits, at, len, split_chunk_bytes());
    drop(splits);
    for (s, l) in to_unlock {
        m.munlock_range(s, l);
    }
    if mlock_xmem() && m.mlock_range(at, len) {
        let still_present = {
            let mut map = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = map.get_mut(&at)
                && entry.0 == len
            {
                entry.1 = true;
                true
            } else {
                false
            }
        };
        if !still_present {
            m.munlock_range(at, len);
        }
    }
}
/// Ranges asked for that ran past their wrap, and lookups that found none.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Incremented whenever any touched wrap or span is removed/replaced; paired
/// with [`REMOVED_RING`] so `queue::pump` skips `stream.resolved` unless one
/// of the segment's own `wrap_id`s was removed.
static UNMAP_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Incremented whenever a new wrap lands immediately adjacent to a touched wrap
/// (only segments with a clipped root view or miss care).
static GROW_EPOCH: AtomicU64 = AtomicU64::new(1);

const REMOVED_RING_LEN: usize = 8192;

struct RemovedRing {
    epoch: u64,
    entries: [(u64, u64); REMOVED_RING_LEN],
}

static REMOVED_RING: RwLock<RemovedRing> = RwLock::new(RemovedRing {
    epoch: 1,
    entries: [(0, 0); REMOVED_RING_LEN],
});

struct GrowRing {
    epoch: u64,
    entries: [(u64, usize); REMOVED_RING_LEN],
}

static GROW_RING: RwLock<GrowRing> = RwLock::new(GrowRing {
    epoch: 1,
    entries: [(0, 0); REMOVED_RING_LEN],
});

fn note_grown_wrap(at: usize) {
    let mut ring = GROW_RING.write().unwrap_or_else(|e| e.into_inner());
    ring.epoch = ring.epoch.wrapping_add(1);
    let slot = (ring.epoch as usize) & (REMOVED_RING_LEN - 1);
    ring.entries[slot] = (ring.epoch, at);
    GROW_EPOCH.store(ring.epoch, Ordering::Release);
}

fn note_removed_wraps(wrap_ids: &[u64]) {
    if wrap_ids.is_empty() {
        return;
    }
    let mut ring = REMOVED_RING.write().unwrap_or_else(|e| e.into_inner());
    for &wid in wrap_ids {
        ring.epoch = ring.epoch.wrapping_add(1);
        let slot = (ring.epoch as usize) & (REMOVED_RING_LEN - 1);
        ring.entries[slot] = (ring.epoch, wid);
    }
    UNMAP_EPOCH.store(ring.epoch, Ordering::Release);
}

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// Current `unmap_epoch` for fast intra-guard / intra-command cache validation.
#[inline]
pub(crate) fn unmap_epoch() -> u64 {
    UNMAP_EPOCH.load(Ordering::Acquire)
}

/// Current `(unmap_epoch, grow_epoch)` snapshot for segment validation and
/// recording caches.
pub(crate) fn epochs() -> (u64, u64) {
    (UNMAP_EPOCH.load(Ordering::Acquire), GROW_EPOCH.load(Ordering::Acquire))
}

/// Returns `true` if every wrap/span recorded in `pins` at `(unmap_epoch,
/// grow_epoch)` is still valid and unchanged so `queue::pump` can skip
/// re-resolving the segment's stream.
pub(crate) fn segment_valid(pins: &Pins, unmap_epoch: u64, grow_epoch: u64) -> bool {
    if unmap_epoch == 0 || pins.had_miss {
        return false;
    }
    if !pins.short_root_ends.is_empty() {
        let cur_grow = GROW_EPOCH.load(Ordering::Acquire);
        if cur_grow != grow_epoch {
            if cur_grow.saturating_sub(grow_epoch) > REMOVED_RING_LEN as u64 {
                return false;
            }
            let ring = GROW_RING.read().unwrap_or_else(|e| e.into_inner());
            if ring.epoch.saturating_sub(grow_epoch) > REMOVED_RING_LEN as u64 {
                return false;
            }
            for e in (grow_epoch + 1)..=ring.epoch {
                let (ep, at) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
                if ep != e || pins.short_root_ends.contains(&at) {
                    return false;
                }
            }
        }
    }
    let cur = UNMAP_EPOCH.load(Ordering::Acquire);
    if cur == unmap_epoch {
        return true;
    }
    if cur.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    let ring = REMOVED_RING.read().unwrap_or_else(|e| e.into_inner());
    if ring.epoch.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    for e in (unmap_epoch + 1)..=ring.epoch {
        let (ep, wid) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
        if ep != e || pins.wrap_ids.contains(&wid) {
            return false;
        }
    }
    true
}

/// Returns `true` if every wrap/span recorded in `pins` at or after
/// `unmap_epoch` is still live (not removed/replaced in `REMOVED_RING`).
/// Callers must hold `BUILDING.read()` so no concurrent `unwrap` /
/// `evict_cold_spans` can remove a pinned wrap between this check and
/// `queue::enqueue_submit`.
pub(crate) fn pins_valid(pins: &[Pins], unmap_epoch: u64) -> bool {
    if pins.is_empty() {
        return true;
    }
    if unmap_epoch == 0 {
        return false;
    }
    let cur = UNMAP_EPOCH.load(Ordering::Acquire);
    if cur == unmap_epoch {
        return true;
    }
    if cur.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    let ring = REMOVED_RING.read().unwrap_or_else(|e| e.into_inner());
    if ring.epoch.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    for e in (unmap_epoch + 1)..=ring.epoch {
        let (ep, wid) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
        if ep != e || pins.iter().any(|p| p.wrap_ids.contains(&wid)) {
            return false;
        }
    }
    true
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

#[inline]
fn touch_used(w: &Wrap) {
    let f = crate::frame::current();
    if w.last_used.load(Ordering::Relaxed) != f {
        w.last_used.store(f, Ordering::Relaxed);
    }
}

/// Synchronized lazy residency promotion for `MetalPhysicalHeap` backing chunks
/// allocated with `new_buffer_on_demand(.., true)`: multiple `wrap_slice` views share one
/// chunk handle, so promotion happens once atomically on first GPU use.
///
/// Each entry also holds the chunk's GPU range (`gpu`, `len`): the page table
/// names a slice by GPU address alone ([`promote_lazy_phys_gpu`]).
static LAZY_PHYS: Mutex<Option<std::collections::HashMap<Handle, (std::sync::Arc<Once>, u64, u64)>>> = Mutex::new(None);
static LAZY_PHYS_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn register_lazy_phys_handle(handle: Handle, gpu: u64, len: u64) {
    let mut guard = LAZY_PHYS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    if map.insert(handle, (std::sync::Arc::new(Once::new()), gpu, len)).is_none() {
        LAZY_PHYS_COUNT.fetch_add(1, Ordering::Release);
    }
}

pub(crate) fn unregister_lazy_phys_handle(handle: Handle) {
    if LAZY_PHYS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = LAZY_PHYS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut()
        && map.remove(&handle).is_some()
    {
        LAZY_PHYS_COUNT.fetch_sub(1, Ordering::Release);
    }
}

/// Whether `handle` is a lazy section that no GPU work has made resident yet.
#[cfg(test)]
fn lazy_phys_pending(handle: Handle) -> bool {
    LAZY_PHYS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&handle))
}

#[inline]
pub(crate) fn promote_lazy_phys_handle(handle: Handle) {
    if LAZY_PHYS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let once = {
        let guard = LAZY_PHYS.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|m| m.get(&handle).map(|e| e.0.clone()))
    };
    if let Some(once) = once {
        promote_lazy_phys_once(handle, &once);
    }
}

fn promote_lazy_phys_once(handle: Handle, once: &Once) {
    once.call_once(|| {
        if let Some(m) = super::metal() {
            m.set_resident(handle, true);
        }
        unregister_lazy_phys_handle(handle);
    });
}

/// [`promote_lazy_phys_handle`] for the lazy chunk holding GPU address `gpu`,
/// if one does: what `pages` calls before its tables name a slice, as a
/// shader that follows a title pointer through them reads the chunk without
/// any translation (`place_in`) having seen it. Takes neither `WRAPS` nor
/// `pages`' own lock, so it may be called under either.
pub(crate) fn promote_lazy_phys_gpu(gpu: u64) {
    if LAZY_PHYS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let found = {
        let guard = LAZY_PHYS.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .and_then(|m| m.iter().find(|(_, e)| (e.1..e.1.saturating_add(e.2)).contains(&gpu)).map(|(&h, e)| (h, e.0.clone())))
    };
    if let Some((handle, once)) = found {
        promote_lazy_phys_once(handle, &once);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed);
        if n < 4 {
            tracing::info!(
                gpu = format_args!("{gpu:#x}"),
                section = handle,
                "metal: a page-table cover names a lazy physical section no translation made resident; made resident"
            );
        }
    }
}

fn place_in(start: usize, w: &Wrap, va: usize) -> Place {
    place_in_as(start, w, va, true)
}

/// [`place_in`], marking the wrap touched only for a `view` (not a detile).
fn place_in_as(start: usize, w: &Wrap, va: usize, view: bool) -> Place {
    let offset = va - start;
    if view {
        if !w.touched.load(Ordering::Relaxed) {
            w.touched.store(true, Ordering::Release);
        }
    } else if !w.detiled.load(Ordering::Relaxed) {
        w.detiled.store(true, Ordering::Release);
    }
    if !w.owned {
        promote_lazy_phys_handle(w.handle);
    }
    w.promote_if_lazy(|| {
        if let Some(m) = super::metal() {
            m.set_resident(w.handle, true);
        }
        if w.page_id().is_none()
            && let Some(id) = super::pages::added(start as u64, w.len as u64, w.gpu)
        {
            w.set_page_id(Some(id));
        }
    });
    touch_used(w);
    Place {
        handle: w.handle,
        offset: (w.base_offset + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w.gpu + offset as u64,
        left: w.len - offset,
        id: w.page_id(),
        wrap_id: w.wrap_id,
    }
}

fn find(table: &WrapsTable, va: usize) -> Option<Place> {
    let (start, w) = table.find_wrap(va)?;
    Some(place_in(start, w, va))
}

/// [`find`] for a texture upload's detile, leaving the wrap untouched.
fn find_for_detile(table: &WrapsTable, va: usize) -> Option<Place> {
    let (start, w) = table.find_wrap(va)?;
    if w.covered_by_owned_span.load(Ordering::Acquire) {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(sp) = find_owned_span(&spans, va, 1) {
            return Some(sp);
        }
    }
    Some(place_in_as(start, w, va, false))
}

/// Returns the exclusive end address of the live wrap containing `at`, if any.
/// Used by descriptor-heap sync to avoid per-page `VirtualQuery` syscalls when
/// write-watch page protections split an `XMemVirtualAlloc` region into 64 KiB
/// fragments.
pub(crate) fn wrapped_run_end(at: usize) -> Option<usize> {
    let table = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (start, w) = table.find_wrap(at)?;
    Some(start.saturating_add(w.len))
}

/// The first address in `[va, va + len)` no wrap holds, found by walking from
/// the wrap holding `va` to the wrap that starts where it ends, and so on;
/// `None` where wraps hold all of it. Where a view of the range is cut short,
/// this is the page a wrap must arrive on for the view to be made whole.
pub(crate) fn first_gap(va: u64, len: u64) -> Option<u64> {
    let table = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let end = va.saturating_add(len);
    let mut at = va;
    while at < end {
        match table.find_wrap(at as usize) {
            Some((start, w)) => at = (start + w.len) as u64,
            None => return Some(at),
        }
    }
    None
}

/// A live wrap near an address no wrap holds: its start, its length, and the
/// gap in bytes between it and that address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Neighbour {
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) distance: usize,
}

/// The nearest live wraps wholly below and wholly above `va` (diagnostics for
/// views refused outside any wrap).
pub(crate) fn wrap_neighbours(va: usize) -> (Option<Neighbour>, Option<Neighbour>) {
    neighbours_in(&WRAPS.read().unwrap_or_else(|e| e.into_inner()), va)
}

fn neighbours_in(map: &BTreeMap<usize, Box<Wrap>>, va: usize) -> (Option<Neighbour>, Option<Neighbour>) {
    let below = map.range(..=va).next_back().map(|(&base, w)| Neighbour {
        base,
        len: w.len,
        distance: va.saturating_sub(base.saturating_add(w.len)),
    });
    let above = va
        .checked_add(1)
        .and_then(|next| map.range(next..).next())
        .map(|(&base, w)| Neighbour { base, len: w.len, distance: base - va });
    (below, above)
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or a 16–32 MiB
/// aligned window, stopping at any unmapped gap) and ensures the span has a
/// heap pair slot (`Place::id`).
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    const CHUNK: u64 = 64 << 20;
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = match buf {
        Some((start, len)) => (start as usize, start.saturating_add(len) as usize),
        None => {
            let lo = va & !(CHUNK - 1);
            (lo as usize, lo.saturating_add(2 * CHUNK) as usize)
        }
    };
    let va_u = va as usize;
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (first, w) = match map.find_wrap(va_u) {
        Some((s, w)) => (s, w),
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            return None;
        }
    };
    let first_end = first + w.len;
    let covered = w.covered_by_owned_span.load(Ordering::Acquire);
    let mut side_effects = SpanSideEffects::default();
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it, and no owned span covers it. Use its existing wrap +
    // page-table pair directly.
    let (found, short_root_end) = if !covered && (first_end >= hi_limit || map.get_start(first_end).is_none()) {
        (Some(place_in(first, w, va_u)), (first_end < hi_limit).then_some(first_end))
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), sw)| {
                    s + l > va_u
                        && (!covered || sw.owned)
                        && sw.page_id().is_some()
                        && (s + l >= hi_limit || map.get_start(s + l).is_none())
                })
                .map(|(&(s, l), sw)| {
                    touch_used(sw);
                    let offset = va_u - s;
                    (
                        Place {
                            handle: sw.handle,
                            offset: (sw.base_offset + offset) as u64,
                            wrap_offset: offset as u64,
                            gpu: sw.gpu + offset as u64,
                            left: sw.len - offset,
                            id: sw.page_id(),
                            wrap_id: sw.wrap_id,
                        },
                        (s + l < hi_limit).then_some(s + l),
                    )
                })
        };
        if let Some((p, short_end)) = fast_span {
            (Some(p), short_end)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next) = map.get_start(run_end) else { break };
                run_end += next.len;
            }
            let short_end = (run_end < hi_limit).then_some(run_end);
            let (sp, fx) = span_for_root_view(&map, va_u, first, run_end, lo_limit);
            side_effects = fx;
            (sp.or_else(|| Some(place_in(first, w, va_u))), short_end)
        }
    };
    if let Some(end) = short_root_end {
        note_short_root(end);
    }
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        // A root view's reads have no known end: mark its first page and ensure residency.
        note_page_used(va, 1);
        ensure_resident(p.handle);
    }
    drop(map);
    apply_span_side_effects(side_effects);
    found
}

#[derive(Default)]
struct SpanSideEffects {
    superseded_wrap_ids: Vec<u64>,
    retired_wraps: Vec<Wrap>,
    deferred_ids: Vec<u32>,
}

fn apply_span_side_effects(effects: SpanSideEffects) {
    if !effects.superseded_wrap_ids.is_empty() {
        crate::descriptor::metal::remirror_uses(&effects.superseded_wrap_ids);
    }
    for w in &effects.retired_wraps {
        bury_wrap(w);
    }
    if !effects.deferred_ids.is_empty() {
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&effects.deferred_ids);
        } else {
            DEFERRED_IDS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_back((token, effects.deferred_ids));
        }
    }
}

/// Returns the canonical owned span in `spans` covering `[va, va + len)`, if any.
fn find_owned_span(spans: &BTreeMap<(usize, usize), Wrap>, va: usize, len: usize) -> Option<Place> {
    let end = va.checked_add(len.max(1))?;
    let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
    if end.saturating_sub(va) > max_len {
        return None;
    }
    let lowest = end.saturating_sub(max_len);
    let (&(start, _), w) = spans
        .range((lowest, 0)..=(va, usize::MAX))
        .rev()
        .find(|&(&(s, l), w)| w.owned && s + l >= end)?;
    touch_used(w);
    let offset = va - start;
    Some(Place {
        handle: w.handle,
        offset: (w.base_offset + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w.gpu + offset as u64,
        left: w.len - offset,
        id: w.page_id(),
        wrap_id: w.wrap_id,
    })
}

/// Creates and publishes a single canonical, non-overlapping owned `MTLBuffer`
/// span covering `[init_start, init_end)` (merging any overlapping owned spans
/// so Apple Silicon never sees two distinct GPU VAs aliasing the same physical
/// pages). Caller holds `WRAPS.read()` and must run [`apply_span_side_effects`]
/// on the returned [`SpanSideEffects`] *after* dropping `WRAPS.read()`.
fn publish_owned_span(
    map: &BTreeMap<usize, Box<Wrap>>,
    va: usize,
    orig_start: usize,
    orig_end: usize,
    init_start: usize,
    init_end: usize,
) -> (Option<Place>, SpanSideEffects) {
    let Some(m) = super::metal() else {
        return (None, SpanSideEffects::default());
    };
    let mut run_start = init_start;
    let mut run_end = init_end;
    let mut forced_merge = false;
    let req_len = orig_end.saturating_sub(va).max(1);
    loop {
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = find_owned_span(&spans, va, req_len) {
                return (Some(p), SpanSideEffects::default());
            }
            loop {
                let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
                let lo = run_start.saturating_sub(max_len);
                let mut next_start = run_start;
                let mut next_end = run_end;
                for (&(s, l), w) in spans.range((lo, 0)..(run_end, 0)) {
                    if w.owned && s + l > run_start && s < run_end {
                        next_start = next_start.min(s);
                        next_end = next_end.max(s + l);
                        forced_merge = true;
                    }
                }
                if next_start == run_start && next_end == run_end {
                    break;
                }
                run_start = next_start;
                run_end = next_end;
            }
        }
        // Verify contiguous wraps in `map` cover `[run_start, run_end)`.
        let mut cur = run_start;
        while cur < run_end {
            let Some(cw) = map.get(&cur) else { break };
            if !cw.touched.load(Ordering::Relaxed) {
                cw.touched.store(true, Ordering::Release);
            }
            cur += cw.len;
        }
        if cur != run_end {
            if !forced_merge && (run_start, run_end) != (orig_start, orig_end) {
                run_start = orig_start;
                run_end = orig_end;
            } else {
                return (None, SpanSideEffects::default());
            }
        }
        let mut run_len = run_end - run_start;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if !forced_merge && (run_start, run_end) != (orig_start, orig_end) => {
                run_start = orig_start;
                run_end = orig_end;
                run_len = run_end - run_start;
                match wrap_writable(m, run_start, run_len) {
                    Some(made) => made,
                    None => return (None, SpanSideEffects::default()),
                }
            }
            None => return (None, SpanSideEffects::default()),
        };
        let now = crate::frame::current();
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_owned_span(&spans, va, req_len) {
            drop(spans);
            m.release(made.handle);
            return (Some(p), SpanSideEffects::default());
        }
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let lo = run_start.saturating_sub(max_len);
        let mut need_expand = false;
        let mut overlapping_keys: Vec<(usize, usize)> = Vec::new();
        for (&(s, l), w) in spans.range((lo, 0)..(run_end, 0)) {
            if s + l > run_start && s < run_end {
                if w.owned && (s < run_start || s + l > run_end) {
                    run_start = run_start.min(s);
                    run_end = run_end.max(s + l);
                    forced_merge = true;
                    need_expand = true;
                }
                overlapping_keys.push((s, l));
            }
        }
        if need_expand {
            drop(spans);
            m.release(made.handle);
            continue;
        }
        let mut effects = SpanSideEffects::default();
        let removed_any = !overlapping_keys.is_empty();
        let mut retire_owned_ids: Vec<(u32, usize, usize)> = Vec::new();
        for key in overlapping_keys {
            if let Some(old) = spans.remove(&key) {
                effects.superseded_wrap_ids.push(old.wrap_id);
                if old.owned {
                    if let Some(old_id) = old.page_id() {
                        retire_owned_ids.push((old_id, key.0, key.1));
                    }
                    effects.retired_wraps.push(old);
                } else if let Some(old_id) = old.page_id()
                    && super::pages::unmap_pair(old_id)
                {
                    effects.deferred_ids.push(old_id);
                }
            }
        }
        let retire_ids_only: Vec<u32> = retire_owned_ids.iter().map(|&(id, _, _)| id).collect();
        let (pid, retired_page_ids) =
            super::pages::take_over_pages(run_start as u64, run_len as u64, made.gpu, &retire_ids_only);
        effects.deferred_ids.extend(retired_page_ids);
        if pid.is_none() {
            for (old_id, os, ol) in retire_owned_ids {
                let (live, _) = super::pages::unmap(old_id, os as u64, ol as u64, |lo, hi| {
                    most_of(map, lo as usize, hi as usize)
                });
                if live {
                    effects.deferred_ids.push(old_id);
                }
            }
        }
        let wrap_id = next_wrap_id();
        let wrap = Wrap {
            len: run_len,
            handle: made.handle,
            base_offset: 0,
            gpu: made.gpu,
            id: Wrap::new_page_id(pid),
            wrap_id,
            owned: true,
            covered_by_owned_span: AtomicBool::new(false),
            touched: AtomicBool::new(true),
            detiled: AtomicBool::new(false),
            promotion: None,
            last_used: AtomicU64::new(now),
        };
        let offset = va - run_start;
        let place = Place {
            handle: made.handle,
            offset: offset as u64,
            wrap_offset: offset as u64,
            gpu: made.gpu + offset as u64,
            left: run_len - offset,
            id: pid,
            wrap_id,
        };
        spans.insert((run_start, run_len), wrap);
        if removed_any {
            let new_max = spans.keys().map(|&(_, l)| l as u64).max().unwrap_or(0);
            SPAN_MAX.store(new_max, Ordering::Relaxed);
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
        }
        for (_, cw) in map.range(run_start..run_end) {
            cw.covered_by_owned_span.store(true, Ordering::Release);
            effects.superseded_wrap_ids.push(cw.wrap_id);
        }
        for &wid in &effects.superseded_wrap_ids {
            crate::descriptor::metal::mark_wrap_dead(wid);
        }
        note_removed_wraps(&effects.superseded_wrap_ids);
        return (Some(place), effects);
    }
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. When the required run crosses
/// physical-heap sections (`!same_section` on `!owned` slices), coalesces
/// across an aligned 8 MiB chunk so adjacent buffers share one `MTLBuffer`.
/// Under `WRAPS`' read lock (`map`).
fn span_for_root_view(
    map: &BTreeMap<usize, Box<Wrap>>,
    va: usize,
    first: usize,
    run_end: usize,
    lo_limit: usize,
) -> (Option<Place>, SpanSideEffects) {
    const ROOT_COALESCE: usize = 8 << 20;
    let place_of = |start: usize, w: &Wrap| {
        touch_used(w);
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.page_id(),
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.page_id().is_some() {
                return (Some(place_of(key.0, w)), SpanSideEffects::default());
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.page_id().is_none() {
                w.set_page_id(super::pages::add_pair(w.gpu, w.len as u64));
            }
            return (Some(place_of(key.0, w)), SpanSideEffects::default());
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let mut run_start = first;
    while run_start > lo_limit {
        let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
        if prev_start + prev.len != run_start || prev_start < lo_limit {
            break;
        }
        run_start = prev_start;
    }
    let Some(first_wrap) = map.get(&run_start) else {
        return (None, SpanSideEffects::default());
    };
    if !first_wrap.touched.load(Ordering::Relaxed) {
        first_wrap.touched.store(true, Ordering::Release);
    }
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = !first_wrap.covered_by_owned_span.load(Ordering::Acquire);
    let mut all_slices = !first_wrap.owned;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        if next.owned {
            all_slices = false;
        }
        if next.covered_by_owned_span.load(Ordering::Acquire) || next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let orig_start = run_start;
    let orig_end = cur;
    if cur <= va {
        return (None, SpanSideEffects::default());
    }
    if !same_section {
        // If we already must make an owned `MTLBuffer` wrap across physical-page
        // slices, coalesce across the aligned 8 MiB chunk (stopping at gaps or
        // non-slice wraps) so adjacent buffers share one residency allocation.
        if all_slices && cur.saturating_sub(run_start) < ROOT_COALESCE {
            let chunk_lo = run_start & !(ROOT_COALESCE - 1);
            let chunk_hi = chunk_lo.saturating_add(ROOT_COALESCE).max(cur);
            while run_start > chunk_lo {
                let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
                if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                    break;
                }
                if !prev.touched.load(Ordering::Relaxed) {
                    prev.touched.store(true, Ordering::Release);
                }
                run_start = prev_start;
            }
            while cur < chunk_hi {
                let Some(next) = map.get(&cur) else { break };
                if next.owned || cur.saturating_add(next.len) > chunk_hi {
                    break;
                }
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                cur += next.len;
            }
        }
        return publish_owned_span(map, va, orig_start, orig_end, run_start, cur);
    }
    let run_len = cur - run_start;
    let now = crate::frame::current();
    // Unlike `translate_checked`, nothing here has been through `place_in`,
    // so a lazy section may still be outside the residency set. Once, before
    // the span is published: cache hits then reuse it as it is.
    promote_lazy_phys_handle(first_handle);
    let wrap = Wrap {
        len: run_len,
        handle: first_handle,
        base_offset: first_base,
        gpu: first_gpu,
        id: Wrap::new_page_id(None),
        wrap_id: next_wrap_id(),
        owned: false,
        covered_by_owned_span: AtomicBool::new(false),
        touched: AtomicBool::new(true),
        detiled: AtomicBool::new(false),
        promotion: None,
        last_used: AtomicU64::new(now),
    };
    let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
    if map.range(run_start..cur).any(|(_, cw)| cw.covered_by_owned_span.load(Ordering::Acquire)) {
        drop(spans);
        return publish_owned_span(map, va, orig_start, orig_end, run_start, cur);
    }
    if let Some(key) = find_key(&spans, cur) {
        let w = spans.get_mut(&key).unwrap();
        if w.page_id().is_none() {
            w.set_page_id(super::pages::add_pair(w.gpu, w.len as u64));
        }
        (Some(place_of(key.0, w)), SpanSideEffects::default())
    } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
        if w.page_id().is_none() {
            w.set_page_id(super::pages::add_pair(w.gpu, w.len as u64));
        }
        (Some(place_of(run_start, w)), SpanSideEffects::default())
    } else {
        wrap.set_page_id(super::pages::add_pair(wrap.gpu, run_len as u64));
        SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
        let p = place_of(run_start, &wrap);
        spans.insert((run_start, run_len), wrap);
        (Some(p), SpanSideEffects::default())
    }
}

/// Selects spans eligible for background eviction:
/// 1. Any span strictly contained inside another span in `entries` once unused
///    for at least 4 frames (owned) or 30 frames (virtual).
/// 2. Cold owned spans unused for at least `min_age` frames when total
///    remaining owned spans exceed `owned_bytes_limit` or `owned_count_limit`.
///
/// `is_pinned` names spans a live descriptor still uses. They are never
/// picked, so they cannot spend `max_evict` on calls that cannot evict them.
/// They still count as live owned bytes and entries.
fn select_evictable_spans(
    entries: &[(usize, usize, bool, u64)],
    frame: u64,
    min_age: u64,
    owned_bytes_limit: u64,
    owned_count_limit: usize,
    max_evict: usize,
    is_pinned: &mut dyn FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    if entries.is_empty() || max_evict == 0 {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, usize, bool, u64)> = entries.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut live_owned: Vec<(u64, usize, usize)> = Vec::new();
    let mut owned_bytes = 0u64;
    let mut max_end = 0usize;
    for &(s, l, owned, last_used) in &sorted {
        let end = s.saturating_add(l);
        let age = frame.saturating_sub(last_used);
        if end <= max_end && age >= if owned { 4 } else { 30 } && out.len() < max_evict && !is_pinned(s, l) {
            out.push((s, l));
            continue;
        }
        if end > max_end {
            max_end = end;
        }
        if owned {
            owned_bytes = owned_bytes.saturating_add(l as u64);
            live_owned.push((last_used, s, l));
        }
    }
    if out.len() < max_evict && (owned_bytes > owned_bytes_limit || live_owned.len() > owned_count_limit) {
        live_owned.sort_unstable_by_key(|&(lu, _, _)| lu);
        let mut rem_count = live_owned.len();
        for (lu, s, l) in live_owned {
            if out.len() >= max_evict || (owned_bytes <= owned_bytes_limit && rem_count <= owned_count_limit) {
                break;
            }
            if frame.saturating_sub(lu) >= min_age && !is_pinned(s, l) {
                out.push((s, l));
                owned_bytes = owned_bytes.saturating_sub(l as u64);
                rem_count -= 1;
            }
        }
    }
    out
}

/// Evicts subsumed and cold owned spans that have no live descriptor-heap uses,
/// keeping `MTLResidencySet` bounded during long streaming / driving sessions
/// without ever invalidating active descriptor slots. Filters out
/// descriptor-heap-pinned spans before applying `MAX_EVICT` so long-lived
/// `spans_buf` cannot head-of-line block eviction of cold `spans_root`.
fn evict_cold_spans(frame: u64) {
    const OWNED_BYTES_LIMIT: u64 = 16 << 20;
    const OWNED_COUNT_LIMIT: usize = 24;
    // Cap per-pass evictions so `BUILDING.write()` never stalls descriptor sync
    // or submission threads for tens of milliseconds during fast streaming.
    const MAX_EVICT: usize = 32;
    let pressure = super::texture::under_memory_pressure();
    let ws = super::working_set();
    let low_mem = ws > 0 && ws <= (12 << 30);
    let raw_snap: Vec<(usize, usize, bool, u64, u64)> = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if spans.is_empty() {
            return;
        }
        spans
            .iter()
            .map(|(&(s, l), w)| (s, l, w.owned, w.last_used.load(Ordering::Relaxed), w.wrap_id))
            .collect()
    };
    let mut snap: Vec<(usize, usize, bool, u64)> = Vec::with_capacity(raw_snap.len());
    let mut pinned: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for (s, l, owned, lu, wid) in raw_snap {
        if crate::descriptor::metal::has_live_uses(wid) {
            pinned.insert((s, l));
        }
        snap.push((s, l, owned, lu));
    }
    let owned_cnt = snap.iter().filter(|x| x.2).count();
    let min_age = if low_mem || pressure {
        15
    } else if owned_cnt > 128 {
        30
    } else {
        60
    };
    let mut is_pinned = |s: usize, l: usize| pinned.contains(&(s, l));
    let candidates = select_evictable_spans(
        &snap,
        frame,
        min_age,
        OWNED_BYTES_LIMIT,
        OWNED_COUNT_LIMIT,
        MAX_EVICT,
        &mut is_pinned,
    );
    if candidates.is_empty() {
        return;
    }
    let mut retired: Vec<Wrap> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut owned_unmapped_ids: Vec<u32> = Vec::new();
    let mut views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>> = Vec::new();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    {
        // Lock order: `BUILDING.write` -> `WRAPS.read` -> `SPANS.write` -> `descriptor::metal`.
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        for key in candidates {
            let Some(w) = spans.get(&key) else { continue };
            let req_age = if w.owned { 4 } else { 30 };
            if frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) < req_age {
                continue;
            }
            if crate::descriptor::metal::has_live_uses(w.wrap_id) {
                continue;
            }
            if let Some(w) = spans.remove(&key) {
                views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    let (s, l) = key;
                    for (_, cw) in map.range(s..s + l) {
                        cw.covered_by_owned_span.store(false, Ordering::Release);
                        crate::descriptor::metal::unmark_wrap_dead(cw.wrap_id);
                    }
                    if let Some(id) = w.page_id() {
                        let (live, _) = super::pages::unmap(id, s as u64, l as u64, |lo, hi| {
                            most_of(&map.map, lo as usize, hi as usize)
                        });
                        if live {
                            owned_unmapped_ids.push(id);
                        }
                    }
                    removed_wrap_ids.push(w.wrap_id);
                    retired.push(w);
                } else {
                    if let Some(id) = w.page_id() {
                        ids.push(id);
                    }
                    removed_wrap_ids.push(w.wrap_id);
                }
            }
        }
        if !retired.is_empty() || !ids.is_empty() || !owned_unmapped_ids.is_empty() {
            let new_max = spans.keys().map(|&(_, l)| l as u64).max().unwrap_or(0);
            SPAN_MAX.store(new_max, Ordering::Relaxed);
        }
        note_removed_wraps(&removed_wrap_ids);
    }
    drop(views);
    for w in &retired {
        bury_wrap(w);
    }
    if !owned_unmapped_ids.is_empty() {
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&owned_unmapped_ids);
        } else {
            DEFERRED_IDS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_back((token, owned_unmapped_ids));
        }
    }
    if !ids.is_empty() {
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            let live: Vec<u32> = ids.into_iter().filter(|&id| super::pages::unmap_pair(id)).collect();
            super::pages::free_ids(&live);
        } else {
            DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, ids));
        }
    }
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

const WRAP_CACHE_SETS: usize = 256;

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    stamp: u64,
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
    is_single: bool,
}

impl CachedWrap {
    const EMPTY: Self = Self {
        stamp: 0,
        start: 0,
        end: 0,
        base_offset: 0,
        base_gpu: 0,
        handle: 0,
        id: None,
        wrap_id: 0,
        is_single: false,
    };

    #[inline]
    fn lookup(&self, stamp: u64, va: u64, end_need: u64) -> Option<(Place, bool)> {
        if self.stamp == stamp && va >= self.start && end_need <= self.end {
            let d = va - self.start;
            Some((
                Place {
                    handle: self.handle,
                    offset: self.base_offset + d,
                    wrap_offset: d,
                    gpu: self.base_gpu + d,
                    left: (self.end - va) as usize,
                    id: self.id,
                    wrap_id: self.wrap_id,
                },
                self.is_single,
            ))
        } else {
            None
        }
    }
}

struct WrapCache {
    active: u32,
    stamp: u64,
    epoch: u64,
    frame: u64,
    mru: CachedWrap,
    sets: [[CachedWrap; 2]; WRAP_CACHE_SETS],
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            stamp: 0,
            epoch: 0,
            frame: u64::MAX,
            mru: CachedWrap::EMPTY,
            sets: [[CachedWrap::EMPTY; 2]; WRAP_CACHE_SETS],
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// Scoped guard activating the thread-local wrap translation cache (1-entry MRU
/// + 512-entry 2-way set-associative, `UNMAP_EPOCH` + frame-validated).
/// Caller MUST hold `BUILDING.read` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read`). Because every touched
/// wrap or span removal bumps `UNMAP_EPOCH` inside `BUILDING.write`, entries
/// remain valid across guard entries within the same frame as long as
/// `UNMAP_EPOCH` is unchanged.
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        let cur_epoch = UNMAP_EPOCH.load(Ordering::Acquire);
        let cur_frame = crate::frame::current();
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 && (c.stamp == 0 || c.epoch != cur_epoch || c.frame != cur_frame) {
                c.epoch = cur_epoch;
                c.frame = cur_frame;
                c.stamp = c.stamp.wrapping_add(1);
                if c.stamp == 0 {
                    c.stamp = 1;
                    c.mru.stamp = 0;
                    for set in &mut c.sets {
                        set[0].stamp = 0;
                        set[1].stamp = 0;
                    }
                }
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
        });
    }
}

/// Read-only single-wrap lookup for zero-copy GPU detiling: returns a `Place`
/// only when `[va, va + len)` lies wholly inside one existing wrap under a
/// single `WRAPS.read()` hold (never allocating a new wrap or span). Promotes
/// lazy/cold wraps into Metal residency and pins the wrap when called inside
/// [`collecting`].
pub(crate) fn translate_single_wrap(va: u64, len: u64) -> Option<Place> {
    if va == 0 || len == 0 {
        return None;
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let place = find_for_detile(&map, va as usize)?;
    if (place.left as u64) < len || place.gpu == 0 {
        return None;
    }
    // Pin before `ensure_resident` so `cold_unresident_pass` cannot evict `handle` in between.
    collect(place.handle, place.wrap_id);
    ensure_resident(place.handle);
    note_page_used(va, len);
    Some(place)
}

/// Read-only multi-wrap 64 KiB page-table lookup for paged zero-copy GPU
/// detiling (`MACBOX_METAL_GPU_DETILE_PAGED=1`). Populates `out_pages` with
/// one 64-bit `MTLBuffer.gpuAddress` per 64 KiB virtual page covering
/// `[va, va + len)` under a single `WRAPS.read()` hold, never allocating new
/// wraps or spans. `va` must be 16-byte aligned: a GPU detile element is at
/// most 16 bytes, so it cannot straddle two unrelated 64 KiB buffers. Returns
/// `true`, ensures residency, and pins every
/// referenced wrap (when called inside [`collecting`]) only if every 64 KiB
/// page is wholly covered by an existing 16-byte-aligned wrap; otherwise
/// clears `out_pages` and returns `false` with zero pins added.
pub(crate) fn translate_paged_wraps(va: u64, len: u64, out_pages: &mut Vec<u64>) -> bool {
    out_pages.clear();
    if va == 0 || len == 0 || (va & 15) != 0 {
        return false;
    }
    const PAGE: usize = 1 << 16;
    let start = va as usize;
    let Some(end) = start.checked_add(len as usize) else {
        return false;
    };
    let p0 = start >> 16;
    let p1 = end.div_ceil(PAGE);
    let n_pages = p1 - p0;
    out_pages.reserve(n_pages);
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut pins: Vec<(Handle, u64)> = Vec::new();
    let mut cur_start = usize::MAX;
    let mut cur_end = 0usize;
    let mut cur_gpu = 0u64;
    for p in p0..p1 {
        let page_va = p << 16;
        let hi = (page_va + PAGE).min(end);
        let page_gpu = if cur_start <= page_va && cur_end >= hi {
            cur_gpu.wrapping_add((page_va - cur_start) as u64)
        } else {
            let Some(place) = find_for_detile(&map, page_va) else {
                out_pages.clear();
                return false;
            };
            if place.left < (hi - page_va) || place.gpu == 0 {
                out_pages.clear();
                return false;
            }
            let pin = (place.handle, place.wrap_id);
            if pins.last() != Some(&pin) {
                pins.push(pin);
            }
            cur_start = page_va;
            cur_end = page_va.saturating_add(place.left);
            cur_gpu = place.gpu;
            place.gpu
        };
        if (page_gpu & 15) != 0 {
            out_pages.clear();
            return false;
        }
        out_pages.push(page_gpu);
    }
    for (h, wid) in pins {
        // Pin before `ensure_resident` so `cold_unresident_pass` cannot evict `h` in between.
        collect(h, wid);
        ensure_resident(h);
    }
    note_page_used(va, len);
    true
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// Preserve the cached-translation side effects. The caller has validated the
/// single wrap against the current frame and unmap epoch under BUILDING.read.
pub(crate) fn use_cached_inline_place(place: Place, va: u64, len: u64) {
    collect(place.handle, place.wrap_id);
    note_page_used(va, len);
    ensure_resident(place.handle);
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// `unmap_epoch` is unchanged) rather than a multi-wrap span.
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    if va == 0 {
        MISSES.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let cur_epoch = UNMAP_EPOCH.load(Ordering::Acquire);
    if let Some((hit, is_single)) = WRAP_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.active == 0 {
            return None;
        }
        if c.epoch != cur_epoch {
            c.epoch = cur_epoch;
            c.stamp = c.stamp.wrapping_add(1);
            if c.stamp == 0 {
                c.stamp = 1;
                c.mru.stamp = 0;
                for set in &mut c.sets {
                    set[0].stamp = 0;
                    set[1].stamp = 0;
                }
            }
            return None;
        }
        let end_need = va.checked_add(len.max(1))?;
        let stamp = c.stamp;
        if let Some(p) = c.mru.lookup(stamp, va, end_need) {
            return Some(p);
        }
        let set_idx = ((va >> 16) as usize) & (WRAP_CACHE_SETS - 1);
        if let Some(p) = c.sets[set_idx][0].lookup(stamp, va, end_need) {
            c.mru = c.sets[set_idx][0];
            return Some(p);
        }
        if let Some(p) = c.sets[set_idx][1].lookup(stamp, va, end_need) {
            let e = c.sets[set_idx][1];
            c.sets[set_idx][1] = c.sets[set_idx][0];
            c.sets[set_idx][0] = e;
            c.mru = e;
            return Some(p);
        }
        None
    }) {
        use_cached_inline_place(hit, va, len);
        return Some((hit, is_single));
    }
    let mut map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut covered_by_owned = map
        .find_wrap(va as usize)
        .is_some_and(|(_, w)| w.covered_by_owned_span.load(Ordering::Acquire));
    let mut place = if covered_by_owned {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        find_owned_span(&spans, va as usize, len.max(1) as usize).or_else(|| find(&map, va as usize))
    } else {
        find(&map, va as usize)
    };
    // If the address lies in a deferred CPU-only commit, promote and wrap it on demand.
    if place.is_none() && DEFERRED_COUNT.load(Ordering::Relaxed) > 0 {
        drop(map);
        if let Some((ds, dl, locked)) = take_deferred_covering(va as usize) {
            DEFERRED_PROMOTED.fetch_add(1, Ordering::Relaxed);
            // `wrap_one`: never split again, and keep `defer_wrap`'s record.
            wrap_one(ds, dl);
            if locked && let Some(m) = super::metal() {
                m.munlock_range(ds, dl);
            }
        }
        map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        covered_by_owned = map
            .find_wrap(va as usize)
            .is_some_and(|(_, w)| w.covered_by_owned_span.load(Ordering::Acquire));
        place = if covered_by_owned {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            find_owned_span(&spans, va as usize, len.max(1) as usize).or_else(|| find(&map, va as usize))
        } else {
            find(&map, va as usize)
        };
    }
    let mut is_single = true;
    let mut side_effects = SpanSideEffects::default();
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize) {
            (Some(span), fx) => {
                is_single = false;
                side_effects = fx;
                Some(span)
            }
            (None, _) if DEFERRED_COUNT.load(Ordering::Relaxed) > 0 => {
                let next_va = (va as usize).saturating_add(p.left);
                drop(map);
                if let Some((ds, dl, locked)) = take_deferred_covering(next_va) {
                    DEFERRED_PROMOTED.fetch_add(1, Ordering::Relaxed);
                    wrap_one(ds, dl);
                    if locked && let Some(m) = super::metal() {
                        m.munlock_range(ds, dl);
                    }
                    map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
                    match span(&map, va as usize, len as usize) {
                        (Some(span), fx) => {
                            is_single = false;
                            side_effects = fx;
                            Some(span)
                        }
                        (None, _) => {
                            CROSSINGS.fetch_add(1, Ordering::Relaxed);
                            note_miss();
                            find(&map, va as usize)
                        }
                    }
                } else {
                    map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
                    CROSSINGS.fetch_add(1, Ordering::Relaxed);
                    note_miss();
                    place
                }
            }
            (None, _) => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            None
        }
        other => other,
    };
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        note_page_used(va, len);
        ensure_resident(p.handle);
        if (p.left as u64) >= len && p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            let post_epoch = UNMAP_EPOCH.load(Ordering::Acquire);
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    if c.epoch != post_epoch {
                        c.epoch = post_epoch;
                        c.stamp = c.stamp.wrapping_add(1);
                        if c.stamp == 0 {
                            c.stamp = 1;
                            c.mru.stamp = 0;
                            for set in &mut c.sets {
                                set[0].stamp = 0;
                                set[1].stamp = 0;
                            }
                        }
                    }
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let entry = CachedWrap {
                        stamp: c.stamp,
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                        is_single,
                    };
                    let set_idx = ((va >> 16) as usize) & (WRAP_CACHE_SETS - 1);
                    if c.sets[set_idx][0].stamp == c.stamp && c.sets[set_idx][0].start == start {
                        c.sets[set_idx][0] = entry;
                    } else {
                        c.sets[set_idx][1] = c.sets[set_idx][0];
                        c.sets[set_idx][0] = entry;
                    }
                    c.mru = entry;
                }
            });
        }
    }
    drop(map);
    apply_span_side_effects(side_effects);
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it). Under `WRAPS`' lock (`map`).
fn span(map: &BTreeMap<usize, Box<Wrap>>, va: usize, len: usize) -> (Option<Place>, SpanSideEffects) {
    let Some(end) = va.checked_add(len) else {
        return (None, SpanSideEffects::default());
    };
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<Place> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        touch_used(w);
        let offset = va - start;
        Some(Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.page_id(),
            wrap_id: w.wrap_id,
        })
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return (Some(p), SpanSideEffects::default());
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let Some((&first, w)) = map.range(..=va).next_back() else {
        return (None, SpanSideEffects::default());
    };
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = !w.covered_by_owned_span.load(Ordering::Acquire);
    let mut all_slices = !w.owned;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        match map.get(&run_end) {
            Some(next) => {
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                if next.owned {
                    all_slices = false;
                }
                if next.covered_by_owned_span.load(Ordering::Acquire)
                    || next.handle != first_handle
                    || next.base_offset != next_base
                {
                    same_section = false;
                }
                next_base = next.base_offset + next.len;
                run_end += next.len;
            }
            None => return (None, SpanSideEffects::default()),
        }
    }
    let mut run_start = first;
    let orig_start = first;
    let orig_end = run_end;
    if !same_section {
        // When a range crosses physical-page sections (`!same_section` on `!owned`
        // slices), coalesce across an aligned 4 MiB chunk so adjacent buffers in
        // the same streaming heap share one `MTLBuffer` instead of creating one
        // residency allocation per small buffer.
        const BUF_COALESCE: usize = 4 << 20;
        if all_slices && run_end.saturating_sub(run_start) < BUF_COALESCE {
            let chunk_lo = run_start & !(BUF_COALESCE - 1);
            let chunk_hi = chunk_lo.saturating_add(BUF_COALESCE).max(run_end);
            while run_start > chunk_lo {
                let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
                if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                    break;
                }
                if !prev.touched.load(Ordering::Relaxed) {
                    prev.touched.store(true, Ordering::Release);
                }
                run_start = prev_start;
            }
            while run_end < chunk_hi {
                let Some(next) = map.get(&run_end) else { break };
                if next.owned || run_end.saturating_add(next.len) > chunk_hi {
                    break;
                }
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                run_end += next.len;
            }
        }
        return publish_owned_span(map, va, orig_start, orig_end, run_start, run_end);
    }
    let run_len = run_end - run_start;
    let now = crate::frame::current();
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let wrap = Wrap {
        len: run_len,
        handle: first_handle,
        base_offset: first_base,
        gpu: first_gpu,
        id: Wrap::new_page_id(None),
        wrap_id: next_wrap_id(),
        owned: false,
        covered_by_owned_span: AtomicBool::new(false),
        touched: AtomicBool::new(true),
        detiled: AtomicBool::new(false),
        promotion: None,
        last_used: AtomicU64::new(now),
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if map.range(run_start..run_end).any(|(_, cw)| cw.covered_by_owned_span.load(Ordering::Acquire)) {
            drop(spans);
            return publish_owned_span(map, va, orig_start, orig_end, run_start, run_end);
        }
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(run_start, run_len)) {
            touch_used(w);
            let offset = va - run_start;
            Some(Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            })
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            spans.insert((run_start, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        return (Some(p), SpanSideEffects::default());
    }
    let offset = va - run_start;
    (
        Some(Place {
            handle: w_handle,
            offset: (w_base + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w_gpu + offset as u64,
            left: w_len - offset,
            id: None,
            wrap_id: w_wrap_id,
        }),
        SpanSideEffects::default(),
    )
}

/// Returns true if any existing wrap in `map` overlaps `[at, at + len)`.
/// Wraps in `map` are disjoint, so only the last wrap starting before `at + len`
/// can overlap `[at, at + len)`.
fn has_overlap(map: &BTreeMap<usize, Box<Wrap>>, at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    map.range(..end).next_back().is_some_and(|(&start, w)| start.saturating_add(w.len) > at)
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    if super::metal().is_none() || len == 0 || handle == 0 {
        return;
    }
    // Fast path: pure non-overlapping insert does not release or modify any
    // existing wrap, so it never needs `BUILDING.write()` (avoiding stalling
    // descriptor-heap sync and `queue::pump` during streaming bursts).
    {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        if !has_overlap(&map, at, len) {
            let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
                || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
            let id = super::pages::added(at as u64, len as u64, gpu);
            if let Some(pid) = id
                && !super::pages::exposed_or_covered_ids(&[pid]).is_empty()
            {
                promote_lazy_phys_handle(handle);
            }
            map.insert(
                at,
                Wrap {
                    len,
                    handle,
                    base_offset,
                    gpu,
                    id: Wrap::new_page_id(id),
                    wrap_id: next_wrap_id(),
                    owned: false,
                    covered_by_owned_span: AtomicBool::new(false),
                    touched: AtomicBool::new(false),
                    detiled: AtomicBool::new(false),
                    promotion: None,
                    last_used: AtomicU64::new(crate::frame::current()),
                },
            );
            WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
            WRAP_EPOCH.fetch_add(1, Ordering::Release);
            if adj_touched {
                note_grown_wrap(at);
            }
            drop(map);
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            return;
        }
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        let id = super::pages::added(at as u64, len as u64, gpu);
        if let Some(pid) = id
            && !super::pages::exposed_or_covered_ids(&[pid]).is_empty()
        {
            promote_lazy_phys_handle(handle);
        }
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id: Wrap::new_page_id(id),
                wrap_id: next_wrap_id(),
                owned: false,
                covered_by_owned_span: AtomicBool::new(false),
                touched: AtomicBool::new(false),
                detiled: AtomicBool::new(false),
                promotion: None,
                last_used: AtomicU64::new(crate::frame::current()),
            },
        );
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            note_grown_wrap(at);
        }
        drop(map);
        drop(_building);
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// Chunk size (in bytes) for splitting large title commits into independently
/// resident wraps (`MACBOX_SPLIT_WRAPS_MB=<MiB>`, default `0` = whole commit).
fn split_chunk_bytes() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        let mb = std::env::var("MACBOX_SPLIT_WRAPS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        if mb == 0 {
            return 0;
        }
        let bytes = (mb.min(512) << 20).next_power_of_two() & !0xFFFF;
        tracing::info!(
            mb = bytes >> 20,
            "MACBOX_SPLIT_WRAPS_MB: splitting large title commits into independent wraps"
        );
        bytes
    })
}

/// Large commits split into `split_chunk_bytes()` pieces, keyed by start VA ->
/// total commit length, so `unwrap(at, 0)` releases every chunk.
static SPLITS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// Effective length covered by `unwrap(at, len)`: `len == 0` covers all chunks
/// if `at` was split, otherwise the single wrap starting at `at`.
fn unwrap_len(map: &WrapsTable, at: usize, len: usize) -> usize {
    let mut splits = SPLITS.lock().unwrap_or_else(|e| e.into_inner());
    unwrap_len_in(&mut splits, map.map.get(&at).map(|w| w.len), at, len)
}

/// Whether a commit of `len` bytes at `at` is wrapped in `chunk`-sized
/// pieces (`chunk` 0: never).
fn splits_into_chunks(at: usize, len: usize, chunk: usize) -> bool {
    chunk > 0 && len > chunk && (at & 0xFFFF) == 0 && (len & 0xFFFF) == 0
}

/// Records the commit `[at, at + len)` in `splits` if it is wrapped in pieces.
fn record_split(splits: &mut BTreeMap<usize, usize>, at: usize, len: usize, chunk: usize) {
    if splits_into_chunks(at, len, chunk) {
        splits.insert(at, len);
    } else {
        splits.remove(&at);
    }
}

/// [`unwrap_len`] on `splits`, where `wrap_at` is the length of the wrap
/// starting at `at`, if any.
fn unwrap_len_in(
    splits: &mut BTreeMap<usize, usize>,
    wrap_at: Option<usize>,
    at: usize,
    len: usize,
) -> usize {
    if len == 0 {
        if let Some(whole) = splits.remove(&at) {
            return whole;
        }
        return wrap_at.unwrap_or(1);
    }
    // Partial or full explicit-length unwrap: trim or remove any overlapping split record.
    if let Some(whole) = splits.remove(&at)
        && len < whole
    {
        splits.insert(at.saturating_add(len), whole - len);
    }
    len
}

/// Per-64 KiB page last-used frame stamp for `MACBOX_COLD_UNRESIDENT`.
const USE_SLOTS: usize = 65536;
static PAGE_USED: [AtomicU32; USE_SLOTS] = [const { AtomicU32::new(0) }; USE_SLOTS];

#[inline]
fn note_page_used(va: u64, len: u64) {
    if !cold_unresident_enabled() {
        return;
    }
    let stamp = (crate::frame::current() as u32).max(1);
    let first = va >> 16;
    let last = va.saturating_add(len.max(1) - 1) >> 16;
    for page in first..=last.min(first.saturating_add(4095)) {
        let slot = ((page ^ (page >> 16)) as usize) & (USE_SLOTS - 1);
        PAGE_USED[slot].store(stamp, Ordering::Relaxed);
    }
}

/// Wraps temporarily removed from Metal's residency set (`MACBOX_COLD_UNRESIDENT=1`)
/// so macOS can compress/reclaim untouched title memory on tight-RAM hosts.
static COLD_OUT: Mutex<Option<std::collections::HashMap<Handle, usize>>> = Mutex::new(None);
static COLD_UNCOVERED: Mutex<Option<std::collections::HashMap<Handle, u64>>> = Mutex::new(None);
static COLD_OUT_COUNT: AtomicUsize = AtomicUsize::new(0);
static COLD_BACK: AtomicU64 = AtomicU64::new(0);
const COLD_FRAMES: u32 = 300;
const COLD_MIN_LEN: usize = 1 << 20;

fn cold_unresident_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("MACBOX_COLD_UNRESIDENT").ok().as_deref().map(str::trim),
            Some("1" | "on" | "ON" | "true" | "TRUE")
        );
        if on {
            tracing::info!(
                cold_frames = COLD_FRAMES,
                min_mib = COLD_MIN_LEN >> 20,
                "MACBOX_COLD_UNRESIDENT=1: removing cold title wraps from Metal residency set"
            );
        }
        on
    })
}

#[inline]
fn ensure_resident(handle: Handle) {
    ensure_resident_with(handle, &COLD_OUT, &COLD_OUT_COUNT, &COLD_BACK, |handle| {
        if let Some(m) = super::metal() {
            m.set_resident(handle, true);
        }
    });
}

fn ensure_resident_with(
    handle: Handle,
    cold_out: &Mutex<Option<std::collections::HashMap<Handle, usize>>>,
    count: &AtomicUsize,
    back: &AtomicU64,
    restore: impl FnOnce(Handle),
) {
    if count.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = cold_out.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    if !map.contains_key(&handle) {
        return;
    }
    // Keep the marker and count visible while Metal is restoring residency.
    // Another translation must not take the fast path or reuse this handle
    // until the bridge call has returned.
    restore(handle);
    if map.remove(&handle).is_some() {
        count.fetch_sub(1, Ordering::Release);
        back.fetch_add(1, Ordering::Relaxed);
    }
}

/// Removes owned, non-lazy, unexposed wraps `>= COLD_MIN_LEN` whose pages and
/// wrap metadata have been idle for `>= COLD_FRAMES` and have no live
/// descriptor-heap uses from Metal's residency set, allowing macOS to
/// compress/reclaim them without risking GPU page faults on GPU-page-table-
/// exposed wraps.
fn cold_unresident_pass(frame: u64) {
    if !cold_unresident_enabled() || frame < u64::from(COLD_FRAMES) {
        return;
    }
    let Some(m) = super::metal() else { return };
    let now = frame as u32;
    let raw_candidates: Vec<(usize, usize, Handle, u64, Option<u32>)> = {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut cands = Vec::new();
        for (&start, w) in map.iter() {
            if !w.owned || w.len < COLD_MIN_LEN || w.is_lazy() {
                continue;
            }
            if frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) < u64::from(COLD_FRAMES) {
                continue;
            }
            let first = start >> 16;
            let last = (start.saturating_add(w.len).saturating_add(0xFFFF)) >> 16;
            let mut any_hot = false;
            for page in first..last {
                let slot = (page ^ (page >> 16)) & (USE_SLOTS - 1);
                let at = PAGE_USED[slot].load(Ordering::Relaxed);
                if at != 0 && now.saturating_sub(at) < COLD_FRAMES {
                    any_hot = true;
                    break;
                }
            }
            if !any_hot {
                cands.push((start, w.len, w.handle, w.wrap_id, w.page_id()));
            }
        }
        cands
    };
    if raw_candidates.is_empty() {
        return;
    }
    // Filter out wraps explicitly exposed in GPU page tables, referenced by live
    // descriptor slots, or pinned in in-flight / cached segments outside `WRAPS`.
    // Wraps that were only proactively covered (`MIN_PROACTIVE_WRAP`) are
    // uncovered first and retired once in-flight GPU work completes.
    let page_ids: Vec<u32> = raw_candidates.iter().filter_map(|c| c.4).collect();
    let exposed = super::pages::exposed_ids(&page_ids);
    let eligible: Vec<(usize, usize, Handle, Option<u32>)> = {
        let pin_state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        raw_candidates
            .into_iter()
            .filter(|&(_, _, h, wid, pid)| {
                !pid.is_some_and(|id| exposed.contains(&id))
                    && !pin_state.as_ref().is_some_and(|s| s.counts.contains_key(&h))
                    && !crate::descriptor::metal::has_live_uses(wid)
            })
            .map(|(s, l, h, _, pid)| (s, l, h, pid))
            .collect()
    };
    if eligible.is_empty() {
        return;
    }
    let mut added = 0usize;
    let mut uncovered = 0usize;
    let (out_len, out_bytes) = {
        // Re-verify under `WRAPS.read()` so `unwrap` cannot concurrently bury `h`
        // and concurrent pointer-page learning cannot expose a page-table wrap.
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        let recheck_ids: Vec<u32> = eligible.iter().filter_map(|e| e.3).collect();
        let recheck_exposed = super::pages::exposed_ids(&recheck_ids);
        let recheck_covered = super::pages::exposed_or_covered_ids(&recheck_ids);
        let pin_state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = COLD_OUT.lock().unwrap_or_else(|e| e.into_inner());
        let out = guard.get_or_insert_with(std::collections::HashMap::new);
        let mut uncov_guard = COLD_UNCOVERED.lock().unwrap_or_else(|e| e.into_inner());
        let uncov = uncov_guard.get_or_insert_with(std::collections::HashMap::new);
        let completed_serial = m.completed();
        for (start, len, h, pid) in eligible {
            let still_cold = !pid.is_some_and(|id| recheck_exposed.contains(&id))
                && !pin_state.as_ref().is_some_and(|s| s.counts.contains_key(&h))
                && map.get(&start).is_some_and(|w| {
                    w.handle == h
                        && !w.is_lazy()
                        && frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) >= u64::from(COLD_FRAMES)
                });
            if !still_cold {
                uncov.remove(&h);
                continue;
            }
            if let Some(id) = pid
                && recheck_covered.contains(&id)
            {
                // Phase 1: remove proactive page-table coverage now and record
                // the current GPU submission serial; Phase 2 will only unresident
                // + MADV_PAGEOUT once `m.completed() >= uncover_serial`.
                if super::pages::uncover_proactive_if_unexposed(id) {
                    uncov.insert(h, super::queue::pending_token());
                    uncovered += 1;
                }
                continue;
            }
            if let Some(&req_serial) = uncov.get(&h) {
                if completed_serial < req_serial {
                    continue;
                }
                uncov.remove(&h);
            }
            if out.insert(h, len).is_none() {
                COLD_OUT_COUNT.fetch_add(1, Ordering::Release);
                m.set_resident(h, false);
                added += 1;
            }
        }
        (out.len(), out.values().sum::<usize>())
    };
    static BACK_SEEN: AtomicU64 = AtomicU64::new(0);
    let back = COLD_BACK.load(Ordering::Relaxed);
    if added > 0 || uncovered > 0 || BACK_SEEN.swap(back, Ordering::Relaxed) != back {
        tracing::info!(
            out = out_len,
            out_mib = out_bytes >> 20,
            uncovered,
            back,
            "metal: cold title wraps out of the residency set"
        );
    }
}

fn evict_idle_wraps_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_METAL_EVICT_IDLE_WRAPS").ok().as_deref() != Some("0"))
}

struct ColdWrapCandidate {
    start: usize,
    len: usize,
    handle: Handle,
    wrap_id: u64,
    page_id: Option<u32>,
    owned: bool,
    touched: bool,
    lazy: bool,
    last_used: u64,
}

fn select_cold_unexposed_wraps(
    entries: &[ColdWrapCandidate],
    frame: u64,
    min_age: u64,
    exposed_or_covered: &std::collections::HashSet<u32>,
    pinned_handles: &std::collections::HashSet<Handle>,
    pinned_wids: &std::collections::HashSet<u64>,
    max_evict: usize,
) -> Vec<(usize, usize, u64)> {
    let mut eligible: Vec<(u64, usize, usize, u64)> = entries
        .iter()
        .filter(|c| {
            c.owned
                && !c.touched
                && !c.lazy
                && frame.saturating_sub(c.last_used) >= min_age
                && !c.page_id.is_some_and(|id| exposed_or_covered.contains(&id))
                && !pinned_handles.contains(&c.handle)
                && !pinned_wids.contains(&c.wrap_id)
        })
        .map(|c| (c.last_used, c.start, c.len, c.wrap_id))
        .collect();
    // Oldest first, then largest first so we unwire the biggest idle wraps first.
    eligible.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.2.cmp(&a.2)));
    eligible.into_iter().take(max_evict).map(|(_, s, l, wid)| (s, l, wid)).collect()
}

/// Unwires cold, untouched, non-lazy, unexposed owned `WRAPS` entries under
/// memory pressure to release wired Mach VM pages without ever touching
/// GPU-page-table-exposed wraps. Untouched includes memory only texture
/// uploads detiled from: the textures hold its contents, and a later upload
/// that finds it unwrapped stages it instead.
///
/// Unwired ranges are recorded in `DEFERRED_WRAPS` atomically under
/// `BUILDING.write() -> WRAPS.write() -> DEFERRED_WRAPS.write()` so any later
/// GPU lookup or pointer-page miss transparently re-wraps them on demand, and
/// `unwrap()` removes them cleanly if the title frees the memory first.
fn evict_cold_unexposed_wraps(frame: u64) {
    if !super::texture::under_memory_pressure() || !evict_idle_wraps_enabled() {
        return;
    }
    const MIN_AGE: u64 = 300;
    const MAX_EVICT_WRAPS: usize = 32;

    // Pass 1: snapshot potentially eligible cold wraps under `WRAPS.read()`.
    let raw: Vec<ColdWrapCandidate> = {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for (&start, w) in map.iter() {
            if !w.owned || w.touched.load(Ordering::Acquire) || w.is_lazy() {
                continue;
            }
            let last_used = w.last_used.load(Ordering::Relaxed);
            if frame.saturating_sub(last_used) < MIN_AGE {
                continue;
            }
            out.push(ColdWrapCandidate {
                start,
                len: w.len,
                handle: w.handle,
                wrap_id: w.wrap_id,
                page_id: w.page_id(),
                owned: w.owned,
                touched: false,
                lazy: false,
                last_used,
            });
        }
        out
    };
    if raw.is_empty() {
        return;
    }

    // Pass 2: filter out physical-heap ranges, GPU-page-table-exposed/covered
    // wraps, pinned handles, and descriptor-pinned wraps outside `WRAPS`.
    let cands: Vec<ColdWrapCandidate> = crate::watch::with_metal_physical_guard(|phys| {
        raw.into_iter()
            .filter(|c| !crate::watch::in_metal_physical_map(phys, c.start, c.len))
            .collect()
    });
    if cands.is_empty() {
        return;
    }
    let page_ids: Vec<u32> = cands.iter().filter_map(|c| c.page_id).collect();
    let exposed = super::pages::exposed_or_covered_ids(&page_ids);
    let pinned_handles: std::collections::HashSet<Handle> = {
        let pin_state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        cands
            .iter()
            .filter(|c| pin_state.as_ref().is_some_and(|s| s.counts.contains_key(&c.handle)))
            .map(|c| c.handle)
            .collect()
    };
    let pinned_wids: std::collections::HashSet<u64> = cands
        .iter()
        .filter(|c| crate::descriptor::metal::has_live_uses(c.wrap_id))
        .map(|c| c.wrap_id)
        .collect();
    let chosen = select_cold_unexposed_wraps(
        &cands,
        frame,
        MIN_AGE,
        &exposed,
        &pinned_handles,
        &pinned_wids,
        MAX_EVICT_WRAPS,
    );
    if chosen.is_empty() {
        return;
    }

    // Pass 3: re-verify under `BUILDING.write() -> WRAPS.write()`, atomically
    // unmap from `pages` only if still unexposed, move into `DEFERRED_WRAPS`,
    // and collect handles to retire outside all locks.
    let mut retired: Vec<Wrap> = Vec::new();
    let mut freed_ids: Vec<u32> = Vec::new();
    let mut views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>> = Vec::new();
    let mut unwired_bytes: usize = 0;
    {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        for (start, orig_len, wid) in chosen {
            let (handle, page_id) = match map.map.get(&start) {
                Some(w)
                    if w.wrap_id == wid
                        && w.len == orig_len
                        && w.owned
                        && !w.covered_by_owned_span.load(Ordering::Acquire)
                        && !w.touched.load(Ordering::Acquire)
                        && !w.is_lazy()
                        && frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) >= MIN_AGE =>
                {
                    (w.handle, w.page_id())
                }
                _ => continue,
            };
            let is_pinned = PIN_STATE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|s| s.counts.contains_key(&handle));
            if is_pinned || crate::descriptor::metal::has_live_uses(wid) {
                continue;
            }
            if let Some(id) = page_id {
                let unmapped = super::pages::unmap_if_unexposed(id, start as u64, orig_len as u64, |lo, hi| {
                    map.map
                        .range(..hi as usize)
                        .rev()
                        .take_while(|&(&s, other)| s + other.len > lo as usize)
                        .filter(|&(&s, _)| s != start)
                        .filter_map(|(&s, other)| {
                            Some((other.page_id()?, ((s + other.len).min(hi as usize) - s.max(lo as usize)) as u32))
                        })
                        .max_by_key(|&(_, bytes)| bytes)
                });
                if !unmapped {
                    continue;
                }
                freed_ids.push(id);
            }
            if let Some(w) = map.remove(&start) {
                let w_len = w.len;
                WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
                views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                {
                    let mut deferred = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
                    let _ = remove_deferred_in(&mut deferred, start, w_len);
                    deferred.insert(start, (w_len, false));
                    DEFERRED_COUNT.store(deferred.len() as u64, Ordering::Relaxed);
                }
                unwired_bytes = unwired_bytes.saturating_add(w_len);
                retired.push(w);
            }
        }
        // A wrap only detiled from was handed to upload work, whose pins
        // recorded it: they must see it go.
        let removed: Vec<u64> = retired.iter().map(|w| w.wrap_id).collect();
        note_removed_wraps(&removed);
    }
    super::pages::free_ids(&freed_ids);
    drop(views);
    let unwired_n = retired.len();
    for w in &retired {
        bury_wrap(w);
    }
    if unwired_n > 0 {
        tracing::debug!(
            wraps = unwired_n,
            mib = unwired_bytes >> 20,
            "metal: unwired cold unexposed wraps under memory pressure"
        );
    }
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
pub(crate) fn wrap(at: usize, len: usize) {
    let chunk = split_chunk_bytes();
    if lazy_residency() && len >= LAZY_MIN && (at & 0xFFFF) == 0 && (len & 0xFFFF) == 0 {
        let step = if chunk > 0 { chunk.min(LAZY_STEP) } else { LAZY_STEP };
        SPLITS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
        let mut a = at;
        let end = at.saturating_add(len);
        while a < end {
            let l = step.min(end - a);
            wrap_one_opts(a, l, true);
            a += l;
        }
        return;
    }
    if splits_into_chunks(at, len, chunk) {
        SPLITS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, len);
        let mut a = at;
        let end = at.saturating_add(len);
        while a < end {
            let l = chunk.min(end - a);
            wrap_one(a, l);
            a += l;
        }
        return;
    }
    SPLITS.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
    wrap_one(at, len);
}

fn wrap_one(at: usize, len: usize) {
    wrap_one_opts(at, len, false);
}

fn wrap_one_opts(at: usize, len: usize, lazy: bool) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    // Fast path: non-overlapping commit never invalidates existing wraps, so
    // skip `BUILDING.write()`.
    {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        if !has_overlap(&map, at, len) {
            let wrapped = match wrap_writable_opts(m, at, len, lazy) {
                Some(w) => {
                    let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                        || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                    let id = if lazy { None } else { super::pages::added(at as u64, len as u64, w.gpu) };
                    map.insert(
                        at,
                        Wrap {
                            len,
                            handle: w.handle,
                            base_offset: 0,
                            gpu: w.gpu,
                            id: Wrap::new_page_id(id),
                            wrap_id: next_wrap_id(),
                            owned: true,
                            covered_by_owned_span: AtomicBool::new(false),
                            touched: AtomicBool::new(false),
                            detiled: AtomicBool::new(false),
                            promotion: lazy.then(Once::new),
                            last_used: AtomicU64::new(crate::frame::current()),
                        },
                    );
                    WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                    WRAP_EPOCH.fetch_add(1, Ordering::Release);
                    if adj_touched {
                        note_grown_wrap(at);
                    }
                    let to_unlock = if DEFERRED_COUNT.load(Ordering::Relaxed) > 0 {
                        let mut d = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
                        remove_deferred_in(&mut d, at, len)
                    } else {
                        Vec::new()
                    };
                    (true, to_unlock)
                }
                None => {
                    if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                        tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                    }
                    (false, Vec::new())
                }
            };
            drop(map);
            for (s, l) in wrapped.1 {
                m.munlock_range(s, l);
            }
            if wrapped.0 {
                crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            }
            return;
        }
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        // Remove any overlapping wraps before waiting for the GPU so no new
        // submission or heap mirror can pick them up while we drain.
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let (wrapped, to_unlock) = match wrap_writable_opts(m, at, len, lazy) {
            Some(w) => {
                let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                    || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                let id = if lazy { None } else { super::pages::added(at as u64, len as u64, w.gpu) };
                map.insert(
                    at,
                    Wrap {
                        len,
                        handle: w.handle,
                        base_offset: 0,
                        gpu: w.gpu,
                        id: Wrap::new_page_id(id),
                        wrap_id: next_wrap_id(),
                        owned: true,
                        covered_by_owned_span: AtomicBool::new(false),
                        touched: AtomicBool::new(false),
                        detiled: AtomicBool::new(false),
                        promotion: lazy.then(Once::new),
                        last_used: AtomicU64::new(crate::frame::current()),
                    },
                );
                WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                WRAP_EPOCH.fetch_add(1, Ordering::Release);
                if adj_touched {
                    note_grown_wrap(at);
                }
                let to_unlock = if DEFERRED_COUNT.load(Ordering::Relaxed) > 0 {
                    let mut d = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
                    remove_deferred_in(&mut d, at, len)
                } else {
                    Vec::new()
                };
                (true, to_unlock)
            }
            None => {
                if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                }
                (false, Vec::new())
            }
        };
        drop(map);
        drop(_building);
        for (s, l) in to_unlock {
            m.munlock_range(s, l);
        }
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
fn wrap_writable(m: &super::Metal, at: usize, len: usize) -> Option<super::Wrapped> {
    wrap_writable_opts(m, at, len, false)
}

fn wrap_writable_opts(m: &super::Metal, at: usize, len: usize, no_resident: bool) -> Option<super::Wrapped> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    // Open any `watch`-guarded pages under `watch`'s own locks and pin them in
    // `watch::BUSY` for the duration of `m.wrap_opts(...)`. This guarantees:
    // 1. `VirtualQuery` below only sees non-watch read-only pages, so a
    //    concurrent `follow_retrack` / `Tracked::drop_many` can never race with
    //    us and have a stale `old = PAGE_READONLY` restored onto an unwatched page.
    // 2. No concurrent `take_many` can re-arm `PAGE_READONLY` mid-wrap.
    let _writing = crate::watch::writing(at, len);
    let end = at.saturating_add(len);
    let mut changed = Vec::new();
    let mut here = at;
    while here < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT && info.Protect != PAGE_READWRITE && info.Protect != PAGE_EXECUTE_READWRITE {
            let mut old = 0;
            // SAFETY: committed title memory, given its protection back below.
            if unsafe { VirtualProtect(here as *const _, region_end - here, PAGE_READWRITE, &mut old) } != 0 {
                changed.push((here, region_end - here, old));
            }
        }
        here = region_end.max(here + 1);
    }
    let made = m.wrap_opts(at as *const u8, len, no_resident);
    for (from, bytes, old) in changed {
        let mut was = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(from as *const _, bytes, old, &mut was) };
        // Any CPU write that landed while the page was temporarily read-write
        // did not fault into `watch`; mark trackers over the range dirty.
        crate::watch::notify_written(from, bytes);
    }
    made
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
pub(crate) static BUILDING: RwLock<()> = RwLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        if state.counts.contains_key(&handle) {
            state.buried.insert(handle);
            return;
        }
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    if COLD_OUT_COUNT.load(Ordering::Acquire) > 0
        && COLD_OUT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&w.handle))
            .is_some()
    {
        COLD_OUT_COUNT.fetch_sub(1, Ordering::Release);
    }
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, under one lock so
/// `bury`, `Pins::drop` and `reap` cannot race between pin counts and the
/// buried set.
#[derive(Default)]
struct PinState {
    counts: std::collections::HashMap<super::Handle, u32>,
    buried: std::collections::HashSet<super::Handle>,
}

static PIN_STATE: Mutex<Option<PinState>> = Mutex::new(None);

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: std::collections::HashSet<super::Handle>,
    /// Unique `wrap_id`s of every wrap/span translated into this segment,
    /// checked against [`REMOVED_RING`] in [`segment_valid`].
    wrap_ids: std::collections::HashSet<u64>,
    /// 1-entry MRU skipping both `HashSet::insert`s on repeated translations
    /// hitting the same wrap.
    last_handle: super::Handle,
    last_wrap_id: u64,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
    /// End addresses where a `translate_root_view` stopped early at an unmapped
    /// gap before its upper limit (so only a new wrap starting at one of these
    /// exact addresses can extend a root view in this segment).
    pub(crate) short_root_ends: std::collections::HashSet<usize>,
}

impl Pins {
    /// Returns `true` when no handles are currently pinned by this set.
    pub(crate) fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    /// Drops all pinned handles from an idle, non-in-flight segment and marks
    /// it `had_miss` so any future re-execution re-resolves from live memory.
    pub(crate) fn release_for_reresolve(&mut self) {
        self.had_miss = true;
        self.wrap_ids.clear();
        self.short_root_ends.clear();
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }

    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        self.short_root_ends.extend(other.short_root_ends.drain());
        self.wrap_ids.extend(other.wrap_ids.drain());
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let mut to_grave = Vec::new();
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        for h in handles {
            if let Some(n) = state.counts.get_mut(&h) {
                *n -= 1;
                if *n == 0 {
                    state.counts.remove(&h);
                    if state.buried.remove(&h) {
                        to_grave.push(h);
                    }
                }
            }
        }
    }
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for h in to_grave {
        grave.push_back((frame, Gone::Object(h)));
    }
}

/// Returns `true` when at least one already-buried handle is still held alive
/// by an active `Pins` refcount.
pub(crate) fn has_buried_pins() -> bool {
    let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.as_ref().is_some_and(|s| !s.buried.is_empty())
}

/// Returns `true` if `pins` holds any handle that has already been buried.
pub(crate) fn pins_have_buried(pins: &Pins) -> bool {
    if pins.handles.is_empty() {
        return false;
    }
    let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.as_ref().is_some_and(|s| !s.buried.is_empty() && pins.handles.iter().any(|h| s.buried.contains(h)))
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip `PIN_STATE` entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

fn note_short_root(end: usize) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.short_root_ends.insert(end);
        }
    });
}

fn collect(handle: super::Handle, wrap_id: u64) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            if pins.last_handle == handle && pins.last_wrap_id == wrap_id {
                return;
            }
            pins.last_handle = handle;
            pins.last_wrap_id = wrap_id;
            if wrap_id != 0 {
                pins.wrap_ids.insert(wrap_id);
            }
            if pins.handles.insert(handle) {
                let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
                let state = state.get_or_insert_with(PinState::default);
                *state.counts.entry(handle).or_default() += 1;
            }
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first.
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed once their submission token has finished on the GPU so no
/// in-flight shader can read a reused pair slot.
static DEFERRED_IDS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

/// Page-table pair ids from subsumed spans whose GPU work has not yet finished:
/// kept live in the GPU page table until their token completes, then unmapped
/// and freed together so in-flight draws never read a zeroed pair slot.
static DEFERRED_UNMAP_PAIRS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                ready.extend(ids);
            }
        }
    }
    let mut unmap_ready = Vec::new();
    {
        let mut q = DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                unmap_ready.extend(ids);
            }
        }
    }
    for id in unmap_ready {
        if super::pages::unmap_pair(id) {
            ready.push(id);
        }
    }
    if !ready.is_empty() {
        super::pages::free_ids(&ready);
    }
}

/// Background maintenance worker (`macbox metal reap`) that runs periodic
/// texture/span/typed-view eviction off `macbox metal submit` so GPU command
/// buffer encoding never stalls on eviction or `BUILDING`/`TEXTURES` locks.
struct ReapRequest {
    frame: u64,
    need_bg: bool,
    presents: Vec<(u64, u64)>,
}

static REAP_WORKER_STATE: Mutex<ReapRequest> = Mutex::new(ReapRequest {
    frame: 0,
    need_bg: false,
    presents: Vec::new(),
});
static REAP_WORKER_CV: std::sync::Condvar = std::sync::Condvar::new();

fn start_reap_worker() {
    static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("macbox metal reap".into()).spawn(|| {
            loop {
                let (frame, need_bg, pending_presents) = {
                    let mut g = REAP_WORKER_STATE.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if g.need_bg || !g.presents.is_empty() {
                            let f = g.frame;
                            let bg = g.need_bg;
                            g.need_bg = false;
                            let p = std::mem::take(&mut g.presents);
                            break (f, bg, p);
                        }
                        g = REAP_WORKER_CV.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                };
                if !pending_presents.is_empty()
                    && let Some(m) = super::metal()
                {
                    let done = m.completed();
                    drain_deferred_ids();
                    let mut finished = None;
                    {
                        let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        presents.extend(pending_presents);
                        while presents.front().is_some_and(|&(_, serial)| serial <= done) {
                            finished = presents.pop_front().map(|(f, _)| f);
                        }
                    }
                    if let Some(finished) = finished {
                        let mut popped = Vec::new();
                        {
                            let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
                            while grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
                                if let Some((_, item)) = grave.pop_front() {
                                    popped.push(item);
                                }
                            }
                        }
                        if !popped.is_empty() {
                            let mut objects = Vec::new();
                            let mut memories = Vec::new();
                            for item in popped {
                                match item {
                                    Gone::Object(h) => objects.push(h),
                                    Gone::Memory(at) => memories.push(at),
                                }
                            }
                            if !objects.is_empty() {
                                let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
                                let state = state.get_or_insert_with(PinState::default);
                                objects.retain(|&h| {
                                    if state.counts.contains_key(&h) {
                                        state.buried.insert(h);
                                        false
                                    } else {
                                        true
                                    }
                                });
                            }
                            for handle in objects {
                                m.release(handle);
                            }
                            for at in memories {
                                // SAFETY: memory of ours, no longer read.
                                unsafe {
                                    windows_sys::Win32::System::Memory::VirtualFree(
                                        at as *mut _,
                                        0,
                                        windows_sys::Win32::System::Memory::MEM_RELEASE,
                                    )
                                };
                            }
                        }
                    }
                }
                if !need_bg || frame == 0 {
                    continue;
                }
                let phase = frame % 30;
                let pressure = super::texture::under_memory_pressure();
                if phase == 0 || (pressure && phase == 15) {
                    super::texture::evict_unused(frame);
                }
                if phase == 5 && pressure {
                    evict_cold_unexposed_wraps(frame);
                }
                if phase == 10 || (pressure && phase == 25) {
                    evict_cold_spans(frame);
                }
                if phase == 20 {
                    crate::descriptor::metal::evict_unused_typed(frame);
                }
                if frame.is_multiple_of(60) {
                    cold_unresident_pass(frame);
                }
                if frame.is_multiple_of(4) && has_buried_pins() {
                    crate::list::metal::release_buried_segment_pins();
                }
            }
        });
    });
}

/// Once a frame: schedules deferred releases and periodic eviction onto the
/// background `macbox metal reap` worker so `macbox metal submit` never stalls
/// on `PAGES`/`GRAVE`/`PIN_STATE` locks or `m.completed()` bridge calls.
pub(crate) fn reap(frame: u64, last_serial: u64) {
    if super::metal().is_none() {
        return;
    }
    start_reap_worker();
    let need_bg = if frame > 0 {
        let phase = frame % 30;
        phase == 0
            || phase == 10
            || phase == 20
            || (frame.is_multiple_of(4) && has_buried_pins())
            || ((phase == 5 || phase == 15 || phase == 25) && super::texture::under_memory_pressure())
    } else {
        false
    };
    let mut g = REAP_WORKER_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if frame > g.frame {
        g.frame = frame;
    }
    g.need_bg |= need_bg;
    g.presents.push((frame, last_serial));
    REAP_WORKER_CV.notify_one();
}

/// Waits for the GPU to finish the work submitted so far, however long it
/// takes: the title reuses unmapped pages for its own data, so work still
/// to run there would write over it. Stops early only once the GPU has failed
/// a command buffer since it began (a queue in an error state may not move).
/// Returns `true` if both GPU execution and CPU completion (`pay()`) finished.
pub(crate) fn wait_for_gpu() -> bool {
    wait_for_serial(super::queue::pending_token())
}

/// Waits until both the GPU and the CPU completion handler (`pay()`) have
/// finished submission token `token` (with the same error-state bailout as
/// [`wait_for_gpu`]). Returns `true` if completed cleanly, `false` if GPU wait
/// bailed early on a stalled error or `wait_paid` timed out.
pub(crate) fn wait_for_serial(token: u64) -> bool {
    if super::queue::token_paid(token) {
        return true;
    }
    let mut gpu_done = true;
    if let Some(serial) = super::queue::serial_for_token(token) {
        let Some(m) = super::metal() else { return true };
        let mut last_done = m.completed();
        if last_done < serial {
            let started = std::time::Instant::now();
            let mut last_progress = started;
            while last_done < serial {
                let errors = m.errors();
                // After an earlier recovered GPU error (`errors > 0`), keep waiting on
                // the shared event while `completed()` advances (do NOT bail out just
                // because another recovered fault fired, or because a heavy frame took
                // >200 ms). When macOS revokes the GPU, `m.wait` returns `serial`
                // immediately via `gpu_dead()`. Only break early if the queue makes
                // zero progress for 3 s after an earlier error.
                let step = if errors > 0 {
                    std::time::Duration::from_millis(100)
                } else {
                    std::time::Duration::from_secs(2)
                };
                let now_done = m.wait(serial, step);
                if now_done >= serial {
                    break;
                }
                if now_done > last_done {
                    last_done = now_done;
                    last_progress = std::time::Instant::now();
                } else if errors > 0 && last_progress.elapsed() > std::time::Duration::from_secs(3) {
                    gpu_done = false;
                    break;
                }
            }
            let waited = started.elapsed();
            if waited > std::time::Duration::from_secs(2) {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
                    tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
                }
            }
        }
        super::queue::advance_finished_tokens();
    }
    let paid = super::queue::wait_paid(token);
    gpu_done && paid
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty()
    }
}

fn finish_removed(removed: Removed) -> bool {
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    let waited_ok = if removed.needs_wait {
        wait_for_gpu()
    } else {
        true
    };
    super::pages::free_ids(&removed.ids);
    drop(removed.views);
    for w in &removed.wraps {
        bury_wrap(w);
    }
    waited_ok
}

fn drain_overlapping_cpu_writes(
    intervals: &[(usize, usize)],
    cpu_write_token: Option<u64>,
    held_overlap: bool,
    waited_all: bool,
    waited_all_ok: bool,
) -> super::queue::DrainOutcome {
    let mut timed_out = waited_all && !waited_all_ok;
    if !waited_all
        && let Some(tok) = cpu_write_token
        && !wait_for_serial(tok)
    {
        timed_out = true;
    }
    if held_overlap
        && super::queue::drain_held_cpu_writes(intervals) == super::queue::DrainOutcome::TimedOutCancelled
    {
        timed_out = true;
    }
    if timed_out {
        super::queue::cancel_overlapping_cpu_writes(intervals);
        super::queue::DrainOutcome::TimedOutCancelled
    } else {
        super::queue::DrainOutcome::Drained
    }
}

/// Total span from `at` to the end of its `VirtualAlloc` allocation
/// (`AllocationBase`), walking across protection boundaries created by
/// `watch` (`PAGE_READONLY`/`PAGE_READWRITE` splits such as `MACBOX_TEX_FOLLOW_MIN=1`).
pub(crate) fn allocation_size(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain out-struct filled by `VirtualQuery`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid out-pointer of exact size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.RegionSize == 0 || info.State == MEM_FREE || info.AllocationBase.is_null() {
        return None;
    }
    let alloc_base = info.AllocationBase;
    let mut end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    while end > at {
        // SAFETY: plain out-struct filled by `VirtualQuery`.
        let mut next: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out-pointer of exact size.
        let nn = unsafe { VirtualQuery(end as *const _, &mut next, size_of_val(&next)) };
        if nn == 0 || next.RegionSize == 0 || next.State == MEM_FREE || next.AllocationBase != alloc_base {
            break;
        }
        let next_end = (next.BaseAddress as usize).saturating_add(next.RegionSize);
        if next_end <= end {
            break;
        }
        end = next_end;
    }
    let span = end.saturating_sub(at);
    (span > 0).then_some(span)
}

pub(crate) fn unwrap(at: usize, orig_len: usize) -> super::queue::DrainOutcome {
    let Some(m) = super::metal() else {
        return super::queue::DrainOutcome::Drained;
    };
    // Remove deferred pieces and live wraps atomically under `BUILDING -> WRAPS -> DEFERRED_WRAPS`
    // so `evict_cold_unexposed_wraps` cannot move a wrap into `DEFERRED_WRAPS`
    // across a concurrent `unwrap`.
    let (removed, to_unlock, cpu_write_token, held_overlap, check_interval) = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = unwrap_len(&map, at, orig_len);
        let to_unlock = if DEFERRED_COUNT.load(Ordering::Relaxed) > 0 {
            let mut d = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
            remove_deferred_in(&mut d, at, len)
        } else {
            Vec::new()
        };
        let removed = remove_in(&mut map, at, len);
        let check_len = if orig_len == 0 && super::queue::has_pending_or_held_cpu_writes() {
            len.max(allocation_size(at).unwrap_or(1))
        } else {
            len.max(1)
        };
        let interval = (at, at.saturating_add(check_len));
        let cpu_write_token = super::queue::pending_cpu_write_token(&[interval]);
        let held_overlap = super::queue::has_held_cpu_write_overlap(&[interval]);
        (removed, to_unlock, cpu_write_token, held_overlap, interval)
    };
    for (s, l) in to_unlock {
        m.munlock_range(s, l);
    }
    let waited_all = removed.needs_wait;
    let waited_all_ok = if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed)
    } else {
        true
    };
    drain_overlapping_cpu_writes(&[check_interval], cpu_write_token, held_overlap, waited_all, waited_all_ok)
}

/// Sorts and coalesces overlapping or adjacent `(start, len)` ranges into
/// minimal disjoint `[start, end)` intervals.
fn coalesce_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(at, len)| {
            let end = at.saturating_add(len.max(1));
            (end > at).then_some((at, end))
        })
        .collect();
    if intervals.len() <= 1 {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        match merged.last_mut() {
            Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
            _ => merged.push((s, e)),
        }
    }
    merged
}

fn finish_deferred_removed(removed: Removed) -> Option<u64> {
    if removed.is_empty() {
        return None;
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits`.
        let token = super::queue::pending_token();
        if super::queue::token_paid(token) {
            super::pages::free_ids(&removed.ids);
            None
        } else {
            if !removed.ids.is_empty() {
                DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, removed.ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        None
    };
    drop(removed.views);
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running. Any pending CPU completion write
/// (`write32`/`write64`, `buffer_downloads`, `texbacks`) targeting this virtual
/// address is drained synchronously before returning so remapping a new
/// physical page onto the same VA cannot redirect the late write.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> (Option<u64>, super::queue::DrainOutcome) {
    if super::metal().is_none() {
        return (None, super::queue::DrainOutcome::Drained);
    }
    let (removed, cpu_write_token, held_overlap, interval) = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = unwrap_len(&map, at, len);
        let removed = remove_in(&mut map, at, len);
        let interval = (at, at.saturating_add(len.max(1)));
        let cpu_write_token = super::queue::pending_cpu_write_token(&[interval]);
        let held_overlap = super::queue::has_held_cpu_write_overlap(&[interval]);
        (removed, cpu_write_token, held_overlap, interval)
    };
    let outcome = drain_overlapping_cpu_writes(&[interval], cpu_write_token, held_overlap, false, true);
    let mut wait_token = finish_deferred_removed(removed);
    if outcome == super::queue::DrainOutcome::TimedOutCancelled && wait_token.is_none() {
        let tok = super::queue::pending_token();
        if tok != 0 {
            wait_token = Some(tok);
        }
    }
    (wait_token, outcome)
}

/// Batched version of [`unwrap_deferred`] for an `XMemUnmap` spanning many
/// physical-page views: acquires `BUILDING.write`, `WRAPS.write`, and
/// `SPANS.write` once across all coalesced intervals instead of once per page.
pub(crate) fn unwrap_deferred_batch(ranges: &[(usize, usize)]) -> (Option<u64>, super::queue::DrainOutcome) {
    if ranges.is_empty() {
        return (None, super::queue::DrainOutcome::Drained);
    }
    if ranges.len() == 1 {
        let (at, len) = ranges[0];
        return unwrap_deferred(at, len);
    }
    if super::metal().is_none() {
        return (None, super::queue::DrainOutcome::Drained);
    }
    let intervals = coalesce_ranges(ranges);
    if intervals.is_empty() {
        return (None, super::queue::DrainOutcome::Drained);
    }
    {
        let mut splits = SPLITS.lock().unwrap_or_else(|e| e.into_inner());
        if !splits.is_empty() {
            for &(s, e) in &intervals {
                splits.retain(|&k, _| k < s || k >= e);
            }
        }
    }
    let (removed, cpu_write_token, held_overlap) = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let removed = remove_intervals_in(&mut map, &intervals);
        let cpu_write_token = super::queue::pending_cpu_write_token(&intervals);
        let held_overlap = super::queue::has_held_cpu_write_overlap(&intervals);
        (removed, cpu_write_token, held_overlap)
    };
    let outcome = drain_overlapping_cpu_writes(&intervals, cpu_write_token, held_overlap, false, true);
    let mut wait_token = finish_deferred_removed(removed);
    if outcome == super::queue::DrainOutcome::TimedOutCancelled && wait_token.is_none() {
        let tok = super::queue::pending_token();
        if tok != 0 {
            wait_token = Some(tok);
        }
    }
    (wait_token, outcome)
}

/// Drains any pending or held CPU-side completion writes targeting `[at, at + len)`
/// even when the range currently has no live Metal wrap (e.g., remapping fresh
/// physical pages onto a previously unmapped placeholder VA).
pub(crate) fn drain_cpu_writes(at: usize, len: usize) -> super::queue::DrainOutcome {
    if len == 0 || !super::queue::has_pending_or_held_cpu_writes() {
        return super::queue::DrainOutcome::Drained;
    }
    if super::metal().is_none() {
        return super::queue::DrainOutcome::Drained;
    }
    let interval = (at, at.saturating_add(len));
    let (cpu_write_token, held_overlap) = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        (
            super::queue::pending_cpu_write_token(&[interval]),
            super::queue::has_held_cpu_write_overlap(&[interval]),
        )
    };
    drain_overlapping_cpu_writes(&[interval], cpu_write_token, held_overlap, false, true)
}

fn remove_in(map: &mut WrapsTable, at: usize, len: usize) -> Removed {
    let end = at.saturating_add(len.max(1));
    remove_intervals_in(map, &[(at, end)])
}

fn remove_intervals_in(map: &mut WrapsTable, intervals: &[(usize, usize)]) -> Removed {
    let mut removed = Removed::default();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    let mut removed_owned_spans: Vec<(usize, usize, Option<u32>)> = Vec::new();
    // Spans over any of the intervals go first (with their typed views).
    {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let mut gone: Vec<(usize, usize)> = Vec::new();
        for &(at, end) in intervals {
            let lo = at.saturating_sub(max_len);
            gone.extend(spans.range((lo, 0)..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k));
        }
        gone.sort_unstable();
        gone.dedup();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
                removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    removed_owned_spans.push((key.0, key.1, w.page_id()));
                    removed.wraps.push(w);
                } else if let Some(id) = w.page_id()
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
            }
        }
        if !removed_owned_spans.is_empty() {
            let new_max = spans.keys().map(|&(_, l)| l as u64).max().unwrap_or(0);
            SPAN_MAX.store(new_max, Ordering::Relaxed);
        }
    }
    // Wraps never overlap: collect all wraps overlapping any interval.
    let mut overlapping: Vec<usize> = Vec::new();
    for &(at, end) in intervals {
        overlapping.extend(
            map.range(..end)
                .rev()
                .take_while(|&(&start, w)| start + w.len > at)
                .map(|(&start, _)| start),
        );
    }
    overlapping.sort_unstable();
    overlapping.dedup();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.page_id() {
                let left = &map.map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
            let used = w.touched.load(Ordering::Acquire) || w.detiled.load(Ordering::Acquire);
            if used || exposed || !views.is_empty() {
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    // Restore page-table ownership and cacheability for surviving wraps that
    // were covered by a removed owned span.
    for (s, l, span_id) in removed_owned_spans {
        for (_, cw) in map.range(s..s + l) {
            cw.covered_by_owned_span.store(false, Ordering::Release);
            crate::descriptor::metal::unmark_wrap_dead(cw.wrap_id);
        }
        if let Some(id) = span_id {
            let left = &map.map;
            let (live, _) =
                super::pages::unmap(id, s as u64, l as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
            if live {
                removed.ids.push(id);
            }
        }
    }
    note_removed_wraps(&removed_wrap_ids);
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Box<Wrap>>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.page_id()?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap) so far.
pub(crate) fn counts() -> (u64, usize, u64, u64, u64) {
    let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner()).len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}

/// Returns true if no wrap in `WRAPS` overlaps `[lo, hi)`.
pub(crate) fn range_unwrapped(lo: usize, hi: usize) -> bool {
    if lo >= hi {
        return true;
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    !has_overlap(&map, lo, hi - lo)
}

/// Returns merged, sorted `[start, end)` intervals of live wraps overlapping
/// `[lo, hi)` under a single `WRAPS.read()` hold so texture refresh can test
/// many pages and subresources without repeated lock acquisitions.
fn wrapped_spans_in_map(map: &WrapsTable, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if lo >= hi {
        return Vec::new();
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    let start_key = map
        .range(..=lo)
        .next_back()
        .filter(|&(s, w)| s.saturating_add(w.len) > lo)
        .map_or(lo, |(&s, _)| s);
    for (&s, w) in map.range(start_key..hi) {
        let a = s.max(lo);
        let b = s.saturating_add(w.len).min(hi);
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some((_, end)) if a <= *end => *end = (*end).max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

pub(crate) fn wrapped_spans_in(lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if lo >= hi {
        return Vec::new();
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    wrapped_spans_in_map(&map, lo, hi)
}

/// Snapshots live wrapped spans for a batch of `[lo, hi)` ranges under a single
/// `WRAPS.read()` hold, avoiding per-texture lock bouncing across detile workers.
pub(crate) fn wrapped_spans_batch(ranges: &[(usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    ranges
        .iter()
        .map(|&(lo, hi)| wrapped_spans_in_map(&map, lo, hi))
        .collect()
}

/// Frames since last use that split [`age_buckets`]: up to 60, 300 and
/// 1800, then older.
const AGE_EDGES: [u64; 3] = [60, 300, 1800];

/// Bytes of `(age in frames, len)` entries by [`AGE_EDGES`].
fn age_buckets(entries: &[(u64, u64)]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for &(age, len) in entries {
        let k = AGE_EDGES.iter().position(|&edge| age <= edge).unwrap_or(AGE_EDGES.len());
        out[k] += len;
    }
    out
}

/// Diagnostic breakdown of `WRAPS` and `SPANS` (called only when `MACBOX_METAL_STATS` is set).
///
/// `wrap_age` splits the resident owned wraps and spans (the residency
/// set's `w=`) by frames since MacBox last handed them to GPU work, and
/// `idle300_nouse` is the part idle over 300 frames that no live
/// descriptor-heap slot points into either: what dropping idle wraps from
/// the residency set could save.
pub(crate) fn debug_stats() -> String {
    let (mut wo_c, mut wo_b, mut ws_c, mut ws_b) = (0u64, 0u64, 0u64, 0u64);
    let now = crate::frame::current();
    // Owned wraps and spans: (age, len, wrap id).
    let mut owned: Vec<(u64, u64, u64)> = Vec::new();
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for w in map.values() {
            if w.owned {
                wo_c += 1;
                wo_b += w.len as u64;
                owned.push((now.saturating_sub(w.last_used.load(Ordering::Relaxed)), w.len as u64, w.wrap_id));
            } else {
                ws_c += 1;
                ws_b += w.len as u64;
            }
        }
    }
    let (mut sr_c, mut sr_b, mut sr_hot, mut sb_c, mut sb_b, mut sv_c) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        for w in spans.values() {
            if w.owned {
                owned.push((now.saturating_sub(w.last_used.load(Ordering::Relaxed)), w.len as u64, w.wrap_id));
            }
            if !w.owned {
                sv_c += 1;
            } else if w.page_id().is_some() {
                sr_c += 1;
                sr_b += w.len as u64;
                if now.saturating_sub(w.last_used.load(Ordering::Relaxed)) <= 10 {
                    sr_hot += 1;
                }
            } else {
                sb_c += 1;
                sb_b += w.len as u64;
            }
        }
    }
    let (pin_cnt, pin_buried) = {
        let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.as_ref().map_or((0, 0), |s| (s.counts.len(), s.buried.len()))
    };
    let grave_cnt = GRAVE.lock().unwrap_or_else(|e| e.into_inner()).len();
    let ages = age_buckets(&owned.iter().map(|&(age, len, _)| (age, len)).collect::<Vec<_>>());
    // Outside the wrap locks: `has_live_uses` takes the descriptor locks.
    let idle_unused: u64 = owned
        .iter()
        .filter(|&&(age, _, id)| age > AGE_EDGES[1] && !crate::descriptor::metal::has_live_uses(id))
        .map(|&(_, len, _)| len)
        .sum();
    format!(
        "wraps_own={wo_c}({}M) wraps_slice={ws_c}({}M) spans_root={sr_c}({}M hot10={sr_hot}) spans_buf={sb_c}({}M) spans_virt={sv_c} pin={pin_cnt}(buried={pin_buried}) grave={grave_cnt} wrap_age=(<=60:{}M <=300:{}M <=1800:{}M older:{}M idle300_nouse={}M)",
        wo_b >> 20, ws_b >> 20, sr_b >> 20, sb_b >> 20,
        ages[0] >> 20, ages[1] >> 20, ages[2] >> 20, ages[3] >> 20, idle_unused >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ColdFixture {
        out: Mutex<Option<std::collections::HashMap<Handle, usize>>>,
        count: AtomicUsize,
        back: AtomicU64,
    }

    impl ColdFixture {
        fn new(handles: &[Handle]) -> Self {
            Self {
                out: Mutex::new(Some(handles.iter().map(|&h| (h, 1)).collect())),
                count: AtomicUsize::new(handles.len()),
                back: AtomicU64::new(0),
            }
        }

        fn ensure(&self, handle: Handle, restore: impl FnOnce(Handle)) {
            ensure_resident_with(handle, &self.out, &self.count, &self.back, restore);
        }
    }

    fn concurrent_cold_restores(second: Handle) {
        use std::{sync::{Arc, mpsc}, thread, time::Duration};
        const FIRST: Handle = 1;
        let handles = if second == FIRST { vec![FIRST] } else { vec![FIRST, second] };
        let state = Arc::new(ColdFixture::new(&handles));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let first = {
            let state = Arc::clone(&state);
            thread::spawn(move || state.ensure(FIRST, |h| {
                assert_eq!(h, FIRST);
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            }))
        };
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("first restore started");
        let while_restoring = state.count.load(Ordering::Acquire);
        let back_while_restoring = state.back.load(Ordering::Relaxed);
        let second_thread = {
            let state = Arc::clone(&state);
            thread::spawn(move || {
                started_tx.send(()).unwrap();
                state.ensure(second, |h| { assert_eq!(h, second); });
                done_tx.send(()).unwrap();
            })
        };
        started_rx.recv_timeout(Duration::from_secs(5)).expect("second started");
        let returned_early = done_rx.recv_timeout(Duration::from_millis(250)).is_ok();
        release_tx.send(()).unwrap();
        first.join().unwrap();
        second_thread.join().unwrap();
        assert_eq!(while_restoring, handles.len(), "a pending restore must remain counted");
        assert_eq!(back_while_restoring, 0, "a pending restore is not yet complete");
        assert!(!returned_early, "another lookup must wait until the restore finishes");
        assert_eq!(state.count.load(Ordering::Acquire), 0);
        assert_eq!(state.back.load(Ordering::Relaxed), handles.len() as u64);
        assert!(state.out.lock().unwrap().as_ref().unwrap().is_empty());
    }

    #[test]
    fn concurrent_cold_restore_of_same_handle_waits() {
        concurrent_cold_restores(1);
    }

    #[test]
    fn concurrent_cold_restore_of_distinct_handles_stays_consistent() {
        concurrent_cold_restores(2);
    }

    #[test]
    fn cold_restore_fast_path_and_unrelated_handle_leave_state_unchanged() {
        use std::{sync::mpsc, thread, time::Duration};
        let empty = ColdFixture::new(&[]);
        let lock = empty.out.lock().unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        thread::scope(|s| {
            let worker = s.spawn(|| {
                empty.ensure(1, |_| panic!("empty fast path must not restore"));
                done_tx.send(()).unwrap();
            });
            let bypassed_lock = done_rx.recv_timeout(Duration::from_secs(1)).is_ok();
            drop(lock);
            worker.join().unwrap();
            assert!(bypassed_lock, "empty fast path must not acquire the mutex");
        });
        assert_eq!(empty.count.load(Ordering::Relaxed), 0);
        assert_eq!(empty.back.load(Ordering::Relaxed), 0);
        let one = ColdFixture::new(&[1]);
        one.ensure(2, |_| panic!("unrelated handle must not restore"));
        assert_eq!(one.count.load(Ordering::Relaxed), 1);
        assert_eq!(one.back.load(Ordering::Relaxed), 0);
        assert_eq!(one.out.lock().unwrap().as_ref().unwrap().len(), 1);
        one.ensure(1, |_| {});
        assert_eq!(one.count.load(Ordering::Relaxed), 0);
        assert_eq!(one.back.load(Ordering::Relaxed), 1);
    }

    /// A CPU-only commit deferred with split wraps on, of which GPU work
    /// promoted one middle chunk, is freed with `unwrap(at, 0)`: the whole
    /// commit's length is recorded, so the deferred pieces before and after
    /// the promoted chunk go too, not only the one starting at `at`.
    #[test]
    fn freeing_a_partly_promoted_split_commit_drops_every_deferred_piece() {
        const MIB: usize = 1 << 20;
        let (at, len, chunk) = (0x4000_0000, 8 * MIB, MIB);
        let mut deferred = BTreeMap::new();
        let mut splits = BTreeMap::new();
        deferred.insert(at, (len, false));
        record_split(&mut splits, at, len, chunk);

        let promoted = take_deferred_covering_in(&mut deferred, at + 3 * MIB + 5, chunk);
        assert_eq!(promoted, Some((at + 3 * MIB, MIB, false)));
        let pieces: Vec<_> = deferred.iter().map(|(&s, &(l, _))| (s, l)).collect();
        assert_eq!(pieces, [(at, 3 * MIB), (at + 4 * MIB, 4 * MIB)]);

        // No wrap starts at `at`: only the middle chunk was wrapped.
        let whole = unwrap_len_in(&mut splits, None, at, 0);
        assert_eq!(whole, len);
        remove_deferred_in(&mut deferred, at, whole);
        assert!(deferred.is_empty(), "left deferred over freed memory: {deferred:?}");
        assert!(splits.is_empty());
    }

    /// Commits that are not wrapped in pieces leave no record, and
    /// `unwrap(at, 0)` covers the wrap starting at `at` as before.
    #[test]
    fn unsplit_commits_unwrap_the_wrap_at_their_start() {
        const MIB: usize = 1 << 20;
        let mut splits = BTreeMap::new();
        record_split(&mut splits, 0x4000_0000, MIB, MIB); // one chunk
        record_split(&mut splits, 0x4000_1000, 8 * MIB, MIB); // not 64 KiB aligned
        record_split(&mut splits, 0x5000_0000, 8 * MIB, 0); // splitting off
        assert!(splits.is_empty());
        assert_eq!(unwrap_len_in(&mut splits, Some(2 * MIB), 0x4000_0000, 0), 2 * MIB);
        assert_eq!(unwrap_len_in(&mut splits, None, 0x4000_0000, 0), 1);
    }

    #[test]
    fn wrap_ages_split_at_60_300_and_1800_frames() {
        let entries = [(0, 1), (60, 2), (61, 4), (300, 8), (301, 16), (1800, 32), (1801, 64), (u64::MAX, 128)];
        assert_eq!(age_buckets(&entries), [3, 12, 48, 192]);
        assert_eq!(age_buckets(&[]), [0; 4]);
    }

    #[test]
    fn neighbours_of_an_unwrapped_address_are_the_closest_wraps_either_side() {
        let m = map(&[(0x1000, 0x1000, 0), (0x8000, 0x2000, 0), (0x20000, 0x1000, 0)]);
        let (below, above) = neighbours_in(&m, 0xc000);
        assert_eq!(below, Some(Neighbour { base: 0x8000, len: 0x2000, distance: 0x2000 }));
        assert_eq!(above, Some(Neighbour { base: 0x20000, len: 0x1000, distance: 0x14000 }));
        // Right past a wrap's end: distance 0 below.
        assert_eq!(neighbours_in(&m, 0x2000).0, Some(Neighbour { base: 0x1000, len: 0x1000, distance: 0 }));
        // Before every wrap and after every wrap.
        assert_eq!(neighbours_in(&m, 0x10), (None, Some(Neighbour { base: 0x1000, len: 0x1000, distance: 0xff0 })));
        assert_eq!(neighbours_in(&m, 0x30000), (Some(Neighbour { base: 0x20000, len: 0x1000, distance: 0xf000 }), None));
        assert_eq!(neighbours_in(&BTreeMap::new(), 0x1000), (None, None));
    }

    fn map(wraps: &[(usize, usize, u64)]) -> WrapsTable {
        let mut table = WrapsTable::new();
        for &(at, len, gpu) in wraps {
            table.insert(
                at,
                Wrap {
                    len,
                    handle: at as u64,
                    base_offset: 0,
                    gpu,
                    id: Wrap::new_page_id(Some(at as u32 >> 16)),
                    wrap_id: at as u64,
                    owned: true,
                    covered_by_owned_span: AtomicBool::new(false),
                    touched: AtomicBool::new(false),
                    detiled: AtomicBool::new(false),
                    promotion: None,
                    last_used: AtomicU64::new(0),
                },
            );
        }
        table
    }

    #[test]
    fn concurrent_first_use_waits_for_lazy_wrap_registration() {
        use std::{sync::mpsc, thread, time::Duration};

        let start = 0x10000;
        let mut table = map(&[(start, 0x10000, 0x9000_0000)]);
        let wrap = table.map.get_mut(&start).unwrap();
        wrap.promotion = Some(Once::new());
        wrap.set_page_id(None);
        let wrap = &**wrap;
        let (entered, registering) = mpsc::sync_channel(0);
        let (ready, reading) = mpsc::sync_channel(0);
        let (returned, observed) = mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(move || {
                wrap.promote_if_lazy(|| {
                    entered.send(()).unwrap();
                    reading.recv().unwrap();
                    // Keep registration in flight while the second lookup runs.
                    let _ = observed.recv_timeout(Duration::from_millis(200));
                    wrap.set_page_id(Some(7));
                });
            });
            registering.recv().unwrap();
            ready.send(()).unwrap();
            let place = place_in(start, wrap, start);
            let _ = returned.send(());
            assert_eq!(place.id, Some(7));
        });
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    /// A texture upload's detile leaves its wrap untouched, so memory only
    /// detiled from stays evictable under pressure, but detiled: its release
    /// still waits for the GPU, as a view's does. Only a wrap no GPU work
    /// was handed goes without waiting.
    #[test]
    fn a_detiled_wrap_stays_untouched_but_its_release_waits_for_the_gpu() {
        const AT: usize = 0x7e57_0000;
        let mut m = WrapsTable::new();
        for (i, at) in [AT, AT + 0x1_0000, AT + 0x2_0000].into_iter().enumerate() {
            m.insert(
                at,
                Wrap {
                    len: 0x1_0000,
                    handle: 0,
                    base_offset: 0,
                    gpu: 0x9000_0000 + at as u64,
                    id: Wrap::new_page_id(None),
                    wrap_id: 0x7e57_0000_0000 + i as u64,
                    owned: false,
                    covered_by_owned_span: AtomicBool::new(false),
                    touched: AtomicBool::new(false),
                    detiled: AtomicBool::new(false),
                    promotion: None,
                    last_used: AtomicU64::new(0),
                },
            );
        }
        let flags = |m: &WrapsTable, at: usize| {
            let (_, w) = m.find_wrap(at).expect("a wrap");
            (w.touched.load(Ordering::Acquire), w.detiled.load(Ordering::Acquire))
        };
        assert_eq!(find_for_detile(&m, AT + 0x100).map(|p| p.gpu), Some(0x9000_0000 + AT as u64 + 0x100));
        assert_eq!(flags(&m, AT), (false, true), "detiled from, not touched");
        assert!(find(&m, AT + 0x1_0100).is_some());
        assert_eq!(flags(&m, AT + 0x1_0000), (true, false), "a view touches it");
        assert_eq!(flags(&m, AT + 0x2_0000), (false, false), "nothing handed out");

        assert!(!remove_in(&mut m, AT + 0x2_0000, 0x1_0000).needs_wait, "no GPU work had it");
        assert!(remove_in(&mut m, AT, 0x1_0000).needs_wait, "an upload may still read it");
        assert!(remove_in(&mut m, AT + 0x1_0000, 0x1_0000).needs_wait, "a view may still use it");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: three contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + (k << 16), 1 << 16);
        }
        let short = translate(base as u64, 2 << 16).expect("2-page span");
        let long = translate(base as u64, 3 << 16).expect("3-page span");
        assert_ne!(short.handle, long.handle, "longer range made a canonical merged span");
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter owned span is retired when merged");
            assert!(spans.contains_key(&(base, 3 << 16)), "longer canonical span is tracked");
        }
        let recheck = translate(base as u64, 2 << 16).expect("2-page lookup hits canonical span");
        assert_eq!(recheck.handle, long.handle, "shorter lookup resolves to canonical longer span");
        unwrap(base, 3 << 16);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter span absent after unwrap");
            assert!(!spans.contains_key(&(base, 3 << 16)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_root_view_across_slices_makes_their_lazy_section_resident() {
        let name = "a_root_view_across_slices_makes_their_lazy_section_resident";
        if super::super::metal().is_none() || !crate::watch::wine_darwin() {
            println!("SKIPPED {name}: requires the Metal bridge under macOS Wine");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(2 * PAGE).expect("MetalPhysicalHeap");
        // A spare page on each side, so no unrelated wrap can join the span.
        // SAFETY: fresh VA range, its middle two pages remapped onto `heap`.
        let region = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(region, 0);
        let base = region + PAGE;
        for k in 0..2 {
            // SAFETY: our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
        }
        let section = heap.slice(0).0;
        assert!(lazy_phys_pending(section), "nothing has used the section yet");

        let place = translate_root_view(base as u64).expect("a span over both slices");
        assert_eq!(place.handle, section);
        assert_eq!(place.left, 2 * PAGE, "the view does not reach across both slices");
        let pending = lazy_phys_pending(section);

        unwrap(base, 2 * PAGE);
        // SAFETY: our reservation, no longer mapped by the registry.
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
        assert!(!pending, "the GPU was handed a section outside the residency set");
    }

    #[test]
    fn a_page_table_cover_makes_a_neighbouring_lazy_section_resident() {
        let name = "a_page_table_cover_makes_a_neighbouring_lazy_section_resident";
        if super::super::metal().is_none() || !crate::watch::wine_darwin() {
            println!("SKIPPED {name}: requires the Metal bridge under macOS Wine");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        // Two sections, as one allocation split into chunks has: the last page
        // of one and the first of the next, mapped side by side.
        let low = crate::alias::MetalPhysicalHeap::new(PAGE).expect("MetalPhysicalHeap");
        let high = crate::alias::MetalPhysicalHeap::new(PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh VA range, its middle two pages remapped onto the sections.
        let region = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(region, 0);
        let base = region + PAGE;
        for (k, heap) in [&low, &high].into_iter().enumerate() {
            // SAFETY: our committed view, the section outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, 0, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(0);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
        }
        let (low_section, high_section) = (low.slice(0).0, high.slice(0).0);
        assert!(lazy_phys_pending(low_section) && lazy_phys_pending(high_section), "nothing has used the sections yet");

        // A draw uses memory in the first section only; naming it covers the
        // contiguous wraps too, and the tables then hold the second section's
        // GPU address for any shader that follows a pointer into it.
        let place = translate(base as u64, 16).expect("the first slice");
        assert_eq!(place.handle, low_section);
        super::super::pages::name_holding(base as u64, 16);
        let pending = (lazy_phys_pending(low_section), lazy_phys_pending(high_section));

        unwrap(base, 2 * PAGE);
        drop((low, high));
        // SAFETY: our reservation, no longer mapped by the registry.
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
        assert!(!pending.0, "the translated section stayed outside the residency set");
        assert!(!pending.1, "the page table names a section outside the residency set");
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::wine_darwin() {
            println!("SKIPPED {name}: requires macOS Wine mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn wrap_cache_guard_tracks_2way_sets_and_persists_until_unmap() {
        let g1 = WrapCacheGuard::enter();
        let stride = (WRAP_CACHE_SETS as u64) << 16;
        let stamp1 = WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            let s = c.stamp;
            // Two distinct wraps hashing to the same 64 KiB set.
            let a = CachedWrap { stamp: s, start: 0x1000_0000, end: 0x1001_0000, base_offset: 0, base_gpu: 0x1000, handle: 1, id: Some(1), wrap_id: 1, is_single: true };
            let b = CachedWrap { stamp: s, start: 0x1000_0000 + stride, end: 0x1001_0000 + stride, base_offset: 0, base_gpu: 0x2000, handle: 2, id: Some(2), wrap_id: 2, is_single: false };
            let set_idx = ((a.start >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert_eq!(set_idx, ((b.start >> 16) as usize) & (WRAP_CACHE_SETS - 1));
            c.sets[set_idx][0] = a;
            c.sets[set_idx][1] = b;
            assert_eq!(c.sets[set_idx][0].lookup(s, 0x1000_0400, 0x1000_0500).map(|(p, single)| (p.gpu, single)), Some((0x1400, true)));
            assert_eq!(c.sets[set_idx][1].lookup(s, 0x1000_0800 + stride, 0x1000_0900 + stride).map(|(p, single)| (p.gpu, single)), Some((0x2800, false)));
            s
        });
        drop(g1);
        // Same UNMAP_EPOCH + frame keeps the TLS wrap cache warm across guard re-entries.
        let g2 = WrapCacheGuard::enter();
        WRAP_CACHE.with(|c| {
            let c = c.borrow();
            assert_eq!(c.stamp, stamp1, "unchanged UNMAP_EPOCH keeps cache warm");
            let set_idx = ((0x1000_0000u64 >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert_eq!(c.sets[set_idx][0].lookup(c.stamp, 0x1000_0400, 0x1000_0500).map(|(p, _)| p.gpu), Some(0x1400));
        });
        drop(g2);
        // Bumping UNMAP_EPOCH invalidates stale cache entries on next guard entry.
        note_removed_wraps(&[999_999]);
        let g3 = WrapCacheGuard::enter();
        WRAP_CACHE.with(|c| {
            let c = c.borrow();
            assert_ne!(c.stamp, stamp1, "UNMAP_EPOCH advance bumps generation stamp");
            let set_idx = ((0x1000_0000u64 >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert!(c.sets[set_idx][0].lookup(c.stamp, 0x1000_0400, 0x1000_0500).is_none());
            assert!(c.sets[set_idx][1].lookup(c.stamp, 0x1000_0800 + stride, 0x1000_0900 + stride).is_none());
        });
        drop(g3);
    }

    #[test]
    fn wraps_table_dir_handles_aligned_multipage_subpage_and_remove() {
        let mut t = map(&[
            (0x1_0000, 0x2_0000, 0x9000_0000),
            (0x5_0000, 0x4000, 0x7000_0000),
            (0x5_8000, 0x4000, 0x7100_0000),
        ]);
        assert_eq!(find(&t, 0x1_8000).map(|p| p.gpu), Some(0x9000_8000));
        assert_eq!(find(&t, 0x2_ffff).map(|p| p.gpu), Some(0x9001_ffff));
        assert_eq!(find(&t, 0x3_0000), None);
        // Sub-page collision on page 5 falls back cleanly to BTreeMap.
        assert_eq!(find(&t, 0x5_1000).map(|p| p.gpu), Some(0x7000_1000));
        assert_eq!(find(&t, 0x5_5000), None);
        assert_eq!(find(&t, 0x5_9000).map(|p| p.gpu), Some(0x7100_1000));
        // Removal clears directory entries and exposes miss immediately.
        assert!(t.remove(&0x1_0000).is_some());
        assert_eq!(find(&t, 0x1_8000), None);
        assert_eq!(find(&t, 0x2_8000), None);
        assert!(t.remove(&0x5_0000).is_some());
        assert_eq!(find(&t, 0x5_1000), None);
        assert_eq!(find(&t, 0x5_9000).map(|p| p.gpu), Some(0x7100_1000));
    }

    #[test]
    fn new_buffer_zeroed_and_unzeroed_work_on_metal_heap() {
        let name = "new_buffer_zeroed_and_unzeroed_work_on_metal_heap";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        const LEN: usize = 64 << 10;
        let dirty = m.new_buffer_unzeroed(LEN).expect("unzeroed buffer");
        // SAFETY: `dirty.cpu` points to `LEN` writable bytes owned until release.
        unsafe {
            std::ptr::write_bytes(dirty.cpu as *mut u8, 0x5a, LEN);
            assert_eq!((dirty.cpu as *const u8).read_volatile(), 0x5a);
        }
        m.release(dirty.handle);

        let zeroed = m.new_buffer(LEN).expect("zeroed buffer");
        // SAFETY: `zeroed.cpu` points to `LEN` readable bytes owned until release.
        let slice = unsafe { std::slice::from_raw_parts(zeroed.cpu as *const u8, LEN) };
        assert!(slice.iter().all(|&b| b == 0), "new_buffer must still zero reused heap buffers");
        m.release(zeroed.handle);
    }

    #[test]
    fn has_overlap_detects_partial_and_exact_overlaps_but_not_adjacent() {
        let m = map(&[(0x2_0000, 0x2_0000, 0), (0x6_0000, 0x1_0000, 0)]);
        assert!(!has_overlap(&m, 0x1_0000, 0x1_0000), "adjacent before");
        assert!(!has_overlap(&m, 0x4_0000, 0x2_0000), "exact gap between wraps");
        assert!(!has_overlap(&m, 0x7_0000, 0x1_0000), "adjacent after");
        assert!(has_overlap(&m, 0x1_0000, 0x2_0000), "overlaps start");
        assert!(has_overlap(&m, 0x3_0000, 0x2_0000), "overlaps end");
        assert!(has_overlap(&m, 0x2_0000, 0x1_0000), "inside wrap");
        assert!(has_overlap(&m, 0x1_0000, 0x8_0000), "covers all wraps");
    }

    #[test]
    fn coalesce_ranges_merges_adjacent_and_overlapping_views() {
        let out = coalesce_ranges(&[
            (0x3_0000, 0x1_0000),
            (0x1_0000, 0x1_0000),
            (0x2_0000, 0x1_0000),
            (0x8_0000, 0x2_0000),
            (0x9_0000, 0x2_0000),
        ]);
        assert_eq!(out, vec![(0x1_0000, 0x4_0000), (0x8_0000, 0xb_0000)]);
    }

    #[test]
    fn select_evictable_spans_picks_subsumed_and_oldest_cold_owned_spans() {
        let entries = [
            // Subsumed owned span (covered by 0x1000..+0x4000), age 10 >= 4 -> evict.
            (0x1000, 0x2000, true, 190),
            // Enclosing owned span (fresh), age 1 -> keep.
            (0x1000, 0x4000, true, 199),
            // Subsumed virtual span, age 10 < 30 -> keep; age 40 >= 30 -> evict.
            (0x2000, 0x1000, false, 190),
            (0x3000, 0x1000, false, 160),
            // Cold standalone owned spans exceeding byte limit (0x1000 each, limit 0x5000).
            (0x10_0000, 0x2000, true, 10),
            (0x20_0000, 0x2000, true, 15),
            (0x30_0000, 0x2000, true, 195), // fresh (< min_age 180) -> keep
        ];
        let picked = select_evictable_spans(&entries, 200, 180, 0x5000, 10, 64, &mut |_, _| false);
        assert_eq!(picked, vec![(0x1000, 0x2000), (0x3000, 0x1000), (0x10_0000, 0x2000), (0x20_0000, 0x2000)]);
    }

    #[test]
    fn select_evictable_spans_pinned_spans_do_not_use_the_eviction_quota() {
        // Enclosing fresh owned span, so the 300 spans below are subsumed by it.
        let mut entries = vec![(0x1000, 0x100_0000, true, 199)];
        // 300 old subsumed owned spans, all named by a live descriptor.
        let pinned_range = 0x1100..=0x1000 + 300 * 0x100;
        for i in 1..=300 {
            entries.push((0x1000 + i * 0x100, 0x100, true, 10));
        }
        // One old standalone owned span; owned bytes exceed the limit only because of it.
        entries.push((0x2000_0000, 0x2000, true, 10));
        // Quota 64: before the fix the 300 pinned spans filled it and the cold span was never picked.
        let picked = select_evictable_spans(&entries, 200, 180, 0x1000, 0, 64, &mut |s, _| pinned_range.contains(&s));
        assert_eq!(picked, vec![(0x2000_0000, 0x2000)]);
    }

    #[test]
    fn segment_valid_skips_unrelated_unmaps_and_detects_pinned_unmap_or_short_root_grow() {
        let (u0, g0) = epochs();
        let mut pins = Pins::default();
        pins.wrap_ids.insert(101);
        pins.wrap_ids.insert(202);
        assert!(segment_valid(&pins, u0, g0), "fresh segment valid");

        // Unrelated wrap removal must NOT invalidate this segment.
        note_removed_wraps(&[999_001, 999_002]);
        assert!(segment_valid(&pins, u0, g0), "unrelated unmap keeps segment valid");

        // Adjacent wrap growth at an unrelated address must NOT invalidate this
        // segment, even when it has short roots.
        pins.short_root_ends.insert(0x4000_0000);
        note_grown_wrap(0x8000_0000);
        assert!(segment_valid(&pins, u0, g0), "unrelated grow keeps short-root segment valid");

        // Adjacent wrap growth starting right at a recorded short-root end DOES invalidate.
        note_grown_wrap(0x4000_0000);
        assert!(!segment_valid(&pins, u0, g0), "matching short-root grow invalidates segment");
        pins.short_root_ends.clear();

        // Removing one of this segment's own wraps MUST invalidate it.
        let (u1, g1) = epochs();
        assert!(segment_valid(&pins, u1, g1));
        note_removed_wraps(&[202]);
        assert!(!segment_valid(&pins, u1, g1), "removing a pinned wrap invalidates segment");
    }

    #[test]
    fn select_cold_unexposed_wraps_protects_touched_lazy_exposed_pinned_and_young() {
        let mut exposed = std::collections::HashSet::new();
        exposed.insert(10u32);
        let mut pinned_handles = std::collections::HashSet::new();
        pinned_handles.insert(500u64);
        let mut pinned_wids = std::collections::HashSet::new();
        pinned_wids.insert(200u64);

        let entries = vec![
            // Not owned (slice): must never be selected.
            ColdWrapCandidate { start: 0x1000, len: 64 << 20, handle: 1, wrap_id: 1, page_id: Some(1), owned: false, touched: false, lazy: false, last_used: 0 },
            // Touched: must never be selected.
            ColdWrapCandidate { start: 0x2000, len: 64 << 20, handle: 2, wrap_id: 2, page_id: Some(2), owned: true, touched: true, lazy: false, last_used: 0 },
            // Lazy (already not resident): must never be selected.
            ColdWrapCandidate { start: 0x3000, len: 64 << 20, handle: 3, wrap_id: 3, page_id: None, owned: true, touched: false, lazy: true, last_used: 0 },
            // Exposed or proactively covered in GPU page tables: must never be selected.
            ColdWrapCandidate { start: 0x4000, len: 64 << 20, handle: 4, wrap_id: 4, page_id: Some(10), owned: true, touched: false, lazy: false, last_used: 0 },
            // Pinned handle in PIN_STATE: must never be selected.
            ColdWrapCandidate { start: 0x4800, len: 64 << 20, handle: 500, wrap_id: 5, page_id: Some(5), owned: true, touched: false, lazy: false, last_used: 0 },
            // Pinned by live descriptor slot: must never be selected.
            ColdWrapCandidate { start: 0x5000, len: 64 << 20, handle: 6, wrap_id: 200, page_id: Some(6), owned: true, touched: false, lazy: false, last_used: 0 },
            // Too young (age 299 < 300): must never be selected.
            ColdWrapCandidate { start: 0x6000, len: 64 << 20, handle: 7, wrap_id: 7, page_id: Some(7), owned: true, touched: false, lazy: false, last_used: 701 },
            // Eligible A: age 500, 16 MiB.
            ColdWrapCandidate { start: 0x7000, len: 16 << 20, handle: 8, wrap_id: 8, page_id: Some(8), owned: true, touched: false, lazy: false, last_used: 500 },
            // Eligible B: age 900, 32 MiB (oldest -> second after larger C).
            ColdWrapCandidate { start: 0x8000, len: 32 << 20, handle: 9, wrap_id: 9, page_id: Some(9), owned: true, touched: false, lazy: false, last_used: 100 },
            // Eligible C: age 900, 64 MiB (same oldest age, larger -> first).
            ColdWrapCandidate { start: 0x9000, len: 64 << 20, handle: 10, wrap_id: 10, page_id: None, owned: true, touched: false, lazy: false, last_used: 100 },
        ];

        let chosen = select_cold_unexposed_wraps(
            &entries,
            1000,
            300,
            &exposed,
            &pinned_handles,
            &pinned_wids,
            32,
        );
        assert_eq!(
            chosen,
            vec![
                (0x9000, 64 << 20, 10),
                (0x8000, 32 << 20, 9),
                (0x7000, 16 << 20, 8),
            ]
        );

        let capped = select_cold_unexposed_wraps(
            &entries,
            1000,
            300,
            &exposed,
            &pinned_handles,
            &pinned_wids,
            1,
        );
        assert_eq!(capped, vec![(0x9000, 64 << 20, 10)]);
    }

    #[test]
    fn translate_paged_wraps_resolves_multi_wrap_and_rejects_gaps() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(_) = super::super::metal() else {
            println!("SKIPPED translate_paged_wraps_resolves_multi_wrap_and_rejects_gaps: no Metal bridge");
            return;
        };
        const PAGE: usize = 1 << 16;
        // Allocate a 3-page region and wrap pages 0 and 1 separately (leaving page 2 unwrapped).
        // SAFETY: fresh committed allocation owned by this test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        assert_eq!(base & (PAGE - 1), 0);
        wrap(base, PAGE);
        wrap(base + PAGE, PAGE);

        let mut pages = Vec::new();
        // Multi-wrap spanning pages 0 and 1 with non-zero offset inside page 0 succeeds and pins both wraps.
        let (ok, pins) = collecting(|| translate_paged_wraps((base + 0x4000) as u64, (PAGE + 0x2000) as u64, &mut pages));
        assert!(ok, "contiguous multi-wrap must resolve");
        assert_eq!(pages.len(), 2);
        assert_eq!(pins.wrap_ids.len(), 2, "must pin both wraps");
        assert_ne!(pages[0], 0);
        assert_ne!(pages[1], 0);
        assert_eq!(pages[0] & 15, 0);
        assert_eq!(pages[1] & 15, 0);

        // The detile shader reads up to 16 bytes at once. An unaligned
        // start can place one element across two unrelated GPU buffers.
        use gdk_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 128, height: 128, depth: 1, mips: 1,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S,
        }).unwrap();
        let last = layout.offset(0, 127, 127, 0).unwrap() as usize;
        assert_eq!(last, PAGE - 4);
        assert!((1 + last) % PAGE + 4 > PAGE, "an element crosses the page boundary");
        for offset in [1, 2, 7, 8, 15] {
            pages.push(1); // Failed calls must clear any previous output.
            let (ok, pins) = collecting(|| {
                translate_paged_wraps((base + offset) as u64, PAGE as u64, &mut pages)
            });
            assert!(!ok, "unaligned start {offset} must use staged detiling");
            assert!(pages.is_empty());
            assert!(pins.wrap_ids.is_empty());
        }
        let (ok, pins) = collecting(|| {
            translate_paged_wraps((base + 16) as u64, PAGE as u64, &mut pages)
        });
        assert!(ok, "a 16-byte-aligned multi-page range must still resolve");
        assert_eq!(pages.len(), 2);
        assert_eq!(pins.wrap_ids.len(), 2);

        // Spanning into unwrapped page 2 must fail cleanly with zero pins added.
        let (ok_gap, pins_gap) = collecting(|| translate_paged_wraps(base as u64, (2 * PAGE + 64) as u64, &mut pages));
        assert!(!ok_gap, "range crossing unwrapped page must fail");
        assert!(pages.is_empty());
        assert!(pins_gap.wrap_ids.is_empty());

        unwrap(base + PAGE, 0);
        unwrap(base, 0);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
pub(crate) fn test_pin_handle(handle: super::Handle) {
    collect(handle, 0);
}
