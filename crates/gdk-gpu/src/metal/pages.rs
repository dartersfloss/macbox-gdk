//! mac: the title-memory page table on Metal (`MACBOX_GPU=metal`), to the
//! contract of `gdk_shader::emit` ("Title memory"): per 64 KiB page
//! below 2^40, the resource-heap index of a pair of raw views (SRV, then
//! UAV) of the memory holding the page, and the low dword of that memory's
//! title address; level 1 names a block of pages per 256 MiB region.
//!
//! On Metal the memory holding a page is title memory itself, through its
//! wrap (`super::memory`): the GPU reads and writes it with no copy, so
//! nothing is brought up to date before a submission or copied back after
//! one, and the written-pages bitmap shaders mark is scratch nobody reads
//! ([`bitmap`]). Each wrap has an id; each view heap's twin keeps a pair of
//! entries per id after the title's slots (`first + 2 id`, both the wrap's
//! GPU address and length) and the null pair after them, and has a table
//! ([`Table`]) naming them. Which wrap holds each page changes as wraps
//! come and go ([`added`], [`unmap`], under the wraps' lock), and every
//! table is written in place then: a page's entry changes only where memory
//! was committed or released, which no GPU work in flight reads.
//!
//! A page is named only where a title buffer draws and dispatches use
//! covers it (one with a view in a heap, a root view, a root address read
//! as user data), or a window made for such an address outside buffers
//! ([`name_holding`]): the memory the D3D12 path makes copies of
//! (`crate::shadow`, on first use). Other memory reads 0 and takes no
//! writes, as there. Naming whole commits, then every buffer, would let
//! shaders following stale or garbage pointers overwrite the title's own data.
//!
//! shortcut: a page two wraps share is the one's that holds more of it, as
//! with the D3D12 path's copies; the other's part reads as missing.
//! shortcut: a named page is named whole and its view is its wrap's: a
//! buffer's 64 KiB pages are reachable, not just its bytes.
//! shortcut: at most [`IDS`] wraps and `CAPACITY` 256 MiB regions are
//! named; past that, memory reads as missing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gdk_formats::pagetable::{BLOCK, CAPACITY, LEVEL1};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::Handle;
use crate::descriptor::metal::Entry;

/// Wraps a table can name.
pub(crate) const IDS: u32 = 1 << 18;
/// Entries a view heap's twin keeps after the title's slots: a pair per
/// id, then the null pair.
pub(crate) const PAIR_ENTRIES: u32 = 2 * IDS + 2;
/// A table's dwords: level 1, then the null block and `CAPACITY` more, two
/// dwords an entry.
const TABLE_DWORDS: usize = LEVEL1 + (CAPACITY + 1) * BLOCK * 2;
/// The written-pages bitmap: a bit per entry of every block.
const BITMAP_BYTES: usize = ((CAPACITY + 1) * BLOCK / 8).next_multiple_of(1 << 16);
const PAGE_SHIFT: u32 = 16;
const TOP: u64 = 1 << 40;

/// Memory of ours the GPU reads: committed, zeroed, wrapped.
pub(crate) struct Ours {
    pub(crate) at: *mut u8,
    handle: Handle,
    pub(crate) gpu: u64,
}

// SAFETY: plain memory of ours and a retained Metal object.
unsafe impl Send for Ours {}
// SAFETY: as above.
unsafe impl Sync for Ours {}

impl Ours {
    /// The wrap's handle.
    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    pub(crate) fn new(bytes: usize) -> Option<Ours> {
        let m = super::metal()?;
        // SAFETY: a fresh, zeroed allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        match m.wrap(at, bytes) {
            Some(w) => Some(Ours { at, handle: w.handle, gpu: w.gpu }),
            None => {
                // SAFETY: ours, unused.
                unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
                None
            }
        }
    }
}

impl Drop for Ours {
    // The GPU may still read it: released and freed frames on.
    fn drop(&mut self) {
        super::memory::bury(self.handle);
        super::memory::bury_memory(self.at);
    }
}

/// A view heap twin's page table: its dwords, and where the twin's pairs
/// start among its entries.
pub(crate) struct Table {
    dwords: Ours,
    entries: *mut Entry,
    first: u32,
}

// SAFETY: plain memory, written only under [`OWNERS`]' lock; the entries
// outlive the table's registration ([`forget`]).
unsafe impl Send for Table {}
// SAFETY: as above.
unsafe impl Sync for Table {}

/// The heap index of wrap `id`'s pair (its raw SRV; the UAV is next) in a
/// view heap twin whose pairs start at `first`, else of its null pair.
pub(crate) fn pair_index_of(first: u32, id: Option<u32>) -> u32 {
    match id {
        Some(id) if id < IDS => first + 2 * id,
        _ => first + 2 * IDS,
    }
}

impl Table {
    /// Where this table's pairs start in its view heap twin.
    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    /// The table's GPU address (the root SRV `t0` in the memory space).
    pub(crate) fn gpu(&self) -> u64 {
        self.dwords.gpu
    }

    /// The heap index of wrap `id`'s pair (its raw SRV; the UAV is next),
    /// or of the null pair, which reads 0 and takes no writes.
    pub(crate) fn pair_index(&self, id: Option<u32>) -> u32 {
        pair_index_of(self.first, id)
    }

    fn null(&self) -> u32 {
        self.first + 2 * IDS
    }

    fn set(&self, at: usize, value: u32) {
        debug_assert!(at < TABLE_DWORDS);
        // SAFETY: inside the table.
        unsafe { self.dwords.at.cast::<u32>().add(at).write_volatile(value) };
    }

    /// Entry `entry` (block × BLOCK + page) names wrap `id` at title
    /// address `va`, or nothing.
    fn name(&self, entry: usize, owner: Option<(u32, u64)>) {
        let (index, low) = owner.map_or((self.null(), 0), |(id, va)| (self.first + 2 * id, va as u32));
        let packed = u64::from(index) | (u64::from(low) << 32);
        debug_assert!(LEVEL1 + 2 * entry + 1 < TABLE_DWORDS);
        // SAFETY: `dwords.at` is 64 KiB-aligned via `VirtualAlloc`, `LEVEL1` (4096) is even,
        // so `LEVEL1 + 2 * entry` is always 8-byte aligned and inside `TABLE_DWORDS`.
        unsafe {
            (&*self
                .dwords
                .at
                .cast::<AtomicU64>()
                .add(LEVEL1 / 2 + entry))
                .store(packed, Ordering::Release);
        }
    }

    /// Id `id`'s pair: `len` bytes at GPU address `gpu` (0: null).
    fn pair(&self, id: u32, gpu: u64, len: u64) {
        let view = crate::descriptor::metal::stand_in_default();
        let e = if gpu == 0 {
            Entry { gpu: 0, view, metadata: 0 }
        } else {
            Entry { gpu, view, metadata: len.min(u64::from(u32::MAX)) }
        };
        // SAFETY: the twin keeps PAIR_ENTRIES entries from `first`.
        unsafe {
            crate::descriptor::metal::write_entry(self.entries.add((self.first + 2 * id) as usize), e);
            crate::descriptor::metal::write_entry(self.entries.add((self.first + 2 * id + 1) as usize), e);
        }
    }
}

/// A wrap the tables name.
#[derive(Clone, Copy)]
struct Named {
    va: u64,
    gpu: u64,
    len: u64,
    /// True once at least one page owned by this wrap was exposed in a page table.
    exposed: bool,
    /// True once this wrap's full `[va, va + len)` range was covered (`o.cover(..., 1)`).
    covered: bool,
}

/// One block's pages past the null block: who holds each, and how many
/// buffers and windows cover it.
struct Block {
    /// 0 none, else (wrap id + 1) | the bytes of the page it holds << 32.
    owner: Box<[u64]>,
    covered: Box<[u32]>,
}

/// Which wrap holds each page, the same for every table.
struct Owners {
    /// The block of each 256 MiB region (0: none).
    level1: Vec<u32>,
    blocks: Vec<Block>,
    /// Windows made for root addresses outside buffers, by start.
    windows: BTreeSet<u64>,
    /// Title buffers named, by (start, length).
    named: BTreeSet<(u64, u64)>,
    /// Wraps by id, and the ids free (FIFO so a freshly unmapped id is not
    /// reused immediately).
    ids: Vec<Option<Named>>,
    free: std::collections::VecDeque<u32>,
    /// Clamped chunk spans covered for wraps exceeding [`MAX_PROACTIVE_WRAP`].
    huge_spans: BTreeMap<u32, BTreeSet<(u64, u64)>>,
    tables: Vec<Weak<Table>>,
}

/// Lock-free reverse map from 1-based block index to 256 MiB region index,
/// so [`drain_bitmap`] can convert set bits to title addresses without locking
/// [`OWNERS`].
static BLOCK_REGION: [AtomicU16; CAPACITY + 1] = [const { AtomicU16::new(0) }; CAPACITY + 1];
static BLOCK_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Lock-free 2 MiB bitset of covered 64 KiB pages below `TOP` (`1 << 24` pages),
/// updated under [`OWNERS`] in `Owners::cover` so `name_holding` skips locking
/// `OWNERS` for already-covered pages (called on every mirrored buffer view).
const COVERED_WORDS: usize = (1 << 24) / 64;
static COVERED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn covered_bits() -> &'static [AtomicU64] {
    COVERED.get_or_init(|| (0..COVERED_WORDS).map(|_| AtomicU64::new(0)).collect())
}

#[inline]
fn is_page_covered(address: u64) -> bool {
    let page = (address >> PAGE_SHIFT) as usize;
    let Some(bits) = COVERED.get() else { return false };
    (bits[page >> 6].load(Ordering::Acquire) & (1u64 << (page & 63))) != 0
}

#[inline]
fn is_range_covered(address: u64, len: u64) -> bool {
    let Some(bits) = COVERED.get() else { return false };
    let end = address.saturating_add(len.max(1)).min(TOP);
    if address >= end {
        return true;
    }
    let first = (address >> PAGE_SHIFT) as usize;
    let last = ((end - 1) >> PAGE_SHIFT) as usize;
    if first == last {
        return (bits[first >> 6].load(Ordering::Acquire) & (1u64 << (first & 63))) != 0;
    }
    let first_word = first >> 6;
    let last_word = last >> 6;
    for w in first_word..=last_word {
        let lo = if w == first_word { first & 63 } else { 0 };
        let hi = if w == last_word { last & 63 } else { 63 };
        let width = hi - lo + 1;
        let mask = if width == 64 { u64::MAX } else { ((1u64 << width) - 1) << lo };
        if (bits[w].load(Ordering::Acquire) & mask) != mask {
            return false;
        }
    }
    true
}

static OWNERS: Mutex<Owners> = Mutex::new(Owners {
    level1: Vec::new(),
    blocks: Vec::new(),
    windows: BTreeSet::new(),
    named: BTreeSet::new(),
    ids: Vec::new(),
    free: std::collections::VecDeque::new(),
    huge_spans: BTreeMap::new(),
    tables: Vec::new(),
});

/// The bytes of a window made for a root address outside buffers, as the
/// D3D12 path's (`crate::shadow`, loose windows).
const WINDOW: u64 = 4 << 20;
const FOUR_GIB: u64 = 1 << 32;
const MIN_PROACTIVE_WRAP: u64 = 4 << 20;
const MAX_PROACTIVE_WRAP: u64 = 128 << 20;
const MAX_CONTIGUOUS_WALK: u64 = 64 << 20;
const HUGE_WRAP_CHUNK: u64 = 16 << 20;

fn owners() -> std::sync::MutexGuard<'static, Owners> {
    let mut o = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    if o.level1.is_empty() {
        o.level1 = vec![0; LEVEL1];
    }
    o
}

/// The pages `[va, va + len)` touches below 2^40, each with the bytes of it
/// the range holds.
fn pages(va: u64, len: u64) -> impl Iterator<Item = (u64, u32)> {
    let end = va.saturating_add(len).min(TOP);
    let (first, last) = (va >> PAGE_SHIFT, end.saturating_sub(1) >> PAGE_SHIFT);
    (first..=last).filter(move |_| va < end).map(move |page| {
        let (start, stop) = ((page << PAGE_SHIFT).max(va), ((page + 1) << PAGE_SHIFT).min(end));
        (page, (stop - start) as u32)
    })
}

impl Owners {
    fn live(&self) -> impl Iterator<Item = Arc<Table>> + '_ {
        self.tables.iter().filter_map(Weak::upgrade)
    }

    /// Page `page`'s entry (block × BLOCK + page in block), its block made
    /// if `make`.
    fn entry(&mut self, page: u64, make: bool) -> Option<usize> {
        let region = (page >> 12) as usize;
        let mut block = self.level1[region];
        if block == 0 {
            if !make {
                return None;
            }
            if self.blocks.len() >= CAPACITY {
                return None;
            }
            self.blocks.push(Block { owner: vec![0; BLOCK].into_boxed_slice(), covered: vec![0; BLOCK].into_boxed_slice() });
            block = self.blocks.len() as u32;
            BLOCK_REGION[block as usize].store(region as u16, Ordering::Release);
            BLOCK_COUNT.store(block as usize, Ordering::Release);
            self.level1[region] = block;
            for t in self.live() {
                t.set(region, block);
            }
        }
        Some(block as usize * BLOCK + (page as usize & (BLOCK - 1)))
    }

    fn owner(&self, entry: usize) -> u64 {
        self.blocks[entry / BLOCK - 1].owner[entry % BLOCK]
    }

    fn covered(&self, entry: usize) -> bool {
        self.blocks[entry / BLOCK - 1].covered[entry % BLOCK] != 0
    }

    /// Whether a buffer or window covers the page of `address`.
    #[cfg(test)]
    fn covered_at(&self, address: u64) -> bool {
        let page = address >> PAGE_SHIFT;
        let block = self.level1.get((page >> 12) as usize).copied().unwrap_or(0);
        block != 0 && self.covered(block as usize * BLOCK + (page as usize & (BLOCK - 1)))
    }

    /// What the tables name at the page of `address`, if covered and owned.
    #[cfg(test)]
    fn named_at(&self, address: u64) -> Option<(u32, u64)> {
        let page = address >> PAGE_SHIFT;
        let block = self.level1.get((page >> 12) as usize).copied().unwrap_or(0);
        if block == 0 {
            return None;
        }
        self.named(block as usize * BLOCK + (page as usize & (BLOCK - 1)))
    }

    /// What the tables name at `entry`: its owner, where the page is covered.
    fn named(&self, entry: usize) -> Option<(u32, u64)> {
        let word = self.owner(entry);
        if word == 0 || !self.covered(entry) {
            return None;
        }
        let id = (word & 0xffff_ffff) as u32 - 1;
        self.ids[id as usize].map(|n| (id, n.va))
    }

    fn own(&mut self, entry: usize, owner: Option<(u32, u32)>) {
        let word = owner.map_or(0, |(id, bytes)| u64::from(id + 1) | u64::from(bytes) << 32);
        self.blocks[entry / BLOCK - 1].owner[entry % BLOCK] = word;
        let named = self.named(entry);
        if let Some((id, _)) = named
            && let Some(Some(n)) = self.ids.get_mut(id as usize)
        {
            n.exposed = true;
        }
        for t in self.live() {
            t.name(entry, named);
        }
    }

    /// Adds `delta` to the cover of the pages `[start, start + len)` touches,
    /// naming or unnaming those it changes.
    fn cover(&mut self, start: u64, len: u64, delta: i32) {
        self.cover_inner(start, len, delta, true);
    }

    fn cover_inner(&mut self, start: u64, len: u64, delta: i32, mark_exposed: bool) {
        for (page, _) in pages(start, len) {
            let Some(entry) = self.entry(page, delta > 0) else { continue };
            let count = &mut self.blocks[entry / BLOCK - 1].covered[entry % BLOCK];
            let before = *count != 0;
            *count = count.saturating_add_signed(delta);
            let after = *count != 0;
            if before != after {
                let bits = covered_bits();
                let p = page as usize;
                let mask = 1u64 << (p & 63);
                if after {
                    let named = self.named(entry);
                    if mark_exposed
                        && let Some((id, _)) = named
                        && let Some(Some(n)) = self.ids.get_mut(id as usize)
                    {
                        n.exposed = true;
                    }
                    for t in self.live() {
                        t.name(entry, named);
                    }
                    bits[p >> 6].fetch_or(mask, Ordering::Release);
                } else {
                    bits[p >> 6].fetch_and(!mask, Ordering::Release);
                    for t in self.live() {
                        t.name(entry, None);
                    }
                }
            }
        }
    }

    /// Covers wrap `id` in full if `<= MAX_PROACTIVE_WRAP`, else the
    /// `HUGE_WRAP_CHUNK`-aligned chunk containing `address`.
    fn cover_wrap(&mut self, id: u32, address: u64) {
        let Some(mut n) = self.ids.get(id as usize).copied().flatten() else {
            return;
        };
        if n.len == 0 || n.covered {
            return;
        }
        if n.len <= MAX_PROACTIVE_WRAP {
            if !n.covered {
                n.covered = true;
                self.ids[id as usize] = Some(n);
                self.cover(n.va, n.len, 1);
            }
        } else {
            let base = address & !(HUGE_WRAP_CHUNK - 1);
            let start = base.max(n.va);
            let end = base.saturating_add(HUGE_WRAP_CHUNK).min(n.va.saturating_add(n.len));
            if end > start {
                let spans = self.huge_spans.entry(id).or_default();
                if spans.insert((start, end)) {
                    self.cover(start, end - start, 1);
                }
            }
        }
    }

    /// Covers the wrap owning `address` and any contiguous owned wraps
    /// adjacent to it up to [`MAX_CONTIGUOUS_WALK`] in each direction.
    fn cover_contiguous_wraps(&mut self, address: u64) {
        let center_page = address >> PAGE_SHIFT;
        let Some(center_entry) = self.entry(center_page, false) else {
            return;
        };
        let center_word = self.owner(center_entry);
        if center_word == 0 {
            return;
        }
        let center_id = (center_word & 0xffff_ffff) as u32 - 1;
        self.cover_wrap(center_id, address);

        let max_steps = MAX_CONTIGUOUS_WALK >> PAGE_SHIFT;
        let mut seen_last = center_id;
        for step in 1..=max_steps {
            let Some(p) = center_page.checked_sub(step) else { break };
            let Some(e) = self.entry(p, false) else { break };
            let w = self.owner(e);
            if w == 0 {
                break;
            }
            let id = (w & 0xffff_ffff) as u32 - 1;
            if id != seen_last {
                seen_last = id;
                self.cover_wrap(id, p << PAGE_SHIFT);
            }
        }
        let max_page = TOP >> PAGE_SHIFT;
        seen_last = center_id;
        for step in 1..=max_steps {
            let p = center_page + step;
            if p >= max_page {
                break;
            }
            let Some(e) = self.entry(p, false) else { break };
            let w = self.owner(e);
            if w == 0 {
                break;
            }
            let id = (w & 0xffff_ffff) as u32 - 1;
            if id != seen_last {
                seen_last = id;
                self.cover_wrap(id, p << PAGE_SHIFT);
            }
        }
    }
}

/// A title buffer of `len` bytes at `start` is used: its pages are named
/// (once).
pub(crate) fn name_buffer(start: u64, len: u64) {
    let mut o = owners();
    if o.named.insert((start, len)) {
        o.cover(start, len, 1);
    }
}

/// A title buffer was released (`crate::shadow::unregister`): its pages,
/// if it was named, no longer.
pub(crate) fn buffer_released(start: u64, len: u64) {
    let mut o = owners();
    if o.named.remove(&(start, len)) {
        o.cover(start, len, -1);
    }
}

/// Names the memory draws use at `address` (`len` bytes), as the D3D12 path
/// copies it on first use: the title buffer holding it, else the wraps holding
/// it (and contiguous slices) or [`WINDOW`] bytes around any still-uncovered
/// span, kept for the run.
pub(crate) fn name_holding(address: u64, len: u64) {
    if !(0x10000..TOP).contains(&address) {
        return;
    }
    let check_len = len.max(1);
    if is_range_covered(address, check_len) {
        return;
    }
    if let Some((start, buf_len)) = crate::shadow::buffer_holding(address, check_len) {
        name_buffer(start, buf_len);
        return;
    }
    let mut o = owners();
    let end = address.saturating_add(check_len).min(TOP);
    if address < end {
        let last_page = (end - 1) & !((1u64 << PAGE_SHIFT) - 1);
        let mut cur = address;
        loop {
            o.cover_contiguous_wraps(cur);
            if cur >= last_page {
                break;
            }
            let next_chunk = (cur & !(HUGE_WRAP_CHUNK - 1)).saturating_add(HUGE_WRAP_CHUNK);
            cur = next_chunk.min(last_page);
        }
    }
    if is_range_covered(address, check_len) {
        return;
    }
    let first_win = address & !(WINDOW - 1);
    let last_win = end.saturating_sub(1) & !(WINDOW - 1);
    let mut win = first_win;
    while win <= last_win {
        if o.windows.insert(win) {
            o.cover(win, WINDOW, 1);
        }
        let Some(next) = win.checked_add(WINDOW) else { break };
        win = next;
    }
}

/// A wrap of `len` bytes of title memory at `va`, GPU address `gpu`: its
/// id (none: past [`IDS`]); it takes the pages it holds more of than their
/// owners.
pub(crate) fn added(va: u64, len: u64, gpu: u64) -> Option<u32> {
    let mut o = owners();
    let id = match o.free.pop_front() {
        Some(id) => id,
        None if (o.ids.len() as u32) < IDS => {
            o.ids.push(None);
            o.ids.len() as u32 - 1
        }
        None => return None,
    };
    o.ids[id as usize] = Some(Named { va, gpu, len, exposed: false, covered: false });
    for t in o.live() {
        t.pair(id, gpu, len);
    }
    for (page, bytes) in pages(va, len) {
        let Some(entry) = o.entry(page, true) else { continue };
        if o.owner(entry) >> 32 < u64::from(bytes) {
            o.own(entry, Some((id, bytes)));
        }
    }
    if (FOUR_GIB..TOP).contains(&va)
        && len >= MIN_PROACTIVE_WRAP
        && let Some(Some(mut n)) = o.ids.get(id as usize).copied()
    {
        n.covered = true;
        o.ids[id as usize] = Some(n);
        o.cover_inner(n.va, n.len, 1, false);
    }
    Some(id)
}

/// Returns the subset of wrap `ids` that are exposed in a GPU page table,
/// proactively covered, or no longer present in `OWNERS`.
///
/// Acquires `OWNERS` once so callers can filter cold wraps before residency
/// eviction or unwiring without per-wrap lock traffic. Missing ids are
/// conservatively included so callers never touch a wrap whose page-table
/// state is unknown.
pub(crate) fn exposed_or_covered_ids(ids: &[u32]) -> std::collections::HashSet<u32> {
    let mut out = std::collections::HashSet::new();
    if ids.is_empty() {
        return out;
    }
    let o = owners();
    for &id in ids {
        let keep = match o.ids.get(id as usize).copied().flatten() {
            Some(n) => n.exposed || n.covered,
            None => true,
        };
        if keep {
            out.insert(id);
        }
    }
    out
}

/// Returns the subset of wrap `ids` that are explicitly exposed in a GPU page
/// table (or missing from `OWNERS`), ignoring proactive `MIN_PROACTIVE_WRAP`
/// coverage so idle cold wraps can be two-phase uncovered before unresidency.
pub(crate) fn exposed_ids(ids: &[u32]) -> std::collections::HashSet<u32> {
    let mut out = std::collections::HashSet::new();
    if ids.is_empty() {
        return out;
    }
    let o = owners();
    for &id in ids {
        let keep = match o.ids.get(id as usize).copied().flatten() {
            Some(n) => n.exposed,
            None => true,
        };
        if keep {
            out.insert(id);
        }
    }
    out
}

/// Removes proactive coverage from wrap `id` if it was only proactively
/// covered (`covered && !exposed`). Returns `true` if coverage was removed
/// (caller must wait for in-flight GPU work to finish before unresidency), or
/// `false` if already uncovered or explicitly exposed.
pub(crate) fn uncover_proactive_if_unexposed(id: u32) -> bool {
    let mut o = owners();
    let Some(Some(mut n)) = o.ids.get(id as usize).copied() else {
        return false;
    };
    if !n.covered || n.exposed {
        return false;
    }
    n.covered = false;
    o.ids[id as usize] = Some(n);
    o.cover(n.va, n.len, -1);
    true
}

/// Atomically unmaps wrap `id` (`len` bytes at `va`) ONLY if it is still live
/// and has neither been exposed in a GPU page table nor proactively covered.
///
/// Returns `true` if `id` was unmapped (caller must return `id` via
/// [`free_ids`]), or `false` if it was missing, exposed, or covered (leaving
/// `OWNERS` unchanged). Eliminates any TOCTOU window against concurrent
/// `learn_missed_pages` / `name_holding` calls.
pub(crate) fn unmap_if_unexposed(
    id: u32,
    va: u64,
    len: u64,
    best: impl Fn(u64, u64) -> Option<(u32, u32)>,
) -> bool {
    let mut o = owners();
    let Some(was) = o.ids.get(id as usize).copied().flatten() else {
        return false;
    };
    if was.exposed || was.covered {
        return false;
    }
    for (page, _) in pages(va, len) {
        let Some(entry) = o.entry(page, false) else { continue };
        if o.owner(entry) & 0xffff_ffff == u64::from(id + 1) {
            let start = page << PAGE_SHIFT;
            let next = best(start, start + (1 << PAGE_SHIFT))
                .filter(|(other, _)| o.ids.get(*other as usize).is_some_and(Option::is_some));
            o.own(entry, next);
        }
    }
    o.ids[id as usize] = None;
    for t in o.live() {
        t.pair(id, 0, 0);
    }
    if let Some(spans) = o.huge_spans.remove(&id) {
        for (start, end) in spans {
            o.cover(start, end - start, -1);
        }
    }
    true
}

/// Wrap `id` (`len` bytes at `va`) is gone: the pages it held go to the
/// wrap `best` finds holding most of each (page start and end, from the
/// wraps left: its id and the bytes of the page it holds), else to none,
/// and its pair is cleared. Returns `(was_live, was_exposed)`: `was_live`
/// means the caller must return `id` via [`free_ids`]; `was_exposed` means
/// at least one page of this wrap was named in a page table so in-flight
/// GPU shaders may have indexed it.
pub(crate) fn unmap(id: u32, va: u64, len: u64, best: impl Fn(u64, u64) -> Option<(u32, u32)>) -> (bool, bool) {
    let mut o = owners();
    let Some(was) = o.ids.get(id as usize).copied().flatten() else {
        return (false, false);
    };
    for (page, _) in pages(va, len) {
        let Some(entry) = o.entry(page, false) else { continue };
        if o.owner(entry) & 0xffff_ffff == u64::from(id + 1) {
            let start = page << PAGE_SHIFT;
            let next = best(start, start + (1 << PAGE_SHIFT)).filter(|(other, _)| o.ids.get(*other as usize).is_some_and(Option::is_some));
            o.own(entry, next);
        }
    }
    o.ids[id as usize] = None;
    // Keep `t.pair(id, gpu, len)` live until `free_ids` runs after in-flight
    // GPU work finishes, so shaders that already loaded `first + 2 * id` do
    // not dereference a zeroed pair mid-execution.
    if was.covered {
        o.cover(was.va, was.len, -1);
    }
    if let Some(spans) = o.huge_spans.remove(&id) {
        for (start, end) in spans {
            o.cover(start, end - start, -1);
        }
    }
    (true, was.exposed || was.covered)
}

/// Allocates a descriptor-heap pair slot (`len` bytes at GPU address `gpu`)
/// for a multi-wrap span backing a root SRV/UAV, without altering page-table
/// ownership of the constituent 64 KiB pages.
pub(crate) fn add_pair(gpu: u64, len: u64) -> Option<u32> {
    let mut o = owners();
    let id = match o.free.pop_front() {
        Some(id) => id,
        None if (o.ids.len() as u32) < IDS => {
            o.ids.push(None);
            o.ids.len() as u32 - 1
        }
        None => return None,
    };
    o.ids[id as usize] = Some(Named { va: 0, gpu, len, exposed: true, covered: false });
    for t in o.live() {
        t.pair(id, gpu, len);
    }
    Some(id)
}

/// Allocates a descriptor-heap pair slot (`len` bytes at GPU address `gpu`)
/// for a canonical owned span covering `[va, va + len)`, switches GPU
/// page-table ownership of every 64 KiB page in that range to this span, and
/// atomically transfers coverage/retires any superseded `retire_owned_ids`
/// under the same lock so pages never flicker to unmapped or leak refcounts.
pub(crate) fn take_over_pages(va: u64, len: u64, gpu: u64, retire_owned_ids: &[u32]) -> (Option<u32>, Vec<u32>) {
    let mut o = owners();
    let id = match o.free.pop_front() {
        Some(id) => id,
        None if (o.ids.len() as u32) < IDS => {
            o.ids.push(None);
            o.ids.len() as u32 - 1
        }
        None => return (None, Vec::new()),
    };
    o.ids[id as usize] = Some(Named { va, gpu, len, exposed: true, covered: false });
    for t in o.live() {
        t.pair(id, gpu, len);
    }
    for (page, bytes) in pages(va, len) {
        let Some(entry) = o.entry(page, true) else { continue };
        o.own(entry, Some((id, bytes)));
    }
    let mut retired_ids = Vec::with_capacity(retire_owned_ids.len());
    for &old_id in retire_owned_ids {
        let Some(was) = o.ids.get(old_id as usize).copied().flatten() else {
            continue;
        };
        if was.covered {
            let end = was.va.saturating_add(was.len);
            if was.va < end {
                let last_page = (end - 1) & !((1u64 << PAGE_SHIFT) - 1);
                let mut cur = was.va;
                loop {
                    o.cover_wrap(id, cur);
                    if cur >= last_page {
                        break;
                    }
                    let next = (cur & !(HUGE_WRAP_CHUNK - 1)).saturating_add(HUGE_WRAP_CHUNK);
                    cur = next.min(last_page);
                }
            }
            o.cover(was.va, was.len, -1);
        }
        if let Some(spans) = o.huge_spans.remove(&old_id) {
            for (s, e) in spans {
                if s < e {
                    let last_page = (e - 1) & !((1u64 << PAGE_SHIFT) - 1);
                    let mut cur = s;
                    loop {
                        o.cover_wrap(id, cur);
                        if cur >= last_page {
                            break;
                        }
                        let next = (cur & !(HUGE_WRAP_CHUNK - 1)).saturating_add(HUGE_WRAP_CHUNK);
                        cur = next.min(last_page);
                    }
                    o.cover(s, e - s, -1);
                }
            }
        }
        o.ids[old_id as usize] = None;
        retired_ids.push(old_id);
    }
    (Some(id), retired_ids)
}

/// Clears a pair slot allocated by [`add_pair`]; returns `true` when the
/// caller must return `id` via [`free_ids`] once in-flight GPU work finishes.
pub(crate) fn unmap_pair(id: u32) -> bool {
    let mut o = owners();
    if o.ids.get(id as usize).copied().flatten().is_none() {
        return false;
    }
    o.ids[id as usize] = None;
    // Defer zeroing `t.pair(id, 0, 0)` until `free_ids` runs after GPU drain.
    true
}

/// Zeroes and returns unmapped wrap ids to the free pool once no in-flight
/// GPU work may still index their pairs.
pub(crate) fn free_ids(ids: &[u32]) {
    if ids.is_empty() {
        return;
    }
    let mut o = owners();
    for t in o.live() {
        for &id in ids {
            t.pair(id, 0, 0);
        }
    }
    o.free.extend(ids.iter().copied());
}

/// A page table for a view heap twin whose entries are at `entries`, with
/// [`PAIR_ENTRIES`] of them from `first` for the pairs: written with every
/// wrap named now, and kept up to date until [`forget`].
pub(crate) fn table(entries: *mut Entry, first: u32) -> Option<Arc<Table>> {
    let dwords = Ours::new((TABLE_DWORDS * 4).next_multiple_of(1 << 16))?;
    let t = Arc::new(Table { dwords, entries, first });
    let mut o = owners();
    for entry in 0..(CAPACITY + 1) * BLOCK {
        t.name(entry, None);
    }
    for (region, &block) in o.level1.iter().enumerate() {
        t.set(region, block);
    }
    for (id, named) in o.ids.iter().enumerate() {
        let n = named.unwrap_or(Named { va: 0, gpu: 0, len: 0, exposed: false, covered: false });
        t.pair(id as u32, n.gpu, n.len);
    }
    for b in 0..o.blocks.len() {
        for page in 0..BLOCK {
            let entry = (b + 1) * BLOCK + page;
            if let Some(named) = o.named(entry) {
                if let Some(Some(n)) = o.ids.get_mut(named.0 as usize) {
                    n.exposed = true;
                }
                t.name(entry, Some(named));
            }
        }
    }
    o.tables.retain(|w| w.strong_count() > 0);
    o.tables.push(Arc::downgrade(&t));
    Some(t)
}

/// Stops writing `table` (before its twin's entries go).
pub(crate) fn forget(table: &Arc<Table>) {
    let mut o = owners();
    o.tables.retain(|w| w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), Arc::as_ptr(table)));
}

static BITMAP_BUF: OnceLock<Option<Ours>> = OnceLock::new();

/// The written-pages bitmap every shader marks (the root UAV `u0` in the
/// memory space): drained via [`drain_bitmap`] so tracked textures and heaps
/// over GPU-written title memory see the changes.
pub(crate) fn bitmap() -> Option<u64> {
    BITMAP_BUF.get_or_init(|| Ours::new(BITMAP_BYTES)).as_ref().map(|b| b.gpu)
}

/// Highest completed Metal submission serial already drained from [`BITMAP_BUF`].
static LAST_DRAINED_SERIAL: AtomicU64 = AtomicU64::new(0);

/// `MACBOX_POINTER_PAGES != "0"` (enabled by default on Metal because wraps are
/// zero-copy): uncovers/learns wrapped pages hit via GPU pointer chasing.
fn pointer_pages_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_POINTER_PAGES")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        tracing::info!(on, "Metal pointer-page miss learning");
        on
    })
}

/// Drains block 0 (`256 MiB` region misses) and blocks `1..=n_blocks` (`64 KiB`
/// page marks) from `words`. Returns `(marked, written_runs, missed_pages)`.
fn drain_bitmap_words(
    words: &[AtomicU64],
    n_blocks: usize,
    learning: bool,
) -> (u64, Vec<(usize, usize)>, Vec<u64>) {
    const WORDS_PER_BLOCK: usize = BLOCK / 64;
    // Drain block 0 so 256 MiB region-miss bits never stay stale.
    for slot in &words[..WORDS_PER_BLOCK] {
        if slot.load(Ordering::Relaxed) != 0 {
            slot.swap(0, Ordering::AcqRel);
        }
    }
    let mut marked = 0u64;
    let mut written = Vec::new();
    let mut missed_pages = Vec::new();
    for (blk, reg_slot) in BLOCK_REGION.iter().enumerate().take(n_blocks + 1).skip(1) {
        let region = u64::from(reg_slot.load(Ordering::Acquire)) << 28;
        let base_word = blk * WORDS_PER_BLOCK;
        let mut run: Option<(usize, usize)> = None;
        for w in 0..WORDS_PER_BLOCK {
            let slot = &words[base_word + w];
            if slot.load(Ordering::Relaxed) == 0 {
                if let Some(r) = run.take() {
                    written.push(r);
                }
                continue;
            }
            let mut bits = slot.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let page = w * 64 + bit;
                let from = (region | ((page as u64) << 16)) as usize;
                let to = from + (1 << 16);
                marked += 1;
                if is_page_covered(from as u64) {
                    match run {
                        Some((r_from, r_to)) if r_to == from => run = Some((r_from, to)),
                        Some(r) => {
                            written.push(r);
                            run = Some((from, to));
                        }
                        None => run = Some((from, to)),
                    }
                } else {
                    if let Some(r) = run.take() {
                        written.push(r);
                    }
                    if learning {
                        missed_pages.push(from as u64);
                    }
                }
            }
        }
        if let Some(r) = run.take() {
            written.push(r);
        }
    }
    (marked, written, missed_pages)
}

/// Covers the owning wraps of uncovered pages marked in [`BITMAP_BUF`] so
/// GPU pointer-chased allocations (e.g. `XMemVirtualAlloc` BLAS arenas)
/// resolve on subsequent submissions, while leaving unwrapped pages null.
fn learn_missed_pages(missed: &[u64]) -> usize {
    if missed.is_empty() {
        return 0;
    }
    let mut o = owners();
    let mut learned = 0usize;
    for &addr in missed {
        if !(0x10000..TOP).contains(&addr) || is_page_covered(addr) {
            continue;
        }
        let Some(entry) = o.entry(addr >> PAGE_SHIFT, false) else {
            continue;
        };
        if o.owner(entry) == 0 {
            continue;
        }
        o.cover_contiguous_wraps(addr);
        if is_page_covered(addr) {
            learned += 1;
        }
    }
    learned
}

/// Drains every 64 KiB page marked in [`BITMAP_BUF`] by GPU shaders writing
/// through the title-memory page table, notifies `crate::watch` for covered
/// pages, and learns uncovered wrapped pages when [`pointer_pages_on`] holds.
pub(crate) fn drain_bitmap() -> u64 {
    let Some(Some(b)) = BITMAP_BUF.get() else { return 0 };
    let done = super::metal().map_or(0, |m| m.completed());
    if done != 0 && done <= LAST_DRAINED_SERIAL.load(Ordering::Acquire) {
        return 0;
    }
    let n_blocks = BLOCK_COUNT.load(Ordering::Acquire).min(CAPACITY);
    if n_blocks == 0 {
        return 0;
    }
    const WORDS_PER_BLOCK: usize = BLOCK / 64;
    let total_words = (n_blocks + 1) * WORDS_PER_BLOCK;
    // SAFETY: `b.at` holds `BITMAP_BYTES` bytes of shared memory (`>= (CAPACITY+1)*BLOCK/8`),
    // 64 KiB aligned; `AtomicU64` shares the layout of `u64`.
    let words = unsafe { std::slice::from_raw_parts(b.at.cast::<AtomicU64>(), total_words) };
    let (marked, written, missed_pages) = drain_bitmap_words(words, n_blocks, pointer_pages_on());
    for (from, to) in written {
        crate::watch::notify_written(from, to - from);
    }
    if !missed_pages.is_empty() {
        for &va in &missed_pages {
            let _ = super::memory::promote_deferred_at(va);
        }
        let learned = learn_missed_pages(&missed_pages);
        if learned > 0 {
            tracing::debug!(learned, missed = missed_pages.len(), "Metal pointer-page miss learning covered wraps");
        }
    }
    if done != 0 {
        LAST_DRAINED_SERIAL.fetch_max(done, Ordering::AcqRel);
    }
    marked
}

/// The view writes every shader with view marks takes (`gdk_shader::emit`,
/// "Write marks" and "Atomic locks"; the root UAV `VIEW_WRITES` in the
/// memory space), zeroed: its marks are scratch on Metal, where nothing is
/// copied back; its lock words are free again when each shader ends.
static VIEW_WRITES_BUF: OnceLock<Option<Ours>> = OnceLock::new();

pub(crate) fn view_writes() -> Option<u64> {
    let bytes = (gdk_shader::emit::VIEW_WRITES_BYTES as usize).next_multiple_of(1 << 16);
    VIEW_WRITES_BUF.get_or_init(|| Ours::new(bytes)).as_ref().map(|w| w.gpu)
}

/// A zeroed buffer nothing writes: what a vertex buffer slot the title left
/// unbound reads (D3D12 reads zeros there).
pub(crate) fn zeros() -> Option<Handle> {
    static ZEROS: OnceLock<Option<Ours>> = OnceLock::new();
    ZEROS.get_or_init(|| Ours::new(1 << 16)).as_ref().map(|z| z.handle)
}

/// What a root view with no memory of the title's behind it is bound to:
/// 1 MiB of ours (as much as the root views' ranges take), zeros for
/// reads; a root UAV's writes there are lost, as D3D12 drops writes
/// through a null view. A root view is a raw GPU address the shader reads
/// with no bounds, so 0 there faults the GPU.
pub(crate) fn no_memory(unordered: bool) -> Option<u64> {
    static ZEROS: OnceLock<Option<Ours>> = OnceLock::new();
    static SCRATCH: OnceLock<Option<Ours>> = OnceLock::new();
    let at = if unordered { &SCRATCH } else { &ZEROS };
    at.get_or_init(|| Ours::new(1 << 20)).as_ref().map(|z| z.gpu)
}

/// What a recorded command naming title memory no longer mapped is given
/// at submission (`memory::resolve`): 1 MiB of ours, its handle and GPU
/// address; reads find what earlier such writes left.
pub(crate) fn scratch() -> Option<(Handle, u64)> {
    static SCRATCH: OnceLock<Option<Ours>> = OnceLock::new();
    SCRATCH.get_or_init(|| Ours::new(1 << 20)).as_ref().map(|s| (s.handle(), s.gpu))
}

/// A view heap twin's view marks (the root SRV `VIEW_MARKS`): two dwords
/// per heap index, title slots and pairs, every one "mark nothing".
pub(crate) fn unmarked(slots: usize) -> Option<Ours> {
    let marks = Ours::new((slots * 8).next_multiple_of(1 << 16))?;
    for i in 0..slots {
        // SAFETY: inside the marks, 8 bytes a slot.
        unsafe { marks.at.cast::<[u32; 2]>().add(i).write([gdk_shader::emit::VIEW_MARK_NONE, 0]) };
    }
    Some(marks)
}

/// Shared read-only `VIEW_MARKS` buffer reused across every Metal view heap
/// (avoids allocating a separate 8–16 MiB constant "mark nothing" buffer per heap).
pub(crate) fn shared_unmarked(slots: usize) -> Option<Arc<Ours>> {
    static SHARED: Mutex<Option<(usize, Arc<Ours>)>> = Mutex::new(None);
    let mut guard = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cap, buf)) = guard.as_ref()
        && *cap >= slots
    {
        return Some(buf.clone());
    }
    let buf = Arc::new(unmarked(slots)?);
    *guard = Some((slots, buf.clone()));
    Some(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_touches_its_pages_with_the_bytes_it_holds() {
        let got: Vec<_> = pages(0x1_8000, 0x2_0000).collect();
        assert_eq!(got, [(1, 0x8000), (2, 0x1_0000), (3, 0x8000)]);
        assert_eq!(pages(0x3_0000, 0x1_0000).collect::<Vec<_>>(), [(3, 0x1_0000)]);
        assert_eq!(pages(TOP, 0x1_0000).count(), 0, "at or above 2^40: block 0");
        assert_eq!(pages(0x5_0000, 0).count(), 0);
    }

    #[test]
    fn a_root_address_outside_buffers_gets_a_window_and_buffers_name_their_pages() {
        // Addresses no other test uses: the page state is the process's.
        let at = 0x77_1234_5678u64;
        name_holding(at, 1);
        let named = |a: u64| owners().covered_at(a);
        assert!(named(at) && named(0x77_1200_0000) && named(0x77_123f_0000), "the 4 MiB window around it");
        assert!(!named(0x77_1240_0000), "not past the window");
        name_buffer(0x77_5000_8000, 0x1_0000);
        assert!(named(0x77_5000_0000) && named(0x77_5001_0000), "both pages the buffer touches");
        assert!(!named(0x77_5002_0000));
        buffer_released(0x77_5000_8000, 0x1_0000);
        assert!(!named(0x77_5000_0000) && !named(0x77_5001_0000), "unnamed once released");
    }

    #[test]
    fn view_marks_mark_nothing_and_view_writes_start_zeroed() {
        let Some(marks) = unmarked(3) else {
            println!("SKIPPED view_marks_mark_nothing_and_view_writes_start_zeroed: no Metal bridge");
            return;
        };
        // SAFETY: the first three slots' 8 bytes each.
        let words = unsafe { std::slice::from_raw_parts(marks.at.cast::<u32>(), 6) };
        let none = gdk_shader::emit::VIEW_MARK_NONE;
        assert_eq!(words, [none, 0, none, 0, none, 0]);
        assert!(view_writes().is_some());
    }

    #[test]
    fn name_holding_covers_over_4mib_wrap_and_unmap_clears_coverage() {
        let va = 0x81_0000_0000u64;
        let len = 16 << 20;
        let id = added(va, len, 0x10_0000_0000).expect("wrap id");
        name_holding(va + 0x100, 1);
        {
            let o = owners();
            assert!(o.covered_at(va));
            assert!(o.covered_at(va + (4 << 20)));
            assert!(o.covered_at(va + (15 << 20)));
            assert_eq!(o.named_at(va), Some((id, va)));
            assert_eq!(o.named_at(va + (15 << 20)), Some((id, va)));
        }
        let (was_live, was_exposed) = unmap(id, va, len, |_, _| None);
        assert!(was_live && was_exposed);
        free_ids(&[id]);
        let o = owners();
        assert!(!o.covered_at(va));
        assert!(!o.covered_at(va + (4 << 20)));
        assert!(!o.covered_at(va + (15 << 20)));
    }

    #[test]
    fn name_holding_covers_contiguous_64k_slices_past_4mib() {
        let va = 0x82_0000_0000u64;
        let slice_len = 1u64 << 16;
        let slices = 96u64;
        let mut ids = Vec::with_capacity(slices as usize);
        for i in 0..slices {
            let slice_va = va + i * slice_len;
            let id = added(slice_va, slice_len, 0x20_0000_0000 + i * slice_len).expect("slice id");
            ids.push((id, slice_va));
        }
        name_holding(va, 1);
        {
            let o = owners();
            assert!(o.covered_at(va));
            assert!(o.covered_at(va + (4 << 20)));
            assert!(o.covered_at(va + (5 << 20) + (512 << 10)));
        }
        for (id, slice_va) in ids {
            let _ = unmap(id, slice_va, slice_len, |_, _| None);
            free_ids(&[id]);
        }
    }

    #[test]
    fn name_holding_large_len_past_already_covered_first_page() {
        let va = 0x83_0000_0000u64;
        name_holding(va, 1);
        assert!(owners().covered_at(va));
        assert!(!owners().covered_at(va + (4 << 20)));
        name_holding(va, 8 << 20);
        let o = owners();
        assert!(o.covered_at(va + (4 << 20)));
        assert!(o.covered_at(va + (7 << 20)));
    }

    #[test]
    fn drain_bitmap_learns_missed_wrapped_pages_and_clears_block0() {
        let va_uncovered_wrap = 0x84_0000_0000u64;
        let va_unwrapped = 0x84_0010_0000u64;
        let va_covered_wrap = 0x84_0100_0000u64;
        let id1 = added(va_uncovered_wrap, 0x2_0000, 0x30_0000_0000).expect("wrap1");
        let id2 = added(va_covered_wrap, 0x1_0000, 0x31_0000_0000).expect("wrap2");
        name_buffer(va_covered_wrap, 0x1_0000);

        let region = (va_uncovered_wrap >> 28) as usize;
        let (blk, n_blocks) = {
            let o = owners();
            (o.level1[region] as usize, BLOCK_COUNT.load(Ordering::Acquire))
        };
        assert!(blk > 0 && blk <= n_blocks);

        const WORDS_PER_BLOCK: usize = BLOCK / 64;
        let words: Vec<AtomicU64> = (0..(n_blocks + 1) * WORDS_PER_BLOCK)
            .map(|_| AtomicU64::new(0))
            .collect();
        // Mark a stale region bit in block 0.
        words[0].store(1u64 << 3, Ordering::Relaxed);
        // Mark all three pages in block `blk`.
        for addr in [va_uncovered_wrap, va_unwrapped, va_covered_wrap] {
            let page = ((addr >> PAGE_SHIFT) as usize) & (BLOCK - 1);
            words[blk * WORDS_PER_BLOCK + (page >> 6)].fetch_or(1u64 << (page & 63), Ordering::Relaxed);
        }

        let (marked, written, missed) = drain_bitmap_words(&words, n_blocks, true);
        assert_eq!(words[0].load(Ordering::Relaxed), 0, "block 0 cleared");
        assert_eq!(marked, 3);
        assert_eq!(written, vec![(va_covered_wrap as usize, va_covered_wrap as usize + 0x1_0000)]);
        assert_eq!(missed, vec![va_uncovered_wrap, va_unwrapped]);

        let learned = learn_missed_pages(&missed);
        assert_eq!(learned, 1);
        {
            let o = owners();
            assert!(o.covered_at(va_uncovered_wrap));
            assert!(o.covered_at(va_uncovered_wrap + 0x1_0000));
            assert!(!o.covered_at(va_unwrapped), "unwrapped page remains null");
        }

        buffer_released(va_covered_wrap, 0x1_0000);
        let _ = unmap(id1, va_uncovered_wrap, 0x2_0000, |_, _| None);
        let _ = unmap(id2, va_covered_wrap, 0x1_0000, |_, _| None);
        free_ids(&[id1, id2]);
    }

    #[test]
    fn owners_cover_publishes_covered_after_table_name() {
        if super::super::metal().is_none() {
            println!("SKIPPED owners_cover_publishes_covered_after_table_name: no Metal bridge");
            return;
        }
        let mut entries = vec![Entry::default(); PAIR_ENTRIES as usize];
        let t = table(entries.as_mut_ptr(), 0).expect("table");
        let base_va = 0x85_0000_0000u64;
        let wrap_len = 2u64 << 20;
        let n_wraps = 4u64;
        let pages_per_wrap = (wrap_len >> PAGE_SHIFT) as usize;
        let mut wraps = Vec::with_capacity(n_wraps as usize);
        let mut page_info = Vec::with_capacity(n_wraps as usize * pages_per_wrap);
        for w in 0..n_wraps {
            let wrap_va = base_va + w * wrap_len;
            let id = added(wrap_va, wrap_len, 0x35_0000_0000 + w * wrap_len).expect("wrap id");
            wraps.push((id, wrap_va));
            let expected_index = t.first() + 2 * id;
            for p in 0..pages_per_wrap {
                let va = wrap_va + ((p as u64) << PAGE_SHIFT);
                let region = (va >> 28) as usize;
                let page = va >> PAGE_SHIFT;
                let blk = owners().level1[region] as usize;
                let entry = blk * BLOCK + (page as usize & (BLOCK - 1));
                page_info.push((va, entry, expected_index));
            }
        }

        let t_reader = t.clone();
        let info_reader = page_info.clone();
        let null_index = t.null();
        let reader = std::thread::spawn(move || {
            for (va, entry, expected_index) in info_reader {
                while !is_range_covered(va, 1u64 << PAGE_SHIFT) {
                    std::hint::spin_loop();
                }
                // SAFETY: `t_reader.dwords.at` is live and `LEVEL1 / 2 + entry` is in bounds.
                let packed = unsafe {
                    (&*t_reader
                        .dwords
                        .at
                        .cast::<AtomicU64>()
                        .add(LEVEL1 / 2 + entry))
                        .load(Ordering::Acquire)
                };
                let index = packed as u32;
                assert_ne!(index, null_index, "COVERED published before Table::name for va={va:#x}");
                assert_eq!(index, expected_index, "unexpected table index for va={va:#x}");
            }
        });

        for &(va, _, _) in &page_info {
            name_buffer(va, 1u64 << PAGE_SHIFT);
        }
        reader.join().expect("reader thread");

        for &(va, _, _) in &page_info {
            buffer_released(va, 1u64 << PAGE_SHIFT);
        }
        for (id, wrap_va) in wraps {
            let _ = unmap(id, wrap_va, wrap_len, |_, _| None);
            free_ids(&[id]);
        }
        forget(&t);
        drop(t);
        drop(entries);
    }

    #[test]
    fn name_holding_huge_wrap_over_16mib_does_not_leak_windows() {
        let va = 0x86_0000_0000u64;
        let len = 256u64 << 20;
        let id = added(va, len, 0x36_0000_0000).expect("huge wrap id");
        {
            let mut o = owners();
            if let Some(Some(n)) = o.ids.get_mut(id as usize)
                && n.covered
            {
                n.covered = false;
                let (n_va, n_len) = (n.va, n.len);
                o.cover(n_va, n_len, -1);
            }
        }
        name_holding(va, 48 << 20);
        {
            let o = owners();
            let first_win = va & !(WINDOW - 1);
            let last_win = (va + (48 << 20) - 1) & !(WINDOW - 1);
            assert!(
                o.windows.range(first_win..=last_win).next().is_none(),
                "name_holding must cover huge wrap chunks without leaking permanent windows"
            );
            assert!(o.covered_at(va));
            assert!(o.covered_at(va + (16 << 20)));
            assert!(o.covered_at(va + (20 << 20)));
            assert!(o.covered_at(va + (32 << 20)));
            assert!(o.covered_at(va + (47 << 20)));
            assert!(!o.covered_at(va + (48 << 20)));
        }
        let (was_live, was_exposed) = unmap(id, va, len, |_, _| None);
        assert!(was_live && was_exposed);
        free_ids(&[id]);
        let o = owners();
        for off in [0u64, 16 << 20, 20 << 20, 32 << 20, 47 << 20] {
            assert!(!o.covered_at(va + off), "offset {off:#x} still covered after unmap");
        }
    }

    #[test]
    fn added_proactively_covers_large_high_va_wrap_and_unmaps_cleanly() {
        let va1 = 0x87_0000_0000u64;
        let len1 = 16u64 << 20;
        let va2 = 0x88_0000_0000u64;
        let len2 = 192u64 << 20;
        let id1 = added(va1, len1, 0x40_0000_0000).expect("16 MiB wrap");
        let id2 = added(va2, len2, 0x50_0000_0000).expect("192 MiB wrap");

        assert!(is_range_covered(va1, len1));
        assert!(is_range_covered(va2, len2));
        {
            let o = owners();
            assert!(o.covered_at(va1));
            assert!(o.covered_at(va1 + len1 - (1 << PAGE_SHIFT)));
            assert_eq!(o.named_at(va1), Some((id1, va1)));
            assert!(o.covered_at(va2));
            assert!(o.covered_at(va2 + (96 << 20)));
            assert!(o.covered_at(va2 + len2 - (1 << PAGE_SHIFT)));
            assert_eq!(o.named_at(va2 + (96 << 20)), Some((id2, va2)));
        }

        // Calling name_holding on a proactively covered huge wrap must not double-cover via huge_spans.
        name_holding(va2, 48 << 20);

        let (live1, exp1) = unmap(id1, va1, len1, |_, _| None);
        let (live2, exp2) = unmap(id2, va2, len2, |_, _| None);
        assert!(live1 && exp1);
        assert!(live2 && exp2);
        free_ids(&[id1, id2]);

        let o = owners();
        for addr in [
            va1,
            va1 + (8 << 20),
            va1 + len1 - (1 << PAGE_SHIFT),
            va2,
            va2 + (16 << 20),
            va2 + (96 << 20),
            va2 + len2 - (1 << PAGE_SHIFT),
        ] {
            assert!(!is_page_covered(addr), "COVERED bit still set at {addr:#x}");
            assert!(!o.covered_at(addr), "owners still covered at {addr:#x}");
        }
    }

    #[test]
    fn exposed_or_covered_ids_and_unmap_if_unexposed_protect_exposed_wraps() {
        let va_low = 0x2100_0000u64;
        let va_small_high = 0x8a_0000_0000u64;
        let va_proactive = 0x8b_0000_0000u64;
        let va_exposed = 0x8a_0100_0000u64;
        let small_len = 0x2_0000u64;
        let big_len = 8u64 << 20;

        let id_low = added(va_low, small_len, 0x45_0000_0000).expect("low wrap");
        let id_small_high = added(va_small_high, small_len, 0x45_1000_0000).expect("small high wrap");
        let id_proactive = added(va_proactive, big_len, 0x46_0000_0000).expect("proactive wrap");
        let id_exposed = added(va_exposed, small_len, 0x45_2000_0000).expect("exposed wrap");
        let id_missing = IDS - 1;

        assert_eq!(learn_missed_pages(&[va_exposed]), 1);

        let set = exposed_or_covered_ids(&[id_low, id_small_high, id_proactive, id_exposed, id_missing]);
        assert!(!set.contains(&id_low), "plain low-VA wrap must not be marked exposed/covered");
        assert!(!set.contains(&id_small_high), "small high-VA wrap (< MIN_PROACTIVE_WRAP) must not be marked exposed/covered");
        assert!(set.contains(&id_proactive), "proactively covered >= 4 MiB high-VA wrap must be protected");
        assert!(set.contains(&id_exposed), "explicitly exposed wrap must be protected");
        assert!(set.contains(&id_missing), "missing/unknown id must be conservatively protected");

        // `unmap_if_unexposed` must refuse exposed and proactively covered wraps.
        assert!(!unmap_if_unexposed(id_exposed, va_exposed, small_len, |_, _| None));
        assert!(!unmap_if_unexposed(id_proactive, va_proactive, big_len, |_, _| None));
        assert!(!unmap_if_unexposed(id_missing, va_low, small_len, |_, _| None));

        // Plain unexposed wraps unmap cleanly in one atomic step.
        assert!(unmap_if_unexposed(id_low, va_low, small_len, |_, _| None));
        assert!(unmap_if_unexposed(id_small_high, va_small_high, small_len, |_, _| None));
        free_ids(&[id_low, id_small_high]);

        // Clean up the remaining test wraps.
        let (live_e, exp_e) = unmap(id_exposed, va_exposed, small_len, |_, _| None);
        let (live_p, exp_p) = unmap(id_proactive, va_proactive, big_len, |_, _| None);
        assert!(live_e && exp_e);
        assert!(live_p && exp_p);
        free_ids(&[id_exposed, id_proactive]);
    }
}
