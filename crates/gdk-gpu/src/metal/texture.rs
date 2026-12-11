//! mac: title textures as Metal textures (`MACBOX_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use crate::fx::{CachePadded, FxHashMap as HashMap};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    /// First logical mip level present in `handle` (non-zero when leading
    /// unmapped or unviewed top mips were trimmed on a streamed CPU-fed texture).
    pub(crate) base_mip: u32,
    /// SRV `MostDetailedMip` lower bound used when `handle` was trimmed (0 if
    /// trimming was solely due to unwrapped leading mips).
    srv_base_mip: u32,
    /// `super::memory::wrap_epoch()` last checked when `base_mip > 0`.
    wrap_epoch: AtomicU64,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<gdk_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    /// Currently queued in [`UNTRIED`] awaiting upload (deduplicates concurrent
    /// slot binds to the same streaming texture).
    queued_untried: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// For a target, the bytes of title memory it takes from `memory`, by
    /// its console layout (`crate::resource::title_bytes`; the estimate
    /// where no layout is known): what `evict_unused` takes a newer target
    /// to have overwritten. 0 for other textures.
    title_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// Set once removed from `TEXTURES` (evicted, forgotten, or replaced by a
    /// remade texture) so cached descriptor entries never hand out stale handles.
    evicted: AtomicBool,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

/// Reusable pool of writable depth-twin plane textures (`R16_UINT`/`R32_UINT`/`R8_UINT`)
/// recycled when parent depth textures are dropped/evicted so recycled shadow-map
/// addresses never allocate fresh `MTLTexture`s or commit residency mid-frame.
static DEPTH_TWIN_POOL: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());
const MAX_DEPTH_TWIN_POOL: usize = 64;

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if let Some(Some(twin)) = self.twin.take() {
            let ws = super::working_set();
            let cap = if (ws > 0 && ws <= (12 << 30)) || under_memory_pressure() {
                4
            } else {
                MAX_DEPTH_TWIN_POOL
            };
            if let Ok(mut pool) = DEPTH_TWIN_POOL.lock() {
                for plane in twin.planes {
                    if pool.len() < cap && Arc::strong_count(&plane) == 1 {
                        pool.push(plane);
                    }
                }
            }
        }
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
/// Sharded by 64 KiB base address so parallel heap-sync workers avoid
/// bouncing a single `RwLock` cache line.
const TEXTURE_SHARDS: usize = 64;
type TextureShardMap = HashMap<(MemoryKey, u64), Arc<MetalTexture>>;
static TEXTURES: [CachePadded<RwLock<Option<TextureShardMap>>>; TEXTURE_SHARDS] =
    [const { CachePadded::new(RwLock::new(None)) }; TEXTURE_SHARDS];
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
static BY_MEMORY: Mutex<Option<HashMap<usize, Vec<(MemoryKey, u64)>>>> = Mutex::new(None);

#[inline]
fn texture_shard(memory: usize) -> &'static RwLock<Option<TextureShardMap>> {
    &TEXTURES[(memory >> 16) & (TEXTURE_SHARDS - 1)]
}

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = texture_shard(memory as usize).write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target && t.live_slots.load(Ordering::Acquire) > 0) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    t.evicted.store(true, Ordering::Release);
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::default).entry(memory as usize).or_default().extend(kept);
    }
    let mut evicted_b = 0u64;
    for t in &evicted {
        evicted_b = evicted_b.saturating_add(t.est_bytes);
    }
    if evicted_b > 0 {
        TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(evicted_b))).ok();
    }
    drop(evicted);
}

/// Detached write-watch trackers queued for paced `Tracked::drop_many` draining
/// so freeing hundreds of evicted/unviewed `MetalTexture`s immediately releases
/// their `MTLHeap` backing without holding `GUARDS` long enough to stall title
/// write faults.
static PENDING_DETACH: Mutex<VecDeque<crate::watch::Tracked>> = Mutex::new(VecDeque::new());

fn enqueue_pending_detach(iter: impl IntoIterator<Item = crate::watch::Tracked>) {
    let mut q = PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner());
    q.extend(iter);
}

fn drain_pending_detach(max: usize) -> Vec<crate::watch::Tracked> {
    let mut q = PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner());
    let n = q.len().min(max);
    q.drain(..n).collect()
}

/// Cached total estimated bytes of textures (including targets) in `TEXTURES`
/// (updated on insert/evict/forget) for O(1) memory-pressure checks in `reap`.
static TOTAL_TEX_BYTES: AtomicU64 = AtomicU64::new(0);

/// True when wrapped title memory plus cached textures approach the host GPU's
/// recommended working set (`>= 45%` on `<= 12 GiB` working sets / 16-18 GiB
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetEnv {
    Unset,
    Disabled,
    Bytes(u64),
}

/// Default upper cap on the automatic memory-pressure threshold (24 GiB) so
/// 48–64+ GiB Macs engage eviction before macOS IOGPU unwire/rewire stalls
/// kick in around ~26–30 GiB resident.
const DEFAULT_MAX_PRESSURE_BYTES: u64 = 24 << 30;

fn parse_budget_env(raw: Option<&str>) -> BudgetEnv {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return BudgetEnv::Unset;
    };
    if s.eq_ignore_ascii_case("off") || s == "0" {
        return BudgetEnv::Disabled;
    }
    match s.parse::<f64>() {
        Ok(gb) if gb.is_finite() && gb > 0.0 => BudgetEnv::Bytes((gb * 1073741824.0) as u64),
        Ok(0.0) => BudgetEnv::Disabled,
        _ => BudgetEnv::Unset,
    }
}

fn budget_env() -> BudgetEnv {
    static CACHE: OnceLock<BudgetEnv> = OnceLock::new();
    *CACHE.get_or_init(|| {
        let val = std::env::var("MACBOX_METAL_BUDGET_GB").ok();
        parse_budget_env(val.as_deref())
    })
}

fn pressure_threshold_bytes(ws: u64, env: BudgetEnv) -> Option<u64> {
    match env {
        BudgetEnv::Disabled => None,
        BudgetEnv::Bytes(b) => Some(b),
        BudgetEnv::Unset => {
            if ws == 0 {
                None
            } else {
                Some((ws.saturating_mul(7) / 10).min(DEFAULT_MAX_PRESSURE_BYTES))
            }
        }
    }
}

/// True when real Metal device allocations reach the configured memory budget
/// (`MACBOX_METAL_BUDGET_GB`, or `min(70% working_set, 24 GiB)` when unset;
/// `off`/`0` disables). Falls back to wrapped + cached textures when
/// `currentAllocatedSize` is unavailable.
pub(crate) fn under_memory_pressure() -> bool {
    let ws = super::working_set();
    let Some(limit) = pressure_threshold_bytes(ws, budget_env()) else {
        return false;
    };
    let alloc = super::metal().map_or(0, |m| m.current_allocated_bytes());
    if alloc > 0 {
        return alloc >= limit;
    }
    let (wrapped, ..) = super::memory::counts();
    let tex = TOTAL_TEX_BYTES.load(Ordering::Relaxed);
    let pct = if ws <= (12 << 30) { 45 } else { 58 };
    let fallback_limit = if ws > 0 { limit.min(ws.saturating_mul(pct) / 100) } else { limit };
    wrapped.saturating_add(tex) >= fallback_limit
}

/// A render target as `evict_unused` sees it in its pass over the textures.
struct TargetSeen {
    /// The frame it was last looked up or bound in.
    last_used: u64,
    /// Where its title memory starts (0: it has none of its own).
    memory: usize,
    /// Its GPU memory by the budget's estimate.
    est_bytes: u64,
    /// The descriptor slots that name it.
    live_slots: usize,
    /// Its bytes of title memory ([`MetalTexture::title_bytes`]).
    title_bytes: u64,
}

impl TargetSeen {
    /// Target `t`, with its frame of last use and its slot count as read.
    fn of(t: &MetalTexture, last_used: u64, live_slots: usize) -> Self {
        Self {
            last_used,
            memory: t.memory,
            est_bytes: t.est_bytes,
            live_slots,
            title_bytes: t.title_bytes,
        }
    }
}

/// The render targets of `seen` that are safe to evict in frame `frame`, by
/// index into `seen`:
///
/// 1. Unreferenced (`live_slots == 0`) targets older than `min_age`.
/// 2. Aliased targets whose console memory `[memory, memory + title_bytes)`
///    was physically overwritten by a newer target (`newer.last_used >
///    last_used`) and untouched for `overwrite_age` frames (dead even if a
///    stale bindless descriptor slot still names them).
///
/// The memory is the target's own in title memory
/// ([`MetalTexture::title_bytes`]), not the estimate of its GPU memory:
/// four bytes a texel are twice a 16-bit depth map's, and by that count a
/// shadow map reaches into the map the title placed after it.
fn target_candidates(
    seen: &[TargetSeen],
    frame: u64,
    min_age: u64,
    overwrite_age: u64,
) -> Vec<usize> {
    // Sort by console memory start for O(N log N) overlap detection.
    let mut by_addr: Vec<(usize, usize, u64)> = seen
        .iter()
        .filter(|t| t.memory != 0 && t.title_bytes > 0)
        .map(|t| {
            (
                t.memory,
                t.memory.saturating_add(t.title_bytes as usize),
                t.last_used,
            )
        })
        .collect();
    by_addr.sort_unstable_by_key(|&(s, _, _)| s);
    let mut candidates = Vec::new();
    for (i, t) in seen.iter().enumerate() {
        let (lu, mem, sz) = (t.last_used, t.memory, t.title_bytes);
        let age = frame.saturating_sub(lu);
        if t.live_slots == 0 && age >= min_age {
            candidates.push(i);
            continue;
        }
        if mem != 0 && sz > 0 && age >= overwrite_age {
            let end = mem.saturating_add(sz as usize);
            // Check if any target starting before `end` overlaps `[mem, end)` with a newer `last_used`.
            let upper = by_addr.partition_point(|&(s, _, _)| s < end);
            let mut overwritten = false;
            for &(os, oe, olu) in by_addr[..upper].iter().rev() {
                if oe <= mem && os.saturating_add(64 << 20) < mem {
                    break;
                }
                if os < end && oe > mem && olu > lu {
                    overwritten = true;
                    break;
                }
            }
            if overwritten {
                candidates.push(i);
            }
        }
    }
    candidates
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal, and,
/// once render targets are over their own budget, those [`target_candidates`]
/// names, releasing theirs in `rt_heaps`.
pub(crate) fn evict_unused(frame: u64) {
    // Size the texture cache budget from both the emulated console's memory
    // footprint and the host GPU's recommended working set: large enough to
    // keep initial-load and active-area textures warm (0 load-time evictions),
    // yet bounded so long movement sessions never push wired Metal residency
    // into kernel memory pressure on top of wrapped title memory buffers.
    let ws = super::working_set();
    let (wrapped_b, ..) = super::memory::counts();
    let console_ram: u64 = match crate::console::current() {
        crate::console::Console::SeriesX => 14 << 30,
        crate::console::Console::SeriesS => 8 << 30,
    };
    let low_mem = ws > 0 && ws <= (14 << 30);
    let mid_mem = ws > 0 && ws <= (20 << 30);
    let (unused_high, unused_low, total_high, hard_high, target_high) = if ws > 0 {
        let uh = if low_mem {
            (ws / 32).clamp(64 << 20, 128 << 20)
        } else {
            (ws / 16).clamp(128 << 20, if mid_mem { 256 << 20 } else { 512 << 20 })
        };
        let ul = uh / 2;
        let th_floor = if low_mem { 256 << 20 } else { 512 << 20 };
        let th = (console_ram / 4).min(ws / 6).clamp(th_floor, 2 << 30);
        let hh = (ws / 4).clamp(if low_mem { 384 << 20 } else { 768 << 20 }, 3 << 30).max(th);
        let rth = (ws / 16).clamp(if low_mem { 256 << 20 } else { 512 << 20 }, if mid_mem { 1024 << 20 } else { 1280 << 20 });
        (uh, ul, th, hh, rth)
    } else {
        let uh = (console_ram / 16).clamp(128 << 20, 512 << 20);
        let th = (console_ram / 4).clamp(512 << 20, 2 << 30);
        (uh, uh / 2, th, th.saturating_add(1 << 30), 1024 << 20)
    };
    // Optional explicit cap on cold unreferenced textures kept for reuse
    // (`MACBOX_TEXTURE_UNUSED_MB=<MiB>`), also aging them out after 30 frames.
    static UNUSED_CAP: OnceLock<u64> = OnceLock::new();
    let unused_cap = *UNUSED_CAP.get_or_init(|| {
        let mb = std::env::var("MACBOX_TEXTURE_UNUSED_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        if mb > 0 {
            tracing::info!(mb, "MACBOX_TEXTURE_UNUSED_MB: capping unused texture cache");
        }
        mb << 20
    });
    let (unused_high, unused_low) = if unused_cap > 0 {
        (unused_cap, unused_cap / 2)
    } else {
        (unused_high, unused_low)
    };
    let (live_b, unused_b, target_b, pressure, mut cands, mut target_cands) = {
        let (mut lb, mut ub, mut tb) = (0u64, 0u64, 0u64);
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            for t in m.values() {
                if t.target {
                    tb += t.est_bytes;
                    continue;
                }
                if t.live_slots.load(Ordering::Acquire) > 0 {
                    lb += t.est_bytes;
                } else {
                    ub += t.est_bytes;
                }
            }
        }
        TOTAL_TEX_BYTES.store(lb.saturating_add(ub).saturating_add(tb), Ordering::Relaxed);
        let alloc_b = super::metal().map_or(0, |m| m.current_allocated_bytes());
        let pressure = match pressure_threshold_bytes(ws, budget_env()) {
            None => false,
            Some(limit) if alloc_b > 0 => alloc_b >= limit,
            Some(limit) => {
                let pressure_pct = if mid_mem { 45 } else { 50 };
                let fallback_limit = if ws > 0 { limit.min(ws.saturating_mul(pressure_pct) / 100) } else { limit };
                wrapped_b.saturating_add(lb).saturating_add(ub).saturating_add(tb) >= fallback_limit
            }
        };
        if low_mem || pressure {
            let drained: Vec<Arc<MetalTexture>> = {
                let mut pool = DEPTH_TWIN_POOL.lock().unwrap_or_else(|e| e.into_inner());
                let keep = if pressure { 2 } else { 4 };
                if pool.len() > keep {
                    pool.drain(keep..).collect()
                } else {
                    Vec::new()
                }
            };
            drop(drained);
        }
        // `MACBOX_METAL_TARGET_EVICT` (default on): periodically sweep unreferenced
        // render targets untouched for >=300 frames even when total RT bytes are
        // below `target_high`, so targets abandoned after resets/transitions don't
        // linger in `rt_heaps`.
        static TARGET_EVICT: OnceLock<bool> = OnceLock::new();
        let target_evict_always = *TARGET_EVICT.get_or_init(|| {
            !std::env::var("MACBOX_METAL_TARGET_EVICT").is_ok_and(|v| v.trim() == "0")
        });
        let periodic_target_sweep = target_evict_always && tb > 0 && frame % 60 == 0;
        let over_hard = lb + ub > hard_high || pressure;
        let unused_floor = if over_hard { 0 } else { (unused_low / 2).min(64 << 20) };
        let want_non_target = ub > unused_floor && (pressure || ub > unused_high || lb + ub > total_high);
        let want_target = tb > target_high || periodic_target_sweep;
        if !want_non_target && !want_target {
            return;
        }
        let min_age: u64 = if unused_cap > 0 {
            30
        } else if pressure {
            60
        } else if lb + ub > total_high {
            90
        } else {
            180
        };
        let min_gpu_written_age: u64 = if pressure { 300 } else { 600 };
        let target_heavy = tb > target_high.saturating_add(512 << 20);
        let min_target_age: u64 = if (low_mem || target_heavy) && pressure {
            240
        } else if pressure || target_evict_always {
            300
        } else {
            600
        };
        let overwrite_age: u64 = if target_heavy && pressure { 120 } else { 240 };
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        // Each target seen, and its key.
        let mut target_all: Vec<TargetSeen> = Vec::new();
        let mut target_keys: Vec<(MemoryKey, u64)> = Vec::new();
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            for (&k, t) in m {
                let lu = t.last_used.load(Ordering::Relaxed);
                let ls = t.live_slots.load(Ordering::Acquire);
                if t.target {
                    if want_target {
                        target_all.push(TargetSeen::of(t, lu, ls));
                        target_keys.push(k);
                    }
                } else if want_non_target && ls == 0 {
                    let req = if t.pinned() { min_gpu_written_age } else { min_age };
                    if frame.saturating_sub(lu) >= req {
                        cands.push((lu, k, t.memory, t.est_bytes));
                    }
                }
            }
        }
        // The render targets that are safe to evict ([`target_candidates`]).
        let target_cands: Vec<(u64, (MemoryKey, u64), usize, u64)> =
            target_candidates(&target_all, frame, min_target_age, overwrite_age)
                .into_iter()
                .map(|i| {
                    let t = &target_all[i];
                    (t.last_used, target_keys[i], t.memory, t.est_bytes)
                })
                .collect();
        (lb, ub, tb, pressure, cands, target_cands)
    };
    let over_hard = live_b + unused_b > hard_high || pressure;
    let unused_floor = if over_hard { 0 } else { (unused_low / 2).min(64 << 20) };
    let min_age: u64 = if unused_cap > 0 {
        30
    } else if pressure {
        60
    } else if live_b + unused_b > total_high {
        90
    } else {
        180
    };
    // Pace LRU eviction into small batches so `BY_MEMORY`/`TEXTURES`/`GUARDS`
    // lock hold times stay sub-millisecond even during fast traversal.
    let max_evict = if unused_b > (512 << 20) {
        1024
    } else if unused_b > (256 << 20) {
        512
    } else if unused_b > (128 << 20) || !over_hard {
        256
    } else {
        128
    };
    if !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        let mut to_evict: Vec<(usize, (MemoryKey, u64), usize)> = Vec::new();
        for (_, k, mem, sz) in cands {
            if to_evict.len() >= max_evict
                || rem_unused <= unused_floor
                || (!pressure && rem_unused <= unused_low && live_b + rem_unused <= total_high)
            {
                break;
            }
            rem_unused = rem_unused.saturating_sub(sz);
            to_evict.push(((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem));
        }
        to_evict.sort_unstable_by_key(|&(s, _, _)| s);
        let mut i = 0;
        while i < to_evict.len() {
            let s = to_evict[i].0;
            let mut j = i + 1;
            while j < to_evict.len() && to_evict[j].0 == s {
                j += 1;
            }
            let mut map = TEXTURES[s].write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                for &(_, k, mem) in &to_evict[i..j] {
                    let ok = m.get(&k).is_some_and(|t| {
                        let req = if t.pinned() {
                            if pressure { 300 } else { 600 }
                        } else {
                            min_age
                        };
                        !t.target
                            && t.live_slots.load(Ordering::Acquire) == 0
                            && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= req
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            i = j;
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        let mut evicted_b = 0u64;
        let mut evicted_trackers = Vec::new();
        for t in &evicted {
            evicted_b = evicted_b.saturating_add(t.est_bytes);
            if let Some(tr) = t.take_tracked() {
                evicted_trackers.push(tr);
            }
        }
        if evicted_b > 0 {
            TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(evicted_b))).ok();
        }
        if !evicted_trackers.is_empty() {
            enqueue_pending_detach(evicted_trackers);
        }
        drop(evicted);
    }
    // Evict cold, unreferenced render/depth targets (`live_slots == 0`) that have
    // not been rendered to or sampled for `min_target_age` frames, reclaiming
    // `rt_heaps` memory from menus, loading screens, and dead aliased pools.
    if !target_cands.is_empty() {
        target_cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_target = target_b;
        let target_floor = if target_b > target_high { target_high / 2 } else { 0 };
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        let mut to_evict: Vec<(usize, (MemoryKey, u64), usize)> = Vec::new();
        for (_, k, mem, sz) in target_cands {
            if to_evict.len() >= 32 || (!pressure && target_floor > 0 && rem_target <= target_floor) {
                break;
            }
            rem_target = rem_target.saturating_sub(sz);
            to_evict.push(((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem));
        }
        to_evict.sort_unstable_by_key(|&(s, _, _)| s);
        let mut i = 0;
        while i < to_evict.len() {
            let s = to_evict[i].0;
            let mut j = i + 1;
            while j < to_evict.len() && to_evict[j].0 == s {
                j += 1;
            }
            let mut map = TEXTURES[s].write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                for &(_, k, mem) in &to_evict[i..j] {
                    let ok = m.get(&k).is_some_and(|t| {
                        let age = frame.saturating_sub(t.last_used.load(Ordering::Relaxed));
                        t.target && (age >= if pressure { 120 } else { 240 })
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            i = j;
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        if !evicted.is_empty() {
            crate::descriptor::metal::evict_textures(&evicted);
        }
        drop(evicted);
    }
}

/// Diagnostic breakdown of `TEXTURES` (called only when `MACBOX_METAL_STATS` is set).
pub(crate) fn debug_stats() -> String {
    let (mut t_cnt, mut t_b) = (0u64, 0u64);
    let (mut l_cnt, mut l_b) = (0u64, 0u64);
    let (mut u_cnt, mut u_b) = (0u64, 0u64);
    let (mut z_cnt, mut z_b) = (0u64, 0u64);
    let (mut mm_cnt, mut mm_full, mut mm_need) = (0u64, 0u64, 0u64);
    let (mut un_cnt, mut un_b) = (0u64, 0u64);
    let (mut uploaded_b, mut h0_b, mut unmap_b, mut zero_sub_b, mut unwrapped_z_b, mut trim_save_b) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut trimmed_cnt, mut trimmed_saved_b) = (0u64, 0u64);
    let mut live_ranges: Vec<(usize, usize)> = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for t in m.values() {
            if t.target {
                t_cnt += 1;
                t_b += t.est_bytes;
                continue;
            }
            if t.base_mip > 0 {
                trimmed_cnt += 1;
                let full_b = t.spans.iter().map(|&(_, e)| e as u64).max().unwrap_or(t.est_bytes);
                trimmed_saved_b += full_b.saturating_sub(t.est_bytes);
            }
            let is_live = t.live_slots.load(Ordering::Relaxed) > 0;
            if is_live {
                l_cnt += 1;
                l_b += t.est_bytes;
                live_ranges.push((t.memory, t.memory.saturating_add(t.est_bytes as usize)));
            } else {
                u_cnt += 1;
                u_b += t.est_bytes;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            if !tried {
                un_cnt += 1;
                un_b += t.est_bytes;
            } else if let Ok(st) = t.state.try_lock() {
                if st.hashes.iter().all(|&h| h <= 1) {
                    z_cnt += 1;
                    z_b += t.est_bytes;
                }
                if is_live {
                    let mut first_active = u32::MAX;
                    let mips = t.mips.max(1);
                    for (sub, &(a, b)) in t.spans.iter().enumerate() {
                        let sz = b.saturating_sub(a) as u64;
                        let h = st.hashes.get(sub).copied().unwrap_or(0);
                        if h > 1 {
                            uploaded_b += sz;
                            first_active = first_active.min(sub as u32 % mips);
                        } else if h == 0 {
                            h0_b += sz;
                        } else if all_pages_unmapped(&st.unmapped, t.memory + a, t.memory + b) {
                            unmap_b += sz;
                        } else {
                            zero_sub_b += sz;
                            if super::memory::range_unwrapped(t.memory + a, t.memory + b) {
                                unwrapped_z_b += sz;
                            }
                        }
                    }
                    if first_active > t.base_mip && first_active < mips {
                        let shift = ((first_active - t.base_mip) * 2).min(30);
                        let need = (t.est_bytes >> shift).max(4096);
                        trim_save_b += t.est_bytes.saturating_sub(need);
                    }
                }
            }
            let mv = t.min_viewed_mip.load(Ordering::Relaxed);
            if mv > 0 && mv < u8::MAX && u32::from(mv) < t.mips {
                mm_cnt += 1;
                mm_full += t.est_bytes;
                let shift = (u32::from(mv) * 2).min(30);
                mm_need += (t.est_bytes >> shift).max(4096);
            }
        }
    }
    live_ranges.sort_unstable_by_key(|&(s, _)| s);
    let (mut uniq_b, mut cur_s, mut cur_e) = (0u64, 0usize, 0usize);
    for (s, e) in live_ranges {
        if s > cur_e {
            uniq_b += (cur_e - cur_s) as u64;
            cur_s = s;
            cur_e = e;
        } else {
            cur_e = cur_e.max(e);
        }
    }
    uniq_b += (cur_e - cur_s) as u64;
    let remade = REMADE.lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "tex_target={t_cnt}({}M) tex_live={l_cnt}({}M uniq={}M up={}M h0={}M unmap={}M zsub={}M(unwrapped={}M) trim_save={}M trimmed={trimmed_cnt}({}M)) tex_unused={u_cnt}({}M) tex_untried={un_cnt}({}M) tex_zero={z_cnt}({}M) tex_minmip={mm_cnt}({}M->{}M) remade={remade}",
        t_b >> 20, l_b >> 20, uniq_b >> 20, uploaded_b >> 20, h0_b >> 20, unmap_b >> 20, zero_sub_b >> 20, unwrapped_z_b >> 20, trim_save_b >> 20, trimmed_saved_b >> 20, u_b >> 20, un_b >> 20, z_b >> 20, mm_full >> 20, mm_need >> 20
    )
}
/// Compact entry in [`VIEWED`] carrying a cached copy of `tracked_bit` so
/// `refresh_viewed` checks `crate::watch::clean_bit` on clean textures without
/// chasing 30,000+ heap `Arc<MetalTexture>` pointers every frame.
struct ViewedEntry {
    tex: Arc<MetalTexture>,
    bit: AtomicU32,
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<ViewedEntry>> = RwLock::new(Vec::new());
/// Staging buffer for textures first bound in parallel `sync_heaps` workers so
/// `add_slot` never takes `VIEWED.write()` during descriptor syncing.
static HAS_NEW_VIEWED: AtomicBool = AtomicBool::new(false);
static NEW_VIEWED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

#[inline]
fn enqueue_untried(t: &Arc<MetalTexture>) {
    if !t.queued_untried.swap(true, Ordering::AcqRel) {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        q.push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
}

fn drain_untried() -> Vec<Arc<MetalTexture>> {
    if !HAS_UNTRIED.load(Ordering::Acquire) {
        return Vec::new();
    }
    let items = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        HAS_UNTRIED.store(false, Ordering::Release);
        std::mem::take(&mut *q)
    };
    for t in &items {
        t.queued_untried.store(false, Ordering::Release);
    }
    items
}

fn drain_new_viewed() -> Vec<Arc<MetalTexture>> {
    if !HAS_NEW_VIEWED.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut q = NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner());
    HAS_NEW_VIEWED.store(false, Ordering::Release);
    std::mem::take(&mut *q)
}

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a previously uploaded texture gains a finer viewed
/// mip, queues it for immediate upload before the next submission.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    if t.min_viewed_mip.load(Ordering::Relaxed) <= lvl {
        return;
    }
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev && t.tried.load(Ordering::Acquire) {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        enqueue_untried(t);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed). A copy never uploaded, or whose memory
/// was written or went unwatched since its upload (while no slot viewed it,
/// the frame's first pass passed it over), is uploaded before the next
/// submission. Whether the slot waits for an upload ([`queue_upload`]).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) -> bool {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_add(1, Ordering::Relaxed);
    if t.target {
        return false;
    }
    if !t.listed.load(Ordering::Relaxed) && !t.listed.swap(true, Ordering::AcqRel) {
        let mut q = NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner());
        q.push(t.clone());
        HAS_NEW_VIEWED.store(true, Ordering::Release);
    }
    queue_upload(t)
}

/// Queues the upload of a CPU-fed copy never uploaded, or whose memory was
/// written or went unwatched since, for before the next submission. Whether
/// a slot viewing it now waits for an upload: that one, or that of mips a
/// view newly takes ([`note_viewed_mip`]).
pub(crate) fn queue_upload(t: &Arc<MetalTexture>) -> bool {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return false;
    }
    let tried = t.tried.load(Ordering::Relaxed);
    let stale = tried
        && match t.tracked_state.load(Ordering::Acquire) {
            0 => true,
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                bit == u32::MAX || !crate::watch::clean_bit(Some(bit))
            }
            _ => false,
        };
    if stale {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    if stale || !tried {
        enqueue_untried(t);
    }
    stale || !tried || t.needs_mip_upload.load(Ordering::Acquire)
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_sub(1, Ordering::Relaxed);
}

enum UploadCmd {
    Copy {
        buf: Handle,
        offset: u64,
        row: u64,
        image: u64,
        tex: Handle,
        mip: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
    },
    Detile(super::stream::DetileUploadArgs),
}

impl UploadCmd {
    fn emit(self, stream: &mut Stream) {
        match self {
            UploadCmd::Copy { buf, offset, row, image, tex, mip, slice, origin, size } => {
                stream.upload(buf, offset, row, image, tex, mip, slice, origin, size);
            }
            UploadCmd::Detile(args) => stream.detile_upload(&args),
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            UploadCmd::Copy { image, size, .. } => image.saturating_mul(u64::from(size[2].max(1))),
            UploadCmd::Detile(a) => a.dst_row_bytes.saturating_mul(u64::from(a.elem_h)),
        }
    }

    fn is_zero_copy(&self) -> bool {
        matches!(self, UploadCmd::Detile(a) if a.src_va != 0 || a.paged)
    }
}

/// Prepared texture uploads from Phase 2 (`refresh_viewed_prepared` /
/// `refresh_untried_prepared`), built entirely outside `BUILDING.read()` so
/// parallel Rayon detiling never deadlocks against `descriptor::metal`'s
/// Rayon `BUILDING.read()` workers or `BUILDING.write()` unmappers.
///
/// `queue::upload_viewed` validates [`PreparedUploads::zc_pins_valid`] once
/// under `BUILDING.read()` before emitting commands and calling
/// `enqueue_submit`; on the rare concurrent-unmap race it drops
/// `BUILDING.read()` and runs [`PreparedUploads::fallback_zero_copy_to_staged`].
pub(crate) struct PreparedUploads {
    unmap_epoch: u64,
    cmds: Vec<UploadCmd>,
    staging: Vec<Staging>,
    zc_textures: Vec<Arc<MetalTexture>>,
}

impl PreparedUploads {
    fn empty() -> Self {
        Self {
            unmap_epoch: 0,
            cmds: Vec::new(),
            staging: Vec::new(),
            zc_textures: Vec::new(),
        }
    }

    /// True if every zero-copy title-wrap pin captured during Phase 2 is still
    /// live in `memory::WRAPS`. Caller must hold `memory::BUILDING.read()`.
    pub(crate) fn zc_pins_valid(&self) -> bool {
        if self.zc_textures.is_empty() {
            return true;
        }
        self.staging.iter().all(|s| super::memory::pins_valid(&s._pins, self.unmap_epoch))
    }

    /// Drops zero-copy `DetileUpload` commands and their pins (keeping all
    /// already-staged commands and staging chunks intact) and re-uploads only
    /// the affected textures strictly through staging buffers. Must be called
    /// without holding `memory::BUILDING.read()`.
    pub(crate) fn fallback_zero_copy_to_staged(&mut self) {
        self.cmds.retain(|c| !c.is_zero_copy());
        for s in &mut self.staging {
            s._pins.clear();
        }
        let textures = std::mem::take(&mut self.zc_textures);
        if !textures.is_empty() {
            let mut batch = StagingBatch::default();
            for tex in textures {
                tex.reupload_staged(&mut self.cmds, &mut batch);
            }
            if let Some(s) = batch.finish() {
                self.staging.push(s);
            }
        }
        self.unmap_epoch = super::memory::epochs().0;
    }

    /// Emits all prepared upload commands into `stream` and returns the
    /// `Staging` guards that keep staging chunks and wrap pins alive until GPU
    /// completion.
    pub(crate) fn emit_all(self, stream: &mut Stream) -> Vec<Staging> {
        for c in self.cmds {
            c.emit(stream);
        }
        self.staging
    }
}

/// GPU compute-shader detiling (`MACBOX_METAL_GPU_DETILE`, on by default;
/// `=0` forces CPU detiling): reads console-tiled bytes from zero-copy
/// single-wrap title memory, paged multi-wrap title memory, or staged slices
/// into a GPU-private linear scratch buffer for blitting into Metal textures.
pub(crate) fn gpu_detile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_GPU_DETILE")
            .map(|v| !matches!(v.trim(), "0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO"))
            .unwrap_or(true)
    })
}

/// Paged zero-copy GPU detiling for multi-wrap streaming textures
/// (`MACBOX_METAL_GPU_DETILE_PAGED`, on by default; `=0` falls back to staged
/// CPU `memcpy` into staging buffers).
pub(crate) fn gpu_detile_paged_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_GPU_DETILE_PAGED")
            .map(|v| !matches!(v.trim(), "0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO"))
            .unwrap_or(true)
    })
}

/// Builds the GPU detile parameters for a 2D/array console-tiled subresource
/// (or partial row band) if supported by `detile_2d_to_linear`. Returns
/// `(args_without_src, sub_base_offset_in_texture, sub_tiled_bytes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_gpu_detile_plan(
    layout: &gdk_formats::texture::Layout,
    tex_handle: Handle,
    tex_w: u32,
    tex_h: u32,
    compressed: bool,
    base_mip: u32,
    mip: u32,
    slice: u32,
    band_rows: Option<std::ops::Range<u32>>,
) -> Option<(super::stream::DetileUploadArgs, usize, usize)> {
    use gdk_formats::texture::{Dimension, Swizzle};
    if layout.desc.dimension == Dimension::Tex3d || layout.desc.samples != 1 || layout.thick {
        return None;
    }
    let (kind, blog2) = match layout.desc.swizzle {
        Swizzle::SW_256B_S => (0u32, 8u32),
        Swizzle::SW_256B_D => (1, 8),
        Swizzle::SW_4KB_S => (0, 12),
        Swizzle::SW_4KB_D => (1, 12),
        Swizzle::SW_64KB_S => (0, 16),
        Swizzle::SW_64KB_D => (1, 16),
        _ => return None,
    };
    let elem_bytes = layout.desc.element_bytes;
    if !elem_bytes.is_power_of_two() || elem_bytes > 16 || mip < base_mip {
        return None;
    }
    let elog2 = elem_bytes.trailing_zeros();
    let m = layout.mips.get(mip as usize)?;
    if m.depth != 1 || m.width == 0 || m.height == 0 {
        return None;
    }
    let [bw, bh, _] = layout.block;
    if !bw.is_power_of_two() || !bh.is_power_of_two() {
        return None;
    }
    let (bw_log2, bh_log2) = (bw.trailing_zeros(), bh.trailing_zeros());
    let mip_w = (tex_w >> mip).max(1);
    let mip_h = (tex_h >> mip).max(1);
    let block_h = if compressed { 4u32 } else { 1u32 };
    let (row_start, elem_h, origin_y, size_h) = match band_rows {
        Some(rows) => {
            let r0 = rows.start.min(m.height);
            let r1 = rows.end.min(m.height);
            if r0 >= r1 {
                return None;
            }
            let y_px = r0.saturating_mul(block_h);
            let h_px = r1.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
            if h_px == 0 {
                return None;
            }
            (r0, r1 - r0, y_px, h_px)
        }
        None => (0u32, m.height, 0u32, mip_h),
    };
    let sub_base = u64::from(slice).checked_mul(layout.slice_size)?.checked_add(m.offset)?;
    let (in_tail, tail_x, tail_y, pitch_blocks, eff_sub_base, sub_len, eff_row_start) = match m.tail {
        Some(t) => (true, t.x, t.y, 0u32, sub_base, 1u64 << blog2, row_start),
        None => {
            let pb = m.pitch / bw;
            if pb == 0 || m.width > pb.saturating_mul(bw) {
                return None;
            }
            let yb_first = row_start / bh;
            let yb_last = (row_start + elem_h - 1) / bh;
            let band_off = (u64::from(yb_first) * u64::from(pb)) << blog2;
            let len = (u64::from(yb_last - yb_first + 1) * u64::from(pb)) << blog2;
            let base = sub_base.checked_add(band_off)?;
            let rel_row_start = row_start - yb_first * bh;
            (false, 0, 0, pb, base, len, rel_row_start)
        }
    };
    if eff_sub_base.checked_add(sub_len).is_none_or(|end| end > layout.size) {
        return None;
    }
    let dst_row_bytes = (u64::from(m.width) * u64::from(elem_bytes)).next_multiple_of(16);
    Some((
        super::stream::DetileUploadArgs {
            src_buf: 0,
            src_offset: 0,
            src_va: 0,
            src_len: sub_len,
            dst_tex: tex_handle,
            kind,
            elog2,
            blog2,
            bw_log2,
            bh_log2,
            in_tail,
            level: mip - base_mip,
            slice,
            pitch_blocks,
            tail_x,
            tail_y,
            elem_w: m.width,
            elem_h,
            row_start: eff_row_start,
            dst_row_bytes,
            origin: [0, origin_y],
            size: [mip_w, size_h],
            paged: false,
            page_off: 0,
        },
        eff_sub_base as usize,
        sub_len as usize,
    ))
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

static UP_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_N: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_NS: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_N: AtomicU64 = AtomicU64::new(0);
static UP_TAKE_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETILE_NS: AtomicU64 = AtomicU64::new(0);
static UP_WORK_N: AtomicU64 = AtomicU64::new(0);
static UP_FALSE_DIRTY_N: AtomicU64 = AtomicU64::new(0);
static UP_UNTRACKED_N: AtomicU64 = AtomicU64::new(0);
static UP_CMDS_N: AtomicU64 = AtomicU64::new(0);
static UP_BYTES_N: AtomicU64 = AtomicU64::new(0);
static UP_GDET_ZC_N: AtomicU64 = AtomicU64::new(0);
static UP_GDET_PAGED_N: AtomicU64 = AtomicU64::new(0);
static UP_GDET_STG_N: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_upload_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let scan = UP_SCAN_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach = UP_DETACH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach_n = UP_DETACH_N.swap(0, Ordering::Relaxed) as f64 / f;
    let track = UP_TRACK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let track_n = UP_TRACK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let take = UP_TAKE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detile = UP_DETILE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let work_n = UP_WORK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let false_n = UP_FALSE_DIRTY_N.swap(0, Ordering::Relaxed) as f64 / f;
    let untrk_n = UP_UNTRACKED_N.swap(0, Ordering::Relaxed) as f64 / f;
    let cmds = UP_CMDS_N.swap(0, Ordering::Relaxed) as f64 / f;
    let kib = UP_BYTES_N.swap(0, Ordering::Relaxed) as f64 / 1024.0 / f;
    let gdet_zc = UP_GDET_ZC_N.swap(0, Ordering::Relaxed) as f64 / f;
    let gdet_pg = UP_GDET_PAGED_N.swap(0, Ordering::Relaxed) as f64 / f;
    let gdet_stg = UP_GDET_STG_N.swap(0, Ordering::Relaxed) as f64 / f;
    let gdet_s = if gdet_zc > 0.0 || gdet_pg > 0.0 || gdet_stg > 0.0 {
        format!(" gdet={gdet_zc:.1}z/{gdet_pg:.1}p/{gdet_stg:.1}s")
    } else {
        String::new()
    };
    format!(
        "scan={scan:.2}ms detach={detach:.2}ms({detach_n:.1}) track={track:.2}ms({track_n:.1}) take={take:.2}ms detile={detile:.2}ms work={work_n:.1}(false={false_n:.1} untrk={untrk_n:.1}) cmds={cmds:.1}({kib:.0}KiB){gdet_s}"
    )
}

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Phase 1 (single-threaded): attach trackers and take dirty pages in one
/// batched `Tracked::take_many` hold so hundreds of dirty
/// textures sharing pages do not contend on `GUARDS` one by one.
fn take_dirty_batch(frame: u64, todo: Vec<Arc<MetalTexture>>, timed: bool, record_stats: bool) -> Vec<DirtyWork> {
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    if todo.len() >= 2 {
        struct PendingTracked {
            tex: Arc<MetalTexture>,
            track_start: usize,
            track_len: usize,
            tried: bool,
            mip_needed: bool,
        }
        let mut pending: Vec<PendingTracked> = Vec::with_capacity(todo.len());
        let t_trk = (timed && record_stats).then(std::time::Instant::now);
        // Filter eligible textures and batch-attach write-watch trackers for all
        // newly-seen ones (`tracked_state == 0`) in one `GUARDS.write()` hold.
        let mut eligible: Vec<(Arc<MetalTexture>, usize, usize, bool, bool)> = Vec::with_capacity(todo.len());
        let mut need_track_idx: Vec<usize> = Vec::new();
        for t in todo {
            if t.target || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let prev_frame = t.checked.swap(frame, Ordering::Relaxed);
            if prev_frame == frame {
                continue;
            }
            let Some(layout) = t.layout.as_ref() else { continue };
            let (track_start, track_len) = t.tracked_span();
            if track_len == 0 {
                continue;
            }
            let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { t.depth_or_layers };
            let mips = t.mips.min(layout.mips.len() as u32);
            if slices.saturating_mul(mips) == 0 {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
            if t.tracked_state.load(Ordering::Acquire) == 0 {
                need_track_idx.push(eligible.len());
            }
            eligible.push((t, track_start, track_len, tried, mip_needed));
        }
        if need_track_idx.len() >= 2 {
            let reqs: Vec<(usize, usize, bool)> = need_track_idx
                .iter()
                .map(|&idx| (eligible[idx].1, eligible[idx].2, true))
                .collect();
            let made_list = crate::watch::track_many(&reqs);
            let mut surplus: Vec<crate::watch::Tracked> = Vec::new();
            let mut attached = 0u64;
            for (idx, made) in need_track_idx.into_iter().zip(made_list) {
                let (ref t, track_start, track_len, _, _) = eligible[idx];
                let end = track_start + track_len;
                let made = match made {
                    Some(tr) if tr.untracked(track_start, end).is_empty() => Some(tr),
                    Some(tr) => {
                        surplus.push(tr);
                        None
                    }
                    None => None,
                };
                let mut g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if t.tracked_state.load(Ordering::Relaxed) != 0 {
                    drop(g);
                    if let Some(tr) = made {
                        surplus.push(tr);
                    }
                    continue;
                }
                match made {
                    Some(tr) => {
                        t.tracked_bit.store(tr.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                        *g = Some(tr);
                        t.tracked_state.store(1, Ordering::Release);
                        attached += 1;
                    }
                    None => {
                        t.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                        t.tracked_state.store(2, Ordering::Release);
                    }
                }
            }
            if !surplus.is_empty() {
                crate::watch::Tracked::drop_many(surplus);
            }
            if timed && record_stats && attached > 0 {
                UP_TRACK_N.fetch_add(attached, Ordering::Relaxed);
            }
        }
        for (t, track_start, track_len, tried, mip_needed) in eligible {
            let was_unattached = t.tracked_state.load(Ordering::Relaxed) == 0;
            if t.ensure_tracked() {
                if timed && record_stats && was_unattached {
                    UP_TRACK_N.fetch_add(1, Ordering::Relaxed);
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                pending.push(PendingTracked { tex: t, track_start, track_len, tried, mip_needed });
            } else {
                let sum = sampled_sum(track_start, track_len);
                if tried && !mip_needed && t.sum.load(Ordering::Relaxed) == sum {
                    continue;
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                work.push(DirtyWork { tex: t, tracked: false, tried, copy: Vec::new(), zero: Vec::new(), sum });
            }
        }
        if let Some(t0) = t_trk {
            UP_TRACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        if !pending.is_empty() {
            let mut active: Vec<(usize, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> =
                Vec::with_capacity(pending.len());
            for (idx, item) in pending.iter().enumerate() {
                let g = item.tex.tracked.lock().unwrap_or_else(|e| e.into_inner());
                let keep = match g.as_ref() {
                    Some(tr) => !(item.tried && !item.mip_needed && tr.clean()),
                    None => false,
                };
                if keep {
                    active.push((idx, g));
                } else {
                    drop(g);
                    item.tex.uploading.store(false, Ordering::Release);
                }
            }
            let taken = if !active.is_empty() {
                let reqs: Vec<(&crate::watch::Tracked, usize, usize)> = active
                    .iter()
                    .map(|(idx, g)| {
                        let item = &pending[*idx];
                        (g.as_ref().unwrap(), item.track_start, item.track_start + item.track_len)
                    })
                    .collect();
                crate::watch::Tracked::take_many(&reqs)
            } else {
                Vec::new()
            };
            let active_indices: Vec<usize> = active.into_iter().map(|(idx, _)| idx).collect();
            let mut slots: Vec<Option<PendingTracked>> = pending.into_iter().map(Some).collect();
            for (idx, (copy, zero)) in active_indices.into_iter().zip(taken) {
                let item = slots[idx].take().unwrap();
                if item.tried && !item.mip_needed && copy.is_empty() && zero.is_empty() {
                    item.tex.uploading.store(false, Ordering::Release);
                    continue;
                }
                work.push(DirtyWork { tex: item.tex, tracked: true, tried: item.tried, copy, zero, sum: 0 });
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    } else {
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        for t in todo {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    work
}

/// Copies bound again mid-frame while their memory may have changed since
/// their upload, since the last [`take_stale_binds`].
static STALE_BINDS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_stale_binds() -> u64 {
    STALE_BINDS.swap(0, Ordering::Relaxed)
}

/// Uploads what changed of the CPU-fed textures mid-frame `sync_heaps` bound
/// and queued ([`add_slot`]), returning prepared commands/pins for validation
/// under `BUILDING.read()` in `queue::upload_viewed`.
pub(crate) fn refresh_untried_prepared(frame: u64) -> PreparedUploads {
    let todo = drain_untried();
    if todo.is_empty() {
        return PreparedUploads::empty();
    }
    let filtered: Vec<Arc<MetalTexture>> = todo.into_iter().filter(|t| !t.gpu_written.load(Ordering::Relaxed)).collect();
    let stale = filtered
        .iter()
        .filter(|t| t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire))
        .count();
    STALE_BINDS.fetch_add(stale as u64, Ordering::Relaxed);
    if filtered.is_empty() {
        return PreparedUploads::empty();
    }
    let work = take_dirty_batch(frame, filtered, false, false);
    if work.is_empty() {
        return PreparedUploads::empty();
    }
    let (unmap_epoch, _) = super::memory::epochs();
    if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 12));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>, Vec<Arc<MetalTexture>>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                let mut zc_textures = Vec::new();
                crate::watch::with_metal_physical_guard(|phys_map| {
                    let ranges: Vec<(usize, usize)> = slice
                        .iter()
                        .map(|dw| {
                            let (s, l) = dw.tex.tracked_span();
                            if dw.tex.layout.as_ref().is_some_and(|lay| {
                                crate::watch::in_metal_physical_map(phys_map, dw.tex.memory, lay.size as usize)
                            }) {
                                (s, s + l)
                            } else {
                                (0, 0)
                            }
                        })
                        .collect();
                    let all_wraps = super::memory::wrapped_spans_batch(&ranges);
                    for (dw, wraps) in slice.into_iter().zip(all_wraps) {
                        let before = cmds.len();
                        dw.tex.detile_dirty_with_map(dw, &mut cmds, &mut batch, Some(phys_map), Some(&wraps));
                        if cmds[before..].iter().any(UploadCmd::is_zero_copy) {
                            zc_textures.push(dw.tex.clone());
                        }
                    }
                });
                (cmds, batch.finish(), zc_textures)
            })
            .collect();
        let mut all_cmds = Vec::new();
        let mut stagings = Vec::new();
        let mut all_zc = Vec::new();
        for (cmds, staging, zc) in results {
            all_cmds.extend(cmds);
            if let Some(s) = staging {
                stagings.push(s);
            }
            all_zc.extend(zc);
        }
        PreparedUploads { unmap_epoch, cmds: all_cmds, staging: stagings, zc_textures: all_zc }
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        let mut zc_textures = Vec::new();
        for dw in &work {
            let before = cmds.len();
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
            if cmds[before..].iter().any(UploadCmd::is_zero_copy) {
                zc_textures.push(dw.tex.clone());
            }
        }
        PreparedUploads {
            unmap_epoch,
            cmds,
            staging: batch.finish().into_iter().collect(),
            zc_textures,
        }
    }
}

#[cfg(test)]
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    refresh_untried_prepared(frame).emit_all(stream)
}

pub(crate) fn refresh_viewed_prepared(frame: u64) -> PreparedUploads {
    let timed = super::queue::stats_timing_on();
    // Drain newly-bound / mip-upgraded textures directly into `out` so fast
    // read-only `VIEWED` scans never miss an `UNTRIED` / `needs_mip_upload` update.
    let mut initial_untried = drain_untried();
    let new_viewed = drain_new_viewed();
    let t_scan = timed.then(std::time::Instant::now);
    let sweep_dead = frame.is_multiple_of(8);
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if sweep_dead {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if !new_viewed.is_empty() {
            viewed.extend(new_viewed.into_iter().map(|tex| ViewedEntry { tex, bit: AtomicU32::new(u32::MAX) }));
        }
        if viewed.is_empty() && initial_untried.is_empty() {
            return PreparedUploads::empty();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        // Keep trackers attached briefly after `live_slots` hits 0 so textures
        // cycling in and out of the descriptor heap across adjacent frames do
        // not thrash `VirtualProtect` syscalls and `VIEWED.write` locks.
        // Remove all dead/evicted entries from `VIEWED` immediately so evicted
        // `Arc<MetalTexture>` handles return to `tex_heaps` right away; pace
        // only the `Tracked::drop_many` guard teardown via `PENDING_DETACH`.
        let detach_age: u64 = if under_memory_pressure() { 4 } else { 30 };
        let mut i = 0usize;
        while i < viewed.len() {
            let gpu_w = viewed[i].tex.gpu_written.load(Ordering::Relaxed);
            let evicted = viewed[i].tex.evicted.load(Ordering::Relaxed);
            let live = viewed[i].tex.live_slots.load(Ordering::Relaxed);
            let dead = gpu_w
                || evicted
                || (live == 0
                    && frame.saturating_sub(viewed[i].tex.last_used.load(Ordering::Relaxed)) >= detach_age);
            if dead {
                let entry = viewed.swap_remove(i);
                let t = entry.tex;
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if !evicted && t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(ViewedEntry { tex: t, bit: AtomicU32::new(u32::MAX) });
                    }
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            if live == 0 {
                i += 1;
                continue;
            }
            let e = &viewed[i];
            let t = &e.tex;
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX && e.bit.load(Ordering::Relaxed) != bit {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, detach)
    } else {
        if !new_viewed.is_empty() {
            let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
            viewed.extend(new_viewed.into_iter().map(|tex| ViewedEntry { tex, bit: AtomicU32::new(u32::MAX) }));
        }
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return PreparedUploads::empty();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut untracked_indices = Vec::new();
        for (i, e) in viewed.iter().enumerate() {
            let b = e.bit.load(Ordering::Relaxed);
            if b != u32::MAX {
                if crate::watch::clean_bit(Some(b)) {
                    continue;
                }
                let t = &e.tex;
                if t.live_slots.load(Ordering::Relaxed) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    out.push(t.clone());
                }
                continue;
            }
            let t = &e.tex;
            if t.live_slots.load(Ordering::Relaxed) == 0 || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, Vec::new())
    };
    if let Some(t0) = t_scan {
        UP_SCAN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // Extract write-watch trackers from dead textures (dropping their
    // `Arc<MetalTexture>` immediately so `MTLHeap` memory is reclaimed) and
    // drain at most `MAX_DETACH_PER_FRAME` trackers per frame so `GUARDS` is
    // never held long enough to stall write-faulting title threads.
    if !to_detach.is_empty() {
        let extracted: Vec<crate::watch::Tracked> = to_detach.iter().filter_map(|t| t.take_tracked()).collect();
        drop(to_detach);
        if !extracted.is_empty() {
            enqueue_pending_detach(extracted);
        }
    }
    const MAX_DETACH_PER_FRAME: usize = 32;
    let trackers = drain_pending_detach(MAX_DETACH_PER_FRAME);
    if !trackers.is_empty() {
        if timed {
            UP_DETACH_N.fetch_add(trackers.len() as u64, Ordering::Relaxed);
        }
        let t_det = timed.then(std::time::Instant::now);
        crate::watch::Tracked::drop_many(trackers);
        if let Some(t0) = t_det {
            UP_DETACH_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    for t in &todo {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    let work = take_dirty_batch(frame, todo, timed, true);
    if timed && !work.is_empty() {
        UP_WORK_N.fetch_add(work.len() as u64, Ordering::Relaxed);
    }
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` or `BUILDING` locks held.
    let t_detile = timed.then(std::time::Instant::now);
    let out = if work.is_empty() {
        PreparedUploads::empty()
    } else if work.len() >= 2 {
        let (unmap_epoch, _) = super::memory::epochs();
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 12));
        // LPT greedy bin-packing by estimated dirty bytes so large new streams
        // and multi-page updates balance evenly across workers (instead of
        // letting large false-dirty textures skew bucket loads).
        let mut order: Vec<(usize, u64)> = work
            .iter()
            .enumerate()
            .map(|(i, dw)| {
                let w = if dw.tried && dw.tracked {
                    dw.copy
                        .iter()
                        .map(|&(a, b)| b.saturating_sub(a) as u64)
                        .sum::<u64>()
                        .max(4096)
                } else {
                    dw.tex.est_bytes.max(4096)
                };
                (i, w)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>, Vec<Arc<MetalTexture>>, u64)> = buckets
            .into_par_iter()
            .zip(loads.into_par_iter())
            .map(|(slice, est_load)| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::with_hint(est_load);
                let mut zc_textures = Vec::new();
                let mut false_dirty = 0u64;
                crate::watch::with_metal_physical_guard(|phys_map| {
                    let ranges: Vec<(usize, usize)> = slice
                        .iter()
                        .map(|dw| {
                            let (s, l) = dw.tex.tracked_span();
                            if dw.tex.layout.as_ref().is_some_and(|lay| {
                                crate::watch::in_metal_physical_map(phys_map, dw.tex.memory, lay.size as usize)
                            }) {
                                (s, s + l)
                            } else {
                                (0, 0)
                            }
                        })
                        .collect();
                    let all_wraps = super::memory::wrapped_spans_batch(&ranges);
                    for (dw, wraps) in slice.into_iter().zip(all_wraps) {
                        let before = cmds.len();
                        dw.tex.detile_dirty_with_map(dw, &mut cmds, &mut batch, Some(phys_map), Some(&wraps));
                        if cmds.len() == before {
                            false_dirty += 1;
                        } else if cmds[before..].iter().any(UploadCmd::is_zero_copy) {
                            zc_textures.push(dw.tex.clone());
                        }
                    }
                });
                (cmds, batch.finish(), zc_textures, false_dirty)
            })
            .collect();
        let mut all_cmds = Vec::new();
        let mut stagings = Vec::new();
        let mut all_zc = Vec::new();
        for (cmds, staging, zc, false_dirty) in results {
            if timed {
                UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
                UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
                let b: u64 = cmds.iter().map(UploadCmd::bytes).sum();
                UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
            }
            all_cmds.extend(cmds);
            if let Some(s) = staging {
                stagings.push(s);
            }
            all_zc.extend(zc);
        }
        PreparedUploads { unmap_epoch, cmds: all_cmds, staging: stagings, zc_textures: all_zc }
    } else {
        let (unmap_epoch, _) = super::memory::epochs();
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        let mut zc_textures = Vec::new();
        let mut false_dirty = 0u64;
        for dw in &work {
            let before = cmds.len();
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
            if cmds.len() == before {
                false_dirty += 1;
            } else if cmds[before..].iter().any(UploadCmd::is_zero_copy) {
                zc_textures.push(dw.tex.clone());
            }
        }
        if timed {
            UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
            UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
            let b: u64 = cmds.iter().map(UploadCmd::bytes).sum();
            UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
        }
        PreparedUploads {
            unmap_epoch,
            cmds,
            staging: batch.finish().into_iter().collect(),
            zc_textures,
        }
    };
    if let Some(t0) = t_detile {
        UP_DETILE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    out
}

#[cfg(test)]
pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    refresh_viewed_prepared(frame).emit_all(stream)
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39 | 40 | 41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc, 0)
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    texture_for_srv(resource, dxgi, 0)
}

/// Like [`texture_as`], with the SRV's `MostDetailedMip` (`min_mip`) so a
/// newly allocated CPU-fed texture can omit mips finer than `min_mip` until a
/// finer view is requested.
pub(crate) fn texture_for_srv(resource: This, dxgi: u32, min_mip: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi != 0 && wanted != mtl::INVALID {
        let base_raw = pixel(&desc);
        let base_fmt = if base_raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1 {
            mtl::R32_UINT
        } else {
            base_raw
        };
        if !format::view_compatible(base_fmt, wanted) {
            desc.format = dxgi;
            return texture_of(memory as usize, &desc, min_mip);
        }
    }
    texture_of(memory as usize, &desc, min_mip)
}

/// Whether leading unmapped top mips are trimmed on streamed CPU-fed textures
/// (`MACBOX_METAL_TRIM_MIPS=0` disables).
fn trim_mips_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_METAL_TRIM_MIPS").ok().as_deref() != Some("0");
        if on {
            tracing::info!("MACBOX_METAL_TRIM_MIPS=1: trimming unmapped leading top mips on streamed Metal textures");
        }
        on
    })
}

/// Returns the first mip level that has any wrapped (mapped) bytes in title
/// memory across all array slices, or `0` if trimming does not apply (single
/// mip, or all mips currently unwrapped).
fn first_wrapped_mip_with<F>(spans: &[(usize, usize)], slices: u32, mips: u32, mut is_unwrapped: F) -> u32
where
    F: FnMut(usize, usize) -> bool,
{
    if mips <= 1 || spans.len() < (slices as usize).saturating_mul(mips as usize) {
        return 0;
    }
    for mip in 0..mips {
        let all_unwrapped = (0..slices).all(|slice| {
            let (a, b) = spans[slice as usize * mips as usize + mip as usize];
            a < b && is_unwrapped(a, b)
        });
        if !all_unwrapped {
            return mip;
        }
    }
    0
}

fn first_wrapped_mip(memory: usize, spans: &[(usize, usize)], slices: u32, mips: u32) -> u32 {
    first_wrapped_mip_with(spans, slices, mips, |a, b| super::memory::range_unwrapped(memory + a, memory + b))
}

/// Optional max dimension cap for streamed CPU-fed compressed mipmapped textures
/// (`MACBOX_METAL_MAX_TEX_DIM=<px>`, `0` disables). Defaults to `512` on hosts
/// with GPU working set `<= 20 GiB` (16–24 GiB Macs) so streamed texture heaps
/// stay comfortably inside wired RAM without triggering macOS VM compression
/// or `VirtualProtect` stalls.
fn max_tex_dim() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = match std::env::var("MACBOX_METAL_MAX_TEX_DIM").ok() {
            Some(v) if !v.is_empty() => v.parse::<u64>().unwrap_or(0),
            _ => {
                let ws = super::working_set();
                if ws > 0 && ws <= (14 << 30) {
                    256
                } else if ws > 0 && ws <= (20 << 30) {
                    512
                } else {
                    0
                }
            }
        };
        if cap > 0 {
            tracing::info!(max_dim = cap, "MACBOX_METAL_MAX_TEX_DIM: capping streamed compressed mipmapped textures");
        }
        cap
    })
}

fn cap_mip_for_dims(width: u64, height: u64, mips: u32, compressed: bool) -> u32 {
    let cap = max_tex_dim();
    // Leave low-mip UI / loading-screen art (mips <= 4) crisp while capping
    // full mipmapped streamed world textures.
    if cap == 0 || !compressed || mips <= 4 {
        return 0;
    }
    let mut mip = 0u32;
    let mut w = width;
    let mut h = height.max(1);
    while mip + 1 < mips && (w > cap || h > cap) {
        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
        mip += 1;
    }
    mip
}

fn needs_mip_promotion(t: &MetalTexture, req_min_mip: u32) -> bool {
    if t.base_mip == 0 {
        return false;
    }
    let cap_mip = cap_mip_for_dims(u64::from(t.width), u64::from(t.height), t.mips, format::compressed(t.format));
    if req_min_mip < t.srv_base_mip && req_min_mip.max(cap_mip) < t.base_mip {
        return true;
    }
    let ep = super::memory::wrap_epoch();
    if t.wrap_epoch.load(Ordering::Relaxed) == ep {
        return false;
    }
    let slices = if t.kind == kind::THREE { 1 } else { t.depth_or_layers.max(1) };
    let wrapped_first = first_wrapped_mip(t.memory, &t.spans, slices, t.mips);
    let wanted_base = wrapped_first.max(t.srv_base_mip).max(cap_mip).min(t.mips.saturating_sub(1));
    if wanted_base < t.base_mip {
        return true;
    }
    t.wrap_epoch.store(ep, Ordering::Relaxed);
    false
}

fn texture_of(memory: usize, desc: &ResourceDesc, min_mip: u32) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    let shard = texture_shard(memory);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && needed & !t.usage == 0
            && !needs_mip_promotion(t, min_mip)
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::default);
    let mut more = 0;
    let mut eff_min_mip = min_mip;
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 && !needs_mip_promotion(t, min_mip) {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        more = t.usage;
        eff_min_mip = eff_min_mip.min(t.srv_base_mip);
    }
    let t = Arc::new(make(memory, desc, more, eff_min_mip)?);
    let inserted_new = map.insert(key, t.clone());
    // Targets count too, as in `evict_unused`'s recount and the evictions.
    TOTAL_TEX_BYTES.fetch_add(t.est_bytes, Ordering::Relaxed);
    if let Some(old) = inserted_new {
        TOTAL_TEX_BYTES
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(old.est_bytes))
            })
            .ok();
        old.evicted.store(true, Ordering::Release);
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // All texture heap slots (including targets) are pinned per slot in
        // `MetalHeap::slot_locks`, so remade textures drop safely once no slot
        // or in-flight command buffer holds them.
    } else {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::default).entry(memory).or_default().push(key);
    }
    Some(t)
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Returns `MTLTextureUsageShaderAtomic` (`0x20`) when `usage` includes shader
/// writes (`0x2`), `samples == 1`, and the texture's native (pre-aliasing)
/// Metal pixel format supports texture atomics (`R32Uint`/`R32Sint`, plus
/// `RG32Uint`/`RG32Sint` which the bridge guards by Apple 9+).
///
/// Explicitly inspects `raw_format` rather than the `RGB9E5_FLOAT -> R32_UINT`
/// backing format so `RGB9E5_FLOAT` textures (which require `RGB9E5Float`
/// pixel-format views) and `R32_TYPELESS` (`R32_FLOAT`) textures do not inherit
/// incompatible `ShaderAtomic` usage.
fn atomic_usage(raw_format: u64, samples: u32, usage: u64) -> u64 {
    if (usage & 2) != 0
        && samples == 1
        && matches!(raw_format, mtl::R32_UINT | mtl::R32_SINT | mtl::RG32_UINT | mtl::RG32_SINT)
    {
        0x20
    } else {
        0
    }
}

/// `MACBOX_METAL_RT_COMPRESS` (default OFF; `=1` omits speculative
/// `MTLTextureUsageShaderWrite` on pure render targets).
pub(crate) fn rt_compress_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_RT_COMPRESS").is_some_and(|v| v == "1"))
}

/// `MACBOX_METAL_RT_NO_PFV` (default ON; `=0` disables and restores
/// `MTLTextureUsagePixelFormatView` on single-sample, single-mip, non-array,
/// non-typeless, non-sRGB-pair, non-stencil pure render/depth targets).
pub(crate) fn rt_no_pfv_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_RT_NO_PFV").is_none_or(|v| v != "0"))
}

#[inline]
fn is_typeless_or_swizzled_dxgi(dxgi: u32) -> bool {
    matches!(
        dxgi,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97 | 115 | 118
    )
}

fn needs_pixel_format_view(desc: &ResourceDesc, raw_format: u64, no_pfv: bool) -> bool {
    if !no_pfv {
        return true;
    }
    if desc.flags & (RENDER_TARGET | DEPTH_FLAG) == 0 || desc.flags & UNORDERED != 0 {
        return true;
    }
    if desc.dimension != TEXTURE_2D
        || desc.sample_count.max(1) != 1
        || desc.depth_or_array_size.max(1) != 1
        || crate::resource::mip_count(desc) != 1
    {
        return true;
    }
    if is_typeless_or_swizzled_dxgi(desc.format) {
        return true;
    }
    if format::has_stencil(raw_format)
        || matches!(
            raw_format,
            mtl::RGBA8_UNORM
                | mtl::RGBA8_UNORM_SRGB
                | mtl::BGRA8_UNORM
                | mtl::BGRA8_UNORM_SRGB
                | mtl::RGB9E5_FLOAT
                | mtl::ABGR4_UNORM
        )
    {
        return true;
    }
    false
}

/// `MTLTextureUsage` for a resource: shader read, optional pixel-format views,
/// render target for render targets and depth, shader write (and shader atomic
/// for single-sample 32/64-bit integer formats) for unordered access.
fn usage_for_with(desc: &ResourceDesc, no_pfv: bool) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    let base = 1
        | if needs_pixel_format_view(desc, raw, no_pfv) { 0x10 } else { 0 }
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 };
    base | atomic_usage(raw, desc.sample_count.max(1), base)
}

fn usage_for(desc: &ResourceDesc) -> u64 {
    usage_for_with(desc, rt_no_pfv_enabled())
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64, min_mip: u32) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    // With `MACBOX_METAL_RT_COMPRESS=1` (opt-in; default OFF), omit
    // speculative ShaderWrite on pure render targets (keeping it for UNORDERED
    // and RGB9E5) so Apple7-9 GPUs retain lossless TBDR render-target compression.
    let rt_compress = rt_compress_enabled();
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && ((!rt_compress && target) || desc.flags & UNORDERED != 0 || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !(2 | 0x20);
    } else {
        usage |= atomic_usage(raw_format, samples, usage);
    }
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let wrap_epoch = super::memory::wrap_epoch();
    let (base_mip, srv_base_mip) = if !target
        && trim_mips_on()
        && mips > 1
        && (kind == kind::TWO || kind == kind::TWO_ARRAY)
        && !spans.is_empty()
    {
        let wrapped_first = first_wrapped_mip(memory, &spans, slices, mips);
        let srv_clamped = min_mip.min(mips.saturating_sub(1));
        let cap_mip = cap_mip_for_dims(desc.width, u64::from(desc.height.max(1)), mips, format::compressed(format));
        (wrapped_first.max(srv_clamped).max(cap_mip).min(mips.saturating_sub(1)), srv_clamped)
    } else {
        (0, 0)
    };
    let full_est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    let est_bytes = if base_mip > 0 {
        (full_est_bytes >> (base_mip * 2).min(30)).max(4096)
    } else {
        full_est_bytes
    };
    let alloc_width = (desc.width >> base_mip).max(1);
    let alloc_height = (u64::from(desc.height.max(1)) >> base_mip).max(1);
    let alloc_levels = u64::from(mips.saturating_sub(base_mip).max(1));
    let made = m.texture(TextureArgs {
        kind,
        format,
        width: alloc_width,
        height: alloc_height,
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: alloc_levels,
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        ..Default::default()
    })?;
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        base_mip,
        srv_base_mip,
        wrap_epoch: AtomicU64::new(wrap_epoch),
        samples,
        target,
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        queued_untried: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        title_bytes: if target {
            crate::resource::title_bytes(desc).unwrap_or(full_est_bytes)
        } else {
            0
        },
        views: RwLock::new(HashMap::default()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        evicted: AtomicBool::new(false),
    })
}

impl MetalTexture {
    #[inline]
    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn touch(&self, frame: u64) {
        if self.last_used.load(Ordering::Relaxed) != frame {
            self.last_used.store(frame, Ordering::Relaxed);
        }
    }

    /// Never LRU-evicted: GPU-produced contents exist only in the Metal texture,
    /// so a remake would re-upload stale title memory (black frames).
    fn pinned(&self) -> bool {
        self.target || self.gpu_written.load(Ordering::Relaxed)
    }
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    t.touch(crate::frame::current());
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    t.touch(crate::frame::current());
}

/// Standard pooled staging chunk size (2 MiB) and maximum chunks retained
/// in the free pool across parallel detile workers. Chunks are suballocated
/// from Metal's shared `buf_heaps` (`make_buffer`), avoiding per-upload
/// `VirtualAlloc` / `newBufferWithBytesNoCopy` / residency-set churn.
const CHUNK_BYTES: usize = 2 << 20;
const MAX_POOLED_CHUNKS: usize = 16;
const MAX_POOLED_CHUNKS_BIG: usize = 32;
const MAX_POOLED_CHUNKS_TIGHT: usize = 8;
const STAGING_WORKING_SET_THRESHOLD: u64 = 16 << 30;
/// Large pooled staging chunk size (16 MiB) for oversized texture uploads
/// (`2 MiB < bytes <= 16 MiB`) and large parallel detile buckets on non-tight
/// hosts so streaming bursts reuse pre-faulted, already-resident Metal buffers
/// instead of allocating and releasing fresh buffers/heaps per upload.
const LARGE_CHUNK_BYTES: usize = 16 << 20;
const MAX_POOLED_LARGE: usize = 4;
const MAX_POOLED_LARGE_BIG: usize = 24;
/// [`stage`]'s chunks: late entries take a few KiB a submission, and a
/// large chunk each emptied the pool into new shared heaps.
const SMALL_CHUNK_BYTES: usize = 64 << 10;
const MAX_POOLED_SMALL: usize = 64;

fn tight_staging_pools() -> bool {
    static TIGHT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TIGHT.get_or_init(|| crate::switch::on("MACBOX_TIGHT_HEAPS"))
}

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_LARGE: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_SMALL: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

/// Keep the explicit tight cap and back off to the normal cap under pressure.
fn standard_staging_cap(working_set: u64, tight: bool, pressured: bool) -> usize {
    if tight {
        MAX_POOLED_CHUNKS_TIGHT
    } else if working_set > STAGING_WORKING_SET_THRESHOLD && !pressured {
        MAX_POOLED_CHUNKS_BIG
    } else {
        MAX_POOLED_CHUNKS
    }
}

/// The free pool chunks of `len` bytes return to, and its size limit.
fn pool(len: usize) -> Option<(&'static Mutex<Vec<RawChunk>>, usize)> {
    let tight = tight_staging_pools();
    let ws = super::working_set();
    match len {
        CHUNK_BYTES => {
            let pressured = !tight && ws > STAGING_WORKING_SET_THRESHOLD && under_memory_pressure();
            Some((&FREE_CHUNKS, standard_staging_cap(ws, tight, pressured)))
        }
        LARGE_CHUNK_BYTES if !tight => {
            let big_host = ws >= (24u64 << 30) && !under_memory_pressure();
            let cap = if big_host { MAX_POOLED_LARGE_BIG } else { MAX_POOLED_LARGE };
            Some((&FREE_LARGE, cap))
        }
        SMALL_CHUNK_BYTES => Some((&FREE_SMALL, MAX_POOLED_SMALL)),
        _ => None,
    }
}

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        let size = if min_bytes <= CHUNK_BYTES {
            CHUNK_BYTES
        } else if min_bytes <= LARGE_CHUNK_BYTES && !tight_staging_pools() {
            LARGE_CHUNK_BYTES
        } else {
            min_bytes.next_multiple_of(1 << 16)
        };
        Self::sized(size)
    }

    fn sized(size: usize) -> Option<Self> {
        if let Some((free, _)) = pool(size)
            && let Some(raw) = free.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            return Some(Self { raw: Some(raw) });
        }
        let m = super::metal()?;
        if let Some(b) = m.new_buffer_unzeroed(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if let Some((free, max)) = pool(raw.len) {
            let mut pool = free.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < max {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
    prefer_large: bool,
    pins: Vec<super::memory::Pins>,
}

impl StagingBatch {
    /// Uses `16 MiB` pooled chunks for large parallel detile buckets (`>= 4 MiB`)
    /// on non-tight hosts, cutting Metal buffer allocations and `buf_heap_lock`
    /// contention by 8x during heavy texture streaming bursts.
    fn with_hint(est_bytes: u64) -> Self {
        Self {
            done: Vec::new(),
            current: None,
            prefer_large: !tight_staging_pools() && est_bytes >= (4 << 20),
            pins: Vec::new(),
        }
    }

    fn pin(&mut self, pins: super::memory::Pins) {
        if !pins.is_empty() {
            self.pins.push(pins);
        }
    }

    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let min_chunk = if self.prefer_large && aligned <= LARGE_CHUNK_BYTES {
                LARGE_CHUNK_BYTES
            } else {
                aligned
            };
            let chunk = StagingChunk::acquire(min_chunk)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take() {
            if used > 0 {
                self.done.push(chunk);
            }
        }
        (!self.done.is_empty() || !self.pins.is_empty()).then_some(Staging {
            _chunks: self.done,
            _late: None,
            _pins: self.pins,
        })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
    _late: Option<crate::descriptor::metal::Published>,
    _pins: Vec<super::memory::Pins>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// `bytes` of staging memory for the GPU to read from.
pub(crate) fn stage(bytes: usize) -> Option<(Handle, *mut u8, Staging)> {
    let chunk = StagingChunk::sized(bytes.max(1).next_multiple_of(SMALL_CHUNK_BYTES))?;
    let raw = chunk.raw();
    Some((raw.handle, raw.at, Staging { _chunks: vec![chunk], _late: None, _pins: Vec::new() }))
}

impl Staging {
    /// Keeps `late` until the GPU ran what reads this memory.
    pub(crate) fn keep(&mut self, late: crate::descriptor::metal::Published) {
        self._late = Some(late);
    }
}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// L1-hot single-page scratch for re-upload dirty page hashing so false-dirty
    /// textures never allocate or grow `TILED`.
    static PAGE_SCRATCH: RefCell<Vec<u8>> = RefCell::new(vec![0u8; crate::watch::PAGE]);
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &gdk_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use gdk_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

const HASH_PRIME: u64 = 0x0100_0000_01b3;

/// Four independent lanes let the CPU hash a 32-byte block in parallel.
struct ContentHash {
    lanes: [u64; 4],
    nonzero: u64,
}

impl ContentHash {
    fn new() -> Self {
        Self {
            lanes: [0xcbf2_9ce4_8422_2325, 0xaf63_dc4c_8601_ec8c, 0x9e37_79b9_7f4a_7c15, 0x517c_c1b7_2722_0a95],
            nonzero: 0,
        }
    }

    #[inline(always)]
    fn block(&mut self, words: [u64; 4]) {
        let [w0, w1, w2, w3] = words;
        self.nonzero |= w0 | w1 | w2 | w3;
        self.lanes[0] = (self.lanes[0] ^ w0).wrapping_mul(HASH_PRIME);
        self.lanes[1] = (self.lanes[1] ^ w1).wrapping_mul(HASH_PRIME);
        self.lanes[2] = (self.lanes[2] ^ w2).wrapping_mul(HASH_PRIME);
        self.lanes[3] = (self.lanes[3] ^ w3).wrapping_mul(HASH_PRIME);
    }

    /// Hash full blocks, returning the remaining 0–31 bytes.
    fn blocks<'a>(&mut self, bytes: &'a [u8]) -> &'a [u8] {
        let mut blocks = bytes.chunks_exact(32);
        for b in &mut blocks {
            self.block(hash_words(b));
        }
        blocks.remainder()
    }

    /// Finish after full 32-byte blocks, including the remaining 0–31 bytes.
    fn finish(self, remainder: &[u8]) -> u64 {
        let [h0, h1, h2, h3] = self.lanes;
        let mut h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(HASH_PRIME) ^ h2.rotate_left(31)).wrapping_mul(HASH_PRIME) ^ h3.rotate_left(47);
        let mut nz = self.nonzero;
        let mut tail = remainder.chunks_exact(8);
        for c in &mut tail {
            let w = u64::from_le_bytes(c.try_into().unwrap());
            nz |= w;
            h = (h ^ w).wrapping_mul(HASH_PRIME);
        }
        for &b in tail.remainder() {
            nz |= u64::from(b);
            h = (h ^ u64::from(b)).wrapping_mul(HASH_PRIME);
        }
        if nz == 0 { 1 } else { h | 4 }
    }
}

#[inline(always)]
fn hash_words(b: &[u8]) -> [u64; 4] {
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
        u64::from_le_bytes(b[16..24].try_into().unwrap()),
        u64::from_le_bytes(b[24..32].try_into().unwrap()),
    ]
}

/// Fast content hash: `1` if every byte is zero, else a value distinct from 0 and 1.
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut state = ContentHash::new();
    let tail = state.blocks(bytes);
    state.finish(tail)
}

/// Computes [`hash_bytes`] over `sub_bytes` and simultaneously hashes each
/// sorted, disjoint, 32-byte-aligned contained 64 KiB page slice `(pi, rel_lo, rel_hi)`
/// in a single linear memory pass (bit-for-bit identical to separate calls).
fn hash_sub_and_pages(sub_bytes: &[u8], rel_pages: &[(usize, usize, usize)], page_out: &mut Vec<(usize, u64)>) -> u64 {
    if rel_pages.is_empty() {
        return hash_bytes(sub_bytes);
    }
    let aligned = rel_pages.iter().all(|&(_, rlo, rhi)| (rlo & 31) == 0 && (rhi & 31) == 0 && rlo <= rhi && rhi <= sub_bytes.len());
    if !aligned {
        let h = hash_bytes(sub_bytes);
        if h == 1 {
            for &(pi, _, _) in rel_pages {
                page_out.push((pi, 1));
            }
        } else {
            for &(pi, rlo, rhi) in rel_pages {
                page_out.push((pi, hash_bytes(&sub_bytes[rlo..rhi])));
            }
        }
        return h;
    }
    let mut state = ContentHash::new();
    let mut pos = 0usize;
    for &(pi, rlo, rhi) in rel_pages {
        state.blocks(&sub_bytes[pos..rlo]);
        let mut page = ContentHash::new();
        for b in sub_bytes[rlo..rhi].chunks_exact(32) {
            let words = hash_words(b);
            state.block(words);
            page.block(words);
        }
        page_out.push((pi, page.finish(&[])));
        pos = rhi;
    }
    let tail = state.blocks(&sub_bytes[pos..]);
    state.finish(tail)
}

static VERIFY_FAST: AtomicBool = AtomicBool::new(false);
static ZERO_PAGE_HITS: AtomicU64 = AtomicU64::new(0);
static CLEAN_PLAN_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Select the mode for the next frame and return the mode just completed.
/// Alternating 30-second A/B/B/A blocks compare one continuous camera view.
pub(crate) fn advance_verify_mode(now: std::time::Instant) -> bool {
    static MODE: OnceLock<(u8, std::time::Instant)> = OnceLock::new();
    let &(mode, start) = MODE.get_or_init(|| {
        let mode = match std::env::var("MACBOX_METAL_CLEAN_VERIFY").as_deref() {
            Ok("1") => 1,
            Ok("alternate") => 2,
            _ => 0,
        };
        (mode, now)
    });
    if mode == 0 {
        return false;
    }
    let next = mode == 1 || matches!(now.duration_since(start).as_secs() / 30 % 4, 1 | 2);
    VERIFY_FAST.swap(next, Ordering::Relaxed)
}

pub(crate) fn take_verify_hits() -> (u64, u64) {
    (ZERO_PAGE_HITS.swap(0, Ordering::Relaxed), CLEAN_PLAN_SKIPS.swap(0, Ordering::Relaxed))
}

#[inline]
fn verify_page_hash(bytes: &[u8], previous: u64, fast: bool, hits: &mut u64) -> u64 {
    static ZERO: [u8; crate::watch::PAGE] = [0; crate::watch::PAGE];
    if fast && previous == 1 && ZERO.get(..bytes.len()) == Some(bytes) {
        *hits += 1;
        return 1;
    }
    hash_bytes(bytes)
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

/// Copies `len` bytes from title memory `src` into `dst`. When `direct_res` is
/// true, the caller holds `watch::with_metal_physical_read` confirming
/// `[src, src + len)` lies wholly inside a live committed Metal physical
/// reservation (readable without `ReadProcessMemory` syscalls).
#[inline]
fn copy_title_bytes(dst: *mut u8, src: *const u8, len: usize, direct_res: bool) {
    if len == 0 {
        return;
    }
    if direct_res {
        // SAFETY: caller holds `METAL_PHYSICAL_RESERVATIONS.read()` over a
        // committed direct-mapped Metal physical reservation covering `[src, src + len)`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        crate::host::copy_mapped(dst, src, len, false);
    }
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>, direct_res: bool) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        copy_title_bytes(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, direct_res);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            copy_title_bytes(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, direct_res);
            cursor = end;
        }
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture); 1 for memory not all there. Only for memory the
/// write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        if !crate::host::read_into(at as *const u8, slice) {
            return 1;
        }
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        for offset in (0..len.saturating_sub(8)).step_by(256) {
            let word = u64::from_le_bytes(slice[offset..offset + 8].try_into().unwrap());
            sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
        sum | 1
    })
}

impl MetalTexture {
    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        let phys_mips = self.mips.saturating_sub(self.base_mip).max(1);
        let phys_level = level.saturating_sub(self.base_mip).min(phys_mips - 1);
        let end = level.saturating_add(levels).min(self.mips);
        let phys_end = end.saturating_sub(self.base_mip).max(phys_level + 1).min(phys_mips);
        let phys_levels = phys_end - phys_level;
        if format == self.format
            && kind == self.kind
            && phys_level == 0
            && phys_levels == phys_mips
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if (self.usage & 0x10) == 0 && (format != self.format || kind != self.kind || swizzle != 0) {
            static LOG_NO_PFV: AtomicU64 = AtomicU64::new(0);
            if LOG_NO_PFV.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    self_format = self.format,
                    view_format = format,
                    self_kind = self.kind,
                    view_kind = kind,
                    swizzle,
                    "metal: refusing cross-format/type/swizzle view on texture without PixelFormatView (MACBOX_METAL_RT_NO_PFV=1)"
                );
            }
            return None;
        }
        let phys_key = (format, kind, phys_level, phys_levels, slice, slices, swizzle);
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&phys_key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&phys_key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(phys_level),
            levels: u64::from(phys_levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(phys_key, v);
        Some(v)
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                let mut reused = 0usize;
                for &fmt in formats {
                    let pooled = DEPTH_TWIN_POOL.lock().ok().and_then(|mut pool| {
                        let pos = pool.iter().position(|p| {
                            p.kind == self.kind
                                && p.format == fmt
                                && p.width == self.width
                                && p.height == self.height
                                && p.depth_or_layers == self.depth_or_layers
                                && p.mips == self.mips
                                && p.usage == (1 | 2 | 0x10)
                        })?;
                        Some(pool.swap_remove(pos))
                    });
                    if let Some(plane) = pooled {
                        reused += 1;
                        planes.push(plane);
                        continue;
                    }
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        base_mip: 0,
                        srv_base_mip: 0,
                        wrap_epoch: AtomicU64::new(0),
                        samples: 1,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        queued_untried: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        // No title memory of its own (`memory` is 0).
                        title_bytes: 0,
                        views: RwLock::new(HashMap::default()),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        evicted: AtomicBool::new(false),
                    }));
                }
                if reused < planes.len() {
                    tracing::info!(
                        console = self.console_format,
                        format = self.format,
                        w = self.width,
                        h = self.height,
                        layers = self.depth_or_layers,
                        mips = self.mips,
                        is_u16,
                        planes = planes.len(),
                        reused,
                        "metal: created writable depth twin"
                    );
                }
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Byte span `(start, len)` in title memory covering all mips present in
    /// `self.handle` (`base_mip..mips` across every slice). Trimmed leading
    /// mips (`0..base_mip`) cannot be uploaded into `self.handle` (a finer
    /// view or newly wrapped top mip remakes the texture), so leaving them
    /// outside `crate::watch` avoids guarding and false-faulting gigabytes of
    /// unresident top-mip memory.
    fn tracked_span(&self) -> (usize, usize) {
        let Some(layout) = self.layout.as_ref() else {
            return (self.memory, 0);
        };
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d {
            1
        } else {
            self.depth_or_layers
        };
        let mips = self.mips.min(layout.mips.len() as u32);
        tracked_span_for(self.memory, layout.size as usize, &self.spans, slices, mips, self.base_mip)
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let (track_start, track_len) = self.tracked_span();
        if track_len == 0 {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        }
        let end = track_start + track_len;
        let made = crate::watch::track(track_start, track_len, true)
            .filter(|t| t.untracked(track_start, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// Detaches and returns this texture's write-watch tracker (called outside
    /// `VIEWED` / descriptor locks so callers can batch drops via `Tracked::drop_many`).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None, None, true);
        for c in cmds {
            c.emit(stream);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        // Recorded into a deferred command list segment rather than immediate upload:
        // disable zero-copy title-wrap references (still uses staged GPU detiling).
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None, None, false);
        for c in cmds {
            c.emit(stream);
        }
        batch.finish()
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<(bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64)> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let (track_start, track_len) = self.tracked_span();
        if track_len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let Some(t) = g.as_ref() else { return None };
            if tried && !mip_needed && t.clean() {
                return None;
            }
            let (copy, zero) = t.take_split(track_start, track_start + track_len);
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            (copy, zero, 0)
        } else {
            let sum = sampled_sum(track_start, track_len);
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, None, None, true);
    }

    /// Re-uploads every viewed subresource strictly through staging buffers
    /// (`allow_zero_copy = false`) when a concurrent `unwrap` invalidated a
    /// zero-copy title-wrap pin between Phase 2 and `BUILDING.read()`.
    fn reupload_staged(&self, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        if self.uploading.swap(true, Ordering::Acquire) {
            return;
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.hashes.fill(0);
            st.page_hashes.clear();
        }
        let sum = self.sum.load(Ordering::Relaxed);
        self.detile_dirty_inner(false, false, &[], &[], sum, cmds, batch, None, None, false);
    }

    fn detile_dirty_with_map(
        &self,
        dw: &DirtyWork,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        phys_map: Option<&std::collections::BTreeMap<usize, usize>>,
        pre_wraps: Option<&[(usize, usize)]>,
    ) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, phys_map, pre_wraps, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        phys_map: Option<&std::collections::BTreeMap<usize, usize>>,
        pre_wraps: Option<&[(usize, usize)]>,
        allow_zero_copy: bool,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let (track_start, track_len) = self.tracked_span();
        let track_end = track_start + track_len;
        let first_page = track_start / page;
        let num_pages = track_end.div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(track_start) - memory, ((p + 1) * page).min(track_end) - memory)
        };
        let min_mip = {
            let v = self.min_viewed_mip.load(Ordering::Acquire);
            if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
        }
        .max(self.base_mip);
        let mut pre_dirty_pis: Vec<usize> = Vec::new();
        let mut need_unhashed = false;
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !tried && copy.is_empty() {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            if tried {
                // Clamp dirty-page hashing to the byte range of viewed mips (`min_mip..mips`)
                // before acquiring `with_metal_physical_read` / `WRAPS.read()` so writes
                // touching only unviewed fine mips return immediately with zero locks.
                let (mut viewed_lo, mut viewed_hi) = (usize::MAX, 0usize);
                for sub in 0..sub_count {
                    if (sub as u32 % mips) >= min_mip {
                        if st.hashes[sub] == 0 {
                            need_unhashed = true;
                        }
                        let (a, b) = span(sub);
                        if a < b {
                            viewed_lo = viewed_lo.min(a);
                            viewed_hi = viewed_hi.max(b);
                        }
                    }
                }
                if viewed_lo < viewed_hi {
                    let clamp_lo = memory + viewed_lo;
                    let clamp_hi = memory + viewed_hi;
                    for &(f, e) in copy.iter().chain(zero) {
                        let a = f.max(clamp_lo);
                        let b = e.min(clamp_hi);
                        if a >= b {
                            continue;
                        }
                        let lo = a / page;
                        let hi = b.div_ceil(page);
                        for p in lo..hi {
                            if p >= first_page && p - first_page < num_pages {
                                pre_dirty_pis.push(p - first_page);
                            }
                        }
                    }
                    pre_dirty_pis.sort_unstable();
                    pre_dirty_pis.dedup();
                }
                if pre_dirty_pis.is_empty() && !need_unhashed {
                    self.uploading.store(false, Ordering::Release);
                    return;
                }
            }
        }
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        let fast_verify = VERIFY_FAST.load(Ordering::Relaxed);
        let mut zero_hits = 0u64;
        let mut run_with_phys = |in_direct_res: bool| {
        // Use the bucket-batched wrap snapshot when available so parallel workers
        // do not bounce on `WRAPS.read()` per dirty texture.
        let owned_wraps: Vec<(usize, usize)>;
        let wrapped_spans: &[(usize, usize)] = if in_direct_res {
            if let Some(pre) = pre_wraps {
                pre
            } else {
                owned_wraps = super::memory::wrapped_spans_in(track_start, track_end);
                &owned_wraps
            }
        } else {
            &[]
        };
        let span_unwrapped = |lo: usize, hi: usize| -> bool {
            if !in_direct_res || lo >= hi {
                return false;
            }
            let idx = wrapped_spans.partition_point(|&(_, end)| end <= lo);
            !wrapped_spans.get(idx).is_some_and(|&(s, _)| s < hi)
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        if is_tracked {
            // On re-uploads, hash each touched 64 KiB page slice directly (for
            // direct reservations) or via L1-hot `PAGE_SCRATCH` first so
            // false-dirty and unchanged re-faults skip `TILED`, detiling and blits.
            let real_changed: Vec<(usize, usize)> = if tried && !pre_dirty_pis.is_empty() {
                if in_direct_res {
                    for &pi in &pre_dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p) || span_unwrapped(memory + off_lo, memory + off_hi) {
                            1
                        } else {
                            // SAFETY: `with_metal_physical_read` holds a shared lock over
                            // a live committed direct Metal physical reservation.
                            let slice = unsafe {
                                std::slice::from_raw_parts((memory + off_lo) as *const u8, off_hi - off_lo)
                            };
                            verify_page_hash(slice, st.page_hashes[pi], fast_verify, &mut zero_hits)
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                } else {
                    PAGE_SCRATCH.with(|pbuf| {
                        let mut scratch = pbuf.borrow_mut();
                        if scratch.len() < page {
                            scratch.resize(page, 0);
                        }
                        for &pi in &pre_dirty_pis {
                            let p = first_page + pi;
                            let (off_lo, off_hi) = page_range(pi);
                            if off_lo >= off_hi {
                                continue;
                            }
                            let new_hash = if st.unmapped.contains(&p) {
                                1
                            } else {
                                let n = off_hi - off_lo;
                                copy_title_bytes(
                                    scratch.as_mut_ptr(),
                                    (memory + off_lo) as *const u8,
                                    n,
                                    false,
                                );
                                verify_page_hash(&scratch[..n], st.page_hashes[pi], fast_verify, &mut zero_hits)
                            };
                            if st.page_hashes[pi] == new_hash {
                                continue;
                            }
                            changed_pages.push((pi, off_lo, off_hi, new_hash));
                        }
                    });
                }
                if fast_verify && changed_pages.is_empty() && !need_unhashed {
                    // Every viewed subresource already has its initial hash. A full
                    // page check found no change, so the upload plan would be empty.
                    CLEAN_PLAN_SKIPS.fetch_add(1, Ordering::Relaxed);
                    self.sum.store(sum, Ordering::Relaxed);
                    self.uploading.store(false, Ordering::Release);
                    return;
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                if mip < min_mip {
                    continue;
                }
                let (a, b) = span(sub);
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b)
                    || span_unwrapped(memory + a, memory + b);
                if !tried || st.hashes[sub] == 0 {
                    if unmapped_all {
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                if olo >= a && ohi <= b {
                                    st.page_hashes[p - first_page] = 1;
                                }
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            if sum == 1 && !crate::texture::committed(track_start as *const u8, track_len) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            for sub in 0..sub_count {
                if (sub as u32 % mips) >= self.base_mip {
                    plan.push((sub, None));
                }
            }
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            return;
        }
        // Coalesce needed tiled spans; when inside a direct Metal physical
        // reservation with no unmapped pages in those spans, read/detile
        // directly from title memory with zero `TILED` scratch copy.
        let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(plan.len());
        for &(sub, ref band) in &plan {
            let (a, b) = match band {
                Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                None => span(sub),
            };
            if a < b {
                raw_spans.push((a, b));
            }
        }
        raw_spans.sort_unstable();
        let mut merged_spans: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
        for (a, b) in raw_spans {
            match merged_spans.last_mut() {
                Some((_, end)) if a <= *end => *end = (*end).max(b),
                _ => merged_spans.push((a, b)),
            }
        }
        let use_direct = in_direct_res
            && (st.unmapped.is_empty()
                || merged_spans.iter().all(|&(a, b)| {
                    st.unmapped
                        .range((memory + a) / page..(memory + b).div_ceil(page))
                        .next()
                        .is_none()
                }));
        let tiled: &[u8] = if use_direct {
            // SAFETY: `with_metal_physical_read` holds a shared lock over a live
            // committed direct-mapped Metal physical reservation covering `[memory, memory + len)`.
            unsafe { std::slice::from_raw_parts(memory as *const u8, len) }
        } else {
            ensure_tiled(&mut tiled_vec);
            let dst = &mut tiled_vec[..len];
            for (a, b) in merged_spans {
                read_span(dst, memory, a, b, &st.unmapped, in_direct_res);
            }
            &tiled_vec[..len]
        };
        {
            let element = layout.desc.element_bytes;
            let compressed = format::compressed(self.format);
            let block_h = if compressed { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let use_gpu_detile = gpu_detile_enabled();
            let use_gpu_paged = use_gpu_detile && gpu_detile_paged_enabled();
            let timed_gdet = super::queue::stats_timing_on();
            let mut page_addrs: Vec<u64> = Vec::new();
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            let mut first_upload_page_hashes: Vec<(usize, usize, u64)> = Vec::new();
            let mut rel_pages: Vec<(usize, usize, usize)> = Vec::new();
            let mut sub_pages_out: Vec<(usize, u64)> = Vec::new();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        if use_gpu_detile
                            && let Some((mut args, sub_base, sub_len)) = build_gpu_detile_plan(
                                layout,
                                self.handle,
                                self.width,
                                self.height,
                                compressed,
                                self.base_mip,
                                mip,
                                slice,
                                Some(rows.clone()),
                            )
                        {
                            let start_va = (memory + sub_base) as u64;
                            let no_unmapped = st.unmapped.is_empty()
                                || st
                                    .unmapped
                                    .range((memory + sub_base) / page..(memory + sub_base + sub_len).div_ceil(page))
                                    .next()
                                    .is_none();
                            // Path A: single-wrap zero-copy GPU detile.
                            if allow_zero_copy && no_unmapped {
                                let (place, zc_pins) = super::memory::collecting(|| {
                                    super::memory::translate_single_wrap(start_va, sub_len as u64)
                                });
                                if let Some(pl) = place
                                    && (pl.offset & 15) == 0
                                {
                                    args.src_buf = pl.handle;
                                    args.src_offset = pl.offset;
                                    args.src_va = start_va;
                                    batch.pin(zc_pins);
                                    cmds.push(UploadCmd::Detile(args));
                                    if timed_gdet {
                                        UP_GDET_ZC_N.fetch_add(1, Ordering::Relaxed);
                                    }
                                    st.hashes[sub] = 2;
                                    uploaded_any = true;
                                    continue;
                                }
                                // Path A2: paged zero-copy multi-wrap GPU detile.
                                if use_gpu_paged {
                                    let (ok_pg, pg_pins) = super::memory::collecting(|| {
                                        super::memory::translate_paged_wraps(start_va, sub_len as u64, &mut page_addrs)
                                    });
                                    if ok_pg && !page_addrs.is_empty() {
                                        let pt_bytes = page_addrs.len() * std::mem::size_of::<u64>();
                                        if let Some((pt_h, pt_off, pt_ptr, _saved)) = batch.alloc(pt_bytes) {
                                            // SAFETY: `batch.alloc(pt_bytes)` returned a unique slice of at least `pt_bytes`.
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    page_addrs.as_ptr().cast::<u8>(),
                                                    pt_ptr,
                                                    pt_bytes,
                                                );
                                            }
                                            args.src_buf = pt_h;
                                            args.src_offset = pt_off;
                                            args.src_va = 0;
                                            args.paged = true;
                                            args.page_off = (start_va & 0xFFFF) as u16;
                                            batch.pin(pg_pins);
                                            cmds.push(UploadCmd::Detile(args));
                                            if timed_gdet {
                                                UP_GDET_PAGED_N.fetch_add(1, Ordering::Relaxed);
                                            }
                                            st.hashes[sub] = 2;
                                            uploaded_any = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                            // Path B: staged GPU detile (copies raw tiled slice, skips CPU detile).
                            if let Some((stg_h, stg_off, stg_ptr, _saved)) = batch.alloc(sub_len) {
                                // SAFETY: `batch.alloc(sub_len)` returned a unique slice of at least `sub_len`.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        tiled.as_ptr().add(sub_base),
                                        stg_ptr,
                                        sub_len,
                                    );
                                }
                                args.src_buf = stg_h;
                                args.src_offset = stg_off;
                                args.src_va = 0;
                                cmds.push(UploadCmd::Detile(args));
                                if timed_gdet {
                                    UP_GDET_STG_N.fetch_add(1, Ordering::Relaxed);
                                }
                                st.hashes[sub] = 2;
                                uploaded_any = true;
                                continue;
                            }
                        }
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd::Copy {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip: mip - self.base_mip,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                // When page hashing already confirmed a wholly-contained page inside
                // `[a, b)` changed on a tracked re-upload, skip re-hashing the whole subresource.
                let confirmed_by_page = tried
                    && is_tracked
                    && st.hashes[sub] != 0
                    && changed_pages.iter().any(|&(_, olo, ohi, _)| olo >= a && ohi <= b);
                let is_first_sub = is_tracked && first_upload_subs.contains(&sub);
                let hash = if confirmed_by_page {
                    2
                } else {
                    let h = if is_first_sub {
                        rel_pages.clear();
                        sub_pages_out.clear();
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let pi = p - first_page;
                                let (olo, ohi) = page_range(pi);
                                if olo >= a && ohi <= b {
                                    if st.unmapped.contains(&p) {
                                        sub_pages_out.push((pi, 1));
                                    } else {
                                        rel_pages.push((pi, olo - a, ohi - a));
                                    }
                                }
                            }
                        }
                        hash_sub_and_pages(&tiled[a..b], &rel_pages, &mut sub_pages_out)
                    } else {
                        hash_bytes(&tiled[a..b])
                    };
                    if tried && st.hashes[sub] != 2 && st.hashes[sub] == h {
                        continue;
                    }
                    if !tried && h == 1 {
                        // Fresh Metal private textures already contain zeros;
                        // commit all-zero page hashes now without re-hashing.
                        st.hashes[sub] = 1;
                        if is_first_sub {
                            for &(pi, ph) in &sub_pages_out {
                                st.page_hashes[pi] = ph;
                            }
                        }
                        continue;
                    }
                    if is_first_sub {
                        for &(pi, ph) in &sub_pages_out {
                            first_upload_page_hashes.push((sub, pi, ph));
                        }
                    }
                    h
                };
                if use_gpu_detile
                    && let Some((mut args, sub_base, sub_len)) = build_gpu_detile_plan(
                        layout,
                        self.handle,
                        self.width,
                        self.height,
                        compressed,
                        self.base_mip,
                        mip,
                        slice,
                        None,
                    )
                {
                    let start_va = (memory + sub_base) as u64;
                    let no_unmapped = st.unmapped.is_empty()
                        || st
                            .unmapped
                            .range((memory + sub_base) / page..(memory + sub_base + sub_len).div_ceil(page))
                            .next()
                            .is_none();
                    // Path A: single-wrap zero-copy GPU detile.
                    if allow_zero_copy && no_unmapped {
                        let (place, zc_pins) = super::memory::collecting(|| {
                            super::memory::translate_single_wrap(start_va, sub_len as u64)
                        });
                        if let Some(pl) = place
                            && (pl.offset & 15) == 0
                        {
                            args.src_buf = pl.handle;
                            args.src_offset = pl.offset;
                            args.src_va = start_va;
                            batch.pin(zc_pins);
                            cmds.push(UploadCmd::Detile(args));
                            if timed_gdet {
                                UP_GDET_ZC_N.fetch_add(1, Ordering::Relaxed);
                            }
                            st.hashes[sub] = hash;
                            uploaded_any = true;
                            continue;
                        }
                        // Path A2: paged zero-copy multi-wrap GPU detile.
                        if use_gpu_paged {
                            let (ok_pg, pg_pins) = super::memory::collecting(|| {
                                super::memory::translate_paged_wraps(start_va, sub_len as u64, &mut page_addrs)
                            });
                            if ok_pg && !page_addrs.is_empty() {
                                let pt_bytes = page_addrs.len() * std::mem::size_of::<u64>();
                                if let Some((pt_h, pt_off, pt_ptr, _saved)) = batch.alloc(pt_bytes) {
                                    // SAFETY: `batch.alloc(pt_bytes)` returned a unique slice of at least `pt_bytes`.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            page_addrs.as_ptr().cast::<u8>(),
                                            pt_ptr,
                                            pt_bytes,
                                        );
                                    }
                                    args.src_buf = pt_h;
                                    args.src_offset = pt_off;
                                    args.src_va = 0;
                                    args.paged = true;
                                    args.page_off = (start_va & 0xFFFF) as u16;
                                    batch.pin(pg_pins);
                                    cmds.push(UploadCmd::Detile(args));
                                    if timed_gdet {
                                        UP_GDET_PAGED_N.fetch_add(1, Ordering::Relaxed);
                                    }
                                    st.hashes[sub] = hash;
                                    uploaded_any = true;
                                    continue;
                                }
                            }
                        }
                    }
                    // Path B: staged GPU detile (copies raw tiled bytes, skips CPU detile).
                    if let Some((stg_h, stg_off, stg_ptr, _saved)) = batch.alloc(sub_len) {
                        // SAFETY: `batch.alloc(sub_len)` returned a unique slice of at least `sub_len`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                tiled.as_ptr().add(sub_base),
                                stg_ptr,
                                sub_len,
                            );
                        }
                        args.src_buf = stg_h;
                        args.src_offset = stg_off;
                        args.src_va = 0;
                        cmds.push(UploadCmd::Detile(args));
                        if timed_gdet {
                            UP_GDET_STG_N.fetch_add(1, Ordering::Relaxed);
                        }
                        st.hashes[sub] = hash;
                        uploaded_any = true;
                        continue;
                    }
                }
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Align parallel bands to 16 rows so every band hits microtile detiling.
                    let band_rows = (info.height.div_ceil(4) + 15) & !15;
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, mip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd::Copy {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip: mip - self.base_mip,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            if is_tracked {
                // Commit single-pass page hashes for newly uploaded full
                // subresources unless that subresource failed to detile/stage.
                for (sub, pi, ph) in first_upload_page_hashes {
                    if !failed_subs.contains(&sub) {
                        st.page_hashes[pi] = ph;
                    }
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        self.tried.store(true, Ordering::Relaxed);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
        };
        if let Some(map) = phys_map {
            run_with_phys(crate::watch::in_metal_physical_map(map, memory, len));
        } else {
            crate::watch::with_metal_physical_read(memory, len, run_with_phys);
        }
        if zero_hits > 0 {
            ZERO_PAGE_HITS.fetch_add(zero_hits, Ordering::Relaxed);
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
    }
}

/// Computes the contiguous title-memory byte span `(start, len)` covering all
/// subresources with `mip >= base_mip`, skipping trimmed leading top mips.
fn tracked_span_for(
    memory: usize,
    full_len: usize,
    spans: &[(usize, usize)],
    slices: u32,
    mips: u32,
    base_mip: u32,
) -> (usize, usize) {
    if full_len == 0 || mips == 0 || slices == 0 {
        return (memory, 0);
    }
    if base_mip == 0 || spans.is_empty() {
        return (memory, full_len);
    }
    let sub_count = slices.saturating_mul(mips) as usize;
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for sub in 0..sub_count {
        if (sub as u32 % mips) >= base_mip
            && let Some(&(a, b)) = spans.get(sub)
            && a < b
        {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    if lo < hi && hi <= full_len {
        (memory + lo, hi - lo)
    } else {
        (memory, full_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_staging_capacity_uses_strict_working_set_threshold() {
        let threshold = 16u64 << 30;
        assert_eq!(standard_staging_cap(threshold - 1, false, false), 16);
        assert_eq!(standard_staging_cap(threshold, false, false), 16);
        assert_eq!(standard_staging_cap(threshold + 1, false, false), 32);
        assert_eq!(standard_staging_cap(threshold + 1, false, false) * CHUNK_BYTES, 64 << 20);
        assert_eq!(standard_staging_cap(threshold + 1, true, false), 8);
        assert_eq!(standard_staging_cap(threshold + 1, false, true), 16);
    }

    #[test]
    fn tracked_span_skips_trimmed_leading_mips_and_covers_all_active_slices() {
        let base = 0x1000_0000usize;
        // Single-slice 4-mip texture: mip0=[0, 1M), mip1=[1M, 1.25M), mip2=[1.25M, 1.3125M), mip3=[1.3125M, 1.375M).
        let spans_1 = [
            (0usize, 1 << 20),
            (1 << 20, (1 << 20) + (256 << 10)),
            ((1 << 20) + (256 << 10), (1 << 20) + (320 << 10)),
            ((1 << 20) + (320 << 10), (1 << 20) + (384 << 10)),
        ];
        let full = (1 << 20) + (384 << 10);
        assert_eq!(tracked_span_for(base, full, &spans_1, 1, 4, 0), (base, full));
        assert_eq!(
            tracked_span_for(base, full, &spans_1, 1, 4, 1),
            (base + (1 << 20), 384 << 10)
        );
        assert_eq!(
            tracked_span_for(base, full, &spans_1, 1, 4, 2),
            (base + (1 << 20) + (256 << 10), 128 << 10)
        );
        // 2-slice array texture with interleaved slices: base_mip=1 skips slice 0 mip 0
        // and covers slice 0 mip 1..2 through slice 1 mip 1..2.
        let spans_2 = [
            (0usize, 512 << 10),
            (512 << 10, 640 << 10),
            (640 << 10, 704 << 10),
            (704 << 10, 1216 << 10),
            (1216 << 10, 1344 << 10),
            (1344 << 10, 1408 << 10),
        ];
        assert_eq!(
            tracked_span_for(base, 1408 << 10, &spans_2, 2, 3, 1),
            (base + (512 << 10), (1408 - 512) << 10)
        );
        // Empty / invalid fallback.
        assert_eq!(tracked_span_for(base, full, &[], 1, 4, 1), (base, full));
        assert_eq!(tracked_span_for(base, 0, &spans_1, 1, 4, 1), (base, 0));
    }

    #[test]
    fn clean_page_verification_preserves_the_full_hash() {
        let page = crate::watch::PAGE;
        for n in (0..=96).chain([4095, 4096, 4097, page - 1, page, page + 1]) {
            let mut data = vec![0u8; n];
            let mut hits = 0;
            assert_eq!(verify_page_hash(&data, 1, true, &mut hits), hash_bytes(&data));
            assert_eq!(hits, u64::from(n <= page));
            for i in [0, n / 2, n.saturating_sub(1)] {
                if i < n {
                    data[i] = 128;
                    let expected = hash_bytes(&data);
                    assert_ne!(expected, 1);
                    assert_eq!(verify_page_hash(&data, 1, true, &mut hits), expected);
                    assert_eq!(verify_page_hash(&data, expected, true, &mut hits), expected);
                    data[i] = 0;
                }
            }
            assert_eq!(hits, u64::from(n <= page));
        }
    }

    /// A target carries its title memory, by its console layout, from `make`
    /// to the eviction pass ([`TargetSeen::of`]); a texture the title feeds
    /// has none there.
    #[test]
    fn a_targets_title_bytes_reach_the_eviction_pass() {
        let name = "a_targets_title_bytes_reach_the_eviction_pass";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        const D16_UNORM: u32 = 55;
        const RGBA8_UNORM: u32 = 28;
        let desc_of = |format: u32, flags: u32| {
            let resource = crate::resource::test_texture(256, 256, format, 0);
            let (_, mut desc) = crate::resource::texture_memory(resource).expect("desc");
            desc.flags = flags;
            desc
        };
        // SAFETY: a fresh allocation of ours, as the runtime's pools are.
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                1 << 20,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!mem.is_null());
        let depth = desc_of(D16_UNORM, DEPTH_FLAG);
        let target = make(mem as usize, &depth, 0, 0).expect("a depth target");
        let bytes = crate::resource::title_bytes(&depth).expect("a layout");
        assert!(target.target);
        assert_eq!(target.title_bytes, bytes);
        assert!(
            bytes < target.est_bytes,
            "a 16-bit map: less than four bytes a texel"
        );
        let seen = TargetSeen::of(&target, 7, 2);
        assert_eq!(
            (seen.title_bytes, seen.est_bytes),
            (bytes, target.est_bytes)
        );
        assert_eq!(
            (seen.memory, seen.last_used, seen.live_slots),
            (mem as usize, 7, 2)
        );
        let fed = make(mem as usize, &desc_of(RGBA8_UNORM, 0), 0, 0).expect("a texture");
        assert!(!fed.target);
        assert_eq!(fed.title_bytes, 0);
    }

    /// `TOTAL_TEX_BYTES` counts every texture in `TEXTURES`, targets included
    /// (as `evict_unused` recounts it and `forget_at` subtracts it): making a
    /// render target adds its bytes, and forgetting it takes them back off.
    #[test]
    fn a_new_target_counts_toward_the_texture_bytes() {
        let name = "a_new_target_counts_toward_the_texture_bytes";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        }
        const D16_UNORM: u32 = 55;
        let resource = crate::resource::test_texture(256, 256, D16_UNORM, 0);
        let (_, mut depth) = crate::resource::texture_memory(resource).expect("desc");
        depth.flags = DEPTH_FLAG;
        // SAFETY: a fresh allocation of ours, as the runtime's pools are.
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                1 << 20,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!mem.is_null());
        let before = TOTAL_TEX_BYTES.load(Ordering::Relaxed);
        let target = texture_of(mem as usize, &depth, 0).expect("a depth target");
        assert!(target.target);
        let made = TOTAL_TEX_BYTES.load(Ordering::Relaxed);
        assert_eq!(
            made,
            before + target.est_bytes,
            "{name}: the target's bytes were not counted"
        );
        drop(target);
        forget_at(mem as u64);
        let after = TOTAL_TEX_BYTES.load(Ordering::Relaxed);
        assert_eq!(after, before, "{name}: the count drifted");
    }

    /// What `evict_unused` takes from the targets it saw: an unreferenced one
    /// when it is old and, sooner, one whose title memory holds a target used
    /// since. That memory is the target's own (`title_bytes`), not the
    /// estimate of its GPU memory, by which shadow maps placed back to back
    /// lie in each other.
    #[test]
    fn eviction_measures_a_target_by_its_title_memory() {
        let (frame, min_age, overwrite_age) = (1_000, 600, 240);
        // A 16-bit depth map: two bytes a texel in title memory, four by the estimate.
        let map = |memory: usize, last_used: u64, live_slots: usize| TargetSeen {
            last_used,
            memory,
            est_bytes: 768 * 768 * 4,
            live_slots,
            title_bytes: 768 * 768 * 2,
        };
        let a = 0x7100_0000usize;
        let step = (768 * 768 * 2usize).next_multiple_of(1 << 16);
        let candidates =
            |seen: &[TargetSeen]| target_candidates(seen, frame, min_age, overwrite_age);
        // Three back to back, the last one used since the others: sampled
        // through their slots or not, none is in another.
        for live_slots in [0, 3] {
            let maps = [
                map(a, 700, live_slots),
                map(a + step, 700, live_slots),
                map(a + 2 * step, 990, 0),
            ];
            assert!(candidates(&maps).is_empty(), "named by {live_slots}");
            // The one used since placed first: it does not reach the next either.
            let maps = [map(a, 990, 0), map(a + step, 700, live_slots)];
            assert!(
                candidates(&maps).is_empty(),
                "after the newer one, named by {live_slots}"
            );
        }
        // One placed over the first and used since: the first goes, at `overwrite_age`.
        let over = |last_used| {
            let newer = TargetSeen {
                title_bytes: 4096,
                ..map(a + 4096, 990, 0)
            };
            [map(a, last_used, 0), newer]
        };
        assert_eq!(candidates(&over(700)), [0]);
        assert!(candidates(&over(800)).is_empty(), "too recently used");
        // One used before it does not overwrite it.
        let older = TargetSeen {
            title_bytes: 4096,
            ..map(a + 4096, 600, 0)
        };
        assert!(!candidates(&[map(a, 700, 0), older]).contains(&0));
        // Unreferenced and old: it goes with nothing over it.
        assert_eq!(candidates(&[map(a, 990, 0), map(a + step, 400, 0)]), [1]);
        // A depth twin's plane has no title memory: in no overlap.
        let plane = TargetSeen {
            memory: 0,
            title_bytes: 0,
            ..map(0, 700, 1)
        };
        assert!(candidates(&[plane, map(a, 990, 0)]).is_empty());
    }

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    #[test]
    fn unaligned_multi_wrap_texture_uses_staging_and_uploads_correctly() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED unaligned_multi_wrap_texture_uses_staging_and_uploads_correctly: no Metal bridge");
            return;
        };
        const PAGE: usize = 1 << 16;
        const ROW: usize = 128 * 4;
        let res = crate::resource::test_texture(128, 128, 28, 0x109);
        let (_, desc) = crate::resource::texture_memory(res).expect("texture desc");
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        assert_eq!(layout.size as usize, PAGE);
        // SAFETY: fresh committed memory for two synthetic pages.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        let expected: Vec<u8> = (0..PAGE).map(|i| (i.wrapping_mul(41) ^ (i >> 7)) as u8).collect();
        // SAFETY: the unaligned slice is entirely inside the allocation.
        let tiled = unsafe { std::slice::from_raw_parts_mut(mem.add(1), PAGE) };
        layout.tile(tiled, 0, 0, &expected, ROW, PAGE).unwrap();
        super::super::memory::wrap(mem as usize, PAGE);
        super::super::memory::wrap(mem as usize + PAGE, PAGE);
        let tex = make(mem as usize + 1, &desc, 0, 0).expect("texture");
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        tex.detile_dirty_inner(false, false, &[], &[], 2, &mut cmds, &mut batch, None, None, true);
        assert_eq!(cmds.len(), 1);
        if gpu_detile_enabled() {
            let UploadCmd::Detile(args) = &cmds[0] else { panic!("expected GPU detile") };
            assert!(!args.paged && args.src_va == 0, "unaligned source must be staged");
        }
        let staging = batch.finish().expect("staging allocation");
        // SAFETY: a fresh writable output page.
        let out = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!out.is_null());
        let wrapped = m.wrap(out, PAGE).expect("output wrap");
        let mut stream = Stream::default();
        for cmd in cmds { cmd.emit(&mut stream); }
        stream.download(tex.handle, 0, 0, [0; 3], [128, 128, 1], wrapped.handle, 0, ROW as u64, PAGE as u64);
        let errors = m.errors();
        let serial = m.submit(&mut stream).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors);
        // SAFETY: the GPU has completed the output write.
        assert_eq!(unsafe { std::slice::from_raw_parts(out, PAGE) }, expected);
        drop(staging);
        drop(tex);
        m.release(wrapped.handle);
        super::super::memory::unwrap(mem as usize + PAGE, 0);
        super::super::memory::unwrap(mem as usize, 0);
        // SAFETY: our allocations, no longer in use by the GPU.
        unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE); VirtualFree(mem.cast(), 0, MEM_RELEASE); }
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0, 0).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission() {
        let name = "a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const RGBA8_UNORM: u32 = 28;
        const LEN: usize = 64 * 64 * 4;
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, RGBA8_UNORM, 1)).expect("desc");
        // SAFETY: a fresh write-watched allocation of ours, as the runtime's pools are.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            .cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`; written below only while nothing guards it.
        let texels = unsafe { std::slice::from_raw_parts_mut(mem, LEN) };
        texels.fill(0x11);
        let tex = Arc::new(make(mem as usize, &desc, 0, 0).expect("Metal texture"));
        assert!(add_slot(&tex), "a slot viewing a copy never uploaded waits for its upload");
        let read_back = |stream: &mut Stream| -> Vec<u8> {
            // SAFETY: a fresh allocation of ours.
            let out = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!out.is_null());
            let w = m.wrap(out, 1 << 16).expect("wrap");
            stream.download(tex.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
            let serial = m.submit(stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            // SAFETY: the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(out, LEN) }.to_vec();
            m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
            bytes
        };
        let frame = 1 << 40;
        let mut stream = Stream::default();
        let staging = refresh_viewed(frame, &mut stream);
        assert_eq!(read_back(&mut stream), vec![0x11; LEN], "the frame's first pass uploads");
        drop(staging);
        assert_eq!(tex.tracked_state.load(Ordering::Relaxed), 1, "write-watched memory is tracked");
        remove_slot(&tex);
        assert!(!add_slot(&tex), "nor one viewing an unchanged copy");
        for (value, unwatched) in [(0x22, false), (0x33, true)] {
            remove_slot(&tex);
            if unwatched {
                drop(tex.take_tracked());
            }
            {
                let _writing = crate::watch::writing(mem as usize, LEN);
                texels.fill(value);
            }
            assert!(add_slot(&tex), "one viewing a copy whose memory changed does (unwatched: {unwatched})");
            let mut stream = Stream::default();
            let staging = refresh_untried(frame, &mut stream);
            assert_eq!(read_back(&mut stream), vec![value; LEN], "bound again in the same frame (unwatched: {unwatched})");
            drop(staging);
        }
        assert_eq!(m.errors(), 0);
        remove_slot(&tex);
        NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner()).retain(|t| !Arc::ptr_eq(t, &tex));
        VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| !Arc::ptr_eq(&e.tex, &tex));
        drop(tex.take_tracked());
        drop(tex);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn hash_sub_and_pages_matches_separate_hash_bytes_bit_for_bit() {
        // Fixed synthetic vectors cover block and tail boundaries, and ensure
        // that changing both hash paths cannot hide a change to the result.
        for (len, expected) in [
            (0, 1),
            (1, 1181537219455954846),
            (7, 17409497839925262661),
            (8, 259032320513982878),
            (31, 6928504508519350508),
            (32, 8079650815716766143),
            (33, 9636436505063681838),
            (64, 7764700951687519692),
            (65, 10600020780767016599),
            (1025, 6719236548718197726),
        ] {
            let bytes: Vec<u8> = (0..len).map(|i| ((i * 37 + 1) & 255) as u8).collect();
            assert_eq!(hash_bytes(&bytes), expected, "hash for {len} bytes");
        }
        let page = crate::watch::PAGE;
        let mut buf = vec![0u8; page * 3 + 77];
        // Leave page 1 all zeros, fill prefix, page 0, page 2, and unaligned tail.
        for (i, b) in buf[..64].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(1);
        }
        for (i, b) in buf[64..64 + page].iter_mut().enumerate() {
            *b = ((i ^ (i >> 7)) as u8).wrapping_add(3);
        }
        for (i, b) in buf[64 + 2 * page..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(19).wrapping_add(7);
        }
        let rel_pages = [
            (0usize, 64usize, 64 + page),
            (1usize, 64 + page, 64 + 2 * page),
        ];
        let mut out = Vec::new();
        let combined = hash_sub_and_pages(&buf, &rel_pages, &mut out);
        assert_eq!(combined, hash_bytes(&buf));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], (0, hash_bytes(&buf[64..64 + page])));
        assert_eq!(out[1], (1, 1), "all-zero page must hash to sentinel 1");

        // All-zero subresource: combined hash and every page hash equal 1.
        let zeros = vec![0u8; page * 2 + 128];
        out.clear();
        assert_eq!(hash_sub_and_pages(&zeros, &[(0, 64, 64 + page)], &mut out), 1);
        assert_eq!(out, [(0, 1)]);

        // Unaligned fallback path also matches bit-for-bit.
        out.clear();
        let unaligned_rel = [(0usize, 13usize, 13 + page)];
        assert_eq!(hash_sub_and_pages(&buf, &unaligned_rel, &mut out), hash_bytes(&buf));
        assert_eq!(out, [(0, hash_bytes(&buf[13..13 + page]))]);
    }

    #[test]
    fn usage_for_sets_shader_atomic_only_on_single_sample_integer_uavs() {
        let mk = |dxgi: u32, flags: u32, samples: u32| {
            let res = crate::resource::test_texture(64, 64, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.flags = flags;
            desc.sample_count = samples;
            usage_for(&desc)
        };
        // Single-sample R32_UINT (42), R32_SINT (43), R32G32_UINT (17), R32G32_SINT (18) UAVs get 0x20.
        for dxgi in [42, 43, 17, 18] {
            let u = mk(dxgi, UNORDERED, 1);
            assert_ne!(u & 0x20, 0, "dxgi={dxgi} UAV must include MTLTextureUsageShaderAtomic");
            assert_eq!(mk(dxgi, 0, 1) & 0x20, 0, "dxgi={dxgi} non-UAV must not set ShaderAtomic");
            assert_eq!(mk(dxgi, UNORDERED, 4) & 0x20, 0, "dxgi={dxgi} MSAA must not set ShaderAtomic");
        }
        // RGB9E5_FLOAT (67), R32_TYPELESS (39), R32_FLOAT (41), RGBA8_UNORM (28) must NOT set 0x20.
        for dxgi in [67, 39, 41, 28] {
            assert_eq!(mk(dxgi, UNORDERED, 1) & 0x20, 0, "dxgi={dxgi} must not set ShaderAtomic");
        }
    }

    #[test]
    fn rt_compress_and_no_pfv_usage() {
        let res = crate::resource::test_texture(1920, 1080, 10, 0);
        let (_, mut base) = crate::resource::texture_memory(res).expect("test texture desc");
        base.dimension = TEXTURE_2D;
        base.depth_or_array_size = 1;
        base.mip_levels = 1;
        base.format = 10; // DXGI_FORMAT_R16G16B16A16_FLOAT
        base.sample_count = 1;
        base.flags = RENDER_TARGET;
        // no_pfv=false keeps PixelFormatView (0x10) and omits ShaderWrite (0x2).
        assert_eq!(usage_for_with(&base, false), 1 | 4 | 0x10);
        // no_pfv=true omits 0x10 on concrete single-sample single-mip 2D RT.
        assert_eq!(usage_for_with(&base, true), 1 | 4);

        // Concrete D32_FLOAT depth target also qualifies for no_pfv=true.
        base.format = 40; // DXGI_FORMAT_D32_FLOAT
        base.flags = DEPTH_FLAG;
        assert_eq!(usage_for_with(&base, true), 1 | 4);

        // Stencil depth target must keep 0x10.
        base.format = 20; // DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);

        // Typeless RT must keep 0x10.
        base.flags = RENDER_TARGET;
        base.format = 9; // DXGI_FORMAT_R16G16B16A16_TYPELESS
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);

        // sRGB-pair RT (RGBA8_UNORM / BGRA8_UNORM) must keep 0x10.
        base.format = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);
        base.format = 87; // DXGI_FORMAT_B8G8R8A8_UNORM
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);

        // RGB9E5 must keep 0x10.
        base.format = 67; // DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);

        // Concrete RT with MSAA, array layers, mipmaps, or UNORDERED must keep 0x10.
        base.format = 10; // RGBA16F
        base.sample_count = 4;
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);
        base.sample_count = 1;
        base.depth_or_array_size = 2;
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);
        base.depth_or_array_size = 1;
        base.mip_levels = 4;
        assert_eq!(usage_for_with(&base, true) & 0x10, 0x10);
        base.mip_levels = 1;
        base.flags = RENDER_TARGET | UNORDERED;
        assert_eq!(usage_for_with(&base, true), 1 | 2 | 4 | 0x10);
    }

    #[test]
    fn parse_budget_env_handles_unset_disabled_and_gib() {
        assert_eq!(parse_budget_env(None), BudgetEnv::Unset);
        assert_eq!(parse_budget_env(Some("")), BudgetEnv::Unset);
        assert_eq!(parse_budget_env(Some("   ")), BudgetEnv::Unset);
        assert_eq!(parse_budget_env(Some("off")), BudgetEnv::Disabled);
        assert_eq!(parse_budget_env(Some("OFF")), BudgetEnv::Disabled);
        assert_eq!(parse_budget_env(Some("0")), BudgetEnv::Disabled);
        assert_eq!(parse_budget_env(Some("0.0")), BudgetEnv::Disabled);
        assert_eq!(parse_budget_env(Some("20")), BudgetEnv::Bytes(20 << 30));
        assert_eq!(parse_budget_env(Some("22.5")), BudgetEnv::Bytes((22.5 * 1073741824.0) as u64));
        assert_eq!(parse_budget_env(Some("bogus")), BudgetEnv::Unset);
        assert_eq!(parse_budget_env(Some("-5")), BudgetEnv::Unset);
    }

    #[test]
    fn pressure_threshold_bytes_caps_high_ram_and_honors_override() {
        // 16 / 24 / 32 GiB working sets stay at 70%.
        assert_eq!(pressure_threshold_bytes(16 << 30, BudgetEnv::Unset), Some((16u64 << 30) * 7 / 10));
        assert_eq!(pressure_threshold_bytes(24 << 30, BudgetEnv::Unset), Some((24u64 << 30) * 7 / 10));
        // 36 GiB (48 GiB Mac) and 52 GiB (64 GiB Mac) cap at 24 GiB.
        assert_eq!(pressure_threshold_bytes(36 << 30, BudgetEnv::Unset), Some(24 << 30));
        assert_eq!(pressure_threshold_bytes(52 << 30, BudgetEnv::Unset), Some(24 << 30));
        // Zero working set with unset budget returns None, but explicit override still applies.
        assert_eq!(pressure_threshold_bytes(0, BudgetEnv::Unset), None);
        assert_eq!(pressure_threshold_bytes(52 << 30, BudgetEnv::Bytes(20 << 30)), Some(20 << 30));
        assert_eq!(pressure_threshold_bytes(0, BudgetEnv::Bytes(18 << 30)), Some(18 << 30));
        assert_eq!(pressure_threshold_bytes(52 << 30, BudgetEnv::Disabled), None);
    }

    #[test]
    fn zero_copy_fallback_reuploads_staged_after_concurrent_unwrap() {
        let Some(m) = super::super::metal() else {
            println!("SKIPPED zero_copy_fallback_reuploads_staged_after_concurrent_unwrap: no Metal bridge");
            return;
        };
        const PAGE: usize = 1 << 16;
        const ROW: usize = 128 * 4;
        let res = crate::resource::test_texture(128, 128, 28, 0x109);
        let (_, desc) = crate::resource::texture_memory(res).expect("texture desc");
        let layout = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.clone();
        assert_eq!(layout.size as usize, PAGE);
        // SAFETY: fresh committed page owned by this test.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        let expected: Vec<u8> = (0..PAGE).map(|i| (i.wrapping_mul(29) ^ (i >> 5)) as u8).collect();
        // SAFETY: full committed page.
        let tiled = unsafe { std::slice::from_raw_parts_mut(mem, PAGE) };
        layout.tile(tiled, 0, 0, &expected, ROW, PAGE).unwrap();
        super::super::memory::wrap(mem as usize, PAGE);
        let tex = Arc::new(make(mem as usize, &desc, 0, 0).expect("texture"));

        let (unmap_epoch, _) = super::super::memory::epochs();
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        tex.detile_dirty_inner(false, false, &[], &[], 2, &mut cmds, &mut batch, None, None, true);
        let zc_textures = if cmds.iter().any(UploadCmd::is_zero_copy) { vec![tex.clone()] } else { Vec::new() };
        let mut prepared = PreparedUploads {
            unmap_epoch,
            cmds,
            staging: batch.finish().into_iter().collect(),
            zc_textures,
        };
        if gpu_detile_enabled() {
            assert!(!prepared.zc_textures.is_empty(), "single-wrap texture should take zero-copy path");
            {
                let _b = super::super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                assert!(prepared.zc_pins_valid(), "pins must be valid before unwrap");
            }
            // Simulate concurrent title unwrap before `BUILDING.read()` in `upload_viewed`.
            super::super::memory::unwrap(mem as usize, 0);
            {
                let _b = super::super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                assert!(!prepared.zc_pins_valid(), "unwrap must invalidate zero-copy pins");
            }
            prepared.fallback_zero_copy_to_staged();
            assert!(prepared.zc_textures.is_empty());
            assert!(prepared.cmds.iter().all(|c| !c.is_zero_copy()), "fallback must drop all zero-copy commands");
            assert!(prepared.staging.iter().all(|s| s._pins.is_empty()), "fallback must clear dead pins");
            {
                let _b = super::super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
                assert!(prepared.zc_pins_valid(), "staged fallback must validate cleanly");
            }
        } else {
            super::super::memory::unwrap(mem as usize, 0);
        }

        // Submit the fallback stream and verify byte-for-byte upload correctness with 0 GPU errors.
        let mut stream = Stream::default();
        let staging = prepared.emit_all(&mut stream);
        // SAFETY: fresh writable output page.
        let out = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!out.is_null());
        let wrapped = m.wrap(out, PAGE).expect("output wrap");
        stream.download(tex.handle, 0, 0, [0; 3], [128, 128, 1], wrapped.handle, 0, ROW as u64, PAGE as u64);
        let errors = m.errors();
        let serial = m.submit(&mut stream).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors);
        // SAFETY: GPU finished writing `out`.
        assert_eq!(unsafe { std::slice::from_raw_parts(out, PAGE) }, expected);
        drop(staging);
        drop(tex);
        m.release(wrapped.handle);
        // SAFETY: our allocations, no longer in use by the GPU.
        unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE); VirtualFree(mem.cast(), 0, MEM_RELEASE); }
    }
}
