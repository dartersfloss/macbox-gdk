//! Tests of the Metal bridge, run under Wine with the bridge on the paths
//! (MACBOX_METAL_DLL, WINEDLLPATH, MACBOX_MSC_LIB; the Wine test runner sets
//! them via tools/macos/test-metal.sh). Without it each test prints SKIPPED and
//! passes.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;

#[cfg(macbox_dxc_metal)]
mod gpu_produced_indirect;

fn bridge(test: &str) -> Option<&'static Metal> {
    let m = metal();
    if m.is_none() {
        println!("SKIPPED {test}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
    }
    m
}

/// Committed memory of our own, 64 KiB aligned as title memory is.
struct Memory {
    at: *mut u8,
    len: usize,
}

impl Memory {
    fn new(len: usize) -> Memory {
        // SAFETY: a plain allocation of fresh pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        Memory { at: at.cast(), len }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: our committed pages; tests read them only when the GPU is done.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn words(&self) -> &mut [u32] {
        // SAFETY: as `bytes`; the allocation is page-aligned.
        unsafe { std::slice::from_raw_parts_mut(self.at.cast(), self.len / 4) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

#[test]
fn wrapped_memory_is_filled_then_copied_by_the_gpu_in_order() {
    let Some(m) = bridge("wrapped_memory_is_filled_then_copied_by_the_gpu_in_order") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xab);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xab));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xab), "the copy ran before the fill");
    assert_eq!((b[0xffff], b[0x2_0000], b[0x4_0100]), (0, 0, 0));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// A shader can read a typed buffer view (`make_buffer_view`) by resource ID in an argument buffer.
/// Run with `MTL_SHADER_VALIDATION=1` and `MACBOX_METAL_RESIDENCY_DETACH=0` to check residency.
#[test]
fn indirectly_bound_buffer_view_reads_value() {
    let Some(m) = bridge("indirectly_bound_buffer_view_reads_value") else { return };
    const R32_UINT: u64 = 53;
    let backing = Memory::new(1 << 16);
    backing.words()[0] = 67890;
    let buf = m.wrap(backing.at, backing.len).expect("backing buffer");
    let view = m.buffer_view(buf.handle, 0, 16, R32_UINT, 4).expect("typed buffer view");
    let source = r#"
#include <metal_stdlib>
using namespace metal;
struct Inputs { texture_buffer<uint, access::read> tb; };
kernel void main_cs(device const Inputs &inputs [[buffer(0)]], device uint &out [[buffer(1)]]) {
    out = inputs.tb.read(0u).x;
}
"#;
    let pipeline = m.compute_pipeline_msl(source, [1, 1, 1]).expect("read buffer view");
    let input = Memory::new(1 << 16);
    let output = Memory::new(1 << 16);
    input.bytes()[..8].copy_from_slice(&view.resource_id.to_le_bytes());
    let src = m.wrap(input.at, input.len).expect("input buffer");
    let dst = m.wrap(output.at, output.len).expect("output buffer");
    let errors = m.errors();
    let mut stream = Stream::default();
    stream.dispatch(pipeline.handle, pipeline.threads, (src.handle, dst.handle), &[], [1, 1, 1]);
    let serial = m.submit(&mut stream).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), errors);
    assert_eq!(output.words()[0], 67890);
    for handle in [src.handle, dst.handle, view.handle, buf.handle, pipeline.handle] {
        m.release(handle);
    }
}

/// Detached residency sets (`MACBOX_METAL_RESIDENCY_DETACH=1`, default) rely on
/// `requestResidency`, which macOS drops after ~2 s without a refresh. With eager
/// residency commits clearing the dirty flags during allocation, a headless run
/// (no `present()`) with a >2 s CPU gap before `submit()` must still refresh
/// detached residency before committing the command buffer.
#[test]
fn detached_residency_survives_idle_gap_before_submit() {
    let Some(m) = bridge("detached_residency_survives_idle_gap_before_submit") else {
        return;
    };
    let source = r#"
#include <metal_stdlib>
using namespace metal;
kernel void main_cs(device const ulong *addrs [[buffer(0)]]) {
    const device uint *src = reinterpret_cast<const device uint *>(addrs[0]);
    device uint *dst = reinterpret_cast<device uint *>(addrs[1]);
    dst[0] = src[0];
}
"#;
    let pipeline = m.compute_pipeline_msl(source, [1, 1, 1]).expect("indirect copy");
    // 32 KiB buffers sit on their own GPU pages separate from directly bound `args`.
    let src = m.new_buffer(32768).expect("src buffer");
    let dst = m.new_buffer(32768).expect("dst buffer");
    let args = m.new_buffer(64).expect("arg buffer");
    // SAFETY: fresh shared buffers returned by the Metal bridge.
    unsafe {
        *(src.cpu as *mut u32) = 0x1234_5678;
        *(dst.cpu as *mut u32) = 0xDEAD_BEEF;
        let ptrs = args.cpu as *mut u64;
        *ptrs = src.gpu;
        *ptrs.add(1) = dst.gpu;
    }
    // Exceed macOS's ~2 s detached `requestResidency` expiry with no `present()`.
    std::thread::sleep(Duration::from_millis(3000));
    let errors = m.errors();
    let mut stream = Stream::default();
    stream.dispatch(pipeline.handle, pipeline.threads, (args.handle, 0), &[], [1, 1, 1]);
    let serial = m.submit(&mut stream).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), errors);
    // SAFETY: GPU work completed before reading back `dst`.
    let got = unsafe { *(dst.cpu as *const u32) };
    for handle in [args.handle, dst.handle, src.handle, pipeline.handle] {
        m.release(handle);
    }
    assert_eq!(got, 0x1234_5678, "indirect buffer access dropped after idle gap");
}

/// Title memory the write watch guards is read-only when it is wrapped;
/// Metal then maps it read-only for the GPU and drops its stores without
/// an error. The backend's wraps open such pages meanwhile
/// (`memory::wrap_writable`): the GPU's fill lands.
#[test]
fn gpu_writes_land_in_memory_read_only_when_wrapped() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(m) = bridge("gpu_writes_land_in_memory_read_only_when_wrapped") else { return };
    let memory = Memory::new(1 << 16);
    let mut old = 0;
    // SAFETY: ours.
    assert_ne!(unsafe { VirtualProtect(memory.at.cast(), memory.len, PAGE_READONLY, &mut old) }, 0);
    memory::wrap(memory.at as usize, memory.len);
    let place = memory::translate(memory.at as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, 0, 4096, 0xab);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    assert!(b[..4096].iter().all(|&x| x == 0xab), "the GPU's fill was dropped: {:x?}", &b[..8]);
    memory::unwrap(memory.at as usize, 0);
    // SAFETY: ours; writable again for its drop.
    unsafe { VirtualProtect(memory.at.cast(), memory.len, old, &mut old) };
}

#[test]
fn the_completion_word_moves_with_no_wait() {
    let Some(m) = bridge("the_completion_word_moves_with_no_wait") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0, 4096, 1);
    let serial = m.submit(&mut s).expect("submit");
    let start = Instant::now();
    while m.completed() < serial {
        assert!(start.elapsed() < Duration::from_secs(5), "the completion word stayed at {}", m.completed());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(memory.bytes()[4095], 1);
    m.release(w.handle);
}

/// binding-test.hlsl: MacBox's host binding contract (user data at b0,
/// root views in space 1, the space-2 tables, a static sampler, both heaps
/// directly indexed), compiled by the build script's DXC.
#[cfg(macbox_dxc_metal)]
const BINDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding.dxil"));

/// The pipeline archive across processes: an empty cache gets a shard; a
/// fresh process on that cache finds the pipeline in it; new pipelines of
/// a later process go to new shards, which leave the earlier shard as it
/// was, and the next process finds every pipeline; a cache where the shard
/// cannot be put in place reports that and still runs the pipeline.
/// Each phase is this test again in a child process, as the bridge reads its
/// cache once per process.
#[cfg(macbox_dxc_metal)]
#[test]
fn pipeline_archive_shards_are_written_then_hit_and_their_failures_reported() {
    const NAME: &str = "pipeline_archive_shards_are_written_then_hit_and_their_failures_reported";
    if let Ok(phase) = std::env::var(ARCHIVE_PHASE) {
        archive_phase(&phase);
        return;
    }
    let Some(m) = bridge(NAME) else { return };
    match m.compute_pipeline(BINDING, false) {
        Ok(p) => m.release(p.handle),
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {NAME}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    }
    // Outside the source tree (and the Wine prefix inside it), unique per run.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = format!(r"Z:\tmp\macbox-archive-test-{}-{nanos}", std::process::id());
    let (good, blocked, cold, replay) = (
        format!(r"{root}\good"),
        format!(r"{root}\blocked"),
        format!(r"{root}\cold"),
        format!(r"{root}\replay"),
    );
    for dir in [&good, &blocked, &cold, &replay] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let exe = std::env::current_exe().unwrap();
    let mut outcome = Ok(());
    for (phase, cache) in [
        ("write", &good),
        ("read-only-hit", &good),
        ("grow", &good),
        ("read-only-hit-all", &good),
        ("read-only-miss", &cold),
        ("blocked", &blocked),
        ("replay", &replay),
        ("read-only-hit", &replay),
    ] {
        let out = std::process::Command::new(&exe)
            .args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
            .env(ARCHIVE_PHASE, phase)
            .env("MACBOX_METAL_CACHE", cache)
            .env("MACBOX_METAL_ARCHIVE_WRITE", if phase.starts_with("read-only") { "0" } else { "1" })
            .envs((phase == "replay").then_some(("MACBOX_TEST_ARCHIVE_FAIL_SAVE", "1")))
            .output()
            .unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if !out.status.success() || !text.contains("1 passed") {
            outcome = Err(format!("phase {phase} failed:\n{text}"));
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    outcome.unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(macbox_dxc_metal)]
const ARCHIVE_PHASE: &str = "MACBOX_TEST_ARCHIVE_PHASE";

/// One phase of the archive test, in a child process with its own cache.
#[cfg(macbox_dxc_metal)]
fn archive_phase(phase: &str) {
    let draw = || draw_triangle("archive phase", false, None, format::mtl::RGBA8_UNORM);
    let m = metal().expect("the child has the bridge");
    let cache = std::env::var("MACBOX_METAL_CACHE").unwrap();
    // The bridge's own folder in the cache (named for the GPU family).
    let folder = std::fs::read_dir(&cache)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("metal-cache-")))
        .expect("the bridge made its cache folder");
    let shard = folder.join("pipelines.metallib");
    let before = m.archive_stats(false);
    assert_eq!(before.enabled, u64::from(!phase.starts_with("read-only")), "{before:?}");
    match phase {
        "write" => {
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            draw();
            let after = m.archive_stats(true);
            assert!(after.shards_written >= 1, "no shard was written: {after:?}");
            assert_eq!((after.add_failures, after.save_failures, after.rename_failures), (0, 0, 0), "{after:?}");
            assert!(std::fs::metadata(&shard).is_ok_and(|md| md.is_file() && md.len() > 0), "no shard at {shard:?}");
        }
        "read-only-hit" => {
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            draw();
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 0, "{after:?}");
            assert!(after.hits > before.hits, "the pipeline was not found in the shard: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "grow" => {
            // Two saves in one process, the first with a pipeline of the
            // loaded shard's kind: each writes its own new shard.
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            let first = std::fs::read(&shard).unwrap();
            draw();
            draw_triangle("archive phase", false, None, format::mtl::RGB10A2_UNORM);
            let after = m.archive_stats(true);
            assert!(after.hits > before.hits, "the loaded shard's pipeline was missed: {after:?}");
            assert_eq!(after.shards_written, 1, "{after:?}");
            draw_triangle("archive phase", true, None, format::mtl::RGBA8_UNORM);
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 2, "{after:?}");
            assert_eq!((after.add_failures, after.save_failures, after.rename_failures), (0, 0, 0), "{after:?}");
            // Nothing new: no shard.
            assert_eq!(m.archive_stats(true).shards_written, 2);
            assert_eq!(std::fs::read(&shard).unwrap(), first, "the loaded shard was rewritten");
            for name in ["pipelines-01.metallib", "pipelines-m-00.metallib"] {
                let path = folder.join(name);
                assert!(std::fs::metadata(&path).is_ok_and(|md| md.is_file() && md.len() > 0), "no shard at {path:?}");
            }
        }
        "read-only-hit-all" => {
            assert_eq!(before.shards_loaded, 3, "{before:?}");
            draw();
            draw_triangle("archive phase", false, None, format::mtl::RGB10A2_UNORM);
            draw_triangle("archive phase", true, None, format::mtl::RGBA8_UNORM);
            let after = m.archive_stats(true);
            assert!(after.hits >= before.hits + 3, "a pipeline was not found in the shards: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "read-only-miss" => {
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            draw();
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 0, "{after:?}");
            assert!(!shard.exists(), "unexpected shard at {shard:?}");
        }
        "blocked" => {
            // A folder where the shard goes: writing it fails at the rename.
            std::fs::create_dir(&shard).unwrap();
            draw();
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 0, "{after:?}");
            assert!(after.rename_failures + after.save_failures > 0, "the failed write went unreported: {after:?}");
            // Rendering goes on after the failure.
            draw();
        }
        "replay" => {
            // The first shard save fails (the test switch), not transiently:
            // the rescue path rebuilds the shard from the pending adds so the
            // pipeline is not lost.
            draw();
            let after = m.archive_stats(true);
            assert!(after.save_failures >= 1, "the failed save went unreported: {after:?}");
            assert!(after.shards_written >= 1, "the pipeline was not rescued to a shard: {after:?}");
            let rescued = [shard, folder.join("pipelines-01.metallib")];
            assert!(
                rescued.iter().any(|p| std::fs::metadata(p).is_ok_and(|md| md.is_file() && md.len() > 0)),
                "no rescued shard in {folder:?}"
            );
        }
        _ => panic!("unknown phase {phase}"),
    }
}

/// The converter runtime's heap entry: GPU address, texture view id, metadata.
#[cfg(macbox_dxc_metal)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    gpu: u64,
    view: u64,
    metadata: u64,
}

#[cfg(macbox_dxc_metal)]
#[test]
fn the_binding_contract_runs_on_metal_through_the_converter() {
    let name = "the_binding_contract_runs_on_metal_through_the_converter";
    let Some(m) = bridge(name) else { return };
    run_binding(m, BINDING, name);
}

/// The same shader built with no root signature, given one by
/// `gdk_shader::emit::root` (the Metal backend's way): the converter
/// must read it as DXC's.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_root_signature_of_ours_binds_as_dxcs_does() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_root_signature_of_ours_binds_as_dxcs_does";
    let Some(m) = bridge(name) else { return };
    let view = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let layout = RootLayout {
        params: vec![
            view(ParamKind::Constants { dwords: 16 }, 0, 0),
            view(ParamKind::Cbv, 3, 1),
            view(ParamKind::Srv, 5, 1),
            view(ParamKind::Uav, 2, 1),
            view(ParamKind::Srv, 0, 2),
            view(ParamKind::Uav, 0, 2),
            view(ParamKind::Srv, 1, 2),
        ],
        samplers: vec![s0()],
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(BARE, &layout.serialize()).expect("container");
    run_binding(m, &container, name);
}

/// binding-test.hlsl's static sampler `s0`, with what DXC gives
/// `StaticSampler(s0, space=0, filter=FILTER_MIN_MAG_MIP_LINEAR)` by default.
#[cfg(macbox_dxc_metal)]
fn s0() -> gdk_shader::emit::root::RootSampler {
    let sampler = gdk_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 16,
        comparison: 4,
        border: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let visibility = gdk_shader::emit::root::Visibility::All;
    gdk_shader::emit::root::RootSampler { sampler, filter: 0x15, register: 0, space: 0, visibility }
}

#[cfg(macbox_dxc_metal)]
const BARE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding-bare.dxil"));

/// Converts `container` (binding-test.hlsl with a root signature), runs it
/// with every binding filled, and checks every output.
#[cfg(macbox_dxc_metal)]
fn run_binding(m: &Metal, container: &[u8], name: &str) {
    let pipeline = match m.compute_pipeline(container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // A 4x4 texture of 1.5 everywhere: any filter gives 1.5.
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [1.5f32; 64];
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs { min: 1, mag: 1, lod_max: u64::from(f32::MAX.to_bits()), normalized: 1, ..Default::default() })
        .expect("sampler");
    // Heaps and data, each its own wrap (a heap is bound from its start).
    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    // SAFETY: both heaps hold well over 8 entries of 24 bytes.
    unsafe {
        let views = heap.at.cast::<Entry>();
        views.add(5).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(Entry { gpu: at(0x2000), view: 0, metadata: 256 });
        samplers.at.cast::<Entry>().add(3).write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    words[0x5000 / 4] = 10;
    words[0x6000 / 4] = 100;
    words[0x7000 / 4] = 1000;
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32;
    }
    // The top-level argument buffer, as the converter's reflection lays it
    // out: 16 user-data dwords, each root view's GPU address, then the
    // static samplers' table (a `Table` of slot and space −1), as
    // `list/metal.rs` writes them. Without the table, `s0` is read through
    // a null pointer: some GPUs still sample, an M1 Max gives 0
    // (srt54558/macbox-gdk#62, 0xjohnnydev/macbox-gdk#90).
    let mut arguments = [0u8; 120];
    for (i, v) in [5u32, 3, 7].iter().enumerate() {
        arguments[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, offset) in [0x5000u64, 0x6000, 0x3000, 0x8000, 0x4000, 0x7000].iter().enumerate() {
        arguments[64 + i * 8..72 + i * 8].copy_from_slice(&at(*offset).to_le_bytes());
    }
    let table = crate::descriptor::metal::static_sampler_table(&[s0()]).expect("a static sampler table");
    arguments[112..120].copy_from_slice(&table.to_le_bytes());
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let base = 3.0f32.to_bits();
    for i in 0..64u32 {
        assert_eq!(words[0x2000 / 4 + i as usize], base + 7 * i + 10 + 100 + 1000, "output {i}");
    }
    assert_eq!(words[0x4000 / 4], 1, "the written-pages bitmap");
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
#[cfg(macbox_dxc_metal)]
const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
#[cfg(macbox_dxc_metal)]
const DRAW_MS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ms.dxil"));

/// Draws draw-test.hlsl's triangle over a 64x64 RGBA8 target, from its
/// vertex program or (with `mesh`) its mesh program, with each stage given
/// its root signature as the backend gives it, and checks every pixel took
/// the pixel program's colour from its user data.
#[cfg(macbox_dxc_metal)]
fn draw_triangle(name: &str, mesh: bool, record: Option<[u32; 3]>, declared_format: u64) {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    // The pipeline's root signature: 4 dwords of user data for the pixel
    // stage; nothing for the first stage.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first_stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(first_stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    use format::mtl::{RG11B10_FLOAT, RGB10A2_UNORM, RGBA8_UNORM};
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = declared_format;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    if mesh {
        assert_eq!(pipeline.threads, [1, 1, 1]);
    }
    // Switch away from the packed pipeline's declared format and back, reusing the same PSO.
    let attachments: &[u64] = if declared_format == RGB10A2_UNORM {
        &[RG11B10_FLOAT, RGBA8_UNORM, RGB10A2_UNORM, RG11B10_FLOAT]
    } else {
        &[RGBA8_UNORM]
    };
    for &target_format in attachments {
        // Shader read, render target; shared, so the CPU reads it back.
        let target = m
            .texture(TextureArgs { kind: 2, format: target_format, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let colour = if declared_format == RGB10A2_UNORM { [1.0f32, 0.0, 1.0, 1.0] } else { [0.25, 0.5, 0.75, 1.0] };
        let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
        let mut s = Stream::default();
        let record_memory = Memory::new(1 << 16);
        let mut record_wrap = None;
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        match (mesh, record) {
            (true, None) => s.draw_mesh([1, 1, 1], pipeline.threads),
            (true, Some(groups)) => {
                record_memory.words()[..3].copy_from_slice(&groups);
                let w = m.wrap(record_memory.at, record_memory.len).expect("wrap");
                s.indirect(stream::Indirect::Mesh { threads: pipeline.threads }, (w.handle, 0), 12, 1, None, 1 << 20);
                record_wrap = Some(w);
            }
            (false, _) => s.draw(TRIANGLE, 0, 3, 1, 0),
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        if declared_format == RGB10A2_UNORM {
            let expected: u32 = match target_format {
                RG11B10_FLOAT => (0x1e0 << 22) | 0x3c0,
                RGB10A2_UNORM => (3 << 30) | (1023 << 20) | 1023,
                RGBA8_UNORM => u32::from_le_bytes([255, 0, 255, 255]),
                _ => unreachable!(),
            };
            assert!(pixels.chunks_exact(4).all(|p| p == expected.to_le_bytes()), "incorrect pixels for Metal format {target_format}");
        } else {
            let want = [64u8, 128, 191, 255];
            let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
            assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        }
        for h in [target.handle].into_iter().chain(record_wrap.map(|w| w.handle)) {
            m.release(h);
        }
    }
    m.release(pipeline.handle);
}

#[cfg(macbox_dxc_metal)]
#[test]
fn a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    for format in [format::mtl::RGBA8_UNORM, format::mtl::RGB10A2_UNORM] {
        draw_triangle("a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures", false, None, format);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    for format in [format::mtl::RGBA8_UNORM, format::mtl::RGB10A2_UNORM] {
        draw_triangle("a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures", true, None, format);
    }
}

/// An indirect mesh record of one group in x and none in y or z draws the
/// triangle: a console's mesh dispatch is one-dimensional, so y and z are
/// not counts and the record runs its x groups.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_mesh_record_with_no_y_or_z_groups_still_runs_its_x_groups() {
    draw_triangle("a_mesh_record_with_no_y_or_z_groups_still_runs_its_x_groups", true, Some([1, 0, 0]), format::mtl::RGBA8_UNORM);
}

/// Mesh records of 65,535 x groups and no y or z groups each cost their
/// groups times 128 of the budget (2^27): sixteen fit, and the seventeenth
/// takes what is left of it and runs none. Each group adds the triangle
/// once to a 1x1 float target, so the pixel is the groups that ran:
/// 16 x 65,535, where a record charged nothing would give 17 x 65,535.
#[cfg(macbox_dxc_metal)]
#[test]
fn mesh_records_with_no_y_or_z_groups_are_charged_their_x_groups() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "mesh_records_with_no_y_or_z_groups_are_charged_their_x_groups";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first = with_root_signature(DRAW_MS, &layout.for_stage(Visibility::Mesh).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA32_FLOAT: u64 = 125;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA32_FLOAT;
    // One, one, add: each group adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Mesh(&first), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [1, 1, 1]);
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 1, height: 1, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    const RECORDS: u32 = 17;
    for i in 0..RECORDS as usize {
        memory.words()[i * 3..i * 3 + 3].copy_from_slice(&[65_535, 0, 0]);
    }
    let colour = [1.0f32; 4];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (1, 1), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 1, 1]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.indirect(stream::Indirect::Mesh { threads: pipeline.threads }, (w.handle, 0), 12, RECORDS, None, 1 << 20);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixel_bytes = [0u8; 16];
    m.texture_region(target.handle, false, (1, 1), pixel_bytes.as_mut_ptr(), 16);
    let ran = f32::from_le_bytes(pixel_bytes[..4].try_into().unwrap());
    assert_eq!(ran, (16 * 65_535) as f32, "the groups that ran");
    for h in [target.handle, pipeline.handle, w.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_DUAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-dual.dxil"));

/// Dual-source blending (D3D12's SRC1 factors): the target takes the first
/// source times the second, (0.25, 0.5, 0.75, 1) x 0.5. Metal refuses such
/// a pipeline unless the pixel program writes the second source as target
/// 0's index 1, which the converter does when told to.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_dual_source_blend_reads_the_pixel_programs_second_target() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_dual_source_blend_reads_the_pixel_programs_second_target";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_DUAL, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    // MTLBlendFactorSource1Color and Source1Alpha, zero, add.
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [15, 0, 0], [17, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [32u8, 64, 96, 128];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));

/// An input layout through Metal's vertex fetch: vs_input reads POSITION
/// (two floats) from the title's slot 0, a vertex buffer in title memory
/// with a stride of 12 (the stride comes with the draw's buffers); two
/// triangles cover the target's left half, every pixel checked.
#[cfg(macbox_dxc_metal)]
#[test]
fn an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_INPUT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let mut position = VertexInput { format: 29, ..Default::default() };
    position.name[..9].copy_from_slice(b"position0");
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[position]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The left half, x in [-1, 0]: two triangles, 12 bytes a vertex.
    let corners = [[-1.0f32, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0], [-1.0, -1.0]];
    for (i, c) in corners.iter().enumerate() {
        memory.bytes()[i * 12..i * 12 + 4].copy_from_slice(&c[0].to_le_bytes());
        memory.bytes()[i * 12 + 4..i * 12 + 8].copy_from_slice(&c[1].to_le_bytes());
    }
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.vertex_buffers(&[(0, w.handle, 0, 12)]);
    s.draw(3, 0, 6, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels
        .chunks(4)
        .enumerate()
        .filter(|(i, p)| {
            let expected = if i % 64 < 32 { want } else { [0; 4] };
            p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
        })
        .count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels wrong");
    m.release(target.handle);
    m.release(w.handle);
    m.release(pipeline.handle);
}

#[cfg(macbox_dxc_metal)]
const DRAW_RECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-rect.dxil"));

/// Rectangle lists as the backend draws them: draw-test.hlsl's vs_rect with
/// the geometry shader the D3D12 path makes for it (`rectangle_gs`), through
/// the converter's geometry emulation. 16 rectangles with their right angle
/// at each corner in turn, drawn as 2 instances of 8; then 8 of them picked
/// by 16-bit indices from the second half of a 16-rectangle draw. Every
/// pixel is checked: the rectangles' in the pixel program's colour, the
/// rest clear.
#[cfg(macbox_dxc_metal)]
#[test]
fn rectangle_lists_draw_through_the_geometry_emulation() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "rectangle_lists_draw_through_the_geometry_emulation";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_RECT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let geometry = gdk_shader::emit::rectangle_gs(&vertex).expect("the rectangle geometry shader");
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = crate::metal::Program::Geometry { vertex: &vertex, geometry: &geometry };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let [vertices, prims, instances] = pipeline.threads;
    assert!(vertices >= 3 && vertices % 3 == 0 && prims > 0 && instances == 1, "sizes {:?}", pipeline.threads);
    // The indices: rectangles 8 to 15, as a 16-bit index buffer in title
    // memory (wrapped, as the recorder finds it).
    let memory = Memory::new(64 << 10);
    for (i, v) in memory.bytes().chunks_mut(2).take(24).enumerate() {
        v.copy_from_slice(&(24 + i as u16).to_le_bytes());
    }
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap the indices");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for indexed in [false, true] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Object, (0, 0), &[]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        if indexed {
            let at = stream::GeometryIndices { wide: false, address: wrapped.gpu };
            s.draw_geometry(pipeline.threads, Some(at), 24, 1, 0, 0, 0);
        } else {
            s.draw_geometry(pipeline.threads, None, 24, 2, 0, 0, 0);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = [64u8, 128, 191, 255];
        let first = if indexed { 8 } else { 0 };
        let mut wrong = Vec::new();
        for (i, p) in pixels.chunks(4).enumerate() {
            // Row 0 is clip space's top (y = 1).
            let (x, y) = (i % 64, 63 - i / 64);
            let r = y / 16 * 4 + x / 16;
            let inside = (first..16).contains(&r) && (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16));
            let expected = if inside { want } else { [0; 4] };
            if p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1) {
                wrong.push((x, y));
            }
        }
        assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
        m.release(target.handle);
    }
    for h in [wrapped.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-pages.dxil"));

/// Title memory at computed addresses, through the page table and pairs a
/// view heap's twin keeps (`super::pages`) for wraps made as the backend
/// makes them (`super::memory`), named where title buffers cover them:
/// pages-test.hlsl reads 64 dwords across a page boundary of a wrap the
/// table named when it was made, and writes each plus one into a wrap made
/// after it; reads of memory never wrapped, of a wrap no buffer covers, and
/// of a wrap gone, miss (and read the null view, which must not fault),
/// and writes there are dropped.
#[cfg(macbox_dxc_metal)]
#[test]
fn title_memory_is_read_and_written_through_the_page_table() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "title_memory_is_read_and_written_through_the_page_table";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![
            Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All },
            Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(PAGES, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let (read, written, never) = (Memory::new(1 << 20), Memory::new(1 << 16), Memory::new(1 << 16));
    let uncovered = Memory::new(1 << 16);
    for (k, w) in read.words().iter_mut().enumerate() {
        *w = 1000 + k as u32;
    }
    uncovered.words().fill(77);
    // Title buffers over `read` and `written`; none over `uncovered`.
    for m in [&read, &written] {
        pages::name_buffer(m.at as u64, m.len as u64);
    }
    memory::wrap(read.at as usize, read.len);
    memory::wrap(uncovered.at as usize, uncovered.len);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    memory::wrap(written.at as usize, written.len);
    let run = |from: u64, to: u64| {
        let mut arguments = Vec::new();
        for v in [from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(table.to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    };
    // Across the first page boundary of `read`.
    let from = read.at as u64 + 0x1_0000 - 0x80;
    run(from, written.at as u64);
    for (i, &w) in written.words()[..64].iter().enumerate() {
        assert_eq!(w, 1000 + (0x1_0000 - 0x80) / 4 + i as u32 + 1, "dword {i} read through the table");
    }
    run(never.at as u64, written.at as u64 + 0x100);
    let out = &written.words()[0x40..0x80];
    assert!(out.iter().all(|&w| w == 0xdead), "memory never wrapped misses: {:x?}", &out[..8]);
    // Wrapped, but no buffer covers it: reads miss, writes are dropped.
    run(uncovered.at as u64, written.at as u64 + 0x300);
    let out = &written.words()[0xc0..0x100];
    assert!(out.iter().all(|&w| w == 0xdead), "memory no buffer covers misses: {:x?}", &out[..8]);
    run(from, uncovered.at as u64);
    assert!(uncovered.words()[..64].iter().all(|&w| w == 77), "no write lands where no buffer covers");
    memory::unwrap(read.at as usize, 0);
    run(from, written.at as u64 + 0x200);
    let out = &written.words()[0x80..0xc0];
    assert!(out.iter().all(|&w| w == 0xdead), "a wrap gone misses: {:x?}", &out[..8]);
    memory::unwrap(written.at as usize, 0);
    memory::unwrap(uncovered.at as usize, 0);
    for m in [&read, &written] {
        pages::buffer_released(m.at as u64, m.len as u64);
    }
    drop(heap);
    m.release(pipeline.handle);
}

#[cfg(macbox_dxc_metal)]
const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-count.dxil"));

/// Indirect dispatches clamped on the GPU as the D3D12 path clamps them:
/// records 16 bytes apart in title memory, {3, 1, 1}, {70000, 70000, 1}
/// (past 2^20 groups: runs empty), {2, 2, 1}, {5, 1, 1}; with a count of 3
/// the last never runs. A separate pass checks the wide-dispatch limit.
/// count-test.hlsl counts the groups that ran.
#[cfg(macbox_dxc_metal)]
#[test]
fn indirect_dispatches_run_their_clamped_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_dispatches_run_their_clamped_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for (i, r) in [[3u32, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]].iter().enumerate() {
        words[i * 4..i * 4 + 3].copy_from_slice(r);
    }
    let run = |count: Option<u32>, widest: u32| -> u32 {
        let words = memory.words();
        words[0x100 / 4] = count.unwrap_or(0);
        words[0x200 / 4] = 0;
        let counter = (w.gpu + 0x200).to_le_bytes();
        let mut s = Stream::default();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 4, count.map(|_| (w.handle, 0x100)), widest);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        memory.words()[0x200 / 4]
    };
    const WIDE: u32 = 1 << 20;
    const NARROW: u32 = 65_535;
    assert_eq!(run(Some(3), WIDE), 3 + 4, "the first three records, the second run empty");
    assert_eq!(run(None, WIDE), 3 + 4 + 5, "all four");
    assert_eq!(run(Some(0), WIDE), 0, "a count of 0 runs none");

    memory.words()[0] = NARROW + 1;
    assert_eq!(run(Some(1), WIDE), NARROW + 1, "wide mode runs every group");
    assert_eq!(run(Some(1), NARROW), NARROW, "narrow mode clamps the same record");
    memory.words()[0] = WIDE + 1;
    assert_eq!(run(Some(1), WIDE), NARROW, "a record past the wide limit falls back to the narrow cap");

    // Both direct and indirect dispatches can produce a later argument record,
    // whether annotated with a buffer-write mask or unflagged (conservative).
    const GENERATED: u64 = 0x300;
    let counter = (w.gpu + 0x200).to_le_bytes();
    let generated = (w.gpu + GENERATED).to_le_bytes();
    for flags in [0u64, Stream::DISPATCH_HAS_WRITE_MASK_BIT | Stream::DISPATCH_WRITE_BUF_BIT] {
        let indirect = |s: &mut Stream, offset, arguments: &[u8]| {
            let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments };
            s.indirect_with_flags(what, (w.handle, offset), 16, 1, Some((w.handle, 0x100)), WIDE, flags);
        };
        for indirect_writer in [false, true] {
            let words = memory.words();
            words[..3].copy_from_slice(&[1, 1, 1]);
            words[0x100 / 4] = 1;
            words[0x200 / 4] = 0;
            words[GENERATED as usize / 4..][..3].copy_from_slice(&[0, 1, 1]);
            let mut s = Stream::default();
            indirect(&mut s, 0, &counter);
            if indirect_writer {
                indirect(&mut s, 0, &generated);
            } else {
                s.dispatch_with_flags(pipeline.handle, pipeline.threads, (0, 0), &generated, [1, 1, 1], flags);
            }
            indirect(&mut s, GENERATED, &counter);
            let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
            assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
            assert_eq!(
                memory.words()[0x200 / 4],
                2,
                "clamping must read the arguments written by the GPU (flags {flags:#x}, indirect writer {indirect_writer})"
            );
        }
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// Indirect draws, clamped before their render pass: records of
/// draw-test.hlsl's triangle blended additively, so the target shows how
/// many ran: 2 of 4 by their count, then 3 indexed ones of 4.
#[cfg(macbox_dxc_metal)]
#[test]
fn indirect_draws_run_their_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_draws_run_their_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    // One, one, add: each draw adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for i in 0..4 {
        // Draws 16 bytes apart; indexed draws 20 bytes apart from 0x100.
        words[i * 4..i * 4 + 4].copy_from_slice(&[3, 1, 0, 0]);
        words[0x100 / 4 + i * 5..0x100 / 4 + i * 5 + 5].copy_from_slice(&[3, 1, 0, 0, 0]);
    }
    words[0x300 / 4] = 2;
    words[0x304 / 4] = 3;
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for (indexed, want) in [(false, [64u8, 128, 32, 128]), (true, [96, 191, 48, 191])] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        if indexed {
            let what = stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) };
            s.indirect(what, (w.handle, 0x100), 20, 4, Some((w.handle, 0x304)), 1 << 20);
        } else {
            s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 4, Some((w.handle, 0x300)), 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
        assert_eq!(wrong, 0, "indexed {indexed}: {wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The title's GPU heaps are physical pages the runtime maps one 64 KiB
/// view of a section at a time into a placeholder (`xmem::map`). Whether
/// Metal takes one wrap over two such views side by side, and the GPU reads
/// both through it: if so, a run of mapped pages can be one GPU range.
#[test]
fn two_adjacent_mapped_views_are_one_wrap() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("two_adjacent_mapped_views_are_one_wrap") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section, a placeholder split in two, a view in each half;
    // all ours.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), (k * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write.
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 ^ 0x5a5a_0000;
    }
    let one = m.wrap(base, 2 * PAGE);
    println!("one wrap over two mapped views: {}", if one.is_some() { "taken" } else { "refused" });
    if let Some(w) = one {
        // The GPU copies the last 4 KiB of each view into memory of ours.
        let out = Memory::new(PAGE);
        let o = m.wrap(out.at, out.len).expect("wrap the output");
        let mut s = Stream::default();
        s.copy((w.handle, (PAGE - 4096) as u64), (o.handle, 0), 4096);
        s.copy((w.handle, (2 * PAGE - 4096) as u64), (o.handle, 4096), 4096);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = out.words();
        let first = (PAGE - 4096) / 4;
        let second = (2 * PAGE - 4096) / 4;
        assert!((0..1024).all(|i| got[i] == words[first + i]), "the first view through the wrap");
        assert!((0..1024).all(|i| got[1024 + i] == words[second + i]), "the second view through the wrap");
        m.release(o.handle);
        m.release(w.handle);
    }
    // As the backend wraps them, a wrap per view; a range across both
    // takes a span over the two.
    for k in 0..2 {
        // SAFETY: inside our two views.
        memory::wrap(unsafe { base.add(k * PAGE) } as usize, PAGE);
    }
    let across = memory::translate(base as u64 + PAGE as u64 - 64, 128).expect("a span");
    assert!(across.left >= PAGE + 64, "the span holds both views: {} bytes left", across.left);
    memory::unwrap(base as usize, 2 * PAGE);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    assert!(one.is_some(), "Metal refused one wrap over two adjacent mapped views");
}

/// As [`two_adjacent_mapped_views_are_one_wrap`], with the views mapping
/// the section's pages out of order (page 1, then page 0), as the title
/// maps physical pages: one wrap over both must read each view's own page.
#[test]
fn a_wrap_over_views_of_pages_out_of_order_reads_each_page() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("a_wrap_over_views_of_pages_out_of_order_reads_each_page") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section of two pages; a placeholder split in two; view k
    // shows section page 1 - k.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), ((1 - k) * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write: view 0 holds 0xa..., view 1 0xb....
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < PAGE / 4 { 0xa000_0000 } else { 0xb000_0000 } | i as u32;
    }
    let w = m.wrap(base, 2 * PAGE).expect("one wrap over both views");
    let out = Memory::new(PAGE);
    let o = m.wrap(out.at, out.len).expect("wrap the output");
    let mut s = Stream::default();
    s.copy((w.handle, 0), (o.handle, 0), 4096);
    s.copy((w.handle, PAGE as u64), (o.handle, 4096), 4096);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let got = out.words();
    let (first, second) = (got[0], got[1024]);
    m.release(o.handle);
    m.release(w.handle);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    println!("first view read {first:#x}, second view read {second:#x}");
    assert_eq!(first, 0xa000_0000, "the first view's page through the wrap");
    assert_eq!(second, 0xb000_0000 | (PAGE / 4) as u32, "the second view's page through the wrap");
}

/// Title memory is reserved in large blocks and committed in parts. Metal
/// refuses a no-copy wrap over a reservation only partly committed (Wine
/// maps the rest with no access), which is why `memory` wraps each commit
/// on its own. If this starts to pass a wrap, whole reservations could be
/// wrapped instead.
#[test]
fn a_partly_committed_reservation_cannot_be_wrapped() {
    let Some(m) = bridge("a_partly_committed_reservation_cannot_be_wrapped") else { return };
    const LEN: usize = 4 << 20;
    // SAFETY: a fresh reservation of our own; its first MiB committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.cast(), 1 << 20, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    let wrapped = m.wrap(base, LEN);
    if let Some(w) = wrapped {
        m.release(w.handle);
    }
    // The committed part alone can be wrapped.
    let part = m.wrap(base, 1 << 20).expect("the committed MiB");
    m.release(part.handle);
    // SAFETY: our reservation, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(wrapped.is_none(), "Metal now wraps a partly committed reservation: whole reservations can be wrapped");
}

/// A title texture the title wrote itself is detiled into staging memory
/// and copied into its Metal texture; it is uploaded again only after its
/// memory changes, and at most once a frame.
#[test]
fn a_title_written_texture_is_uploaded_once_and_again_when_it_changes() {
    let Some(m) = bridge("a_title_written_texture_is_uploaded_once_and_again_when_it_changes") else { return };
    const RGBA8_UNORM: u32 = 28;
    let resource = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    // SAFETY: the texture's 64 x 64 x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 7 % 251) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    assert!(!t.target);
    let read_back = |t: &texture::MetalTexture, frame: u64| -> (bool, Vec<u8>) {
        let out = Memory::new(1 << 16);
        let w = m.wrap(out.at, out.len).unwrap();
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        let bytes = out.bytes()[..64 * 64 * 4].to_vec();
        m.release(w.handle);
        (s.commands() > 1, bytes)
    };
    let (uploaded, bytes) = read_back(&t, 1);
    assert!(uploaded, "the first use uploads");
    assert_eq!(bytes, texels.to_vec(), "the Metal texture holds the title's texels");
    assert_eq!(m.errors(), 0);
    let (again, _) = read_back(&t, 1);
    assert!(!again, "once a frame");
    let (unchanged, _) = read_back(&t, 2);
    assert!(!unchanged, "not again while the memory is the same");
    texels[256] ^= 0xff;
    let (changed, bytes) = read_back(&t, 3);
    assert!(changed, "again once the memory changed");
    assert_eq!(bytes, texels.to_vec());
}

/// Wine implements `MEM_WRITE_WATCH` by mapping untouched pages Mach
/// `VM_PROT_READ` even though `VirtualQuery` reports `PAGE_READWRITE`.
/// Wrapping them without lifting Mach `VM_PROT_WRITE` faults on GPU stores;
/// `m.wrap` must open them so untouched write-watch pages accept GPU writes.
#[test]
fn wrap_opens_write_watch_pages_for_gpu_writes() {
    let Some(m) = bridge("wrap_opens_write_watch_pages_for_gpu_writes") else { return };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 4 << 16;
    // SAFETY: fresh untouched write-watch allocation we own and release below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // Do NOT touch `base` from the CPU before wrapping!
    let w = m.wrap(base, LEN).expect("wrap write-watch allocation");
    let errors_before = m.errors();
    let mut s = Stream::default();
    s.fill(w.handle, 2 << 16, 1 << 16, 0x5a);
    let serial = m.submit(&mut s).expect("submit fill");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "GPU write to untouched write-watch page must not error");
    // SAFETY: GPU finished writing page 2.
    let written = unsafe { std::slice::from_raw_parts(base.add(2 << 16), 1 << 16) };
    assert!(written.iter().all(|&b| b == 0x5a), "expected 0x5a across filled page, got {:?}", &written[..8]);
    m.release(w.handle);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

#[test]
fn spatial_upscale_interpolates_the_active_input_region() {
    let Some(m) = bridge("spatial_upscale_interpolates_the_active_input_region") else { return };
    // The third source pixel is padding. It must never reach the output.
    let texture = |width, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width, height: 1, usage, storage: 0,
        ..Default::default()
    }).expect("RGBA8 texture");
    let src = texture(3, 1);
    let dst = texture(4, 2);
    let mut pixels = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
    m.texture_region(src.handle, true, (3, 1), pixels.as_mut_ptr(), 12);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut output = [0; 16];
    m.texture_region(dst.handle, false, (4, 1), output.as_mut_ptr(), 16);
    for (p, red) in output.chunks_exact(4).zip([0u8, 64, 191, 255]) {
        assert!(p[0].abs_diff(red) <= 1 && p[1..] == [0, 0, 255], "{p:?}");
    }
}

#[test]
fn spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint() {
    let Some(m) = bridge("spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint") else { return };
    let src = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: 2, height: 1, usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F texture");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 4, height: 1, usage: 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT texture");
    // Half-precision (0.0, 0.0, 0.0, 1.0) and (2.0, 1.0, 0.5, 1.0).
    let mut pixels: [u16; 8] = [0x0000, 0x0000, 0x0000, 0x3c00, 0x4000, 0x3c00, 0x3800, 0x3c00];
    m.texture_region(src.handle, true, (2, 1), pixels.as_mut_ptr().cast(), 16);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit rgb9e5 spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut packed = [0u32; 4];
    m.texture_region(dst.handle, false, (4, 1), packed.as_mut_ptr().cast(), 16);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let expected = [[0.0, 0.0, 0.0], [0.5, 0.25, 0.125], [1.5, 0.75, 0.375], [2.0, 1.0, 0.5]];
    for (w, want) in packed.into_iter().zip(expected) {
        let got = unpack(w);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 0.02, "got {got:?} want {want:?} raw={w:#x}");
        }
    }
}

#[test]
fn temporal_upscale_runs_metalfx_and_packs_rgb9e5() {
    let Some(m) = bridge("temporal_upscale_runs_metalfx_and_packs_rgb9e5") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR color (1.0, 0.5, 0.25, 1.0), constant depth 0.5, zero motion.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3c00, 0x3800, 0x3400, 0x3c00]);
    }
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    for (frame, jitter) in [(0usize, [0.0f32, 0.0]), (1, [0.25, -0.1667])] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(frame == 0) << 16);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            jitter,
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_unit_exposure_survives_inf_texel() {
    let Some(m) = bridge("temporal_upscale_unit_exposure_survives_inf_texel") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR gray (0.5) with one +Inf texel at (5, 5): with autoExposureEnabled=YES
    // MetalFX writes all zeros, whereas unit R16Float exposure (1.0) preserves the frame.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3800, 0x3800, 0x3800, 0x3c00]);
    }
    let inf_i = ((5 * in_w + 5) * 4) as usize;
    color_px[inf_i..inf_i + 3].copy_from_slice(&[0x7c00, 0x7c00, 0x7c00]);
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    let flags = 0x01u64 | 0x08 | 0x20 | (1u64 << 16);
    commands.temporal_upscale(
        color.handle,
        depth.handle,
        motion.handle,
        0,
        0,
        dst.handle,
        [in_w, in_h],
        [out_w, out_h],
        [in_w, in_h],
        [0.0, 0.0],
        [1.0, 1.0],
        1.0,
        0.0,
        [0.1, 1000.0, 60.0, 1.0 / 30.0],
        flags,
    );
    let serial = m.submit(&mut commands).expect("submit +Inf temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "+Inf temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale (+Inf) produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    for c in 0..3 {
        assert!(
            (center[c] - 0.5).abs() < 0.1,
            "+Inf texel blacked out MetalFX temporal output: center={center:?}"
        );
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_after_render_pass_with_depth32_stencil8() {
    let Some(m) = bridge("temporal_upscale_after_render_pass_with_depth32_stencil8") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::DEPTH32_FLOAT_STENCIL8, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private Depth32Float_Stencil8 depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h),
        usage: 1 | 2 | 16, storage: 0, ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    let errors_before = m.errors();
    let mut commands = Stream::default();
    // Clear color + motion + depth/stencil in a render pass so `rfence_armed` is
    // active right before `K_TEMPORAL_UPSCALE` splits into a dedicated retained CB.
    let clear = |tex| stream::Attachment { texture: tex, load: 1, store: 0, ..Default::default() };
    commands.pass(
        &[
            (clear(color.handle), [1.0, 0.5, 0.25, 1.0]),
            (clear(motion.handle), [0.0, 0.0, 0.0, 0.0]),
        ],
        Some((clear(depth.handle), 0.5)),
        Some((clear(depth.handle), 0)),
        (in_w, in_h),
        1,
        1,
    );
    commands.end_pass();
    // First temporal pass (mode 0, flags HDR | depthReversed | autoExposure | reset),
    // then a second temporal pass (reset=0), then a spatial pass (mode 1).
    for (i, mode) in [(0usize, 0u64), (1, 0), (2, 1)] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(i == 0) << 16) | (mode << 18);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            if i == 1 { [0.25, -0.1667] } else { [0.0, 0.0] },
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit render + temporal/spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "render + temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "render + temporal/spatial upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn f16_host_packed_fma_matches_software_within_ulp_bound() {
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "f16_host_packed_fma_matches_software_within_ulp_bound";
    let Some(m) = bridge(name) else { return };

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | u16::from(frac != 0);
        }
        let unbiased = exp - 127 + 15;
        if unbiased >= 31 {
            return sign | 0x7c00;
        }
        if unbiased <= 0 {
            if unbiased < -10 {
                return sign;
            }
            let mant = (frac | 0x80_0000) >> (1 - unbiased);
            return sign | ((mant + 0x1000) >> 13) as u16;
        }
        sign | ((unbiased as u16) << 10) | ((frac + 0x1000) >> 13) as u16
    }

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let s_lshl_b32 = |sdst: u8, src0: u32, src1: u32| 0x8F00_0000 | (sdst as u32) << 16 | src1 << 8 | src0;
    let vop1 = |op: u32, vdst: u8, src0: u32| 0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let vop3p = |op: u16, vdst: u8, src: [u16; 3]| -> [u32; 2] {
        [
            0xCC00_0000 | (op as u32) << 16 | (1 << 14) | u32::from(vdst),
            (3 << 27)
                | ((u32::from(src[2]) & 0x1FF) << 18)
                | ((u32::from(src[1]) & 0x1FF) << 9)
                | (u32::from(src[0]) & 0x1FF),
        ]
    };
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    // 32x chained v_pk_fma_f16(acc, 0.5, orig_x) -> converges to distinct 2*x per input
    // (avoiding collapse to a single constant while bounding per-step ULP error).
    let mut fp16_words = vec![
        s_mov_b32(5, 0x80),
        s_load_x4(8, 4, 0)[0],
        s_load_x4(8, 4, 0)[1],
        s_load_x4(12, 4, 32)[0],
        s_load_x4(12, 4, 32)[1],
        s_lshl_b32(20, 7, 128 + 5),
        vop2(0x25, 1, 0, 20),
        vop2(0x1A, 2, 1, 130),
        mubuf(0x0c, 2, 3, 8)[0],
        mubuf(0x0c, 2, 3, 8)[1],
        vop1(0x001, 4, 255),
        0x3800_3800u32,         // v4 = (0.5, 0.5)
        vop1(0x001, 5, 256 + 3), // v5 = orig_x (packed f16 pair)
    ];
    for _ in 0..32 {
        fp16_words.extend(vop3p(0x0E, 3, [256 + 3, 256 + 4, 256 + 5]));
    }
    fp16_words.extend(mubuf(0x1c, 2, 3, 12));
    fp16_words.push(0xBF81_0000);

    let fp16_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: fp16_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let f_ir = gdk_shader::ir::build(&fp16_native.code, false, 16).expect("fp16 ir");
    let f_st = gdk_shader::structure::structure(&f_ir).expect("fp16 st");
    let f_res = gdk_shader::resource::track(&f_ir, &fp16_native.layout, HwStage::Cs, Some(&f_st)).expect("fp16 res");
    let f_io = gdk_shader::io::raise(&f_ir, &fp16_native).expect("fp16 io");

    let build_dxil_fp16 = |f16_host: bool| -> Option<(ComputePipeline, usize)> {
        let opts = Options {
            host_wave32: true,
            narrow_waves: true,
            f16_host,
            ..Default::default()
        };
        let sh = emit::emit_with(&container_in, &fp16_native, &f_ir, &f_st, &f_io, &f_res, opts).expect("emit fp16");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
        let pipe = match m.compute_pipeline(&cont, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("fp16 DXIL pipeline failed (f16_host={f16_host}): {e}"),
        };
        Some((pipe, sh.dxil.len()))
    };
    let Some((p_soft, soft_bytes)) = build_dxil_fp16(false) else { return };
    let Some((p_host, host_bytes)) = build_dxil_fp16(true) else { return };

    const PAIRS: usize = 65_536;
    const PBYTES: usize = PAIRS * 4;
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let fp_in = m.new_buffer(PBYTES).expect("fp_in");
    let fp_soft = m.new_buffer(PBYTES).expect("fp_soft");
    let fp_host = m.new_buffer(PBYTES).expect("fp_host");
    // SAFETY: newly allocated shared buffer.
    let in_u16 = unsafe { std::slice::from_raw_parts_mut(fp_in.cpu as *mut u16, PAIRS * 2) };
    for (i, slot) in in_u16.iter_mut().enumerate() {
        *slot = f32_to_f16_bits(((i % 1024) as f32) * 0.005 - 2.0);
    }

    let ud_zeros = [0u8; 64];
    let run_fp16 = |pipe: ComputePipeline, out_gpu: u64| {
        // SAFETY: `heap` holds well over 2 Entries.
        unsafe {
            let e = heap.at.cast::<Entry>();
            e.add(0).write(Entry { gpu: fp_in.gpu, view: 0, metadata: PBYTES as u64 });
            e.add(1).write(Entry { gpu: out_gpu, view: 0, metadata: PBYTES as u64 });
        }
        let mut bs = Stream::default();
        bs.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), &ud_zeros, [(PAIRS / 32) as u32, 1, 1]);
        bs.barrier();
        let ser = m.submit(&mut bs).expect("submit fp16");
        assert!(m.wait(ser, Duration::from_secs(10)) >= ser);
    };
    run_fp16(p_soft, fp_soft.gpu);
    run_fp16(p_host, fp_host.gpu);

    // SAFETY: GPU finished both runs.
    let s_u16 = unsafe { std::slice::from_raw_parts(fp_soft.cpu as *const u16, PAIRS * 2) };
    let h_u16 = unsafe { std::slice::from_raw_parts(fp_host.cpu as *const u16, PAIRS * 2) };
    let distinct: std::collections::HashSet<u16> = h_u16[..1024].iter().copied().collect();
    assert!(distinct.len() > 256, "expected varied FP16 outputs, got only {} distinct values", distinct.len());
    let max_ulp_host = s_u16.iter().zip(h_u16.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    println!("packed FP16 (32x v_pk_fma_f16): soft={soft_bytes}B host={host_bytes}B distinct={} max_ulp={max_ulp_host}", distinct.len());
    assert!(max_ulp_host <= 2, "f16_host ULP delta too high: {max_ulp_host}");
    assert!(host_bytes < soft_bytes, "host FP16 DXIL ({host_bytes}B) should be smaller than soft ({soft_bytes}B)");

    for h in [p_soft.handle, p_host.handle, fp_in.handle, fp_soft.handle, fp_host.handle, wh.handle] {
        m.release(h);
    }
}

/// Regression test for `v_med3_f32` followed by a float-only consumer under
/// `MACBOX_FAST_MATH=1`: RDNA2 defines `v_med3_f32` with any NaN operand as
/// `min(a, b, c)` (so `clamp(NaN, 0.0, 65504.0)` yields `0.0`), not `65504.0`.
#[cfg(macbox_dxc_metal)]
#[test]
fn med3_with_float_consumer_sanitizes_nan_under_fast_math() {
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "med3_with_float_consumer_sanitizes_nan_under_fast_math";
    let Some(m) = bridge(name) else { return };

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let vop3 = |op: u32, vdst: u8, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | u32::from(vdst),
            (s0 & 0x1FF) | ((s1 & 0x1FF) << 9) | ((s2 & 0x1FF) << 18),
        ]
    };
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    // Each lane `tid` reads 4 dwords `(a, b, c, _)` from SRV at `tid * 16`,
    // runs `v_med3_f32 v3, v3, v4, v5`, feeds it to a float-only consumer
    // (`v_add_f32 v3, 0, v3`), and stores `v3` to UAV at `tid * 4`.
    let mut words = vec![
        s_mov_b32(5, 0x80),
        s_load_x4(8, 4, 0)[0],
        s_load_x4(8, 4, 0)[1],
        s_load_x4(12, 4, 32)[0],
        s_load_x4(12, 4, 32)[1],
        vop2(0x1A, 1, 0, 128 + 4), // v1 = tid << 4 (16 bytes/lane)
        vop2(0x1A, 2, 0, 128 + 2), // v2 = tid << 2 (4 bytes/lane)
        mubuf(0x0f, 1, 3, 8)[0],   // buffer_load_dwordx4 v[3:6], v1, s[8:11], 0 offen
        mubuf(0x0f, 1, 3, 8)[1],
        vop3(0x157, 3, 256 + 3, 256 + 4, 256 + 5)[0], // v_med3_f32 v3, v3, v4, v5
        vop3(0x157, 3, 256 + 3, 256 + 4, 256 + 5)[1],
        vop2(0x03, 3, 3, 128),     // v_add_f32 v3, 0, v3 (float-only consumer!)
    ];
    words.extend(mubuf(0x1c, 2, 3, 12)); // buffer_store_dword v3, v2, s[12:15], 0 offen
    words.push(0xBF81_0000);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ir = gdk_shader::ir::build(&native.code, false, 16).expect("med3 ir");
    let st = gdk_shader::structure::structure(&ir).expect("med3 st");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("med3 res");
    let io = gdk_shader::io::raise(&ir, &native).expect("med3 io");
    let opts = Options {
        host_wave32: true,
        narrow_waves: true,
        fast_math: true,
        fast_flush: true,
        ..Default::default()
    };
    let sh = emit::emit_with(&container_in, &native, &ir, &st, &io, &res, opts).expect("emit med3");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
    let pipe = match m.compute_pipeline(&cont, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("med3 pipeline failed: {e}"),
    };

    let f = f32::to_bits;
    let nan = f32::NAN.to_bits();
    let max_hdr = f(65504.0);
    let cases: &[([u32; 4], Option<f32>)] = &[
        // All 6 permutations of (0.0, 65504.0, NaN): RDNA2 returns 0.0 (NOT 65504.0).
        ([f(0.0), max_hdr, nan, 0], Some(0.0)),
        ([max_hdr, f(0.0), nan, 0], Some(0.0)),
        ([nan, max_hdr, f(0.0), 0], Some(0.0)),
        ([max_hdr, nan, f(0.0), 0], Some(0.0)),
        ([f(0.0), nan, max_hdr, 0], Some(0.0)),
        ([nan, f(0.0), max_hdr, 0], Some(0.0)),
        // Two NaNs: sole non-NaN operand.
        ([nan, f(5.0), nan, 0], Some(5.0)),
        ([nan, nan, f(-2.0), 0], Some(-2.0)),
        ([f(7.0), nan, nan, 0], Some(7.0)),
        // Three NaNs: NaN.
        ([nan, nan, nan, 0], None),
        // Normal medians.
        ([f(1.0), f(2.0), f(3.0), 0], Some(2.0)),
        ([max_hdr, f(0.0), f(42.0), 0], Some(42.0)),
    ];

    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let in_buf = m.new_buffer(32 * 16).expect("in_buf");
    let out_buf = m.new_buffer(32 * 4).expect("out_buf");
    // SAFETY: newly allocated shared buffer.
    let in_words = unsafe { std::slice::from_raw_parts_mut(in_buf.cpu as *mut u32, 32 * 4) };
    for (i, &(c, _)) in cases.iter().enumerate() {
        in_words[i * 4..i * 4 + 4].copy_from_slice(&c);
    }
    // SAFETY: `heap` holds well over 2 Entries.
    unsafe {
        let e = heap.at.cast::<Entry>();
        e.add(0).write(Entry { gpu: in_buf.gpu, view: 0, metadata: (32 * 16) as u64 });
        e.add(1).write(Entry { gpu: out_buf.gpu, view: 0, metadata: (32 * 4) as u64 });
    }
    let mut s = Stream::default();
    s.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), &[0u8; 64], [1, 1, 1]);
    s.barrier();
    let ser = m.submit(&mut s).expect("submit med3");
    assert!(m.wait(ser, Duration::from_secs(5)) >= ser);

    // SAFETY: GPU finished.
    let out_words = unsafe { std::slice::from_raw_parts(out_buf.cpu as *const u32, cases.len()) };
    for (i, (&(inp, expect), &got)) in cases.iter().zip(out_words.iter()).enumerate() {
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert_eq!(
                got_f,
                want,
                "case {i}: v_med3_f32({:?}, {:?}, {:?}) + 0.0 = {got_f} ({got:#010x}), want {want}",
                f32::from_bits(inp[0]),
                f32::from_bits(inp[1]),
                f32::from_bits(inp[2]),
            ),
            None => assert!(got_f.is_nan(), "case {i}: expected NaN, got {got_f}"),
        }
    }
    for h in [pipe.handle, in_buf.handle, out_buf.handle, wh.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Constants { dwords: 4 },
            register: 0,
            space: 0,
            visibility: Visibility::Pixel,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 4, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("msaa pipeline: {e}"),
    };
    // 4x MSAA private render target (MTLTextureType2DMultisample = 4).
    let msaa = m
        .texture(TextureArgs {
            kind: 4,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 4,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("4x MSAA texture");
    // Case A: direct RenderTarget resolve destination.
    let dst_rt = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("direct resolve dst");
    // Case B: non-RenderTarget resolve destination (tests temp RT + blit fallback,
    // and also confirms the first resolve preserved the MSAA source).
    let dst_srv = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1,
            storage: 2,
            ..Default::default()
        })
        .expect("non-RT resolve dst");
    let out_a = Memory::new(1 << 16);
    let out_b = Memory::new(1 << 16);
    let wa = m.wrap(out_a.at, out_a.len).unwrap();
    let wb = m.wrap(out_b.at, out_b.len).unwrap();
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let att = stream::Attachment { texture: msaa.handle, load: 1, ..Default::default() };
    s.pass(&[(att, [0.0; 4])], None, None, (32, 32), 4, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 32, 32]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    s.barrier();
    s.resolve(msaa.handle, 0, 0, dst_rt.handle, 0, 0, RGBA8_UNORM, false);
    s.resolve(msaa.handle, 0, 0, dst_srv.handle, 0, 0, RGBA8_UNORM, false);
    s.barrier();
    s.download(dst_rt.handle, 0, 0, [0; 3], [32, 32, 1], wa.handle, 0, 256, 256 * 32);
    s.download(dst_srv.handle, 0, 0, [0; 3], [32, 32, 1], wb.handle, 0, 256, 256 * 32);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU did not finish");
    assert_eq!(m.errors(), 0, "MSAA resolve caused a Metal error");
    for (label, mem) in [("direct RT", &out_a), ("non-RT fallback", &out_b)] {
        let px = &mem.bytes()[0..4];
        assert!(
            px[0].abs_diff(64) <= 1 && px[1].abs_diff(128) <= 1 && px[2].abs_diff(191) <= 1 && px[3] == 255,
            "{label} resolved pixel mismatch: {px:?}"
        );
    }
    for h in [wa.handle, wb.handle, msaa.handle, dst_rt.handle, dst_srv.handle, pipeline.handle] {
        m.release(h);
    }
}

fn fg_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007f_ffff) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn fg_f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
    }
}

#[test]
fn metalfx_frame_interpolator_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_works") else { return };
    const W: u32 = 640;
    const H: u32 = 360;

    let make_tex = |format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(W),
            height: u64::from(H),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG test texture")
    };

    let prev_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let curr_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let out_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 2 | 4);
    let depth_t = make_tex(format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(format::mtl::RG16_FLOAT, 1);
    let ui_t = make_tex(format::mtl::RGBA8_UNORM, 1);

    let c_row = u64::from(W) * 8;
    let c_img = c_row * u64::from(H);
    let d_row = u64::from(W) * 4;
    let d_img = d_row * u64::from(H);
    let m_row = u64::from(W) * 4;
    let m_img = m_row * u64::from(H);
    let u_row = u64::from(W) * 4;
    let u_img = u_row * u64::from(H);

    let up_prev = m.new_buffer(c_img as usize).expect("up_prev");
    let up_curr = m.new_buffer(c_img as usize).expect("up_curr");
    let up_d = m.new_buffer(d_img as usize).expect("up_d");
    let up_m = m.new_buffer(m_img as usize).expect("up_m");
    let up_u = m.new_buffer(u_img as usize).expect("up_u");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    // Static crisp UI marker at [512..528) x [52..68) (magenta).
    // SAFETY: `up_u` is a fresh shared Metal buffer of `u_img` bytes.
    let u_s = unsafe { std::slice::from_raw_parts_mut(up_u.cpu as *mut u8, u_img as usize) };
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            if (512..528).contains(&x) && (52..68).contains(&y) {
                u_s[i..i + 4].copy_from_slice(&[255, 0, 255, 255]);
            } else {
                u_s[i..i + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let mut init_s = Stream::default();
    init_s.upload(up_u.handle, 0, u_row, u_img, ui_t.handle, 0, 0, [0; 3], [W, H, 1]);
    let s0 = m.submit(&mut init_s).expect("upload ui");
    assert!(m.wait(s0, Duration::from_secs(5)) >= s0);

    let errors_before = m.errors();
    let bg_h = fg_f32_to_f16(0.05);
    let fg_h = fg_f32_to_f16(0.95);
    let one_h = fg_f32_to_f16(1.0);
    let zero_h = fg_f32_to_f16(0.0);
    let mv_dx = fg_f32_to_f16(-24.0);

    // 4 continuous frames: x0 = 120, 144, 168, 192 (step +24 px/frame).
    // On frame 3: prev=[168..248) center 207.5, curr=[192..272) center 231.5, midpoint=219.5.
    for frame in 0u32..4 {
        let prev_x0 = if frame == 0 { 120 } else { 120 + (frame - 1) * 24 };
        let curr_x0 = 120 + frame * 24;
        // SAFETY: previous submit completed via `m.wait`.
        let prev_s = unsafe { std::slice::from_raw_parts_mut(up_prev.cpu as *mut u16, (c_img / 2) as usize) };
        let curr_s = unsafe { std::slice::from_raw_parts_mut(up_curr.cpu as *mut u16, (c_img / 2) as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(up_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(up_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let in_prev = x >= prev_x0 && x < prev_x0 + 80 && (120..240).contains(&y);
                let in_curr = x >= curr_x0 && x < curr_x0 + 80 && (120..240).contains(&y);
                if in_prev {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                } else {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                }
                if in_curr {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                    d_s[i] = 0.8;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                    d_s[i] = 0.1;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(up_prev.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_curr.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: ui_t.handle,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 1000.0,
            fov_deg: 60.0,
            aspect_ratio: W as f32 / H as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [W, H, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during MTLFXFrameInterpolator");

    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u16, (c_img / 2) as usize) };
    let sample = |x: u32, y: u32| -> [f32; 3] {
        let i = (y * W + x) as usize * 4;
        [fg_f16_to_f32(out[i]), fg_f16_to_f32(out[i + 1]), fg_f16_to_f32(out[i + 2])]
    };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 150..290 {
        let c = sample(x, 180);
        assert!(c.iter().all(|v| v.is_finite()), "NaN/Inf in interpolated row at x={x}: {c:?}");
        let w = (f64::from(c[0]) + f64::from(c[1])) * 0.5 - 0.1;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "interpolated bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    // On macOS 26+ (MTLFXFrameInterpolator active), centroid sits at ~219.5;
    // on older macOS (blit copy fallback), curr_t sits at ~231.5.
    assert!(
        (213.0..=233.0).contains(&centroid),
        "unexpected interpolated/fallback centroid: {centroid:.2}"
    );
    let bg_px = sample(40, 40);
    assert!(bg_px[0] < 0.2 && bg_px[1] < 0.2 && bg_px[2] < 0.2, "bg_px={bg_px:?}");
    // When MetalFX FG ran (centroid near 219.5), the static UI marker is composited crisp.
    if centroid < 226.0 {
        let ui_px = sample(520, 60);
        assert!(
            ui_px[0] > 0.8 && ui_px[1] < 0.2 && ui_px[2] > 0.8,
            "UI overlay pixel expected crisp magenta, got {ui_px:?}"
        );
    }

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle, ui_t.handle,
        up_prev.handle, up_curr.handle, up_d.handle, up_m.handle, up_u.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_temporal_to_interpolator_chain_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_temporal_to_interpolator_chain_works") else { return };
    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 640;
    const OH: u32 = 360;

    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("chain test texture")
    };

    let color_in = make_tex(IW, IH, format::mtl::RGBA8_UNORM, 1 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);
    let up_prev = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let up_curr = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let fg_out = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);

    let c_row = u64::from(IW) * 4;
    let c_img = c_row * u64::from(IH);
    let d_row = u64::from(IW) * 4;
    let d_img = d_row * u64::from(IH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);
    let o_row = u64::from(OW) * 4;
    let o_img = o_row * u64::from(OH);

    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_d = m.new_buffer(d_img as usize).expect("stg_d");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(o_img as usize).expect("rb_o");

    let errors_before = m.errors();
    let zero_h = fg_f32_to_f16(0.0);
    // Box moves +12 px/frame at 320x180 (+24 px at 640x360).
    let mv_dx = fg_f32_to_f16(-12.0);
    let mut prev_h = up_prev.handle;
    let mut curr_h = up_curr.handle;

    for frame in 0..4u32 {
        let bx0 = 60 + frame * 12;
        let bx1 = bx0 + 40;
        // SAFETY: previous submit completed via `m.wait`.
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..IH {
            for x in 0..IW {
                let i = (y * IW + x) as usize;
                let inside = x >= bx0 && x < bx1 && (60..120).contains(&y);
                if inside {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[240, 240, 20, 255]);
                    d_s[i] = 0.85;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[12, 12, 12, 255]);
                    d_s[i] = 0.10;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(stg_c.handle, 0, c_row, c_img, color_in.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        // Stage 1: MTLFXTemporalScaler upscales 320x180 -> 640x360 into `curr_h` (scale=1.0 in input px).
        let tflags = 0x08u64 | 0x20 | (u64::from(frame == 0) << 16);
        s.temporal_upscale(
            color_in.handle,
            depth_t.handle,
            motion_t.handle,
            0,
            0,
            curr_h,
            [IW, IH],
            [OW, OH],
            [IW, IH],
            [0.0, 0.0],
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 60.0],
            tflags,
        );
        // Stage 2: MTLFXFrameInterpolator interpolates prev_h -> curr_h at 640x360 using 320x180 depth+MV
        // with input-pixel motion_scale = [1.0, 1.0] (NOT [2.0, 2.0]).
        if frame >= 1 {
            s.metalfx_interpolate(&MetalfxInterpolate {
                color: curr_h,
                prev_color: prev_h,
                depth: depth_t.handle,
                motion: motion_t.handle,
                ui: 0,
                output: fg_out.handle,
                motion_scale: [1.0, 1.0],
                jitter: [0.0, 0.0],
                delta_time: 1.0 / 60.0,
                near_plane: 0.1,
                far_plane: 1000.0,
                fov_deg: 60.0,
                aspect_ratio: OW as f32 / OH as f32,
                reset_history: frame == 1,
                depth_reversed: true,
                ui_composited: false,
            });
        }
        if frame == 3 {
            s.download(fg_out.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, o_row, o_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("chain frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "chain frame {frame} timed out");
        std::mem::swap(&mut prev_h, &mut curr_h);
    }
    assert_eq!(m.errors(), errors_before, "Metal error during temporal->interpolator chain");

    // Frame 2 box at 640x360: [168..248) center 207.5; frame 3: [192..272) center 231.5 -> midpoint 219.5.
    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, o_img as usize) };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 140..300u32 {
        let i = (180 * OW + x) as usize * 4;
        let r = f64::from(out[i]) / 255.0;
        let g = f64::from(out[i + 1]) / 255.0;
        let w = (r + g) * 0.5 - 0.15;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "chained temporal->FG bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    println!("MTLFXTemporalScaler->MTLFXFrameInterpolator chain centroid={centroid:.2} (expected ~219.5)");
    assert!(
        (218.0..=233.0).contains(&centroid),
        "chained temporal->FG midpoint expected near 219.5 (or ~231.5 on pre-macOS 26 fallback), got {centroid:.2}"
    );

    for h in [
        color_in.handle, depth_t.handle, motion_t.handle, up_prev.handle, up_curr.handle, fg_out.handle,
        stg_c.handle, stg_d.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_frame_interpolator_sanitizes_sentinel_motion_vectors() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_sanitizes_sentinel_motion_vectors") else { return };
    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 480;
    const OH: u32 = 270;

    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG sentinel test texture")
    };

    let prev_t = make_tex(OW, OH, format::mtl::BGRA8_UNORM, 1 | 4);
    let curr_t = make_tex(OW, OH, format::mtl::BGRA8_UNORM, 1 | 4);
    let out_t = make_tex(OW, OH, format::mtl::BGRA8_UNORM, 1 | 2 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::DEPTH32_FLOAT_STENCIL8, 1 | 4);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);

    let c_row = u64::from(OW) * 4;
    let c_img = c_row * u64::from(OH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);

    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    // Dark (5) top-left corner + bright (200) scene with -10000.0 sentinel motion vectors:
    // without sanitization MTLFXFrameInterpolator clamps to (0, 0) and turns center dark (5).
    // SAFETY: newly allocated shared buffers of `c_img` and `m_img` bytes.
    let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
    for y in 0..OH {
        for x in 0..OW {
            let i = ((y * OW + x) * 4) as usize;
            let v = if x < 30 && y < 30 { 5u8 } else { 200u8 };
            c_s[i..i + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let sentinel = fg_f32_to_f16(-10000.0);
    // SAFETY: `stg_m` holds `m_img / 2` half-float values.
    let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
    m_s.fill(sentinel);

    let errors_before = m.errors();
    for frame in 0..3u32 {
        let mut s = Stream::default();
        if frame == 0 {
            let clear = stream::Attachment { texture: depth_t.handle, load: 1, store: 0, ..Default::default() };
            s.pass(&[], Some((clear, 0.0)), Some((clear, 0)), (IW, IH), 1, 1);
            s.end_pass();
            s.upload(stg_c.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
            s.upload(stg_c.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
            s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
            s.barrier();
        }
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: 0,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 1000.0,
            fov_deg: 60.0,
            aspect_ratio: OW as f32 / OH as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 2 {
            s.download(out_t.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("sentinel fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "sentinel fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during sentinel-MV FG test");

    // SAFETY: frame 2 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, c_img as usize) };
    let center = out[((OH / 2) * OW + (OW / 2)) as usize * 4];
    let corner = out[(10 * OW + 10) as usize * 4];
    assert!(
        center > 170,
        "sentinel -10000 MVs clamped interpolated center to dark corner: center={center} corner={corner}"
    );
    assert!(corner < 25, "expected dark top-left reference corner, got {corner}");

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle,
        stg_c.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_frame_interpolator_inpaints_moving_light_sentinel_mvs() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_inpaints_moving_light_sentinel_mvs") else { return };
    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 480;
    const OH: u32 = 270;

    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG moving-light test texture")
    };

    let prev_t = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 4);
    let curr_t = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 4);
    let out_t = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);

    let c_row = u64::from(OW) * 4;
    let c_img = c_row * u64::from(OH);
    let d_row = u64::from(IW) * 4;
    let d_img = d_row * u64::from(IH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);

    let stg_p = m.new_buffer(c_img as usize).expect("stg_p");
    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_d = m.new_buffer(d_img as usize).expect("stg_d");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    let errors_before = m.errors();
    let spd7 = 24.0f32;
    let spdo = spd7 * 1.5;
    let sentinel = fg_f32_to_f16(-10000.0);
    let mv_car = fg_f32_to_f16(-spd7);
    let zero_h = fg_f32_to_f16(0.0);

    // Moving dark vehicle with two bright taillights whose pixels hold -10000 sentinel MVs:
    // zeroing those MVs causes MTLFXFrameInterpolator to drop/blink the lights, whereas
    // closest-depth neighbor inpainting preserves full light energy at the midpoint.
    for frame in 0..4u16 {
        let px_c = 100.0 + f32::from(frame.saturating_sub(1)) * spdo;
        let cx_c = 100.0 + f32::from(frame) * spdo;
        let cy_c = 135.0f32;
        // SAFETY: previous submit completed via `m.wait`.
        let p_s = unsafe { std::slice::from_raw_parts_mut(stg_p.cpu as *mut u8, c_img as usize) };
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..OH {
            for x in 0..OW {
                let i = ((y * OW + x) * 4) as usize;
                let car_p = (x as f32 - px_c).abs() < 20.0 && (y as f32 - cy_c).abs() < 12.0;
                let lt_p = (x as f32 - (px_c - 14.0)).hypot(y as f32 - cy_c) <= 4.5
                    || (x as f32 - (px_c + 14.0)).hypot(y as f32 - cy_c) <= 4.5;
                let vp = if lt_p { 255u8 } else if car_p { 20 } else { 12 };
                p_s[i..i + 4].copy_from_slice(&[vp, vp / 4, vp / 5, 255]);

                let car_c = (x as f32 - cx_c).abs() < 20.0 && (y as f32 - cy_c).abs() < 12.0;
                let lt_c = (x as f32 - (cx_c - 14.0)).hypot(y as f32 - cy_c) <= 4.5
                    || (x as f32 - (cx_c + 14.0)).hypot(y as f32 - cy_c) <= 4.5;
                let vc = if lt_c { 255u8 } else if car_c { 20 } else { 12 };
                c_s[i..i + 4].copy_from_slice(&[vc, vc / 4, vc / 5, 255]);
            }
        }
        let cx7 = cx_c / 1.5;
        let cy7 = cy_c / 1.5;
        for y in 0..IH {
            for x in 0..IW {
                let i = (y * IW + x) as usize;
                let car = (x as f32 - cx7).abs() < 13.0 && (y as f32 - cy7).abs() < 8.0;
                let lt = (x as f32 - (cx7 - 9.3)).hypot(y as f32 - cy7) <= 3.0
                    || (x as f32 - (cx7 + 9.3)).hypot(y as f32 - cy7) <= 3.0;
                d_s[i] = if car || lt { 0.02 } else { 0.004 };
                m_s[i * 2] = if lt {
                    sentinel
                } else if car && frame > 0 {
                    mv_car
                } else {
                    zero_h
                };
                m_s[i * 2 + 1] = zero_h;
            }
        }
        let mut s = Stream::default();
        s.upload(stg_p.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
        s.upload(stg_c.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: 0,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 15.0,
            near_plane: 0.05,
            far_plane: 10000.0,
            fov_deg: 50.0,
            aspect_ratio: OW as f32 / OH as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("moving-light fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "moving-light fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during moving-light sentinel FG test");

    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, c_img as usize) };
    let curr = unsafe { std::slice::from_raw_parts(stg_c.cpu as *const u8, c_img as usize) };
    let (mut bright_out, mut bright_curr) = (0u32, 0u32);
    for y in 110..160 {
        for x in 100..300 {
            let i = ((y * OW + x) * 4) as usize;
            if out[i] > 150 { bright_out += 1; }
            if curr[i] > 150 { bright_curr += 1; }
        }
    }
    assert!(
        bright_curr >= 100 && bright_out * 100 >= bright_curr * 85,
        "moving lights with sentinel MVs lost brightness in interpolated frame: out={bright_out} curr={bright_curr}"
    );

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle,
        stg_p.handle, stg_c.handle, stg_d.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_frame_interpolator_guards_border_exit_occlusion_and_preserves_pan() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_guards_border_exit_occlusion_and_preserves_pan") else { return };

    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 480;
    const OH: u32 = 270;
    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG border-exit test texture")
    };

    let prev_t = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 4);
    let curr_t = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 4);
    let out_t = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);

    let c_row = u64::from(OW) * 4;
    let c_img = c_row * u64::from(OH);
    let d_row = u64::from(IW) * 4;
    let d_img = d_row * u64::from(IH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);

    let stg_p = m.new_buffer(c_img as usize).expect("stg_p");
    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_d = m.new_buffer(d_img as usize).expect("stg_d");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    let errors_before = m.errors();
    let zero_h = fg_f32_to_f16(0.0);

    // Part A: stationary foreground bar above a fast perspective-expanding background
    // with bottom vignette. Without border-exit MV attenuation, MTLFXFrameInterpolator
    // falls back to prev(p + 0.5*mv) once p - 0.5*mv exits the bottom edge, duplicating
    // the foreground bar and creating a hard horizontal brightness seam across the frame.
    for frame in 0..4u16 {
        // SAFETY: previous submit completed via `m.wait`.
        let p_s = unsafe { std::slice::from_raw_parts_mut(stg_p.cpu as *mut u8, c_img as usize) };
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..OH {
            let vig = if y > 215 {
                (1.0f32 - (y - 215) as f32 / 55.0 * 0.75).max(0.25)
            } else {
                1.0
            };
            let bg = (80.0 * vig) as u8;
            for x in 0..OW {
                let i = ((y * OW + x) * 4) as usize;
                let px = if (212..225).contains(&y) && (150..330).contains(&x) {
                    [250u8, 20, 20, 255]
                } else {
                    [bg, bg, bg, 255]
                };
                p_s[i..i + 4].copy_from_slice(&px);
                c_s[i..i + 4].copy_from_slice(&px);
            }
        }
        for y in 0..IH {
            for x in 0..IW {
                let i = (y * IW + x) as usize;
                if (141..150).contains(&y) && (100..220).contains(&x) {
                    d_s[i] = 0.025;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    let dy_h = (y as f32 - 70.0).max(1.0);
                    let dx_h = x as f32 - 160.0;
                    let z_m = 4.2 * (110.0 / dy_h);
                    d_s[i] = 0.1 / z_m;
                    let frac = if y > 70 { 0.42 * (dy_h / 110.0) } else { 0.0 };
                    m_s[i * 2] = fg_f32_to_f16(-dx_h * frac);
                    m_s[i * 2 + 1] = fg_f32_to_f16(-dy_h * frac);
                }
            }
        }
        let mut s = Stream::default();
        s.upload(stg_p.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
        s.upload(stg_c.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: 0,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 10000.0,
            fov_deg: 60.0,
            aspect_ratio: OW as f32 / OH as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("border-exit fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "border-exit fg frame {frame} timed out");
    }

    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, c_img as usize) };
    let mut ghost_red = 0u32;
    for y in 230..OH {
        let i = ((y * OW + 240) * 4) as usize;
        if out[i] > 100 && out[i] > out[i + 1].saturating_add(40) {
            ghost_red += 1;
        }
    }
    let mut max_seam = 0i32;
    for y in 226..(OH - 1) {
        let a = i32::from(out[((y * OW + 60) * 4) as usize]);
        let b = i32::from(out[(((y - 1) * OW + 60) * 4) as usize]);
        max_seam = max_seam.max((a - b).abs());
    }
    assert_eq!(ghost_red, 0, "border-exit foreground object duplicated into bottom strip");
    assert!(max_seam <= 4, "border-exit horizontal seam remained on vignetted background: jump={max_seam}");

    // Part B: uniform horizontal camera pan must stay unattenuated at the exiting border.
    let pan_mv = fg_f32_to_f16(12.0);
    for frame in 0..4u16 {
        // SAFETY: previous submit completed via `m.wait`.
        let p_s = unsafe { std::slice::from_raw_parts_mut(stg_p.cpu as *mut u8, c_img as usize) };
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..OH {
            for x in 0..OW {
                let i = ((y * OW + x) * 4) as usize;
                let pv = (128.0 + 80.0 * ((x as f32 + f32::from(frame) * 18.0) * 0.08).sin()) as u8;
                let cv = (128.0 + 80.0 * ((x as f32 + f32::from(frame + 1) * 18.0) * 0.08).sin()) as u8;
                p_s[i..i + 4].copy_from_slice(&[pv, pv, pv, 255]);
                c_s[i..i + 4].copy_from_slice(&[cv, cv, cv, 255]);
            }
        }
        d_s.fill(0.02);
        for i in 0..(IW * IH) as usize {
            m_s[i * 2] = pan_mv;
            m_s[i * 2 + 1] = zero_h;
        }
        let mut s = Stream::default();
        s.upload(stg_p.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
        s.upload(stg_c.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [OW, OH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: 0,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 10000.0,
            fov_deg: 60.0,
            aspect_ratio: OW as f32 / OH as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("uniform-pan fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "uniform-pan fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during border-exit FG test");

    // SAFETY: frame 3 download completed.
    let out_pan = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, c_img as usize) };
    let mut pan_err = 0.0f32;
    for x in 0..16u32 {
        let gt = 128.0 + 80.0 * ((x as f32 + 3.5 * 18.0) * 0.08).sin();
        let got = f32::from(out_pan[((135 * OW + x) * 4) as usize]);
        pan_err += (got - gt).abs();
    }
    let pan_l1 = pan_err / 16.0;
    assert!(pan_l1 < 10.0, "uniform camera pan degraded at exiting border: L1={pan_l1:.2}");

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle,
        stg_p.handle, stg_c.handle, stg_d.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

fn held_segment(waits: Vec<crate::hold::ValueWait>, done: u64, value: u64) -> std::sync::Arc<crate::list::metal::Segment> {
    let mut segment = crate::list::metal::Segment::default();
    segment.waits = waits;
    segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
    std::sync::Arc::new(segment)
}

fn wait_for_word(at: u64, value: u64) {
    let start = Instant::now();
    // SAFETY: a word of the test's own memory, written by the completion thread.
    while unsafe { (at as *const u64).read_volatile() } != value {
        assert!(start.elapsed() < Duration::from_secs(5), "the held work's write never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_cpu_signal_runs_work_held_behind_its_fence_at_once() {
    use crate::object::{HRESULT, S_OK, This, slot};
    let Some(_m) = bridge("a_cpu_signal_runs_work_held_behind_its_fence_at_once") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
    let queue = memory.at as usize + 0x100;
    queue::wait(queue as This, fence, 1);
    queue::hold(queue, held_segment(Vec::new(), done, 7));
    assert!(queue::holds(queue), "nothing held behind the fence wait");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    assert!(!queue::holds(queue), "the CPU Signal left the work held");
    wait_for_word(done, 7);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[test]
fn work_held_behind_a_title_store_runs_soon_with_no_call() {
    let Some(_m) = bridge("work_held_behind_a_title_store_runs_soon_with_no_call") else { return };
    let memory = Memory::new(1 << 16);
    let flag = memory.at as u64;
    let done = flag + 64;
    let queue = memory.at as usize + 0x200;
    for round in 1..=3u64 {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL.
        let wait = crate::hold::ValueWait { address: flag, bytes: 8, comparison: 7, reference: round, mask: u64::MAX };
        queue::hold(queue, held_segment(vec![wait], done, round));
        assert!(queue::holds(queue), "round {round}: nothing held behind the memory wait");
        // SAFETY: a word of the test's own memory, as a title's CPU store.
        unsafe { (flag as *mut u64).write_volatile(round) };
        let start = Instant::now();
        while queue::holds(queue) {
            assert!(start.elapsed() < Duration::from_millis(20), "round {round}: held {:?} after the store", start.elapsed());
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_for_word(done, round);
    }
}

/// The depth plane of a combined depth-stencil texture moves to and from a
/// buffer, as a copy between D32_FLOAT_S8X24 and D32_FLOAT bounces it
/// (`list::metal`, `copy_region_inner`): a cleared depth comes back out of a
/// depth texture it was copied into.
#[test]
fn a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer() {
    let Some(m) = bridge("a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer") else {
        return;
    };
    let (w, h) = (64u32, 32u32);
    let depth_texture = |format| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
    };
    let ds = depth_texture(format::mtl::DEPTH32_FLOAT_STENCIL8).expect("Depth32Float_Stencil8");
    let d = depth_texture(format::mtl::DEPTH32_FLOAT).expect("Depth32Float");
    let memory = Memory::new(1 << 20);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let (row, image) = (u64::from(w) * 4, u64::from(w) * 4 * u64::from(h));
    const BACK: u64 = 0x8_0000;

    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    s.pass(&[], Some((clear(ds.handle), 0.75)), Some((clear(ds.handle), 0x5a)), (w, h), 1, 1);
    s.end_pass();
    s.barrier();
    s.download(ds.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, 0, row, image);
    s.barrier();
    s.upload(wrapped.handle, 0, row, image, d.handle, 0, 0, [0; 3], [w, h, 1]);
    s.barrier();
    s.download(d.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, BACK, row, image);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "the depth-plane copies made GPU errors");

    let words = memory.words();
    let texels = (w * h) as usize;
    let want = 0.75f32.to_bits();
    assert!(words[..texels].iter().all(|&x| x == want), "the depth plane read out of the depth-stencil texture");
    let back = (BACK / 4) as usize;
    assert!(words[back..back + texels].iter().all(|&x| x == want), "the depth texture it was copied into");
    for handle in [ds.handle, d.handle, wrapped.handle] {
        m.release(handle);
    }
}

/// CPU memory pinned with `mlock_range` is tracked against the bridge's
/// wired headroom budget, hands off cleanly to a Metal zero-copy wrap
/// (`newBufferWithBytesNoCopy`), and releases its tracked bytes on `munlock_range`.
#[test]
fn mlock_pins_and_unpins_memory_across_metal_wrap_handoff() {
    let Some(m) = bridge("mlock_pins_and_unpins_memory_across_metal_wrap_handoff") else {
        return;
    };
    let len = 256 * 1024;
    let memory = Memory::new(len);
    // Touch the pages so they are faulted in before locking.
    memory.words()[0] = 0x1234_5678;
    let (before_locked, budget) = m.mlock_stats();
    assert!(budget > len as u64, "host mlock budget should exceed test buffer ({budget} bytes)");

    assert!(m.mlock_range(memory.at as usize, memory.len), "mlock_range should lock committed memory");
    let (during_locked, _) = m.mlock_stats();
    assert!(
        during_locked >= before_locked + len as u64,
        "locked bytes should increase by at least {len}: before={before_locked} during={during_locked}"
    );

    // Promote to a Metal zero-copy wrap while still mlocked, then unlock.
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap should succeed on mlocked memory");
    assert!(m.munlock_range(memory.at as usize, memory.len), "munlock_range should succeed");
    let (after_locked, _) = m.mlock_stats();
    assert!(
        after_locked <= during_locked - len as u64,
        "locked bytes should drop after munlock: during={during_locked} after={after_locked}"
    );
    assert_eq!(memory.words()[0], 0x1234_5678, "memory contents preserved across mlock/wrap/munlock");
    m.release(wrapped.handle);
}

/// D3D11.3 functional spec 5.2.3.1: a render target of a UINT or SINT format
/// cleared with floating point values takes "the closest value" (round to
/// nearest even, as 3.2.2 says for integer targets, clamped to the format's
/// range); NaN clears to 0, as 5.2.3.3 states for `ClearView`. This covers the
/// full-target clear, which the bridge makes with the pass's load action.
#[test]
fn integer_render_targets_clear_to_the_closest_value() {
    let Some(m) = bridge("integer_render_targets_clear_to_the_closest_value") else { return };
    let cases: [(u64, [f32; 4], [u32; 4]); 6] = [
        (format::mtl::RGBA32_UINT, [f32::INFINITY, f32::NAN, -1.0, 2.5], [u32::MAX, 0, 0, 2]),
        (
            format::mtl::RGBA32_SINT,
            [f32::NEG_INFINITY, f32::INFINITY, -2.5, f32::NAN],
            [i32::MIN as u32, i32::MAX as u32, -2i32 as u32, 0],
        ),
        (format::mtl::RGBA8_UINT, [300.0, 1.5, 0.5, 254.5], [255, 2, 0, 254]),
        (format::mtl::RGBA8_SINT, [-1.0, 200.0, -200.0, 1.5], [-1i32 as u32, 127, -128i32 as u32, 2]),
        (format::mtl::RGBA16_SINT, [-40000.0, 40000.0, -1.5, f32::NAN], [-32768i32 as u32, 32767, -2i32 as u32, 0]),
        (format::mtl::RGB10A2_UINT, [2000.0, 0.5, 2.5, 7.0], [1023, 0, 2, 3]),
    ];
    let mut wrong = Vec::new();
    for (fmt, colour, want) in cases {
        let target = m
            .texture(TextureArgs { kind: 2, format: fmt, width: 1, height: 1, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("integer target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, colour)], None, None, (1, 1), 1, 1);
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        // Each channel as a 32-bit word, signed channels sign-extended.
        let got: [u32; 4] = match fmt {
            format::mtl::RGBA8_UINT | format::mtl::RGBA8_SINT => {
                let mut b = [0u8; 4];
                m.texture_region(target.handle, false, (1, 1), b.as_mut_ptr(), 4);
                if fmt == format::mtl::RGBA8_SINT { b.map(|x| i32::from(x as i8) as u32) } else { b.map(u32::from) }
            }
            format::mtl::RGBA16_SINT => {
                let mut h = [0i16; 4];
                m.texture_region(target.handle, false, (1, 1), h.as_mut_ptr().cast(), 8);
                h.map(|x| i32::from(x) as u32)
            }
            format::mtl::RGB10A2_UINT => {
                let mut w = [0u32; 1];
                m.texture_region(target.handle, false, (1, 1), w.as_mut_ptr().cast(), 4);
                [w[0] & 0x3ff, w[0] >> 10 & 0x3ff, w[0] >> 20 & 0x3ff, w[0] >> 30]
            }
            _ => {
                let mut w = [0u32; 4];
                m.texture_region(target.handle, false, (1, 1), w.as_mut_ptr().cast(), 16);
                w
            }
        };
        m.release(target.handle);
        if got != want {
            wrong.push(format!("format {fmt} cleared with {colour:?}: got {got:x?}, want {want:x?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("; "));
}

#[test]
fn wrap_residency_toggle_round_trips_cleanly() {
    let Some(m) = bridge("wrap_residency_toggle_round_trips_cleanly") else { return };
    let mem = Memory::new(0x10000);
    let w = m.wrap(mem.at.cast_const(), mem.len).expect("wrap");
    // Remove from residency, then restore before GPU fill and verify data lands with 0 errors.
    m.set_resident(w.handle, false);
    m.set_resident(w.handle, true);
    let mut s = Stream::default();
    s.fill(w.handle, 0, 256, 0x5A);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU did not finish");
    assert_eq!(m.errors(), 0, "residency toggle caused GPU errors");
    assert_eq!(mem.words()[0], 0x5A5A_5A5A);
    m.release(w.handle);
}

/// Verifies that a direct MSL 3.2 compute kernel (`kind == 100`) shares the
/// exact same `K_DISPATCH` buffer(0)/buffer(1)/buffer(2) ABI as the shader
/// converter: 24-byte view/sampler heap entries (`gpu`, `view`, `metadata`) and
/// packed root arguments (`constants` + 8-byte GPU pointers).
#[test]
fn direct_msl_compute_matches_binding_abi() {
    let Some(m) = bridge("direct_msl_compute_matches_binding_abi") else { return };
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestEntry {
        gpu: u64,
        view: u64,
        metadata: u64,
    }
    let msl = r#"
#include <metal_stdlib>
using namespace metal;

struct MslHeapEntry {
    ulong gpu;
    ulong view;
    ulong metadata;
};
template <typename T>
struct MslTexSlot {
    ulong gpu;
    T tex;
    ulong metadata;
};
struct MslSampSlot {
    sampler samp;
    ulong view;
    ulong metadata;
};

kernel void main_cs(
    const device MslHeapEntry *view_heap [[buffer(0)]],
    const device MslHeapEntry *sampler_heap [[buffer(1)]],
    constant uchar *root_args [[buffer(2)]],
    uint3 tid [[thread_position_in_grid]]
) {
    uint i = tid.x;
    uint tex_idx = *reinterpret_cast<constant uint*>(root_args + 0);
    uint samp_idx = *reinterpret_cast<constant uint*>(root_args + 4);
    uint out_idx = *reinterpret_cast<constant uint*>(root_args + 8);
    ulong root_srv_addr = *reinterpret_cast<constant ulong*>(root_args + 64);

    const device uint *root_srv = reinterpret_cast<const device uint*>(root_srv_addr);
    texture2d<float, access::sample> tex =
        reinterpret_cast<const device MslTexSlot<texture2d<float, access::sample>>*>(view_heap)[tex_idx].tex;
    sampler s = reinterpret_cast<const device MslSampSlot*>(sampler_heap)[samp_idx].samp;
    float4 c = tex.sample(s, float2(0.5f, 0.5f), level(0.0f));

    MslHeapEntry out_e = view_heap[out_idx];
    uint out_bytes = uint(out_e.metadata & 0xffffffffull);
    if (out_e.gpu != 0 && (i * 4u + 4u) <= out_bytes) {
        device uint *dst = reinterpret_cast<device uint*>(out_e.gpu);
        dst[i] = as_type<uint>(c.x + c.y) + root_srv[i];
    }
}
"#;
    let pipeline = m.compute_pipeline_msl(msl, [64, 1, 1]).expect("direct MSL compute pipeline");
    assert_eq!(pipeline.threads, [64, 1, 1]);

    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [1.5f32; 64];
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs { min: 1, mag: 1, lod_max: u64::from(f32::MAX.to_bits()), normalized: 1, ..Default::default() })
        .expect("sampler");

    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    unsafe {
        let views = heap.at.cast::<TestEntry>();
        views.add(5).write(TestEntry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(TestEntry { gpu: at(0x2000), view: 0, metadata: 256 });
        samplers.at.cast::<TestEntry>().add(3).write(TestEntry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    for i in 0..64 {
        words[0x8000 / 4 + i] = 11 * i as u32 + 3;
    }
    let mut arguments = [0u8; 80];
    arguments[0..4].copy_from_slice(&5u32.to_le_bytes());
    arguments[4..8].copy_from_slice(&3u32.to_le_bytes());
    arguments[8..12].copy_from_slice(&7u32.to_le_bytes());
    arguments[64..72].copy_from_slice(&at(0x8000).to_le_bytes());

    let errors_before = m.errors();
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "direct MSL dispatch made GPU errors");

    let base = 3.0f32.to_bits();
    for i in 0..64u32 {
        assert_eq!(words[0x2000 / 4 + i as usize], base + 11 * i + 3, "output {i}");
    }
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

/// Differential GPU test: translates a real RDNA2 compute shader (`32x v_pk_fma_f16`
/// + user data + heap SRV/UAV raw buffer load/store) through BOTH DXIL+MSC and
/// our direct `bitcode::Module` -> MSL 3.2 emitter, runs both on the Metal GPU,
/// and asserts bit-for-bit identical output across all 1,024 dwords.
#[test]
fn direct_msl_matches_dxil_converter_bit_for_bit() {
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "direct_msl_matches_dxil_converter_bit_for_bit";
    let Some(m) = bridge(name) else { return };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestEntry {
        gpu: u64,
        view: u64,
        metadata: u64,
    }

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let s_lshl_b32 = |sdst: u8, src0: u32, src1: u32| 0x8F00_0000 | (sdst as u32) << 16 | src1 << 8 | src0;
    let vop1 = |op: u32, vdst: u8, src0: u32| 0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let vop3p = |op: u16, vdst: u8, src: [u16; 3]| -> [u32; 2] {
        [
            0xCC00_0000 | (op as u32) << 16 | (1 << 14) | u32::from(vdst),
            (3 << 27)
                | ((u32::from(src[2]) & 0x1FF) << 18)
                | ((u32::from(src[1]) & 0x1FF) << 9)
                | (u32::from(src[0]) & 0x1FF),
        ]
    };
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    let mut words = vec![
        s_mov_b32(5, 0x80),
        s_load_x4(8, 4, 0)[0],
        s_load_x4(8, 4, 0)[1],
        s_load_x4(12, 4, 32)[0],
        s_load_x4(12, 4, 32)[1],
        s_lshl_b32(20, 7, 128 + 5),
        vop2(0x25, 1, 0, 20),
        vop2(0x1A, 2, 1, 130),
        mubuf(0x0c, 2, 3, 8)[0],
        mubuf(0x0c, 2, 3, 8)[1],
        vop1(0x001, 4, 255),
        0x3800_3800u32,
        vop1(0x001, 5, 256 + 3),
    ];
    for _ in 0..8 {
        words.extend(vop3p(0x0E, 3, [256 + 3, 256 + 4, 256 + 5]));
    }
    words.extend(mubuf(0x1c, 2, 3, 12));
    words.push(0xBF81_0000);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ir = gdk_shader::ir::build(&native.code, false, 16).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("st");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("res");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");

    let opts = Options {
        host_wave32: true,
        narrow_waves: true,
        f16_host: true,
        ..Default::default()
    };
    let sh = emit::emit_with(&container_in, &native, &ir, &st, &io, &res, opts).expect("emit");
    let (msl_src, msl_threads) = sh.msl.as_ref().expect("direct MSL emitted");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
    let dxil_pipe = match m.compute_pipeline(&cont, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("dxil pipeline: {e}"),
    };
    let msl_pipe = m
        .compute_pipeline_msl(msl_src, msl_threads.map(u64::from))
        .unwrap_or_else(|e| panic!("direct MSL pipeline failed: {e}\n--- MSL ---\n{msl_src}"));

    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let n = 1024usize;
    let dwords = data.words();
    for i in 0..n {
        // Valid finite f16 pairs in [-2, 2].
        let lo = 0x3400u16.wrapping_add(((i * 7) & 0x3ff) as u16);
        let hi = 0x3800u16.wrapping_add(((i * 13) & 0x3ff) as u16);
        dwords[i] = u32::from(lo) | (u32::from(hi) << 16);
    }
    let at = |off: u64| wd.gpu + off;
    unsafe {
        let views = heap.at.cast::<TestEntry>();
        views.add(0).write(TestEntry { gpu: at(0), view: 0, metadata: (n * 4) as u64 });
        views.add(1).write(TestEntry { gpu: at(0x1_0000), view: 0, metadata: (n * 4) as u64 });
        views.add(2).write(TestEntry { gpu: at(0x2_0000), view: 0, metadata: (n * 4) as u64 });
    }
    let mut ud = vec![0u32; sh.user_data_dwords() as usize];
    for u in &sh.user_data {
        if u.slot == 1 {
            ud[u.index as usize] = 0; // table starts at slot 0 (SRV=0, UAV=1)
        }
    }
    let args_dxil: Vec<u8> = ud.iter().flat_map(|w| w.to_le_bytes()).collect();

    let errors_before = m.errors();
    let mut s = Stream::default();
    s.dispatch(dxil_pipe.handle, dxil_pipe.threads, (wh.handle, ws.handle), &args_dxil, [(n / 32) as u32, 1, 1]);
    s.barrier();
    // Point slot 1 to output buffer 2 for the direct MSL dispatch.
    let serial = m.submit(&mut s).expect("submit dxil");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);

    unsafe {
        heap.at.cast::<TestEntry>().add(1).write(TestEntry { gpu: at(0x2_0000), view: 0, metadata: (n * 4) as u64 });
    }
    let mut s2 = Stream::default();
    s2.dispatch(msl_pipe.handle, msl_pipe.threads, (wh.handle, ws.handle), &args_dxil, [(n / 32) as u32, 1, 1]);
    let serial2 = m.submit(&mut s2).expect("submit msl");
    assert!(m.wait(serial2, Duration::from_secs(5)) >= serial2);
    assert_eq!(m.errors(), errors_before, "GPU errors during differential test");

    let out_dxil = &dwords[0x1_0000 / 4..0x1_0000 / 4 + n];
    let out_msl = &dwords[0x2_0000 / 4..0x2_0000 / 4 + n];
    assert_ne!(out_dxil[0], 0, "expected non-zero shader output");
    for i in 0..n {
        assert_eq!(
            out_msl[i], out_dxil[i],
            "mismatch at dword {i}: msl={:#010x} dxil={:#010x}",
            out_msl[i], out_dxil[i]
        );
    }
    println!("direct_msl_matches_dxil_converter_bit_for_bit: {n}/{n} dwords identical (msl={}B)", msl_src.len());
    for h in [wh.handle, ws.handle, wd.handle, dxil_pipe.handle, msl_pipe.handle] {
        m.release(h);
    }
}

#[test]
fn submit_decode_failure_reports_tag_and_keeps_bridge_healthy() {
    let Some(m) = bridge("submit_decode_failure_reports_tag_and_keeps_bridge_healthy") else { return };
    let bad = [
        2u64 | (2u64 << 16),
        1u64,
        0xffu64 | (1u64 << 16),
    ];
    let fail = m.submit_words_opts_detailed(&bad, 0).expect_err("unknown opcode should fail decode");
    assert_eq!(fail.bad, 2, "expected decode failure at word 2, got {fail:?}");
    assert_eq!(fail.status, 0, "expected NTSTATUS 0 from bridge decode error, got {fail:?}");
    assert_eq!(fail.tag >> 32, 0xDEAD_0001, "expected bridge decode-fail tag, got {fail:#x?}");
    assert_eq!(fail.tag & 0xffff, 0xff, "expected failing opcode 0xff in tag, got {fail:#x?}");

    // Verify submit_lock and bridge state remain healthy immediately after a failed decode.
    let mut ok = Stream::default();
    ok.barrier();
    let serial = m.submit_opts_detailed(&mut ok, 0).expect("valid submit after decode failure");
    assert!(
        m.wait(serial, Duration::from_secs(2)) >= serial,
        "valid submit after decode failure did not complete"
    );
}

/// Live Metal teardown test: spawns a child process that initializes the Metal
/// bridge, submits a trivial command buffer, invokes `crate::shutdown()` twice
/// (idempotently), and verifies the bridge reports `residency_ended=1` and
/// drains cleanly without wedging exit.
#[test]
fn shutdown_drains_and_ends_residency_idempotently() {
    const NAME: &str = "shutdown_drains_and_ends_residency_idempotently";
    const CHILD: &str = "MACBOX_TEST_SHUTDOWN_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let m = metal().expect("child must have Metal bridge");
        let buf = m.new_buffer(256).expect("new_buffer");
        let mut s = Stream::default();
        s.fill(buf.handle, 0, 256, 0x5a);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        m.release(buf.handle);
        let first = m.shutdown_for_test();
        assert_eq!(first.drained, 1, "expected clean drain: {first:?}");
        assert!(first.events_bumped >= 1, "expected shared event bump: {first:?}");
        assert_eq!(first.residency_ended, 1, "expected residency teardown: {first:?}");
        // Repeated shutdown must be an idempotent no-op for residency teardown.
        let second = m.shutdown_for_test();
        assert_eq!(second.residency_ended, 0, "second shutdown must not re-end residency: {second:?}");
        crate::shutdown();
        crate::shutdown();
        // Post-shutdown submit/wait must return immediately without stalling.
        let mut s2 = Stream::default();
        let after = m.submit(&mut s2).expect("post-shutdown submit");
        assert!(m.wait(after, Duration::from_secs(1)) >= after);
        return;
    }
    let Some(_m) = bridge(NAME) else { return };
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(&exe)
        .args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child shutdown test failed:\n{text}"
    );
}

/// Verifies `Options::halves_group_skip` produces bit-for-bit identical output
/// to flattened `Options::halves_walk` on real Metal hardware across all four
/// threadgroup active-lane patterns (all active, upper-half active, wave-1
/// only active, and all-zero EXEC fast-skip).
#[test]
fn halves_group_skip_matches_flattened_walk_bit_for_bit() {
    use crate::descriptor::metal::Entry;
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "halves_group_skip_matches_flattened_walk_bit_for_bit";
    let Some(m) = bridge(name) else { return };

    // Wave64 CS (128 threads = 2 console waves = 4 Metal SIMD32 waves):
    //   user_data[0] = threshold T (s0), user_data[4] = descriptor table ptr (s4)
    //   1. Store 0xDEAD0000 | tid to out[tid]
    //   2. Save EXEC; active iff tid >= T (`v_cmpx_le_u32 exec, s0, v0`)
    //   3. `s_cbranch_execz +5` (skip body when no lane active!)
    //   4. Body: `v_cmp_lt_u32 vcc, 40, v0`; `s_bcnt1_i32_b64 s12, vcc` (cross-half ballot!);
    //      `v_add_nc_u32 v1, s12, v0`; `buffer_store_dword` to out[tid]
    //   5. Restore EXEC; `s_endpgm`
    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | (0x03 << 8) | src0;
    let s_mov_b64 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | (0x04 << 8) | src0;
    let s_bcnt1_b64 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | (0x10 << 8) | src0;
    let s_load_x4 = |sdst: u8, sbase: u8, off: u32| -> [u32; 2] {
        [0xF408_0000 | ((sdst as u32) << 6) | ((sbase as u32) >> 1), (125u32 << 25) | off]
    };
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let mubuf_store = |vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE070_1000, // buffer_store_dword offen=1 (op=0x1c << 18 = 0x700000)
            (vaddr as u32) | ((vdata as u32) << 8) | (((srsrc as u32) >> 2) << 16) | (128 << 24),
        ]
    };
    // v_cmpx_le_u32 exec, s0, v0 (VOPC op 0x53 -> 0x7DA6_0000 | vsrc1<<9 | src0)
    // Wait: VOPC op 0xD3 (cmpx_le_u32): 0x7C00_0000 | (0xD3 << 17) | (0 << 9) | 0 = 0x7DA6_0000
    let v_cmpx_le_u32_s0_v0 = 0x7C00_0000u32 | (0xD3u32 << 17) | (0u32 << 9) | 0u32;
    // v_cmp_lt_u32 vcc, 40, v0 (VOPC op 0xC1 -> 0x7D82_00A8)
    let v_cmp_lt_u32_40_v0 = 0x7D82_00A8u32;
    // v_or_b32 v1, 0xDEAD0000, v0 (VOP2 op 0x1C, literal 0xFF)
    let words: Vec<u32> = vec![
        s_mov_b32(5, 0x80),                    // s5 = 0 (high dword of table ptr)
        s_load_x4(8, 4, 0)[0],                 // s[8:11] = UAV descriptor at table+0
        s_load_x4(8, 4, 0)[1],
        vop2(0x1A, 2, 0, 130),                 // v2 = v0 << 2 (byte offset)
        vop2(0x1C, 1, 0, 255),                 // v1 = 0xDEAD0000 | v0
        0xDEAD_0000,
        mubuf_store(2, 1, 8)[0],               // out[tid] = 0xDEAD0000 | tid
        mubuf_store(2, 1, 8)[1],
        s_mov_b64(2, 126),                     // s[2:3] = exec
        v_cmpx_le_u32_s0_v0,                   // exec &= (s0 <= v0)
        0xBF88_0005,                           // s_cbranch_execz +5 (skip body to restore)
        v_cmp_lt_u32_40_v0,                    // vcc = (40 < v0)
        s_bcnt1_b64(12, 106),                  // s12 = popcnt(vcc)  [cross-half ballot!]
        vop2(0x25, 1, 0, 12),                  // v1 = s12 + v0
        mubuf_store(2, 1, 8)[0],               // out[tid] = popcnt(vcc) + tid
        mubuf_store(2, 1, 8)[1],
        s_mov_b64(126, 2),                     // exec = s[2:3]
        0xBF81_0000,                           // s_endpgm
    ];

    let mut empty_dxbc = Vec::new();
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [128, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ir = gdk_shader::ir::build(&native.code, true, 16).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("st");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("res");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");

    let build_pipe = |halves_group_skip: bool| -> Option<(ComputePipeline, Vec<u8>)> {
        let opts = Options {
            host_wave32: true,
            narrow_waves: true,
            halves_exchange: true,
            halves_walk: true,
            halves_whole_wave: true,
            halves_fast_first: true,
            halves_group_skip,
            ..Default::default()
        };
        let sh = emit::emit_with(&container_in, &native, &ir, &st, &io, &res, opts).expect("emit");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
        let pipe = match m.compute_pipeline(&cont, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("pipeline failed (group_skip={halves_group_skip}): {e}"),
        };
        Some((pipe, sh.dxil))
    };
    let stats_before = emit::group_skip_stats();
    let Some((p_flat, dxil_flat)) = build_pipe(false) else { return };
    let Some((p_gs, dxil_gs)) = build_pipe(true) else { return };
    let stats_after = emit::group_skip_stats();
    assert_ne!(dxil_flat, dxil_gs, "group_skip must produce distinct lockstep DXIL");
    assert_ne!(stats_before, stats_after, "group_skip must record kept branch ({stats_before} -> {stats_after})");

    const N: usize = 128;
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let out_flat = m.new_buffer(N * 4).expect("out_flat");
    let out_gs = m.new_buffer(N * 4).expect("out_gs");

    let run = |pipe: ComputePipeline, out_gpu: u64, out_cpu: usize, threshold: u32| -> Vec<u32> {
        // SAFETY: `heap` holds at least 1 Entry and `out_cpu` holds N u32s.
        unsafe {
            heap.at.cast::<Entry>().write(Entry { gpu: out_gpu, view: 0, metadata: (N * 4) as u64 });
            std::ptr::write_bytes(out_cpu as *mut u8, 0, N * 4);
        }
        let mut root_ud = [0u32; 16];
        root_ud[0] = threshold;
        let ud_bytes: &[u8] = unsafe { std::slice::from_raw_parts(root_ud.as_ptr().cast(), 64) };
        let mut s = Stream::default();
        s.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), ud_bytes, [1, 1, 1]);
        s.barrier();
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out for threshold={threshold}");
        assert_eq!(m.errors(), 0, "GPU errors for threshold={threshold}");
        // SAFETY: GPU finished writing N u32s.
        unsafe { std::slice::from_raw_parts(out_cpu as *const u32, N) }.to_vec()
    };

    // Test all threadgroup EXEC patterns:
    //   0   -> all 128 lanes active
    //   30  -> mixed wave 0 (lanes 30..63 across halves) + full wave 1
    //   45  -> lower half of wave 0 fully EXEC==0, only upper half (45..63) + wave 1 active
    //   80  -> wave 0 fully EXEC==0, only wave 1 lanes 80..127 active
    //   200 -> ALL 128 lanes EXEC==0 (lockstep fast-skip over body!)
    for threshold in [0u32, 30, 45, 80, 200] {
        let got_flat = run(p_flat, out_flat.gpu, out_flat.cpu, threshold);
        let got_gs = run(p_gs, out_gs.gpu, out_gs.cpu, threshold);
        assert_eq!(got_gs, got_flat, "group_skip != flattened for threshold={threshold}");
        // Also verify against the exact console wave64 semantics!
        for tid in 0..N as u32 {
            let want = if tid < threshold {
                0xDEAD_0000 | tid
            } else {
                let wave_base = tid & !63;
                let active_gt_40 = (wave_base..wave_base + 64)
                    .filter(|&l| l >= threshold && l > 40)
                    .count() as u32;
                active_gt_40 + tid
            };
            assert_eq!(got_gs[tid as usize], want, "wrong console semantics at threshold={threshold} tid={tid}");
        }
    }
    for h in [wh.handle, out_flat.handle, out_gs.handle, p_flat.handle, p_gs.handle] {
        m.release(h);
    }
}

/// Reproduces a single-pass multi-threadgroup image-UAV reduction (AMD SPD
/// global-ticket pattern used by single-pass auto-exposure):
///   1. Every threadgroup `g` stores a coarse float value into a 2D `R32_FLOAT`
///      UAV texture (`u1`) at `(g, 0)`.
///   2. Drains stores (`s_waitcnt_vscnt 0`) + `s_barrier` and atomically
///      increments a global ticket counter in a 2D `R32_UINT` UAV texture
///      (`u0`) at `(0, 0)` with `image_atomic_add ... glc`.
///   3. The last threadgroup (`old == groups - 1`) resets `u0(0, 0)` to 0,
///      reads all `groups` coarse texels from `u1` via `image_load`, sums them,
///      and stores the sum to buffer UAV `u2`.
/// Without `GloballyCoherent` (`0x4000`) on image UAV handles and device fences
/// around the ticket `image_atomic_add`, per-core L1 texture caches on Apple
/// Silicon are not coherent across threadgroups and the final group reads stale
/// or zeroed coarse texels.
#[test]
fn spd_image_uav_global_ticket_reduction_is_coherent() {
    use crate::descriptor::metal::Entry;
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "spd_image_uav_global_ticket_reduction_is_coherent";
    let Some(m) = bridge(name) else { return };

    const GROUPS: u32 = 256;
    const ITERS: u32 = 48;

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let s_load_x8 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x03 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let v_mov = |vdst: u8, src0: u32| 0x7E00_0200 | (u32::from(vdst) << 17) | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let mimg = |op: u32, vdata: u8, vaddr: u8, srsrc: u8, dmask: u32, glc: bool| -> [u32; 2] {
        [
            0xF000_0000 | (op << 18) | (u32::from(glc) << 13) | (1 << 12) | (dmask << 8) | (1 << 3),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };
    let s_cbranch_scc0 = |rel: i16| 0xBF84_0000 | (rel as u16 as u32);
    let s_cbranch_scc1 = |rel: i16| 0xBF85_0000 | (rel as u16 as u32);
    let s_cmp_eq_u32_lit = |s0: u8| 0xBF06_0000 | (0xFF << 8) | u32::from(s0);
    let s_cmp_lt_u32_lit = |s0: u8| 0xBF0A_0000 | (0xFF << 8) | u32::from(s0);
    let s_add_u32 = |sdst: u8, s0: u8, src1: u32| 0x8000_0000 | (u32::from(sdst) << 16) | (src1 << 8) | u32::from(s0);
    let v_readfirstlane = |sdst: u8, vsrc: u8| 0x7E00_0400 | (u32::from(sdst) << 17) | (256 + u32::from(vsrc));

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    let mut words: Vec<u32> = vec![
        s_mov_b32(5, 0x80),
        s_load_x8(8, 4, 0)[0],
        s_load_x8(8, 4, 0)[1],
        s_load_x8(16, 4, 32)[0],
        s_load_x8(16, 4, 32)[1],
        s_load_x4(24, 4, 64)[0],
        s_load_x4(24, 4, 64)[1],
        v_mov(1, 0),
        v_mov(2, 7),
        v_mov(3, 128),
        // 1. image_store u1(tgid_x, 0) = val
        mimg(0x08, 1, 2, 16, 1, false)[0],
        mimg(0x08, 1, 2, 16, 1, false)[1],
        // 2. s_waitcnt_vscnt null, 0
        0xBBFD_0000,
        // 3. s_barrier
        0xBF8A_0000,
        // 4. image_atomic_add u0(0, 0) += 1 (glc=true returns old ticket)
        v_mov(4, 128 + 1),
        v_mov(5, 128),
        v_mov(6, 128),
        mimg(0x11, 4, 5, 8, 1, true)[0],
        mimg(0x11, 4, 5, 8, 1, true)[1],
        // 5. if old != GROUPS - 1 -> exit
        v_readfirstlane(28, 4),
        s_cmp_eq_u32_lit(28),
        GROUPS - 1,
    ];
    let branch_to_end_idx = words.len();
    words.push(0);

    words.extend([
        v_mov(4, 128),
        mimg(0x0f, 4, 5, 8, 1, false)[0],
        mimg(0x0f, 4, 5, 8, 1, false)[1],
        s_mov_b32(29, 128),
        v_mov(7, 128),
    ]);
    let loop_top = words.len();
    words.extend([
        v_mov(2, 29),
        mimg(0x00, 8, 2, 16, 1, false)[0],
        mimg(0x00, 8, 2, 16, 1, false)[1],
        vop2(0x03, 7, 7, 256 + 8),
        s_add_u32(29, 29, 128 + 1),
        s_cmp_lt_u32_lit(29),
        GROUPS,
    ]);
    let back_rel = (loop_top as isize - (words.len() as isize + 1)) as i16;
    words.push(s_cbranch_scc1(back_rel));
    words.extend([
        v_mov(9, 128),
        mubuf(0x1c, 9, 7, 24)[0],
        mubuf(0x1c, 9, 7, 24)[1],
    ]);
    let end_idx = words.len();
    words[branch_to_end_idx] = s_cbranch_scc0((end_idx as isize - (branch_to_end_idx as isize + 1)) as i16);
    words.push(0xBF81_0000);

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 16, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ir = gdk_shader::ir::build(&native.code, false, 16).expect("spd ir");
    let st = gdk_shader::structure::structure(&ir).expect("spd st");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("spd res");
    let io = gdk_shader::io::raise(&ir, &native).expect("spd io");
    let opts = Options {
        host_wave32: true,
        narrow_waves: true,
        fast_math: true,
        fast_flush: true,
        ..Default::default()
    };
    let sh = emit::emit_with(&container_in, &native, &ir, &st, &io, &res, opts).expect("emit spd");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
    let pipe = match m.compute_pipeline(&cont, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("spd pipeline failed: {e}"),
    };

    let ticket_tex = m.texture(TextureArgs {
        kind: texture::kind::TWO,
        format: super::format::mtl::R32_UINT,
        width: 1,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: 1,
        usage: 1 | 2 | 0x20,
        ..Default::default()
    }).expect("ticket_tex");
    let coarse_tex = m.texture(TextureArgs {
        kind: texture::kind::TWO,
        format: super::format::mtl::R32_FLOAT,
        width: GROUPS as u64,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: 1,
        usage: 1 | 2,
        ..Default::default()
    }).expect("coarse_tex");
    let out_buf = m.new_buffer(64).expect("out_buf");
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    // SAFETY: `heap` holds well over 3 Entries.
    unsafe {
        let e = heap.at.cast::<Entry>();
        e.add(0).write(Entry { gpu: 0, view: ticket_tex.resource_id, metadata: 0 });
        e.add(1).write(Entry { gpu: 0, view: coarse_tex.resource_id, metadata: 0 });
        e.add(2).write(Entry { gpu: out_buf.gpu, view: 0, metadata: 64 });
    }

    {
        let mut s = Stream::default();
        s.clear_uav(2, ticket_tex.handle, 0, 1 | (1u64 << 32), 1, [0; 4]);
        s.barrier();
        let ser = m.submit(&mut s).expect("clear ticket");
        assert!(m.wait(ser, Duration::from_secs(5)) >= ser);
    }

    for iter in 1..=ITERS {
        let val = iter as f32;
        let mut args = [0u8; 64];
        args[0..4].copy_from_slice(&val.to_bits().to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), &args, [GROUPS, 1, 1]);
        s.barrier();
        let ser = m.submit(&mut s).expect("submit spd");
        assert!(m.wait(ser, Duration::from_secs(5)) >= ser);
        assert_eq!(m.errors(), 0);
        // SAFETY: GPU finished.
        let got_bits = unsafe { *(out_buf.cpu as *const u32) };
        let got = f32::from_bits(got_bits);
        let want = val * GROUPS as f32;
        assert_eq!(
            got, want,
            "SPD image-UAV global-ticket reduction mismatch on iter {iter}: got {got} (want {want})"
        );
    }

    for h in [pipe.handle, out_buf.handle, coarse_tex.handle, ticket_tex.handle, wh.handle] {
        m.release(h);
    }
}

#[test]
fn clear_uav_1d_texture_writes_all_texels() {
    let name = "clear_uav_1d_texture_writes_all_texels";
    let Some(m) = bridge(name) else { return };

    let tex1d = m.texture(TextureArgs {
        kind: texture::kind::ONE,
        format: super::format::mtl::R32_FLOAT,
        width: 16,
        height: 1,
        depth: 1,
        layers: 1,
        levels: 1,
        samples: 1,
        usage: 1 | 2,
        ..Default::default()
    }).expect("1D texture");
    let out = Memory::new(4096);
    let ow = m.wrap(out.at, out.len).expect("wrap out");
    let clear_f = 3.25f32;
    let mut s = Stream::default();
    s.clear_uav(13, tex1d.handle, 0, 16 | (1u64 << 32), 1, [clear_f.to_bits(), 0, 0, 0]);
    s.barrier();
    s.download(tex1d.handle, 0, 0, [0; 3], [16, 1, 1], ow.handle, 0, 256, 256);
    let ser = m.submit(&mut s).expect("submit 1D clear");
    assert!(m.wait(ser, Duration::from_secs(5)) >= ser);
    assert_eq!(m.errors(), 0);
    for i in 0..16 {
        let got = f32::from_bits(out.words()[i]);
        assert_eq!(got, clear_f, "1D UAV clear texel {i}: got {got}, want {clear_f}");
    }

    // 4-slice R32_UINT 1D array: initialize each slice distinctly, then clear
    // slices 1..=2 through a 2-slice ONE_ARRAY view starting at slice 1 (op 17).
    let tex1da = m.texture(TextureArgs {
        kind: texture::kind::ONE_ARRAY,
        format: super::format::mtl::R32_UINT,
        width: 16,
        height: 1,
        depth: 1,
        layers: 4,
        levels: 1,
        samples: 1,
        usage: 1 | 2,
        ..Default::default()
    }).expect("1D array texture");
    let view_mid = m
        .texture_view(ViewArgs {
            texture: tex1da.handle,
            format: super::format::mtl::R32_UINT,
            kind: texture::kind::ONE_ARRAY,
            level: 0,
            levels: 1,
            slice: 1,
            slices: 2,
            swizzle: 0,
            ..Default::default()
        })
        .expect("1D array 2-slice view");
    for sl in 0..4u32 {
        let v_sl = m
            .texture_view(ViewArgs {
                texture: tex1da.handle,
                format: super::format::mtl::R32_UINT,
                kind: texture::kind::ONE_ARRAY,
                level: 0,
                levels: 1,
                slice: u64::from(sl),
                slices: 1,
                swizzle: 0,
                ..Default::default()
            })
            .expect("single-slice view");
        let mut s = Stream::default();
        s.clear_uav(17, v_sl.handle, 0, 16 | (1u64 << 32), 1, [0x100 + sl, 0, 0, 0]);
        s.barrier();
        let ser = m.submit(&mut s).expect("init 1D array slice");
        assert!(m.wait(ser, Duration::from_secs(5)) >= ser);
        m.release(v_sl.handle);
    }
    let mut s = Stream::default();
    s.clear_uav(17, view_mid.handle, 0, 16 | (1u64 << 32), 2, [0xDEAD_BEEF, 0, 0, 0]);
    s.barrier();
    for sl in 0..4u32 {
        s.download(tex1da.handle, 0, sl, [0; 3], [16, 1, 1], ow.handle, u64::from(sl) * 256, 256, 256);
    }
    let ser = m.submit(&mut s).expect("clear 1D array mid slices");
    assert!(m.wait(ser, Duration::from_secs(5)) >= ser);
    assert_eq!(m.errors(), 0);
    for sl in 0..4usize {
        let want = if sl == 1 || sl == 2 { 0xDEAD_BEEFu32 } else { 0x100 + sl as u32 };
        let base_w = sl * 64;
        for i in 0..16 {
            assert_eq!(
                out.words()[base_w + i],
                want,
                "1D array slice {sl} texel {i}: got {:#x}, want {want:#x}",
                out.words()[base_w + i]
            );
        }
    }
    for h in [view_mid.handle, tex1da.handle, ow.handle, tex1d.handle] {
        m.release(h);
    }
}

/// Verifies `Options::halves_coalesce` (two cross-half counts in a row at
/// one barrier, inside a lockstep group skip) gives bit-for-bit the output
/// of one barrier each, and the console's, on real Metal hardware across the
/// same active-lane patterns as the group-skip test.
#[test]
fn halves_coalesce_matches_one_barrier_each_bit_for_bit() {
    use crate::descriptor::metal::Entry;
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "halves_coalesce_matches_one_barrier_each_bit_for_bit";
    let Some(m) = bridge(name) else { return };

    // Wave64 CS (128 threads = 2 console waves = 4 Metal SIMD32 waves):
    //   user_data[0] = threshold T (s0), user_data[4] = descriptor table ptr (s4)
    //   1. Store 0xDEAD0000 | tid to out[tid]
    //   2. Save EXEC; active iff tid >= T (`v_cmpx_le_u32 exec, s0, v0`)
    //   3. `s_cbranch_execz +5` (skip body when no lane active!)
    //   4. Body: `v_cmp_lt_u32 vcc, 40, v0`; `s_bcnt1_i32_b64 s12, vcc` (cross-half ballot!);
    //      `v_add_nc_u32 v1, s12, v0`; `buffer_store_dword` to out[tid]
    //   5. Restore EXEC; `s_endpgm`
    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | (0x03 << 8) | src0;
    let s_mov_b64 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | (0x04 << 8) | src0;
    let s_bcnt1_b64 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | (0x10 << 8) | src0;
    let s_load_x4 = |sdst: u8, sbase: u8, off: u32| -> [u32; 2] {
        [0xF408_0000 | ((sdst as u32) << 6) | ((sbase as u32) >> 1), (125u32 << 25) | off]
    };
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let mubuf_store = |vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE070_1000, // buffer_store_dword offen=1 (op=0x1c << 18 = 0x700000)
            (vaddr as u32) | ((vdata as u32) << 8) | (((srsrc as u32) >> 2) << 16) | (128 << 24),
        ]
    };
    // v_cmpx_le_u32 exec, s0, v0 (VOPC op 0x53 -> 0x7DA6_0000 | vsrc1<<9 | src0)
    // Wait: VOPC op 0xD3 (cmpx_le_u32): 0x7C00_0000 | (0xD3 << 17) | (0 << 9) | 0 = 0x7DA6_0000
    let v_cmpx_le_u32_s0_v0 = 0x7C00_0000u32 | (0xD3u32 << 17) | (0u32 << 9) | 0u32;
    // v_cmp_lt_u32 vcc, 40, v0 (VOPC op 0xC1 -> 0x7D82_00A8)
    let v_cmp_lt_u32_40_v0 = 0x7D82_00A8u32;
    // v_cmp_lt_u32 vcc, 20, v0
    let v_cmp_lt_u32_20_v0 = 0x7D82_0094u32;
    // v_or_b32 v1, 0xDEAD0000, v0 (VOP2 op 0x1C, literal 0xFF)
    let words: Vec<u32> = vec![
        s_mov_b32(5, 0x80),                    // s5 = 0 (high dword of table ptr)
        s_load_x4(8, 4, 0)[0],                 // s[8:11] = UAV descriptor at table+0
        s_load_x4(8, 4, 0)[1],
        vop2(0x1A, 2, 0, 130),                 // v2 = v0 << 2 (byte offset)
        vop2(0x1C, 1, 0, 255),                 // v1 = 0xDEAD0000 | v0
        0xDEAD_0000,
        mubuf_store(2, 1, 8)[0],               // out[tid] = 0xDEAD0000 | tid
        mubuf_store(2, 1, 8)[1],
        s_mov_b64(2, 126),                     // s[2:3] = exec
        v_cmpx_le_u32_s0_v0,                   // exec &= (s0 <= v0)
        0xBF88_0008,                           // s_cbranch_execz +8 (skip body to restore)
        v_cmp_lt_u32_40_v0,                    // vcc = (40 < v0)
        s_bcnt1_b64(12, 106),                  // s12 = popcnt(vcc)  [cross-half ballot]
        v_cmp_lt_u32_20_v0,                    // vcc = (20 < v0)
        s_bcnt1_b64(13, 106),                  // s13 = popcnt(vcc)  [the next one]
        vop2(0x25, 1, 0, 12),                  // v1 = s12 + v0
        vop2(0x25, 1, 1, 13),                  // v1 = s13 + v1
        mubuf_store(2, 1, 8)[0],               // out[tid] = both counts + tid
        mubuf_store(2, 1, 8)[1],
        s_mov_b64(126, 2),                     // exec = s[2:3]
        0xBF81_0000,                           // s_endpgm
    ];

    let mut empty_dxbc = Vec::new();
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [128, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ir = gdk_shader::ir::build(&native.code, true, 16).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("st");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("res");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");

    let build_pipe = |halves_coalesce: bool| -> Option<(ComputePipeline, Vec<u8>)> {
        let opts = Options {
            host_wave32: true,
            narrow_waves: true,
            halves_exchange: true,
            halves_walk: true,
            halves_whole_wave: true,
            halves_fast_first: true,
            halves_group_skip: true,
            halves_coalesce,
            ..Default::default()
        };
        let sh = emit::emit_with(&container_in, &native, &ir, &st, &io, &res, opts).expect("emit");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
        let pipe = match m.compute_pipeline(&cont, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("pipeline failed (coalesce={halves_coalesce}): {e}"),
        };
        Some((pipe, sh.dxil))
    };
    let stats_before = emit::halves_coalesce_stats();
    let Some((p_flat, dxil_flat)) = build_pipe(false) else { return };
    let Some((p_gs, dxil_gs)) = build_pipe(true) else { return };
    let stats_after = emit::halves_coalesce_stats();
    assert_ne!(dxil_flat, dxil_gs, "coalescing must change the DXIL");
    assert!(stats_after.1 > stats_before.1, "coalescing must leave a barrier out ({stats_before:?} -> {stats_after:?})");

    const N: usize = 128;
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let out_flat = m.new_buffer(N * 4).expect("out_flat");
    let out_gs = m.new_buffer(N * 4).expect("out_gs");

    let run = |pipe: ComputePipeline, out_gpu: u64, out_cpu: usize, threshold: u32| -> Vec<u32> {
        // SAFETY: `heap` holds at least 1 Entry and `out_cpu` holds N u32s.
        unsafe {
            heap.at.cast::<Entry>().write(Entry { gpu: out_gpu, view: 0, metadata: (N * 4) as u64 });
            std::ptr::write_bytes(out_cpu as *mut u8, 0, N * 4);
        }
        let mut root_ud = [0u32; 16];
        root_ud[0] = threshold;
        let ud_bytes: &[u8] = unsafe { std::slice::from_raw_parts(root_ud.as_ptr().cast(), 64) };
        let mut s = Stream::default();
        s.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), ud_bytes, [1, 1, 1]);
        s.barrier();
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out for threshold={threshold}");
        assert_eq!(m.errors(), 0, "GPU errors for threshold={threshold}");
        // SAFETY: GPU finished writing N u32s.
        unsafe { std::slice::from_raw_parts(out_cpu as *const u32, N) }.to_vec()
    };

    // Test all threadgroup EXEC patterns:
    //   0   -> all 128 lanes active
    //   30  -> mixed wave 0 (lanes 30..63 across halves) + full wave 1
    //   45  -> lower half of wave 0 fully EXEC==0, only upper half (45..63) + wave 1 active
    //   80  -> wave 0 fully EXEC==0, only wave 1 lanes 80..127 active
    //   200 -> ALL 128 lanes EXEC==0 (lockstep fast-skip over body!)
    for threshold in [0u32, 30, 45, 80, 200] {
        let got_flat = run(p_flat, out_flat.gpu, out_flat.cpu, threshold);
        let got_gs = run(p_gs, out_gs.gpu, out_gs.cpu, threshold);
        assert_eq!(got_gs, got_flat, "coalesced != one barrier each for threshold={threshold}");
        // Also verify against the exact console wave64 semantics!
        for tid in 0..N as u32 {
            let want = if tid < threshold {
                0xDEAD_0000 | tid
            } else {
                let wave_base = tid & !63;
                let active_gt = |k: u32| {
                    (wave_base..wave_base + 64).filter(|&l| l >= threshold && l > k).count() as u32
                };
                active_gt(40) + active_gt(20) + tid
            };
            assert_eq!(got_gs[tid as usize], want, "wrong console semantics at threshold={threshold} tid={tid}");
        }
    }
    for h in [wh.handle, out_flat.handle, out_gs.handle, p_flat.handle, p_gs.handle] {
        m.release(h);
    }
}

/// Offline `MACBOX_PREBUILD=1` compiles compute pipelines directly into the
/// parallel per-kind binary archive slots without allocating runtime handles,
/// flushes them on `archive_stats(true)`, and a subsequent normal run hits the
/// written compute shard through `read_archives_by_kind`.
#[test]
fn prebuild_parallel_archive_writes_compute_shard_and_hits_by_kind() {
    const NAME: &str = "prebuild_parallel_archive_writes_compute_shard_and_hits_by_kind";
    const PHASE: &str = "MACBOX_TEST_PREBUILD_ARCHIVE_PHASE";
    const MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void main_cs(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = tid * 3u + 1u;
}
"#;
    if let Ok(phase) = std::env::var(PHASE) {
        let m = metal().expect("child must have Metal bridge");
        let cache = std::env::var("MACBOX_METAL_CACHE").unwrap();
        let folder = std::fs::read_dir(&cache)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("metal-cache-")))
            .expect("bridge created cache folder");
        let shard = folder.join("pipelines-c-00.metallib");
        let before = m.archive_stats(false);
        match phase.as_str() {
            "prebuild" => {
                assert_eq!(before.enabled, 1, "{before:?}");
                assert_eq!(before.shards_loaded, 0, "{before:?}");
                let p = m.compute_pipeline_msl(MSL, [32, 1, 1]).expect("prebuild compute pipeline");
                assert_eq!(p.handle, 0, "prebuild mode must not allocate a runtime pipeline handle");
                let after = m.archive_stats(true);
                assert!(after.shards_written >= 1, "expected prebuilt shard write: {after:?}");
                assert_eq!(
                    (after.add_failures, after.save_failures, after.rename_failures),
                    (0, 0, 0),
                    "{after:?}"
                );
                assert!(
                    std::fs::metadata(&shard).is_ok_and(|md| md.is_file() && md.len() > 0),
                    "missing compute shard at {shard:?}"
                );
            }
            "hit" => {
                assert_eq!(before.enabled, 0, "{before:?}");
                assert_eq!(before.shards_loaded, 1, "{before:?}");
                let p = m.compute_pipeline_msl(MSL, [32, 1, 1]).expect("compute pipeline from shard");
                assert_ne!(p.handle, 0, "normal mode must return a live pipeline handle");
                let after = m.archive_stats(false);
                assert!(after.hits > before.hits, "expected binary archive hit: {before:?} -> {after:?}");
                assert_eq!(after.misses, before.misses, "unexpected miss: {before:?} -> {after:?}");
                m.release(p.handle);
            }
            other => panic!("unknown phase {other}"),
        }
        return;
    }
    let Some(_m) = bridge(NAME) else { return };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = format!(r"Z:\tmp\macbox-prebuild-archive-test-{}-{nanos}", std::process::id());
    std::fs::create_dir_all(&root).unwrap();
    let exe = std::env::current_exe().unwrap();
    let mut outcome = Ok(());
    for (phase, prebuild, write) in [("prebuild", "1", "1"), ("hit", "0", "0")] {
        let out = std::process::Command::new(&exe)
            .args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
            .env(PHASE, phase)
            .env("MACBOX_PREBUILD", prebuild)
            .env("MACBOX_METAL_CACHE", &root)
            .env("MACBOX_METAL_ARCHIVE_WRITE", write)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if !out.status.success() || !text.contains("1 passed") {
            outcome = Err(format!("phase {phase} failed:\n{text}"));
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    outcome.unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn gpu_detile_handles_more_than_sixteen_batches_in_one_submit() {
    use gdk_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let Some(m) = bridge("gpu_detile_handles_more_than_sixteen_batches_in_one_submit") else { return };
    const SIDE: u32 = 128;
    const ROW: usize = SIDE as usize * 4;
    const BYTES: usize = ROW * SIDE as usize;
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: SIDE,
        height: SIDE,
        depth: 1,
        mips: 1,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    }).unwrap();
    let expected: Vec<u8> = (0..BYTES).map(|i| (i.wrapping_mul(41) ^ (i >> 7)) as u8).collect();
    let input = Memory::new(layout.size as usize);
    layout.tile(input.bytes(), 0, 0, &expected, ROW, BYTES).unwrap();
    let wrapped = m.wrap(input.at, input.len).expect("source buffer");
    let tex = m.texture(TextureArgs {
        kind: texture::kind::TWO,
        format: format::mtl::RGBA8_UNORM,
        width: SIDE.into(), height: SIDE.into(), depth: 1,
        levels: 1, layers: 1, samples: 1, usage: 1, storage: 2,
        ..Default::default()
    }).expect("destination texture");
    let (mut args, sub_base, _) = texture::build_gpu_detile_plan(
        &layout, tex.handle, SIDE, SIDE, false, 0, 0, 0, None,
    ).expect("gpu detile plan");
    args.src_buf = wrapped.handle;
    args.src_offset = sub_base as u64;
    let mut stream = Stream::default();
    for _ in 0..17 {
        stream.detile_upload(&args);
        stream.barrier();
    }
    // Aborting after the overflow allocations must leave the bridge usable.
    let mut bad = stream.words().to_vec();
    bad.push(0xff | (1 << 16));
    assert!(m.submit_words_opts_detailed(&bad, 0).is_err());

    // MetalFX splits a submission into command buffers. Exercise overflow
    // allocations on both sides, including an abort after the first commit.
    let make_mfx = |format, width: u32, height: u32, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format, width: width.into(), height: height.into(), usage, storage: 0,
        ..Default::default()
    }).expect("MetalFX texture");
    let color = make_mfx(format::mtl::RGBA16_FLOAT, 64, 64, 1);
    let depth = make_mfx(format::mtl::R32_FLOAT, 64, 64, 1);
    let motion = make_mfx(format::mtl::RG16_FLOAT, 64, 64, 1);
    let upscale = make_mfx(format::mtl::R32_UINT, 128, 128, 1 | 2 | 16);
    let mut color_px = vec![0x3c00u16; 64 * 64 * 4];
    let mut depth_px = vec![0.5f32; 64 * 64];
    let mut motion_px = vec![0u16; 64 * 64 * 2];
    m.texture_region(color.handle, true, (64, 64), color_px.as_mut_ptr().cast(), 64 * 8);
    m.texture_region(depth.handle, true, (64, 64), depth_px.as_mut_ptr().cast(), 64 * 4);
    m.texture_region(motion.handle, true, (64, 64), motion_px.as_mut_ptr().cast(), 64 * 4);
    stream.temporal_upscale(
        color.handle, depth.handle, motion.handle, 0, 0, upscale.handle,
        [64, 64], [128, 128], [64, 64], [0.0, 0.0], [1.0, 1.0], 1.0, 0.0,
        [0.1, 1000.0, 60.0, 1.0 / 30.0], 0x01 | 0x08 | 0x20 | (1 << 16),
    );
    for _ in 0..17 {
        stream.detile_upload(&args);
        stream.barrier();
    }
    let mut bad_after_split = stream.words().to_vec();
    bad_after_split.push(0xff | (1 << 16));
    assert!(m.submit_words_opts_detailed(&bad_after_split, 0).is_err());
    let serial = m.submit(&mut stream).expect("submit detile batches");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0, "GPU detile failed");

    let output = Memory::new(BYTES);
    let dst = m.wrap(output.at, output.len).expect("download buffer");
    let mut download = Stream::default();
    download.download(tex.handle, 0, 0, [0; 3], [SIDE, SIDE, 1], dst.handle, 0, ROW as u64, BYTES as u64);
    let serial = m.submit(&mut download).expect("download");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0, "download failed");
    assert_eq!(output.bytes(), expected);
    m.release(dst.handle);
    m.release(tex.handle);
    m.release(wrapped.handle);
    for handle in [color.handle, depth.handle, motion.handle, upscale.handle] {
        m.release(handle);
    }
}

#[test]
fn gpu_detile_paged_multi_wrap_matches_cpu_bit_for_bit() {
    use gdk_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let Some(m) = bridge("gpu_detile_paged_multi_wrap_matches_cpu_bit_for_bit") else { return };
    const PAGE: usize = 1 << 16;
    let cases = [
        ("rgba8_64kb_s_off0", 256u32, 256u32, 1u32, 4u32, 1u32, format::mtl::RGBA8_UNORM, false, Swizzle::SW_64KB_S, 0usize),
        ("rgba16f_64kb_d_off4k", 256, 256, 1, 8, 1, format::mtl::RGBA16_FLOAT, false, Swizzle::SW_64KB_D, 0x1000),
        ("bc7_64kb_s_off8k", 512, 512, 1, 16, 4, format::mtl::BC7_RGBA_UNORM, true, Swizzle::SW_64KB_S, 0x2000),
        ("rgba8_4kb_s_off12k", 256, 256, 1, 4, 1, format::mtl::RGBA8_UNORM, false, Swizzle::SW_4KB_S, 0x3000),
    ];
    for (label, w, h, mips, bpe, block, mtl_fmt, compressed, swizzle, page_off) in cases {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block,
            samples: 1,
            swizzle,
        })
        .unwrap();

        let info = &layout.mips[0];
        let row_src = info.width as usize * bpe as usize;
        let lin_len = row_src * info.height as usize;
        let expected: Vec<u8> = (0..lin_len)
            .map(|i| ((i.wrapping_mul(41) ^ (bpe as usize * 17) ^ page_off) & 0xff) as u8)
            .collect();
        let mut flat_tiled = vec![0u8; layout.size as usize];
        layout.tile(&mut flat_tiled, 0, 0, &expected, row_src, lin_len).unwrap();

        let tex = m
            .texture(TextureArgs {
                kind: texture::kind::TWO,
                format: mtl_fmt,
                width: u64::from(w),
                height: u64::from(h),
                depth: 1,
                levels: 1,
                layers: 1,
                samples: 1,
                usage: 1,
                storage: 2,
                ..Default::default()
            })
            .expect("private texture");

        let (mut args, sub_base, sub_len) =
            texture::build_gpu_detile_plan(&layout, tex.handle, w, h, compressed, 0, 0, 0, None)
                .expect("gpu detile plan");
        let sub_bytes = &flat_tiled[sub_base..sub_base + sub_len];
        let total_span = page_off + sub_len;
        let n_pages = total_span.div_ceil(PAGE);
        assert!(n_pages >= 2, "{label}: test must span multiple 64 KiB wraps");

        // Scatter the tiled bytes across `n_pages` separate, disjoint 64 KiB Metal wraps.
        let mut page_mems: Vec<Memory> = Vec::with_capacity(n_pages);
        let mut page_wraps = Vec::with_capacity(n_pages);
        let mut page_gpus: Vec<u64> = Vec::with_capacity(n_pages);
        for pi in 0..n_pages {
            let mem = Memory::new(PAGE);
            let p_lo = pi * PAGE;
            let p_hi = p_lo + PAGE;
            let copy_lo = p_lo.max(page_off);
            let copy_hi = p_hi.min(page_off + sub_len);
            if copy_lo < copy_hi {
                let dst_off = copy_lo - p_lo;
                let src_off = copy_lo - page_off;
                mem.bytes()[dst_off..dst_off + (copy_hi - copy_lo)]
                    .copy_from_slice(&sub_bytes[src_off..src_off + (copy_hi - copy_lo)]);
            }
            let w_buf = m.wrap(mem.at, mem.len).expect("wrap disjoint page");
            page_gpus.push(w_buf.gpu);
            page_wraps.push(w_buf);
            page_mems.push(mem);
        }

        let pt_mem = Memory::new(PAGE);
        let pt_bytes = n_pages * std::mem::size_of::<u64>();
        // SAFETY: `pt_mem` is 64 KiB >= `pt_bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(page_gpus.as_ptr().cast::<u8>(), pt_mem.at, pt_bytes);
        }
        let pt_wrap = m.wrap(pt_mem.at, pt_mem.len).expect("wrap page table");

        args.src_buf = pt_wrap.handle;
        args.src_offset = 0;
        args.src_va = 0;
        args.paged = true;
        args.page_off = page_off as u16;

        let mut s = Stream::default();
        s.detile_upload(&args);
        let serial = m.submit(&mut s).expect("submit paged detile");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "{label}: GPU did not finish");
        assert_eq!(m.errors(), 0, "{label}: paged detile errored");

        let row_dl = row_src.next_multiple_of(256);
        let img_dl = row_dl * info.height as usize;
        let out = Memory::new(img_dl.next_multiple_of(PAGE));
        let ow = m.wrap(out.at, out.len).expect("wrap download");
        let mut ds = Stream::default();
        ds.download(tex.handle, 0, 0, [0; 3], [w, h, 1], ow.handle, 0, row_dl as u64, img_dl as u64);
        let ser = m.submit(&mut ds).expect("submit download");
        assert!(m.wait(ser, Duration::from_secs(5)) >= ser);
        assert_eq!(m.errors(), 0);
        for y in 0..info.height as usize {
            assert_eq!(
                &out.bytes()[y * row_dl..y * row_dl + row_src],
                &expected[y * row_src..(y + 1) * row_src],
                "{label} row {y} mismatch"
            );
        }

        m.release(ow.handle);
        m.release(pt_wrap.handle);
        for w_buf in page_wraps {
            m.release(w_buf.handle);
        }
        m.release(tex.handle);
        drop(page_mems);
        drop(pt_mem);
    }
}

#[test]
fn gpu_detile_mips_and_partial_rows_match_cpu() {
    use gdk_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let Some(m) = bridge("gpu_detile_mips_and_partial_rows_match_cpu") else { return };
    const PAGE: usize = 1 << 16;
    const MIPS: u32 = 8;
    for (mtl_format, element_bytes, block, width, height) in [
        (format::mtl::R8_UNORM, 1u32, 1u32, 129u32, 65u32),
        (format::mtl::RG8_UNORM, 2, 1, 129, 65),
        (format::mtl::RGBA8_UNORM, 4, 1, 129, 65),
        (format::mtl::RGBA16_FLOAT, 8, 1, 129, 65),
        (format::mtl::RGBA32_FLOAT, 16, 1, 129, 65),
        (format::mtl::BC1_RGBA, 8, 4, 132, 68),
        (format::mtl::BC7_RGBA_UNORM, 16, 4, 132, 68),
    ] {
        for swizzle in [
            Swizzle::SW_256B_S, Swizzle::SW_256B_D, Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D,
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d, width, height, depth: 1,
                mips: MIPS, element_bytes, block, samples: 1, swizzle,
            }).unwrap();
            let input = Memory::new((layout.size as usize).next_multiple_of(PAGE));
            let mut expected = Vec::new();
            let mut offsets = Vec::new();
            let mut total = 0usize;
            for (mip, info) in layout.mips.iter().enumerate() {
                let row = info.width as usize * element_bytes as usize;
                let bytes: Vec<u8> = (0..row * info.height as usize)
                    .map(|i| (i.wrapping_mul(41) ^ (i >> 7) ^ (mip * 31)) as u8)
                    .collect();
                layout.tile(input.bytes(), mip as u32, 0, &bytes, row, bytes.len()).unwrap();
                offsets.push(total);
                total += row.next_multiple_of(256) * info.height as usize;
                expected.push(bytes);
            }
            let src = m.wrap(input.at, input.len).expect("source buffer");
            let output = Memory::new(total.next_multiple_of(PAGE));
            let dst = m.wrap(output.at, output.len).expect("download buffer");
            let tex = m.texture(TextureArgs {
                kind: texture::kind::TWO, format: mtl_format,
                width: width.into(), height: height.into(), depth: 1,
                levels: MIPS.into(), layers: 1, samples: 1, usage: 1, storage: 2,
                ..Default::default()
            }).expect("destination texture");
            let mut stream = Stream::default();
            for mip in 0..MIPS {
                let (mut args, base, _) = texture::build_gpu_detile_plan(
                    &layout, tex.handle, width, height, block == 4, 0, mip, 0, None,
                ).expect("gpu detile plan");
                args.src_buf = src.handle;
                args.src_offset = base as u64;
                stream.detile_upload(&args);
            }
            for mip in 0..MIPS {
                let info = &layout.mips[mip as usize];
                let row = (info.width as usize * element_bytes as usize).next_multiple_of(256);
                stream.download(tex.handle, mip, 0, [0; 3], [(width >> mip).max(1), (height >> mip).max(1), 1], dst.handle,
                    offsets[mip as usize] as u64, row as u64, (row * info.height as usize) as u64);
            }
            let errors = m.errors();
            let serial = m.submit(&mut stream).expect("submit mip uploads");
            assert!(m.wait(serial, Duration::from_secs(10)) >= serial);
            assert_eq!(m.errors(), errors, "GPU error for {swizzle:?}, {element_bytes} bytes");
            for mip in 0..MIPS as usize {
                let info = &layout.mips[mip];
                let row = info.width as usize * element_bytes as usize;
                let pitch = row.next_multiple_of(256);
                for y in 0..info.height as usize {
                    assert_eq!(&output.bytes()[offsets[mip] + y * pitch..offsets[mip] + y * pitch + row],
                        &expected[mip][y * row..(y + 1) * row], "{swizzle:?} {element_bytes} bytes mip {mip} row {y}");
                }
            }
            let changed: Vec<u8> = expected[0].iter().map(|b| b ^ 0x5a).collect();
            layout.tile(input.bytes(), 0, 0, &changed, layout.mips[0].width as usize * element_bytes as usize, changed.len()).unwrap();
            let rows = if block == 4 { 2..15 } else { 7..57 };
            let (mut args, base, _) = texture::build_gpu_detile_plan(
                &layout, tex.handle, width, height, block == 4, 0, 0, 0, Some(rows.clone()),
            ).expect("partial gpu detile plan");
            args.src_buf = src.handle;
            args.src_offset = base as u64;
            let row = layout.mips[0].width as usize * element_bytes as usize;
            let pitch = row.next_multiple_of(256);
            let mut stream = Stream::default();
            stream.detile_upload(&args);
            stream.download(tex.handle, 0, 0, [0; 3], [width, height, 1], dst.handle, 0, pitch as u64, (pitch * layout.mips[0].height as usize) as u64);
            let serial = m.submit(&mut stream).expect("submit partial upload");
            assert!(m.wait(serial, Duration::from_secs(10)) >= serial);
            assert_eq!(m.errors(), errors, "GPU partial error for {swizzle:?}, {element_bytes} bytes");
            for y in 0..layout.mips[0].height as usize {
                let want = if rows.contains(&(y as u32)) { &changed } else { &expected[0] };
                assert_eq!(&output.bytes()[y * pitch..y * pitch + row], &want[y * row..(y + 1) * row],
                    "{swizzle:?} {element_bytes} bytes partial row {y}");
            }
            m.release(tex.handle);
            m.release(dst.handle);
            m.release(src.handle);
        }
    }
}
