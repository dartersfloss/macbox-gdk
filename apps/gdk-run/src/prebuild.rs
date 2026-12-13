//! Offline PSO prebuild: translates shaders and compiles Metal/D3D12 host
//! pipelines from captured PSO blueprints (`<cache>/pipelines/blueprints/`)
//! completely outside the title process.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use gdk_gpu::pipeline::blueprints::{BlueprintRecord, BlueprintStore};
use gdk_gpu::pipeline::{self, Prebuild, PrebuildShaderPool};
use gdk_shader::{Container, FourCC, HwStage, native_programs};

use crate::shader::{MAX_FILE, sources};

enum JobSource {
    Blueprint(BlueprintRecord),
    ScannedCompute { hash: [u8; 32], bytes: Vec<u8> },
}

struct Job {
    priority: u8,
    est_bytes: usize,
    source: JobSource,
}

fn default_threads(jobs: Option<usize>) -> usize {
    if let Some(n) = jobs {
        return n.max(1);
    }
    if let Ok(v) = std::env::var("MACBOX_PREBUILD_JOBS")
        && let Ok(n) = v.trim().parse::<usize>()
        && n > 0
    {
        return n;
    }
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
}

/// Scans `paths` for standalone raw DXBC compute containers (`HwStage::Cs`).
fn scan_compute_containers(paths: &[PathBuf]) -> Vec<([u8; 32], Vec<u8>)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            for src in sources(&data) {
                let Some(bytes) = src.bytes() else { continue };
                let size = bytes.get(0x18..0x1c).map_or(0, |b| {
                    u32::from_le_bytes(b.try_into().expect("4")) as usize
                });
                let container = &bytes[..size.min(bytes.len())];
                let Ok(parsed) = Container::parse(container) else {
                    continue;
                };
                let is_cs = parsed
                    .part(FourCC::DXIL)
                    .or_else(|| parsed.part(FourCC::ACCC))
                    .and_then(|part| native_programs(part.data).ok())
                    .is_some_and(|progs| progs.iter().any(|np| np.stage == HwStage::Cs));
                if !is_cs {
                    continue;
                }
                let hash = *blake3::hash(container).as_bytes();
                if seen.insert(hash) {
                    out.push((hash, container.to_vec()));
                }
            }
        }
    }
    out
}

pub fn run(
    paths: Vec<PathBuf>,
    jobs: Option<usize>,
    early_only: bool,
    compute_only: bool,
    limit: Option<usize>,
    rebuild: bool,
    status: bool,
) -> Result<()> {
    let started = Instant::now();
    // Enable archive-only prebuild mode before the Metal bridge initializes.
    pipeline::enable_prebuild_mode();

    let cfg = gdk_core::Config::load()?;
    let shaders_dir = cfg.cache_subdir("shaders")?;
    let pipelines_dir = cfg.cache_subdir("pipelines")?;
    let _ = gdk_gpu::shader_cache::use_shader_cache(shaders_dir);
    pipeline::use_pipeline_cache(pipelines_dir.clone());

    let store = BlueprintStore::open(&pipelines_dir)?;
    let scanned = if paths.is_empty() {
        Vec::new()
    } else {
        scan_compute_containers(&paths)
    };

    let mut seen_keys = HashSet::new();
    let mut total_candidates = 0usize;
    let mut already_prebuilt = 0usize;
    let mut missing_containers = 0usize;
    let mut todo: Vec<Job> = Vec::new();

    for rec in store.blueprints() {
        if compute_only && !rec.compute {
            continue;
        }
        let key = if rec.compute {
            Prebuild::compute_key(rec.stages[0].1)
        } else {
            let Some(state_bytes) = rec.graphics_bytes.as_deref() else {
                continue;
            };
            let Some(k) = Prebuild::graphics_blueprint_key(&rec.stages, state_bytes) else {
                continue;
            };
            k
        };
        if !seen_keys.insert(key.clone()) {
            continue;
        }
        let is_early = pipeline::wanted_early(&key);
        if early_only && !is_early {
            continue;
        }
        total_candidates += 1;
        if !rebuild && pipeline::prebuilt(&key) {
            already_prebuilt += 1;
            continue;
        }
        let mut est_bytes = 0usize;
        let mut all_present = true;
        for &(_, hash) in &rec.stages {
            if let Some(len) = store.container_len(&hash) {
                est_bytes = est_bytes.saturating_add(len as usize);
            } else {
                all_present = false;
                break;
            }
        }
        if !all_present {
            missing_containers += 1;
            continue;
        }
        let priority = if is_early {
            0
        } else if rec.compute {
            1
        } else {
            2
        };
        todo.push(Job {
            priority,
            est_bytes,
            source: JobSource::Blueprint(rec.clone()),
        });
    }

    for (hash, bytes) in scanned {
        let key = Prebuild::compute_key(hash);
        if !seen_keys.insert(key.clone()) {
            continue;
        }
        let is_early = pipeline::wanted_early(&key);
        if early_only && !is_early {
            continue;
        }
        total_candidates += 1;
        if !rebuild && pipeline::prebuilt(&key) {
            already_prebuilt += 1;
            continue;
        }
        todo.push(Job {
            priority: if is_early { 0 } else { 1 },
            est_bytes: bytes.len(),
            source: JobSource::ScannedCompute { hash, bytes },
        });
    }

    if status {
        println!("blueprints_dir   {}", store.dir().display());
        println!("blueprints       {}", store.blueprints().len());
        println!("containers       {}", store.containers_len());
        println!("early_pipelines  {}", pipeline::early_count());
        println!("prebuilt_cached  {}", pipeline::prebuilt_count());
        println!("matching         {total_candidates}");
        println!("already_prebuilt {already_prebuilt}");
        println!("pending          {}", todo.len());
        if missing_containers > 0 {
            println!("missing_shaders  {missing_containers}");
        }
        if let Some(summary) = pipeline::metal_archive_summary() {
            println!("metal_archive    {summary}");
        }
        return Ok(());
    }

    if total_candidates == 0 {
        anyhow::bail!(
            "no PSO blueprints found in {}; launch your title once or run './macbox.sh prebuild --capture <title.exe>' to capture blueprints first",
            store.dir().display()
        );
    }

    if todo.is_empty() {
        println!(
            "prebuild: all {already_prebuilt} matching pipelines are already prebuilt (use --rebuild to force)"
        );
        if let Some(summary) = pipeline::metal_archive_summary() {
            println!("metal_archive    {summary}");
        }
        return Ok(());
    }

    // Longest Processing Time (LPT) within each priority tier: early-used
    // pipelines first, then compute, then remaining graphics.
    todo.sort_unstable_by_key(|j| (j.priority, Reverse(j.est_bytes)));
    if let Some(cap) = limit {
        todo.truncate(cap);
    }

    let mut use_counts: HashMap<(&'static str, [u8; 32]), usize> = HashMap::new();
    for job in &todo {
        match &job.source {
            JobSource::Blueprint(rec) => {
                for &(stage, hash) in &rec.stages {
                    *use_counts.entry((stage, hash)).or_default() += 1;
                }
            }
            JobSource::ScannedCompute { hash, .. } => {
                *use_counts.entry(("compute", *hash)).or_default() += 1;
            }
        }
    }
    let pool = PrebuildShaderPool::new(use_counts);
    let total = todo.len();
    let threads = default_threads(jobs).min(total).max(1);
    println!(
        "prebuild: building {total} pipelines ({already_prebuilt} already cached, {missing_containers} missing shaders) on {threads} threads..."
    );

    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let built = AtomicUsize::new(0);
    let refused = AtomicUsize::new(0);
    let finished = AtomicBool::new(false);
    let reasons: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());

    std::thread::scope(|s| {
        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            workers.push(s.spawn(|| {
                let mut pack = store.open_pack().ok();
                while let Some(job) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let pre = match &job.source {
                        JobSource::Blueprint(rec) => {
                            if rec.compute {
                                let hash = rec.stages[0].1;
                                Prebuild::compute_pooled(
                                    hash,
                                    || {
                                        let loc = store.container_loc(&hash)?;
                                        let file = pack.as_mut()?;
                                        BlueprintStore::read_container(file, loc, &hash)
                                    },
                                    &pool,
                                )
                            } else if let Some(state_bytes) = rec.graphics_bytes.as_deref() {
                                Prebuild::graphics_blueprint_pooled(
                                    &rec.stages,
                                    state_bytes,
                                    |hash| {
                                        let loc = store.container_loc(&hash)?;
                                        let file = pack.as_mut()?;
                                        BlueprintStore::read_container(file, loc, &hash)
                                    },
                                    &pool,
                                )
                            } else {
                                None
                            }
                        }
                        JobSource::ScannedCompute { hash, bytes } => {
                            Prebuild::compute_pooled(*hash, || Some(bytes.clone()), &pool)
                        }
                    };
                    let Some(pre) = pre else {
                        refused.fetch_add(1, Ordering::Relaxed);
                        *reasons
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .entry("missing or corrupt container".into())
                            .or_default() += 1;
                        done.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    match pre.make() {
                        Ok(()) => {
                            built.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(why) => {
                            refused.fetch_add(1, Ordering::Relaxed);
                            *reasons
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .entry(why)
                                .or_default() += 1;
                        }
                    }
                    pool.release(&pre);
                    done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        let mut last_done = 0usize;
        while !finished.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_secs(1));
            let d = done.load(Ordering::Relaxed);
            let b = built.load(Ordering::Relaxed);
            let r = refused.load(Ordering::Relaxed);
            let secs = started.elapsed().as_secs_f64();
            if d != last_done || d == total {
                let pct = (d as f64 / total as f64) * 100.0;
                let rate = if secs > 0.0 { d as f64 / secs } else { 0.0 };
                println!(
                    "  [{secs:6.1}s] prebuild: {d}/{total} ({pct:5.1}%)  built={b} refused={r}  {rate:5.1}/s"
                );
                last_done = d;
            }
            if d >= total {
                finished.store(true, Ordering::Relaxed);
            }
        }

        for w in workers {
            let _ = w.join();
        }
    });

    pipeline::save_pipeline_cache();
    let elapsed = started.elapsed().as_secs_f64();
    let built = built.into_inner();
    let refused = refused.into_inner();
    let (sh_hits, sh_misses) = gdk_gpu::shader_cache::counts();
    println!(
        "prebuild done in {elapsed:.1}s: built={built}, already_prebuilt={already_prebuilt}, refused={refused}, shaders=(cached={sh_hits}, translated={sh_misses})"
    );
    let reasons = reasons.into_inner().unwrap_or_else(|e| e.into_inner());
    if !reasons.is_empty() {
        let mut sorted: Vec<_> = reasons.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("refusal reasons:");
        for (why, count) in sorted.into_iter().take(10) {
            println!("  {count:>7}  {why}");
        }
    }
    if let Some(summary) = pipeline::metal_archive_summary() {
        println!("metal_archive    {summary}");
    }
    Ok(())
}
