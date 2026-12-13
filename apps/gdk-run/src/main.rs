//! `macbox`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod pad_effects;
mod plugins;
#[cfg(windows)]
mod prebuild;
mod replay;
mod run;
mod shader;
mod title_hooks;
#[cfg(windows)]
mod translate;

use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "gdk-run",
    version,
    about = "General-purpose Xbox Series X|S (GDK) compatibility runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find standalone DXBC/DXIL shader containers in files or directories
    /// and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every standalone DXBC/DXIL shader container found through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`MACBOX_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Translate for a host whose waves have at most 32 lanes (NVIDIA,
        /// Intel, Apple Silicon): wave64 compute programs in halves.
        /// With `--pipelines`, set by the GPU that makes them.
        #[arg(long, conflicts_with = "cache")]
        wave32: bool,
        /// Positive worker thread count (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// Only translate into the shader cache `run` reads (the warm-up):
        /// every container found, once, nothing else checked or listed.
        #[arg(long, conflicts_with_all = ["validate", "list"])]
        cache: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesS)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Run a captured frame's GPU work again without the title, with what
    /// it costs and experiments on it (docs/replay.md).
    Replay(Box<replay::Replay>),
    /// Pre-translate shaders and compile host pipelines offline from captured
    /// PSO blueprints (`<cache>/pipelines/blueprints/`), outside the title.
    Prebuild {
        /// Optional paths to scan for standalone raw DXBC compute shaders in
        /// addition to captured blueprints.
        paths: Vec<PathBuf>,
        /// Positive worker thread count (default: logical cores).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// Prebuild every captured pipeline (compute + all graphics), instead of
        /// the default `early + compute` (or compute-only on a fresh install).
        #[arg(long)]
        all: bool,
        /// Only prebuild pipelines listed in early-pipelines.txt.
        #[arg(long)]
        early_only: bool,
        /// Only prebuild compute pipelines.
        #[arg(long)]
        compute_only: bool,
        /// Build at most N pipelines (useful for smoke testing).
        #[arg(long)]
        limit: Option<usize>,
        /// Rebuild pipelines even if already recorded in prebuilt-metal-pipelines.txt.
        #[arg(long)]
        rebuild: bool,
        /// Print captured blueprint and prebuild cache counts without compiling.
        #[arg(long)]
        status: bool,
    },
    /// Show the resolved configuration and check it.
    Config,
    /// Check the host D3D12 device for mesh shaders and shader model 6.6.
    GpuCheck,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// Per-thread heap global allocator so shader translation, descriptor sync, and
/// command recording threads do not contend on the system/Wine heap lock.
#[cfg(not(all(windows, feature = "diagnostics")))]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Diagnostics: the heap bytes Rust code holds, for the statistics.
#[cfg(all(windows, feature = "diagnostics"))]
#[global_allocator]
static ALLOC: gdk_gpu::Counting<mimalloc::MiMalloc> = gdk_gpu::Counting(mimalloc::MiMalloc);

/// Starts mimalloc. Its own start is a TLS callback placed with MSVC-only
/// pragmas (`.CRT$XLB`), which this clang gnullvm build ignores, so it
/// never runs and mimalloc counts as still loading for good: it then makes
/// no arenas and takes every 64 KiB and 512 KiB page straight from the OS,
/// never giving one back, which grew the process by gigabytes an hour.
#[cfg(all(windows, target_env = "gnu", target_abi = "llvm"))]
fn start_mimalloc() {
    unsafe extern "C" {
        fn _mi_preloading() -> bool;
        fn _mi_auto_process_init();
    }
    // SAFETY: mimalloc's own start, on the main thread before any other
    // thread of ours, as its process-attach callback would have run it.
    unsafe {
        if _mi_preloading() {
            _mi_auto_process_init();
        }
    }
}

/// Tells mimalloc of each thread's end, which its own callback (in the
/// same MSVC-only section as its start) never does in this build. A
/// thread mimalloc never hears end keeps its partly used pages for good:
/// the blocks other threads free there later are never used again, and
/// short-lived threads left gigabytes an hour that way while the live heap
/// stayed flat. `XLY` sorts after std's `XLB` callback, so Rust's
/// thread-local destructors have freed theirs first.
#[cfg(all(windows, target_env = "gnu", target_abi = "llvm"))]
#[used]
#[unsafe(link_section = ".CRT$XLY")]
static MIMALLOC_THREAD_DONE: unsafe extern "system" fn(*mut std::ffi::c_void, u32, *mut std::ffi::c_void) =
    mimalloc_thread_done;

#[cfg(all(windows, target_env = "gnu", target_abi = "llvm"))]
unsafe extern "system" fn mimalloc_thread_done(_: *mut std::ffi::c_void, reason: u32, _: *mut std::ffi::c_void) {
    const DLL_THREAD_DETACH: u32 = 3;
    unsafe extern "C" {
        fn mi_thread_done();
    }
    if reason == DLL_THREAD_DETACH {
        // SAFETY: mimalloc's own end of thread, on the ending thread, as
        // its callback would run it; a thread that never allocated has
        // nothing to hand back.
        unsafe { mi_thread_done() };
    }
}

fn main() -> Result<()> {
    #[cfg(all(windows, target_env = "gnu", target_abi = "llvm"))]
    start_mimalloc();
    gdk_core::logging::init("info");
    // The audio recorder `run` starts for `MACBOX_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if gdk_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            jobs,
            cache: true,
            ..
        } => {
            #[cfg(windows)]
            {
                translate::warm(paths, jobs.map(NonZeroUsize::get))
            }
            #[cfg(not(windows))]
            {
                let _ = (paths, jobs);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            cache: false,
            wave32,
        } => {
            #[cfg(windows)]
            {
                translate::run(
                    paths,
                    validate,
                    pipelines,
                    list,
                    jobs.map(NonZeroUsize::get),
                    wave32,
                )
            }
            // Translation checks shaders with the Windows DXC host, which
            // other hosts do not have yet.
            #[cfg(not(windows))]
            {
                let _ = (paths, validate, pipelines, list, jobs, wave32);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args,
        } => {
            // MACBOX_TITLE_ARGV=1: the title's argv is its exe and the
            // arguments after `--`, not MacBox's whole command line, for a
            // title that reads a switch from argv[1].
            if std::env::var("MACBOX_TITLE_ARGV").as_deref() == Ok("1") {
                gdk_hle::modules::kernel::set_title_argv(&exe.to_string_lossy(), &title_args);
            }
            let code = run::run(&exe, unimplemented, strict, execute, console)?;
            if code != 0 {
                // Preserve all 32 bits of the Windows process status.
                std::process::exit(code as i32);
            }
            Ok(())
        }
        Command::Replay(options) => replay::run(*options),
        Command::Prebuild {
            paths,
            jobs,
            all,
            early_only,
            compute_only,
            limit,
            rebuild,
            status,
        } => {
            #[cfg(windows)]
            {
                prebuild::run(
                    paths,
                    jobs.map(NonZeroUsize::get),
                    all,
                    early_only,
                    compute_only,
                    limit,
                    rebuild,
                    status,
                )
            }
            #[cfg(not(windows))]
            {
                let _ = (paths, jobs, all, early_only, compute_only, limit, rebuild, status);
                anyhow::bail!(
                    "prebuild requires the Windows/Wine build; on macOS run ./macbox.sh prebuild or tools/macos/run.sh prebuild"
                )
            }
        }
        Command::Config => show_config(),
        Command::GpuCheck => gpu_check(),
    }
}

#[cfg(windows)]
fn gpu_check() -> Result<()> {
    let support = gdk_gpu::host_mesh_support()
        .ok_or_else(|| anyhow::anyhow!("could not initialise MacBox's D3D12 host"))?;
    let status = |feature| match feature {
        Some(true) => "supported",
        Some(false) => "unsupported",
        None => "query failed",
    };
    println!("Mesh shaders: {}", status(support.mesh_shaders));
    println!("Shader model 6.6: {}", status(support.shader_model_6_6));
    anyhow::ensure!(
        support.supported(),
        "could not confirm both mesh pipeline requirements"
    );
    Ok(())
}

#[cfg(not(windows))]
fn gpu_check() -> Result<()> {
    anyhow::bail!(
        "gpu-check requires the Windows build of MacBox. On macOS run tools/macos/run.sh gpu-check"
    )
}

fn show_config() -> Result<()> {
    let cfg = gdk_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    println!("fidelityfx  : {}", status(&cfg.fidelityfx_dir));
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    check_policy(&cfg)
}

/// Reports each configured path the asset policy refuses, and fails if
/// there is one, so that `macbox config` exits nonzero.
fn check_policy(cfg: &gdk_core::Config) -> Result<()> {
    let mut violations = 0;
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = gdk_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
            violations += 1;
        }
    }
    anyhow::ensure!(
        violations == 0,
        "{violations} configured path(s) violate the asset policy"
    );
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = gdk_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see macbox.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::check_policy;

    #[test]
    fn run_defaults_to_series_s_and_accepts_series_x() {
        use clap::Parser;
        use super::{Cli, Command, Console};

        let default = Cli::try_parse_from(["gdk-run", "run", "probe.exe"]).unwrap();
        assert!(matches!(default.command, Command::Run { console: Console::SeriesS, .. }));
        let explicit = Cli::try_parse_from(["gdk-run", "run", "probe.exe", "--console", "series-x"]).unwrap();
        assert!(matches!(explicit.command, Command::Run { console: Console::SeriesX, .. }));
    }

    #[test]
    fn prebuild_subcommand_parses_flags() {
        use clap::Parser;
        use super::{Cli, Command};

        let parsed = Cli::try_parse_from([
            "gdk-run",
            "prebuild",
            "--jobs",
            "8",
            "--all",
            "--early-only",
            "--compute-only",
            "--limit",
            "50",
            "--rebuild",
            "--status",
        ])
        .unwrap();
        match parsed.command {
            Command::Prebuild {
                paths,
                jobs,
                all,
                early_only,
                compute_only,
                limit,
                rebuild,
                status,
            } => {
                assert!(paths.is_empty());
                assert_eq!(jobs.map(std::num::NonZeroUsize::get), Some(8));
                assert!(all);
                assert!(early_only);
                assert!(compute_only);
                assert_eq!(limit, Some(50));
                assert!(rebuild);
                assert!(status);
            }
            _ => panic!("expected Prebuild"),
        }
    }

    fn outside() -> PathBuf {
        std::env::temp_dir().join("macbox-config-test")
    }

    #[test]
    fn config_check_passes_paths_outside_the_repository() {
        let cfg = gdk_core::Config {
            cache_dir: outside().join("cache"),
            data_dir: outside().join("data"),
            ..Default::default()
        };
        assert!(check_policy(&cfg).is_ok());
    }

    #[test]
    fn config_check_fails_a_path_inside_the_repository() {
        let cfg = gdk_core::Config {
            game_dir: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("game")),
            cache_dir: outside().join("cache"),
            data_dir: outside().join("data"),
            ..Default::default()
        };
        let err = check_policy(&cfg).unwrap_err();
        assert!(err.to_string().contains("1 configured path"), "{err}");
    }
}

#[cfg(all(test, windows, target_env = "gnu", target_abi = "llvm"))]
mod mimalloc_start_tests {
    unsafe extern "C" {
        fn _mi_preloading() -> bool;
        fn mi_process_info(
            elapsed: *mut usize,
            user: *mut usize,
            system: *mut usize,
            rss: *mut usize,
            peak_rss: *mut usize,
            commit: *mut usize,
            peak_commit: *mut usize,
            faults: *mut usize,
        );
    }

    fn committed() -> usize {
        let mut v = [0usize; 8];
        let [a, b, c, d, e, f, g, h] = &mut v;
        // SAFETY: mimalloc fills the eight counters.
        unsafe { mi_process_info(a, b, c, d, e, f, g, h) };
        v[5]
    }

    /// Rounds of many small and medium blocks, made and freed on fresh
    /// threads.
    fn churn() {
        for _ in 0..40 {
            std::thread::spawn(|| {
                let blocks: Vec<Vec<u8>> = (0..2000).map(|i| vec![1u8; 64 + (i % 7) * 4000]).collect();
                std::hint::black_box(&blocks);
            })
            .join()
            .unwrap();
        }
    }

    /// The loader never starts mimalloc in this build; once we start it,
    /// freed pages are used again, so churn no longer grows its memory.
    /// One test, as both need mimalloc started and the first checks that
    /// nothing started it before.
    #[test]
    fn started_mimalloc_reuses_freed_pages() {
        // SAFETY: reads mimalloc's own flag.
        assert!(unsafe { _mi_preloading() }, "the loader started mimalloc after all");
        super::start_mimalloc();
        // SAFETY: as above.
        assert!(!unsafe { _mi_preloading() });
        churn();
        let after_first = committed();
        churn();
        churn();
        let grew = committed().saturating_sub(after_first);
        assert!(grew < 64 << 20, "churn grew committed memory by {} MiB", grew >> 20);
        ended_threads_give_their_pages_back();
    }

    /// One round: a thread makes blocks of many sizes, hands them to a
    /// thread that lives on, and ends; the blocks are freed only after it
    /// is gone.
    fn exit_round(keeper: &std::sync::mpsc::Sender<Vec<Vec<u8>>>) {
        let keeper = keeper.clone();
        std::thread::spawn(move || {
            let mut blocks: Vec<Vec<u8>> = (0..3000).map(|i| vec![2u8; 64 + (i % 9) * 900]).collect();
            blocks.extend((1..=120).map(|i| vec![3u8; i * 40]));
            keeper.send(blocks).unwrap();
        })
        .join()
        .unwrap();
    }

    /// Blocks outliving the thread that made them, a few of many sizes
    /// among them, are freed elsewhere after it ends. Unless mimalloc hears
    /// of the thread's end its partly used pages stay its own for good: 1500
    /// rounds held about 7 GiB.
    fn ended_threads_give_their_pages_back() {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<Vec<u8>>>();
        let (freed_tx, freed_rx) = std::sync::mpsc::channel::<()>();
        let freer = std::thread::spawn(move || {
            for blocks in rx {
                drop(blocks);
                freed_tx.send(()).unwrap();
            }
        });
        for _ in 0..20 {
            exit_round(&tx);
            freed_rx.recv().unwrap();
        }
        let before = committed();
        for _ in 0..1500 {
            exit_round(&tx);
            freed_rx.recv().unwrap();
        }
        let grew = committed().saturating_sub(before);
        drop(tx);
        freer.join().unwrap();
        assert!(grew < 64 << 20, "rounds of ended threads grew committed memory by {} MiB", grew >> 20);
    }
}
