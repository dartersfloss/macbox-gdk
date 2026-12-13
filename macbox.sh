#!/bin/sh
# MacBox GDK ergonomic macOS CLI wrapper for tools/macos/run.sh.
# Replaces long MACBOX_* environment variable prefixes with clean flags and presets.
set -eu

ROOT="$(cd "$(dirname "$0")" && pwd)"

usage() {
    cat <<'EOF'
MacBox GDK macOS CLI

Usage:
  ./macbox.sh                                  Auto-detect Mac RAM & launch last title (or pick .exe)
  ./macbox.sh <title.exe>                      Auto-detect Mac RAM & launch <title.exe>
  ./macbox.sh run [OPTIONS] <title.exe> [-- <title-args>...]
  ./macbox.sh prebuild [OPTIONS] [--capture <title.exe>] [scan-dirs...]
  ./macbox.sh precompile [--jobs N] [--no-paired-waves] <game-dir>
  ./macbox.sh inspect <title.exe>
  ./macbox.sh config
  ./macbox.sh test
  ./macbox.sh --help

Presets (--preset <name>, auto-selected from Mac RAM if omitted; explicit flags always override):
  low-ram     <=18 GiB Mac:  Series S, 1280x720, no retina, max tex 128, FG off, tight RAM
  balanced    19–36 GiB Mac: Series S, 1280x720, no retina, max tex 256, FG on
  high        37–48 GiB Mac: Series S, 1600x900, no retina, full textures, FG on
  quality     >48 GiB Mac:   Series X, 1920x1080, no retina, full textures, full render scale, FG on
  bench       Benchmark:     Series S, 1280x720, no retina, max tex 256, FG off, stats=2, log=info

Console & Backend:
  --console <series-s|series-x>   Emulated console profile (default: series-x, or preset)
  --gpu <metal|d3d12>             GPU backend (default: metal)
  --arm64 | --no-arm64            Use native ARM64 Wine 12 + ARM64EC instead of Rosetta CrossOver Wine
                                  (MACBOX_WINE_ARM64; see docs/macos-arm64.md)
  --arm64ec | --no-arm64ec        Toggle native ARM64EC gdk-run.exe under ARM64 Wine (MACBOX_ARM64EC)
  --no-execute                    Pass to gdk-run without --execute

Display & Upscaling:
  --window <WxH>                  Max window size, e.g. 1280x720 or 1920x1080
  --fullscreen | --no-fullscreen  Borderless window over the whole display under the pointer
                                  (MACBOX_FULLSCREEN); moved to another display, it fills that one.
                                  --window is then ignored. The title renders at the same
                                  resolution; only upscaling and frame generation output grow
  --retina | --no-retina          Toggle Retina HiDPI backing (MACBOX_METAL_RETINA)
  --fg | --no-fg                  Toggle MetalFX Frame Generation (MACBOX_METALFX_FG). It needs
                                  the title's FidelityFX temporal upscaler (depth and motion
                                  vectors); some titles use it only with --console series-s or
                                  another upscaler setting. The HUD shows FG only when it works
  --fg-auto                       Frame generation for titles that do their own anti-aliasing and
                                  never run that upscaler (MACBOX_FG_AUTO=1, see docs/macos.md).
                                  Turns --fg on, also over a preset's FG off; --no-fg or
                                  MACBOX_METALFX_FG=0 keeps FG off and drops --fg-auto
  --fps-hud | --no-fps-hud        In-window FPS/RAM HUD at launch; ` toggles it (MACBOX_FPS_HUD)

Memory & Textures:
  --max-tex-dim <px>              Cap streamed compressed texture dim: 0 (off), 128, 256, 512, 1024
  --rt-compress | --no-rt-compress  Toggle lossless TBDR render-target compression
  --texback <1|0|spec>            GPU->CPU texture copy-back (MACBOX_TEXTURE_BACK)

GPU, Shaders & Streaming:
  --serial-compute <0|direct|pipeline|1>  Compute barrier mode (default: 0)
  --fast-ir <nobounds|nan|0|1|2|3>        Metal IR converter fast mode (default: nobounds)
  --paired-waves | --no-paired-waves      Toggle paired wave64 compute lowering
  --read-watch | --no-read-watch  Toggle CPU read-watch diagnostics for texback
  --fault-tracking | --no-fault-tracking  Toggle write-fault page tracking
  --dstorage-workers <N>          DirectStorage worker thread count (default: 6)
  --prewarm                       Translate and compile every pipeline the title creates as it
                                  creates it (MACBOX_PREWARM_ALL=1). Run once after a rebuild that
                                  changed the shader translator, with the same flags you play with,
                                  wait at the title screen until 'host pipelines all made'
                                  stops coming back (it is logged after every batch, the first
                                  within seconds), then quit and play normally.
                                  tools/macos/prewarm.sh waits for that on its own.

Paths & Caches:
  --cache-dir <dir>               Shader/pipeline cache dir (default: ~/Library/Caches/macbox-gdk/cache)
  --metal-cache <dir>             Metal binary archive cache dir
  --data-dir <dir>                External runtime data/save dir (MACBOX_DATA_DIR)
  --game-dir <dir>                Override game directory (MACBOX_GAME_DIR)
  --config <file>                 Config file path (MACBOX_CONFIG)

Input (Keyboard & Mouse):
  --keymap <pc|legacy>            Keyboard layout (default: pc — true PC gaming binds)
  --mouse-sens <float>            Mouse look sensitivity multiplier (default: 1.0)
  --mouse-deadzone <float>        Right-stick deadzone compensation (default: 0.16)
  --no-steer-ramp                 Disable smooth analog steering ramp on A/D
  --one-pad                       The title sees one pad, always there, fed by the keyboard, the
                                  mouse and every controller, so they work at the same time
                                  (MACBOX_ONE_PAD=1); two controllers are then one player

Logging & Debugging:
  --stats <0|1|2|3>               Metal telemetry level (0=off, 2=GPU/CPU breakdown, 3=per-shader)
  --log <off|error|warn|info|debug|trace>  Log level (MACBOX_LOG)
  --quiet                         Shorthand for --stats 0 --log error
  --mute                          Silence the title's audio output, e.g. for automated runs
                                  (MACBOX_MUTE=1)
  --diagnostics                   Build with the diagnostics Cargo feature
  --dry-run                       Print resolved env vars and command without launching
EOF
}

if [ $# -gt 0 ]; then
case "$1" in
    -h|--help|help)
        usage
        exit 0
        ;;
    test)
        shift
        cd "$ROOT"
        export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
        cargo xtask policy
        exec sh tools/macos/test-metal.sh "$@"
        ;;
    prebuild)
        shift
        export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
        export MACBOX_CACHE_DIR="${MACBOX_CACHE_DIR:-$HOME/Library/Caches/macbox-gdk/cache}"
        export MACBOX_METAL_CACHE="${MACBOX_METAL_CACHE:-$HOME/Library/Caches/macbox-gdk/metal-cache}"
        PB_CAPTURE_EXE=""
        PB_CAPTURE_TIMEOUT="${MACBOX_CAPTURE_TIMEOUT:-300}"
        PB_CONSOLE=""
        PB_MUTE="1"
        PB_DRY_RUN=0
        PB_JOBS=""
        PB_ALL=0
        PB_EARLY_ONLY=0
        PB_COMPUTE_ONLY=0
        PB_LIMIT=""
        PB_REBUILD=0
        PB_STATUS=0
        while [ $# -gt 0 ]; do
            case "$1" in
                --jobs)
                    [ $# -ge 2 ] || { echo "macbox: --jobs requires a value" >&2; exit 1; }
                    PB_JOBS="$2"; shift 2 ;;
                --jobs=*)
                    PB_JOBS="${1#*=}"; shift ;;
                --all)
                    PB_ALL=1; shift ;;
                --early-only)
                    PB_EARLY_ONLY=1; shift ;;
                --compute-only)
                    PB_COMPUTE_ONLY=1; shift ;;
                --limit)
                    [ $# -ge 2 ] || { echo "macbox: --limit requires a value" >&2; exit 1; }
                    PB_LIMIT="$2"; shift 2 ;;
                --limit=*)
                    PB_LIMIT="${1#*=}"; shift ;;
                --rebuild)
                    PB_REBUILD=1; shift ;;
                --status)
                    PB_STATUS=1; shift ;;
                --capture)
                    [ $# -ge 2 ] || { echo "macbox: --capture requires a <title.exe> path" >&2; exit 1; }
                    PB_CAPTURE_EXE="$2"; shift 2 ;;
                --capture=*)
                    PB_CAPTURE_EXE="${1#*=}"; shift ;;
                --capture-timeout)
                    [ $# -ge 2 ] || { echo "macbox: --capture-timeout requires seconds" >&2; exit 1; }
                    PB_CAPTURE_TIMEOUT="$2"; shift 2 ;;
                --capture-timeout=*)
                    PB_CAPTURE_TIMEOUT="${1#*=}"; shift ;;
                --console)
                    [ $# -ge 2 ] || { echo "macbox: --console requires a value" >&2; exit 1; }
                    PB_CONSOLE="$2"; shift 2 ;;
                --console=*)
                    PB_CONSOLE="${1#*=}"; shift ;;
                --arm64)
                    export MACBOX_WINE_ARM64="1"; shift ;;
                --no-arm64)
                    export MACBOX_WINE_ARM64="0"; shift ;;
                --arm64ec)
                    export MACBOX_ARM64EC="1"; shift ;;
                --no-arm64ec)
                    export MACBOX_ARM64EC="0"; shift ;;
                --gpu)
                    [ $# -ge 2 ] || { echo "macbox: --gpu requires a value" >&2; exit 1; }
                    export MACBOX_GPU="$2"; shift 2 ;;
                --gpu=*)
                    export MACBOX_GPU="${1#*=}"; shift ;;
                --fast-ir)
                    [ $# -ge 2 ] || { echo "macbox: --fast-ir requires a value" >&2; exit 1; }
                    export MACBOX_METAL_FAST_IR="$2"; shift 2 ;;
                --fast-ir=*)
                    export MACBOX_METAL_FAST_IR="${1#*=}"; shift ;;
                --paired-waves)
                    export MACBOX_PAIRED_WAVES="1"; shift ;;
                --no-paired-waves)
                    export MACBOX_PAIRED_WAVES="0"; shift ;;
                --hw-rt)
                    export MACBOX_METAL_HW_RT="1"; shift ;;
                --no-hw-rt)
                    export MACBOX_METAL_HW_RT="0"; shift ;;
                --mtl4-compiler)
                    [ $# -ge 2 ] || { echo "macbox: --mtl4-compiler requires 0 or 1" >&2; exit 1; }
                    export MACBOX_METAL_MTL4_COMPILER="$2"; shift 2 ;;
                --mtl4-compiler=*)
                    export MACBOX_METAL_MTL4_COMPILER="${1#*=}"; shift ;;
                --cache-dir)
                    [ $# -ge 2 ] || { echo "macbox: --cache-dir requires a value" >&2; exit 1; }
                    export MACBOX_CACHE_DIR="$2"; shift 2 ;;
                --cache-dir=*)
                    export MACBOX_CACHE_DIR="${1#*=}"; shift ;;
                --metal-cache)
                    [ $# -ge 2 ] || { echo "macbox: --metal-cache requires a value" >&2; exit 1; }
                    export MACBOX_METAL_CACHE="$2"; shift 2 ;;
                --metal-cache=*)
                    export MACBOX_METAL_CACHE="${1#*=}"; shift ;;
                --mute)
                    PB_MUTE="1"; shift ;;
                --no-mute)
                    PB_MUTE="0"; shift ;;
                --dry-run)
                    PB_DRY_RUN=1; shift ;;
                --)
                    shift; break ;;
                -*)
                    echo "macbox: unknown prebuild option '$1'" >&2; exit 1 ;;
                *)
                    break ;;
            esac
        done
        if [ "$PB_DRY_RUN" -eq 1 ]; then
            echo "Resolved prebuild command:"
            if [ -n "$PB_CAPTURE_EXE" ]; then
                printf '  Phase 1 (capture): MACBOX_PSO_BLUEPRINTS=1 MACBOX_PSO_CAPTURE_ONLY=1 MACBOX_PIPELINE_SKIP=1 sh %s/tools/macos/run.sh run --execute' "$ROOT"
                [ -n "$PB_CONSOLE" ] && printf ' --console %s' "$PB_CONSOLE"
                printf ' %s\n' "$PB_CAPTURE_EXE"
            fi
            printf '  Phase 2 (offline): MACBOX_PREBUILD=1 MACBOX_GAME_MODE=0 sh %s/tools/macos/run.sh prebuild' "$ROOT"
            [ -n "$PB_JOBS" ] && printf ' --jobs %s' "$PB_JOBS"
            [ "$PB_ALL" -eq 1 ] && printf ' --all'
            [ "$PB_EARLY_ONLY" -eq 1 ] && printf ' --early-only'
            [ "$PB_COMPUTE_ONLY" -eq 1 ] && printf ' --compute-only'
            [ -n "$PB_LIMIT" ] && printf ' --limit %s' "$PB_LIMIT"
            [ "$PB_REBUILD" -eq 1 ] && printf ' --rebuild'
            [ "$PB_STATUS" -eq 1 ] && printf ' --status'
            for extra in "$@"; do
                printf ' %s' "$extra"
            done
            printf '\n'
            exit 0
        fi
        if [ -n "$PB_CAPTURE_EXE" ]; then
            CAPTURE_LOG="$(mktemp -t macbox-capture.XXXXXX.log)"
            CAP_PID=""
            cap_cleanup() {
                if [ -n "$CAP_PID" ] && kill -0 "$CAP_PID" 2>/dev/null; then
                    kill -TERM "$CAP_PID" 2>/dev/null || true
                    wait "$CAP_PID" 2>/dev/null || true
                fi
                rm -f "$CAPTURE_LOG"
            }
            trap cap_cleanup EXIT
            trap 'exit 130' INT
            trap 'exit 143' TERM
            echo "macbox prebuild: Phase 1 — capturing PSO blueprints from $PB_CAPTURE_EXE (timeout=${PB_CAPTURE_TIMEOUT}s)..."
            if [ -n "$PB_CONSOLE" ]; then
                MACBOX_GPU="${MACBOX_GPU:-metal}" \
                MACBOX_PSO_BLUEPRINTS=1 \
                MACBOX_PSO_CAPTURE_ONLY=1 \
                MACBOX_PIPELINE_SKIP=1 \
                MACBOX_MUTE="$PB_MUTE" \
                MACBOX_LOG=info \
                MACBOX_METAL_RETINA=0 \
                MACBOX_WINDOW_MAX="${MACBOX_WINDOW_MAX:-1280x720}" \
                  sh "$ROOT/tools/macos/run.sh" run --execute --console "$PB_CONSOLE" "$PB_CAPTURE_EXE" >"$CAPTURE_LOG" 2>&1 &
            else
                MACBOX_GPU="${MACBOX_GPU:-metal}" \
                MACBOX_PSO_BLUEPRINTS=1 \
                MACBOX_PSO_CAPTURE_ONLY=1 \
                MACBOX_PIPELINE_SKIP=1 \
                MACBOX_MUTE="$PB_MUTE" \
                MACBOX_LOG=info \
                MACBOX_METAL_RETINA=0 \
                MACBOX_WINDOW_MAX="${MACBOX_WINDOW_MAX:-1280x720}" \
                  sh "$ROOT/tools/macos/run.sh" run --execute "$PB_CAPTURE_EXE" >"$CAPTURE_LOG" 2>&1 &
            fi
            CAP_PID=$!
            ESC="$(printf '\033')"
            cap_plain() { sed "s/${ESC}\[[0-9;]*m//g" "$CAPTURE_LOG" 2>/dev/null; }
            CAP_ELAPSED=0
            CAP_IDLE=0
            CAP_LAST=""
            while kill -0 "$CAP_PID" 2>/dev/null && [ "$CAP_ELAPSED" -lt "$PB_CAPTURE_TIMEOUT" ]; do
                sleep 3
                CAP_ELAPSED=$((CAP_ELAPSED + 3))
                CAP_LINE=$(cap_plain | grep -o 'blueprints=[0-9]* containers=[0-9]*' | tail -n 1 || true)
                if [ -n "$CAP_LINE" ] && [ "$CAP_LINE" != "$CAP_LAST" ]; then
                    echo "  [${CAP_ELAPSED}s] captured $CAP_LINE"
                    CAP_LAST="$CAP_LINE"
                    CAP_IDLE=0
                elif [ -n "$CAP_LINE" ]; then
                    CAP_IDLE=$((CAP_IDLE + 3))
                fi
                if [ -n "$CAP_LAST" ] && [ "$CAP_IDLE" -ge 15 ]; then
                    echo "macbox prebuild: blueprint capture stabilized ($CAP_LAST); stopping title cleanly..."
                    break
                fi
            done
            if kill -0 "$CAP_PID" 2>/dev/null; then
                kill -TERM "$CAP_PID" 2>/dev/null || true
                wait "$CAP_PID" 2>/dev/null || true
            else
                wait "$CAP_PID" 2>/dev/null || true
            fi
            CAP_PID=""
            rm -f "$CAPTURE_LOG"
            trap - EXIT INT TERM
            echo "macbox prebuild: Phase 2 — compiling pipelines offline (MACBOX_PREBUILD=1)..."
        fi
        # Build positional arg list for `gdk-run prebuild` while keeping scan paths intact.
        set -- "$@"
        PB_ARGS_COUNT=$#
        if [ "$PB_STATUS" -eq 1 ]; then set -- --status "$@"; fi
        if [ "$PB_REBUILD" -eq 1 ]; then set -- --rebuild "$@"; fi
        if [ -n "$PB_LIMIT" ]; then set -- --limit "$PB_LIMIT" "$@"; fi
        if [ "$PB_COMPUTE_ONLY" -eq 1 ]; then set -- --compute-only "$@"; fi
        if [ "$PB_EARLY_ONLY" -eq 1 ]; then set -- --early-only "$@"; fi
        if [ "$PB_ALL" -eq 1 ]; then set -- --all "$@"; fi
        if [ -n "$PB_JOBS" ]; then set -- --jobs "$PB_JOBS" "$@"; fi
        _pb_unused=$PB_ARGS_COUNT
        MACBOX_PREBUILD=1 MACBOX_GAME_MODE=0 exec sh "$ROOT/tools/macos/run.sh" prebuild "$@"
        ;;
    precompile)
        shift
        export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
        export MACBOX_CACHE_DIR="${MACBOX_CACHE_DIR:-$HOME/Library/Caches/macbox-gdk/cache}"
        export MACBOX_METAL_CACHE="${MACBOX_METAL_CACHE:-$HOME/Library/Caches/macbox-gdk/metal-cache}"
        PC_JOBS=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --jobs)
                    [ $# -ge 2 ] || { echo "macbox: --jobs requires a value" >&2; exit 1; }
                    PC_JOBS="$2"; shift 2 ;;
                --jobs=*)
                    PC_JOBS="${1#*=}"; shift ;;
                --no-paired-waves)
                    export MACBOX_PAIRED_WAVES="0"; shift ;;
                --paired-waves)
                    export MACBOX_PAIRED_WAVES="1"; shift ;;
                --cache-dir)
                    [ $# -ge 2 ] || { echo "macbox: --cache-dir requires a value" >&2; exit 1; }
                    export MACBOX_CACHE_DIR="$2"; shift 2 ;;
                --cache-dir=*)
                    export MACBOX_CACHE_DIR="${1#*=}"; shift ;;
                *)
                    break ;;
            esac
        done
        if [ -n "$PC_JOBS" ]; then
            exec sh "$ROOT/tools/macos/run.sh" translate --cache --jobs "$PC_JOBS" "$@"
        else
            exec sh "$ROOT/tools/macos/run.sh" translate --cache "$@"
        fi
        ;;
    config|inspect)
        sub="$1"
        shift
        exec sh "$ROOT/tools/macos/run.sh" "$sub" "$@"
        ;;
    run)
        shift
        ;;
    -*)
        # Treat leading flags (e.g. `./macbox.sh --preset balanced game.exe`) as `run`.
        ;;
    *)
        # Treat a direct executable path (e.g. `./macbox.sh /path/to/title.exe`) as `run`.
        if [ ! -f "$1" ]; then
            echo "macbox: unknown command or missing file '$1'" >&2
            echo "Usage: ./macbox.sh [title.exe]  (run './macbox.sh --help' for all options)" >&2
            exit 1
        fi
        ;;
esac
fi

# Defaults (empty = let run.sh / host auto-tuning decide)
PRESET=""
CONSOLE=""
EXECUTE=1
DRY_RUN=0

ENV_GPU=""
ENV_WINE_ARM64=""
ENV_ARM64EC=""
ENV_WINDOW=""
ENV_FULLSCREEN=""
ENV_RETINA=""
ENV_FG=""
FG_FLAG=""
ENV_FG_AUTO=""
ENV_HUD=""
ENV_MAX_TEX_DIM=""
ENV_SPILL_SHADERS=""
ENV_LAZY_CPU_WRAPS=""
ENV_COLD_UNRESIDENT=""
ENV_RESIDENCY_DETACH=""
ENV_MLOCK_XMEM=""
ENV_TIGHT_HEAPS=""
ENV_TEX_UNUSED_MB=""
ENV_SPLIT_WRAPS_MB=""
ENV_METAL_BUDGET=""
ENV_PHYS_CHUNK_MB=""
ENV_PIPELINE_WORKERS=""
ENV_RT_COMPRESS=""
ENV_HW_RT=""
ENV_TEXBACK=""
ENV_SERIAL_COMPUTE=""
ENV_FAST_IR=""
ENV_PAIRED_WAVES=""
ENV_PAIRED_MAX_VGPRS=""
ENV_RENDER_SCALE=""
ENV_SHADER_OVERRIDE_DIR=""
ENV_READ_WATCH=""
ENV_FAULT_TRACKING=""
ENV_DSTORAGE_WORKERS=""
ENV_CACHE_DIR="${MACBOX_CACHE_DIR:-$HOME/Library/Caches/macbox-gdk/cache}"
ENV_METAL_CACHE="${MACBOX_METAL_CACHE:-$HOME/Library/Caches/macbox-gdk/metal-cache}"
ENV_DATA_DIR=""
ENV_GAME_DIR=""
ENV_CONFIG=""
ENV_STATS=""
ENV_LOG=""
ENV_DIAGNOSTICS=""
ENV_KEYMAP=""
ENV_MOUSE_SENS=""
ENV_MOUSE_DEADZONE=""
ENV_STEER_RAMP=""
ENV_ONE_PAD=""
ENV_PREWARM=""
ENV_MUTE=""

require_val() {
    [ $# -ge 2 ] || { echo "macbox: option '$1' requires a value" >&2; exit 1; }
}

preset_val() {
    eval "_pv_cur=\${$2-}"
    if [ -n "$_pv_cur" ]; then
        eval "$1=\"\$_pv_cur\""
    else
        eval "$1=\"\$3\""
    fi
}

apply_preset() {
    case "$1" in
        low-ram)
            CONSOLE="series-s"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1280x720"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "0"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "128"
            preset_val ENV_FG MACBOX_METALFX_FG "0"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "0"
            preset_val ENV_RENDER_SCALE MACBOX_RENDER_SCALE "0.75"
            preset_val ENV_SPILL_SHADERS MACBOX_SPILL_SHADERS "1"
            preset_val ENV_LAZY_CPU_WRAPS MACBOX_METAL_LAZY_CPU_WRAPS "1"
            preset_val ENV_COLD_UNRESIDENT MACBOX_COLD_UNRESIDENT "0"
            preset_val ENV_RESIDENCY_DETACH MACBOX_METAL_RESIDENCY_DETACH "1"
            preset_val ENV_MLOCK_XMEM MACBOX_MLOCK_XMEM "0"
            preset_val ENV_TIGHT_HEAPS MACBOX_TIGHT_HEAPS "1"
            preset_val ENV_TEX_UNUSED_MB MACBOX_TEXTURE_UNUSED_MB "32"
            preset_val ENV_SPLIT_WRAPS_MB MACBOX_SPLIT_WRAPS_MB "32"
            preset_val ENV_METAL_BUDGET MACBOX_METAL_BUDGET_GB "2"
            preset_val ENV_PHYS_CHUNK_MB MACBOX_METAL_PHYS_CHUNK_MB "16"
            preset_val ENV_DSTORAGE_WORKERS MACBOX_DSTORAGE_WORKERS "3"
            preset_val ENV_PIPELINE_WORKERS MACBOX_PIPELINE_WORKERS "3"
            ;;
        balanced)
            CONSOLE="series-s"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1280x720"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "0"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "256"
            preset_val ENV_FG MACBOX_METALFX_FG "1"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "1"
            preset_val ENV_PAIRED_MAX_VGPRS MACBOX_PAIRED_MAX_VGPRS "36"
            preset_val ENV_SPLIT_WRAPS_MB MACBOX_SPLIT_WRAPS_MB "32"
            preset_val ENV_RENDER_SCALE MACBOX_RENDER_SCALE "0.75"
            ;;
        high)
            # Between balanced and quality: keeps balanced's Series S profile
            # and FG settings (FG keeps running there) with quality's full
            # textures and a larger output window.
            CONSOLE="series-s"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1600x900"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "0"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "0"
            preset_val ENV_FG MACBOX_METALFX_FG "1"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "1"
            preset_val ENV_PAIRED_MAX_VGPRS MACBOX_PAIRED_MAX_VGPRS "36"
            ;;
        quality)
            CONSOLE="series-x"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1920x1080"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "0"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "0"
            preset_val ENV_FG MACBOX_METALFX_FG "1"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "1"
            preset_val ENV_PAIRED_MAX_VGPRS MACBOX_PAIRED_MAX_VGPRS "64"
            # Full internal render resolution: the title's own upscaler
            # ratio, never the reduced MACBOX_RENDER_SCALE of the smaller
            # presets (an explicit environment value or --render-scale wins).
            preset_val ENV_RENDER_SCALE MACBOX_RENDER_SCALE "1.0"
            ;;
        bench)
            CONSOLE="series-s"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1280x720"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "0"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "256"
            preset_val ENV_FG MACBOX_METALFX_FG "0"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "0"
            preset_val ENV_STATS MACBOX_METAL_STATS "2"
            preset_val ENV_LOG MACBOX_LOG "info"
            ;;
        *)
            echo "macbox: unknown preset '$1' (expected: low-ram, balanced, high, quality, bench)" >&2
            exit 1
            ;;
    esac
}

DETECTED_GIB=0
detect_preset() {
    MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    case "$MEM_BYTES" in ''|*[!0-9]*) MEM_BYTES=0 ;; esac
    DETECTED_GIB=$((MEM_BYTES / 1073741824))
    if [ "$DETECTED_GIB" -eq 0 ]; then
        PRESET="balanced"
    elif [ "$DETECTED_GIB" -le 18 ]; then
        PRESET="low-ram"
    elif [ "$DETECTED_GIB" -le 36 ]; then
        PRESET="balanced"
    elif [ "$DETECTED_GIB" -le 48 ]; then
        # Series X can grow a much larger unified-memory working set. Keep
        # the automatic path on Series S through 48 GiB. A 36 GiB report
        # found `balanced` stable where `quality` hit device page faults.
        PRESET="high"
    else
        PRESET="quality"
    fi
    apply_preset "$PRESET"
}

# Pass 1: find --preset first so explicit flags always override it regardless of order.
i=1
while [ "$i" -le "$#" ]; do
    eval "arg=\${$i}"
    if [ "$arg" = "--" ]; then
        break
    elif [ "$arg" = "--preset" ]; then
        next=$((i + 1))
        [ "$next" -le "$#" ] || { echo "macbox: option '--preset' requires a value" >&2; exit 1; }
        eval "PRESET=\${$next}"
        apply_preset "$PRESET"
        i=$((i + 2))
        continue
    elif [ "${arg#--preset=}" != "$arg" ]; then
        PRESET="${arg#--preset=}"
        apply_preset "$PRESET"
    fi
    i=$((i + 1))
done

AUTO_PRESET=0
if [ -z "$PRESET" ]; then
    detect_preset
    AUTO_PRESET=1
fi

# Pass 2: parse flags and leave optional title arguments in the positional list.
TARGET_EXE=""
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage; exit 0 ;;
        --preset)
            require_val "$@"; shift 2 ;;
        --preset=*)
            shift ;;
        --console)
            require_val "$@"; CONSOLE="$2"; shift 2 ;;
        --console=*)
            CONSOLE="${1#*=}"; shift ;;
        --gpu)
            require_val "$@"; ENV_GPU="$2"; shift 2 ;;
        --gpu=*)
            ENV_GPU="${1#*=}"; shift ;;
        --arm64)
            ENV_WINE_ARM64="1"; shift ;;
        --no-arm64)
            ENV_WINE_ARM64="0"; shift ;;
        --arm64ec)
            ENV_ARM64EC="1"; shift ;;
        --no-arm64ec)
            ENV_ARM64EC="0"; shift ;;
        --execute)
            EXECUTE=1; shift ;;
        --no-execute)
            EXECUTE=0; shift ;;
        --window)
            require_val "$@"; ENV_WINDOW="$2"; shift 2 ;;
        --window=*)
            ENV_WINDOW="${1#*=}"; shift ;;
        --fullscreen)
            ENV_FULLSCREEN="1"; shift ;;
        --no-fullscreen)
            ENV_FULLSCREEN="0"; shift ;;
        --retina)
            ENV_RETINA="1"; shift ;;
        --no-retina)
            ENV_RETINA="0"; shift ;;
        --fg)
            ENV_FG="1"; FG_FLAG=1; shift ;;
        --no-fg)
            ENV_FG="0"; FG_FLAG=1; shift ;;
        --fg-auto)
            ENV_FG_AUTO="1"; shift ;;
        --fps-hud)
            ENV_HUD="1"; shift ;;
        --no-fps-hud)
            ENV_HUD="0"; shift ;;
        --max-tex-dim)
            require_val "$@"; ENV_MAX_TEX_DIM="$2"; shift 2 ;;
        --max-tex-dim=*)
            ENV_MAX_TEX_DIM="${1#*=}"; shift ;;
        --rt-compress)
            ENV_RT_COMPRESS="1"; shift ;;
        --no-rt-compress)
            ENV_RT_COMPRESS="0"; shift ;;
        --texback)
            require_val "$@"; ENV_TEXBACK="$2"; shift 2 ;;
        --texback=*)
            ENV_TEXBACK="${1#*=}"; shift ;;
        --serial-compute)
            require_val "$@"; ENV_SERIAL_COMPUTE="$2"; shift 2 ;;
        --serial-compute=*)
            ENV_SERIAL_COMPUTE="${1#*=}"; shift ;;
        --fast-ir)
            require_val "$@"; ENV_FAST_IR="$2"; shift 2 ;;
        --fast-ir=*)
            ENV_FAST_IR="${1#*=}"; shift ;;
        --paired-waves)
            ENV_PAIRED_WAVES="1"; shift ;;
        --no-paired-waves)
            ENV_PAIRED_WAVES="0"; shift ;;
        --render-scale)
            require_val "$@"; ENV_RENDER_SCALE="$2"; shift 2 ;;
        --render-scale=*)
            ENV_RENDER_SCALE="${1#*=}"; shift ;;
        --shader-dir)
            require_val "$@"; ENV_SHADER_OVERRIDE_DIR="$2"; shift 2 ;;
        --shader-dir=*)
            ENV_SHADER_OVERRIDE_DIR="${1#*=}"; shift ;;
        --read-watch)
            ENV_READ_WATCH="1"; shift ;;
        --no-read-watch)
            ENV_READ_WATCH="0"; shift ;;
        --fault-tracking)
            ENV_FAULT_TRACKING="1"; shift ;;
        --no-fault-tracking)
            ENV_FAULT_TRACKING="0"; shift ;;
        --dstorage-workers)
            require_val "$@"; ENV_DSTORAGE_WORKERS="$2"; shift 2 ;;
        --dstorage-workers=*)
            ENV_DSTORAGE_WORKERS="${1#*=}"; shift ;;
        --cache-dir)
            require_val "$@"; ENV_CACHE_DIR="$2"; shift 2 ;;
        --cache-dir=*)
            ENV_CACHE_DIR="${1#*=}"; shift ;;
        --metal-cache)
            require_val "$@"; ENV_METAL_CACHE="$2"; shift 2 ;;
        --metal-cache=*)
            ENV_METAL_CACHE="${1#*=}"; shift ;;
        --data-dir)
            require_val "$@"; ENV_DATA_DIR="$2"; shift 2 ;;
        --data-dir=*)
            ENV_DATA_DIR="${1#*=}"; shift ;;
        --game-dir)
            require_val "$@"; ENV_GAME_DIR="$2"; shift 2 ;;
        --game-dir=*)
            ENV_GAME_DIR="${1#*=}"; shift ;;
        --config)
            require_val "$@"; ENV_CONFIG="$2"; shift 2 ;;
        --config=*)
            ENV_CONFIG="${1#*=}"; shift ;;
        --stats)
            require_val "$@"; ENV_STATS="$2"; shift 2 ;;
        --stats=*)
            ENV_STATS="${1#*=}"; shift ;;
        --log)
            require_val "$@"; ENV_LOG="$2"; shift 2 ;;
        --log=*)
            ENV_LOG="${1#*=}"; shift ;;
        --quiet)
            ENV_STATS="0"; ENV_LOG="error"; shift ;;
        --keymap)
            require_val "$@"; ENV_KEYMAP="$2"; shift 2 ;;
        --keymap=*)
            ENV_KEYMAP="${1#*=}"; shift ;;
        --mouse-sens)
            require_val "$@"; ENV_MOUSE_SENS="$2"; shift 2 ;;
        --mouse-sens=*)
            ENV_MOUSE_SENS="${1#*=}"; shift ;;
        --mouse-deadzone)
            require_val "$@"; ENV_MOUSE_DEADZONE="$2"; shift 2 ;;
        --mouse-deadzone=*)
            ENV_MOUSE_DEADZONE="${1#*=}"; shift ;;
        --no-steer-ramp)
            ENV_STEER_RAMP="0"; shift ;;
        --steer-ramp)
            ENV_STEER_RAMP="1"; shift ;;
        --one-pad)
            ENV_ONE_PAD="1"; shift ;;
        --diagnostics)
            ENV_DIAGNOSTICS="1"; shift ;;
        --prewarm)
            ENV_PREWARM="1"; shift ;;
        --mute)
            ENV_MUTE="1"; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        --)
            break ;;
        -*)
            echo "macbox: unknown option '$1' (run './macbox.sh --help' for usage)" >&2
            exit 1 ;;
        *)
            TARGET_EXE="$1"
            shift
            break ;;
    esac
done

# MACBOX_FG_AUTO does nothing without frame generation: --fg-auto turns it on
# over a preset's default, but --fg/--no-fg and MACBOX_METALFX_FG win.
if [ -n "$ENV_FG_AUTO" ]; then
    [ -n "$FG_FLAG" ] || preset_val ENV_FG MACBOX_METALFX_FG "1"
    case "$ENV_FG" in
        0|[Ff][Aa][Ll][Ss][Ee]|[Oo][Ff][Ff])
            if [ -n "$FG_FLAG" ]; then _fg_off="--no-fg"; else _fg_off="MACBOX_METALFX_FG=$ENV_FG"; fi
            echo "macbox: --fg-auto ignored: frame generation is off ($_fg_off)" >&2
            ENV_FG_AUTO="" ;;
    esac
fi

LAST_TITLE_FILE="$HOME/.config/macbox-gdk/last-title.txt"
if [ -z "$TARGET_EXE" ]; then
    if [ -f "$LAST_TITLE_FILE" ]; then
        SAVED_EXE="$(cat "$LAST_TITLE_FILE" 2>/dev/null || true)"
        if [ -n "$SAVED_EXE" ] && [ -f "$SAVED_EXE" ]; then
            TARGET_EXE="$SAVED_EXE"
            echo "macbox: resuming last title: $TARGET_EXE"
        fi
    fi
fi
if [ -z "$TARGET_EXE" ] && command -v osascript >/dev/null 2>&1; then
    TARGET_EXE="$(osascript -e 'POSIX path of (choose file with prompt "Select Xbox Series executable (.exe) to run with MacBox GDK" of type {"exe"})' 2>/dev/null || true)"
fi
[ -n "$TARGET_EXE" ] || {
    echo "macbox: missing <title.exe> argument" >&2
    echo "Example: ./macbox.sh /path/to/title.exe" >&2
    exit 1
}

if [ "$DRY_RUN" -eq 0 ] && [ -f "$TARGET_EXE" ]; then
    mkdir -p "$HOME/.config/macbox-gdk" 2>/dev/null || true
    printf '%s\n' "$TARGET_EXE" > "$LAST_TITLE_FILE" 2>/dev/null || true
fi

if [ "$AUTO_PRESET" -eq 1 ]; then
    echo "macbox: detected ${DETECTED_GIB} GiB Mac -> auto preset '$PRESET' (override with --preset low-ram|balanced|high|quality|bench)"
else
    echo "macbox: using preset '$PRESET'"
fi
echo "macbox: controls: click window to capture mouse, F8 to release, WASD move, Space jump, Shift sprint"

export_if_set() {
    if [ -n "$2" ]; then
        export "$1=$2"
        if [ "$DRY_RUN" -eq 1 ]; then
            printf '  %s=%s\n' "$1" "$2"
        fi
    fi
}

if [ "$DRY_RUN" -eq 1 ]; then
    echo "Resolved environment:"
fi

export_if_set MACBOX_GPU "$ENV_GPU"
export_if_set MACBOX_WINE_ARM64 "$ENV_WINE_ARM64"
export_if_set MACBOX_ARM64EC "$ENV_ARM64EC"
export_if_set MACBOX_WINDOW_MAX "$ENV_WINDOW"
export_if_set MACBOX_FULLSCREEN "$ENV_FULLSCREEN"
export_if_set MACBOX_METAL_RETINA "$ENV_RETINA"
export_if_set MACBOX_METALFX_FG "$ENV_FG"
export_if_set MACBOX_FG_AUTO "$ENV_FG_AUTO"
export_if_set MACBOX_FPS_HUD "$ENV_HUD"
# The Metal bridge reads MACBOX_METAL_FPS_OVERLAY first, then MACBOX_FPS_HUD; ` (left of 1) or fn+F7 toggles it in game.
export_if_set MACBOX_METAL_FPS_OVERLAY "$ENV_HUD"
export_if_set MACBOX_METAL_MAX_TEX_DIM "$ENV_MAX_TEX_DIM"
export_if_set MACBOX_SPILL_SHADERS "$ENV_SPILL_SHADERS"
export_if_set MACBOX_METAL_LAZY_CPU_WRAPS "$ENV_LAZY_CPU_WRAPS"
export_if_set MACBOX_COLD_UNRESIDENT "$ENV_COLD_UNRESIDENT"
export_if_set MACBOX_METAL_RESIDENCY_DETACH "$ENV_RESIDENCY_DETACH"
export_if_set MACBOX_MLOCK_XMEM "$ENV_MLOCK_XMEM"
export_if_set MACBOX_TIGHT_HEAPS "$ENV_TIGHT_HEAPS"
export_if_set MACBOX_TEXTURE_UNUSED_MB "$ENV_TEX_UNUSED_MB"
export_if_set MACBOX_SPLIT_WRAPS_MB "$ENV_SPLIT_WRAPS_MB"
export_if_set MACBOX_METAL_BUDGET_GB "$ENV_METAL_BUDGET"
export_if_set MACBOX_METAL_PHYS_CHUNK_MB "$ENV_PHYS_CHUNK_MB"
export_if_set MACBOX_PIPELINE_WORKERS "$ENV_PIPELINE_WORKERS"
export_if_set MACBOX_METAL_RT_COMPRESS "$ENV_RT_COMPRESS"
export_if_set MACBOX_METAL_HW_RT "$ENV_HW_RT"
export_if_set MACBOX_TEXTURE_BACK "$ENV_TEXBACK"
export_if_set MACBOX_METAL_SERIAL_COMPUTE "$ENV_SERIAL_COMPUTE"
export_if_set MACBOX_METAL_FAST_IR "$ENV_FAST_IR"
export_if_set MACBOX_PAIRED_WAVES "$ENV_PAIRED_WAVES"
export_if_set MACBOX_PAIRED_MAX_VGPRS "$ENV_PAIRED_MAX_VGPRS"
export_if_set MACBOX_RENDER_SCALE "$ENV_RENDER_SCALE"
export_if_set MACBOX_SHADER_OVERRIDE_DIR "$ENV_SHADER_OVERRIDE_DIR"
export_if_set MACBOX_READ_WATCH "$ENV_READ_WATCH"
export_if_set MACBOX_FAULT_TRACKING "$ENV_FAULT_TRACKING"
export_if_set MACBOX_DSTORAGE_WORKERS "$ENV_DSTORAGE_WORKERS"
export_if_set MACBOX_CACHE_DIR "$ENV_CACHE_DIR"
export_if_set MACBOX_METAL_CACHE "$ENV_METAL_CACHE"
export_if_set MACBOX_DATA_DIR "$ENV_DATA_DIR"
export_if_set MACBOX_GAME_DIR "$ENV_GAME_DIR"
export_if_set MACBOX_CONFIG "$ENV_CONFIG"
export_if_set MACBOX_METAL_STATS "$ENV_STATS"
export_if_set MACBOX_LOG "$ENV_LOG"
export_if_set MACBOX_DIAGNOSTICS "$ENV_DIAGNOSTICS"
export_if_set MACBOX_KEYMAP "$ENV_KEYMAP"
export_if_set MACBOX_MOUSE_SENS "$ENV_MOUSE_SENS"
export_if_set MACBOX_MOUSE_DEADZONE "$ENV_MOUSE_DEADZONE"
export_if_set MACBOX_STEER_RAMP "$ENV_STEER_RAMP"
export_if_set MACBOX_ONE_PAD "$ENV_ONE_PAD"
export_if_set MACBOX_PREWARM_ALL "$ENV_PREWARM"
export_if_set MACBOX_MUTE "$ENV_MUTE"
if [ -n "$ENV_PREWARM" ] && [ "$DRY_RUN" -eq 0 ]; then
    echo "macbox: prewarm: every pipeline the title creates is translated and compiled now;"
    echo "macbox: prewarm: 'host pipelines all made' is logged after every batch; wait at the title screen until it stops"
    echo "macbox: prewarm: coming back and the pipeline counts stop growing, then quit and relaunch without --prewarm"
fi

# Build gdk-run argument list while preserving any trailing `-- <title-args>` verbatim.
if [ "$DRY_RUN" -eq 1 ]; then
    printf 'Command:\n  sh %s/tools/macos/run.sh run' "$ROOT"
    [ "$EXECUTE" -eq 1 ] && printf ' --execute'
    [ -n "$CONSOLE" ] && printf ' --console %s' "$CONSOLE"
    printf ' %s' "$TARGET_EXE"
    for extra in "$@"; do
        printf ' %s' "$extra"
    done
    printf '\n'
    exit 0
fi

export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"

if [ "$EXECUTE" -eq 1 ] && [ -n "$CONSOLE" ]; then
    exec sh "$ROOT/tools/macos/run.sh" run --execute --console "$CONSOLE" "$TARGET_EXE" "$@"
elif [ "$EXECUTE" -eq 1 ]; then
    exec sh "$ROOT/tools/macos/run.sh" run --execute "$TARGET_EXE" "$@"
elif [ -n "$CONSOLE" ]; then
    exec sh "$ROOT/tools/macos/run.sh" run --console "$CONSOLE" "$TARGET_EXE" "$@"
else
    exec sh "$ROOT/tools/macos/run.sh" run "$TARGET_EXE" "$@"
fi
