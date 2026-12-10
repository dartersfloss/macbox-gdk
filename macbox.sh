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
  ./macbox.sh precompile [--jobs N] [--no-paired-waves] <game-dir>
  ./macbox.sh inspect <title.exe>
  ./macbox.sh config
  ./macbox.sh test
  ./macbox.sh --help

Presets (--preset <name>, auto-selected from Mac RAM if omitted; explicit flags always override):
  low-ram     <=18 GiB Mac:  Series S, 1280x720, no retina, max tex 128, FG off, tight RAM
  balanced    24 GiB Mac:    Series S, 1280x720, no retina, max tex 256, FG on
  quality     32+ GiB Mac:   Series X, 1920x1080, no retina, full textures, FG on
  bench       Benchmark:     Series S, 1280x720, no retina, max tex 256, FG off, stats=2, log=info

Console & Backend:
  --console <series-s|series-x>   Emulated console profile (default: series-x, or preset)
  --gpu <metal|d3d12>             GPU backend (default: metal)
  --no-execute                    Pass to gdk-run without --execute

Display & Upscaling:
  --window <WxH>                  Max window size, e.g. 1280x720 or 1920x1080
  --fullscreen | --no-fullscreen  Borderless window over the whole display under the pointer
                                  (MACBOX_FULLSCREEN); moved to another display, it fills that one.
                                  --window is then ignored. The title renders at the same
                                  resolution; only upscaling and frame generation output grow
  --retina | --no-retina          Toggle Retina HiDPI backing (MACBOX_METAL_RETINA)
  --fg | --no-fg                  Toggle MetalFX Frame Generation (MACBOX_METALFX_FG)
  --fps-hud | --no-fps-hud        Toggle in-window FPS/RAM HUD (MACBOX_FPS_HUD)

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
                                  wait at the title screen until the log says
                                  'host pipelines all made', then quit and play normally.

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

Logging & Debugging:
  --stats <0|1|2|3>               Metal telemetry level (0=off, 2=GPU/CPU breakdown, 3=per-shader)
  --log <off|error|warn|info|debug|trace>  Log level (MACBOX_LOG)
  --quiet                         Shorthand for --stats 0 --log error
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
    precompile)
        shift
        export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
        export MACBOX_CACHE_DIR="${MACBOX_CACHE_DIR:-$HOME/Library/Caches/macbox-gdk/cache}"
        export MACBOX_METAL_CACHE="${MACBOX_METAL_CACHE:-$HOME/Library/Caches/macbox-gdk/metal-cache}"
        PC_ARGS=""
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
ENV_WINDOW=""
ENV_FULLSCREEN=""
ENV_RETINA=""
ENV_FG=""
ENV_HUD=""
ENV_MAX_TEX_DIM=""
ENV_SPILL_SHADERS=""
ENV_LAZY_CPU_WRAPS=""
ENV_COLD_UNRESIDENT=""
ENV_MLOCK_XMEM=""
ENV_TIGHT_HEAPS=""
ENV_TEX_UNUSED_MB=""
ENV_SPLIT_WRAPS_MB=""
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
ENV_PREWARM=""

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
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "1"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "128"
            preset_val ENV_FG MACBOX_METALFX_FG "0"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "0"
            preset_val ENV_RENDER_SCALE MACBOX_RENDER_SCALE "0.75"
            preset_val ENV_SPILL_SHADERS MACBOX_SPILL_SHADERS "1"
            preset_val ENV_LAZY_CPU_WRAPS MACBOX_METAL_LAZY_CPU_WRAPS "1"
            preset_val ENV_COLD_UNRESIDENT MACBOX_COLD_UNRESIDENT "1"
            preset_val ENV_MLOCK_XMEM MACBOX_MLOCK_XMEM "0"
            preset_val ENV_TIGHT_HEAPS MACBOX_TIGHT_HEAPS "1"
            preset_val ENV_TEX_UNUSED_MB MACBOX_TEXTURE_UNUSED_MB "32"
            preset_val ENV_SPLIT_WRAPS_MB MACBOX_SPLIT_WRAPS_MB "32"
            preset_val ENV_DSTORAGE_WORKERS MACBOX_DSTORAGE_WORKERS "3"
            preset_val ENV_PIPELINE_WORKERS MACBOX_PIPELINE_WORKERS "3"
            ;;
        balanced)
            CONSOLE="series-s"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1280x720"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "1"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "256"
            preset_val ENV_FG MACBOX_METALFX_FG "1"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "1"
            preset_val ENV_PAIRED_MAX_VGPRS MACBOX_PAIRED_MAX_VGPRS "36"
            preset_val ENV_SPLIT_WRAPS_MB MACBOX_SPLIT_WRAPS_MB "32"
            preset_val ENV_RENDER_SCALE MACBOX_RENDER_SCALE "0.75"
            ;;
        quality)
            CONSOLE="series-x"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1920x1080"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "1"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "0"
            preset_val ENV_FG MACBOX_METALFX_FG "1"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "1"
            preset_val ENV_PAIRED_MAX_VGPRS MACBOX_PAIRED_MAX_VGPRS "64"
            ;;
        bench)
            CONSOLE="series-s"
            preset_val ENV_WINDOW MACBOX_WINDOW_MAX "1280x720"
            preset_val ENV_RETINA MACBOX_METAL_RETINA "0"
            preset_val ENV_RT_COMPRESS MACBOX_METAL_RT_COMPRESS "1"
            preset_val ENV_HW_RT MACBOX_METAL_HW_RT "0"
            preset_val ENV_MAX_TEX_DIM MACBOX_METAL_MAX_TEX_DIM "256"
            preset_val ENV_FG MACBOX_METALFX_FG "0"
            preset_val ENV_PAIRED_WAVES MACBOX_PAIRED_WAVES "0"
            preset_val ENV_STATS MACBOX_METAL_STATS "2"
            preset_val ENV_LOG MACBOX_LOG "info"
            ;;
        *)
            echo "macbox: unknown preset '$1' (expected: low-ram, balanced, quality, bench)" >&2
            exit 1
            ;;
    esac
}

DETECTED_GIB=0
detect_preset() {
    MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    DETECTED_GIB=$((MEM_BYTES / 1073741824))
    if [ "$DETECTED_GIB" -gt 0 ] && [ "$DETECTED_GIB" -le 18 ]; then
        PRESET="low-ram"
    elif [ "$DETECTED_GIB" -gt 0 ] && [ "$DETECTED_GIB" -le 28 ]; then
        PRESET="balanced"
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

# Pass 2: parse all flags and collect positional args (title.exe + optional -- title-args).
POS_ARGS=""
set -- "$@"
# Store remaining positional arguments in a clean positional list via a second shift loop.
TARGET_EXE=""
EXTRA_COUNT=0

# Use a temporary newline-free argument array via eval-safe positional rebuild.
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
            ENV_FG="1"; shift ;;
        --no-fg)
            ENV_FG="0"; shift ;;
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
        --diagnostics)
            ENV_DIAGNOSTICS="1"; shift ;;
        --prewarm)
            ENV_PREWARM="1"; shift ;;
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
    echo "macbox: detected ${DETECTED_GIB} GiB Mac -> auto preset '$PRESET' (override with --preset low-ram|balanced|quality|bench)"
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
export_if_set MACBOX_WINDOW_MAX "$ENV_WINDOW"
export_if_set MACBOX_FULLSCREEN "$ENV_FULLSCREEN"
export_if_set MACBOX_METAL_RETINA "$ENV_RETINA"
export_if_set MACBOX_METALFX_FG "$ENV_FG"
export_if_set MACBOX_FPS_HUD "$ENV_HUD"
# The Metal bridge reads MACBOX_METAL_FPS_OVERLAY; MACBOX_FPS_HUD alone is not read.
export_if_set MACBOX_METAL_FPS_OVERLAY "$ENV_HUD"
export_if_set MACBOX_METAL_MAX_TEX_DIM "$ENV_MAX_TEX_DIM"
export_if_set MACBOX_SPILL_SHADERS "$ENV_SPILL_SHADERS"
export_if_set MACBOX_METAL_LAZY_CPU_WRAPS "$ENV_LAZY_CPU_WRAPS"
export_if_set MACBOX_COLD_UNRESIDENT "$ENV_COLD_UNRESIDENT"
export_if_set MACBOX_MLOCK_XMEM "$ENV_MLOCK_XMEM"
export_if_set MACBOX_TIGHT_HEAPS "$ENV_TIGHT_HEAPS"
export_if_set MACBOX_TEXTURE_UNUSED_MB "$ENV_TEX_UNUSED_MB"
export_if_set MACBOX_SPLIT_WRAPS_MB "$ENV_SPLIT_WRAPS_MB"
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
export_if_set MACBOX_PREWARM_ALL "$ENV_PREWARM"
if [ -n "$ENV_PREWARM" ] && [ "$DRY_RUN" -eq 0 ]; then
    echo "macbox: prewarm: every pipeline the title creates is translated and compiled now;"
    echo "macbox: prewarm: wait at the title screen for 'host pipelines all made', then quit and relaunch without --prewarm"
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
