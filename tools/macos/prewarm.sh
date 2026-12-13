#!/bin/sh
# Pre-translate and pre-compile pipelines for a title into the on-disk DXIL
# and Metal binary archive caches before playing.
#
# By default this runs a fast two-phase workflow:
#   1. Capture PSO blueprints (`MACBOX_PSO_CAPTURE_ONLY=1 MACBOX_PIPELINE_SKIP=1`)
#      without stalling or triggering in-game watchdogs.
#   2. Compile all captured pipelines offline (`MACBOX_PREBUILD=1 run.sh prebuild`)
#      outside the title across all CPU cores and parallel archive slots.
#
# Pass `--in-game` as the first argument to use the legacy `MACBOX_PREWARM_ALL=1`
# in-game prewarm mode instead.
#
# Usage:
#   tools/macos/prewarm.sh [--in-game] /path/to/your/title/executable.exe [extra run.sh args...]
#
# Optional environment overrides:
#   MACBOX_PREWARM_TIMEOUT=600   max seconds to wait in Phase 1 (default: 300 capture / 600 in-game)
#   MACBOX_KEYS='30:Enter:0.6'   auto-advance past a title screen during capture/prewarm
#   MACBOX_CACHE_DIR=...         custom DXIL/pipeline cache path
#   MACBOX_METAL_CACHE=...       custom Metal binary archive cache path
set -eu
cd "$(dirname "$0")/../.."

IN_GAME=0
if [ "${1:-}" = "--in-game" ]; then
    IN_GAME=1
    shift
fi

[ $# -ge 1 ] || {
    echo "Usage: $0 [--in-game] /path/to/your/title/executable.exe [extra run.sh args...]" >&2
    exit 1
}
EXE="$1"
shift

if [ "$IN_GAME" -eq 1 ]; then
    TIMEOUT="${MACBOX_PREWARM_TIMEOUT:-600}"
else
    TIMEOUT="${MACBOX_PREWARM_TIMEOUT:-300}"
fi
case "$TIMEOUT" in
    *[!0-9]*) echo "macbox prewarm: MACBOX_PREWARM_TIMEOUT must be a positive number of seconds" >&2; exit 1 ;;
esac
[ "$TIMEOUT" -gt 0 ] 2>/dev/null || { echo "macbox prewarm: MACBOX_PREWARM_TIMEOUT must be a positive number of seconds" >&2; exit 1; }

LOG="$(mktemp -t macbox-prewarm.XXXXXX.log)"
PID=""
cleanup() {
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
    rm -f "$LOG"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ESC="$(printf '\033')"
plain_log() { sed "s/${ESC}\[[0-9;]*m//g" "$LOG" 2>/dev/null; }

if [ "$IN_GAME" -eq 0 ]; then
    echo "macbox prewarm: Phase 1 — capturing PSO blueprints (timeout=${TIMEOUT}s)..."
    MACBOX_GPU="${MACBOX_GPU:-metal}" \
    MACBOX_PSO_BLUEPRINTS=1 \
    MACBOX_PSO_CAPTURE_ONLY=1 \
    MACBOX_PIPELINE_SKIP=1 \
    MACBOX_MUTE="${MACBOX_MUTE:-1}" \
    MACBOX_LOG=info \
    MACBOX_METAL_RETINA=0 \
    MACBOX_WINDOW_MAX="${MACBOX_WINDOW_MAX:-1280x720}" \
      tools/macos/run.sh run --execute "$EXE" "$@" >"$LOG" 2>&1 &
    PID=$!

    ELAPSED=0
    IDLE=0
    LAST_BP=""
    while kill -0 "$PID" 2>/dev/null && [ "$ELAPSED" -lt "$TIMEOUT" ]; do
        sleep 3
        ELAPSED=$((ELAPSED + 3))
        BP=$(plain_log | grep -o 'blueprints=[0-9]* containers=[0-9]*' | tail -n 1 || true)
        if [ -n "$BP" ] && [ "$BP" != "$LAST_BP" ]; then
            echo "  [${ELAPSED}s] captured $BP"
            LAST_BP="$BP"
            IDLE=0
        elif [ -n "$BP" ]; then
            IDLE=$((IDLE + 3))
        fi
        if [ -n "$LAST_BP" ] && [ "$IDLE" -ge 15 ]; then
            echo "macbox prewarm: capture stabilized ($LAST_BP) in ${ELAPSED}s; stopping title..."
            break
        fi
    done

    if kill -0 "$PID" 2>/dev/null; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    else
        wait "$PID" 2>/dev/null || true
    fi
    PID=""
    rm -f "$LOG"
    trap - EXIT INT TERM

    echo "macbox prewarm: Phase 2 — compiling captured pipelines offline (MACBOX_PREBUILD=1)..."
    MACBOX_GPU="${MACBOX_GPU:-metal}" \
    MACBOX_PREBUILD=1 \
    MACBOX_GAME_MODE=0 \
      exec tools/macos/run.sh prebuild
fi

echo "macbox prewarm: launching in legacy --in-game mode with MACBOX_PREWARM_ALL=1 (timeout=${TIMEOUT}s)..."
echo "macbox prewarm: waiting for title to create and compile all pipelines..."

MACBOX_GPU="${MACBOX_GPU:-metal}" \
MACBOX_PREWARM_ALL=1 \
MACBOX_LOG=info \
MACBOX_METAL_RETINA=0 \
MACBOX_WINDOW_MAX="${MACBOX_WINDOW_MAX:-1280x720}" \
  tools/macos/run.sh run --execute "$EXE" "$@" >"$LOG" 2>&1 &
PID=$!

ELAPSED=0
IDLE=0
LAST_PIPES=""
COMPLETE=0
while kill -0 "$PID" 2>/dev/null && [ "$ELAPSED" -lt "$TIMEOUT" ]; do
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    PIPES=$(plain_log | grep -o 'pipelines=\[[^]]*\]' | tail -n 1 || true)
    if [ -n "$PIPES" ] && [ "$PIPES" != "$LAST_PIPES" ]; then
        echo "  [${ELAPSED}s] $PIPES"
        LAST_PIPES="$PIPES"
        IDLE=0
    elif [ -n "$PIPES" ]; then
        IDLE=$((IDLE + 5))
    fi
    # Stop cleanly once `host pipelines all made` has fired and no new pipelines
    # have appeared for 20 seconds (ensures binary archive shards finish flushing).
    if [ "$IDLE" -ge 20 ] && plain_log | grep -q 'host pipelines all made'; then
        echo "macbox prewarm: all created pipelines compiled ($LAST_PIPES) in ${ELAPSED}s!"
        COMPLETE=1
        break
    fi
done

if [ "$COMPLETE" -eq 1 ]; then
    kill -TERM "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    echo "macbox prewarm: done. Your shader and Metal caches are now warm."
    exit 0
fi

if kill -0 "$PID" 2>/dev/null; then
    kill -TERM "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    echo "macbox prewarm: timed out after ${TIMEOUT}s before completion was confirmed." >&2
else
    status=0
    wait "$PID" || status=$?
    echo "macbox prewarm: process exited (status $status) before completion was confirmed." >&2
fi
echo "macbox prewarm: the caches may be incomplete; recent output follows:" >&2
plain_log | tail -n 30 >&2
exit 1
