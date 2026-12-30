#!/bin/zsh
set -euo pipefail
setopt NO_BG_NICE

ACTION="${1:?usage: serve_target.sh <up|down|status|foreground> [port]}"
PORT="${2:-8888}"

# Single-node Apple M5 Ultra (256 GB or 512 GB unified, Metal 4 NAX) launcher for Hy4.1-flash-FITQ2-2.5bpw-dense4bpw.
# Built-in 5-layer DFly2.1 drafter runs at 4-bit MLX affine via TF_HY4_DRAFT_BITS=4.
TF_BIN="${TF_BIN:-$HOME/github/TensorFold/zig-out/native/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw}"
NAME="${NAME:-Hy4.1-flash-FITQ2-2.5bpw-dense4bpw}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"
CONTEXT="${CONTEXT:-131072}"
PARALLEL="${PARALLEL:-1}"
VISION="${VISION:-1}"
API_KEY_FILE="${API_KEY_FILE:-}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-360}"

STATE_DIR="${STATE_DIR:-$HOME/.cache/tensorfold-hy41-fitq2-2p5bpw}"
mkdir -p "$STATE_DIR"
PIDFILE="${PIDFILE:-$STATE_DIR/server.pid}"
LOGFILE="${LOGFILE:-$STATE_DIR/server.log}"

build_args() {
  SERVE_ARGS=(
    serve "$MODEL"
    --name "$NAME"
    --host "$BIND_HOST"
    --port "$PORT"
    --parallel "$PARALLEL"
    --context "$CONTEXT"
    --no-update-check
  )
  if [ "$VISION" = "1" ]; then
    SERVE_ARGS+=(--vision)
  fi
  if [ -n "$API_KEY_FILE" ]; then
    SERVE_ARGS+=(--api-key-file "$API_KEY_FILE")
  fi

  ENV_ARGS=(
    "TF_HY4_DRAFT_BITS=${TF_HY4_DRAFT_BITS:-4}"
    "TENSORFOLD_NO_UPDATE_CHECK=1"
  )
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    ENV_ARGS+=("TENSORFOLD_API_KEY=$TENSORFOLD_API_KEY")
  fi
}

case "$ACTION" in
  foreground)
    build_args
    exec env "${ENV_ARGS[@]}" /usr/bin/caffeinate -i -s "$TF_BIN" "${SERVE_ARGS[@]}"
    ;;
  up)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "$NAME already running (PID $(cat "$PIDFILE"))"
      exit 0
    fi
    build_args
    nohup env "${ENV_ARGS[@]}" /usr/bin/caffeinate -i -s "$TF_BIN" "${SERVE_ARGS[@]}" \
      > "$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    for i in $(seq 1 "$HEALTH_TIMEOUT"); do
      if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null; then
        echo "$NAME ready on ${BIND_HOST}:${PORT} in ${i}s (PID $(cat "$PIDFILE"))"
        exit 0
      fi
      if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "$NAME exited early:" >&2
        tail -n 30 "$LOGFILE" >&2
        exit 1
      fi
      sleep 1
    done
    echo "$NAME timed out waiting for health on :${PORT}" >&2
    tail -n 30 "$LOGFILE" >&2 || true
    exit 1
    ;;
  down)
    if [ -f "$PIDFILE" ]; then
      pid="$(cat "$PIDFILE")"
      kill "$pid" 2>/dev/null || true
      rm -f "$PIDFILE"
      echo "$NAME stopped (PID $pid)"
    else
      echo "$NAME not running"
    fi
    ;;
  status)
    curl -sf -m 2 "http://127.0.0.1:${PORT}/health" && echo ""
    if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
      curl -sf -m 2 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    elif [ -n "$API_KEY_FILE" ] && [ -f "$API_KEY_FILE" ]; then
      curl -sf -m 2 -H "Authorization: Bearer $(cat "$API_KEY_FILE")" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    else
      curl -sf -m 2 "http://127.0.0.1:${PORT}/v1/models" && echo ""
    fi
    ;;
  *)
    echo "usage: serve_target.sh <up|down|status|foreground> [port]" >&2
    exit 2
    ;;
esac
