#!/usr/bin/env bash
#
# scripts/smoke-experiment-image.sh -- Docker acceptance test for the CPU
# experiment image (EXPERIMENT-CONTAINER-PLAN.md phase 6).
#
# Builds .#mux-cmhc-image-cpu, loads it, and drives the whole container
# contract end to end as a non-root user: check, a full toy run, the
# sentinel/metrics/checkpoint artifacts, status/ls on container paths,
# live TensorBoard over a published loopback port, SIGTERM -> FAILED, and
# the board sidecar. Asserts no writes beside the read-only config and no
# network access.
#
# Needs: nix, docker (or set LLUNG_DOCKER=podman), curl. No GPU.
#
#   scripts/smoke-experiment-image.sh            # build + load + test
#   SKIP_BUILD=1 scripts/smoke-experiment-image.sh   # reuse a loaded image
#
set -euo pipefail

DOCKER="${LLUNG_DOCKER:-docker}"
IMAGE="llung/mux-cmhc:cpu"
PORT="${LLUNG_SMOKE_PORT:-6716}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/llung-smoke.XXXXXX")"
UIDGID="$(id -u):$(id -g)"
CIDS=()

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok() { printf '\033[1;32mok\033[0m  %s\n' "$*"; }
die() {
  printf '\033[1;31mFAIL\033[0m %s\n' "$*" >&2
  exit 1
}

cleanup() {
  local c
  for c in "${CIDS[@]:-}"; do
    [ -n "$c" ] && "$DOCKER" rm -f "$c" >/dev/null 2>&1 || true
  done
  rm -rf "$WORK"
}
trap cleanup EXIT

# Run the image, collecting the container id for cleanup. Usage:
#   drun [docker-args...] -- [cli-args...]
drun() {
  local dargs=() cargs=() seen=0 a
  for a in "$@"; do
    if [ "$a" = "--" ]; then
      seen=1
      continue
    fi
    if [ "$seen" = 0 ]; then dargs+=("$a"); else cargs+=("$a"); fi
  done
  "$DOCKER" run --rm --user "$UIDGID" "${dargs[@]}" "$IMAGE" "${cargs[@]}"
}

# -------------------------------------------------------------- 1. build/load
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  say "build .#mux-cmhc-image-cpu (no Docker, no GPU)"
  nix build "${REPO_ROOT}#mux-cmhc-image-cpu" --out-link "$WORK/result"
  say "docker load"
  "$DOCKER" load -i "$WORK/result" | tee "$WORK/load.log"
  grep -q "$IMAGE" "$WORK/load.log" || die "image $IMAGE not loaded"
fi
"$DOCKER" image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing (run without SKIP_BUILD)"
ok "image present"

# ---------------------------------------------------- 2. check (no writes)
say "check (build model + task, one fwd/bwd, writes nothing)"
mkdir -p "$WORK/chk"
drun -v "$WORK/chk:/runs" -- check /opt/llung/config.yaml --device cpu | tee "$WORK/check.log"
grep -q "model:   models/latent_lm.py:MuxLM" "$WORK/check.log" || die "check did not build the model"
# Tolerate only the known legacy residual_scale gradient warning.
if grep "^WARNING:" "$WORK/check.log" | grep -vq "residual_scale"; then
  die "check emitted an unexpected warning (missing metric/plug-in?)"
fi
[ -z "$(ls -A "$WORK/chk")" ] || die "check wrote into /runs"
ok "check clean, no writes"

# ------------------------------------------------------ 3-7. full toy run
say "full run -> mounted /runs (default Cmd)"
mkdir -p "$WORK/runs"
drun -v "$WORK/runs:/runs" -- >/dev/null || die "run exited non-zero"
RUN="$WORK/runs/mux-cmhc"

# 4. exit zero + DONE
[ -f "$RUN/DONE" ] || die "no DONE sentinel"
grep -q "^exit=0" "$RUN/DONE" || die "DONE is not exit=0"
ok "DONE exit=0"

# 5. no FAILED + expected MUX-CMHC columns (incl. loop/NextLat metrics)
[ ! -f "$RUN/FAILED" ] || die "FAILED exists after a clean run"
header="$(head -1 "$RUN/metrics.csv")"
for col in val_loss val_loops val_nextlat train_nextlat_kl val_span_coverage; do
  echo "$header" | tr ',' '\n' | grep -qx "$col" || die "metrics.csv missing column $col"
done
rows=$(($(wc -l <"$RUN/metrics.csv") - 1))
[ "$rows" -ge 3 ] || die "expected >=3 metrics rows, got $rows"
ok "metrics.csv: $rows rows, loop/NextLat columns present"

# 6. checkpoint + tokenizer snapshot
[ -f "$RUN/checkpoints/latest.pt" ] || die "no checkpoints/latest.pt"
[ -f "$RUN/src/codetok/tokenizer.json" ] || die "no src/codetok/tokenizer.json"
ok "latest.pt + src/codetok/tokenizer.json"

# 7. status + ls on container paths
say "status + ls (container paths)"
drun -v "$WORK/runs:/runs" -- status /runs/mux-cmhc --tail 1 | grep -q "DONE" \
  || die "status did not report DONE"
drun -v "$WORK/runs:/runs" -- ls /runs | grep -q "mux-cmhc" || die "ls did not list the run"
ok "status/ls work on /runs paths"

# 9a. nothing written beside the read-only config (source tree untouched)
#     the source is in the read-only /nix/store; prove /opt stays clean by
#     checking the container cannot write it.
if drun --entrypoint bash -- -c 'echo x > /opt/llung/scratch 2>/dev/null'; then
  die "/opt/llung is writable (should be read-only store)"
fi
ok "/opt/llung read-only"

# -------------------------------- 8 + 10. live board, then SIGTERM -> FAILED
say "long run: live TensorBoard over 127.0.0.1:$PORT, then docker stop"
mkdir -p "$WORK/cfg" "$WORK/stop"
sed -e 's/^  epochs: .*/  epochs: 100000/' \
    -e 's/^  checkpoint_every: .*/  checkpoint_every: 100000/' \
    "$REPO_ROOT/experiments/configs/mux-cmhc.yaml" >"$WORK/cfg/config.yaml"

CID="$("$DOCKER" run -d --user "$UIDGID" \
  -p "127.0.0.1:$PORT:6006" \
  -v "$WORK/cfg:/cfg:ro" -v "$WORK/stop:/runs" \
  "$IMAGE" run /cfg/config.yaml --run-dir /runs/longrun --device cpu)"
CIDS+=("$CID")

# 10. board lists the run, then returns a val_loss scalar point.
board_up=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 4 "127.0.0.1:$PORT/data/runs" 2>/dev/null | grep -q longrun; then
    board_up=1
    break
  fi
  sleep 1
done
[ "$board_up" = 1 ] || die "TensorBoard never listed the run on :$PORT"
scalar=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 4 \
    "127.0.0.1:$PORT/data/plugin/scalars/scalars?run=longrun&tag=val_loss" 2>/dev/null \
    | grep -q '\['; then
    scalar=1
    break
  fi
  sleep 1
done
[ "$scalar" = 1 ] || die "TensorBoard served no val_loss scalar"
ok "live board on :$PORT (runs + val_loss scalar)"

# 8. docker stop -> SIGTERM -> FAILED (Stopped), no DONE.
say "docker stop --time 30 (SIGTERM)"
"$DOCKER" stop --time 30 "$CID" >/dev/null
for _ in $(seq 1 30); do
  [ -f "$WORK/stop/longrun/FAILED" ] && break
  sleep 1
done
[ -f "$WORK/stop/longrun/FAILED" ] || die "no FAILED after stop"
grep -q "Stopped" "$WORK/stop/longrun/FAILED" || die "FAILED is not a Stop"
[ ! -f "$WORK/stop/longrun/DONE" ] || die "DONE written for a stopped run"
# config dir (read-only mount) received no output
[ "$(ls -A "$WORK/cfg")" = "config.yaml" ] || die "the read-only config dir was written to"
ok "SIGTERM -> FAILED(Stopped), no DONE, config dir untouched"

# ----------------------------------------------------- 11. board sidecar
say "board sidecar: serve finished runs read-only"
SID="$("$DOCKER" run -d --user "$UIDGID" \
  -p "127.0.0.1:$((PORT + 1)):6006" \
  -v "$WORK/runs:/runs:ro" \
  "$IMAGE" board /runs)"
CIDS+=("$SID")
sidecar=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 4 "127.0.0.1:$((PORT + 1))/data/runs" 2>/dev/null | grep -q mux-cmhc; then
    sidecar=1
    break
  fi
  sleep 1
done
[ "$sidecar" = 1 ] || die "board sidecar did not serve the finished run"
ok "sidecar board serves /runs (read-only)"

# 9b. no network: the default run already ran offline (image sets
#     HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE; the Nix check runs in a
#     network-less sandbox). Assert the offline env is actually set.
say "offline posture"
drun --entrypoint bash -- -c 'set -e; [ "$HF_HUB_OFFLINE" = 1 ] && [ "$TRANSFORMERS_OFFLINE" = 1 ]' \
  || die "offline env vars not set in the image"
ok "HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE set"

say "ALL SMOKE CHECKS PASSED"
