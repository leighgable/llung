#!/usr/bin/env bash
# P4 controlled experiment (HOLON_CBP_INTEGRATION_PLAN.md): the four arms
# sequentially on one GPU (honest per-arm wall time), each 1000 steps of
# the nextlat K=4 phase, warm-started from mux-cmhc-250m.
set -u
PY=/home/leigh/Code/llung/result/bin/torch-python
CLI=/home/leigh/Code/llung/experiments/core/cli.py
CFGS=/home/leigh/Code/llung/experiments/configs
RUNS=/home/leigh/.local/share/llung/runs
LOG=$RUNS/p4-launch.log

run_arm () {  # $1 = run dir name, $2 = config file
  local dir=$RUNS/$1
  if [ -f "$dir/DONE" ]; then
    echo "[p4] $1 already DONE, skipping" >> "$LOG"
    return 0
  fi
  echo "[p4] launching $1 at $(date -Is)" >> "$LOG"
  "$PY" "$CLI" run "$CFGS/$2" --run-dir "$dir" >> "$LOG" 2>&1
  echo "[p4] $1 exited rc=$? at $(date -Is)" >> "$LOG"
}

run_arm p4-armA mux-cmhc-250m-armA-hostbound.yaml
run_arm p4-armB mux-cmhc-250m-armB-hostbound.yaml
run_arm p4-armC mux-cmhc-250m-armC-hostbound.yaml
run_arm p4-armD mux-cmhc-250m-holon-cbp-warmstart-hostbound.yaml
echo "[p4] all arms finished at $(date -Is)" >> "$LOG"
