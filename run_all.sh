#!/bin/bash
# Full pipeline, checkpoint-aware: every job is skipped if its done-marker exists, training resumes from ckpt.pt,
# evaluation resumes from *.partial.jsonl. Failures are logged to logs/failures.jsonl (jobs retried up to 3x).
# Selection steps (select_configs.py) use DEV data only and write configs/selections.json.
set -e
cd "$(dirname "$0")"
source scripts/env.sh
ORCH="$PY scripts/orchestrate.py"

# Phase 1: data (deterministic; manifest + hashes). Revision 2 of the medical train/router files:
if [ ! -f data/splits/manifest.json ]; then
  $PY -m dmes.data_prep
  $PY scripts/rebuild_med_short.py && cp data/splits_alt/med_{expert,router}_train.jsonl data/splits/
fi
# Correctness tests must pass before expensive experiments
CUDA_VISIBLE_DEVICES=${TEST_GPU:-0} $PY -m pytest -q tests/

# Phase 2-3: experts + specialisation (dev) + teacher-forced NLL
$ORCH experts
$ORCH dev_matrix tfnll_experts

# Phase 4: baselines (offline fits, learned baselines, dev tuning, multitask SFT), locked before our method
$ORCH offline train_baselines dev_tune multitask
$PY scripts/select_configs.py B8 B10 B11 B12
$ORCH pilot_baselines
$PY scripts/lock_baselines.py            # hashes configs + pilot results; our method may not start before this

# Phase 5-6: our method — dev-only exploration with the predeclared criterion
$ORCH dmes_dev_windows
$PY scripts/select_configs.py window
$ORCH dmes_dev_router
$PY scripts/select_configs.py final      # window winner vs shared vs prompt-level -> frozen final method
$PY scripts/freeze_method.py             # writes configs/frozen_method.json (config, seeds, protocol)

# Phase 7-9: test evaluation of ours, ablations, all seeds, full test sets
$ORCH train_baselines_all dmes_seeds
$ORCH pilot_ours ablations test_baselines test_ours
$ORCH bench
$PY -m dmes.analyze_weights --tag OURS --seed 42 --n 100 --bs 10   # router-weight analysis (pilot, by domain/layer/position)

# Phase 10: reports
$PY scripts/make_results.py
