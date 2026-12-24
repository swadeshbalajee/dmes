#!/bin/bash
# Round-2 autonomous pipeline: wait for dev runs -> dev-only selection -> freeze -> seeds -> fresh + test -> bench.
cd "$(dirname "$0")/.." && source scripts/env.sh
ORCH="$PY scripts/orchestrate.py"
for f in logs/orch_r2_dev.log logs/orch_r2b_dev.log logs/orch_dev_baselines_all.log; do
  while ! grep -q "^finished" $f; do sleep 120; done
done
MAX_PER_GPU=2 $ORCH r2_dev r2b_dev > logs/orch_r2_dev_retry.log 2>&1     # re-run anything that failed
$PY scripts/select_configs.py r2 && $PY scripts/freeze_r2.py || { echo SELECT_FAILED; exit 1; }
MAX_PER_GPU=3 $ORCH r2_seeds > logs/orch_r2_seeds.log 2>&1
MAX_PER_GPU=3 $ORCH r2_fresh > logs/orch_r2_fresh.log 2>&1
MAX_PER_GPU=3 $ORCH r2_test > logs/orch_r2_test.log 2>&1
while ! grep -q "^finished" logs/orch_fresh_baselines.log; do sleep 120; done
MAX_PER_GPU=1 $ORCH r2_bench > logs/orch_r2_bench.log 2>&1
echo CHAIN_R2_DONE
