#!/bin/bash
# Stage 1: three independent LoRA experts from the same frozen Qwen2.5-1.5B (seed 42)
source "$(dirname "$0")/env.sh"
SEED=${SEED:-42}
for d in math code med; do
  $PY -m dmes.train_sft --model Qwen/Qwen2.5-1.5B --splits ${d}_expert_train --out runs/experts/${d}_s${SEED} --seed $SEED
done
