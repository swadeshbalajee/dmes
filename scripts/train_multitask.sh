#!/bin/bash
# B4 (1.5B) / B6 (7B) multitask LoRA on the union of expert-train + router-train (6000 unique examples)
# usage: train_multitask.sh <1p5b|7b> <seed>
source "$(dirname "$0")/env.sh"
SZ=$1; SEED=$2
ALL=math_expert_train,code_expert_train,med_expert_train,math_router_train,code_router_train,med_router_train
if [ "$SZ" = "7b" ]; then M=Qwen/Qwen2.5-7B; MB=2; else M=Qwen/Qwen2.5-1.5B; MB=4; fi
$PY -m dmes.train_sft --model $M --splits $ALL --out runs/multitask/${SZ}_s${SEED} --seed $SEED --micro_bs $MB
