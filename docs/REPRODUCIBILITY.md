# Reproducibility

## Environment
* Hardware: 2× NVIDIA A100 80GB PCIe (driver 565.57.01). The GPUs were **shared** with another user's jobs
  throughout, so latency numbers carry contention noise (see FAIRNESS_REPORT.md).
* Software: Python 3.11.18, torch 2.6.0+cu124, transformers 5.27.1, peft 0.22.0, datasets 5.2.0,
  scikit-learn 1.9.1, wandb 0.31.3. Full pins are in `requirements.lock.txt` and `environment.yml`.
* Attention: PyTorch SDPA. FlashAttention is not installed. With boolean masks and GQA we fold the query
  groups so that the memory-efficient kernel is used (`engine.gqa_attention`). Weights are BF16; trainable
  modules are FP32.
* Credentials (`HF_TOKEN`, `WANDB_API_KEY`) are read from `~/.dmes_secrets`, outside the repository.
  `scripts/env.sh` sets `HF_HUB_OFFLINE=1` once the caches are populated.

## Pinned inputs
| Input | Revision |
|---|---|
| Qwen/Qwen2.5-1.5B | 8faed761d45a263340a0528343f099c05c9a4323 |
| Qwen/Qwen2.5-7B | d149729398750b98c0af14eb82c78cfe92750796 |
| openai/gsm8k | 740312add88f781978c0658806c59bc2815b9866 |
| codeparrot/apps | 21e74ddf8de1a21436da12e3e653065c5213e9d1 (raw jsonl; the HF script loader is incompatible with datasets 5.x) |
| openlifescienceai/medmcqa | 91c6572c454088bf71b679ad90aa8dffcd0d5868 |
| FinQA test.json (github czyssrs/FinQA, main) | sha256 831dbfb2…8a30dc |

All split files are hashed in `data/splits/manifest.json`. `tests/test_data_eval.py` re-verifies the hashes.

## Seeds
* Data: 20261219 for the split permutation; 20261220 for the pilot subset.
* Experts: seed 42, fixed and shared by every composition method.
* Learned methods (routers, fusion modules, B4/B6 multitask, FineSteer, B17): seeds 42, 123 and 456.
* Ablations: seed 42 only (documented limitation).
* Greedy decoding has no sampling randomness. BF16 kernels with different batch compositions can still flip
  near-tied argmaxes (tests quantify this; fp32 tests show exactness).

## Running
```bash
bash run_all.sh            # whole pipeline, checkpoint-aware (skips finished jobs, resumes training/eval)
python scripts/orchestrate.py <phase> ...    # individual phases (scripts/jobs.py)
python -m pytest -q tests/                   # correctness tests (19), required before experiments
```
* Training resumes from `ckpt.pt` (saved every 25–50 steps).
* Evaluation resumes from `*.partial.jsonl`.
* Failures are appended to `logs/failures.jsonl` and retried up to 3 times. OOMs from other users' jobs on the
  shared GPUs were the common cause.
* Per-example predictions for every evaluation are kept in `runs/eval/<tag>_s<seed>/<split>/<domain>.jsonl`
  and copied to `results/per_example_predictions/`.

## Determinism notes
* The order of dev-selection steps and the lock/freeze files (`configs/baseline_lock.json`,
  `configs/selections.json`, `configs/frozen_method.json`) record what was decided, and when, before any test
  evaluation of our method.
* The v1 → v2 medical split revision and the superseded artefacts are kept (`data/splits_v1_superseded/`,
  `runs/superseded/`).
