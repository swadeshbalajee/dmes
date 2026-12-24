# Dynamic Multi-Expert Activation Steering (DMES)

DMES composes three frozen LoRA experts (math, code, medicine) on one frozen Qwen2.5-1.5B backbone. It does not mix output probabilities and it does not merge weights. Instead, it adds per-token, router-weighted **activation differences** `delta_i = h_expert_i − h_reference` to the residual stream of a receiver model at three intervention layers. Only the small routers are trained (2.36 M parameters).

The repository contains the complete pipeline:

* data preparation with manifests and hashes;
* expert training and the 3×3 specialisation study;
* 19 baselines: B0–B18, including six literature methods re-implemented on the same experts;
* development-only selection and a baseline lock before our method;
* the frozen method, three seeds, ablations A1–A8, real greedy-decoding evaluation (APPS in a sandbox);
* efficiency benchmarks, paired bootstrap statistics, and generated tables and figures.

**Headline result:** see [RESULTS.md](docs/RESULTS.md) and [results/final/final_tables.md](results/final/final_tables.md).

* **Round 1 was negative.** Steering every generated token caused repetition loops, and the method lost to multitask LoRA.
* **Round 2 fixes this with DMES-PO**, which steers the prompt positions only, following the steering-vector literature. DMES-PO is the best of all 1.5B methods on both a fresh, decontaminated confirmation set (50.1 macro vs 47.7 for the best baseline, MIXIE) and the original test set (41.1 vs 39.4). It decodes at near base-model speed.
* **Caveats:**
  * On fresh, the gains over MIXIE and multitask LoRA are not significant.
  * DMES-PO remains about 15 pp below Qwen2.5-7B.

## Layout

| Path | Contents |
|---|---|
| `src/dmes/engine.py` | functional Qwen2 engine: multi-stream source pass, receiver with hooks, multi-LoRA, KV caches, exact ΔW merge |
| `src/dmes/methods/dmes.py` | our method and every ablation switch |
| `src/dmes/methods/baselines.py` | MIXIE, ExpertSteer, FineSteer/MoSE, Communicating Activations, CALM, n-Musketeers-SFT, probability / hidden-state mixtures, prompt router |
| `src/dmes/data_prep.py`, `templates.py`, `metrics.py`, `apps_exec.py` | data, prompts, scorers, sandboxed APPS execution |
| `src/dmes/train_sft.py`, `train_method.py`, `fit_offline.py` | expert / multitask SFT, composition-method training, offline fits |
| `src/dmes/generate.py`, `run_eval.py`, `tf_nll.py`, `bench.py`, `analyze_weights.py` | evaluation, teacher-forced NLL, efficiency, router analysis |
| `scripts/orchestrate.py`, `scripts/jobs.py` | resumable job DAG over the two GPUs |
| `scripts/select_configs.py`, `lock_baselines.py`, `freeze_method.py` | dev-only selection, baseline lock, method freeze |
| `scripts/make_results.py` | round-1 CSV / LaTeX tables, statistics, figures |
| `scripts/final_table.py` | final round-2 tables (`results/final/`) |
| `scripts/make_fresh.py` | builds the fresh decontaminated confirmation split |
| `scripts/freeze_r2.py`, `scripts/chain_r2.sh` | round-2 freeze (OURS2 + R2A ablations) and pipeline |
| `configs/` | `methods.json` (every method), `selections.json`, `baseline_lock.json`, `frozen_method.json`, `frozen_method_r2.json` |
| `data/splits/` | prepared splits + `manifest.json` (sha256) |
| `runs/` | checkpoints, evaluation outputs (per-example JSONL), training logs, benchmarks |
| `results/final/` | final (round-2) tables: main, significance, ablations, efficiency, dev selection |
| `results/round1/` | round-1 tables, figures, router analysis |
| `results/experiment_report.md` | full write-up of both rounds |
| `tests/` | correctness tests (engine equivalence, zero-delta identity, merge exactness, caching, scorers, sandbox) |

## Quick start

```bash
conda env create -f environment.yml     # or: pip install -r requirements.lock.txt (torch 2.6.0+cu124)
# put HF_TOKEN / WANDB_API_KEY in ~/.dmes_secrets (sourced by scripts/env.sh; never committed)
bash run_all.sh                         # every phase; resumable; skips finished jobs
```

To run individual phases:

```bash
source scripts/env.sh
$PY -m pytest -q tests/                              # must pass first
$PY scripts/orchestrate.py experts dev_matrix        # any phase names from scripts/jobs.py
$PY -m dmes.run_eval --tag OURS --split test --seed 42
$PY scripts/make_results.py test                     # round-1 tables in results/round1/
$PY scripts/final_table.py                           # final tables in results/final/
```

## Documentation

* [METHOD.md](docs/METHOD.md): exact method definition and inference algorithm.
* [BASELINE_IMPLEMENTATION.md](docs/BASELINE_IMPLEMENTATION.md): each baseline, faithful vs adapted.
* [RELATED_WORK.md](docs/RELATED_WORK.md).
* [DATASET_CARD.md](docs/DATASET_CARD.md): sources, splits, filtering, the medical split revision.
* [FAIRNESS_REPORT.md](docs/FAIRNESS_REPORT.md): selection protocol, budgets, known asymmetries.
* [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): environment, seeds, determinism, compute.
* [RESULTS.md](docs/RESULTS.md), [results/final/final_tables.md](results/final/final_tables.md), `results/experiment_report.md`.
* [docs/round2_literature.md](docs/round2_literature.md): the steering-degeneration problem in the literature and the fixes we tested.
