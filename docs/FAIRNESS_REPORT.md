# Fairness report

This document records the controls used to keep the comparison between our method (DMES) and the baselines fair. It also lists every place where the comparison is *not* perfectly matched.

## 1. Shared resources

| Resource | Used by |
|---|---|
| Backbone Qwen2.5-1.5B (bf16, same snapshot) | every 1.5B method |
| Three LoRA experts (seed 42; math / code / med; r16 α32, 7 modules, 2 epochs on 1500 ex each) | B1–B3, B7–B18, DMES and ablations |
| `router_train` split (500 ex/domain = 1500) | every *composition* method that learns anything (B9, B13, B14, B16, B17, B18, DMES) |
| `expert_train` + `router_train` (6000 ex) | multitask LoRAs B4 / B6 (they see the router data as SFT data, so they get **more** supervised data than composition methods) |
| dev split (200 ex/domain) | the only data used for any selection (window, router variant, B8 coefficient, B10/B11/B12 hyper-parameters) |
| Prompt templates, stop rules, `max_new` budgets, greedy decoding, scorers | every method (one code path: `dmes.generate.evaluate`) |

## 2. Selection protocol (no test leakage)

1. All baseline hyper-parameter grids were evaluated on **dev only** (`scripts/select_configs.py`, criterion = max macro dev accuracy, tiebreak = inference cost). The grids are in `configs/methods.json` (`tune_group`).
2. Baselines were then run on the fixed 500-example pilot subset of each test set and **locked** (`configs/baseline_lock.json`, 2026-12-20 00:14:29, with config SHA-256s) **before any DMES run existed**. `scripts/jobs.py` refuses to schedule DMES jobs until the lock exists.
3. DMES windows (early 5–7 / mid 12–14 / late 19–21), then the router variants (independent token-level / shared / prompt-level) at the selected window, were compared on **dev only**. The winner was frozen in `configs/frozen_method.json` *before* any DMES pilot or test evaluation.
4. Ablation configurations were derived mechanically from the frozen configuration (`scripts/freeze_method.py`). No ablation was used to change the method.
5. FinQA is never used for training, tuning or selection. It is evaluated only as a held-out domain.

## 3. Training budget for composition methods

All learned composition methods use the same data (1500 router examples), 2 epochs, effective batch 16 (188 optimiser steps), AdamW, clip 1.0, warmup 3%, and the same domain-balanced loss (per-domain token-mean CE, averaged over domains). They also use the same frozen experts and the same seeds (42/123/456). The learning rate is either 1e-3 (spec default) or the value recommended by the original paper (MIXIE 7e-5 wd 0.1; CALM 1e-4; n-Musketeers 1e-4).

| Method | trainable params | train GPU-h (s42) |
|---|---|---|
| DMES (3 independent routers) | 2.36 M | 0.16 |
| DMES shared router (dev variant) | 0.79 M | 0.13 |
| B9 MIXIE | 1.18 M | 0.09 |
| B13 CALM (adapted) | 247.8 M | 0.35 |
| B14 n-Musketeers-SFT | 6.64 M | 0.17 |
| B16 learned prob. mixture | 0.59 M | 0.08 |
| B17 prompt router | see efficiency table | (offline fit) |
| B18 token-level hidden mixture | 0.79 M | 0.10 |

These GPU-hours were measured on *shared* GPUs and are therefore upper bounds.

## 4. Known asymmetries (read before interpreting results)

* **Multitask LoRA (B4/B6) sees 4× more SFT data per domain** than any composition method's router: the 4500 expert examples plus the 1500 router examples. This favours B4/B6.
* **B6/B5 are 7B models**. They are compute-unmatched by design: they are the "just use a bigger model" reference. All comparisons with them are reported together with efficiency numbers.
* **B7 oracle** uses the gold domain label at test time. It is an upper reference for hard routing, not a deployable method. On FinQA the oracle uses the math expert (closest domain).
* **B12 Communicating Activations** uses an oracle-chosen sender expert (the domain expert; math for FinQA). The original method assumes a known sender, so this gives B12 privileged information that DMES does not have.
* **B10 ExpertSteer, B11 FineSteer, B12 AC and B8 merge** have discrete hyper-parameters tuned on dev (grids in `configs/methods.json`). DMES had one 3-way window search plus one 3-way router-variant search. That is a comparable or smaller search budget (DMES: 5 configurations; B8: 4; B10: 6; B11: 2; B12: 4).
* **CALM, MIXIE, n-Musketeers, FineSteer, ExpertSteer** are re-implementations, and some are adapted to our setting. Each one is labelled *faithful* or *adapted* in `BASELINE_IMPLEMENTATION.md`. In particular, n-Musketeers is adapted from RL to SFT, so it is reported as **n-Musketeers-SFT**.
* **Latency numbers** were measured on GPUs shared with other users' jobs. Each measurement uses warm-up, CUDA synchronisation and the median of 3. Theoretical FLOPs are reported separately and are not affected by GPU sharing.
* **Expert seed**: experts were trained once (seed 42). The three seeds vary only the composition-method parameters and data order. Expert variance is therefore *not* included in the reported std/CI.

## 5. Evaluation-side fairness

* Generation is identical for every method: greedy decoding, the same per-domain token budget (math 400 / code 768 / med 320 / finqa 400), the same stop rules, and the same prompt templates.
* APPS is scored with all official tests, using a sandbox with no network access, RLIMITs and 4 s per test. The harness is shared by all methods.
* Invalid-answer and truncation rates are reported for every method. Low medical accuracy for some methods comes mostly from unparseable outputs, and the tables show this.
* Paired bootstrap tests (10 000 resamples) are computed per example on identical test items.
