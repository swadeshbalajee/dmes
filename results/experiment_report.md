# Experiment report: Dynamic Multi-Expert Activation Steering (DMES)

Round-1 numbers (§1–8) come from `results/round1/` (`scripts/make_results.py`); round-2 numbers (§9) come from `results/final/` (`scripts/final_table.py`). Accuracies use real greedy generation on the full test sets:

| Benchmark | Role | Items |
|---|---|---|
| GSM8K test | trained domain | 1319 |
| APPS introductory test (Pass@1, all official tests, sandboxed) | trained domain | 999 eligible |
| MedMCQA validation, used as the locked test set | trained domain | 4183 |
| FinQA test, numeric accuracy | held-out domain | 1105 eligible |

"Macro" is the mean over the three trained domains. Learned methods report mean ± std over seeds 42/123/456. Differences are percentage points (pp), from paired bootstraps with 10 000 resamples on identical items (`results/round1/statistical_tests.csv`).

## 1. Summary

* **The frozen DMES method did not beat the strong 1.5B baselines.** Test macro is 35.7 ± 0.3. The comparison points are:
  * oracle domain selection: 37.6;
  * best single expert: 38.5;
  * 1.5B multitask LoRA: 38.1 ± 0.6;
  * MIXIE: 38.9 ± 0.2;
  * n-Musketeers-SFT: 39.4 ± 0.5.

  vs oracle the gap is −2.0 pp [−3.0, −1.0]; vs multitask it is −2.4 pp [−3.3, −1.5].
* **DMES had the best GSM8K score of any 1.5B method: 62.4 ± 0.4.**
  * vs oracle: +4.4 pp [2.3, 6.6];
  * vs multitask: +4.3 pp [2.6, 6.1];
  * vs the math expert alone: +4.4 pp.

  APPS was roughly unchanged (+1.4 pp vs oracle, p = 0.055).
* **The failure is concentrated on MedMCQA: 28.3% vs 40.1% for the medical expert.** 36% of DMES medical outputs are invalid. All of them hit the token budget, inside repetition loops.

  The router learned the correct domain routing; it puts weight 0.92 on the medical expert. However, it applies that weight only at the last intervention layer (21). Layers 22–27, where the medical LoRA's answer-format behaviour lives, are not adapted. Steering every decoding step with a large single-layer delta then pushes the receiver into degenerate loops (Section 6).
* **Post-hoc finding: steering the prompt positions only (A8) avoids the failure.** It scored macro 39.4 on test (seed 42) and 50.8 on dev, the best dev score of any configuration evaluated. It also decodes at base-model speed. It was *not* among the predeclared candidates, so it is not our reported method; it is a hypothesis for future work (Section 7).
* **The 7B models are far ahead.** 7B base reaches 58.3 and 7B multitask 56.0 ± 0.4, versus DMES at 9.5 analytic GFLOPs/token against 14.1–14.2 for the 7B models. On the measured-compute axis DMES (154 tok/s at batch 16) is also slower than the 7B multitask model in our implementation (251 tok/s), because the 4 streams are run separately.

## 2. Setup

* **Backbone:** Qwen2.5-1.5B (base). Large reference: Qwen2.5-7B (base).
* **Experts:** three LoRA experts (r16, α32, all 7 projection modules), each trained on 1500 domain examples for 2 epochs. Training cost was 0.08–0.11 GPU-h each.
* **Composition methods:** trained on the 1500 `router_train` examples (500 per domain), 2 epochs, effective batch 16 (188 steps).
* **Frozen method:** DMES at layers 19–21 with **prompt-level routing**, independent routers per layer (2.36 M parameters). It was selected on dev from 5 candidates (Section 3) and frozen before any DMES test evaluation; the baselines had been locked earlier on the pilot subset (`configs/baseline_lock.json`).
* **Fairness controls and asymmetries:** see `docs/FAIRNESS_REPORT.md`.

## 3. Development-only selection

Dev split: 200 examples per domain; greedy accuracy (%).

| Config | GSM8K | APPS | MedMCQA | Macro | dev NLL macro |
|---|---|---|---|---|---|
| DMES early (5–7), token-level | 77.5 | 24.5 | 28.0 | 43.3 | 1.126 |
| DMES mid (12–14), token-level | 75.0 | 23.5 | 25.0 | 41.2 | 1.114 |
| DMES late (19–21), token-level | 72.0 | 25.5 | 36.5 | 44.7 | 1.104 |
| DMES late, shared router | 72.0 | 25.0 | 37.5 | 44.8 | 1.105 |
| **DMES late, prompt-level (frozen)** | 72.5 | 27.5 | 37.0 | **45.7** | 1.109 |
| *reference: B3 medical expert* | 70.0 | 27.0 | 49.0 | 48.7 | 1.154 (tf-NLL) |
| *reference: B8 merge λ=0.5 (selected)* | | | | 47.7 | — |
| *post-hoc: A8 prompt-only steering* | 79.0 | 30.0 | 43.5 | 50.8 | — |

The weak medical accuracy was already visible on dev, and every DMES variant scored below the best single expert there. The predeclared protocol was nevertheless followed and the best DMES variant was frozen. The A8 row was computed *after* the test results, purely as a diagnostic.

## 4. Main results (test)

| Method | GSM8K | APPS | MedMCQA | Macro | FinQA (held-out) | seeds |
|---|---|---|---|---|---|---|
| B0 Qwen2.5-1.5B base | 47.8 | 18.7 | 17.5 | 28.0 | **33.7** | 1 |
| B1 math LoRA | 57.9 | 16.2 | 39.4 | 37.9 | 21.0 | 1 |
| B2 code LoRA | 54.1 | 14.7 | 11.7 | 26.8 | 19.1 | 1 |
| B3 med LoRA | 57.8 | 17.7 | 40.1 | 38.5 | 20.5 | 1 |
| B4 1.5B multitask LoRA | 58.0 ± 1.3 | 14.7 ± 0.5 | 41.5 ± 0.5 | 38.1 ± 0.6 | 22.0 ± 0.8 | 3 |
| B5 Qwen2.5-7B base | 83.1 | 37.1 | 54.6 | 58.3 | 62.4 | 1 |
| B6 7B multitask LoRA | 75.8 ± 0.6 | 36.8 ± 0.8 | 55.5 ± 0.3 | 56.0 ± 0.4 | 35.7 ± 2.8 | 3 |
| B7 oracle domain selection | 57.9 | 14.9 | 40.1 | 37.6 | 21.0 | 1 |
| B8 task-arithmetic merge (λ=0.5) | 60.8 | 15.7 | 38.1 | 38.2 | 21.4 | 1 |
| B9 MIXIE (adapted) | 61.7 ± 0.1 | 15.4 ± 0.2 | 39.7 ± 0.5 | 38.9 ± 0.2 | 21.7 ± 0.7 | 3 |
| B10 ExpertSteer (adapted) | 56.3 | 18.8 | 12.2 | 29.1 | 31.4 | 1 |
| B11 FineSteer (adapted) | 49.4 ± 0.6 | 15.9 ± 0.1 | 27.6 ± 0.4 | 30.9 ± 0.1 | 24.1 ± 0.9 | 3 |
| B12 Communicating Activations (oracle sender) | 62.6 | 18.7 | 21.9 | 34.4 | 27.9 | 1 |
| B13 CALM (adapted) | 60.1 ± 0.9 | 16.0 ± 0.4 | 40.5 ± 1.2 | 38.9 ± 0.2 | 22.6 ± 1.3 | 3 |
| B14 n-Musketeers-SFT | 60.3 ± 1.0 | 15.2 ± 0.6 | **42.6 ± 0.8** | **39.4 ± 0.5** | 21.6 ± 1.7 | 3 |
| B15 uniform probability mixture | 62.2 | 16.2 | 31.9 | 36.8 | 21.6 | 1 |
| B16 learned probability mixture | 59.1 ± 0.4 | 15.6 ± 0.3 | 40.1 ± 0.5 | 38.3 ± 0.2 | 21.3 ± 0.2 | 3 |
| B17 prompt-level router | 57.9 ± 0.0 | 14.8 ± 0.1 | 40.1 ± 0.0 | 37.6 ± 0.0 | 20.4 ± 1.3 | 3 |
| B18 token-level hidden-state mixture | 61.7 ± 0.2 | 15.3 ± 0.1 | 39.1 ± 0.4 | 38.7 ± 0.1 | 21.7 ± 0.3 | 3 |
| **DMES (ours, frozen)** | **62.4 ± 0.4** | 16.3 ± 0.6 | 28.3 ± 0.0 | 35.7 ± 0.3 | 20.5 ± 0.5 | 3 |

Notes on the table:
* Methods without learned parameters are deterministic, so they have one "seed".
* MedMCQA invalid rates: B0 62%, B2 72%, B10 72%, B12 50%, DMES 36%; most 1.5B composition methods 4–13%.
* APPS scores are low for every 1.5B method, and the experts do *not* improve over the base model. The APPS training pool is about 95% call-based (Codewars-style) problems, while the test set is about 99% stdin problems (see `docs/DATASET_CARD.md`).

## 5. Required questions

**What worked.**
* Routers trained with nothing but the response CE loss learn clean, interpretable domain routing (figure `router_weights_by_domain_layer`):
  * GSM8K → math expert (weight 0.50 at layer 21);
  * APPS → code expert (0.36);
  * MedMCQA → medical expert (0.92).
* Adding *weighted activation differences* gives the best GSM8K accuracy of all 1.5B methods: +4.4 pp over the math expert itself and over the oracle.
* Ablations show that each component matters (Section 6): the no-steering gate, example-specific (dynamic) deltas, and expert identity.

**What failed.**
* MedMCQA (−11.8 pp vs oracle), driven by repetition loops. This in turn sinks the macro average below every serious 1.5B baseline.
* APPS shows no gain from any composition method, because the code expert itself does not help (see the note under the main table).

**vs oracle expert selection.**
* Macro: −2.0 pp [−3.0, −1.0].
* GSM8K: +4.4 pp [+2.3, +6.6].
* APPS: +1.4 pp [0.0, +2.8], p = 0.055.
* MedMCQA: −11.8 pp [−13.3, −10.4].

Activation composition can therefore beat hard expert selection in a domain where it is well-behaved. It loses overall.

**Dynamic vs static steering (seed 42, test macro).**

| Variant | Macro | vs frozen |
|---|---|---|
| Frozen DMES | 36.0 | — |
| A3: static mean deltas, same routers | 31.2 | −4.8 pp |
| A7: deltas shuffled within domain | 29.1 | −6.9 pp |

Example-specific deltas carry information beyond a domain direction. The router itself also matters:
* A1 uniform weights without the gate: 24.9.
* A5 no "no-steering" option: 26.8.
* The static literature steering baselines are weaker still: ExpertSteer 29.1, FineSteer 30.9.

**Activation differences vs raw hidden states.**
* A2 (raw expert states instead of deltas, same router) gives 35.2 vs 36.0 (−0.8 pp).
* Per-domain differences are within ±1 pp.
* With prompt-level weights and the gate, the two parameterisations behave almost identically, so we find no evidence that differences are better than raw states here.

**vs the 7B multitask model.**
* DMES is −20.4 pp macro below B6 [−21.6, −19.1] and −22.6 pp below the 7B base model. On FinQA the 7B *base* model (62.4) beats even the 7B multitask model (35.7).
* Composition of 1.5B experts is not a substitute for a 4.7× larger model on these benchmarks.

**Compute-aware comparison** (`results/round1/efficiency_results.csv`, figure `accuracy_vs_compute`; 512-token prompt and 128 generated tokens).

| Method | analytic GFLOPs/token | tok/s (bs 16) | peak GB (bs 16) | KV GB (bs 16) | stored params |
|---|---|---|---|---|---|
| B0 base | 3.09 | 482 | 3.8 | 0.27 | 1.54 B |
| single LoRA (unmerged) | 3.12 | 240–260 | 3.9 | 0.27 | 1.56 B |
| B4 multitask LoRA | 3.12 | 229 | 4.0 | 0.27 | 1.56 B |
| B6 7B multitask | 14.22 | 251 | 16.3 | 0.55 | 7.66 B |
| B9 MIXIE | 12.46 | 143 | 6.7 | 1.09 | 1.60 B |
| B16 prob. mixture | 9.37 | 137 | 5.9 | 0.82 | 1.60 B |
| **DMES** | **9.54** | **154** | **6.5** | **0.94** | **1.60 B** |
| A8 prompt-only (post-hoc) | ≤ 9.54 for prefill; 3.09 for decode | 353 | 6.5 | 0.94 | 1.60 B |

DMES runs 4 streams up to layer 21, each with its own KV cache, plus the receiver. Its analytic cost is 3.1× that of a single model and 0.67× that of the 7B model. Its trainable parameters (2.36 M) and training cost (0.21 GPU-h per seed, after 0.28 GPU-h of expert training) are small compared with the multitask runs: 0.67 GPU-h for 1.5B and 1.57 GPU-h for 7B.

Under a FLOP-matched comparison, DMES is dominated by single LoRA models (cheaper and more accurate) and by the 7B base model (1.5× FLOPs, +22.6 pp).

Latency was measured on GPUs shared with other users' jobs. The relative ordering is reliable; absolute values are noisy. The unmerged-LoRA path is itself about 2× slower than the base model in our engine, which affects every LoRA-based method equally.

**Held-out domain (FinQA).**
* Every fine-tuned model is *worse* than its base model on FinQA:
  * 1.5B: base 33.7 → 19–24;
  * 7B: base 62.4 → 35.7.
* DMES (20.5 ± 0.5) is in the same band. Inspection shows the cause: after fine-tuning, models write short GSM8K-style calculations (on average 56 tokens for B1 vs 225 for B0), which drop steps on multi-row table questions.
* The methods that stay closest to the base model on FinQA are those that steer weakly or only partially:
  * ExpertSteer: 31.4;
  * B12 Activation Comm.: 27.9;
  * A3 static: 31.9;
  * A7 shuffle: 33.6;
  * A8 prompt-only: 27.3.
* DMES does not offer better held-out generalisation than its components.

## 6. Ablations (seed 42, test)

| Ablation | GSM8K | APPS | MedMCQA | FinQA | Macro | Δ macro |
|---|---|---|---|---|---|---|
| DMES (frozen) | 62.6 | 17.0 | 28.3 | 19.9 | 36.0 | — |
| A1 uniform weights, no router | 28.4 | 11.7 | 34.7 | 15.4 | 24.9 | −11.1 |
| A2 raw hidden states | 61.9 | 16.1 | 27.6 | 20.7 | 35.2 | −0.8 |
| A3 static mean deltas | 54.7 | 18.6 | 20.3 | 31.9 | 31.2 | −4.8 |
| A4 single layer (20) | 61.4 | 16.4 | 29.2 | 21.4 | 35.7 | −0.3 |
| A5 no gate | 33.5 | 12.4 | 34.6 | 12.5 | 26.8 | −9.1 |
| A6 remove math expert | 53.8 | 16.6 | 28.2 | 20.2 | 32.9 | −3.1 |
| A6 remove code expert | 62.6 | 18.8 | 27.3 | 24.8 | 36.2 | +0.3 |
| A6 remove medical expert | 62.3 | 16.6 | 17.0 | 23.9 | 32.0 | −4.0 |
| A7 shuffle deltas within domain | 58.7 | 13.6 | 15.1 | 33.6 | 29.1 | −6.9 |
| A8 steer prompt positions only | 64.2 | 18.6 | 35.3 | 27.3 | 39.4 | +3.4 |

Expert removal confirms the routing:
* Removing the math expert costs 8.8 pp on GSM8K.
* Removing the medical expert costs 11.3 pp on MedMCQA.
* Removing the code expert *helps* APPS (+1.8 pp) and FinQA (+4.9 pp), consistent with the code expert being ineffective.

**Why MedMCQA fails.** Figure `router_weights_by_domain_layer` shows that for medical prompts the router turns steering *off* at layers 19–20 (w_none ≥ 0.99) and almost fully on at layer 21 (w_med = 0.92). The receiver therefore gets one large medical delta at layer 21, at every decoding step. Its layers 22–27 still run the base weights, while the expert's own layers 22–27 are adapted. The result is that 165 of 500 pilot medical outputs hit the token budget, inspected cases being verbatim repetition loops, against 57 of 500 for the expert alone. On the full test set the truncation rate is 36.0% for DMES and 11.8% for the expert.

The teacher-forced dev NLL of DMES on medicine (2.18) is close to the expert's (2.17). The router objective is met under teacher forcing, but the error compounds under free-running generation (exposure bias). A8 removes steering during decoding, which removes the compounding: medical truncation falls from 36.0% to 6.5% (invalid rate 17.8%) and accuracy rises from 28.3% to 35.3%.

## 7. Post-hoc observation (not a claim)

Prompt-only steering (A8) is the best configuration we evaluated on dev (50.8 macro), above every baseline's dev score. On test it reaches 39.4 macro (seed 42), the top of the 1.5B range (n-Musketeers-SFT 39.4 ± 0.5). Because the routers were trained with full-sequence steering, A8 is a train/inference mismatch that happens to help.

It was discovered on test and checked on dev afterwards. It was not part of the predeclared candidate set. A proper follow-up would add "prompt-only steering" (with routers trained for it) to the dev candidate set, then re-run seeds and test under the same protocol. We do not report it as our method.

## 8. Limitations

* **Experts.** There is one expert seed, so expert variance is not in the error bars. Expert specialisation is visible in teacher-forced NLL but weak in greedy accuracy: the medical expert improves GSM8K as much as the math expert, mostly through answer formatting. The code expert does not help APPS because of the call-based/stdin mismatch between the APPS train and test pools.
* **Medical split revision.** The medical training split was revised once (completions ≤ 128 tokens) after a dev-only investigation into repetition loops. This happened before any baseline was locked, and is documented in `docs/DATASET_CARD.md`.
* **Seeds.** Ablations were run with seed 42 only. With n = 3 seeds, the per-method 95% CIs across seeds are wide; the paired bootstraps are per-item.
* **Re-implemented baselines.** Several literature baselines are adaptations (labelled in `docs/BASELINE_IMPLEMENTATION.md`). B12 uses an oracle sender. CALM has 248 M trainable parameters, which is many more than the other composition methods.
* **Shared GPUs.** Latency and throughput were measured on shared GPUs.
* **Evaluation choices.** FinQA is scored as normalised numeric accuracy, not program accuracy. MedMCQA validation is used as a locked test set because the official test labels are not public.

## 9. Round 2: prompt-only steering (final method DMES-PO)

The follow-up proposed in §7 was carried out under the same protocol. A literature review of steering degeneration is in `docs/round2_literature.md`.

The steps were:

1. Add 17 candidates, including matched-trained prompt-only variants, decaying-strength and norm-preserving variants, and layer windows.
2. Select on dev only. The winner was `R2_po_late_prompt`, at 54.3 dev macro.
3. Freeze it as OURS2 and train 3 seeds.
4. Evaluate on the original test split and on a newly built, decontaminated **fresh** split (`scripts/make_fresh.py`). The test split was already observed in round 1, so the fresh split is the primary confirmation.

Results (full tables in `results/final/final_tables.md`):

* **Macro accuracy:** fresh 50.1 ± 0.4 and test 41.1 ± 0.2. This is the best of all 1.5B methods on both splits; the strongest baselines are MIXIE (47.7 / 38.9) and multitask LoRA (47.5 / 38.1).
* **Significance** (paired bootstrap, Holm-corrected over 18 baselines):
  * On test, every baseline is beaten significantly.
  * On fresh, 15 of 18 are. MIXIE, multitask LoRA and learned probability mixing are not; the gains are positive, but the CIs include 0.
* **MedMCQA no longer collapses:** 46.5 on fresh vs 32.7 for round 1.
* **Efficiency:** decoding takes 34.6 ms/token at bs1, close to the base model's 31.6 and well below round 1's 86.7.
* **Ablations:**
  * Static mean deltas collapse (−13.0), so input-specific expert signals are necessary.
  * The math expert (−5.2) and the med expert (−9.4) matter; the code expert does not (+0.2).
  * A single layer and raw-state interpolation match the full method, and uniform untrained mixing is −2.3. The main source of gain is prompt-only multi-expert steering rather than fine-grained routing.
* **Still behind Qwen2.5-7B** by about 15 pp. On FinQA it trails the untuned base model, as all SFT-based 1.5B models do.
