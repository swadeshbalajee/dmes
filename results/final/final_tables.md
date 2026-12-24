# Final results: DMES-PO (prompt-only dynamic multi-expert activation steering)

Backbone Qwen2.5-1.5B; experts = frozen math/code/med LoRAs; greedy decoding, identical prompts and budgets for all methods. Accuracy %, mean ± std over seeds 42/123/456 for trained methods (single run for deterministic untrained methods). Macro = mean of GSM8K, APPS, MedMCQA. FinQA = held-out domain (no expert, not in training).

**Fresh** = 1,614 never-used examples (500 GSM8K / 114 APPS / 500 MedMCQA / 500 FinQA, decontaminated) built after round 1; it is the clean confirmation set. **Test** = original test sets, already observed once at the end of round 1 (method choice in round 2 used dev only).


## Table 1a: main results, fresh split

| Method | Seeds | GSM8K | APPS | MedMCQA | **Macro** | FinQA (held-out) |
|---|---|---|---|---|---|---|
| *Single models* | | | | | | |
| B0 Qwen2.5-1.5B base | 1 | 56.4 | **26.3** | 17.6 | 33.4 | **37.2** |
| B1 Math LoRA | 1 | 70.4 | 21.9 | 40.0 | 44.1 | 23.2 |
| B2 Code LoRA | 1 | 66.0 | 21.1 | 13.4 | 33.5 | 22.6 |
| B3 Med LoRA | 1 | 69.2 | 23.7 | 45.6 | 46.2 | 24.2 |
| B4 1.5B multitask LoRA | 3 | 72.7 ± 1.7 | 23.1 ± 1.8 | **46.5 ± 1.8** | 47.5 ± 0.8 | 24.3 ± 0.4 |
| *Routing / output & weight combination* | | | | | | |
| B7 Oracle domain selection | 1 | 70.4 | 21.1 | 45.6 | 45.7 | 23.2 |
| B17 Prompt-level router | 3 | 70.4 ± 0.0 | 20.8 ± 0.5 | 45.6 ± 0.0 | 45.6 ± 0.2 | 24.6 ± 2.3 |
| B8 Task arithmetic (merge) | 1 | 73.8 | 20.2 | 42.2 | 45.4 | 26.0 |
| B15 Uniform prob. mix | 1 | 73.6 | **26.3** | 36.2 | 45.4 | 26.8 |
| B16 Learned prob. mix | 3 | 70.5 ± 0.1 | 22.8 ± 0.0 | 46.5 ± 0.8 | 46.6 ± 0.3 | 25.1 ± 0.8 |
| B18 Token-level hidden mix | 3 | 73.4 ± 1.2 | 21.3 ± 0.5 | 44.1 ± 0.8 | 46.3 ± 0.5 | 26.5 ± 0.8 |
| *Literature baselines (adapted to shared experts)* | | | | | | |
| B9 MIXIE (adapted) | 3 | 73.2 ± 0.2 | 23.7 ± 0.9 | 46.3 ± 0.5 | 47.7 ± 0.1 | 25.1 ± 0.7 |
| B10 ExpertSteer (adapted) | 1 | 69.0 | 21.9 | 15.0 | 35.3 | 36.0 |
| B11 FineSteer (adapted) | 3 | 58.3 ± 1.0 | 22.5 ± 1.0 | 30.3 ± 1.9 | 37.0 ± 1.1 | 27.0 ± 0.5 |
| B12 Activation comm. | 1 | 74.2 | **26.3** | 27.4 | 42.6 | 30.2 |
| B13 CALM (adapted) | 3 | 73.7 ± 1.5 | 21.9 ± 1.8 | 39.9 ± 1.2 | 45.2 ± 0.5 | 25.1 ± 1.8 |
| B14 n-Musketeers-SFT | 3 | 73.9 ± 0.4 | 17.8 ± 0.5 | 43.5 ± 0.8 | 45.1 ± 0.6 | 24.8 ± 1.3 |
| *Ours* | | | | | | |
| DMES round 1 (full-sequence steering) | 3 | 73.6 ± 0.7 | 20.5 ± 1.3 | 32.7 ± 1.1 | 42.3 ± 0.6 | 23.9 ± 0.5 |
| **DMES-PO (ours, final)** | 3 | **77.9 ± 0.6** | 25.7 ± 0.5 | **46.5 ± 0.6** | **50.1 ± 0.4** | 27.9 ± 0.1 |
| *Larger-model reference (not a 1.5B competitor)* | | | | | | |
| B5 Qwen2.5-7B base | 1 | 90.4 | 43.9 | 64.0 | 66.1 | 66.8 |
| B6 7B multitask LoRA | 3 | 87.3 ± 1.9 | 46.8 ± 0.5 | 61.9 ± 1.1 | 65.3 ± 1.1 | 39.3 ± 5.0 |

Bold = best among 1.5B methods (7B rows excluded).

## Table 1b: main results, test split

| Method | Seeds | GSM8K | APPS | MedMCQA | **Macro** | FinQA (held-out) |
|---|---|---|---|---|---|---|
| *Single models* | | | | | | |
| B0 Qwen2.5-1.5B base | 1 | 47.8 | 18.7 | 17.5 | 28.0 | **33.7** |
| B1 Math LoRA | 1 | 57.9 | 16.2 | 39.4 | 37.9 | 21.0 |
| B2 Code LoRA | 1 | 54.1 | 14.7 | 11.7 | 26.8 | 19.1 |
| B3 Med LoRA | 1 | 57.8 | 17.7 | 40.1 | 38.5 | 20.5 |
| B4 1.5B multitask LoRA | 3 | 58.0 ± 1.3 | 14.7 ± 0.5 | 41.5 ± 0.5 | 38.1 ± 0.6 | 22.0 ± 0.8 |
| *Routing / output & weight combination* | | | | | | |
| B7 Oracle domain selection | 1 | 57.9 | 14.9 | 40.1 | 37.6 | 21.0 |
| B17 Prompt-level router | 3 | 57.9 ± 0.0 | 14.8 ± 0.1 | 40.1 ± 0.0 | 37.6 ± 0.0 | 20.4 ± 1.3 |
| B8 Task arithmetic (merge) | 1 | 60.8 | 15.7 | 38.1 | 38.2 | 21.4 |
| B15 Uniform prob. mix | 1 | 62.2 | 16.2 | 31.9 | 36.8 | 21.6 |
| B16 Learned prob. mix | 3 | 59.1 ± 0.4 | 15.6 ± 0.3 | 40.1 ± 0.5 | 38.3 ± 0.2 | 21.3 ± 0.2 |
| B18 Token-level hidden mix | 3 | 61.7 ± 0.2 | 15.3 ± 0.1 | 39.1 ± 0.4 | 38.7 ± 0.1 | 21.7 ± 0.3 |
| *Literature baselines (adapted to shared experts)* | | | | | | |
| B9 MIXIE (adapted) | 3 | 61.7 ± 0.1 | 15.4 ± 0.2 | 39.7 ± 0.5 | 38.9 ± 0.2 | 21.7 ± 0.7 |
| B10 ExpertSteer (adapted) | 1 | 56.3 | **18.8** | 12.2 | 29.1 | 31.4 |
| B11 FineSteer (adapted) | 3 | 49.4 ± 0.6 | 15.9 ± 0.1 | 27.6 ± 0.4 | 30.9 ± 0.1 | 24.1 ± 0.9 |
| B12 Activation comm. | 1 | 62.6 | 18.7 | 21.9 | 34.4 | 27.9 |
| B13 CALM (adapted) | 3 | 60.1 ± 0.9 | 16.0 ± 0.4 | 40.5 ± 1.2 | 38.9 ± 0.2 | 22.6 ± 1.3 |
| B14 n-Musketeers-SFT | 3 | 60.3 ± 1.0 | 15.2 ± 0.6 | **42.6 ± 0.8** | 39.4 ± 0.5 | 21.6 ± 1.7 |
| *Ours* | | | | | | |
| DMES round 1 (full-sequence steering) | 3 | 62.4 ± 0.4 | 16.3 ± 0.6 | 28.3 ± 0.0 | 35.7 ± 0.3 | 20.5 ± 0.5 |
| **DMES-PO (ours, final)** | 3 | **64.0 ± 0.2** | 18.1 ± 0.4 | 41.3 ± 0.2 | **41.1 ± 0.2** | 24.2 ± 0.3 |
| *Larger-model reference (not a 1.5B competitor)* | | | | | | |
| B5 Qwen2.5-7B base | 1 | 83.1 | 37.1 | 54.6 | 58.3 | 62.4 |
| B6 7B multitask LoRA | 3 | 75.8 ± 0.6 | 36.8 ± 0.8 | 55.5 ± 0.3 | 56.0 ± 0.4 | 35.7 ± 2.8 |

Bold = best among 1.5B methods (7B rows excluded).

## Table 2: DMES-PO vs each 1.5B baseline (paired bootstrap, 10k resamples)

Difference in macro accuracy (pp), paired over examples using seed-averaged correctness; 95% CI; two-sided p; Holm-corrected over the 18 comparisons per split.

| Baseline | Fresh Δ macro [95% CI] | p (Holm) | Test Δ macro [95% CI] | p (Holm) |
|---|---|---|---|---|
| B0 Qwen2.5-1.5B base | +16.6 [+13.9, +19.3] | <0.001 ✓ | +13.1 [+11.9, +14.4] | <0.001 ✓ |
| B1 Math LoRA | +6.0 [+3.3, +8.7] | <0.001 ✓ | +3.3 [+2.1, +4.5] | <0.001 ✓ |
| B2 Code LoRA | +16.6 [+13.4, +19.8] | <0.001 ✓ | +14.3 [+13.1, +15.5] | <0.001 ✓ |
| B3 Med LoRA | +3.9 [+1.4, +6.4] | 0.013 ✓ | +2.6 [+1.5, +3.8] | <0.001 ✓ |
| B4 1.5B multitask LoRA | +2.6 [-0.2, +5.4] | 0.136 | +3.1 [+2.0, +4.1] | <0.001 ✓ |
| B7 Oracle domain selection | +4.4 [+1.2, +7.5] | 0.032 ✓ | +3.5 [+2.3, +4.7] | <0.001 ✓ |
| B17 Prompt-level router | +4.5 [+1.5, +7.6] | 0.019 ✓ | +3.5 [+2.3, +4.7] | <0.001 ✓ |
| B8 Task arithmetic (merge) | +4.7 [+1.9, +7.6] | 0.013 ✓ | +2.9 [+1.8, +4.1] | <0.001 ✓ |
| B15 Uniform prob. mix | +4.7 [+1.7, +7.7] | 0.013 ✓ | +4.3 [+3.2, +5.5] | <0.001 ✓ |
| B16 Learned prob. mix | +3.5 [+0.4, +6.5] | 0.073 | +2.8 [+1.7, +4.0] | <0.001 ✓ |
| B18 Token-level hidden mix | +3.8 [+0.8, +6.8] | 0.035 ✓ | +2.4 [+1.3, +3.5] | <0.001 ✓ |
| B9 MIXIE (adapted) | +2.3 [-0.6, +5.3] | 0.136 | +2.2 [+1.1, +3.3] | <0.001 ✓ |
| B10 ExpertSteer (adapted) | +14.8 [+11.8, +17.7] | <0.001 ✓ | +12.1 [+10.8, +13.3] | <0.001 ✓ |
| B11 FineSteer (adapted) | +13.0 [+10.4, +15.7] | <0.001 ✓ | +10.2 [+9.0, +11.4] | <0.001 ✓ |
| B12 Activation comm. | +7.4 [+5.1, +9.8] | <0.001 ✓ | +6.7 [+5.8, +7.7] | <0.001 ✓ |
| B13 CALM (adapted) | +4.9 [+2.1, +7.6] | 0.004 ✓ | +2.3 [+1.2, +3.3] | <0.001 ✓ |
| B14 n-Musketeers-SFT | +5.0 [+2.3, +7.7] | 0.002 ✓ | +1.8 [+0.7, +2.8] | <0.001 ✓ |
| DMES round 1 (full-sequence steering) | +7.8 [+4.9, +10.7] | <0.001 ✓ | +5.5 [+4.4, +6.6] | <0.001 ✓ |

✓ = significant at 0.05 after Holm correction. For reference, vs 7B: B5 Qwen2.5-7B base fresh -16.0 pp; B5 Qwen2.5-7B base test -17.1 pp; B6 7B multitask LoRA fresh -15.3 pp; B6 7B multitask LoRA test -14.9 pp; 

### Per-domain differences vs the strongest baselines (fresh)

| Baseline | GSM8K Δ [CI] | APPS Δ [CI] | MedMCQA Δ [CI] | FinQA Δ [CI] |
|---|---|---|---|---|
| B9 MIXIE (adapted) | +4.7 [+1.2, +8.2] | +2.0 [-5.0, +9.1] | +0.2 [-3.7, +4.2] | +2.9 [-0.7, +6.5] |
| B4 1.5B multitask LoRA | +5.2 [+1.8, +8.6] | +2.6 [-4.4, +9.6] | +0.0 [-3.5, +3.5] | +3.7 [+0.3, +7.2] |
| B13 CALM (adapted) | +4.2 [+0.9, +7.5] | +3.8 [-2.6, +10.2] | +6.6 [+2.5, +10.7] | +2.9 [-0.3, +6.1] |
| B14 n-Musketeers-SFT | +4.0 [+0.7, +7.2] | +7.9 [+2.0, +14.0] | +3.0 [-0.9, +6.9] | +3.1 [-0.3, +6.5] |

## Table 3: ablations (seed 42; full method row is its seed-42 run for a like-for-like comparison)

| Variant | Fresh GSM8K | APPS | MedMCQA | **Macro** | Test macro | Δ fresh macro vs full |
|---|---|---|---|---|---|---|
| Full method (seed 42) | 77.4 | 25.4 | 46.2 | 49.7 | 41.2 | – |
| Uniform weights, no training | 75.8 | 26.3 | 40.0 | 47.4 | 38.5 | -2.3 |
| Interpolate raw expert states (no differences) | 76.4 | 28.9 | 43.8 | 49.7 | 40.0 | +0.0 |
| Static mean deltas (not input-specific) | 65.0 | 24.6 | 20.4 | 36.7 | 30.6 | -13.0 |
| Single layer (20) instead of 19-21 | 77.8 | 30.7 | 41.4 | 50.0 | 39.8 | +0.3 |
| Drop math expert | 60.4 | 26.3 | 46.6 | 44.4 | 37.1 | -5.2 |
| Drop code expert | 78.4 | 25.4 | 45.8 | 49.9 | 41.2 | +0.2 |
| Drop med expert | 77.8 | 26.3 | 16.6 | 40.2 | 33.0 | -9.4 |
| Round-1 router, prompt-only at inference (no retrain) | – | – | – | – (not run on fresh) | 39.4 | – |

## Table 4: efficiency (A100-80GB, prompt 512 + 128 generated tokens, greedy, measured)

| Method | Trainable params | TTFT bs1 (s) | Decode ms/token bs1 | Throughput bs16 (tok/s) | Peak mem bs16 (GB) |
|---|---|---|---|---|---|
| B0 Qwen2.5-1.5B base | 0 | 0.034 | 31.6 | 482 | 3.8 |
| B4 1.5B multitask LoRA | 0 | 0.068 | 69.2 | 229 | 4.0 |
| B9 MIXIE (adapted) | 1.2M | 0.106 | 104.0 | 143 | 6.7 |
| B13 CALM (adapted) | 247.8M | 0.292 | 152.1 | 84 | 7.2 |
| B14 n-Musketeers-SFT | 6.6M | 0.161 | 50.0 | 276 | 5.1 |
| B12 Activation comm. | 0 | 0.095 | 35.4 | 429 | 3.8 |
| DMES round 1 (full-sequence steering) | 2.4M | 0.141 | 86.7 | 154 | 6.5 |
| **DMES-PO (ours, final)** | 2.4M | 0.156 | 34.6 | 339 | 6.5 |
| B5 Qwen2.5-7B base | 0 | 0.046 | 31.1 | 449 | 15.9 |

## Table 5: round-2 dev selection (seed 42, 200 dev examples per domain; selection = max dev macro)

| Candidate | Steering at decode | Layers | Routing | GSM8K | APPS | MedMCQA | Macro |
|---|---|---|---|---|---|---|---|
| R2_po_late_prompt ← selected | none (prompt-only) | [19, 20, 21] | prompt | 79.0 | 34.0 | 50.0 | 54.3 |
| R2_po_late_scale | none (prompt-only) | [19, 20, 21] | prompt +learned scale | 78.5 | 33.5 | 49.5 | 53.8 |
| R2_po_np_prompt | none (prompt-only) + norm-preserve | [19, 20, 21] | prompt | 78.5 | 32.5 | 50.0 | 53.7 |
| R2_po_w1721 | none (prompt-only) | [17, 18, 19, 20, 21] | prompt | 78.5 | 33.0 | 49.5 | 53.7 |
| R2_po_w2022 | none (prompt-only) | [20, 21, 22] | prompt | 78.5 | 30.0 | 48.0 | 52.2 |
| R2_po_late_shared | none (prompt-only) | [19, 20, 21] | prompt shared | 77.0 | 32.5 | 47.0 | 52.2 |
| R2_po_w1820 | none (prompt-only) | [18, 19, 20] | prompt | 77.0 | 33.5 | 45.5 | 52.0 |
| R2_po_late_tok | none (prompt-only) | [19, 20, 21] | token | 74.5 | 32.0 | 46.0 | 50.8 |
| R2_decay16_prompt | decay τ=16.0 | [19, 20, 21] | prompt | 76.5 | 28.5 | 45.5 | 50.2 |
| R2_decay64_np_prompt | decay τ=64.0 + norm-preserve | [19, 20, 21] | prompt | 74.5 | 25.5 | 42.5 | 47.5 |
| R2_decay16_tok | decay τ=16.0 | [19, 20, 21] | token | 71.0 | 26.5 | 45.0 | 47.5 |
| R2_po_spread_prompt | none (prompt-only) | [7, 14, 21] | prompt | 77.0 | 25.0 | 38.5 | 46.8 |
| R2_decay64_prompt | decay τ=64.0 | [19, 20, 21] | prompt | 74.0 | 25.0 | 41.5 | 46.8 |
| R2_po_deep_prompt | none (prompt-only) | [23, 24, 25] | prompt | 76.0 | 29.0 | 34.0 | 46.3 |
| R2_full_np_prompt | full + norm-preserve | [19, 20, 21] | prompt | 72.5 | 26.5 | 35.5 | 44.8 |
| R2_po_mid_prompt | none (prompt-only) | [12, 13, 14] | prompt | 77.0 | 25.5 | 21.5 | 41.3 |
| R2_po_spread6_prompt | none (prompt-only) | [4, 8, 12, 16, 20, 24] | prompt | 78.5 | 24.0 | 17.5 | 40.0 |
