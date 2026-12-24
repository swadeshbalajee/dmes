# Method: Dynamic Multi-Expert Activation Steering (DMES)

Code: `src/dmes/methods/dmes.py`; shared engine: `src/dmes/engine.py`.

## Components

* **Backbone.** One frozen Qwen2.5-1.5B (base, not instruction-tuned). The output head (tied embedding) is
  frozen.
* **Experts E1–E3.** Three independently trained LoRA adapters (r=16, α=32, all attention and MLP projections)
  on the same frozen checkpoint: math, code, medicine (seed 42).
* **Reference stream.** The frozen base model, unsteered at every layer.
* **Receiver.** The frozen base model that receives the interventions and produces the output.
* **Routers.** The only trainable parameters: one per intervention layer (independent) unless `shared`.

All streams process the same causal token prefix.

## Intervention

For expert *i*, intervention layer *l* (zero-based, post-transformer-block residual stream) and token *t*:

```
delta_i[l,t] = h_{E_i}[l,t] - h_ref[l,t]                       (reference stream never steered)
x[l,t]       = concat( n(h_recv[l,t]), n(delta_1[l,t]), n(delta_2[l,t]), n(delta_3[l,t]) )   in R^{6144}
w[l,t]       = softmax( W2 · SiLU( W1 · x[l,t] + b1 ) + b2 )    W1: 6144->128, W2: 128->4
h_recv[l,t] <- h_recv[l,t] + sum_{i=1..3} w_i[l,t] · delta_i[l,t]          (w_0 = "no steering")
```

`n(·)` is parameter-free RMS normalization, applied to each vector separately and used for the router input
only. The *original* deltas are added. The no-steering output `w_0` corresponds to a zero intervention.
Initialization: `W2 ~ N(0, 0.01²)`, `b2 = (2, 0, 0, 0)`, so `w_0 ≈ 0.71` at initialization (moderately
favoring no steering). Trainable parameters: 3 × (6144·128 + 128 + 128·4 + 4) = 2.36 M.

**Prefix reuse (exact).** No intervention happens before the first intervention layer `l0`, so the receiver's
residual stream equals the reference stream's up to and including layer `l0`. The receiver therefore forks
from `h_ref[l0]`, is steered, and runs layers `l0+1 … 27` on its own KV cache. The reference and expert streams
stop at the deepest intervention layer `lmax`. `tests/test_engine.py` checks that the reference states are
bit-identical whatever the router does, and that they match the plain base model.

## Training (routers only)

Data: the mixed 1,500-example router-train set (500 per domain).
Objective: teacher-forced, response-only next-token cross-entropy. The per-domain token-mean is averaged over
domains, and effective batches are stratified across domains.

Per micro-batch:
1. Expert and reference states for layers 0…`lmax` come from one batched, no-grad source pass, with per-row-group
   LoRA segments.
2. The deltas are formed from them.
3. The receiver runs from `l0` with interventions; gradient checkpointing is applied per layer, and there is no
   detach after any intervention.
4. Cross-entropy is computed, and the loss is backpropagated through the receiver into all routers.

Optimization: AdamW (lr 1e-3, weight decay 0.01), 2 epochs, effective batch 16 (micro-batch 4 × 4), 3%
warm-up then linear decay, gradient clipping at 1.0, seeds 42/123/456. Backbone, experts, reference and head
are frozen; `test_router_grads_and_frozen` checks gradients and parameter equality.

The deltas are computed on the fly rather than cached on disk. Caching would need about 17 GB for the router set
at three layers, and the source pass is cheap compared with the receiver's backward pass. This option is
explicitly allowed by the specification ("streaming or batch-wise computation").

## Inference

Greedy autoregressive decoding with only the receiver's output distribution. Each generated token is fed to
every expert and reference branch. Each branch keeps its own pre-allocated causal KV cache, so the deltas are
recomputed on the actual generated prefix at every step.

* **Correctness-first path.** `generate_batch(use_cache=False)` recomputes the full prefix at each step.
* **Optimized path.** Incremental KV caches; expert and reference streams batched in one forward and stopped at
  `lmax`; the receiver forks at `l0`.

`test_incremental_equals_full_prefix` checks the optimized path against the correctness-first one for token-level
and prompt-level routing. `test_cached_vs_uncached_deltas` checks that, in fp32, the deltas agree to a relative
error below 1e-3.

## Development-only exploration (predeclared, limited)

1. Windows: early (5, 6, 7), middle (12, 13, 14), late (19, 20, 21), each with independent token-level routers.
2. At the best window: a shared router across layers, and prompt-level routing (weights computed from the
   mean-pooled prompt inputs, then held fixed for all generated tokens; the deltas stay live).

Criterion: highest macro-average dev accuracy (GSM8K, APPS, MedMCQA dev, 200 each), with estimated inference
cost as the tiebreak (`scripts/select_configs.py`). The result is frozen in `configs/frozen_method.json` before
any test evaluation of our method.

## Ablations (`scripts/freeze_method.py`)

| ID | Change | Retrained? |
|---|---|---|
| A1 | uniform expert weights 1/3, no router, no gate | no |
| A2 | raw expert states: router input `n(h_Ei)`; update `h ← w0·h_recv + Σ w_i·h_Ei` | yes |
| A3 | static deltas: mean `delta_i[l]` over all router-train tokens | yes |
| A4 | single intervention layer (middle of the window) | yes |
| A5 | no no-steering gate: softmax over the 3 experts | yes |
| A6 | remove one expert at inference (its logit set to −∞, renormalized) | no |
| A7 | deltas taken from a random *other* router-train example of the same domain (teacher-forced donor prompt + reference answer, aligned by position) | no |
| A8 | steering only on prompt positions; generated tokens unsteered (they still attend to the steered prompt cache) | no |

For FinQA, A7 uses math-domain donors, declared a priori.

## What is NOT in the method

The method does not mix vocabulary probabilities, merge LoRA weights, add a fourth adapter, use reinforcement
learning, or add auxiliary losses.

## Round 2 final variant: DMES-PO (prompt-only steering) — `configs/frozen_method_r2.json`

Round 1 applied the intervention at every position, including generated tokens. This compounded during free-running decoding and caused repetition loops (see `docs/round2_literature.md`). The final method keeps every component above and changes only *where* the intervention acts:

* **Prompt pass.** The reference stream and the three expert streams run over the prompt. At layers 19, 20 and 21, the receiver hidden states at prompt positions become `h + Σ_i w_i,l · delta_i,l`. The weights come from the per-layer router, with prompt-level routing (one weight vector per example per layer).
* **Decoding.** The expert and reference streams are not run, and generated positions are not steered. The receiver (the plain base model) decodes from the KV cache produced by the steered prompt pass. Its decode cost therefore equals the base model's.
* **Training.** It is trained "matched": the routers are trained with the same prompt-only intervention under teacher forcing, on the response NLL. `tests/test_engine.py::test_prompt_only_train_matches_generation` checks that the teacher-forced log-probs equal the cached-generation log-probs.
* **Selection.** It was chosen on dev (seed 42) out of 17 round-2 candidates. The candidates covered prompt-only vs decaying (τ = 16/64) vs full-sequence steering, norm preservation, layer windows, token vs prompt routing, a shared router, and a learned per-layer scale. All round-2 ablations (R2A_*) are defined in `scripts/freeze_r2.py`.
