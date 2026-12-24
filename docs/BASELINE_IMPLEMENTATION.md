# Baseline implementation

Every method runs on the same functional engine (`src/dmes/engine.py`), with the same three frozen LoRA experts
(seed 42), the same router-train data (1,500 examples) wherever the method learns something, the same prompts,
the same greedy decoder with the same stop rules and token budgets, and the same scorers. Notes from reading each
paper's method section and official code are in `docs/literature_notes.md`.

**Label legend:** **F** = faithful reproduction of the published mechanism. **CA** = controlled adaptation to
this setting (same experts, data and decoding), with every deviation listed. **EXP** = experimental comparison,
not a published algorithm.

## Standard model baselines

| ID | Method | Details |
|---|---|---|
| B0 | Qwen2.5-1.5B base | zero-shot, same templates |
| B1–B3 | single expert LoRA | E1/E2/E3, evaluated on every domain (specialization matrix) |
| B4 | 1.5B multitask LoRA | expert-train ∪ router-train (6,000 unique examples); same LoRA recipe as the experts; domain-balanced loss; seeds 42/123/456 |
| B5 | Qwen2.5-7B base | zero-shot |
| B6 | 7B multitask LoRA | same data and recipe as B4 (micro-batch 2 × 8) |
| B7 | oracle expert selection | adapter chosen from the benchmark's domain metadata, never answers; FinQA → math expert (declared a priori: numeric reasoning) |
| B8 | task arithmetic | ΔW = λ·Σ_k ΔW_k, with ΔW_k = s_k·B_k·A_k the *actual* weight updates, stored exactly as a rank-48 concatenated LoRA (`Stack.add_concat_adapter`; `test_merge_is_exact_weight_space_sum` checks equality with the dense sum and that it differs from averaging the A/B factors). λ ∈ {0.33 (averaging), 0.5, 0.7, 1.0}, chosen on dev. |

## Published literature baselines

### B9 MIXIE (Sanyal et al., EMNLP 2025), label CA

**Paper:**
- p(y_t) ∝ p_B^{w_b} · Π_i p_{E_i}^{w_i} (Eq. 3).
- Token-level weights come from G(h_{t-1}) = W2·σ(W1·h_{t-1}) (Eq. 4), where h is the base model's
  previous-token hidden state, W1: d→d/2 and W2: d/2→N+1.
- Only G is trained, with the LM cross-entropy objective; lr 7e-5, weight decay 0.1, per-device batch 8.
- No official code link.

**Ours:**
- Base = frozen Qwen2.5-1.5B; experts = our three LoRAs.
- σ = ReLU and the weights are normalized by softmax; the paper leaves both unspecified.
- h = the base model's final-norm hidden state at the position that predicts y_t.
- lr 7e-5, weight decay 0.1 (paper); 2 epochs, effective batch 16 (matched to ours).

**Deviation:** the paper's experts are full fine-tunes trained on reward-filtered data, and its base is itself a
fine-tuned E_RAW model.

### B10 ExpertSteer (Wang et al., 2025), label CA

The official repository contains only a README, so the implementation follows the paper text.

**Paper:**
- One-affine-layer auto-encoder alignment.
- Layer pairs (i, j) with the *lowest* mutual information.
- A Recursive Feature Machine (RFM) trained on one-vs-rest labels; the steering vector is the top eigenvector
  of the RFM metric M.
- h_j ← h_j + ε·ν, with P ∈ 1..10 and ε ∈ {1, 2, 4, …, 16} tuned on dev.

**Ours:**
- **Alignment and data.** Expert and target share an architecture (d_E = d_T), so ν is used directly (the paper's
  Eq. 3, second case) and no auto-encoder is needed. Features are last-prompt-token residuals at every layer, for
  the router-train prompts.
- **RFM.**
  - Laplace kernel exp(−‖x−z‖_M / L), with L = the median M-distance (our choice).
  - Ridge 1e-3·n, 5 iterations, M normalized to mean diagonal 1, features z-scored.
  - ν is mapped back to raw coordinates, unit-normalized, and its sign oriented towards the positive class.
- **MI and selection.**
  - MI uses a Gaussian estimator: PCA(16) on each side, I = −½ Σ log(1−ρ²) over the canonical correlations
    (the paper does not specify its estimator).
  - All 28×28 (i, j) pairs are scored, and the top-P lowest-MI pairs are kept.
- **Routing and tuning.** The paper steers one expert per target, so we route the vector set by domain
  metadata (like B7); FinQA uses the math expert. Grid on dev: P ∈ {1, 3} × ε ∈ {4, 8, 16}.
- **Injection.** ν is added at every position, prompt and generated.

### B11 FineSteer (2026), label CA

The official code (`finesteer_moe/`) was inspected; its defaults are reproduced.

**Official code defaults:**
- Layer 12; query representation = the last prompt token.
- Delta = the mean over response tokens of (preferred − undesired) hidden states.
- Prototypes = K-means centroids of L2-normalized deltas, clustered in PCA(256) space, with K ∈ [4, 10] chosen by
  Calinski–Harabasz.
- Residual basis = PCA(10) of the centred raw deltas.
- α = softmax((W_K·C)(W_Q·h)/√d), with W_Q and W_K = Linear(d, d) and an identity value.
- β = Linear(d, d) → ReLU → Linear(d, 10).
- Training: MSE, AdamW (lr 5e-4, weight decay 1e-5), full batch, ≤100 epochs, early stopping with patience 8 on a
  10% validation split.
- Injection: λ·v added at every position (prompt and generated), with no gate. The SCS gate described in the
  paper is not in the code.

**Ours:**
- "Preferred" = the domain expert's hidden states, "undesired" = the base model's, both on the router-train
  reference response. In other words, delta = the mean response-token (expert − base) shift at layer 12.
- λ ∈ {1.0, 2.5 (code default)} is tuned on dev. MoSE is re-fitted per seed.

### B12 Communicating Activations (Ramesh & Li, ICML 2025), label F mechanism / CA routing

**Mechanism:** the sender's layer-k activation at the last prompt token is grafted into the receiver's layer-j
activation at the last prompt token, with f ∈ {replace, mean}. Decoding then continues with the receiver only.
There is no learned W: the paper's default AC needs none, and the models here share one embedding space.

**Ours:**
- Sender = the domain-routed expert (the paper uses a single sender model; FinQA uses the math sender).
- Receiver = the base model.
- k = j ∈ {14, 23}. 23 is the paper's 26/32 scaled to 28 layers; 14 is the middle layer.
- f ∈ {replace, mean}, tuned on dev.

### B13 CALM (Bansal et al., 2024), label CA

**Paper:**
- Anchor and augmenting models are both frozen.
- Every 4th layer: f_proj (D_A→D_B) plus multi-head cross-attention (Q from the anchor, K and V from the
  projected augmenting states), added residually: H_B ← H_B + f_cross(f_proj(H_A), H_B).
- Trained with the LM objective. Multiple augmenting models are described (one f_proj + f_cross per model) but
  not evaluated.
- No code and no hyper-parameters are published.

**Ours:**
- Anchor = the base model; three augmenting models (the experts).
- Composition layers {3, 7, …, 27}, 12 heads, causal attention over all previous expert positions, with cached
  K/V during decoding.
- 248 M trainable parameters.
- Our choices:
  - **W_O zero-initialized**, so the composed model equals the anchor at initialization.
  - **Parameter-free RMS pre-normalization** of the anchor and expert states before the projections. Without
    it, training diverged on step 2 (gradient norm 2,870, loss 28), because of Qwen's massive residual outlier
    dimensions.
  - lr 1e-4, 2 epochs, effective batch 16.

### B14 n-Musketeers-SFT (Masukawa et al., 2026), label CA: RLVR replaced by SFT

**Paper:**
- Final-layer last-prompt-token states of the frozen experts → per-expert W_i (d→512).
- A Perceiver with 8 latent queries, 8 heads and a tanh feed-forward (d→d/2→d), then W_out (near-zero
  initialization) → 8 soft tokens appended to the policy input.
- Policy = base + rank-8 LoRA. GRPO (group 8, β 0.04, lr 1e-4, effective batch 32). No code.

**Ours:**
- The same adapter; policy LoRA rank 8, α 16, on q/k/v/o (target modules unstated in the paper).
- Trained with response-only **SFT cross-entropy** on router-train data instead of GRPO.
- lr 1e-4, weight decay 0.01, 2 epochs, effective batch 16.
- **Label: n-Musketeers-SFT.**

## Additional architectural comparisons (EXP)

| ID | Method | Details |
|---|---|---|
| B15 | uniform output-probability mixture | p = ⅓ Σ_i p_{E_i} |
| B16 | learned output-probability mixture | token-level gate (Linear(3·1536, 128)–SiLU–Linear(128, 3)) on the RMS-normalized final hidden states of the 3 experts → convex weights over their *probabilities*; SFT cross-entropy |
| B17 | learned prompt-level router | input: RMS-normalized, mean-pooled final base states of the prompt; MLP (1536–128–3); trained without domain labels to maximize the sequence-level mixture likelihood log Σ_k w_k·p_k(y\|x), using precomputed expert log-likelihoods; inference picks the top-1 expert adapter for the whole output |
| B18 | learned token-level raw hidden-state mixture | convex mixture (router architecture identical to ours) of the **final** post-block residuals of base and the 3 experts, then the shared final norm and head; SFT cross-entropy |

## Selection protocol for tuned baselines

B8, B10, B11 and B12 are selected by the same predeclared criterion as our method: highest macro dev accuracy,
with inference cost as the tiebreak (`configs/selections.json`). Configurations and seed-42 pilot results are
locked in `configs/baseline_lock.json` before our method is trained.
