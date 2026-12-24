# Literature notes (read from papers' method sections, 2026-12-19)

## B9 MIXIE (Sanyal et al., EMNLP 2025, pp. 21235-21249)
- p(y_t|y<t) = (1/Z) p_B^{w_b} * prod_i p_Ei^{w_i}  (Eq.3; weighted product of experts in prob space = weighted sum of log-probs, renormalised)
- Weights token-level from mixer G(h_{t-1}) = W2 σ(W1 h_{t-1}) (Eq.4), h_{t-1}=base model's hidden state of previous token (last layer); W1: d->d/2, W2: d/2->N+1.
- Train: CE LM objective, all LLMs frozen, only mixer trained. lr 7e-5, wd 0.1, per-device bs 8. Weights normalisation (softmax?) not stated.
- No official code link on landing page.

## B10 ExpertSteer (Wang et al., arXiv 2505.12313v2) code: github.com/weixuan-wang123/ExpertSteer
- Per expert layer i: hidden states of K examples; one-affine-layer AE f: d_E->d_T, g: d_T->d_E, MSE recon (2000 ex).
- Layer pairs (i,j) chosen by MI(f(h^E_i), h^T_j), select top-P with LOWEST MI (500 ex).
- RFM (Laplacian-ish kernel, AGOP iterations) on one-vs-rest labels (2000 pos domain / 2000 neg); steering vector = top eigenvector of M.
- Inject h_j^T += eps * f(nu_i) (or eps*nu_i when same dim); constant bias at all positions; eps in {1,2,4,...,16}, P in 1..10, tuned on dev.
- One expert per domain; no multi-expert combination described.

## B11 FineSteer (arXiv 2604.15488, ACL 2026) code: github.com/YukinoAsuna/FineSteer
- SCS gate: PCA subspace V of IR activations, s(h)=||V^T(h-mu)||^2/||h-mu||^2; soft gate default.
- MoSE: prototypes c_j = K-means centroids (K via Calinski-Harabasz) of normalised difference vectors delta_i = P(q+r+) - P(q+r-).
- alpha(h) = softmax((W_K C)^T (W_Q h)/sqrt(d_k)); residual U_res beta(h), U_res = top n (10-15) PCA of deltas (fixed), beta = small MLP.
- Loss: (1/M) sum ||v(h_i) - delta_i||^2 + lambda_reg||Theta||^2 (regression to delta, not LM loss). ≤100 epochs, early stop.
- Inject H <- H + lambda * g(h) * v(h), lambda in {1.5..3.5}, broadcast over all tokens, h = pooled query rep (last token / mean).

## B12 Activation Communication (Ramesh & Li, ICML 2025, arXiv 2501.14082)
- A's layer-k last-token activation grafted into B's layer-j last-token activation (prompt pass), f in {sum, mean, replace}; replace best; k=j=26 for 32-layer LLaMA (chosen on coordination games). Generation continues from B.
- Optional learned W (linear, MSE regression A->B on 3072 C4 sentences, Adam lr1e-3, 10 ep, bs32).
- Single sender. No official code.

## B13 CALM (Bansal et al., arXiv 2401.02412)
- Anchor m_B, augmenting m_A both frozen; every 4th layer of m_A connected; per pair: f_proj linear D_A->D_B, multi-head cross-attn (Q from anchor H_Bj, K,V from f_proj(H_Ai)), residual H_Bj + f_cross(...). n_heads = anchor heads.
- Trained with LM objective on small fraction of data. Multiple augmenting models: separate proj+cross-attn per model (described, not evaluated). Both models re-run on growing prefix each step. No code; no hparams given.

## B14 n-Musketeers (Masukawa et al., arXiv 2602.09173)
- Frozen experts: final-layer last-token hidden state h_i (prompt only, forward only); z_i = h_i W_i (d=512).
- Perceiver: m=8 learned latent queries, 8 heads cross-attn over n expert tokens, C' = FFN(Q_lat + attn), FFN tanh 2-layer d->d/2->d; C = C'W_out+b (near-zero init) -> m soft-prompt tokens prepended/attached to policy input [x || C].
- Policy LoRA rank 8 trainable + adapter; GRPO group 8, beta .04, lr 1e-4, eff bs 32. No SFT stage. No code.
- Our adaptation: n-Musketeers-SFT (CE instead of GRPO).

## Official-code inspection (2026-12-19)
- ExpertSteer repo (github.com/weixuan-wang123/ExpertSteer): contains only README.md, no source code. Implementation
  therefore follows the paper text; unstated details are our documented choices (see BASELINE_IMPLEMENTATION.md).
- FineSteer repo (github.com/YukinoAsuna/FineSteer, finesteer_moe/core.py, models.py, run_truthfulqa.py):
  * layer default 12; query rep hq = hidden_states[layer][0,-1] (last prompt token)
  * delta = mean over RESPONSE tokens of (h_correct - h_incorrect) at the layer
  * preset MoSE: normalize_deltas=True (prototypes = cluster means of L2-normalised deltas), clustering in PCA(256) space,
    K in [4,10] by Calinski-Harabasz (KMeans rs=42, n_init=10/20), residual basis = PCA(10) of centred raw deltas
  * AGN: query=Linear(d,d), key=Linear(d,d) (attention_dim=d), alpha=softmax(QK^T/sqrt(d)), value=Identity
  * beta = Linear(d,d)-ReLU-Linear(d,10); steering = alpha@C + beta(h)@U^T
  * train: MSE, AdamW lr 5e-4 wd 1e-5, full-batch, 100 epochs, early stop patience 8 on 10% val, clip 1.0, seed 0
  * SCS gate NOT implemented in code (ungated). Injection: forward hook on layers[layer] output, constant
    strength(2.5)*v added to every position (prompt + generated); greedy decoding.
