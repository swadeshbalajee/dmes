# Related work

Citations are to the papers whose method sections we read (notes in `docs/literature_notes.md`). We do not
claim novelty from architectural differences alone. DMES combines known ingredients: activation steering, LoRA
experts, and learned token-level gating.

## Composing experts at the output

* **MIXIE** (Sanyal et al., EMNLP 2025, "Mixing Inference-time Experts for Enhancing LLM Reasoning"). A learned
  token-level mixer predicts the exponents of a weighted product of base and expert next-token distributions,
  from the base model's previous-token hidden state. It is our B9. It fuses output distributions, while DMES
  fuses intermediate activations.
* **Probability mixtures / product-of-experts decoding.** Our B15/B16 are generic arithmetic mixtures,
  included as experimental controls, not as published algorithms.

## Merging weights

* **Task arithmetic / LoRA weight averaging.** Our B8 composes the *weight updates* ΔW = Σ λ_k B_k A_k, not
  the factors. It needs no extra inference compute, but it cannot condition on the input.

## Activation steering

* **ExpertSteer** (Wang et al., 2025). Steering vectors are derived from an expert model through auto-encoder
  alignment, mutual-information layer selection and Recursive Feature Machines, then added as constant biases
  to a target model. It is our B10. The vectors are static per domain, while DMES uses live, input-specific
  expert–base differences.
* **FineSteer** (2026). A query-dependent mixture of steering prototypes (K-means centroids of difference
  vectors) plus a low-rank continuous residual, regressed onto difference vectors and added at one layer. It is
  our B11. Like DMES, the steering is query-dependent. Unlike DMES, the vector is predicted from the query
  representation, not computed by running the expert.
* Ablation A3 (static mean deltas) is the "generic steering" counterpart of DMES inside our own architecture.
  Ablation A7 (shuffled deltas) separates input-specific expert computation from domain-generic steering.

## Activation communication and representation fusion between models

* **Communicating Activations Between Language Model Agents** (Ramesh & Li, ICML 2025). Grafts one model's
  intermediate last-token activation into another's (sum, mean or replace), optionally through a learned linear
  map. It is our B12. DMES communicates at every token and every intervention layer, with learned gating.
* **CALM** (Bansal et al., 2024, "LLM Augmented LLMs"). Learned cross-attention from a frozen anchor model to a
  frozen augmenting model's layer representations, every fourth layer. It is our B13. It has many more
  trainable parameters (248 M here, vs 2.4 M for DMES routers).
* **n-Musketeers** (Masukawa et al., 2026). A Perceiver adapter turns the frozen experts' final
  representations into soft prompt tokens for a LoRA-tuned policy trained with GRPO. Our B14 is an SFT
  adaptation (n-Musketeers-SFT).

## Mixture-of-experts routing over adapters

Prompt-level routing to a single adapter (our B17) and token-level hidden-state mixtures (our B18) are generic
designs, included as experimental controls.

## Attend-Adapt-Transfer (A2T) and other classical RL transfer

A2T (Rajendran et al.) is a **classical reinforcement-learning** transfer architecture: it learns attention
weights over source-task policies or value functions to solve a target task. Its state-dependent soft
combination of frozen source "experts" with a base learner is conceptually related to our token-dependent
gating over frozen LoRA experts, with a no-steering option. But it is **not** an LLM method, and we neither
present it as an existing LLM baseline nor reproduce it in this study.
