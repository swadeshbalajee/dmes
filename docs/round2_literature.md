# Round 2: does steering make generation degenerate, and how does the literature fix it?

**Context.** In round 1, DMES routed weight 0.92 to the medical expert's activation difference at layer 21 and applied it at *every* decoding step. 36% of MedMCQA generations ended in repetition loops that ran to the token budget (11.8% for the medical expert alone). The teacher-forced NLL looked fine (2.18 vs 2.17), so the error is a free-running (exposure-bias) effect. Applying the same routers to prompt positions only (A8) lowered truncation to 6.5% and raised dev macro from 45.7 to 50.8.

## The problem is well documented

* **Accumulating displacement.** Uniform per-token steering "displaces representations from the distribution the model was trained on"; the displacement "accumulates across the sequence", so fluency drops as strength grows. On Gemma-2-2B, full steering raised rep-3 from 0.01 to 0.09 and PPL from 23 to 41 ([Right Token, Right Time / CLABS, arXiv 2611.18274](https://arxiv.org/html/2611.18274)).
* **Off-manifold additive shifts.** Additive interventions can push representations off the model's activation manifold and induce incoherent or repetitive text ([arXiv 2604.08169](https://arxiv.org/pdf/2604.08169); [Bernoulli sparse steering, arXiv 2607.05615](https://arxiv.org/pdf/2607.05615)).
* **Constant strength over long generations.** A constant steering strength across generation "risks destabilizing generation or causing unnatural repetition", especially in multi-step reasoning ([arXiv 2510.01246](https://arxiv.org/html/2510.01246v1)).
* **Theory.** For a one-layer attention model, large additive steering strength provably collapses sampling onto a single attractor, whatever the prompt ([Activation Steering and the Dynamics of LM Sampling, arXiv 2612.15310](https://arxiv.org/html/2612.15310)).
* **Utility collapse with full-sequence steering.** Full-sequence steering vectors cut tinyGSM8K accuracy by 68–90%; prompt-only vectors cut it by 18–29% ([PrOSV, arXiv 2605.05983](https://arxiv.org/html/2605.05983)).

## Mitigations used in the literature, and what we test

| Fix | Literature | Round-2 configuration (all trained *matched*: the same rule during router training and generation) |
|---|---|---|
| (a) Steer prompt positions only | PrOSV (prefill only, trained jointly); ReFT/LoReFT intervenes on fixed prompt prefix/suffix positions ([arXiv 2404.03592](https://arxiv.org/abs/2404.03592)); CAST / COBRAS evaluate the condition on the prompt only ([arXiv 2409.05907](https://arxiv.org/pdf/2409.05907)) | `R2_po_*`: windows mid / late / deep / spread(3) / spread(6), prompt- or token-level routing |
| (b) Norm preservation | rescale the steered activation to its original norm (Turner et al.; used inside CLABS and GeoSteer, [arXiv 2609.10658](https://arxiv.org/html/2609.10658)) | `R2_full_np_prompt`, `R2_decay64_np_prompt`, `R2_po_np_prompt` |
| (c) Gated / decaying strength over generated tokens | token-wise decay of the steering coefficient (arXiv 2510.01246); budgeted per-token Bernoulli gates CLABS/CFP; Bernoulli sparse steering | `R2_decay{16,64}_*`: generated token k is steered with strength exp(−(k+1)/τ). This interpolates between prompt-only (τ→0) and round-1 DMES (τ→∞). |
| (d) Repetition penalty at decoding | CLABS uses a penalty of 1.1 | *not used*: it would change the shared greedy decoding protocol for every method |

Our learned no-steering gate (w₀) is already a per-token gate in the sense of GAPS/CLABS. The difference is that it is trained only with teacher-forced CE, which never penalises compounding errors at decode time. That is why an explicit schedule (prompt-only or decay) is needed.

Selection follows the round-1 rules: predeclared candidates, macro dev accuracy, cost as tiebreak. The final round-2 claim is confirmed on a *fresh* confirmation set that has never been used (`scripts/make_fresh.py`; GSM8K train / MedMCQA train / APPS intro train / FinQA dev leftovers). The original test sets are reported too, with the caveat that they were seen at the end of round 1.
