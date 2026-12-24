# Dataset card

All splits are produced by `python -m dmes.data_prep` (seed 20261219) followed by the documented medical
revision (`scripts/rebuild_med_short.py`, see §5). `data/splits/manifest.json` records every filter count and a
SHA-256 hash of every split file; `tests/test_data_eval.py` verifies hashes, sizes, provenance and disjointness.
Tokeniser for every length budget: Qwen2.5-1.5B (identical to Qwen2.5-7B's).

## 1. Sources

| Domain | Expert | Training pool (official) | Locked test set | Metric |
|---|---|---|---|---|
| Mathematics | E1 | `openai/gsm8k` main/train (7,473) | GSM8K test (1,319) | normalised numeric exact match |
| Python | E2 | `codeparrot/apps` train, `introductory` (2,639; 2,398 with test cases) | APPS test `introductory` (1,000) | greedy Pass@1, all official tests |
| Medicine | E3 | `openlifescienceai/medmcqa` train (182,822) | MedMCQA **validation** (4,183), used as a locked test set (official test labels are unavailable) | option accuracy |
| Finance (held out) | none | none: **never** used for training, calibration or selection | FinQA public test (`czyssrs/FinQA` GitHub, 1,147) | normalised numeric answer accuracy |

The HF APPS loader is a dataset script, which `datasets` 5.x does not run. We therefore read the repository's
`train.jsonl` / `test.jsonl` files directly from the HF snapshot. Their content is identical to the loader's.

## 2. Split sizes (per trained domain, all drawn from the official TRAIN pool)

| Split | Per domain | Total | Used by |
|---|---|---|---|
| expert_train | 1,500 | 4,500 | E1–E3 (one domain each) |
| router_train | 500 | 1,500 | every composition method (routers, fusion modules, offline fits) |
| dev | 200 | 600 | all model/hyper-parameter selection |
| pilot | 500 | 2,000 incl. FinQA | fixed seeded subset of the eligible TEST set (initial benchmark) |
| test | GSM8K 1,319 · APPS 999 · MedMCQA 4,183 · FinQA 1,105 | | final results |

B4/B6 (multitask) are trained on expert_train ∪ router_train: 6,000 unique examples with the same reference
completions.

## 3. Filters (counts from the manifest)

* **Context budget.** Max sequence length is 2,048. Training examples with prompt + completion + EOS over 2,048,
  or a completion longer than the benchmark's generation bound, are **removed, never truncated**. Generation
  bounds (identical for all methods) are GSM8K 400, APPS 768, MedMCQA 320 and FinQA 400 new tokens. A test example
  is eligible if prompt + bound ≤ 2,048. This excludes APPS 1/1,000 and FinQA 42/1,147. GSM8K and MedMCQA lose
  nothing.
* **Answer formatting.**
  * GSM8K: `<<…>>` calculator annotations are stripped, and the final answer must match `-?\d+(\.\d+)?`
    (0 failures).
  * MedMCQA: `cop ∈ {0..3}`, four non-empty options and a non-empty explanation. 22,892 pool items without an
    explanation are excluded, because the training format requires one.
* **APPS reference solutions.** Reference solutions are executed in the same sandbox used for evaluation, against
  all official train test cases. The first of up to four candidate solutions that passes every test and fits the
  768-token budget is kept. 63 problems have no valid reference and 241 have no test cases; both are excluded.
  2,314 problems remain eligible, at least the 2,200 required, so no sample-count adjustment was needed.
* **De-duplication.** Exact and near duplicates are removed: word-trigram shingle Jaccard ≥ 0.7, on question text
  for GSM8K/APPS and question + options for MedMCQA. A training-pool item is dropped if it duplicates *any* test
  item, or an earlier selected training item (greedy, in seeded order). Test sets are never altered. Removed:
  GSM8K 1 within-train; APPS 3 within-train and 1 near-test; MedMCQA 76 within-train and 1 near-test.
  MedMCQA candidates were screened from a seeded 8,000-item prefix of the shuffled pool.

## 4. Templates

These are identical for every method and model; see `src/dmes/templates.py`.

* **Math:** instruction, `Problem: …`, `Solution:` → worked solution, then `#### <answer>`.
* **Code:** instruction (stdin/stdout, or a call-based starter for `fn_name` problems), `Problem: …`, then
  `Solution:` and a `python` code fence → code, then the closing fence.
* **Medicine:** instruction, question, options A–D, `Explanation:` → explanation, then `Answer: <letter>`.
* **FinQA:** instruction, pre-text, table (`|`-separated rows), post-text, `Question: …`, `Solution:`. The format
  mirrors the math template, so a numeric answer after `####` is expected.

The SFT loss masks prompt and padding tokens. Domains are balanced with stratified effective batches and a
per-domain token-mean loss averaged over domains, so long code responses cannot dominate.

## 5. Revision 2 (medical expert-train / router-train), made on development evidence only

The v1 medical expert (trained on explanations of up to 320 tokens) fell into greedy repetition loops on 31% of
dev questions. Its dev accuracy was 35.0%, below the math expert's 50.5%. The smallest adjustment we made:
keep the same dev and test sets, keep the v1 medical expert-train/router-train examples whose completion is
≤ 128 tokens (1,066 of 1,500 and 364 of 500), and top up from unused, de-duplicated pool items in the same seeded
order. The v2 expert scores 49.0% on medical dev with an 8% truncation rate. The v1 files are kept in
`data/splits_v1_superseded/`, and the manifest records the revision.

A second investigation, using the most explicit (most lines) passing APPS reference instead of the first one,
**did not** change dev accuracy (25.0% vs 25.0%). It was not adopted (`data/splits_alt/code_*`, kept for audit).

## 6. Known properties and threats

* **APPS train/test mismatch.** The introductory *train* pool is about 95% call-based Codewars problems (1,429 of
  1,500 in expert_train). The introductory *test* split is about 99% stdin-based AtCoder, Codeforces and Kattis
  problems (10 of 999 call-based). Code-expert gains on dev (call-based) need not transfer to test. Some test
  problems also accept several correct outputs while the official tests check one; this affects every method
  equally.
* **MedMCQA validation as test.** It is used only once, as a locked test set. Model selection never sees it.
* **FinQA.** We report *direct numeric answer accuracy*: the first number after `####` (falling back to the last
  number in the output), compared with the official `exe_ans` at 1% relative tolerance (+1e-4 absolute). Values
  ×100 and ÷100 are also accepted, to absorb the percent-versus-fraction ambiguity, and yes/no gold answers are
  compared as strings. This is **not** FinQA's official program-execution accuracy.
