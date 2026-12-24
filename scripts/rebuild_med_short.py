"""Dev-only formatting investigation for MedMCQA: greedy decoding of the medical expert falls into repetition
loops on long, noisy explanations (31% of dev outputs hit the budget). Smallest adjustment: keep the SAME dev/test
sets; in expert-train and router-train keep only examples whose completion is <= MAX_MED_COMPLETION tokens and top
up from unused pool candidates (same seeded candidate order, same filters, de-duplicated against test, dev and
all other training examples). Writes data/splits_alt/med_{expert_train,router_train}.jsonl."""
import json, random, sys
sys.set_int_max_str_digits(0)
from transformers import AutoTokenizer
from dmes import data_prep as DP
from dmes.paths import SPLITS, DATA, snapshot, SMALL, MAX_SEQ
MAXC = 128
tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
rng = random.Random(DP.SEED)
# reproduce data_prep's rng consumption: math pool shuffle, code pool shuffle, then med
for dom, fn in (("math", DP.load_gsm8k), ("code", DP.load_apps)):
    pool, _, _ = fn(tok); rng.shuffle(pool)
pool, test, _ = DP.load_medmcqa(tok); rng.shuffle(pool)
cur = {s: [json.loads(l) for l in open(SPLITS / f"med_{s}.jsonl")] for s in ("expert_train", "router_train", "dev")}
used = {r["uid"] for v in cur.values() for r in v}
assert used <= {r["uid"] for r in pool[:8000]}, "rng replay mismatch"
short = lambda r: len(tok(r["completion"], add_special_tokens=False)["input_ids"]) + 1 <= MAXC
cands = [r for r in pool[8000:40000] if r["uid"] not in used and short(r)
         and len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) + MAXC <= MAX_SEQ]
ref_texts = [t["text_key"] for t in test] + [r["text_key"] for v in cur.values() for r in v]
dup, _ = DP.near_dup_mask([r["text_key"] for r in cands], ref_texts)
cands = [r for r, d in zip(cands, dup) if not d]
ci = 0
for s, n in (("expert_train", 1500), ("router_train", 500)):
    keep = [r for r in cur[s] if short(r)]
    k0 = len(keep)
    while len(keep) < n:
        keep.append(cands[ci]); ci += 1
    with open(DATA / "splits_alt" / f"med_{s}.jsonl", "w") as f:
        for r in keep: f.write(json.dumps(r) + "\n")
    print(s, "kept", k0, "topped up", n - k0)
