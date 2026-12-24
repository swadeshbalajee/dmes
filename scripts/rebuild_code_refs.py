"""Dev-only data-quality investigation: for the SAME APPS problems in every code split, choose as reference the
passing solution (among the same <=4 candidates validated before) with the most non-empty lines, instead of
the first passing one (often a terse 'clever' one-liner on Codewars). Writes data/splits_alt/code_*.jsonl."""
import json, sys
sys.set_int_max_str_digits(0)
from transformers import AutoTokenizer
from dmes import templates as T
from dmes.apps_exec import run_many
from dmes.paths import MAX_NEW, SPLITS, DATA, snapshot, SMALL
tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
raw = {}
d = snapshot("codeparrot/apps", "datasets")
for line in open(d / "train.jsonl"):
    r = json.loads(line)
    raw[f"apps-train-{r['id']}"] = json.loads(r["solutions"])[:4] if r["solutions"] else []
out = DATA / "splits_alt"; out.mkdir(exist_ok=True)
for split in ("expert_train", "router_train", "dev"):
    recs = [json.loads(l) for l in open(SPLITS / f"code_{split}.jsonl")]
    jobs = [(i, k) for i, r in enumerate(recs) for k, s in enumerate(raw[r["uid"]])
            if len(tok(T.code_completion(s), add_special_tokens=False)["input_ids"]) + 1 <= MAX_NEW["code"]]
    res = run_many([raw[recs[i]["uid"]][k] for i, k in jobs], [recs[i]["io"] for i, k in jobs], workers=16)
    best = {}
    for (i, k), rr in zip(jobs, res):
        if rr["passed"]:
            s = raw[recs[i]["uid"]][k]
            nl = sum(1 for l in s.splitlines() if l.strip())
            if i not in best or nl > best[i][0]:
                best[i] = (nl, s)
    changed = 0
    for i, r in enumerate(recs):
        assert i in best, r["uid"]
        new = T.code_completion(best[i][1])
        changed += new != r["completion"]
        r["completion"] = new
    with open(out / f"code_{split}.jsonl", "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
    print(split, len(recs), "changed", changed, flush=True)
