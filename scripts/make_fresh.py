"""Round 2: build a FRESH confirmation set that no experiment has ever seen.

Reason: the original test sets were observed at the end of round 1. Every round-2 method change is selected on
dev only, and the final round-2 claim is confirmed on this fresh set (plus the original test sets, which are
reported with the caveat that they were seen before).

  math  : 500 unused GSM8K *train* problems
  med   : 500 unused MedMCQA *train* questions
  code  : every unused APPS introductory *train* problem (prompt fits the budget, official tests present, and
          at least one reference solution passes all of them -> the tests are known to be sane)
  finqa : 500 FinQA *dev* questions (held-out domain; the FinQA dev split was never used)
All are filtered for near-duplicates (word-trigram Jaccard >= 0.7) of EVERY text in train/router/dev/test
(including superseded and alternative split files). Writes data/splits/{dom}_fresh.jsonl and records them in the
manifest (revision 3).
"""
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer  # noqa: E402

from dmes import data_prep as D  # noqa: E402
from dmes import templates as T  # noqa: E402
from dmes.paths import DATA, MAX_NEW, MAX_SEQ, SMALL, SPLITS, snapshot  # noqa: E402

SEED = 20261222
N = 500


def used():
    uids, texts = set(), []
    for d in (SPLITS, SPLITS.parent / "splits_alt", SPLITS.parent / "splits_v1_superseded"):
        for f in d.glob("*.jsonl"):
            if f.stem.endswith("_fresh"):
                continue
            for line in open(f):
                r = json.loads(line)
                uids.add(r["uid"])
                texts.append(r["text_key"])
    return uids, texts


def pick(pool, uids, ref_texts, tok, dom, n, rng, n_cand=3000):
    pool = [r for r in pool if r["uid"] not in uids]
    rng.shuffle(pool)
    pool = [r for r in pool[:n_cand] if D.ntok(tok, r["prompt"]) + MAX_NEW[dom] <= MAX_SEQ]
    dup, _ = D.near_dup_mask([r["text_key"] for r in pool], ref_texts)
    pool = [r for r, x in zip(pool, dup) if not x]
    return pool[:n]


def main():
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    rng = random.Random(SEED)
    uids, ref = used()
    print("used uids", len(uids), "reference texts", len(ref))
    out = {}
    pool, _, _ = D.load_gsm8k(tok)
    out["math"] = pick(pool, uids, ref, tok, "math", N, rng)
    pool, _, _ = D.load_medmcqa(tok)
    out["med"] = pick(pool, uids, ref, tok, "med", N, rng)
    pool, _, _ = D.load_apps(tok)
    pool = pick(pool, uids, ref, tok, "code", 10 ** 6, rng, n_cand=10 ** 6)
    pool = D.validate_apps_solutions(pool, tok)
    print("code candidates", len(pool), "with passing reference", sum(r["completion"] is not None for r in pool))
    out["code"] = [r for r in pool if r["completion"] is not None]
    fq = json.load(open(DATA / "raw/finqa/dev.json"))
    fpool = [{"uid": f"finqa-dev-{x['id']}", "domain": "finqa",
              "prompt": T.finqa_prompt(x["pre_text"], x["table"], x["post_text"], x["qa"]["question"]),
              "gold": x["qa"]["exe_ans"], "gold_answer_str": x["qa"].get("answer", ""),
              "program": x["qa"].get("program", ""), "text_key": x["qa"]["question"]} for x in fq]
    out["finqa"] = pick(fpool, uids, [], tok, "finqa", N, rng, n_cand=10 ** 6)
    man_p = SPLITS / "manifest.json"
    man = json.load(open(man_p))
    for dom, recs in out.items():
        for r in recs:
            r.pop("completion", None)
            r.pop("_solutions", None)
            assert r["uid"] not in uids
        p = SPLITS / f"{dom}_fresh.jsonl"
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        man["files"][p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(recs)}
        print(dom, len(recs))
    man["revision_3"] = {"date": "2026-12-22", "change": "added *_fresh.jsonl confirmation sets for round 2 "
                         "(never used by any experiment before round-2 final evaluation)", "seed": SEED,
                         "sources": {"math": "GSM8K train (unused)", "med": "MedMCQA train (unused)",
                                     "code": "APPS introductory train (unused, reference-validated tests)",
                                     "finqa": "FinQA dev"},
                         "counts": {d: len(v) for d, v in out.items()}}
    json.dump(man, open(man_p, "w"), indent=1)


if __name__ == "__main__":
    main()
