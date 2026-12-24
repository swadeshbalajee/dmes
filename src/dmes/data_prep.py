"""Phase 1: build deterministic, validated, de-duplicated splits + manifests.

Per trained domain (from the OFFICIAL TRAIN pool): expert_train 1500 / router_train 500 / dev 200.
Test: GSM8K test, APPS introductory test, MedMCQA validation (locked test), FinQA test (held-out).
Pilot: fixed 500-example subset (seeded permutation) of each eligible test set.

Run: python -m dmes.data_prep
"""
import hashlib
import zlib
import json
import random
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from transformers import AutoTokenizer

from . import templates as T
from .apps_exec import run_many
from .paths import MAX_NEW, MAX_SEQ, SMALL, SPLITS, DATA, snapshot

sys.set_int_max_str_digits(0)
N_EXPERT, N_ROUTER, N_DEV, N_PILOT = 1500, 500, 200, 500
SEED = 20261219
JACCARD_THR = 0.7


def norm_text(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def shingles(s, k=3):
    w = norm_text(s).split()
    if len(w) < k:
        return {" ".join(w)}
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def shingle_matrix(texts, nbits=22):
    rows, cols = [], []
    for i, t in enumerate(texts):
        for h in {zlib.crc32(x.encode()) % (1 << nbits) for x in shingles(t)}:
            rows.append(i)
            cols.append(h)
    m = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(texts), 1 << nbits))
    return m


def near_dup_mask(cand_texts, ref_texts):
    """For each candidate (in order): duplicate of any ref text, or of an EARLIER kept candidate?"""
    C = shingle_matrix(cand_texts)
    R = shingle_matrix(ref_texts) if ref_texts else None
    csz = np.asarray(C.sum(1)).ravel()
    dup = np.zeros(len(cand_texts), bool)
    reason = [""] * len(cand_texts)
    if R is not None:
        rsz = np.asarray(R.sum(1)).ravel()
        inter = (C @ R.T).tocoo()
        for i, j, v in zip(inter.row, inter.col, inter.data):
            if v / (csz[i] + rsz[j] - v) >= JACCARD_THR:
                dup[i] = True
                reason[i] = "near_dup_test"
    inter = (C @ C.T).tocoo()
    pairs = {}
    for i, j, v in zip(inter.row, inter.col, inter.data):
        if j < i and v / (csz[i] + csz[j] - v) >= JACCARD_THR:
            pairs.setdefault(i, []).append(j)
    for i in range(len(cand_texts)):          # greedy: keep first occurrence
        if not dup[i] and any(not dup[j] for j in pairs.get(i, [])):
            dup[i] = True
            reason[i] = "near_dup_train"
    return dup, reason


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ----------------------------------------------------------------------------------------------
def load_gsm8k(tok):
    d = snapshot("openai/gsm8k", "datasets") / "main"
    tr = pd.read_parquet(d / "train-00000-of-00001.parquet")
    te = pd.read_parquet(d / "test-00000-of-00001.parquet")
    pool, stats = [], Counter()
    for i, r in tr.iterrows():
        body, final = T.clean_gsm8k_solution(r["answer"])
        if not re.fullmatch(r"-?\d+(\.\d+)?", final):
            stats["bad_answer_format"] += 1
            continue
        rec = {"uid": f"gsm8k-train-{i}", "domain": "math", "prompt": T.math_prompt(r["question"]),
               "completion": T.math_completion(body, final), "gold": final, "text_key": r["question"]}
        pool.append(rec)
    test = [{"uid": f"gsm8k-test-{i}", "domain": "math", "prompt": T.math_prompt(r["question"]),
             "gold": T.clean_gsm8k_solution(r["answer"])[1], "text_key": r["question"]} for i, r in te.iterrows()]
    return pool, test, stats


def load_apps(tok):
    d = snapshot("codeparrot/apps", "datasets")
    pool, test, stats = [], [], Counter()
    for split in ("train", "test"):
        for line in open(d / f"{split}.jsonl"):
            r = json.loads(line)
            if r["difficulty"] != "introductory":
                continue
            io = json.loads(r["input_output"]) if r["input_output"] else None
            if not io or not io.get("inputs"):
                stats[f"{split}_no_tests"] += 1
                continue
            call = bool(io.get("fn_name"))
            rec = {"uid": f"apps-{split}-{r['id']}", "domain": "code",
                   "prompt": T.code_prompt(r["question"], r["starter_code"], call),
                   "io": io, "call_based": call, "text_key": r["question"], "url": r["url"]}
            if split == "train":
                sols = json.loads(r["solutions"]) if r["solutions"] else []
                rec["_solutions"] = sols[:4]
                pool.append(rec)
            else:
                test.append(rec)
    return pool, test, stats


def validate_apps_solutions(pool, tok, workers=12):
    """Select, per problem, the first reference solution that passes ALL official train test cases and whose
    completion fits the code generation budget. Problems without one are ineligible."""
    chosen = [None] * len(pool)
    for k in range(4):
        idx = [i for i, r in enumerate(pool) if chosen[i] is None and len(r["_solutions"]) > k
               and ntok(tok, T.code_completion(r["_solutions"][k])) + 1 <= MAX_NEW["code"]]
        if not idx:
            break
        print(f"  validating solution #{k} for {len(idx)} problems", flush=True)
        res = run_many([pool[i]["_solutions"][k] for i in idx], [pool[i]["io"] for i in idx], workers=workers)
        for i, rs in zip(idx, res):
            if rs["passed"]:
                chosen[i] = pool[i]["_solutions"][k]
    for r, c in zip(pool, chosen):
        r["completion"] = T.code_completion(c) if c is not None else None
        del r["_solutions"]
    return pool


def load_medmcqa(tok):
    d = snapshot("openlifescienceai/medmcqa", "datasets") / "data"
    tr = pd.read_parquet(d / "train-00000-of-00001.parquet")
    va = pd.read_parquet(d / "validation-00000-of-00001.parquet")
    pool, stats = [], Counter()
    for _, r in tr.iterrows():
        opts = [r.opa, r.opb, r.opc, r.opd]
        if r.cop not in (0, 1, 2, 3) or any(not str(o).strip() for o in opts):
            stats["bad_options"] += 1
            continue
        if not isinstance(r.exp, str) or len(r.exp.strip()) < 5:
            stats["no_explanation"] += 1
            continue
        pool.append({"uid": f"medmcqa-train-{r['id']}", "domain": "med", "prompt": T.med_prompt(r.question, opts),
                     "completion": T.med_completion(r.exp, int(r.cop)), "gold": "ABCD"[int(r.cop)],
                     "text_key": r.question + " " + " ".join(map(str, opts))})
    test = [{"uid": f"medmcqa-val-{r['id']}", "domain": "med", "prompt": T.med_prompt(r.question, [r.opa, r.opb, r.opc, r.opd]),
             "gold": "ABCD"[int(r.cop)], "text_key": r.question + " " + " ".join(map(str, [r.opa, r.opb, r.opc, r.opd]))}
            for _, r in va.iterrows()]
    return pool, test, stats


def load_finqa():
    d = json.load(open(DATA / "raw/finqa/test.json"))
    out = []
    for x in d:
        q = x["qa"]
        out.append({"uid": f"finqa-test-{x['id']}", "domain": "finqa",
                    "prompt": T.finqa_prompt(x["pre_text"], x["table"], x["post_text"], q["question"]),
                    "gold": q["exe_ans"], "gold_answer_str": q.get("answer", ""), "program": q.get("program", ""),
                    "text_key": q["question"]})
    return out


# ----------------------------------------------------------------------------------------------
def main():
    SPLITS.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    rng = random.Random(SEED)
    manifest = {"seed": SEED, "jaccard_threshold": JACCARD_THR, "max_seq": MAX_SEQ, "max_new": MAX_NEW,
                "tokenizer": SMALL, "domains": {}}
    loaders = {"math": load_gsm8k, "code": load_apps, "med": load_medmcqa}
    all_test_texts = []
    tests = {}
    for dom, fn in loaders.items():
        pool, test, stats = fn(tok)
        tests[dom] = test
        all_test_texts += [t["text_key"] for t in test]
        manifest["domains"][dom] = {"raw_pool": len(pool), "raw_test": len(test), "load_filters": dict(stats)}
    finqa = load_finqa()

    for dom, fn in loaders.items():
        pool, _, _ = fn(tok)
        st = Counter()
        rng.shuffle(pool)
        if dom == "med":                       # 180k pool: only screen a seeded candidate prefix
            pool = pool[:8000]
        # context-budget filter (filter, never truncate answers)
        keep = []
        for r in pool:
            if dom == "code":
                keep.append(r)
                continue
            lp, lc = ntok(tok, r["prompt"]), ntok(tok, r["completion"]) + 1
            if lc > MAX_NEW[dom]:
                st["completion_over_gen_budget"] += 1
            elif lp + lc > MAX_SEQ:
                st["over_context"] += 1
            else:
                keep.append(r)
        pool = keep
        if dom == "code":
            n0 = len(pool)
            pool = [r for r in pool if ntok(tok, r["prompt"]) + MAX_NEW["code"] <= MAX_SEQ]
            st["over_context"] = n0 - len(pool)
            pool = validate_apps_solutions(pool, tok)
            st["no_valid_reference_solution"] = sum(r["completion"] is None for r in pool)
            pool = [r for r in pool if r["completion"] is not None]
        dup, reason = near_dup_mask([r["text_key"] for r in pool], all_test_texts)
        st.update(x for x in reason if x)
        pool = [r for r, d in zip(pool, dup) if not d]
        need = N_EXPERT + N_ROUTER + N_DEV
        manifest["domains"][dom]["eligible_pool_after_filters"] = len(pool)
        manifest["domains"][dom]["filter_counts"] = dict(st)
        if len(pool) < need:
            raise SystemExit(f"{dom}: only {len(pool)} eligible (< {need}); adjust counts and document")
        parts = {"expert_train": pool[:N_EXPERT], "router_train": pool[N_EXPERT:N_EXPERT + N_ROUTER],
                 "dev": pool[N_EXPERT + N_ROUTER:need]}
        for name, recs in parts.items():
            write(f"{dom}_{name}", recs, manifest)

    # test sets (official; filter only on context budget / missing tests; never on content)
    for dom in list(loaders) + ["finqa"]:
        test = finqa if dom == "finqa" else tests[dom]
        elig, inel = [], Counter()
        for r in test:
            if ntok(tok, r["prompt"]) + MAX_NEW[dom] > MAX_SEQ:
                inel["prompt_over_context"] += 1
            else:
                elig.append(r)
        manifest["domains"].setdefault(dom, {})["test_total"] = len(test)
        manifest["domains"][dom]["test_eligible"] = len(elig)
        manifest["domains"][dom]["test_ineligible"] = dict(inel)
        write(f"{dom}_test", elig, manifest)
        perm = list(range(len(elig)))
        random.Random(SEED + 1).shuffle(perm)
        write(f"{dom}_pilot", [elig[i] for i in sorted(perm[:N_PILOT])], manifest)

    # disjointness check across every split pair (uids and normalised text)
    files = sorted(SPLITS.glob("*.jsonl"))
    seen = {}
    for f in files:
        if f.stem.endswith("_pilot"):
            continue
        for line in open(f):
            r = json.loads(line)
            assert r["uid"] not in seen, (r["uid"], f.stem, seen.get(r["uid"]))
            seen[r["uid"]] = f.stem
    manifest["files"] = {f.name: {"sha256": sha(f), "n": sum(1 for _ in open(f))} for f in files}
    json.dump(manifest, open(SPLITS / "manifest.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in manifest["domains"].items()}, indent=1))


def write(name, recs, manifest):
    p = SPLITS / f"{name}.jsonl"
    with open(p, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {p.name}: {len(recs)}", flush=True)


if __name__ == "__main__":
    main()
