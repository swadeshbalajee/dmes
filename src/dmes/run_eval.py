"""Evaluate a method on a split for one or more domains (resumable; writes per-example predictions).

python -m dmes.run_eval --tag B1_math --split dev --domains math,code,med [--seed 42] [--bs 32]
splits: dev | pilot | test.  FinQA: domain 'finqa' (pilot/test only).
Output: runs/eval/<tag>_s<seed>/<split>/<domain>.jsonl (+ .summary.json)
"""
import argparse
import json
import sys

import torch
from transformers import AutoTokenizer

from .common import load_split
from .generate import evaluate
from .paths import RUNS, SMALL, snapshot
from .registry import build

sys.set_int_max_str_digits(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--domains", default="math,code,med")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    m, stack = build(a.tag, seed=a.seed)
    if hasattr(m, "set_donor_pool"):
        if getattr(m, "shuffle", False):
            m.set_donor_pool(tok, {d: load_split(f"{d}_router_train") for d in ("math", "code", "med")}, seed=a.seed)
    out_dir = RUNS / "eval" / f"{a.tag}_s{a.seed}" / a.split
    for d in a.domains.split(","):
        out = out_dir / f"{d}.jsonl"
        if out.with_suffix(".summary.json").exists():
            print(f"{a.tag} {a.split} {d}: done already")
            continue
        recs = load_split(f"{d}_{a.split}")
        if a.limit:
            recs = recs[:a.limit]
        summ = evaluate(m, tok, recs, d, out, batch_size=a.bs)
        print(f"{a.tag} s{a.seed} {a.split} {d}: {json.dumps(summ)}", flush=True)


if __name__ == "__main__":
    main()
