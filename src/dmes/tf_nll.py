"""Teacher-forced validation NLL (response tokens, per domain) for any method on dev data.

python -m dmes.tf_nll --tags B0_base,B1_math,B2_code,B3_med [--seed 42]
Writes runs/tf_nll/<tag>_s<seed>.json. NOT an accuracy: reported separately from greedy results.
"""
import argparse
import json

import torch
from transformers import AutoTokenizer

from .common import collate_right, load_split, tokenize_example
from .engine import load_stack
from .paths import RUNS, SMALL, snapshot
from .registry import build, model_of, spec

DOMS = ("math", "code", "med")


@torch.no_grad()
def nll(m, tok, exs, bs=4):
    tot = {}
    for j in range(0, len(exs), bs):
        b = collate_right(exs[j:j + bs], tok.eos_token_id, m.stack.device)
        _, st = m.loss(b, {d: 1.0 for d in DOMS})
        for d, (s, n) in st.items():
            a, c = tot.get(d, (0.0, 0))
            tot[d] = (a + s, c + n)
    return {d: s / n for d, (s, n) in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    exs = [tokenize_example(tok, r) for d in DOMS for r in load_split(f"{d}_dev")]
    exs.sort(key=lambda e: len(e["input_ids"]))
    stacks = {}
    out_dir = RUNS / "tf_nll"
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in a.tags.split(","):
        o = out_dir / f"{t}_s{a.seed}.json"
        if o.exists():
            continue
        mn = model_of(spec(t))
        if mn not in stacks:
            stacks.clear()
            torch.cuda.empty_cache()
            stacks[mn] = load_stack(mn)
        m, _ = build(t, stack=stacks[mn], seed=a.seed)
        r = nll(m, tok, exs)
        r["macro"] = sum(r[d] for d in DOMS) / 3
        json.dump(r, open(o, "w"), indent=1)
        print(t, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
