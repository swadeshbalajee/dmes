"""Router-weight analysis for the frozen method: weights by domain x layer and across generation positions,
from actual greedy generation on the first N pilot examples per benchmark.

python -m dmes.analyze_weights --tag OURS --seed 42 --n 100
Writes results/router_weights_by_layer.csv and results/router_weights_by_position.csv
"""
import argparse
import csv

import torch
from transformers import AutoTokenizer

from .common import load_split
from .generate import generate_batch
from .paths import MAX_NEW, RESULTS, SMALL, snapshot
from .registry import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="OURS")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--bs", type=int, default=25)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    m, stack = build(a.tag, seed=a.seed)
    names = (["none"] if not (m.no_gate or m.uniform) else []) + list(m.experts)
    rows_l, rows_p = [], []
    for dom in ("math", "code", "med", "finqa"):
        recs = load_split(f"{dom}_pilot")[:a.n]
        agg = {}      # (layer, phase) -> [sum_w, count]
        pos_agg = {}  # (layer, bin) -> [sum_w, count]
        for i in range(0, len(recs), a.bs):
            m.weight_log = []
            chunk = recs[i:i + a.bs]
            outs, _ = generate_batch(m, tok, chunk, dom, MAX_NEW[dom])
            P = max(len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) for r in chunk)
            ntok = torch.tensor([o["n_gen_tokens"] for o in outs], device="cuda")
            for step_i, (l, w, pos) in enumerate(m.weight_log):
                w = w.float()
                if w.shape[1] > 1:      # prefill: prompt tokens (exclude left padding)
                    valid = torch.zeros(w.shape[:2], dtype=torch.bool, device=w.device)
                    for r in range(w.shape[0]):
                        L = len(tok(chunk[r]["prompt"], add_special_tokens=False)["input_ids"])
                        valid[r, w.shape[1] - L:] = True
                    key = (l, "prompt")
                    s = (w * valid[..., None]).sum((0, 1))
                    c = valid.sum()
                    gen_t = None
                else:
                    t = (step_i // len(m.layers)) - 1          # decode step index (0-based)
                    live = ntok > t                           # rows still generating real tokens
                    key = (l, "generated")
                    s = (w[:, 0] * live[:, None]).sum(0)
                    c = live.sum()
                    gen_t = t
                a_ = agg.setdefault(key, [torch.zeros_like(s), 0])
                a_[0] += s
                a_[1] += int(c)
                if gen_t is not None and int(c) > 0:
                    b = min(gen_t // 32, 23)
                    pa = pos_agg.setdefault((l, b), [torch.zeros_like(s), 0])
                    pa[0] += s
                    pa[1] += int(c)
        for (l, ph), (s, c) in sorted(agg.items()):
            rows_l.append({"domain": dom, "layer": l, "phase": ph, "n_tokens": c,
                           **{f"w_{n}": float(x) / max(c, 1) for n, x in zip(names, s)}})
        for (l, b), (s, c) in sorted(pos_agg.items()):
            rows_p.append({"domain": dom, "layer": l, "gen_pos_bin_start": b * 32, "n_tokens": c,
                           **{f"w_{n}": float(x) / max(c, 1) for n, x in zip(names, s)}})
        print(dom, [r for r in rows_l if r["domain"] == dom], flush=True)
    m.weight_log = None
    RESULTS.mkdir(exist_ok=True)
    for fn, rows in (("router_weights_by_layer.csv", rows_l), ("router_weights_by_position.csv", rows_p)):
        with open(RESULTS / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
