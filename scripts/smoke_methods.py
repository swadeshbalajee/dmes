"""Smoke test: every method builds, trains one micro-batch (finite nonzero grads) and decodes (cached == uncached)."""
import sys, torch
from transformers import AutoTokenizer
from dmes.common import collate_right, load_split, tokenize_example
from dmes.engine import load_stack
from dmes.generate import generate_batch
from dmes.paths import SMALL, snapshot
from dmes.registry import build
tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
stack = load_stack(SMALL)
recs = [load_split(f"{d}_router_train")[0] for d in ("math", "code", "med")]
b = collate_right([tokenize_example(tok, r) for r in recs], tok.eos_token_id, "cuda")
tags = sys.argv[1].split(",")
for t in tags:
    m, _ = build(t, stack=stack, load_ckpt=False)
    stack.grad_ckpt = True
    m.train()
    ps = m.trainable_parameters()
    if ps:
        loss, st = m.loss(b, {"math": 1e-2, "code": 1e-2, "med": 1e-2})
        loss.backward()
        g = [p.grad for p in ps if p.grad is not None]
        print(t, "params", sum(p.numel() for p in ps), "loss", float(loss), "grads", len(g), "/", len(ps),
              "finite", all(torch.isfinite(x).all() for x in g), "nonzero", sum(bool(x.abs().sum() > 0) for x in g))
        for p in ps: p.grad = None
    m.eval()
    gr = [{"prompt": r["prompt"], "domain": "math", "uid": r["uid"]} for r in recs[:2]]
    a, _ = generate_batch(m, tok, gr, "math", 12, use_cache=True)
    c, _ = generate_batch(m, tok, gr, "math", 12, use_cache=False)
    print(t, "cache==full:", [x["gen_ids"] == y["gen_ids"] for x, y in zip(a, c)], repr(a[0]["text"][:60]))
    del m
    torch.cuda.empty_cache()
