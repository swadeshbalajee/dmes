"""Train a composition method (routers / fusion modules) on the mixed 1,500-example router-train set with
teacher-forced response-only next-token CE (domain-balanced), everything else frozen.

python -m dmes.train_method --tag DMES_mid_tok --seed 42
Defaults (spec): lr 1e-3 (method config may override, e.g. MIXIE 7e-5 per paper), 2 epochs, eff. batch 16,
AdamW, warmup 3%, linear decay, grad clip 1.0. Writes runs/train/<tag>_s<seed>/{method.pt,train_log.jsonl,...}
Teacher-forced dev NLL (per domain) is logged at step 0, every `--dev_every` steps, and at the end.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .common import (CsvLog, balanced_effective_batches, collate_right, domain_token_weights, init_wandb,
                     linear_warmup_decay, load_split, set_seed, tokenize_example)
from .paths import RUNS, SMALL, snapshot
from .registry import build, spec

DOMS = ("math", "code", "med")


@torch.no_grad()
def dev_nll(method, tok, dev_exs, micro_bs):
    method.eval()
    tot = {}
    for j in range(0, len(dev_exs), micro_bs):
        b = collate_right(dev_exs[j:j + micro_bs], tok.eos_token_id, method.stack.device)
        _, st = method.loss(b, {d: 1.0 for d in DOMS})
        for d, (s, n) in st.items():
            a, c = tot.get(d, (0.0, 0))
            tot[d] = (a + s, c + n)
    method.train()
    r = {f"dev_nll_{d}": s / max(1, n) for d, (s, n) in tot.items()}
    r["dev_nll_macro"] = sum(r[f"dev_nll_{d}"] for d in DOMS if f"dev_nll_{d}" in r) / 3
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eff_bs", type=int, default=16)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--dev_every", type=int, default=50)
    ap.add_argument("--dev_n", type=int, default=60, help="dev examples per domain for periodic NLL (all at end)")
    ap.add_argument("--ckpt_every", type=int, default=25)
    a = ap.parse_args()
    s = spec(a.tag)
    out = RUNS / "train" / f"{a.tag}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("already done")
        return
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    method, stack = build(a.tag, seed=a.seed, load_ckpt=False)
    stack.grad_ckpt = True
    method.train()
    params = method.trainable_parameters()
    n_train = sum(p.numel() for p in params)
    lr = s.get("lr", 1e-3)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=s.get("wd", 0.01))
    exs = [tokenize_example(tok, r) for d in DOMS for r in load_split(f"{d}_router_train")]
    batches = balanced_effective_batches(exs, a.eff_bs, a.seed, a.epochs)
    total = len(batches)
    warm = max(1, int(round(0.03 * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: linear_warmup_decay(st, total, warm))
    dev_all = [tokenize_example(tok, r) for d in DOMS for r in load_split(f"{d}_dev")]
    dev_small = [e for d in DOMS for e in [x for x in dev_all if x["domain"] == d][:a.dev_n]]
    step, elapsed = 0, 0.0
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location=stack.device, weights_only=False)
        method.load_trainable_state(st["method"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, elapsed = st["step"], st["elapsed"]
        torch.set_rng_state(st["rng"])
        print(f"resumed at {step}")
    meta = dict(vars(a), lr=lr, wd=s.get("wd", 0.01), spec=s, n_examples=len(exs), steps=total, trainable_params=n_train)
    json.dump(meta, open(out / "config.json", "w"), indent=1, default=str)
    wb = init_wandb("dmes", f"train-{out.name}", meta, out)
    log = CsvLog(out / "train_log.jsonl")
    if step == 0:
        r = dev_nll(method, tok, dev_small, a.micro_bs)
        log.log(step=0, **r)
        print(json.dumps({"step": 0, **r}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    while step < total:
        t0 = time.time()
        eb = batches[step]
        w = domain_token_weights(eb)
        opt.zero_grad(set_to_none=True)
        ebs = sorted(eb, key=lambda e: len(e["input_ids"]))
        dstats = {}
        for j in range(0, len(ebs), a.micro_bs):
            b = collate_right(ebs[j:j + a.micro_bs], tok.eos_token_id, stack.device)
            loss, stt = method.loss(b, w)
            loss.backward()
            for d, (x, n) in stt.items():
                p, q = dstats.get(d, (0, 0))
                dstats[d] = (p + x, q + n)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            raise RuntimeError(f"non-finite grad norm at step {step}")
        opt.step()
        sched.step()
        step += 1
        elapsed += time.time() - t0
        rec = {"step": step, "lr": sched.get_last_lr()[0], "grad_norm": float(gn),
               "loss": sum(x for x, n in dstats.values()) / max(1, sum(n for x, n in dstats.values())),
               **{f"nll_{d}": x / max(n, 1) for d, (x, n) in dstats.items()}}
        if step % a.dev_every == 0 and step < total:
            rec.update(dev_nll(method, tok, dev_small, a.micro_bs))
        log.log(**rec)
        if wb:
            wb.log(rec, step=step)
        if step % 10 == 0:
            print(json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 or step == total:
            torch.save({"method": method.trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "elapsed": elapsed, "rng": torch.get_rng_state()}, ck)
    torch.save(method.trainable_state(), out / "method.pt")
    final = dev_nll(method, tok, dev_all, a.micro_bs)
    log.log(step=step, final=True, **final)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    json.dump({"train_seconds": elapsed, "gpu_hours": elapsed / 3600, "peak_mem_gb": peak, "steps": total,
               "trainable_params": n_train, **final}, open(out / "train_summary.json", "w"), indent=1)
    (out / "DONE").touch()
    ck.unlink(missing_ok=True)
    if wb:
        wb.log(final)
        wb.finish()


if __name__ == "__main__":
    main()
