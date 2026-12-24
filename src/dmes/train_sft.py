"""LoRA SFT (PEFT) for domain experts (B1-B3 / E1-E3) and multitask baselines (B4: 1.5B, B6: 7B).

python -m dmes.train_sft --model Qwen/Qwen2.5-1.5B --splits math_expert_train --out runs/experts/math_s42 --seed 42
python -m dmes.train_sft --model Qwen/Qwen2.5-1.5B --splits math_expert_train,code_expert_train,med_expert_train,\
math_router_train,code_router_train,med_router_train --out runs/multitask/1p5b_s42 --seed 42
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import (CsvLog, balanced_effective_batches, collate_right, domain_token_weights, init_wandb,
                     linear_warmup_decay, lm_loss_from_hidden, load_split, set_seed, tokenize_example)
from .paths import snapshot

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eff_bs", type=int, default=16)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--ckpt_every", type=int, default=50)
    ap.add_argument("--wandb_project", default="dmes")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("already done")
        return
    set_seed(a.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(snapshot(a.model))
    model = AutoModelForCausalLM.from_pretrained(snapshot(a.model), dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():   # LoRA params in fp32 for stable optimisation
        if p.requires_grad:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    recs = [r for s in a.splits.split(",") for r in load_split(s)]
    exs = [tokenize_example(tok, r) for r in recs]
    batches = balanced_effective_batches(exs, a.eff_bs, a.seed, a.epochs)
    total = len(batches)
    warm = max(1, int(round(a.warmup * total)))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: linear_warmup_decay(s, total, warm))
    step, elapsed = 0, 0.0
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["lora"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, elapsed = st["step"], st["elapsed"]
        torch.set_rng_state(st["rng"])
        print(f"resumed at step {step}")
    meta = dict(vars(a), n_examples=len(exs), steps=total, trainable_params=n_train)
    json.dump(meta, open(out / "config.json", "w"), indent=1)
    wb = init_wandb(a.wandb_project, f"sft-{out.parent.name}-{out.name}", meta, out)
    log = CsvLog(out / "train_log.jsonl")
    model.train()
    base = model.base_model.model           # Qwen2ForCausalLM
    torch.cuda.reset_peak_memory_stats()
    while step < total:
        t0 = time.time()
        eb = batches[step]
        w = domain_token_weights(eb)
        opt.zero_grad(set_to_none=True)
        ebs = sorted(eb, key=lambda e: len(e["input_ids"]))
        dstats = {}
        for j in range(0, len(ebs), a.micro_bs):
            b = collate_right(ebs[j:j + a.micro_bs], tok.pad_token_id or tok.eos_token_id, dev)
            h = base.model(input_ids=b["input_ids"], attention_mask=b["valid"].long(),
                           position_ids=b["pos"]).last_hidden_state
            loss, stats = lm_loss_from_hidden(h, base.lm_head, b, w)
            loss.backward()
            for d, (s, n) in stats.items():
                ds, dn = dstats.get(d, (0, 0))
                dstats[d] = (ds + s, dn + n)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        elapsed += time.time() - t0
        rec = {"step": step, "lr": sched.get_last_lr()[0], "grad_norm": float(gn),
               "loss": sum(s for s, n in dstats.values()) / max(1, sum(n for s, n in dstats.values())),
               **{f"nll_{d}": s / max(n, 1) for d, (s, n) in dstats.items()}}
        log.log(**rec)
        if wb:
            wb.log(rec, step=step)
        if step % 10 == 0:
            print(json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 or step == total:
            lora = {k: v for k, v in model.state_dict().items() if "lora_" in k}
            torch.save({"lora": lora, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "elapsed": elapsed, "rng": torch.get_rng_state()}, ck)
    model.save_pretrained(out / "adapter")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    json.dump({"train_seconds": elapsed, "gpu_hours": elapsed / 3600, "peak_mem_gb": peak, "steps": total,
               "trainable_params": n_train}, open(out / "train_summary.json", "w"), indent=1)
    (out / "DONE").touch()
    if ck.exists():
        ck.unlink()
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
