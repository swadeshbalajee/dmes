"""Shared training utilities: data loading, tokenisation, domain-balanced batching, loss, checkpoints."""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .paths import MAX_SEQ, SPLITS


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_split(name):
    """name may be prefixed 'alt/' to read the alternative code-reference files (data/splits_alt)."""
    if name.startswith("alt/"):
        return [json.loads(l) for l in open(SPLITS.parent / "splits_alt" / f"{name[4:]}.jsonl")]
    return [json.loads(l) for l in open(SPLITS / f"{name}.jsonl")]


def tokenize_example(tok, rec, with_completion=True):
    p = tok(rec["prompt"], add_special_tokens=False)["input_ids"]
    if not with_completion:
        return {"input_ids": p, "labels_mask": [0] * len(p), "domain": rec["domain"], "uid": rec["uid"]}
    c = tok(rec["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = p + c
    assert len(ids) <= MAX_SEQ, (rec["uid"], len(ids))
    return {"input_ids": ids, "labels_mask": [0] * len(p) + [1] * len(c), "domain": rec["domain"],
            "uid": rec["uid"], "n_prompt": len(p)}


def collate_right(batch, pad_id, device):
    T = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    lm = torch.zeros((len(batch), T), dtype=torch.bool)
    valid = torch.zeros((len(batch), T), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lm[i, :n] = torch.tensor(b["labels_mask"], dtype=torch.bool)
        valid[i, :n] = True
    pos = (valid.cumsum(1) - 1).clamp(min=0)
    return {"input_ids": ids.to(device), "labels_mask": lm.to(device), "valid": valid.to(device),
            "pos": pos.to(device), "domains": [b["domain"] for b in batch]}


def balanced_effective_batches(examples, eff_bs, seed, epochs):
    """Stratified effective batches: domains are interleaved round-robin after per-domain shuffling, so every
    effective batch contains (near-)equal numbers of examples per domain."""
    by = {}
    for e in examples:
        by.setdefault(e["domain"], []).append(e)
    doms = sorted(by)
    out = []
    for ep in range(epochs):
        rng = random.Random(seed * 1000 + ep)
        lists = {d: rng.sample(by[d], len(by[d])) for d in doms}
        order = []
        i = 0
        while any(lists.values()):
            d = doms[i % len(doms)]
            if lists[d]:
                order.append(lists[d].pop())
            i += 1
        rng2 = random.Random(seed * 7 + ep)
        batches = [order[j:j + eff_bs] for j in range(0, len(order), eff_bs)]
        for b in batches:
            rng2.shuffle(b)
        out += batches
    return out


def domain_token_weights(eff_batch):
    """Per-domain token-mean averaged over domains: each response token of domain d gets weight
    1 / (n_domains_in_batch * n_response_tokens_of_d_in_effective_batch)."""
    cnt = {}
    for e in eff_batch:
        cnt[e["domain"]] = cnt.get(e["domain"], 0) + sum(e["labels_mask"])
    nd = len(cnt)
    return {d: 1.0 / (nd * c) for d, c in cnt.items()}


def lm_loss_from_hidden(final_normed_h, lm_head, batch, weights=None, chunk=2048):
    """Response-only next-token CE. final_normed_h [B,T,d] (after final norm). Position t predicts token t+1.
    Returns (weighted_loss_sum, per-domain (nll_sum, n_tokens))."""
    lm = batch["labels_mask"][:, 1:]
    tgt = batch["input_ids"][:, 1:][lm]
    h = final_normed_h[:, :-1][lm]
    w = None
    if weights is not None:
        dom_of_row = batch["domains"]
        wrow = torch.tensor([weights[d] for d in dom_of_row], device=h.device, dtype=torch.float32)
        w = wrow[:, None].expand_as(lm)[lm]
    losses = []
    for s in range(0, h.shape[0], chunk):
        logits = lm_head(h[s:s + chunk]).float()
        losses.append(F.cross_entropy(logits, tgt[s:s + chunk], reduction="none"))
    nll = torch.cat(losses) if losses else torch.zeros(0, device=h.device)
    row = torch.arange(lm.shape[0], device=h.device)[:, None].expand_as(lm)[lm]
    stats = {}
    for i, d in enumerate(batch["domains"]):
        m = row == i
        s, n = stats.get(d, (0.0, 0))
        stats[d] = (s + nll[m].sum().item(), n + int(m.sum()))
    total = (nll * w).sum() if w is not None else nll.sum()
    return total, stats


def linear_warmup_decay(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


class CsvLog:
    def __init__(self, path):
        self.path = Path(path)
        self.f = open(path, "a")

    def log(self, **kw):
        kw["time"] = time.time()
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()


def init_wandb(project, name, config, out_dir):
    try:
        import wandb
        os.environ.setdefault("WANDB_DIR", str(out_dir))
        run = wandb.init(project=project, name=name, config=config, dir=str(out_dir), resume="allow",
                         id=(name.replace("/", "_")[:120]), reinit="finish_previous")
        return run
    except Exception as e:  # logging failure must not kill training; it is recorded
        print(f"[wandb] disabled: {e!r}")
        return None


def gpu_hours(seconds):
    return seconds / 3600.0
