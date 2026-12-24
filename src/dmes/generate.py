"""Greedy autoregressive generation shared by all methods + benchmark evaluation with per-example records."""
import json
import time
from pathlib import Path

import torch

from . import metrics
from .apps_exec import run_many
from .paths import MAX_NEW
from .templates import stop_hit

STOP_TAIL = 24


@torch.no_grad()
def generate_batch(method, tok, recs, domain, max_new, use_cache=True, device="cuda"):
    """Left-padded batched greedy decoding. Returns list of dicts (text, n_tokens, stop_reason)."""
    prompts = [tok(r["prompt"], add_special_tokens=False)["input_ids"] for r in recs]
    B, P = len(prompts), max(len(p) for p in prompts)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = tok.eos_token_id
    maxlen = P + max_new
    ids = torch.full((B, P), pad, dtype=torch.long, device=device)
    kv = torch.zeros((B, maxlen), dtype=torch.bool, device=device)
    for i, p in enumerate(prompts):
        ids[i, P - len(p):] = torch.tensor(p, device=device)
        kv[i, P - len(p):P] = True
    plen = torch.tensor([len(p) for p in prompts], device=device)
    pos = (kv[:, :P].long().cumsum(1) - 1).clamp(min=0)
    state = method.init_state(B, maxlen, recs, domain)
    state["use_cache"] = use_cache
    state["prompt_len"] = P
    t0 = time.time()
    lp = method.step(state, ids, pos, kv[:, :P], 0, maxlen, True)
    torch.cuda.synchronize()
    t_first = time.time() - t0
    gen = [[] for _ in range(B)]
    done = [False] * B
    reason = ["max_tokens"] * B
    full_ids = ids
    for t in range(max_new):
        nxt = lp.argmax(-1)
        for i in range(B):
            if done[i]:
                continue
            tid = int(nxt[i])
            if tid == eos:
                done[i], reason[i] = True, "eos"
                continue
            gen[i].append(tid)
            if stop_hit(domain, tok.decode(gen[i][-STOP_TAIL:])):   # all stop patterns fit in the tail
                done[i], reason[i] = True, "stop"
        if all(done) or t == max_new - 1:
            break
        nxt = torch.where(torch.tensor(done, device=device), torch.full_like(nxt, eos), nxt)
        kv[:, P + t] = True
        npos = (plen + t)[:, None]
        if use_cache:
            lp = method.step(state, nxt[:, None], npos, kv[:, :P + t + 1], P + t, maxlen, False)
        else:  # correctness-first path: recompute the full prefix every step
            full_ids = torch.cat([full_ids, nxt[:, None]], 1)
            fpos = (kv[:, :P + t + 1].long().cumsum(1) - 1).clamp(min=0)
            state = method.init_state(B, maxlen, recs, domain)
            state["use_cache"] = False
            state["prompt_len"] = P
            lp = method.step(state, full_ids, fpos, kv[:, :P + t + 1], 0, maxlen, True)
    torch.cuda.synchronize()
    total = time.time() - t0
    return [{"text": tok.decode(g), "n_gen_tokens": len(g), "stop_reason": reason[i], "gen_ids": g}
            for i, g in enumerate(gen)], {"t_first": t_first, "t_total": total}


def evaluate(method, tok, recs, domain, out_path, batch_size=32, log_every=5, apps_workers=12):
    """Generate for all recs (resumable via partial file), score, write per-example jsonl. Returns summary."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_suffix(".partial.jsonl")
    done = {}
    if part.exists():
        for l in open(part):
            r = json.loads(l)
            done[r["uid"]] = r
    todo = [r for r in recs if r["uid"] not in done]
    todo.sort(key=lambda r: len(r["prompt"]))
    max_new = MAX_NEW[domain]
    bs = batch_size
    t_start = time.time()
    with open(part, "a") as f:
        i = 0
        nb = 0
        while i < len(todo):
            chunk = todo[i:i + bs]
            try:
                outs, tm = generate_batch(method, tok, chunk, domain, max_new)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f"OOM -> batch {bs}", flush=True)
                continue
            for r, o in zip(chunk, outs):
                rec = {"uid": r["uid"], "domain": domain, "text": o["text"], "n_gen_tokens": o["n_gen_tokens"],
                       "stop_reason": o["stop_reason"]}
                f.write(json.dumps(rec) + "\n")
                done[r["uid"]] = rec
            f.flush()
            i += len(chunk)
            nb += 1
            if nb % log_every == 0:
                print(f"  [{domain}] {i}/{len(todo)} gen, {time.time() - t_start:.0f}s", flush=True)
    t_dec = time.time() - t_start
    # scoring (code executed in sandbox)
    rows = [done[r["uid"]] for r in recs]
    if domain == "code":
        codes = [metrics.extract_code(x["text"]) for x in rows]
        res = run_many(codes, [r["io"] for r in recs], workers=apps_workers)
    else:
        res = [None] * len(rows)
    n_ok = 0
    with open(out_path, "w") as f:
        for r, x, ar in zip(recs, rows, res):
            sc = metrics.score(domain, x["text"], r, ar)
            x.update(sc)
            x["truncated"] = x["stop_reason"] == "max_tokens"
            n_ok += x["correct"]
            f.write(json.dumps(x) + "\n")
    summ = {"n": len(rows), "accuracy": n_ok / max(1, len(rows)),
            "invalid_rate": sum(bool(x.get("invalid")) for x in rows) / max(1, len(rows)),
            "truncation_rate": sum(x["truncated"] for x in rows) / max(1, len(rows)),
            "no_marker_rate": sum(bool(x.get("no_marker")) for x in rows) / max(1, len(rows)),
            "gen_seconds": t_dec, "score_seconds": time.time() - t_start - t_dec}
    if domain == "code":
        from collections import Counter
        summ["exec_status"] = dict(Counter(x.get("exec_status") for x in rows))
    json.dump(summ, open(out_path.with_suffix(".summary.json"), "w"), indent=1)
    part.unlink(missing_ok=True)
    return summ
