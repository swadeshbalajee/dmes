"""Controlled inference-efficiency benchmark (spec section 10).

Fixed-length synthetic prompts (P tokens, sampled from real dev prompts and cut/tiled to length P),
forced generation of exactly N tokens (EOS/stop rules ignored), warm-up iterations, CUDA synchronisation.
Reports: TTFT/prefill latency, decode latency per token, generated tokens/s, total wall time, peak GPU memory,
KV-cache memory (bytes held by all KV caches incl. method-specific caches), stored/trainable parameters and an
analytic FLOPs/token estimate. NOTE: the GPUs are shared with other users' jobs, so absolute latencies are noisy;
we report the median of `reps` repetitions and the GPU utilisation of other processes is NOT controlled.

python -m dmes.bench --tag B0_base --bs 1,16 --prompt_len 512 --gen 128
"""
import argparse
import json
import statistics
import time

import torch
from transformers import AutoTokenizer

from .common import load_split
from .engine import KVCache
from .paths import RESULTS, RUNS, SMALL, snapshot
from .registry import build, spec


def cache_bytes(state):
    tot = 0

    def walk(x):
        nonlocal tot
        if isinstance(x, KVCache):
            for lc in x.layers.values():
                tot += lc.k.numel() * lc.k.element_size() + lc.v.numel() * lc.v.element_size()
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif torch.is_tensor(x) and x.dim() == 4:
            tot += x.numel() * x.element_size()
    walk(state)
    return tot


@torch.no_grad()
def run_once(m, ids, gen, domain):
    B, P = ids.shape
    maxlen = P + gen
    kv = torch.ones(B, maxlen, dtype=torch.bool, device=ids.device)
    pos = torch.arange(P, device=ids.device)[None].expand(B, -1)
    recs = [{"uid": f"b{i}", "domain": domain, "prompt": ""} for i in range(B)]
    state = m.init_state(B, maxlen, recs, domain)
    state["use_cache"] = True
    state["prompt_len"] = P
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lp = m.step(state, ids, pos, kv[:, :P], 0, maxlen, True)
    nxt = lp.argmax(-1)
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0
    t1 = time.perf_counter()
    for t in range(gen - 1):
        lp = m.step(state, nxt[:, None], torch.full((B, 1), P + t, device=ids.device), kv[:, :P + t + 1], P + t,
                    maxlen, False)
        nxt = lp.argmax(-1)
    torch.cuda.synchronize()
    dec = time.perf_counter() - t1
    return ttft, dec, cache_bytes(state)


def flops_per_token(tag, stack, m):
    """Analytic forward FLOPs per generated token (2 * MACs), counting every stream's layers that actually run."""
    s = spec(tag)
    cfg = stack.cfg
    d, L, ff = cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size
    kvd = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
    per_layer = 2 * (d * d * 2 + d * kvd * 2 + 3 * d * ff)
    lora = 2 * 16 * (d * 2 + d + kvd * 2 + d * 2 + (d + ff) * 3)          # rank-16 LoRA on 7 modules
    head = 2 * d * cfg.vocab_size
    k = s["kind"]
    if k in ("single", "oracle", "merge"):
        ad = s.get("adapter") or k in ("oracle",)
        r = 48 if k == "merge" else 16
        return L * (per_layer + (lora * r / 16 if (ad or k == "merge") else 0)) + head
    if k == "dmes":
        lay = s.get("args", {}).get("layers", [12, 13, 14])
        l0, lmax = min(lay), max(lay)
        src = (lmax + 1) * per_layer * 4 + (lmax + 1) * lora * 3            # ref + 3 experts to lmax
        rcv = (L - l0 - 1) * per_layer
        router = len(lay) * 2 * (4 * d * 128 + 128 * 4)
        return src + rcv + router + head
    if k in ("prob_mix", "mixie", "final_mix"):
        n = 3 if k == "prob_mix" else 4
        return n * L * per_layer + 3 * L * lora + (n if k != "final_mix" else 1) * head + \
            sum(p.numel() for p in m.parameters()) * 2
    if k == "calm":
        return 4 * L * per_layer + 3 * L * lora + head + sum(p.numel() for p in m.parameters()) * 2
    if k == "nmusk":
        return L * per_layer + L * 2 * 8 * (4 * d * 2) + head                 # soft tokens computed once/prompt
    if k == "prompt_router":
        return L * (per_layer + lora) + head
    if k == "ac":
        return L * per_layer + head
    if k in ("expertsteer", "finesteer"):
        return L * per_layer + head
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bs", default="1,16")
    ap.add_argument("--prompt_len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--domain", default="math")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    m, stack = build(a.tag, seed=a.seed)
    if getattr(m, "shuffle", False):
        m.set_donor_pool(tok, {d: load_split(f"{d}_router_train") for d in ("math", "code", "med")}, seed=a.seed)
    base_ids = []
    for r in load_split(f"{a.domain}_dev"):
        base_ids += tok(r["prompt"], add_special_tokens=False)["input_ids"]
    out = {"tag": a.tag, "seed": a.seed, "prompt_len": a.prompt_len, "gen_tokens": a.gen,
           "flops_per_token": flops_per_token(a.tag, stack, m),
           "stored_params_backbone": sum(p.numel() for p in stack.hf.parameters()),
           "adapter_params_loaded": sum(p.numel() for _, _, mod in stack.lora_modules() for p in mod.adapters.values()),
           "method_params": sum(p.numel() for p in m.parameters()),
           "trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad) or
           sum(p.numel() for p in m.parameters()), "runs": {}}
    for bs in [int(x) for x in a.bs.split(",")]:
        ids = torch.tensor([base_ids[i * 37: i * 37 + a.prompt_len] for i in range(bs)], device="cuda")
        run_once(m, ids, 8, a.domain)                       # warm-up
        run_once(m, ids, 8, a.domain)
        torch.cuda.reset_peak_memory_stats()
        res = [run_once(m, ids, a.gen, a.domain) for _ in range(a.reps)]
        ttft = statistics.median(r[0] for r in res)
        dec = statistics.median(r[1] for r in res)
        out["runs"][bs] = {"ttft_s": ttft, "decode_s_per_token": dec / (a.gen - 1), "total_s": ttft + dec,
                           "tokens_per_s": bs * a.gen / (ttft + dec), "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                           "kv_cache_gb": res[0][2] / 2 ** 30}
        print(a.tag, bs, json.dumps(out["runs"][bs]), flush=True)
    d = RUNS / "bench"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / f"{a.tag}_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
