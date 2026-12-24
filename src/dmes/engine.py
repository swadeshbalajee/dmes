"""Functional multi-stream Qwen2 engine shared by EVERY method (baselines and ours).

* Reuses the frozen HF Qwen2 weights; re-implements the decoder layer with SDPA so that we control
  (i) which rows (streams) run which layers, (ii) per-stream LoRA adapters, (iii) KV caches,
  (iv) interventions on the post-block residual stream.
* Multi-LoRA: every target nn.Linear is wrapped by `MultiLoRALinear`; the rows of a batch are split into
  contiguous segments, each with its own adapter (or none). Adapters are stored as (A, B, scale).
* Two kinds of passes:
    - source pass  : frozen streams (no grad); returns post-block hidden states at requested layers and
                     optionally final logits.
    - receiver pass: one stream (possibly carrying trainable modules/hooks), optionally starting at layer
                     `start` from a provided residual state (prefix sharing with the reference stream).
* Left padding for generation, right padding for teacher-forced training. Attention masks are explicit
  boolean masks (causal AND key-not-padding); padded query rows attend to themselves to avoid NaNs.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ------------------------------------------------------------------------------------------------
class _Ctx:
    segments: list | None = None      # list of (start_row, end_row, adapter_name|None)


CTX = _Ctx()


@contextmanager
def lora_segments(segs):
    old = CTX.segments
    CTX.segments = segs
    try:
        yield
    finally:
        CTX.segments = old


class MultiLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, name: str):
        super().__init__()
        self.base = base
        self.name = name                       # e.g. "layers.3.self_attn.q_proj"
        self.adapters = nn.ParameterDict()     # "<adapter>__A" / "<adapter>__B"
        self.scales: dict[str, float] = {}

    def add(self, adapter: str, A: torch.Tensor, B: torch.Tensor, scale: float, trainable=False):
        self.adapters[f"{adapter}__A"] = nn.Parameter(A, requires_grad=trainable)
        self.adapters[f"{adapter}__B"] = nn.Parameter(B, requires_grad=trainable)
        self.scales[adapter] = scale

    def remove(self, adapter: str):
        for k in ("A", "B"):
            if f"{adapter}__{k}" in self.adapters:
                del self.adapters[f"{adapter}__{k}"]
        self.scales.pop(adapter, None)

    def forward(self, x):
        y = self.base(x)
        segs = CTX.segments
        if not segs:
            return y
        outs, any_lora = [], False
        for s, e, ad in segs:
            if ad is None or ad not in self.scales:
                outs.append(y[s:e])
                continue
            any_lora = True
            A, B = self.adapters[f"{ad}__A"], self.adapters[f"{ad}__B"]
            outs.append(y[s:e] + (self.scales[ad] * F.linear(F.linear(x[s:e].to(A.dtype), A), B)).to(y.dtype))
        return torch.cat(outs, 0) if any_lora else y


# ------------------------------------------------------------------------------------------------
@dataclass
class LayerCache:
    k: torch.Tensor  # [rows, kvh, maxlen, hd]
    v: torch.Tensor


class KVCache:
    """Pre-allocated per-layer KV cache. `rows[l]` = number of rows that run layer l."""

    def __init__(self):
        self.layers: dict[int, LayerCache] = {}
        self.len = 0
        self.key_valid: torch.Tensor | None = None   # [rows_max, maxlen] bool

    def ensure(self, l, rows, kvh, maxlen, hd, dtype, device):
        if l not in self.layers:
            z = torch.zeros(rows, kvh, maxlen, hd, dtype=dtype, device=device)
            self.layers[l] = LayerCache(z, z.clone())
        return self.layers[l]


def gqa_attention(q, k, v, mask, kvh):
    """GQA without expanding K/V: fold the query-head groups into the query-length axis so that the
    memory-efficient SDPA kernel (which supports boolean masks) can be used.
    q [R, nh, T, hd]; k,v [R, kvh, K, hd]; mask [R, 1, T, K] bool. HF convention: head h uses kv head h // g."""
    R, nh, T, hd = q.shape
    g = nh // kvh
    qg = q.reshape(R, kvh, g * T, hd)
    mg = mask.unsqueeze(2).expand(R, 1, g, T, mask.shape[-1]).reshape(R, 1, g * T, mask.shape[-1])
    o = F.scaled_dot_product_attention(qg, k, v, attn_mask=mg)
    return o.reshape(R, nh, T, hd)


def rms(x, w, eps):
    dt = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dt)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


class Stack(nn.Module):
    """Wraps a frozen Qwen2ForCausalLM."""

    def __init__(self, hf_model):
        super().__init__()
        self.hf = hf_model
        for p in self.hf.parameters():
            p.requires_grad_(False)
        m = hf_model.model
        self.cfg = hf_model.config
        self.L = self.cfg.num_hidden_layers
        self.d = self.cfg.hidden_size
        self.nh = self.cfg.num_attention_heads
        self.kvh = self.cfg.num_key_value_heads
        self.hd = self.d // self.nh
        self.eps = self.cfg.rms_norm_eps
        self.layers = m.layers
        self.embed = m.embed_tokens
        self.norm = m.norm
        self.lm_head = hf_model.lm_head
        self.inv_freq = m.rotary_emb.inv_freq
        self.adapter_names: list[str] = []
        self.grad_ckpt = False
        # wrap linears
        for i, layer in enumerate(self.layers):
            for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                                  (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                for n in names:
                    lin = getattr(parent, n)
                    if not isinstance(lin, MultiLoRALinear):
                        setattr(parent, n, MultiLoRALinear(lin, f"layers.{i}.{parent.__class__.__name__}.{n}"))

    @property
    def device(self):
        return self.embed.weight.device

    @property
    def dtype(self):
        return self.embed.weight.dtype

    # ---- adapters ------------------------------------------------------------------------------
    def lora_modules(self):
        for i, layer in enumerate(self.layers):
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                yield i, n, getattr(layer.self_attn, n)
            for n in ("gate_proj", "up_proj", "down_proj"):
                yield i, n, getattr(layer.mlp, n)

    def load_peft_adapter(self, name: str, path, coef: float = 1.0):
        """Load a PEFT LoRA adapter directory (adapter_model.safetensors + adapter_config.json)."""
        import json
        from safetensors.torch import load_file
        cfg = json.load(open(f"{path}/adapter_config.json"))
        sd = load_file(f"{path}/adapter_model.safetensors")
        scale = cfg["lora_alpha"] / cfg["r"] * coef
        n_loaded = 0
        for i, n, mod in self.lora_modules():
            sub = "self_attn" if n in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            key = f"base_model.model.model.layers.{i}.{sub}.{n}"
            if f"{key}.lora_A.weight" not in sd:
                continue
            A = sd[f"{key}.lora_A.weight"].to(self.device, self.dtype)
            B = sd[f"{key}.lora_B.weight"].to(self.device, self.dtype)
            mod.add(name, A, B, scale)
            n_loaded += 1
        assert n_loaded > 0, f"no LoRA weights found in {path}"
        if name not in self.adapter_names:
            self.adapter_names.append(name)
        return n_loaded

    def add_concat_adapter(self, name: str, parts: list[tuple[str, float]]):
        """Exact weight-space merge: Delta W = sum_k c_k * s_k * B_k A_k, represented losslessly as a
        rank-sum(r_k) LoRA with A=[A_1;...;A_K], B=[c_1 s_1 B_1, ..., c_K s_K B_K], scale 1."""
        for _, _, mod in self.lora_modules():
            As, Bs = [], []
            for ad, c in parts:
                As.append(mod.adapters[f"{ad}__A"])
                Bs.append(mod.adapters[f"{ad}__B"] * (c * mod.scales[ad]))
            mod.add(name, torch.cat(As, 0).detach().clone(), torch.cat(Bs, 1).detach().clone(), 1.0)
        if name not in self.adapter_names:
            self.adapter_names.append(name)

    def add_trainable_adapter(self, name, r, alpha, targets=TARGETS, seed=0):
        g = torch.Generator().manual_seed(seed)
        params = []
        for i, n, mod in self.lora_modules():
            if n not in targets:
                continue
            fin, fout = mod.base.in_features, mod.base.out_features
            A = torch.empty(r, fin)
            nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
            mod.add(name, A.to(self.device, torch.float32), torch.zeros(fout, r, device=self.device), alpha / r,
                    trainable=True)
            params += [mod.adapters[f"{name}__A"], mod.adapters[f"{name}__B"]]
        self.adapter_names.append(name)
        return params

    def remove_adapter(self, name):
        for _, _, mod in self.lora_modules():
            mod.remove(name)
        if name in self.adapter_names:
            self.adapter_names.remove(name)

    # ---- rotary ----------------------------------------------------------------------------------
    def rope(self, pos):  # pos [rows, T] -> cos,sin [rows, 1, T, hd]
        f = pos[..., None].float() * self.inv_freq.to(pos.device).float()
        emb = torch.cat((f, f), -1)
        return emb.cos().to(self.dtype)[:, None], emb.sin().to(self.dtype)[:, None]

    # ---- one decoder layer -------------------------------------------------------------------------
    def layer_fwd(self, l, h, cos, sin, mask, cache: KVCache | None, write_at: int | None):
        """h [R,T,d]; mask [R,1,T,K] bool; if cache given, keys/values are written at [write_at:write_at+T]
        and attention runs over cache[:, :, :write_at+T]."""
        layer = self.layers[l]
        R, T, _ = h.shape
        x = rms(h, layer.input_layernorm.weight, self.eps)
        at = layer.self_attn
        q = at.q_proj(x).view(R, T, self.nh, self.hd).transpose(1, 2)
        k = at.k_proj(x).view(R, T, self.kvh, self.hd).transpose(1, 2)
        v = at.v_proj(x).view(R, T, self.kvh, self.hd).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if cache is not None:
            lc = cache.layers[l]
            lc.k[:R, :, write_at:write_at + T] = k
            lc.v[:R, :, write_at:write_at + T] = v
            k = lc.k[:R, :, :write_at + T]
            v = lc.v[:R, :, :write_at + T]
        o = gqa_attention(q, k, v, mask, self.kvh)
        o = o.transpose(1, 2).reshape(R, T, self.d)
        h = h + at.o_proj(o)
        x = rms(h, layer.post_attention_layernorm.weight, self.eps)
        mlp = layer.mlp
        return h + mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))

    def logits(self, h):
        return self.lm_head(rms(h, self.norm.weight, self.eps))

    def final_norm(self, h):
        return rms(h, self.norm.weight, self.eps)


# ------------------------------------------------------------------------------------------------
def build_mask(key_valid: torch.Tensor, q_start: int, T: int):
    """key_valid [R, K] bool (K = q_start + T). Query i (absolute q_start+i) may attend key j iff j <= q_start+i
    and key_valid[j]; query rows that are padding attend to themselves."""
    R, K = key_valid.shape
    qi = torch.arange(q_start, q_start + T, device=key_valid.device)
    kj = torch.arange(K, device=key_valid.device)
    causal = kj[None, :] <= qi[:, None]                       # [T, K]
    m = causal[None] & key_valid[:, None, :]                  # [R, T, K]
    diag = (kj[None, :] == qi[:, None])[None].expand(R, T, K)
    qvalid = key_valid[:, q_start:q_start + T]                # [R, T]
    m = torch.where(qvalid[..., None], m, diag)
    return m[:, None]


@dataclass
class Stream:
    name: str
    adapter: str | None
    depth: int            # number of layers to run (layers 0..depth-1)


def run_source_pass(stack: Stack, streams: list[Stream], input_ids=None, embeds=None, pos=None, key_valid=None,
                    keep_layers=(), want_final=False, cache: KVCache | None = None, write_at=0, maxlen=None):
    """Run several frozen streams over the same tokens. Streams must be sorted by decreasing depth.
    Returns dict: (stream_name, layer) -> hidden [B,T,d] for layers in keep_layers (post-block residual),
    and (stream_name, 'final') -> last post-block residual if want_final and depth == L.
    key_valid: [B, K] for the full key range (cache) or [B,T] without cache.
    """
    assert all(streams[i].depth >= streams[i + 1].depth for i in range(len(streams) - 1))
    B = (input_ids if input_ids is not None else embeds).shape[0]
    S = len(streams)
    x = stack.embed(input_ids) if embeds is None else embeds
    T = x.shape[1]
    h = x.repeat(S, 1, 1)
    cos, sin = stack.rope(pos.repeat(S, 1))
    q_start = write_at if cache is not None else 0
    mask_full = build_mask(key_valid, q_start, T)           # [B,1,T,K]
    out = {}
    keep = set(keep_layers)
    maxd = streams[0].depth
    for l in range(maxd):
        n_act = sum(1 for s in streams if s.depth > l)
        R = n_act * B
        if h.shape[0] != R:
            h = h[:R]
        segs = [(i * B, (i + 1) * B, streams[i].adapter) for i in range(n_act)]
        if cache is not None:
            cache.ensure(l, R, stack.kvh, maxlen, stack.hd, stack.dtype, stack.device)
        with lora_segments(segs):
            h = stack.layer_fwd(l, h, cos[:R], sin[:R], mask_full.repeat(n_act, 1, 1, 1), cache, write_at)
        if l in keep:
            for i in range(n_act):
                out[(streams[i].name, l)] = h[i * B:(i + 1) * B]
        if want_final and l == stack.L - 1:
            for i in range(n_act):
                out[(streams[i].name, "final")] = h[i * B:(i + 1) * B]
    return out


def run_receiver(stack: Stack, adapter: str | None, h0=None, start=0, input_ids=None, embeds=None, pos=None,
                 key_valid=None, hook=None, cache: KVCache | None = None, write_at=0, maxlen=None, end=None):
    """Run one stream from layer `start` (using residual h0 = output of layer start-1, or embeddings when
    start == 0) through layer end-1 (default: all). `hook(l, h) -> h` is applied after each layer's block
    output. Returns final post-block residual (not normed)."""
    end = stack.L if end is None else end
    if start == 0:
        h = stack.embed(input_ids) if embeds is None else embeds
    else:
        h = h0
    B, T, _ = h.shape
    cos, sin = stack.rope(pos)
    q_start = write_at if cache is not None else 0
    mask = build_mask(key_valid, q_start, T)
    if isinstance(adapter, (list, tuple)):         # per-row adapters -> contiguous runs
        segs, s0 = [], 0
        for i in range(1, B + 1):
            if i == B or adapter[i] != adapter[s0]:
                segs.append((s0, i, adapter[s0]))
                s0 = i
    else:
        segs = [(0, B, adapter)]
    for l in range(start, end):
        if cache is not None:
            cache.ensure(l, B, stack.kvh, maxlen, stack.hd, stack.dtype, stack.device)
        if stack.grad_ckpt and torch.is_grad_enabled() and cache is None:
            def f(hh, l=l):
                with lora_segments(segs):
                    return stack.layer_fwd(l, hh, cos, sin, mask, None, None)
            h = checkpoint(f, h, use_reentrant=False)
        else:
            with lora_segments(segs):
                h = stack.layer_fwd(l, h, cos, sin, mask, cache, write_at)
        if hook is not None:
            h = hook(l, h)
    return h


def load_stack(model_name: str, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    from .paths import snapshot
    hf = AutoModelForCausalLM.from_pretrained(snapshot(model_name), dtype=dtype, attn_implementation="sdpa")
    hf.to(device).eval()
    return Stack(hf)
