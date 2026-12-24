"""Composition baselines B9-B18. All reuse the SAME three frozen LoRA experts and the shared engine.

Faithfulness labels (see docs/BASELINE_IMPLEMENTATION.md):
  B9  MIXIE                 controlled adaptation (experts = our LoRA experts; base = frozen base model)
  B10 ExpertSteer           controlled adaptation (same-architecture expert => no AE; domain-routed vectors)
  B11 FineSteer (MoSE)      controlled adaptation (deltas = expert-vs-base on reference responses)
  B12 Activation Comm.      faithful mechanism (AC replace/mean, last token, no learned W), domain-routed sender
  B13 CALM                  controlled adaptation (multi-augmenting-model variant described but not evaluated by authors)
  B14 n-Musketeers-SFT      controlled adaptation (GRPO -> SFT)
  B15-B18                   experimental comparisons (not published algorithms)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import lm_loss_from_hidden
from ..engine import KVCache, Stream, build_mask, run_receiver, run_source_pass
from .base import Method, last_logprobs
from .dmes import EXPERTS, Router, rmsnorm

ORACLE_SENDER = {"math": "math", "code": "code", "med": "med", "finqa": "math"}   # FinQA: declared a priori


def _response_logprob_loss(logp_fn, hidden_list, batch, weights):
    """Generic response-only NLL where log-probs come from combining several streams' final hiddens.
    logp_fn(list_of_selected_hidden [N,d] ...) -> log-probs [N,V]."""
    lm = batch["labels_mask"][:, 1:]
    tgt = batch["input_ids"][:, 1:][lm]
    sel = [h[:, :-1][lm] for h in hidden_list]
    row = torch.arange(lm.shape[0], device=tgt.device)[:, None].expand_as(lm)[lm]
    wrow = torch.tensor([weights[d] for d in batch["domains"]], device=tgt.device)[row]
    nll = []
    for s in range(0, tgt.shape[0], 512):
        lp = logp_fn([x[s:s + 512] for x in sel], s)
        nll.append(-lp.gather(-1, tgt[s:s + 512, None])[:, 0])
    nll = torch.cat(nll)
    stats = {}
    for i, d in enumerate(batch["domains"]):
        m = row == i
        a, n = stats.get(d, (0.0, 0))
        stats[d] = (a + nll[m].sum().item(), n + int(m.sum()))
    return (nll * wrow).sum(), stats


# =====================================================================================================
class FullStreams(Method):
    """Helper for methods that run base and/or experts to full depth and combine at the output."""
    stream_names = ("base",) + EXPERTS

    def _streams(self):
        return [Stream(n, None if n == "base" else n, self.stack.L) for n in self.stream_names]

    def _final(self, ids, pos, kv, cache=None, write_at=0, maxlen=None):
        with torch.no_grad():
            out = run_source_pass(self.stack, self._streams(), input_ids=ids, pos=pos, key_valid=kv, want_final=True,
                                  cache=cache, write_at=write_at, maxlen=maxlen)
        return [out[(n, "final")] for n in self.stream_names]

    def init_state(self, B, maxlen, recs, domain):
        return {"cache": KVCache()}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        uc = state.get("use_cache", True)
        hs = self._final(ids, pos, kv, state["cache"] if uc else None, write_at if uc else 0, maxlen)
        return self.combine([h[:, -1] for h in hs])

    def loss(self, batch, weights):
        hs = self._final(batch["input_ids"], batch["pos"], batch["valid"])
        return _response_logprob_loss(lambda sel, s: self.combine(sel), hs, batch, weights)


class ProbMixture(FullStreams):
    """B15 (uniform) / B16 (learned token-level gate) arithmetic mixture of expert output probabilities."""
    stream_names = EXPERTS

    def __init__(self, stack, learned=False):
        super().__init__(stack)
        self.learned = learned
        if learned:
            self.gate = Router(stack.d, n_in=3, n_out=3)
            nn.init.zeros_(self.gate.fc2.bias)

    def combine(self, hs):
        lps = torch.stack([F.log_softmax(self.stack.logits(h).float(), -1) for h in hs], 1)   # [N,3,V]
        if self.learned:
            w = self.gate(torch.cat([rmsnorm(h) for h in hs], -1)).log_softmax(-1)          # [N,3]
        else:
            w = torch.full(lps.shape[:2], -math.log(3), device=lps.device)
        return torch.logsumexp(lps + w[..., None], 1)


class MIXIE(FullStreams):
    """B9: p(y_t) ∝ p_B^{w_b} * prod_i p_Ei^{w_i}; w = softmax(G(h_{t-1})), G = W2 σ(W1 h), h = base model's final
    hidden state of the previous token (the position whose output predicts y_t)."""
    stream_names = ("base",) + EXPERTS

    def __init__(self, stack):
        super().__init__(stack)
        d = stack.d
        self.G = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, 4))

    def combine(self, hs):
        lps = torch.stack([F.log_softmax(self.stack.logits(h).float(), -1) for h in hs], 1)   # [N,4,V]
        w = self.G(self.stack.final_norm(hs[0]).float()).softmax(-1)                        # base hidden
        return F.log_softmax((w[..., None] * lps).sum(1), -1)


class FinalHiddenMixture(FullStreams):
    """B18: token-level learned convex mixture of the FINAL post-block residual states of base + 3 experts,
    followed by the shared final norm + LM head (raw hidden-state fusion, no activation differences)."""
    stream_names = ("base",) + EXPERTS

    def __init__(self, stack):
        super().__init__(stack)
        self.gate = Router(stack.d, n_in=4, n_out=4)      # same router architecture as ours, gate = base

    def mix(self, hs):
        w = self.gate(torch.cat([rmsnorm(h) for h in hs], -1)).softmax(-1)
        return sum(w[..., i:i + 1] * hs[i].float() for i in range(4)).to(hs[0].dtype)

    def combine(self, hs):
        return last_logprobs(self.stack, self.mix(hs))

    def loss(self, batch, weights):
        hs = self._final(batch["input_ids"], batch["pos"], batch["valid"])
        return lm_loss_from_hidden(self.stack.final_norm(self.mix(hs)), self.stack.lm_head, batch, weights)


# =====================================================================================================
class PromptRouter(Method):
    """B17: learned prompt-level router. Input: RMS-normalised mean-pooled final base hidden states of the prompt.
    Training objective (no domain labels): maximise the sequence-level mixture likelihood
        log sum_k w_k(x) p_k(y|x)
    using precomputed per-expert response log-likelihoods. Inference: top-1 expert adapter for the whole output."""
    name = "prompt_router"

    def __init__(self, stack):
        super().__init__(stack)
        self.net = nn.Sequential(nn.Linear(stack.d, 128), nn.SiLU(), nn.Linear(128, 3))

    def features(self, ids, pos, kv):
        with torch.no_grad():
            h = run_receiver(self.stack, None, input_ids=ids, pos=pos, key_valid=kv)
            h = rmsnorm(self.stack.final_norm(h))
            m = kv.float()[..., None]
            return (h * m).sum(1) / m.sum(1)

    def init_state(self, B, maxlen, recs, domain):
        return {"cache": KVCache(), "adapter": None}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        uc = state.get("use_cache", True)
        if state["adapter"] is None:
            P = state["prompt_len"]
            f = self.features(ids[:, :P], pos[:, :P], kv[:, :P])
            k = self.net(f).argmax(-1).tolist()
            state["adapter"] = [EXPERTS[i] for i in k]
            state["choice"] = k
        h = run_receiver(self.stack, state["adapter"], input_ids=ids, pos=pos, key_valid=kv,
                         cache=state["cache"] if uc else None, write_at=write_at if uc else 0, maxlen=maxlen)
        if not uc:
            pass
        return last_logprobs(self.stack, h[:, -1])


# =====================================================================================================
class ActivationComm(Method):
    """B12 (Ramesh & Li 2025): graft the sender's layer-k last-prompt-token activation into the receiver's layer-j
    last-prompt-token activation (f = replace | mean | sum), then decode with the receiver only."""

    def __init__(self, stack, k=23, j=23, f="replace"):
        super().__init__(stack)
        self.k, self.j, self.f = k, j, f

    def init_state(self, B, maxlen, recs, domain):
        return {"cache": KVCache(), "sender": ORACLE_SENDER[domain]}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        uc = state.get("use_cache", True)
        hook = None                                   # decode steps: receiver runs unmodified
        if is_prefill:
            P = state["prompt_len"]
            with torch.no_grad():
                src = run_source_pass(self.stack, [Stream("s", state["sender"], self.k + 1)], input_ids=ids[:, :P],
                                      pos=pos[:, :P], key_valid=kv[:, :P], keep_layers=[self.k])
            a = src[("s", self.k)][:, -1]

            def hook(l, h):
                if l != self.j:
                    return h
                h = h.clone()
                b = h[:, P - 1]
                h[:, P - 1] = a if self.f == "replace" else (0.5 * (a + b) if self.f == "mean" else a + b)
                return h
        h = run_receiver(self.stack, None, input_ids=ids, pos=pos, key_valid=kv, hook=hook,
                         cache=state["cache"] if uc else None, write_at=write_at if uc else 0, maxlen=maxlen)
        return last_logprobs(self.stack, h[:, -1])


# =====================================================================================================
class ConstantSteer(Method):
    """B10 ExpertSteer inference: h_j <- h_j + eps * nu at every position (prompt and generated) for the selected
    (expert layer i -> target layer j) pairs of the domain-routed expert."""

    def __init__(self, stack, vectors, eps):
        """vectors: dict domain -> list of (target_layer j, unit vector nu [d])"""
        super().__init__(stack)
        self.vectors, self.eps = vectors, eps

    def init_state(self, B, maxlen, recs, domain):
        return {"cache": KVCache(), "vec": self.vectors[ORACLE_SENDER[domain]]}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        uc = state.get("use_cache", True)
        add = {}
        for j, v in state["vec"]:
            add[j] = add.get(j, 0) + self.eps * v.to(self.stack.device, torch.float32)

        def hook(l, h):
            return (h.float() + add[l]).to(h.dtype) if l in add else h
        h = run_receiver(self.stack, None, input_ids=ids, pos=pos, key_valid=kv, hook=hook,
                         cache=state["cache"] if uc else None, write_at=write_at if uc else 0, maxlen=maxlen)
        return last_logprobs(self.stack, h[:, -1])


class MoSE(nn.Module):
    """FineSteer mixture of steering experts (official code, preset 'MoSE')."""

    def __init__(self, prototypes, basis):
        super().__init__()
        d = prototypes.shape[1]
        self.register_buffer("C", prototypes.float())        # [K,d]
        self.register_buffer("U", basis.float())             # [d,n]
        self.query, self.key = nn.Linear(d, d), nn.Linear(d, d)
        self.beta = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, basis.shape[1]))
        self.d = d

    def forward(self, h):
        alpha = (self.query(h) @ self.key(self.C).T / math.sqrt(self.d)).softmax(-1)
        return alpha @ self.C + self.beta(h) @ self.U.T


class FineSteer(Method):
    """B11 inference: v = lambda * MoSE(h_q) with h_q = base layer-l output at the last prompt token; v is added to
    the layer-l output at every position (prompt + generated). Ungated (as in the official implementation)."""

    def __init__(self, stack, mose: MoSE, layer=12, strength=2.5, feat_mean=None, feat_std=None):
        super().__init__(stack)
        self.mose, self.layer, self.strength = mose, layer, strength
        self.register_buffer("fm", feat_mean)
        self.register_buffer("fs", feat_std)

    def init_state(self, B, maxlen, recs, domain):
        return {"cache": KVCache(), "v": None}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        uc = state.get("use_cache", True)
        if state["v"] is None:
            P = state["prompt_len"]
            with torch.no_grad():
                hq = run_receiver(self.stack, None, input_ids=ids[:, :P], pos=pos[:, :P], key_valid=kv[:, :P],
                                  end=self.layer + 1)[:, -1].float()
                state["v"] = self.strength * self.mose((hq - self.fm) / self.fs)

        def hook(l, h):
            return (h.float() + state["v"][:, None]).to(h.dtype) if l == self.layer else h
        h = run_receiver(self.stack, None, input_ids=ids, pos=pos, key_valid=kv, hook=hook,
                         cache=state["cache"] if uc else None, write_at=write_at if uc else 0, maxlen=maxlen)
        return last_logprobs(self.stack, h[:, -1])


# =====================================================================================================
class CrossAttn(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.proj = nn.Linear(d, d)                       # f_proj: D_A -> D_B
        self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)                     # composed model == anchor at init (our choice)
        self.nh, self.hd = nh, d // nh

    def kv(self, ha):
        a = self.proj(rmsnorm(ha))            # pre-norm (our stabilising choice; raw Qwen residuals have
                                              # massive outlier dimensions and diverged without it)
        B, T, d = a.shape
        return (self.k(a).view(B, T, self.nh, self.hd).transpose(1, 2).to(torch.bfloat16),
                self.v(a).view(B, T, self.nh, self.hd).transpose(1, 2).to(torch.bfloat16))

    def forward(self, hb, k, v, mask):
        B, T, d = hb.shape
        q = self.q(rmsnorm(hb)).view(B, T, self.nh, self.hd).transpose(1, 2).to(torch.bfloat16)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(o.transpose(1, 2).reshape(B, T, d).float())


class CALM(Method):
    """B13: anchor = frozen base; augmenting models = the 3 frozen experts. For every 4th layer l (3,7,...,27):
    H_B,l <- H_B,l + sum_e CrossAttn_{e,l}(Q = H_B,l ; K,V = f_proj(H_e,l)) (causal over positions)."""

    def __init__(self, stack, every=4):
        super().__init__(stack)
        self.cl = list(range(every - 1, stack.L, every))
        self.xattn = nn.ModuleDict({f"{e}_{l}": CrossAttn(stack.d, stack.nh) for e in EXPERTS for l in self.cl})

    def _run(self, ids, pos, kv, state=None, write_at=0, maxlen=None):
        uc = state is not None and state.get("use_cache", True)
        with torch.no_grad():
            src = run_source_pass(self.stack, [Stream(e, e, self.stack.L) for e in EXPERTS], input_ids=ids, pos=pos,
                                  key_valid=kv, keep_layers=self.cl, cache=state["src"] if uc else None,
                                  write_at=write_at if uc else 0, maxlen=maxlen)
        T = ids.shape[1]
        q_start = write_at if uc else 0
        mask = build_mask(kv, q_start, T)

        def hook(l, h):
            if l not in self.cl:
                return h
            add = 0
            for e in EXPERTS:
                m = self.xattn[f"{e}_{l}"]
                k, v = m.kv(src[(e, l)])
                if uc:
                    ck = state["xkv"].setdefault((e, l), [None, None])
                    if ck[0] is None:
                        B = k.shape[0]
                        ck[0] = k.new_zeros(B, k.shape[1], maxlen, k.shape[3])
                        ck[1] = v.new_zeros(B, v.shape[1], maxlen, v.shape[3])
                    ck[0][:, :, write_at:write_at + T] = k
                    ck[1][:, :, write_at:write_at + T] = v
                    k, v = ck[0][:, :, :write_at + T], ck[1][:, :, :write_at + T]
                add = add + m(h, k, v, mask)
            return (h.float() + add).to(h.dtype)
        return run_receiver(self.stack, None, input_ids=ids, pos=pos, key_valid=kv, hook=hook,
                            cache=state["rcv"] if uc else None, write_at=write_at if uc else 0, maxlen=maxlen)

    def init_state(self, B, maxlen, recs, domain):
        return {"src": KVCache(), "rcv": KVCache(), "xkv": {}}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        h = self._run(ids, pos, kv, state, write_at, maxlen)
        return last_logprobs(self.stack, h[:, -1])

    def tf_final_hidden(self, batch):
        return self._run(batch["input_ids"], batch["pos"], batch["valid"])


# =====================================================================================================
class Perceiver(nn.Module):
    def __init__(self, d_in, n_exp=3, d=512, m=8, heads=8, d_out=1536):
        super().__init__()
        self.W = nn.ModuleList([nn.Linear(d_in, d, bias=False) for _ in range(n_exp)])
        self.Q = nn.Parameter(torch.randn(m, d) * 0.02)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.f1, self.f2 = nn.Linear(d, d // 2), nn.Linear(d // 2, d)
        self.out = nn.Linear(d, d_out)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    def forward(self, hs):                       # hs: list of [B, d_in]
        V = torch.stack([w(h.float()) for w, h in zip(self.W, hs)], 1)           # [B,n,d]
        Q = self.Q[None].expand(V.shape[0], -1, -1)
        a, _ = self.att(Q, V, V, need_weights=False)
        c = torch.tanh(self.f2(torch.tanh(self.f1(Q + a))))
        return self.out(c)                                                       # [B,m,d_out]


class NMusketeersSFT(Method):
    """B14 n-Musketeers-SFT: experts' final-layer last-prompt-token states -> Perceiver adapter -> m=8 soft tokens
    appended after the prompt; receiver = base + trainable rank-8 LoRA (q,k,v,o). Trained with SFT (CE), NOT GRPO."""
    M = 8

    def __init__(self, stack, seed=0):
        super().__init__(stack)
        self.adapter = Perceiver(stack.d, d_out=stack.d)
        params = stack.add_trainable_adapter("nm_lora", 8, 16, targets=("q_proj", "k_proj", "v_proj", "o_proj"),
                                             seed=seed)
        self.lora = nn.ParameterList(params)

    def soft_tokens(self, ids, pos, kv):
        with torch.no_grad():
            out = run_source_pass(self.stack, [Stream(e, e, self.stack.L) for e in EXPERTS], input_ids=ids, pos=pos,
                                  key_valid=kv, want_final=True)
            hs = [self.stack.final_norm(out[(e, "final")][:, -1]) for e in EXPERTS]
        return self.adapter(hs).to(self.stack.dtype)

    def init_state(self, B, maxlen, recs, domain):
        return {"cache": KVCache()}

    def step(self, state, ids, pos, kv, write_at, maxlen, is_prefill):
        M = self.M
        uc = state.get("use_cache", True)
        P = state["prompt_len"]
        B = ids.shape[0]
        ones = torch.ones(B, M, dtype=torch.bool, device=kv.device)
        kv2 = torch.cat([kv[:, :P], ones, kv[:, P:]], 1)
        if is_prefill:
            C = self.soft_tokens(ids[:, :P], pos[:, :P], kv[:, :P])
            plen = kv[:, :P].sum(1)
            emb = torch.cat([self.stack.embed(ids[:, :P]), C, self.stack.embed(ids[:, P:])], 1)
            cpos = plen[:, None] + torch.arange(M, device=kv.device)[None]
            pos2 = torch.cat([pos[:, :P], cpos, pos[:, P:] + M], 1)
            h = run_receiver(self.stack, "nm_lora", embeds=emb, pos=pos2, key_valid=kv2,
                             cache=state["cache"] if uc else None, write_at=0, maxlen=maxlen + M)
        else:
            h = run_receiver(self.stack, "nm_lora", input_ids=ids, pos=pos + M, key_valid=kv2,
                             cache=state["cache"], write_at=write_at + M, maxlen=maxlen + M)
        return last_logprobs(self.stack, h[:, -1])

    def loss(self, batch, weights):
        """sequence = [prompt, C(8), completion]; batch is right-padded; prompt lengths from labels_mask."""
        M = self.M
        ids, lm, valid = batch["input_ids"], batch["labels_mask"], batch["valid"]
        B, T = ids.shape
        npr = (valid & ~lm).sum(1)
        # soft tokens from the prompt only (right-padded prompts: last prompt token at npr-1)
        Pm = int(npr.max())
        pkv = torch.arange(Pm, device=ids.device)[None] < npr[:, None]
        with torch.no_grad():
            out = run_source_pass(self.stack, [Stream(e, e, self.stack.L) for e in EXPERTS], input_ids=ids[:, :Pm],
                                  pos=batch["pos"][:, :Pm], key_valid=pkv, want_final=True)
            hs = [self.stack.final_norm(out[(e, "final")][torch.arange(B), npr - 1]) for e in EXPERTS]
        C = self.adapter(hs).to(self.stack.dtype)
        emb = self.stack.embed(ids)
        rows, lms, vals, ids2 = [], [], [], []
        for i in range(B):
            p = int(npr[i])
            rows.append(torch.cat([emb[i, :p], C[i], emb[i, p:]], 0))
            lms.append(torch.cat([lm[i, :p], torch.zeros(M, dtype=torch.bool, device=ids.device), lm[i, p:]]))
            vals.append(torch.cat([valid[i, :p], torch.ones(M, dtype=torch.bool, device=ids.device), valid[i, p:]]))
            ids2.append(torch.cat([ids[i, :p], torch.zeros(M, dtype=ids.dtype, device=ids.device), ids[i, p:]]))
        E, LM, V, I2 = torch.stack(rows), torch.stack(lms), torch.stack(vals), torch.stack(ids2)
        pos2 = (V.cumsum(1) - 1).clamp(min=0)
        h = run_receiver(self.stack, "nm_lora", embeds=E, pos=pos2, key_valid=V)
        b2 = {"input_ids": I2, "labels_mask": LM, "valid": V, "domains": batch["domains"]}
        return lm_loss_from_hidden(self.stack.final_norm(h), self.stack.lm_head, b2, weights)
