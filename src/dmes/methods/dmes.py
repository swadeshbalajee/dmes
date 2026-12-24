"""Dynamic Multi-Expert Activation Steering (ours) + ablation switches.

Streams (all process the same causal prefix):
  ref      : frozen base, UNSTEERED at every layer, runs layers 0..Lmax
  e_i      : base + expert LoRA i (frozen), runs layers 0..Lmax (terminated at the deepest intervention layer)
  receiver : frozen base; layers 0..l0 are identical to `ref` (no intervention has happened yet), so it forks
             from ref's post-block residual at l0 (mathematically exact prefix reuse); layers l0+1..L-1 run on
             its own KV cache.
At each intervention layer l (post-block residual) and token t:
  delta_i[l,t] = h_{e_i}[l,t] - h_ref[l,t]
  w[l,t]      = softmax(Router_l([n(h_recv), n(delta_1), n(delta_2), n(delta_3)]))  (n = RMS normalisation)
  h_recv[l,t] <- h_recv[l,t] + sum_i w_i[l,t] * delta_i[l,t]          (w_0 = no-steering gate)

Ablation switches (cfg keys):
  uniform (A1)        : fixed w_i = 1/3 per expert, no gate, no router
  raw (A2)            : router sees raw expert states; h <- w_0 h_recv + sum_i w_i h_{e_i} (interpolation)
  static (A3)         : delta_i[l,t] replaced by a fixed mean delta_i[l] (from router-train data)
  layers (A4 / window): intervention layers
  no_gate (A5)        : softmax over experts only
  expert_mask (A6)    : inference-time removal of experts (logit -inf, renormalised)
  shuffle (A7)        : deltas taken from a different example of the same domain (teacher-forced donor seq.)
  prompt_only (A8)    : steering applied to prompt positions only; generated tokens unsteered
  routing             : 'token' | 'prompt' (prompt: weights from mean-pooled prompt inputs, held fixed)
  shared              : one router shared by all intervention layers
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..engine import KVCache, Stream, run_receiver, run_source_pass
from .base import Method, last_logprobs

EXPERTS = ("math", "code", "med")


def rmsnorm(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Router(nn.Module):
    def __init__(self, d, n_in=4, hidden=128, n_out=4, gate_bias=2.0):
        super().__init__()
        self.fc1 = nn.Linear(n_in * d, hidden)
        self.fc2 = nn.Linear(hidden, n_out)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.zeros_(self.fc2.bias)
        if n_out == 4:
            with torch.no_grad():   # favour "no steering" moderately: p0 = e^2/(e^2+3) ~ 0.71 at init
                self.fc2.bias[0] = gate_bias

    def forward(self, x):            # x [..., n_in*d] fp32
        return self.fc2(F.silu(self.fc1(x)))


class DMES(Method):
    name = "dmes"

    def __init__(self, stack, layers=(12, 13, 14), routing="token", shared=False, uniform=False, raw=False,
                 static=None, no_gate=False, expert_mask=None, shuffle=False, prompt_only=False, experts=EXPERTS,
                 gate_bias=2.0, norm_preserve=False, decode_tau=None, learn_scale=False):
        super().__init__(stack)
        self.layers = tuple(sorted(layers))
        self.l0, self.lmax = self.layers[0], self.layers[-1]
        self.routing, self.shared, self.uniform, self.raw = routing, shared, uniform, raw
        self.no_gate, self.shuffle, self.prompt_only = no_gate, shuffle, prompt_only
        # round 2 (literature fixes for steering-induced degeneration):
        #   norm_preserve : rescale each steered residual to the norm it had before steering (Turner et al.)
        #   decode_tau    : prompt positions steered fully; the k-th generated position (k = 0, 1, ...) is
        #                   steered with strength exp(-(k+1)/tau)  (tau -> 0: prompt-only; None: constant)
        self.norm_preserve, self.decode_tau = norm_preserve, decode_tau
        # learn_scale: per-layer learnable steering strength s_l = softplus(a_l) (init 1), multiplying the weighted
        # sum of deltas (the expert weights alone cap the strength at 1; PrOSV learns the factor jointly)
        self.learn_scale = learn_scale
        if learn_scale:
            import math
            self.scale_raw = nn.Parameter(torch.full((len(self.layers),), math.log(math.e - 1)))
        self.experts = tuple(experts)
        self.expert_mask = expert_mask          # iterable of expert names to remove at inference
        n_out = len(self.experts) + (0 if no_gate else 1)
        d = stack.d
        if not uniform:
            if shared:
                self.router = Router(d, 1 + len(self.experts), n_out=n_out, gate_bias=gate_bias)
            else:
                self.routers = nn.ModuleDict({str(l): Router(d, 1 + len(self.experts), n_out=n_out,
                                                             gate_bias=gate_bias) for l in self.layers})
        # static deltas: dict layer -> [n_experts, d]
        if static is not None:
            self.register_buffer("static", torch.stack([static[l] for l in self.layers]).float())
        else:
            self.static = None
        self.weight_log = None                 # optional list collecting (layer, weights) for analysis

    # ------------------------------------------------------------------------------------------------
    def router_for(self, l):
        return self.router if self.shared else self.routers[str(l)]

    def streams(self, ref_depth=None):
        dep = self.lmax + 1
        return [Stream("ref", None, dep)] + [Stream(e, e, dep) for e in self.experts]

    def weights(self, l, h, deltas, raw_states, prompt_mask=None, fixed=None):
        """returns w [B,T,n_out] (fp32); index 0 = no-steering gate unless no_gate."""
        B, T, _ = h.shape
        ne = len(self.experts)
        if self.uniform:
            w = torch.full((B, T, ne), 1.0 / ne, device=h.device)
            return w
        if fixed is not None:
            return fixed
        inp = [rmsnorm(h)] + [rmsnorm(x) for x in (raw_states if self.raw else deltas)]
        x = torch.cat(inp, -1)
        if self.routing == "prompt":
            m = prompt_mask.float()[..., None]
            x = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        logits = self.router_for(l)(x)
        if self.expert_mask:
            off = 0 if self.no_gate else 1
            for e in self.expert_mask:
                logits[..., off + self.experts.index(e)] = float("-inf")
        w = logits.softmax(-1)
        if self.routing == "prompt":
            w = w.expand(B, T, w.shape[-1])
        return w

    def apply(self, l, h, deltas, raw_states, w):
        we = w if (self.uniform or self.no_gate) else w[..., 1:]
        if self.raw:
            w0 = torch.zeros_like(we[..., :1]) if (self.uniform or self.no_gate) else w[..., :1]
            out = w0 * h.float() + sum(we[..., i:i + 1] * raw_states[i].float() for i in range(len(raw_states)))
            return out.to(h.dtype)
        add = sum(we[..., i:i + 1] * deltas[i].float() for i in range(len(deltas)))
        if self.learn_scale:
            add = add * F.softplus(self.scale_raw[self.layers.index(l)])
        return h + add.to(h.dtype)

    # ------------------------------------------------------------------------------------------------
    def _deltas(self, src, l, B, T, donor=None, pos=None):
        raw = [src[(e, l)] for e in self.experts]
        if self.static is not None:
            st = self.static[self.layers.index(l)]
            d = [st[i].to(raw[0].dtype).expand(B, T, -1) for i in range(len(self.experts))]
        elif donor is not None:
            # donor deltas [B, Td, ne, d], indexed by the token's position within its own sequence
            idx = torch.minimum(pos, donor["len"][:, None] - 1)
            g = torch.gather(donor[l], 1, idx[..., None, None].expand(-1, -1, *donor[l].shape[2:]))
            d = [g[:, :, i] for i in range(len(self.experts))]
        else:
            d = [x - src[("ref", l)] for x in raw]
        return d, raw

    def _forward(self, ids, pos, key_valid, prompt_mask, src_cache=None, rcv_cache=None, write_at=0, maxlen=None,
                 state=None, steer=True):
        st = self.streams()
        if not steer:
            st = st[:1]
            st[0] = Stream("ref", None, self.l0 + 1)
        with torch.no_grad():
            src = run_source_pass(self.stack, st, input_ids=ids, pos=pos, key_valid=key_valid,
                                  keep_layers=self.layers, cache=src_cache, write_at=write_at, maxlen=maxlen)
        B, T = ids.shape
        donor = state.get("donor") if state else None
        fixed = state.get("fixed_w") if state else None

        def hook(l, h):
            if not steer or l not in self.layers:
                return h
            d, raw = self._deltas(src, l, B, T, donor, pos)
            w = self.weights(l, h, d, raw, prompt_mask, fixed.get(l) if fixed is not None else None)
            if self.routing == "prompt" and state is not None and fixed is not None and l not in fixed:
                fixed[l] = w[:, :1]
            if self.weight_log is not None:
                self.weight_log.append((l, w.detach(), pos.detach()))
            out = self.apply(l, h, d, raw, w)
            if self.decode_tau is not None and state is not None and state.get("P_rows") is not None:
                k = (pos - state["P_rows"][:, None]).float()               # <0 on prompt positions
                sc = torch.where(k < 0, torch.ones_like(k), torch.exp(-(k + 1) / self.decode_tau))
                out = h + (sc[..., None] * (out.float() - h.float())).to(h.dtype)
            if self.norm_preserve:
                hn = h.float().norm(dim=-1, keepdim=True)
                on = out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                out = (out.float() * (hn / on)).to(h.dtype)
            if self.prompt_only and prompt_mask is not None:
                # steer prompt positions only (training: response positions stay unsteered; generation: the
                # prefill holds only prompt positions and decode steps skip steering altogether)
                out = torch.where(prompt_mask[..., None], out, h)
            return out

        h0 = hook(self.l0, src[("ref", self.l0)])
        return run_receiver(self.stack, None, h0=h0, start=self.l0 + 1, pos=pos, key_valid=key_valid, hook=hook,
                            cache=rcv_cache, write_at=write_at, maxlen=maxlen)

    # ---- generation ---------------------------------------------------------------------------------
    def init_state(self, B, maxlen, recs, domain):
        s = {"src": KVCache(), "rcv": KVCache(), "fixed_w": {} if self.routing == "prompt" else None}
        if self.shuffle:
            s["donor"] = self._donor_deltas(recs)
        return s

    def step(self, state, ids, pos, key_valid, write_at, maxlen, is_prefill):
        use_cache = state.get("use_cache", True)
        if is_prefill:
            pm = key_valid.clone()
            pm[:, state["prompt_len"]:] = False     # prompt positions only (left-padded prompts occupy [:P])
            state["P_rows"] = pm.sum(1)             # real prompt tokens per row (positions start at 0)
        else:
            pm = None
        steer = not (self.prompt_only and not is_prefill)
        if self.prompt_only and not use_cache:
            raise NotImplementedError("prompt_only uses the cached path")
        if self.routing == "prompt" and not use_cache:
            state["fixed_w"] = {}
        h = self._forward(ids, pos, key_valid, pm, state["src"] if use_cache else None,
                          state["rcv"] if use_cache else None, write_at if use_cache else 0, maxlen, state, steer)
        return last_logprobs(self.stack, h[:, -1])

    # ---- training -------------------------------------------------------------------------------------
    def tf_final_hidden(self, batch):
        prompt_mask = batch["valid"] & ~batch["labels_mask"]
        state = {"fixed_w": None, "donor": batch.get("donor"), "P_rows": prompt_mask.sum(1)}
        return self._forward(batch["input_ids"], batch["pos"], batch["valid"], prompt_mask, state=state)

    # ---- A7 donors ----------------------------------------------------------------------------------------
    def set_donor_pool(self, tok, pool_recs, seed=0):
        """pool_recs: dict domain -> list of records with prompt+completion (router-train data)."""
        import random
        self._donor_tok, self._donor_pool, self._donor_rng = tok, pool_recs, random.Random(seed)

    @torch.no_grad()
    def _donor_deltas(self, recs):
        from ..common import collate_right, tokenize_example
        tok = self._donor_tok
        donors = []
        for r in recs:
            dom = r["domain"] if r["domain"] in self._donor_pool else "math"
            cands = [x for x in self._donor_pool[dom] if x["uid"] != r["uid"]]
            donors.append(self._donor_rng.choice(cands))
        b = collate_right([tokenize_example(tok, d) for d in donors], tok.pad_token_id or tok.eos_token_id,
                          self.stack.device)
        src = run_source_pass(self.stack, self.streams(), input_ids=b["input_ids"], pos=b["pos"],
                              key_valid=b["valid"], keep_layers=self.layers)
        out = {"len": b["valid"].sum(1)}
        for l in self.layers:
            out[l] = torch.stack([src[(e, l)] - src[("ref", l)] for e in self.experts], 2)  # [B,Td,ne,d]
        return out
