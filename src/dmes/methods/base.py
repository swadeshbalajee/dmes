"""Method API. Every method (baseline or ours) implements:

  init_state(B, maxlen, recs, domain)            -> state object (caches etc.)
  step(state, ids|embeds, pos, key_valid, write_at, maxlen, is_prefill) -> log-probs [B, V] at the last position
  tf_hidden_or_logprobs(batch)                   -> used by `loss(batch, weights)` for teacher-forced training
  trainable_parameters()                         -> list of params (empty for fixed methods)
  state_dict_trainable() / load_trainable(sd)

Decoding (greedy, stop rules, budgets) is implemented ONCE in dmes.generate for all methods.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import lm_loss_from_hidden
from ..engine import KVCache, Stack, run_receiver


class Method(nn.Module):
    name = "method"
    full_prefix_ok = True        # supports use_cache=False (recompute full prefix each step)

    def __init__(self, stack: Stack):
        super().__init__()
        object.__setattr__(self, "stack", stack)   # NOT registered: frozen backbone stays out of state_dict

    # -------- generation -----------------------------------------------------------------------
    def init_state(self, B, maxlen, recs, domain):
        return {}

    def step(self, state, ids, pos, key_valid, write_at, maxlen, is_prefill):
        raise NotImplementedError

    # -------- training -------------------------------------------------------------------------
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def tf_final_hidden(self, batch):
        """teacher-forced final post-block residual [B,T,d] (not normed); used by default loss"""
        raise NotImplementedError

    def loss(self, batch, weights):
        h = self.tf_final_hidden(batch)
        return lm_loss_from_hidden(self.stack.final_norm(h), self.stack.lm_head, batch, weights)

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}

    def load_trainable_state(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected


def last_logprobs(stack, h_last):
    return F.log_softmax(stack.logits(h_last).float(), -1)


class SingleModel(Method):
    """B0-B6, B8 (merged adapter) and B7 (oracle adapter chosen by domain metadata)."""
    name = "single"

    def __init__(self, stack, adapter=None, oracle_map=None):
        super().__init__(stack)
        self.adapter = adapter
        self.oracle_map = oracle_map  # domain -> adapter name (B7)

    def init_state(self, B, maxlen, recs, domain):
        ad = self.oracle_map[domain] if self.oracle_map else self.adapter
        return {"cache": KVCache(), "adapter": ad}

    def step(self, state, ids, pos, key_valid, write_at, maxlen, is_prefill):
        cache = state["cache"] if state.get("use_cache", True) else None
        h = run_receiver(self.stack, state["adapter"], input_ids=ids, pos=pos, key_valid=key_valid,
                         cache=cache, write_at=write_at, maxlen=maxlen)
        return last_logprobs(self.stack, h[:, -1])

    def tf_final_hidden(self, batch):
        ad = self.adapter
        return run_receiver(self.stack, ad, input_ids=batch["input_ids"], pos=batch["pos"], key_valid=batch["valid"])
