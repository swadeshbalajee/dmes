"""Method registry: experiment tag -> constructed Method on a loaded stack. Configs live in configs/methods.json."""
import json
from pathlib import Path

import torch

from .engine import load_stack
from .paths import LARGE, ROOT, RUNS, SMALL

EXPERT_SEED = 42
CONFIGS = json.load(open(ROOT / "configs" / "methods.json"))


def expert_dir(d, seed=EXPERT_SEED):
    return RUNS / "experts" / f"{d}_s{seed}" / "adapter"


def ckpt_path(tag, seed):
    return RUNS / "train" / f"{tag}_s{seed}" / "method.pt"


def resolve_ckpt(tag, seed):
    """inference-only variants point at the trained OURS checkpoint (ckpt_from); OURS seed 42 is the checkpoint
    trained during development-only selection (ckpt_from_seed42)."""
    src = CONFIGS[tag].get("ckpt_from", tag)
    if seed == 42 and CONFIGS[src].get("ckpt_from_seed42"):
        src = CONFIGS[src]["ckpt_from_seed42"]
    return ckpt_path(src, seed)


def spec(tag):
    s = dict(CONFIGS[tag])
    s["tag"] = tag
    return s


def model_of(s):
    return LARGE if s.get("model") == "7b" else SMALL


def build(tag, stack=None, seed=42, load_ckpt=True):
    from .methods.base import SingleModel
    from .methods import baselines as B
    from .methods.dmes import DMES
    s = spec(tag)
    if stack is None:
        stack = load_stack(model_of(s))
    kind = s["kind"]
    if s.get("needs_experts", kind not in ("single_external",)) and model_of(s) == SMALL:
        for d in ("math", "code", "med"):
            if d not in stack.adapter_names and expert_dir(d).exists():
                stack.load_peft_adapter(d, expert_dir(d))
    if kind == "single":
        ad = s.get("adapter")
        if ad and ad not in stack.adapter_names:
            stack.load_peft_adapter(ad, RUNS / s["adapter_path"].format(seed=seed))
        m = SingleModel(stack, adapter=ad)
    elif kind == "oracle":
        m = SingleModel(stack, oracle_map=s["map"])
    elif kind == "merge":
        coefs = s["coefs"]
        name = "merge_" + "_".join(str(c).replace(".", "p") for c in coefs)
        if name not in stack.adapter_names:
            stack.add_concat_adapter(name, list(zip(("math", "code", "med"), coefs)))
        m = SingleModel(stack, adapter=name)
    elif kind == "dmes":
        kw = {k: v for k, v in s.get("args", {}).items()}
        if kw.get("static"):
            st = torch.load(RUNS / "static_deltas.pt")
            kw["static"] = {int(l): st[int(l)] for l in kw.get("layers", (12, 13, 14))}
        m = DMES(stack, **kw)
    elif kind == "prob_mix":
        m = B.ProbMixture(stack, learned=s.get("learned", False))
    elif kind == "mixie":
        m = B.MIXIE(stack)
    elif kind == "final_mix":
        m = B.FinalHiddenMixture(stack)
    elif kind == "prompt_router":
        m = B.PromptRouter(stack)
    elif kind == "ac":
        m = B.ActivationComm(stack, **s.get("args", {}))
    elif kind == "calm":
        m = B.CALM(stack)
    elif kind == "nmusk":
        m = B.NMusketeersSFT(stack, seed=seed)
    elif kind == "expertsteer":
        vec = torch.load(RUNS / "expertsteer" / "vectors.pt")
        P = s["args"]["P"]
        vectors = {d: [(j, v) for (i, j, v) in vec[d][:P]] for d in vec}
        m = B.ConstantSteer(stack, vectors, s["args"]["eps"])
    elif kind == "finesteer":
        fs = torch.load(RUNS / "finesteer" / f"mose_s{seed}.pt", weights_only=False)
        mose = B.MoSE(fs["C"], fs["U"])
        mose.load_state_dict(fs["state"])
        m = B.FineSteer(stack, mose, layer=fs["layer"], strength=s["args"]["strength"], feat_mean=fs["fm"],
                        feat_std=fs["fs"])
    else:
        raise ValueError(kind)
    m = m.to(stack.device)
    if load_ckpt and s.get("trained"):
        p = resolve_ckpt(tag, seed)
        sd = torch.load(p, map_location=stack.device)
        missing, unexpected = m.load_trainable_state(sd)
        assert not unexpected, unexpected
        if s.get("inference_overrides"):
            for k, v in s["inference_overrides"].items():
                setattr(m, k, v)
    m.eval()
    return m, stack
