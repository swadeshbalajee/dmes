"""Freeze the final method after development-only selection; generate ablation configs from it.
Writes configs/frozen_method.json and adds OURS + A1..A8 entries to configs/methods.json."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
mp = ROOT / "configs" / "methods.json"
M = json.load(open(mp))
sel = json.load(open(ROOT / "configs" / "selections.json"))
chosen = sel["final"]["chosen"]
base = dict(M[chosen])
args = dict(base.get("args", {}))
L = args["layers"]
frozen = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "chosen_dev_tag": chosen, "config": base,
          "seeds": [42, 123, 456], "selection": {k: sel[k] for k in ("window", "final") if k in sel},
          "protocol": {"decoding": "greedy", "max_new": {"math": 400, "code": 768, "med": 320, "finqa": 400},
                       "test_sets": "GSM8K test, APPS intro test, MedMCQA validation, FinQA test (held-out)",
                       "expert_seed": 42}}
json.dump(frozen, open(ROOT / "configs" / "frozen_method.json", "w"), indent=1)


def ours(**kw):
    d = json.loads(json.dumps(base))
    d.pop("dev_group", None)
    d["args"] = dict(args, **kw.pop("args", {}))
    d.update(kw)
    return d


M["OURS"] = ours(ckpt_from_seed42=chosen, desc=f"Dynamic Multi-Expert Activation Steering (frozen = {chosen})")
mid = L[len(L) // 2]
abl = {
    "A1_uniform": ours(trained=False, args={"uniform": True}, desc="uniform expert weights (1/3 each), no router"),
    "A2_raw": ours(args={"raw": True}, desc="raw hidden-state interpolation instead of activation differences"),
    "A3_static": ours(args={"static": True}, desc="static mean activation differences (router-train mean)"),
    "A4_single": ours(args={"layers": [mid]}, desc=f"single intervention layer {mid}"),
    "A5_nogate": ours(args={"no_gate": True}, desc="no no-steering gate (softmax over experts only)"),
    "A6_no_math": ours(ckpt_from="OURS", args={"expert_mask": ["math"]}, desc="remove math expert at inference"),
    "A6_no_code": ours(ckpt_from="OURS", args={"expert_mask": ["code"]}, desc="remove code expert at inference"),
    "A6_no_med": ours(ckpt_from="OURS", args={"expert_mask": ["med"]}, desc="remove medical expert at inference"),
    "A7_shuffle": ours(ckpt_from="OURS", args={"shuffle": True}, desc="activation differences shuffled across "
                       "examples of the same domain (donor = random router-train example, teacher-forced)"),
    "A8_prompt_only": ours(ckpt_from="OURS", args={"prompt_only": True}, desc="steer prompt positions only"),
}
for k, v in abl.items():
    v["ablation"] = True
    M[k] = v
json.dump(M, open(mp, "w"), indent=1)
print("frozen:", chosen, "ablations:", list(abl))
