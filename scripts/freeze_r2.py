"""Round 2: freeze the dev-selected configuration as OURS2 and derive its ablations (configs only; no test data used).
Run after `python scripts/select_configs.py r2`."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
mp = ROOT / "configs" / "methods.json"
M = json.load(open(mp))
sel = json.load(open(ROOT / "configs" / "selections.json"))
chosen = sel["r2"]["chosen"]
base = json.loads(json.dumps(M[chosen]))
base.pop("dev_group", None)
base.pop("r2b", None)
args = base["args"]
json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "chosen_dev_tag": chosen, "config": base,
           "selection": sel["r2"], "seeds": [42, 123, 456],
           "confirmation": "fresh confirmation set (data/splits/*_fresh.jsonl, never used before) + original test sets "
                           "(seen at the end of round 1)"},
          open(ROOT / "configs" / "frozen_method_r2.json", "w"), indent=1)


def v(**kw):
    d = json.loads(json.dumps(base))
    d["args"] = dict(args, **kw.pop("args", {}))
    d.update(kw)
    d["ablation_r2"] = True
    return d


M["OURS2"] = dict(json.loads(json.dumps(base)), ckpt_from_seed42=chosen,
                  desc=f"DMES round 2 (frozen = {chosen}): {base['desc']}")
mid = args["layers"][len(args["layers"]) // 2]
M.update({
    "R2A_uniform": v(trained=False, args={"uniform": True}, desc="round-2 ablation: uniform expert weights, no router"),
    "R2A_raw": v(args={"raw": True}, desc="round-2 ablation: raw hidden-state interpolation instead of differences"),
    "R2A_static": v(args={"static": True}, desc="round-2 ablation: static mean activation differences"),
    "R2A_single": v(args={"layers": [mid]}, desc=f"round-2 ablation: single intervention layer {mid}"),
    "R2A_no_math": v(ckpt_from="OURS2", args={"expert_mask": ["math"]}, desc="round-2 ablation: remove math expert"),
    "R2A_no_code": v(ckpt_from="OURS2", args={"expert_mask": ["code"]}, desc="round-2 ablation: remove code expert"),
    "R2A_no_med": v(ckpt_from="OURS2", args={"expert_mask": ["med"]}, desc="round-2 ablation: remove medical expert"),
})
for k in ("R2A_no_math", "R2A_no_code", "R2A_no_med"):
    M[k]["trained"] = True
json.dump(M, open(mp, "w"), indent=1)
print("frozen r2:", chosen)
