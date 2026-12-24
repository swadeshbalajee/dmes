"""Predeclared development-only selection.
Criterion (fixed before any test evaluation): highest macro-average DEV accuracy over math/code/med;
tiebreak (|diff| < 1e-9): lower estimated inference cost (order given in COST_ORDER, cheapest first).
usage: python scripts/select_configs.py <group> [<group> ...]   groups = tune_group / dev_group values.
Writes/updates configs/selections.json  {group: {"chosen": tag, "dev": {tag: {...}}, "time": ...}}
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = json.load(open(ROOT / "configs" / "methods.json"))
DOMS = ("math", "code", "med")


def dev_scores(tag, seed=42):
    r = {}
    for d in DOMS:
        p = ROOT / "runs" / "eval" / f"{tag}_s{seed}" / "dev" / f"{d}.summary.json"
        if not p.exists():
            return None
        r[d] = json.load(open(p))["accuracy"]
    r["macro"] = sum(r[d] for d in DOMS) / 3
    return r


def cost(tag):
    a = M[tag].get("args", {})
    lay = a.get("layers")
    return (max(lay) if lay else 0, a.get("P", 0), a.get("k", 0))


def main(groups):
    sel_p = ROOT / "configs" / "selections.json"
    sel = json.load(open(sel_p)) if sel_p.exists() else {}
    for g in groups:
        tags = [t for t, s in M.items() if s.get("tune_group") == g or s.get("dev_group") == g]
        if g in sel and sel[g].get("extra_tags"):
            tags += sel[g]["extra_tags"]
        scores = {t: dev_scores(t) for t in tags}
        missing = [t for t, v in scores.items() if v is None]
        if missing:
            raise SystemExit(f"group {g}: missing dev results for {missing}")
        best = sorted(tags, key=lambda t: (-round(scores[t]["macro"], 9), cost(t)))[0]
        sel[g] = {"chosen": best, "dev": scores, "criterion": "max macro dev acc; tiebreak inference cost",
                  "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(g, "->", best, json.dumps(scores[best]))
    json.dump(sel, open(sel_p, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
