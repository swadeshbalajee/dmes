"""Lock baseline configurations + seed-42 pilot results BEFORE our method is trained (spec: baselines first).
Writes configs/baseline_lock.json with config hashes, selections and pilot summaries. Jobs of our method have this
file as a prerequisite (marker_deps in scripts/jobs.py)."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from jobs import baseline_tags, METHODS  # noqa: E402

lock = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "baselines": {}, "missing_pilot": []}
for t in baseline_tags():
    cfg = json.dumps(METHODS[t], sort_keys=True)
    pil = {}
    for d in ("math", "code", "med", "finqa"):
        p = ROOT / "runs" / "eval" / f"{t}_s42" / "pilot" / f"{d}.summary.json"
        if p.exists():
            pil[d] = json.load(open(p))["accuracy"]
    if len(pil) < 4:
        lock["missing_pilot"].append(t)
    lock["baselines"][t] = {"config_sha256": hashlib.sha256(cfg.encode()).hexdigest(), "config": METHODS[t],
                            "pilot_s42": pil}
sel = ROOT / "configs" / "selections.json"
lock["selections"] = json.load(open(sel)) if sel.exists() else {}
json.dump(lock, open(ROOT / "configs" / "baseline_lock.json", "w"), indent=1)
print(json.dumps({t: v["pilot_s42"] for t, v in lock["baselines"].items()}, indent=1))
print("missing pilot:", lock["missing_pilot"])
