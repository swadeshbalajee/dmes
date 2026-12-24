"""Central paths/constants. Everything is relative to the repo root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SPLITS = DATA / "splits"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
HF_HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))

SMALL = "Qwen/Qwen2.5-1.5B"
LARGE = "Qwen/Qwen2.5-7B"
DOMAINS = ["math", "code", "med"]           # trained domains (E1,E2,E3)
BENCH = {"math": "gsm8k", "code": "apps", "med": "medmcqa", "finqa": "finqa"}
MAX_SEQ = 2048
# generation bound per benchmark (identical for all methods); training completions longer than this are filtered
MAX_NEW = {"math": 400, "code": 768, "med": 320, "finqa": 400}


def snapshot(repo: str, kind: str = "models") -> Path:
    d = HF_HUB / f"{kind}--{repo.replace('/', '--')}" / "snapshots"
    snaps = sorted(d.iterdir())
    assert snaps, f"no snapshot for {repo}"
    return snaps[-1]
