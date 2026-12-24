"""Dataset partition + evaluation-harness tests."""
import hashlib
import json

from dmes import metrics
from dmes.apps_exec import run_program
from dmes.paths import SPLITS


def _load(name):
    return [json.loads(l) for l in open(SPLITS / f"{name}.jsonl")]


def test_partitions_disjoint_and_sized():
    man = json.load(open(SPLITS / "manifest.json"))
    for d in ("math", "code", "med"):
        parts = {s: _load(f"{d}_{s}") for s in ("expert_train", "router_train", "dev", "test")}
        assert len(parts["expert_train"]) == 1500 and len(parts["router_train"]) == 500 and len(parts["dev"]) == 200
        uids = [r["uid"] for s in parts.values() for r in s]
        assert len(uids) == len(set(uids))
        texts = {s: {r["text_key"] for r in v} for s, v in parts.items()}
        for a in texts:
            for b in texts:
                if a < b:
                    assert not (texts[a] & texts[b]), (d, a, b)
        # train-pool provenance
        for s in ("expert_train", "router_train", "dev"):
            assert all("-train-" in r["uid"] for r in parts[s])
        pilot = _load(f"{d}_pilot")
        assert len(pilot) == 500 and {r["uid"] for r in pilot} <= {r["uid"] for r in parts["test"]}
    for f, info in man["files"].items():
        assert hashlib.sha256(open(SPLITS / f, "rb").read()).hexdigest() == info["sha256"], f


def test_finqa_never_in_training():
    for d in ("math", "code", "med"):
        for s in ("expert_train", "router_train", "dev"):
            assert all(not r["uid"].startswith("finqa") for r in _load(f"{d}_{s}"))


def test_numeric_scoring_failures():
    assert metrics.score_gsm8k("x\n#### 1,234\n", "1234")["correct"]
    r = metrics.score_gsm8k("no numbers here", "5")
    assert not r["correct"] and r["invalid"]
    assert not metrics.score_gsm8k("#### 12.5", "12")["correct"]
    assert metrics.score_finqa("#### 9.86%", 0.09864)["correct"]
    assert not metrics.score_finqa("#### 0.09", 0.09864)["correct"]
    assert metrics.score_finqa("#### no", "no")["correct"]
    r = metrics.score_finqa("garbage", 3.0)
    assert not r["correct"] and r["invalid"]
    assert metrics.score_medmcqa("because\nAnswer: B", "B")["correct"]
    assert metrics.score_medmcqa("nothing", "B")["invalid"]


def test_code_execution_failures():
    io = {"inputs": ["2 3\n"], "outputs": ["5\n"]}
    assert run_program("a,b=map(int,input().split());print(a+b)", io)["passed"]
    assert run_program("print(4)", io)["status"] == "wrong_answer"
    assert run_program("while 1: pass", io, per_test_timeout=1)["status"] == "timeout"
    assert run_program("def(:", io)["status"] == "compile_error"
    assert run_program("raise ValueError", io)["status"] == "runtime_error"
    assert run_program("", io)["status"] == "no_code"
    r = run_program("import socket;socket.create_connection(('1.1.1.1',80),timeout=2);print(5)", io)
    assert not r["passed"]          # network disabled
    io2 = {"inputs": [[2, 3]], "outputs": [[5]], "fn_name": "f"}
    assert run_program("def f(a,b): return a+b", io2)["passed"]
    assert not run_program("def f(a,b): return a-b", io2)["passed"]
    assert run_program("def g(a,b): return a+b", io2)["status"] == "runtime_error"
    sc = metrics.score("code", "", {}, {"passed": False, "status": "no_code"})
    assert not sc["correct"] and sc["invalid"]
