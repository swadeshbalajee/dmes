"""Isolated execution of APPS programs.

Each program is run inside `unshare -rn` (new user+network namespace: no network), with resource limits
(address space, CPU time, file size, open files) set in the child, a fresh temporary working directory,
`python -I` (isolated mode) and a wall-clock timeout per test case. Every failure mode is reported
explicitly: pass / wrong_answer / runtime_error / timeout / compile_error / no_code / harness_error.
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RUNNER = Path(__file__).with_name("_apps_runner.py")
PY = sys.executable
PER_TEST_TIMEOUT = 4.0      # seconds, APPS default
MEM_BYTES = 4 * 1024 ** 3
TMP = Path(__file__).resolve().parents[2] / "runs" / "tmp_exec"


def run_program(code: str, io: dict, per_test_timeout: float = PER_TEST_TIMEOUT, max_tests: int | None = None):
    """Run `code` on all test cases in `io` (APPS input_output dict). Returns dict with status + details."""
    if not code or not code.strip():
        return {"status": "no_code", "passed": False, "n_tests": len(io["inputs"]), "n_pass": 0}
    n = len(io["inputs"]) if max_tests is None else min(max_tests, len(io["inputs"]))
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="apps_", dir=TMP) as td:
        Path(td, "sol.py").write_text(code)
        Path(td, "io.json").write_text(json.dumps({"inputs": io["inputs"][:n], "outputs": io["outputs"][:n],
                                                    "fn_name": io.get("fn_name")}))
        cmd = ["unshare", "-rn", PY, "-I", str(RUNNER), td, str(per_test_timeout), str(MEM_BYTES)]
        total_timeout = per_test_timeout * n + 30
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=total_timeout, cwd=td,
                               env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"})
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "passed": False, "n_tests": n, "n_pass": 0, "detail": "harness total timeout"}
        try:
            res = json.loads(Path(td, "result.json").read_text())
        except Exception:
            return {"status": "harness_error", "passed": False, "n_tests": n, "n_pass": 0,
                    "detail": (p.stderr.decode(errors="replace")[-500:])}
    res["n_tests"] = n
    res["passed"] = res["status"] == "pass"
    return res


def _job(args):
    code, io, t = args
    try:
        return run_program(code, io, t)
    except Exception as e:  # never silently drop
        return {"status": "harness_error", "passed": False, "detail": repr(e)}


def run_many(codes, ios, workers: int = 12, per_test_timeout: float = PER_TEST_TIMEOUT):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, [(c, io, per_test_timeout) for c, io in zip(codes, ios)], chunksize=1))
