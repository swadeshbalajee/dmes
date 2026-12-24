"""Child-side APPS test runner (executed inside `unshare -rn python -I`).

usage: _apps_runner.py <workdir> <per_test_timeout> <mem_bytes>
Writes <workdir>/result.json. Standard-input problems: each test case is a separate `python -I sol.py`
process with resource limits. Call-based problems: one child process imports the solution and calls
`fn_name` per test case under a SIGALRM timeout. Comparison follows the APPS harness (exact after
whitespace normalisation, token-wise, float tolerance; call-based: list/tuple and single-element-list
equivalence).
"""
import json
import math
import os
import resource
import subprocess
import sys
sys.set_int_max_str_digits(0)

wd, T, MEM = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
os.chdir(wd)
spec = json.load(open("io.json"))


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    resource.setrlimit(resource.RLIMIT_CPU, (int(T) + 2, int(T) + 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 ** 2, 10 * 1024 ** 2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    os.setsid()


def _floats(tokens):
    try:
        return [float(x) for x in tokens]
    except ValueError:
        return None


def same_stdout(out: str, exp) -> bool:
    if isinstance(exp, list):
        exp = "\n".join(map(str, exp))
    exp = str(exp)
    a = [l.rstrip() for l in out.strip().splitlines()]
    b = [l.rstrip() for l in exp.strip().splitlines()]
    if a == b:
        return True
    ta, tb = out.split(), exp.split()
    if ta == tb:
        return True
    fa, fb = _floats(ta), _floats(tb)
    if fa is not None and fb is not None and len(fa) == len(fb):
        return all(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6) for x, y in zip(fa, fb))
    return False


def norm(o):
    if isinstance(o, tuple):
        o = list(o)
    if isinstance(o, list):
        return [norm(x) for x in o]
    return o


def same_call(out, exp) -> bool:
    out = norm(out)
    if out == exp:
        return True
    if isinstance(exp, list) and len(exp) == 1 and out == exp[0]:
        return True
    try:
        if isinstance(exp, list) and len(exp) == 1 and isinstance(exp[0], float) and isinstance(out, (int, float)):
            return math.isclose(out, exp[0], rel_tol=1e-6, abs_tol=1e-6)
    except Exception:
        pass
    return False


def write(res):
    json.dump(res, open("result.json", "w"))


def run_stdin():
    n_pass = 0
    for i, (inp, exp) in enumerate(zip(spec["inputs"], spec["outputs"])):
        if isinstance(inp, list):
            inp = "\n".join(map(str, inp))
        try:
            p = subprocess.run([sys.executable, "-I", "sol.py"], input=str(inp).encode(), capture_output=True,
                               timeout=T, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return write({"status": "timeout", "n_pass": n_pass, "failed_test": i})
        if p.returncode != 0:
            err = p.stderr.decode(errors="replace")[-300:]
            st = "compile_error" if ("SyntaxError" in err or "IndentationError" in err) else "runtime_error"
            return write({"status": st, "n_pass": n_pass, "failed_test": i, "detail": err})
        if not same_stdout(p.stdout.decode(errors="replace"), exp):
            return write({"status": "wrong_answer", "n_pass": n_pass, "failed_test": i})
        n_pass += 1
    write({"status": "pass", "n_pass": n_pass})


CALL_CHILD = r'''
import json, sys, signal, resource
sys.set_int_max_str_digits(0)
sys.setrecursionlimit(100000)
spec = json.load(open("io.json")); T = float(sys.argv[1])
res = {"outs": [], "err": None}
def alarm(*a): raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
try:
    src = open("sol.py").read()
    g = {"__name__": "__sol__"}
    try:
        compile(src, "sol.py", "exec")
    except SyntaxError as e:
        res["err"] = ("compile_error", repr(e)); raise SystemExit
    signal.setitimer(signal.ITIMER_REAL, T)
    exec(src, g)
    signal.setitimer(signal.ITIMER_REAL, 0)
    fn = spec["fn_name"]
    if "Solution" in g and hasattr(g["Solution"], fn):
        f = getattr(g["Solution"](), fn)
    else:
        f = g[fn]
    for inp in spec["inputs"]:
        signal.setitimer(signal.ITIMER_REAL, T)
        out = f(*inp)
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            json.dumps(out)
        except Exception:
            out = repr(out)
        res["outs"].append(out)
except TimeoutError:
    res["err"] = ("timeout", "")
except SystemExit:
    pass
except BaseException as e:
    res["err"] = ("runtime_error", repr(e)[-300:])
json.dump(res, open("call_out.json", "w"))
'''


def run_call():
    open("child.py", "w").write(CALL_CHILD)
    n = len(spec["inputs"])
    try:
        subprocess.run([sys.executable, "-I", "child.py", str(T)], capture_output=True,
                       timeout=T * (n + 1) + 5, preexec_fn=lambda: (resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM)),
                                                                     resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 ** 2,) * 2),
                                                                     os.setsid()))
    except subprocess.TimeoutExpired:
        return write({"status": "timeout", "n_pass": 0})
    try:
        r = json.load(open("call_out.json"))
    except Exception:
        return write({"status": "runtime_error", "n_pass": 0, "detail": "no output (crash/oom)"})
    n_pass = 0
    for i, out in enumerate(r["outs"]):
        if not same_call(out, spec["outputs"][i]):
            return write({"status": "wrong_answer", "n_pass": n_pass, "failed_test": i})
        n_pass += 1
    if r["err"] is not None:
        return write({"status": r["err"][0], "n_pass": n_pass, "detail": r["err"][1]})
    if n_pass < n:
        return write({"status": "runtime_error", "n_pass": n_pass})
    write({"status": "pass", "n_pass": n_pass})


try:
    run_call() if spec.get("fn_name") else run_stdin()
except Exception as e:
    write({"status": "harness_error", "n_pass": 0, "detail": repr(e)})
