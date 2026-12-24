"""Experiment DAG, by phase. Each job: name, cmd, marker (done file), deps, mem_gb (free GPU memory needed)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 456]
DOMS3 = "math,code,med"
DOMS4 = "math,code,med,finqa"
METHODS = json.load(open(ROOT / "configs" / "methods.json"))


def J(name, cmd, marker, deps=(), mem=12):
    return {"name": name, "cmd": cmd, "marker": marker, "deps": list(deps), "mem_gb": mem}


def ev(tag, split, seed=42, domains=DOMS3, mem=None, deps=(), bs=64):
    s = METHODS[tag]
    if mem is None:
        mem = 34 if s.get("model") == "7b" else (24 if s["kind"] not in ("single", "oracle", "merge") else 12)
    last = domains.split(",")[-1]
    return J(f"eval_{tag}_s{seed}_{split}", f"$PY -m dmes.run_eval --tag {tag} --split {split} --domains {domains} "
             f"--seed {seed} --bs {bs}", f"runs/eval/{tag}_s{seed}/{split}/{last}.summary.json", deps, mem)


def tr(tag, seed, mem=22):
    return J(f"train_{tag}_s{seed}", f"$PY -m dmes.train_method --tag {tag} --seed {seed}",
             f"runs/train/{tag}_s{seed}/DONE", mem=mem)


def experts():
    return [J(f"expert_{d}", f"$PY -m dmes.train_sft --splits {d}_expert_train --out runs/experts/{d}_s42 --seed 42",
              f"runs/experts/{d}_s42/DONE", mem=10) for d in ("math", "code", "med")]


def dev_matrix():
    return [ev(t, "dev", deps=[]) for t in ("B0_base", "B1_math", "B2_code", "B3_med")]


def multitask():
    jobs = []
    for s in SEEDS:
        jobs.append(J(f"mt1p5b_s{s}", f"scripts/train_multitask.sh 1p5b {s}", f"runs/multitask/1p5b_s{s}/DONE", mem=12))
        jobs.append(J(f"mt7b_s{s}", f"scripts/train_multitask.sh 7b {s}", f"runs/multitask/7b_s{s}/DONE", mem=40))
    return jobs


def offline():
    jobs = [J("static_deltas", "$PY -m dmes.fit_offline static_deltas", "runs/static_deltas.pt", mem=14),
            J("expertsteer_fit", "$PY -m dmes.fit_offline expertsteer", "runs/expertsteer/vectors.pt", mem=16)]
    for s in SEEDS:
        jobs.append(J(f"finesteer_fit_s{s}", f"$PY -m dmes.fit_offline finesteer --seed {s}",
                      f"runs/finesteer/mose_s{s}.pt", mem=14))
        jobs.append(J(f"prompt_router_fit_s{s}", f"$PY -m dmes.fit_offline prompt_router --seed {s}",
                      f"runs/train/B17_prompt_router_s{s}/DONE", mem=14))
    return jobs


LEARNED_BASELINES = ["B16_learned_prob", "B18_final_mix", "B9_mixie", "B13_calm", "B14_nmusk_sft"]


def train_baselines(seeds=(42,)):
    mem = {"B13_calm": 34, "B9_mixie": 26, "B16_learned_prob": 26, "B18_final_mix": 26, "B14_nmusk_sft": 22}
    return [tr(t, s, mem[t]) for t in LEARNED_BASELINES for s in seeds]


PHASES = {
    "experts": experts,
    "dev_matrix": dev_matrix,
    "multitask": multitask,
    "offline": offline,
    "train_baselines": train_baselines,
    "train_baselines_all": lambda: train_baselines(SEEDS),
}


def dev_tune():
    jobs = []
    for t, s in METHODS.items():
        if s.get("tune_group"):
            deps = []
            if s["kind"] == "expertsteer":
                deps = ["expertsteer_fit"]
            if s["kind"] == "finesteer":
                deps = ["finesteer_fit_s42"]
            j = ev(t, "dev", deps=[])
            j["deps"] = []          # offline artefacts are checked via markers below
            j["marker_deps"] = {"expertsteer": "runs/expertsteer/vectors.pt",
                                "finesteer": "runs/finesteer/mose_s42.pt"}.get(s["kind"])
            jobs.append(j)
    return jobs


PHASES["dev_tune"] = dev_tune


def tfnll_experts():
    return [J("tfnll_experts", "$PY -m dmes.tf_nll --tags B0_base,B1_math,B2_code,B3_med", "runs/tf_nll/B3_med_s42.json", mem=10)]


PHASES["tfnll_experts"] = tfnll_experts


def _selected(group):
    p = ROOT / "configs" / "selections.json"
    if not p.exists():
        return None
    return json.load(open(p)).get(group, {}).get("chosen")


def baseline_tags():
    """Locked baseline set (tuned groups resolved through configs/selections.json)."""
    tags = ["B0_base", "B1_math", "B2_code", "B3_med", "B4_mt1p5b", "B5_base7b", "B6_mt7b", "B7_oracle",
            "B9_mixie", "B13_calm", "B14_nmusk_sft", "B15_uniform_prob", "B16_learned_prob", "B17_prompt_router",
            "B18_final_mix"]
    for g in ("B8", "B10", "B11", "B12"):
        t = _selected(g)
        if t:
            tags.append(t)
    return tags


def evals(split, seeds=(42,), tags=None, domains=DOMS4):
    tags = tags or baseline_tags()
    jobs = []
    for t in tags:
        s = METHODS[t]
        learned = s.get("trained") or t.startswith(("B4_", "B6_", "B11_"))
        for sd in (seeds if learned else (42,)):
            deps = []
            if s.get("trained") and t != "B17_prompt_router":
                deps = [f"train_{t}_s{sd}"]
            j = ev(t, split, sd, domains=domains)
            j["deps"] = []
            j["marker_deps"] = {"B4_mt1p5b": f"runs/multitask/1p5b_s{sd}/DONE",
                                "B6_mt7b": f"runs/multitask/7b_s{sd}/DONE",
                                "B17_prompt_router": f"runs/train/B17_prompt_router_s{sd}/DONE"}.get(
                t, f"runs/train/{t}_s{sd}/DONE" if s.get("trained") else
                (f"runs/finesteer/mose_s{sd}.pt" if s["kind"] == "finesteer" else None))
            jobs.append(j)
    return jobs


PHASES["pilot_baselines"] = lambda: evals("pilot")
PHASES["test_baselines"] = lambda: evals("test", SEEDS)

LOCK = "configs/baseline_lock.json"


def _dmes_train_eval(tags, seeds=(42,), split="dev", domains=DOMS3):
    jobs = []
    for t in tags:
        for sd in seeds:
            j = tr(t, sd, mem=26)
            j["marker_deps"] = LOCK
            jobs.append(j)
            e = ev(t, split, sd, domains=domains, mem=26)
            e["deps"] = [j["name"]]
            jobs.append(e)
    return jobs


def dmes_dev_windows():
    return _dmes_train_eval(["DMES_early_tok", "DMES_mid_tok", "DMES_late_tok"])


def dmes_dev_router():
    w = _selected("window")
    if not w:
        return []
    win = w.split("_")[1]
    return _dmes_train_eval([f"DMES_{win}_shared", f"DMES_{win}_prompt"])


def dmes_seeds():
    jobs = []
    for sd in (123, 456):
        j = tr("OURS", sd, mem=26)
        jobs.append(j)
    for t, s in METHODS.items():
        if s.get("ablation") and s.get("trained") and not s.get("ckpt_from"):
            jobs.append(tr(t, 42, mem=26))
    return jobs


def _ours_eval(split, tags, seeds):
    jobs = []
    for t in tags:
        for sd in seeds:
            e = ev(t, split, sd, domains=DOMS4, mem=26, bs=48)
            s = METHODS[t]
            if s.get("trained") and not s.get("ckpt_from") and not (t == "OURS" and sd == 42):
                e["marker_deps"] = f"runs/train/{t}_s{sd}/DONE"
            jobs.append(e)
    return jobs


def ablation_tags():
    return [t for t, s in METHODS.items() if s.get("ablation")]


PHASES.update({
    "dmes_dev_windows": dmes_dev_windows,
    "dmes_dev_router": dmes_dev_router,
    "dmes_seeds": dmes_seeds,
    "pilot_ours": lambda: _ours_eval("pilot", ["OURS"], [42]),
    "test_ours": lambda: _ours_eval("test", ["OURS"], SEEDS),
    "ablations": lambda: _ours_eval("test", ablation_tags(), [42]),
})


def bench():
    tags = baseline_tags() + (["OURS"] + ablation_tags() if "OURS" in METHODS else [])
    return [J(f"bench_{t}", f"$PY -m dmes.bench --tag {t}", f"runs/bench/{t}_s42.json",
              mem=40 if METHODS[t].get("model") == "7b" else 24) for t in tags]


PHASES["bench"] = bench


# ---- round 2 (post-round-1 development; dev-only selection; fresh confirmation set) -------------------------
def r2_tags(group):
    return [t for t, s in METHODS.items() if s.get("dev_group") == group]


PHASES.update({
    "r2_dev": lambda: _dmes_train_eval(r2_tags("r2")),
})


def fresh_baselines():
    jobs = evals("fresh", SEEDS)
    for sd in SEEDS:                       # round-1 frozen method (seed 42 resolves to its dev-selected checkpoint)
        jobs.append(ev("OURS", "fresh", sd, domains=DOMS4, mem=26))
    return jobs


PHASES["fresh_baselines"] = fresh_baselines
PHASES["r2b_dev"] = lambda: _dmes_train_eval([t for t, s in METHODS.items() if s.get("r2b")])
PHASES["dev_baselines_all"] = lambda: evals("dev", (42,), tags=["B5_base7b", "B6_mt7b", "B4_mt1p5b", "B7_oracle", "B9_mixie",
                                                             "B13_calm", "B14_nmusk_sft", "B16_learned_prob",
                                                             "B17_prompt_router", "B18_final_mix"], domains=DOMS3)


def _r2_abl():
    return [t for t, s in METHODS.items() if s.get("ablation_r2")]


def r2_seeds():
    jobs = [tr("OURS2", sd, mem=26) for sd in (123, 456)]
    jobs += [tr(t, 42, mem=26) for t in _r2_abl() if METHODS[t].get("trained") and not METHODS[t].get("ckpt_from")]
    return jobs


def r2_eval(split):
    jobs = [ev("OURS2", split, sd, domains=DOMS4, mem=26) for sd in SEEDS]
    jobs += [ev(t, split, 42, domains=DOMS4, mem=26) for t in _r2_abl()]
    return jobs


PHASES.update({"r2_seeds": r2_seeds, "r2_test": lambda: r2_eval("test"), "r2_fresh": lambda: r2_eval("fresh"),
               "r2_bench": lambda: [J(f"bench_{t}", f"$PY -m dmes.bench --tag {t}", f"runs/bench/{t}_s42.json", mem=24)
                                    for t in ["OURS2"] + _r2_abl()]})
PHASES["r2c_dev"] = lambda: _dmes_train_eval([t for t, s in METHODS.items() if s.get("r2c")])
