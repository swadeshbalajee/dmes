"""Aggregate every evaluation into paper tables, statistics and figures (Phase 10).

Reads runs/eval/<tag>_s<seed>/<split>/<domain>.jsonl (per-example) and summaries, runs/bench, runs/tf_nll,
runs/train/*/train_log.jsonl, configs/*. Writes results/round1/*.csv, *.tex, figures/*.pdf|png, per-example copies.
Missing results are reported as missing (never imputed).
"""
import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "round1"
FIG = RES / "figures"
EV = ROOT / "runs" / "eval"
M = json.load(open(ROOT / "configs" / "methods.json"))
SEL = json.load(open(ROOT / "configs" / "selections.json")) if (ROOT / "configs" / "selections.json").exists() else {}
DOMS = ["math", "code", "med"]
BENCH_NAME = {"math": "GSM8K", "code": "APPS", "med": "MedMCQA", "finqa": "FinQA"}
SEEDS = [42, 123, 456]
RNG = np.random.default_rng(0)
NBOOT = 10000

DISPLAY = {
    "B0_base": "B0 Qwen2.5-1.5B base", "B1_math": "B1 Math LoRA", "B2_code": "B2 Code LoRA", "B3_med": "B3 Med LoRA",
    "B4_mt1p5b": "B4 1.5B multitask LoRA", "B5_base7b": "B5 Qwen2.5-7B base", "B6_mt7b": "B6 7B multitask LoRA",
    "B7_oracle": "B7 Oracle domain selection", "B8": "B8 Task arithmetic", "B9_mixie": "B9 MIXIE (adapted)",
    "B10": "B10 ExpertSteer (adapted)", "B11": "B11 FineSteer (adapted)", "B12": "B12 Activation comm.",
    "B13_calm": "B13 CALM (adapted)", "B14_nmusk_sft": "B14 n-Musketeers-SFT", "B15_uniform_prob": "B15 Uniform prob. mix",
    "B16_learned_prob": "B16 Learned prob. mix", "B17_prompt_router": "B17 Prompt-level router",
    "B18_final_mix": "B18 Token-level hidden mix", "OURS": "DMES (ours)",
}
LIT = ["B9_mixie", "B10", "B11", "B12", "B13_calm", "B14_nmusk_sft"]


def resolve(tag):
    if tag in ("B8", "B10", "B11", "B12"):
        return SEL.get(tag, {}).get("chosen")
    return tag


def load_preds(tag, seed, split, dom):
    p = EV / f"{tag}_s{seed}" / split / f"{dom}.jsonl"
    if not p.exists():
        return None
    return {json.loads(l)["uid"]: json.loads(l) for l in open(p)}


def seeds_for(tag):
    s = M.get(tag, {})
    learned = s.get("trained") or tag.startswith(("B4_", "B6_", "B11_")) or tag == "OURS"
    return SEEDS if learned else [42]


def acc_table(tag, split):
    """returns {dom: {"per_seed": [...], "mean","std","ci_lo","ci_hi","n","seeds"}}"""
    out = {}
    for d in DOMS + ["finqa"]:
        vals, n = [], None
        for sd in seeds_for(tag):
            pr = load_preds(tag, sd, split, d)
            if pr is None:
                continue
            vals.append(np.mean([x["correct"] for x in pr.values()]))
            n = len(pr)
        if not vals:
            continue
        v = np.array(vals)
        if len(v) > 1:
            se = v.std(ddof=1) / math.sqrt(len(v))
            from scipy import stats
            h = stats.t.ppf(0.975, len(v) - 1) * se
            lo, hi = v.mean() - h, v.mean() + h
        else:   # single run: bootstrap CI over examples
            pr = load_preds(tag, seeds_for(tag)[0], split, d)
            c = np.array([x["correct"] for x in pr.values()], float)
            bs = c[RNG.integers(0, len(c), (2000, len(c)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
        out[d] = {"per_seed": vals, "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else float("nan"),
                  "ci_lo": lo, "ci_hi": hi, "n": n, "seeds": len(v)}
    if all(d in out for d in DOMS):
        k = min(out[d]["seeds"] for d in DOMS)
        per = [np.mean([out[d]["per_seed"][i] for d in DOMS]) for i in range(k)]
        out["macro"] = {"per_seed": per, "mean": float(np.mean(per)),
                        "std": float(np.std(per, ddof=1)) if k > 1 else float("nan"), "seeds": k}
    return out


def seed_avg_correct(tag, split, dom):
    rs = [load_preds(tag, sd, split, dom) for sd in seeds_for(tag)]
    rs = [r for r in rs if r is not None]
    if not rs:
        return None
    uids = sorted(rs[0])
    return uids, np.array([[r[u]["correct"] for r in rs] for u in uids], float).mean(1)


def paired_bootstrap(a_tag, b_tag, split):
    """difference (a - b) in accuracy, paired over examples (seed-averaged correctness), per domain + macro."""
    res = {}
    diffs_boot = []
    for d in DOMS + ["finqa"]:
        A, B = seed_avg_correct(a_tag, split, d), seed_avg_correct(b_tag, split, d)
        if A is None or B is None or A[0] != B[0]:
            continue
        x = A[1] - B[1]
        idx = RNG.integers(0, len(x), (NBOOT, len(x)))
        bs = x[idx].mean(1)
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        res[d] = {"diff": x.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                  "p": min(1.0, p), "n": len(x)}
        if d in DOMS:
            diffs_boot.append(bs)
    if len(diffs_boot) == 3:
        mb = np.mean(diffs_boot, 0)
        res["macro"] = {"diff": np.mean([res[d]["diff"] for d in DOMS]), "ci_lo": np.percentile(mb, 2.5),
                        "ci_hi": np.percentile(mb, 97.5), "p": min(1.0, 2 * min((mb <= 0).mean(), (mb >= 0).mean())),
                        "n": sum(res[d]["n"] for d in DOMS)}
    return res


def bench(tag):
    p = ROOT / "runs" / "bench" / f"{tag}_s42.json"
    return json.load(open(p)) if p.exists() else None


def train_cost(tag):
    """measured training GPU hours summed over seeds (+ offline fits / expert training not included)."""
    hrs = []
    for sd in seeds_for(tag):
        for p in [ROOT / "runs" / "train" / f"{tag}_s{sd}" / "train_summary.json",
                  ROOT / "runs" / "multitask" / ({"B4_mt1p5b": "1p5b", "B6_mt7b": "7b"}.get(tag, "x") + f"_s{sd}") /
                  "train_summary.json"]:
            if p.exists():
                hrs.append(json.load(open(p))["gpu_hours"])
    return (float(np.mean(hrs)), len(hrs)) if hrs else (float("nan"), 0)


def fmt_params(n):
    if n is None or (isinstance(n, float) and math.isnan(n)):
        return "--"
    return f"{n / 1e9:.2f}B" if n >= 1e9 else (f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K")


def param_counts(tag):
    """stored / trainable params (analytic, from configs + bench + train summaries)."""
    b = bench(tag)
    s = M.get(tag, {})
    expert = 18_464_768
    base15, base7 = 1_543_714_304, 7_615_616_512
    k = s.get("kind")
    tr = None
    ts = ROOT / "runs" / "train" / f"{tag}_s42" / "train_summary.json"
    if ts.exists():
        tr = json.load(open(ts))["trainable_params"]
    if tag in ("B5_base7b",):
        return base7, 0
    if tag == "B6_mt7b":
        return base7 + 40_370_176, 40_370_176
    if tag == "B0_base":
        return base15, 0
    if k == "single" and tag != "B4_mt1p5b":
        return base15 + expert, expert
    if tag == "B4_mt1p5b":
        return base15 + expert, expert
    if b is not None:
        meth = b["method_params"]
        n_exp = 3 * expert
        stored = base15 + n_exp + meth
        if k == "merge":
            stored = base15 + n_exp            # merged adapter derived from experts (rank-48 stored == 3 experts)
        trainable = tr if tr is not None else (meth if s.get("trained") else 0)
        if k in ("expertsteer",):
            trainable = 0
        return stored, trainable
    return None, tr


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def pm(x, key="mean"):
    if x is None:
        return "--"
    if x.get("seeds", 1) > 1 and not math.isnan(x.get("std", float("nan"))):
        return f"{100 * x['mean']:.1f}$\\pm${100 * x['std']:.1f}"
    return f"{100 * x['mean']:.1f}"


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    main_tags = ["B0_base", "B1_math", "B2_code", "B3_med", "B4_mt1p5b", "B5_base7b", "B6_mt7b", "B7_oracle", "B8",
                 "B9_mixie", "B10", "B11", "B12", "B13_calm", "B14_nmusk_sft", "B15_uniform_prob", "B16_learned_prob",
                 "B17_prompt_router", "B18_final_mix", "OURS"]
    rows, tex = [], []
    tables = {}
    for t in main_tags:
        real = resolve(t)
        if real is None or real not in M and real != "OURS":
            rows.append({"method": DISPLAY[t], "tag": t, "status": "missing (not selected/run)"})
            continue
        A = acc_table(real, split)
        tables[t] = A
        b = bench(real)
        st, trn = param_counts(real)
        tps = b["runs"]["16"]["tokens_per_s"] if b and "16" in b["runs"] else (b["runs"].get(16, {}).get("tokens_per_s") if b else None)
        vram = b["runs"]["16"]["peak_mem_gb"] if b and "16" in b["runs"] else None
        gh, ngh = train_cost(real)
        r = {"method": DISPLAY[t], "tag": real, "split": split, "stored_params": st, "trainable_params": trn,
             "tokens_per_s_bs16": tps, "peak_vram_gb_bs16": vram, "train_gpu_hours_per_seed": gh}
        for d in DOMS + ["finqa", "macro"]:
            if d in A:
                r[f"{d}_mean"] = A[d]["mean"]
                r[f"{d}_std"] = A[d]["std"]
                r[f"{d}_seeds"] = A[d]["seeds"]
                if "ci_lo" in A[d]:
                    r[f"{d}_ci95"] = f"[{A[d]['ci_lo']:.4f},{A[d]['ci_hi']:.4f}]"
                    r[f"{d}_n"] = A[d]["n"]
            else:
                r[f"{d}_mean"] = "missing"
        rows.append(r)
        tex.append(" & ".join([DISPLAY[t].replace("_", "\\_"), fmt_params(st), fmt_params(trn) if trn else "0",
                               pm(A.get("math")), pm(A.get("code")), pm(A.get("med")), pm(A.get("macro")),
                               pm(A.get("finqa")), f"{tps:.0f}" if tps else "--",
                               f"{vram:.1f}" if vram else "--"]) + " \\\\")
    write_csv(RES / ("main_results.csv" if split == "test" else f"main_results_{split}.csv"), rows)
    hdr = ("\\begin{table*}[t]\\centering\\small\n\\caption{Greedy test accuracy (\\%). Learned methods: mean$\\pm$std "
           "over seeds 42/123/456. Macro = mean of GSM8K, APPS, MedMCQA. FinQA is a held-out domain (numeric answer "
           "accuracy). Tokens/s and peak VRAM: batch 16, 512-token prompts, 128 generated tokens, shared A100.}\n"
           "\\begin{tabular}{lrrcccc|c|rr}\\toprule\nMethod & Stored & Trainable & GSM8K & APPS & MedMCQA & Macro & "
           "FinQA & Tok/s & VRAM (GB)\\\\\\midrule\n")
    open(RES / ("main_results.tex" if split == "test" else f"main_results_{split}.tex"), "w").write(
        hdr + "\n".join(tex) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")

    # literature-baseline table
    lit = [r for r in rows if r.get("tag") and any(r["tag"] == resolve(t) for t in LIT + ["OURS"])]
    write_csv(RES / "literature_baselines.csv", lit)
    _tex_simple(RES / "literature_baselines.tex", lit, ["math", "code", "med", "macro", "finqa"],
                "Literature baselines (controlled adaptations; see BASELINE\\_IMPLEMENTATION.md).")

    # held-out domain
    write_csv(RES / "heldout_domain_results.csv",
              [{"method": r["method"], "tag": r.get("tag"), "finqa_mean": r.get("finqa_mean"), "finqa_std": r.get("finqa_std"),
                "finqa_ci95": r.get("finqa_ci95"), "finqa_seeds": r.get("finqa_seeds")} for r in rows])
    _tex_simple(RES / "heldout_domain_results.tex", rows, ["finqa"], "Held-out FinQA numeric answer accuracy.")

    # expert specialisation (dev and test) + teacher-forced NLL
    spec_rows = []
    for t in ["B0_base", "B1_math", "B2_code", "B3_med"]:
        for sp in ("dev", split):
            r = {"model": DISPLAY[t], "split": sp}
            for d in DOMS + (["finqa"] if sp != "dev" else []):
                pr = load_preds(t, 42, sp, d)
                r[BENCH_NAME[d]] = np.mean([x["correct"] for x in pr.values()]) if pr else "missing"
            spec_rows.append(r)
        nl = ROOT / "runs" / "tf_nll" / f"{t}_s42.json"
        if nl.exists():
            z = json.load(open(nl))
            spec_rows.append({"model": DISPLAY[t], "split": "dev teacher-forced NLL (nats/token)",
                              **{BENCH_NAME[d]: z[d] for d in DOMS}})
    write_csv(RES / "expert_specialization.csv", spec_rows)
    _spec_tex(spec_rows)

    # ablations
    abl = []
    ours = acc_table("OURS", split)
    for t, s in M.items():
        if not s.get("ablation"):
            continue
        A = acc_table(t, split)
        r = {"ablation": t, "desc": s["desc"]}
        for d in DOMS + ["finqa"]:
            pr, po = load_preds(t, 42, split, d), load_preds("OURS", 42, split, d)
            r[BENCH_NAME[d]] = A[d]["mean"] if d in A else "missing"
            if pr and po:
                r[f"delta_{BENCH_NAME[d]}_vs_OURS_s42"] = np.mean([pr[u]["correct"] for u in po]) - np.mean([po[u]["correct"] for u in po])
        r["macro"] = A["macro"]["mean"] if "macro" in A else "missing"
        abl.append(r)
    if ours:
        abl.insert(0, {"ablation": "OURS (seed 42)", "desc": "frozen method",
                       **{BENCH_NAME[d]: ours[d]["per_seed"][0] for d in DOMS + ["finqa"] if d in ours},
                       "macro": ours["macro"]["per_seed"][0] if "macro" in ours else "missing"})
    write_csv(RES / "ablation_results.csv", abl)
    _abl_tex(abl)

    # statistics: OURS vs every other method (paired bootstrap over examples, seed-averaged)
    stats_rows = []
    if "OURS" in tables:
        for t in main_tags[:-1]:
            real = resolve(t)
            if real is None:
                continue
            pb = paired_bootstrap("OURS", real, split)
            for d, v in pb.items():
                stats_rows.append({"comparison": f"OURS - {DISPLAY[t]}", "domain": BENCH_NAME.get(d, "Macro"),
                                   "diff_pp": 100 * v["diff"], "ci95_lo_pp": 100 * v["ci_lo"], "ci95_hi_pp": 100 * v["ci_hi"],
                                   "p_boot": v["p"], "n": v["n"]})
        for t in ablation_tags():
            pb = paired_bootstrap("OURS", t, split)
            for d, v in pb.items():
                stats_rows.append({"comparison": f"OURS - {t}", "domain": BENCH_NAME.get(d, "Macro"),
                                   "diff_pp": 100 * v["diff"], "ci95_lo_pp": 100 * v["ci_lo"], "ci95_hi_pp": 100 * v["ci_hi"],
                                   "p_boot": v["p"], "n": v["n"]})
    write_csv(RES / "statistical_tests.csv", stats_rows)
    _stats_tex(stats_rows)

    # efficiency
    eff = []
    for t in main_tags + ablation_tags():
        real = resolve(t)
        b = bench(real) if real else None
        if not b:
            eff.append({"method": DISPLAY.get(t, t), "status": "missing"})
            continue
        st, trn = param_counts(real)
        gh, n = train_cost(real)
        for bs, r in b["runs"].items():
            eff.append({"method": DISPLAY.get(t, t), "tag": real, "batch": bs, "stored_params": st,
                        "trainable_params": trn, "flops_per_token_analytic": b["flops_per_token"],
                        "ttft_s": r["ttft_s"], "decode_ms_per_token": 1000 * r["decode_s_per_token"],
                        "tokens_per_s": r["tokens_per_s"], "total_s_512p_128g": r["total_s"],
                        "peak_mem_gb": r["peak_mem_gb"], "kv_cache_gb": r["kv_cache_gb"],
                        "weight_storage_gb_bf16": (st or 0) * 2 / 2 ** 30, "train_gpu_hours_per_seed": gh})
    write_csv(RES / "efficiency_results.csv", eff)
    _eff_tex(eff)

    # learning curves
    lc = []
    for p in sorted((ROOT / "runs" / "train").glob("*/train_log.jsonl")):
        for l in open(p):
            r = json.loads(l)
            r.pop("time", None)
            lc.append({"run": p.parent.name, **r})
    write_csv(RES / "learning_curves.csv", lc)

    # per-example predictions (all splits)
    dst = RES / "per_example_predictions"
    dst.mkdir(exist_ok=True)
    for p in EV.glob("*/*/*.jsonl"):
        if ".partial" in p.name:
            continue
        q = dst / p.parent.parent.name / p.parent.name
        q.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, q / p.name)
    figures(tables, split, eff, abl)
    print("results written to", RES)


def ablation_tags():
    return [t for t, s in M.items() if s.get("ablation")]


def _tex_simple(path, rows, cols, caption):
    lines = []
    for r in rows:
        if r.get("status"):
            continue
        vals = []
        for c in cols:
            v = r.get(f"{c}_mean")
            vals.append("--" if v in (None, "missing") else (
                f"{100 * v:.1f}" + (f"$\\pm${100 * r[f'{c}_std']:.1f}" if r.get(f"{c}_seeds", 1) > 1 else "")))
        lines.append(f"{r['method']} & " + " & ".join(vals) + " \\\\")
    head = " & ".join(BENCH_NAME.get(c, "Macro") for c in cols)
    open(path, "w").write(f"\\begin{{table}}[t]\\centering\\small\\caption{{{caption}}}\n\\begin{{tabular}}{{l{'c' * len(cols)}}}"
                          f"\\toprule\nMethod & {head}\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def _spec_tex(rows):
    lines = []
    for r in rows:
        cells = []
        for b in ("GSM8K", "APPS", "MedMCQA"):
            v = r.get(b, "--")
            cells.append("--" if isinstance(v, str) else (f"{v:.3f}" if "NLL" in r["split"] else f"{100 * v:.1f}"))
        lines.append(f"{r['model']} & {r['split']} & " + " & ".join(cells) + " \\\\")
    open(RES / "expert_specialization.tex", "w").write(
        "\\begin{table}[t]\\centering\\small\\caption{Expert specialisation: greedy accuracy (\\%) and teacher-forced "
        "dev NLL (nats/token, lower is better).}\n\\begin{tabular}{llccc}\\toprule\nModel & Split/metric & GSM8K & APPS & "
        "MedMCQA\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def _abl_tex(rows):
    lines = []
    for r in rows:
        cells = [("--" if isinstance(r.get(b), str) or r.get(b) is None else f"{100 * r[b]:.1f}")
                 for b in ("GSM8K", "APPS", "MedMCQA", "macro", "FinQA")]
        lines.append(f"{r['ablation'].replace('_', '-')} & " + " & ".join(cells) + " \\\\")
    open(RES / "ablation_results.tex", "w").write(
        "\\begin{table}[t]\\centering\\small\\caption{Ablations (seed 42, test).}\n\\begin{tabular}{lccccc}\\toprule\n"
        "Variant & GSM8K & APPS & MedMCQA & Macro & FinQA\\\\\\midrule\n" + "\n".join(lines) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")


def _stats_tex(rows):
    lines = [f"{r['comparison'].replace('_', '-')} & {r['domain']} & {r['diff_pp']:+.1f} & [{r['ci95_lo_pp']:+.1f}, "
             f"{r['ci95_hi_pp']:+.1f}] & {r['p_boot']:.3f} \\\\" for r in rows if r["domain"] in ("Macro", "FinQA")]
    open(RES / "statistical_tests.tex", "w").write(
        "\\begin{table}[t]\\centering\\small\\caption{Paired bootstrap (10k resamples over test examples, seed-averaged "
        "correctness): accuracy difference in percentage points.}\n\\begin{tabular}{llrcr}\\toprule\nComparison & Domain & "
        "$\\Delta$ (pp) & 95\\% CI & $p$\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def _eff_tex(rows):
    lines = []
    for r in rows:
        if r.get("status") or str(r.get("batch")) != "16":
            continue
        lines.append(f"{r['method']} & {fmt_params(r['stored_params'])} & {r['flops_per_token_analytic'] / 1e9:.1f} & "
                     f"{r['ttft_s'] * 1000:.0f} & {r['decode_ms_per_token']:.1f} & {r['tokens_per_s']:.0f} & "
                     f"{r['peak_mem_gb']:.1f} & {r['kv_cache_gb']:.2f} & {r['train_gpu_hours_per_seed']:.2f} \\\\")
    open(RES / "efficiency_results.tex", "w").write(
        "\\begin{table*}[t]\\centering\\small\\caption{Inference cost (batch 16, 512-token prompt, 128 generated tokens; "
        "median of 3 after warm-up; shared GPUs) and measured training GPU-hours per seed.}\n"
        "\\begin{tabular}{lrrrrrrrr}\\toprule\nMethod & Stored & GFLOPs/tok & TTFT (ms) & Decode (ms/tok) & Tok/s & Peak "
        "(GB) & KV (GB) & Train GPU-h\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def figures(tables, split, eff, abl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.pdf")
        fig.savefig(FIG / f"{name}.png", dpi=200)
        plt.close(fig)

    # 1 accuracy comparison
    tags = [t for t in tables if "macro" in tables[t]]
    if tags:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        x = np.arange(len(tags))
        wd = 0.2
        for i, d in enumerate(DOMS + ["macro"]):
            m = [100 * tables[t][d]["mean"] for t in tags]
            e = [100 * (tables[t][d]["std"] if not math.isnan(tables[t][d]["std"]) else 0) for t in tags]
            ax.bar(x + (i - 1.5) * wd, m, wd, yerr=e, label=BENCH_NAME.get(d, "Macro"), capsize=1.5,
                   color=["#4C78A8", "#F58518", "#54A24B", "#333333"][i])
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY[t].split(" ", 1)[0] if t != "OURS" else "Ours" for t in tags], rotation=0)
        ax.set_ylabel("greedy accuracy (%)")
        ax.legend(ncol=4, frameon=False, loc="upper left")
        save(fig, "accuracy_comparison")
    # 2 accuracy vs inference compute
    pts = [(r, tables.get(next((t for t in tables if resolve(t) == r["tag"]), None))) for r in eff
           if not r.get("status") and str(r.get("batch")) == "16"]
    pts = [(r, A) for r, A in pts if A and "macro" in A]
    if pts:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
        for r, A in pts:
            for ax, key, lab in ((axs[0], "flops_per_token_analytic", "analytic GFLOPs / token"),
                                 (axs[1], "tokens_per_s", "measured tokens/s (bs 16)")):
                xv = r[key] / (1e9 if key.startswith("flops") else 1)
                ax.scatter(xv, 100 * A["macro"]["mean"], color="#D62728" if r["tag"].startswith(("DMES", "OURS")) or
                           "ours" in r["method"].lower() else "#4C78A8", s=18)
                ax.annotate(r["method"].split(" ")[0], (xv, 100 * A["macro"]["mean"]), fontsize=6, xytext=(2, 2),
                            textcoords="offset points")
                ax.set_xlabel(lab)
        axs[0].set_ylabel("macro accuracy (%)")
        axs[0].set_xscale("log")
        save(fig, "accuracy_vs_compute")
    # 3 router training curves
    curves = {}
    for p in sorted((ROOT / "runs" / "train").glob("*_s*/train_log.jsonl")):
        name = p.parent.name
        if not (name.startswith("DMES") or name.startswith("OURS") or name.startswith("A")):
            continue
        rs = [json.loads(l) for l in open(p)]
        curves[name] = rs
    if curves:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
        for name, rs in curves.items():
            tr = [(r["step"], r["loss"]) for r in rs if "loss" in r]
            dv = [(r["step"], r["dev_nll_macro"]) for r in rs if "dev_nll_macro" in r and not r.get("final")]
            if tr:
                s, l = zip(*tr)
                k = 10
                sm = np.convolve(l, np.ones(k) / k, mode="valid")
                axs[0].plot(s[k - 1:], sm, lw=1, label=name)
            if dv:
                s, l = zip(*dv)
                axs[1].plot(s, l, marker="o", ms=2, lw=1, label=name)
        axs[0].set_title("train loss (10-step moving avg)")
        axs[1].set_title("dev NLL (macro, subset)")
        for a in axs:
            a.set_xlabel("optimizer step")
        axs[1].legend(fontsize=5, frameon=False)
        save(fig, "router_training_curves")
    # 4/5 router weights
    for fn, xk, name in (("router_weights_by_layer.csv", "layer", "router_weights_by_domain_layer"),
                         ("router_weights_by_position.csv", "gen_pos_bin_start", "router_weights_by_position")):
        p = RES / fn
        if not p.exists():
            continue
        import pandas as pd
        df = pd.read_csv(p)
        if "phase" in df:
            df = df[df.phase == "generated"]
        wcols = [c for c in df.columns if c.startswith("w_")]
        doms = list(dict.fromkeys(df.domain))
        fig, axs = plt.subplots(1, len(doms), figsize=(3 * len(doms), 2.8), sharey=True)
        for ax, d in zip(np.atleast_1d(axs), doms):
            sub = df[df.domain == d]
            if xk == "layer":
                bottom = np.zeros(len(sub))
                for c, col in zip(wcols, ["#BBBBBB", "#4C78A8", "#F58518", "#54A24B"]):
                    ax.bar(sub[xk].astype(str), sub[c], bottom=bottom, color=col, label=c[2:])
                    bottom += sub[c].values
            else:
                for li in sorted(set(sub.layer)):
                    s2 = sub[sub.layer == li]
                    for c, col in zip(wcols, ["#BBBBBB", "#4C78A8", "#F58518", "#54A24B"]):
                        ax.plot(s2[xk], s2[c], color=col, lw=1, alpha=0.4 + 0.2 * (li - min(sub.layer)),
                                label=f"{c[2:]} L{li}" if d == doms[0] else None)
            ax.set_title(BENCH_NAME.get(d, d))
            ax.set_xlabel("intervention layer" if xk == "layer" else "generated token position")
        np.atleast_1d(axs)[0].set_ylabel("mean router weight")
        np.atleast_1d(axs)[0].legend(fontsize=5, frameon=False)
        save(fig, name)
    # 6 expert removal & 7 static vs dynamic
    ab = {r["ablation"]: r for r in abl}
    if "OURS (seed 42)" in ab:
        for name, keys in (("expert_removal_effects", ["OURS (seed 42)", "A6_no_math", "A6_no_code", "A6_no_med"]),
                           ("static_vs_dynamic", ["OURS (seed 42)", "A3_static", "A7_shuffle", "A1_uniform", "A8_prompt_only",
                                                   "A2_raw"])):
            keys = [k for k in keys if k in ab]
            fig, ax = plt.subplots(figsize=(1.4 * len(keys) + 2, 3))
            x = np.arange(len(keys))
            for i, b in enumerate(["GSM8K", "APPS", "MedMCQA", "FinQA"]):
                v = [100 * ab[k][b] if not isinstance(ab[k].get(b), str) and ab[k].get(b) is not None else np.nan for k in keys]
                ax.bar(x + (i - 1.5) * 0.2, v, 0.2, label=b, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"][i])
            ax.set_xticks(x)
            ax.set_xticklabels([k.replace(" (seed 42)", "") for k in keys], fontsize=7)
            ax.set_ylabel("accuracy (%)")
            ax.legend(ncol=4, fontsize=6, frameon=False)
            save(fig, name)


if __name__ == "__main__":
    main()
