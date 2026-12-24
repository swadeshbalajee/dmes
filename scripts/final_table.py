"""Final paper tables for the round-2 frozen method (OURS2 = prompt-only DMES, layers 19-21, prompt routing).

Splits: `fresh` (never-seen confirmation set, primary) and `test` (original test; observed at end of round 1).
Writes results/final/*.csv and results/final/final_tables.md. Reuses make_results helpers (no imputation).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results as mr  # noqa: E402

ROOT = mr.ROOT
OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)
FR = json.load(open(ROOT / "configs" / "frozen_method_r2.json"))
mr.M["OURS2"] = FR["config"]
for t in ["R2A_raw", "R2A_static", "R2A_single"]:
    mr.M.setdefault(t, {"trained": True})
mr.SEEDS = [42, 123, 456]

# seeds_for: OURS2 has 3 seeds; R2A ablations are seed-42 only
_orig = mr.seeds_for
mr.seeds_for = lambda t: [42] if t.startswith("R2A_") else ([42, 123, 456] if t == "OURS2" else _orig(t))

R = mr.resolve
BASE = ["B0_base", "B1_math", "B2_code", "B3_med", "B4_mt1p5b", "B7_oracle", "B17_prompt_router", "B8",
        "B15_uniform_prob", "B16_learned_prob", "B18_final_mix"]
LIT = ["B9_mixie", "B10", "B11", "B12", "B13_calm", "B14_nmusk_sft"]
REF7B = ["B5_base7b", "B6_mt7b"]
NAME = dict(mr.DISPLAY)
NAME.update({"OURS": "DMES round 1 (full-sequence steering)", "OURS2": "**DMES-PO (ours, final)**",
             "B8": "B8 Task arithmetic (merge)"})
ABL = [("OURS2", "Full method (seed 42)"), ("R2A_uniform", "Uniform weights, no training"),
       ("R2A_raw", "Interpolate raw expert states (no differences)"), ("R2A_static", "Static mean deltas (not input-specific)"),
       ("R2A_single", "Single layer (20) instead of 19-21"), ("R2A_no_math", "Drop math expert"),
       ("R2A_no_code", "Drop code expert"), ("R2A_no_med", "Drop med expert"),
       ("A8_prompt_only", "Round-1 router, prompt-only at inference (no retrain)")]


def f(x, s=None):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{100*x:.1f}" + ("" if s is None or np.isnan(s) else f" ± {100*s:.1f}")


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


md = ["# Final results: DMES-PO (prompt-only dynamic multi-expert activation steering)\n",
      "Backbone Qwen2.5-1.5B; experts = frozen math/code/med LoRAs; greedy decoding, identical prompts and budgets for "
      "all methods. Accuracy %, mean ± std over seeds 42/123/456 for trained methods (single run for deterministic "
      "untrained methods). Macro = mean of GSM8K, APPS, MedMCQA. FinQA = held-out domain (no expert, not in training).\n",
      "**Fresh** = 1,614 never-used examples (500 GSM8K / 114 APPS / 500 MedMCQA / 500 FinQA, decontaminated) built after "
      "round 1; it is the clean confirmation set. **Test** = original test sets, already observed once at the end of "
      "round 1 (method choice in round 2 used dev only).\n"]
rows_csv = []
for split in ["fresh", "test"]:
    md.append(f"\n## Table 1{'a' if split == 'fresh' else 'b'}: main results, {split} split\n")
    md.append("| Method | Seeds | GSM8K | APPS | MedMCQA | **Macro** | FinQA (held-out) |")
    md.append("|---|---|---|---|---|---|---|")
    groups = [("*Single models*", BASE[:5]), ("*Routing / output & weight combination*", BASE[5:]),
              ("*Literature baselines (adapted to shared experts)*", LIT), ("*Ours*", ["OURS", "OURS2"]),
              ("*Larger-model reference (not a 1.5B competitor)*", REF7B)]
    best = {}
    tabs = {}
    for _, tags in groups:
        for t in tags:
            tabs[t] = mr.acc_table(R(t), split)
    for k in mr.DOMS + ["macro", "finqa"]:
        cand = [tabs[t][k]["mean"] for t in tabs if t not in REF7B and k in tabs[t]]
        best[k] = max(cand) if cand else None
    for gname, tags in groups:
        md.append(f"| {gname} | | | | | | |")
        for t in tags:
            a = tabs[t]
            cells = []
            for k in mr.DOMS + ["macro", "finqa"]:
                if k not in a:
                    cells.append("–"); continue
                s = f(a[k]["mean"], a[k].get("std"))
                if t not in REF7B and best[k] is not None and abs(a[k]["mean"] - best[k]) < 1e-9:
                    s = f"**{s}**"
                cells.append(s)
            sd = a.get("macro", {}).get("seeds", "–")
            md.append(f"| {NAME.get(t, t)} | {sd} | " + " | ".join(cells) + " |")
            rows_csv.append({"split": split, "method": t, "resolved": R(t), "seeds": sd,
                             **{k: (round(100 * a[k]["mean"], 2) if k in a else "") for k in mr.DOMS + ["macro", "finqa"]},
                             **{k + "_std": (round(100 * a[k]["std"], 2) if k in a and not np.isnan(a[k].get("std", np.nan)) else "")
                                for k in mr.DOMS + ["macro", "finqa"]}})
    md.append("\nBold = best among 1.5B methods (7B rows excluded).")
mr.write_csv(OUT / "main_results.csv", rows_csv)

# ---------------- significance ----------------
md.append("\n## Table 2: DMES-PO vs each 1.5B baseline (paired bootstrap, 10k resamples)\n")
md.append("Difference in macro accuracy (pp), paired over examples using seed-averaged correctness; 95% CI; two-sided "
          "p; Holm-corrected over the 18 comparisons per split.\n")
md.append("| Baseline | Fresh Δ macro [95% CI] | p (Holm) | Test Δ macro [95% CI] | p (Holm) |")
md.append("|---|---|---|---|---|")
comp = BASE + LIT + ["OURS"]
sig = {}
for split in ["fresh", "test"]:
    res = {t: mr.paired_bootstrap("OURS2", R(t), split).get("macro") for t in comp}
    ps = np.array([res[t]["p"] for t in comp])
    adj = holm(ps)
    sig[split] = {t: (res[t], adj[i]) for i, t in enumerate(comp)}
stat_rows = []
for t in comp:
    cells = []
    for split in ["fresh", "test"]:
        r, pa = sig[split][t]
        cells += [f"{100*r['diff']:+.1f} [{100*r['ci_lo']:+.1f}, {100*r['ci_hi']:+.1f}]",
                  ("<0.001" if pa < 1e-3 else f"{pa:.3f}") + (" ✓" if pa < 0.05 else "")]
        stat_rows.append({"split": split, "baseline": t, "diff_pp": round(100 * r["diff"], 2),
                          "ci_lo": round(100 * r["ci_lo"], 2), "ci_hi": round(100 * r["ci_hi"], 2),
                          "p": r["p"], "p_holm": pa})
    md.append(f"| {NAME.get(t, t)} | " + " | ".join(cells) + " |")
mr.write_csv(OUT / "significance.csv", stat_rows)
md.append("\n✓ = significant at 0.05 after Holm correction. For reference, vs 7B: ")
for t in REF7B:
    for split in ["fresh", "test"]:
        r = mr.paired_bootstrap("OURS2", t, split)["macro"]
        md[-1] += f"{NAME[t]} {split} {100*r['diff']:+.1f} pp; "

# per-domain significance vs the two strongest baselines
md.append("\n### Per-domain differences vs the strongest baselines (fresh)\n")
md.append("| Baseline | GSM8K Δ [CI] | APPS Δ [CI] | MedMCQA Δ [CI] | FinQA Δ [CI] |")
md.append("|---|---|---|---|---|")
for t in ["B9_mixie", "B4_mt1p5b", "B13_calm", "B14_nmusk_sft"]:
    r = mr.paired_bootstrap("OURS2", R(t), "fresh")
    md.append(f"| {NAME[t]} | " + " | ".join(
        f"{100*r[d]['diff']:+.1f} [{100*r[d]['ci_lo']:+.1f}, {100*r[d]['ci_hi']:+.1f}]" for d in mr.DOMS + ["finqa"]) + " |")

# ---------------- ablations ----------------
md.append("\n## Table 3: ablations (seed 42; full method row is its seed-42 run for a like-for-like comparison)\n")
md.append("| Variant | Fresh GSM8K | APPS | MedMCQA | **Macro** | Test macro | Δ fresh macro vs full |")
md.append("|---|---|---|---|---|---|---|")
abl_rows = []
saved = mr.seeds_for
mr.seeds_for = lambda t: [42]
full = mr.acc_table("OURS2", "fresh")["macro"]["mean"]
for t, desc in ABL:
    a, b = mr.acc_table(t, "fresh"), mr.acc_table(t, "test")
    if "macro" not in a:
        md.append(f"| {desc} | – | – | – | – (not run on fresh) | {f(b['macro']['mean'])} | – |"); continue
    d = a["macro"]["mean"] - full
    md.append(f"| {desc} | {f(a['math']['mean'])} | {f(a['code']['mean'])} | {f(a['med']['mean'])} | "
              f"{f(a['macro']['mean'])} | {f(b['macro']['mean'])} | {'–' if t == 'OURS2' else f'{100*d:+.1f}'} |")
    abl_rows.append({"tag": t, "desc": desc, **{f"fresh_{k}": round(100 * a[k]["mean"], 2) for k in mr.DOMS + ["macro"]},
                     "test_macro": round(100 * b["macro"]["mean"], 2)})
mr.seeds_for = saved
mr.write_csv(OUT / "ablations.csv", abl_rows)

# ---------------- efficiency ----------------
md.append("\n## Table 4: efficiency (A100-80GB, prompt 512 + 128 generated tokens, greedy, measured)\n")
md.append("| Method | Trainable params | TTFT bs1 (s) | Decode ms/token bs1 | Throughput bs16 (tok/s) | Peak mem bs16 (GB) |")
md.append("|---|---|---|---|---|---|")
eff_rows = []
for t in ["B0_base", "B4_mt1p5b", "B9_mixie", "B13_calm", "B14_nmusk_sft", "B12", "OURS", "OURS2", "B5_base7b"]:
    b = mr.bench(R(t))
    if b is None:
        continue
    r1, r16 = b["runs"].get("1", {}), b["runs"].get("16", {})
    tp = b.get("trainable_params", 0)
    md.append(f"| {NAME.get(t, t)} | {mr.fmt_params(tp) if tp else '0'} | {r1.get('ttft_s', float('nan')):.3f} | "
              f"{1000*r1.get('decode_s_per_token', float('nan')):.1f} | {r16.get('tokens_per_s', float('nan')):.0f} | "
              f"{r16.get('peak_mem_gb', float('nan')):.1f} |")
    eff_rows.append({"method": t, "trainable": tp, "ttft_bs1": r1.get("ttft_s"),
                     "decode_ms_bs1": 1000 * r1.get("decode_s_per_token", np.nan),
                     "tok_s_bs16": r16.get("tokens_per_s"), "peak_gb_bs16": r16.get("peak_mem_gb")})
mr.write_csv(OUT / "efficiency.csv", eff_rows)

# ---------------- dev selection ----------------
md.append("\n## Table 5: round-2 dev selection (seed 42, 200 dev examples per domain; selection = max dev macro)\n")
md.append("| Candidate | Steering at decode | Layers | Routing | GSM8K | APPS | MedMCQA | Macro |")
md.append("|---|---|---|---|---|---|---|---|")
dev = FR["selection"]["dev"]
for t, v in sorted(dev.items(), key=lambda kv: -kv[1]["macro"]):
    c = mr.M.get(t, {}).get("args", {})
    dec = ("none (prompt-only)" if c.get("prompt_only") else
           f"decay τ={c['decode_tau']}" if c.get("decode_tau") else "full")
    if c.get("norm_preserve"):
        dec += " + norm-preserve"
    extra = " shared" if c.get("shared") else (" +learned scale" if c.get("learn_scale") else "")
    star = " ← selected" if t == FR["chosen_dev_tag"] else ""
    md.append(f"| {t}{star} | {dec} | {c.get('layers')} | {c.get('routing')}{extra} | {f(v['math'])} | "
              f"{f(v['code'])} | {f(v['med'])} | {f(v['macro'])} |")

(OUT / "final_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
