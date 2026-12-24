"""Answer extraction + scoring. One function per benchmark; identical for every method.

GSM8K   : number after the first '####' (fallback: last number in the text; flagged `no_marker`).
          Normalisation: strip ',', '$', '%', trailing '.'; compare as exact rational value (float equality
          after rounding to 6 decimals).
FinQA   : same extraction. Gold = official `exe_ans` (program execution result). Normalised numeric answer
          accuracy (documented, NOT official program accuracy): correct iff |c-gold| <= 0.01*|gold| + 1e-4 for
          c in {pred, pred/100, pred*100} (1% relative tolerance absorbs rounding; x100 absorbs the percent
          vs fraction ambiguity; e.g. gold 0.09864 vs '9.86%'). Gold 'yes'/'no' answers compared as strings.
MedMCQA : letter from the first 'Answer: X'; invalid if absent.
APPS    : code = text before the first ``` fence; Pass@1 = all official test cases pass (sandboxed).
"""
import re

NUM = r"-?\d[\d,]*\.?\d*(?:e-?\d+)?"


def _to_float(s):
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_number(text: str):
    """returns (value|None, flags)"""
    flags = {}
    m = re.search(r"####\s*([^\n]*)", text)
    if m:
        nums = re.findall(NUM, m.group(1))
        if nums:
            return _to_float(nums[0]), flags
        flags["marker_without_number"] = True
    else:
        flags["no_marker"] = True
    nums = re.findall(NUM, text)
    if nums:
        return _to_float(nums[-1]), flags
    flags["invalid"] = True
    return None, flags


def score_gsm8k(text, gold):
    v, fl = extract_number(text)
    ok = v is not None and round(v, 6) == round(float(gold), 6)
    return {"correct": bool(ok), "pred": v, **fl}


def score_finqa(text, gold):
    if isinstance(gold, str):
        g = gold.strip().lower()
        if g in ("yes", "no"):
            m = re.search(r"####\s*([^\n]*)", text)
            seg = (m.group(1) if m else text).lower()
            hit = re.findall(r"\b(yes|no)\b", seg)
            return {"correct": bool(hit) and hit[0] == g, "pred": hit[0] if hit else None,
                    **({} if hit else {"invalid": True})}
        gold = _to_float(g)
    v, fl = extract_number(text)
    if v is None or gold is None:
        return {"correct": False, "pred": v, **fl}
    tol = 1e-2 * abs(gold) + 1e-4          # 1% relative tolerance (rounding of reported answers)
    ok = any(abs(c - gold) <= tol for c in (v, v / 100.0, v * 100.0))
    return {"correct": bool(ok), "pred": v, **fl}


def score_medmcqa(text, gold):
    m = re.search(r"Answer:\s*\(?([A-D])\b", text)
    if not m:
        return {"correct": False, "pred": None, "invalid": True}
    return {"correct": m.group(1) == gold, "pred": m.group(1)}


def extract_code(text):
    return text.split("```")[0]


def score(domain, text, rec, apps_result=None):
    if domain == "math":
        return score_gsm8k(text, rec["gold"])
    if domain == "finqa":
        return score_finqa(text, rec["gold"])
    if domain == "med":
        return score_medmcqa(text, rec["gold"])
    if domain == "code":
        r = apps_result or {}
        return {"correct": bool(r.get("passed")), "exec_status": r.get("status"),
                **({"invalid": True} if not extract_code(text).strip() else {})}
    raise ValueError(domain)
