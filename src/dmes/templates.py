"""Prompt / completion templates. Identical for every method and every model.

Each record produced by data_prep has: uid, domain, prompt, completion (training only), plus gold fields.
Completions never contain the EOS token; it is appended by the tokenisation code.
"""
import re

MATH_HDR = ('Solve the following math word problem. Reason step by step and write the final answer '
            'after "####".\n\n')
CODE_HDR = 'Solve the following programming problem in Python 3. '
MED_HDR = ('Answer the following medical multiple-choice question. Give a brief explanation, then write '
           'the final answer as "Answer: <letter>".\n\n')
FINQA_HDR = ('Read the following excerpt from a financial report and answer the question. Reason step by '
             'step and write the final numerical answer after "####".\n\n')
LETTERS = "ABCD"


def clean_gsm8k_solution(ans: str):
    body, final = ans.split("####")
    body = re.sub(r"<<[^<>]*>>", "", body).strip()
    final = final.strip().replace(",", "")
    return body, final


def math_prompt(q: str) -> str:
    return f"{MATH_HDR}Problem: {q.strip()}\n\nSolution:\n"


def math_completion(body: str, final: str) -> str:
    return f"{body}\n#### {final}"


def code_prompt(q: str, starter: str, call_based: bool) -> str:
    if call_based:
        fmt = ("Implement the function in the starter code; it will be called directly with the test "
               "arguments (do not read from standard input).")
        starter_block = f"Starter code:\n```python\n{starter.rstrip()}\n```\n\n"
    else:
        fmt = "Your program must read from standard input and write to standard output."
        starter_block = ""
    return f"{CODE_HDR}{fmt}\n\nProblem:\n{q.strip()}\n\n{starter_block}Solution:\n```python\n"


def code_completion(code: str) -> str:
    return f"{code.strip()}\n```"


def med_prompt(q: str, opts) -> str:
    o = "\n".join(f"{LETTERS[i]}. {str(x).strip()}" for i, x in enumerate(opts))
    return f"{MED_HDR}Question: {q.strip()}\n{o}\n\nExplanation:"


def med_completion(exp: str, cop: int) -> str:
    return f" {exp.strip()}\nAnswer: {LETTERS[cop]}"


def finqa_table(table) -> str:
    return "\n".join(" | ".join(str(c).strip() for c in row) for row in table)


def finqa_prompt(pre, table, post, q) -> str:
    pre_t = " ".join(s.strip() for s in pre if s.strip() and s.strip() != ".")
    post_t = " ".join(s.strip() for s in post if s.strip() and s.strip() != ".")
    return f"{FINQA_HDR}{pre_t}\n\n{finqa_table(table)}\n\n{post_t}\n\nQuestion: {q.strip()}\n\nSolution:\n"


# ---- stop rules (applied identically to every method) -------------------------------------------
def stop_hit(domain: str, text: str) -> bool:
    """True once the generated text contains a complete answer for the benchmark's format."""
    if domain in ("math", "finqa"):
        if re.search(r"####[^\n]*\S[^\n]*\n", text):
            return True
        return "\n\nProblem:" in text or "\n\nQuestion:" in text
    if domain == "code":
        return "```" in text
    if domain == "med":
        return re.search(r"Answer:\s*\(?[A-D]\b", text) is not None
    raise ValueError(domain)
