"""Correctness tests for the shared engine and the proposed method (spec section 12)."""
import copy
import json

import pytest
import torch

from dmes.common import collate_right, tokenize_example
from dmes.engine import KVCache, Stream, run_receiver, run_source_pass
from dmes.generate import generate_batch
from dmes.methods.base import SingleModel
from dmes.methods.dmes import DMES

PROMPTS = ["Solve: what is 17 times 23? Explain step by step.", "def fib(n):\n    # return the n-th Fibonacci",
           "Question: which nerve supplies the deltoid muscle?"]


def batch_of(tok, texts, stack, completions=None):
    recs = []
    for i, t in enumerate(texts):
        recs.append({"prompt": t, "completion": (completions or [" answer is fine."] * len(texts))[i],
                     "domain": ["math", "code", "med"][i % 3], "uid": f"t{i}"})
    exs = [tokenize_example(tok, r) for r in recs]
    return collate_right(exs, tok.eos_token_id, stack.device), recs


def hf_logits(stack, b, peft_path=None):
    m = stack.hf
    with torch.no_grad():
        return m(input_ids=b["input_ids"], attention_mask=b["valid"].long(), position_ids=b["pos"]).logits.float()


def test_engine_matches_hf(tok):
    """fp32: our functional layer implementation reproduces HF Qwen2 exactly (up to fp32 rounding)."""
    from dmes.engine import load_stack
    from dmes.paths import SMALL
    st32 = load_stack(SMALL, dtype=torch.float32)
    b, _ = batch_of(tok, PROMPTS, st32)
    with torch.no_grad():
        h = run_receiver(st32, None, input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"])
        ours = st32.logits(h).float()
    ref = hf_logits(st32, b)
    v = b["valid"]
    assert (ours - ref)[v].abs().max() < 2e-3
    del st32
    torch.cuda.empty_cache()


def test_lora_matches_peft(stack_and_adapters, tok):
    from peft import PeftModel
    stack, paths = stack_and_adapters
    b, _ = batch_of(tok, PROMPTS, stack)
    with torch.no_grad():
        h = run_receiver(stack, "math", input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"])
        ours = stack.logits(h).float().log_softmax(-1)
        # PEFT reference on an unwrapped copy of the base
        from transformers import AutoModelForCausalLM
        from dmes.paths import SMALL, snapshot
        base = AutoModelForCausalLM.from_pretrained(snapshot(SMALL), dtype=torch.bfloat16).cuda()
        pm = PeftModel.from_pretrained(base, str(paths["math"])).eval()
        ref = pm(input_ids=b["input_ids"], attention_mask=b["valid"].long(), position_ids=b["pos"]).logits.float().log_softmax(-1)
        base_only = run_receiver(stack, None, input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"])
        base_lp = stack.logits(base_only).float().log_softmax(-1)
    v = b["valid"]
    d_ours_ref = (ours - ref)[v].abs().mean()
    d_base_ref = (base_lp - ref)[v].abs().mean()
    assert d_ours_ref < 0.25 * d_base_ref, (d_ours_ref, d_base_ref)
    del pm, base
    torch.cuda.empty_cache()


def test_experts_independent(stack_and_adapters, tok):
    """(i) adapter weights are distinct objects with different values; (ii) running an expert inside a mixed
    multi-stream batch gives exactly the same states as running it alone."""
    stack, _ = stack_and_adapters
    mod = stack.layers[3].self_attn.q_proj
    A = {n: mod.adapters[f"{n}__A"] for n in ("math", "code", "med")}
    assert A["math"].data_ptr() != A["code"].data_ptr() != A["med"].data_ptr()
    assert not torch.equal(A["math"], A["code"])
    b, _ = batch_of(tok, PROMPTS, stack)
    with torch.no_grad():
        multi = run_source_pass(stack, [Stream("ref", None, 15), Stream("math", "math", 15), Stream("code", "code", 15),
                                        Stream("med", "med", 15)], input_ids=b["input_ids"], pos=b["pos"],
                                key_valid=b["valid"], keep_layers=[14])
        for e in ("math", "code", "med", None):
            alone = run_receiver(stack, e, input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"], end=15)
            v = b["valid"]
            x, y = multi[(e or "ref", 14)].float()[v], alone.float()[v]
            assert (x - y).norm() / y.norm() < 1e-2          # bf16 batched-vs-single rounding; exactness: fp32 test
        # and expert states really differ from each other / from the reference
        for e in ("math", "code", "med"):
            x, y = multi[(e, 14)].float()[v], multi[("ref", 14)].float()[v]
            assert (x - y).norm() / y.norm() > 5e-3


def test_multistream_exact_fp32(stack_and_adapters, tok):
    """fp32: an expert computed inside the mixed multi-stream batch == the expert computed alone (exact)."""
    from dmes.engine import load_stack
    from dmes.paths import SMALL
    _, paths = stack_and_adapters
    st = load_stack(SMALL, dtype=torch.float32)
    for n in ("math", "code", "med"):
        st.load_peft_adapter(n, paths[n])
    b, _ = batch_of(tok, PROMPTS, st)
    v = b["valid"]
    with torch.no_grad():
        multi = run_source_pass(st, [Stream("ref", None, 15)] + [Stream(e, e, 15) for e in ("math", "code", "med")],
                                input_ids=b["input_ids"], pos=b["pos"], key_valid=v, keep_layers=[14])
        for e in ("math", "code", "med", None):
            alone = run_receiver(st, e, input_ids=b["input_ids"], pos=b["pos"], key_valid=v, end=15)
            x, y = multi[(e or "ref", 14)][v], alone[v]
            assert (x - y).norm() / y.norm() < 1e-5
    del st
    torch.cuda.empty_cache()


def test_zero_delta_and_forced_gate(stack32, tok):
    """fp32 so that equality is not obscured by bf16 batched-matmul rounding."""
    stack = stack32
    b, _ = batch_of(tok, PROMPTS, stack)
    v = b["valid"]
    with torch.no_grad():
        base = stack.logits(run_receiver(stack, None, input_ids=b["input_ids"], pos=b["pos"], key_valid=v))
    # identical expert/base states -> exactly zero deltas -> base logits regardless of router
    m = DMES(stack, experts=("zero", "zero", "zero")).cuda()
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([-5.0, 3.0, 3.0, 3.0], device="cuda")   # route AWAY from the gate
        src = run_source_pass(stack, m.streams(), input_ids=b["input_ids"], pos=b["pos"], key_valid=v,
                              keep_layers=m.layers)
        for l in m.layers:
            assert torch.count_nonzero(src[("zero", l)] - src[("ref", l)]) == 0
        out = stack.logits(m.tf_final_hidden(b))
    assert (out - base)[v].abs().max() < 1e-3
    # forced no-steering gate with real (non-zero) experts -> base logits
    m = DMES(stack).cuda()
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias[0] = 1e4
        out = stack.logits(m.tf_final_hidden(b))
        # sanity: with steering ON the logits do change
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([-5.0, 3.0, 3.0, 3.0], device="cuda")
        out_on = stack.logits(m.tf_final_hidden(b))
    assert (out - base)[v].abs().max() < 1e-3
    assert (out_on - base)[v].abs().max() > 1e-1


def test_router_weights_sum_and_layers(stack_and_adapters, tok):
    stack, _ = stack_and_adapters
    b, _ = batch_of(tok, PROMPTS, stack)
    m = DMES(stack).cuda()
    m.weight_log = []
    touched = []
    orig = m.apply

    def spy(l, h, d, raw, w):
        out = orig(l, h, d, raw, w)
        if not torch.equal(out, h):
            touched.append(l)
        return out
    m.apply = spy
    with torch.no_grad():
        m.tf_final_hidden(b)
    for l, w, _ in m.weight_log:
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
        assert (w >= 0).all()
    assert sorted(set(touched)) == [12, 13, 14]
    assert sorted({l for l, _, _ in m.weight_log}) == [12, 13, 14]


def test_reference_unsteered(stack32, tok):
    """The reference stream equals the plain base model at every intervention layer while steering is ON,
    and is bit-identical whatever the router does (it never receives interventions)."""
    stack = stack32
    b, _ = batch_of(tok, PROMPTS, stack)
    v = b["valid"]
    import dmes.methods.dmes as mod
    orig = mod.run_source_pass

    def capture(m):
        cap = {}

        def spy(*a, **k):
            out = orig(*a, **k)
            cap.update(out)
            return out
        mod.run_source_pass = spy
        try:
            with torch.no_grad():
                h = m.tf_final_hidden(b)
        finally:
            mod.run_source_pass = orig
        return cap, h
    m = DMES(stack).cuda()
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([-5.0, 3.0, 3.0, 3.0], device="cuda")
    cap_on, h_on = capture(m)
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([1e4, 0.0, 0.0, 0.0], device="cuda")
    cap_off, h_off = capture(m)
    assert not torch.allclose(h_on, h_off)
    with torch.no_grad():
        for l in m.layers:
            assert torch.equal(cap_on[("ref", l)], cap_off[("ref", l)])
            plain = run_receiver(stack, None, input_ids=b["input_ids"], pos=b["pos"], key_valid=v, end=l + 1)
            x, y = cap_on[("ref", l)][v], plain[v]
            assert (x - y).norm() / y.norm() < 1e-5


def test_router_grads_and_frozen(stack_and_adapters, tok):
    stack, _ = stack_and_adapters
    b, _ = batch_of(tok, PROMPTS, stack)
    m = DMES(stack).cuda()
    frozen_before = {n: p.detach().clone() for n, p in stack.named_parameters() if "layers.13." in n or "embed" in n}
    opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-2)
    loss, _ = m.loss(b, {"math": 1e-2, "code": 1e-2, "med": 1e-2})
    loss.backward()
    for l, r in m.routers.items():
        for p in r.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, l
    assert all(p.grad is None for p in stack.parameters())
    assert all(not p.requires_grad for p in stack.parameters())
    opt.step()
    for n, p in stack.named_parameters():
        if n in frozen_before:
            assert torch.equal(p, frozen_before[n])


def test_no_future_access(stack_and_adapters, tok):
    stack, _ = stack_and_adapters
    b, _ = batch_of(tok, PROMPTS, stack)
    m = DMES(stack).cuda()
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([0.0, 1.0, 1.0, 1.0], device="cuda")
        h1 = m.tf_final_hidden(b)
        b2 = copy.copy(b)
        ids = b["input_ids"].clone()
        t = 6
        ids[:, t + 1:] = (ids[:, t + 1:] + 1234) % 150000
        b2["input_ids"] = ids
        h2 = m.tf_final_hidden(b2)
    assert torch.equal(h1[:, :t + 1], h2[:, :t + 1])
    assert not torch.equal(h1[:, t + 1:], h2[:, t + 1:])


@pytest.mark.parametrize("routing", ["token", "prompt"])
def test_incremental_equals_full_prefix(stack_and_adapters, tok, routing):
    stack, _ = stack_and_adapters
    m = DMES(stack, routing=routing).cuda()
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([0.0, 1.0, 1.0, 1.0], device="cuda")
    recs = [{"prompt": p, "domain": "math", "uid": f"x{i}"} for i, p in enumerate(PROMPTS)]
    a, _ = generate_batch(m, tok, recs, "math", 24, use_cache=True)
    c, _ = generate_batch(m, tok, recs, "math", 24, use_cache=False)
    agree = sum(x["gen_ids"] == y["gen_ids"] for x, y in zip(a, c))
    # bf16 kernels differ between incremental and full-prefix shapes; require exact match on most rows and
    # identical first 8 tokens everywhere
    assert agree >= len(recs) - 1, [(x["text"], y["text"]) for x, y in zip(a, c)]
    assert all(x["gen_ids"][:8] == y["gen_ids"][:8] for x, y in zip(a, c))


def test_cached_vs_uncached_deltas(stack32, tok):
    """activation differences computed incrementally with KV caches == differences from a full forward (fp32:
    in bf16 a delta is a small difference of two large residuals, so rounding dominates the comparison)."""
    stack = stack32
    b, _ = batch_of(tok, PROMPTS[:1], stack)
    ids, pos, kv = b["input_ids"], b["pos"], b["valid"]
    T = ids.shape[1]
    st = [Stream("ref", None, 15), Stream("math", "math", 15)]
    with torch.no_grad():
        full = run_source_pass(stack, st, input_ids=ids, pos=pos, key_valid=kv, keep_layers=[12, 14])
        cache = KVCache()
        P = T - 5
        inc = run_source_pass(stack, st, input_ids=ids[:, :P], pos=pos[:, :P], key_valid=kv[:, :P],
                              keep_layers=[12, 14], cache=cache, write_at=0, maxlen=T)
        steps = [inc]
        for t in range(P, T):
            steps.append(run_source_pass(stack, st, input_ids=ids[:, t:t + 1], pos=pos[:, t:t + 1],
                                         key_valid=kv[:, :t + 1], keep_layers=[12, 14], cache=cache, write_at=t,
                                         maxlen=T))
    for l in (12, 14):
        d_full = full[("math", l)] - full[("ref", l)]
        d_inc = torch.cat([s[("math", l)] - s[("ref", l)] for s in steps], 1)
        rel = (d_full.float() - d_inc.float()).norm() / d_full.float().norm()
        assert rel < 1e-3, rel


def test_single_model_incremental(stack_and_adapters, tok):
    stack, _ = stack_and_adapters
    m = SingleModel(stack, adapter="code")
    recs = [{"prompt": p, "domain": "code", "uid": f"x{i}"} for i, p in enumerate(PROMPTS)]
    a, _ = generate_batch(m, tok, recs, "code", 20, use_cache=True)
    c, _ = generate_batch(m, tok, recs, "code", 20, use_cache=False)
    assert sum(x["gen_ids"] == y["gen_ids"] for x, y in zip(a, c)) >= len(recs) - 1


def test_left_padding_invariance(stack_and_adapters, tok):
    """A prompt decoded alone == the same prompt decoded inside a left-padded batch."""
    stack, _ = stack_and_adapters
    m = DMES(stack).cuda()
    recs = [{"prompt": p, "domain": "med", "uid": f"x{i}"} for i, p in enumerate(PROMPTS)]
    a, _ = generate_batch(m, tok, recs, "med", 16)
    s, _ = generate_batch(m, tok, recs[2:3], "med", 16)
    assert a[2]["gen_ids"][:8] == s[0]["gen_ids"][:8]


def test_merge_is_exact_weight_space_sum(stack32, tok):
    """B8: the concatenated adapter equals Delta W = sum_k c_k * s_k * B_k A_k (actual weight updates, not
    averaged A/B factors), and its forward equals a dense linear with the merged weight."""
    stack = stack32
    coefs = [0.5, 0.25, 1.0]
    stack.add_concat_adapter("mtest", list(zip(("math", "code", "med"), coefs)))
    mod = stack.layers[5].mlp.down_proj
    dW = sum(c * mod.scales[a] * (mod.adapters[f"{a}__B"] @ mod.adapters[f"{a}__A"]) for a, c in
             zip(("math", "code", "med"), coefs))
    cat = mod.scales["mtest"] * mod.adapters["mtest__B"] @ mod.adapters["mtest__A"]
    assert torch.allclose(dW, cat, atol=1e-6)
    naive = sum(c * mod.adapters[f"{a}__B"] for a, c in zip(("math", "code", "med"), coefs)) @ \
        sum(c * mod.adapters[f"{a}__A"] for a, c in zip(("math", "code", "med"), coefs))
    assert not torch.allclose(dW, mod.scales["math"] * naive, atol=1e-4)     # factor averaging is different
    x = torch.randn(3, 5, mod.base.in_features, device="cuda")
    from dmes.engine import lora_segments
    with torch.no_grad(), lora_segments([(0, 3, "mtest")]):
        y = mod(x)
    ref = torch.nn.functional.linear(x, mod.base.weight + dW, mod.base.bias)
    assert (y - ref).abs().max() < 1e-3
    stack.remove_adapter("mtest")


@pytest.mark.parametrize("routing,kw", [("prompt", {"prompt_only": True}), ("token", {"prompt_only": True}),
                                        ("prompt", {"decode_tau": 4.0}), ("token", {"decode_tau": 4.0, "norm_preserve": True}),
                                        ("prompt", {"norm_preserve": True}),
                                        ("prompt", {"prompt_only": True, "learn_scale": True})])
def test_prompt_only_train_matches_generation(stack32, tok, routing, kw):
    """Round 2: with prompt_only steering the teacher-forced training path (response positions unsteered, prompt
    positions steered) must give the same next-token distributions as the cached generation path (steered
    prefill, unsteered decode steps reading the steered prompt KV)."""
    stack = stack32
    b, _ = batch_of(tok, PROMPTS[:1], stack, completions=[" The answer is 391, because 17*23 = 391."])
    ids, pos, kv, lm = b["input_ids"], b["pos"], b["valid"], b["labels_mask"]
    P = int((~lm[0].bool()).sum())
    T = ids.shape[1]
    m = DMES(stack, layers=(19, 20, 21), routing=routing, **kw).cuda()
    with torch.no_grad():
        for r in m.routers.values():
            r.fc2.bias.data = torch.tensor([-2.0, 2.0, 0.5, 0.5], device="cuda")
        tf = torch.log_softmax(stack.logits(m.tf_final_hidden(b)).float(), -1)[0]      # [T, V]
        st = m.init_state(1, T, [{"domain": "math", "uid": "x"}], "math")
        st["prompt_len"] = P
        gen = [m.step(st, ids[:, :P], pos[:, :P], kv[:, :P], 0, T, True)[0]]
        for t in range(P, T - 1):
            gen.append(m.step(st, ids[:, t:t + 1], pos[:, t:t + 1], kv[:, :t + 1], t, T, False)[0])
        gen = torch.stack(gen).float()                                                  # positions P-1..T-2
        base = torch.log_softmax(stack.logits(run_receiver(stack, None, input_ids=ids, pos=pos,
                                                           key_valid=kv)).float(), -1)[0]
    err = (tf[P - 1:T - 1] - gen).abs().max()
    assert err < 2e-3, err
    assert (tf[P - 1:T - 1] - base[P - 1:T - 1]).abs().max() > 1e-2     # steering does change the response
