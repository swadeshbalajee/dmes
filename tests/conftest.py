import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.set_int_max_str_digits(0)


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer
    from dmes.paths import SMALL, snapshot
    return AutoTokenizer.from_pretrained(snapshot(SMALL))


@pytest.fixture(scope="session")
def stack_and_adapters(tmp_path_factory):
    """Frozen 1.5B stack + three RANDOM (non-zero) PEFT adapters + one all-zero adapter, saved with PEFT."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from dmes.engine import load_stack
    from dmes.paths import SMALL, snapshot
    d = tmp_path_factory.mktemp("adapters")
    paths = {}
    hf = AutoModelForCausalLM.from_pretrained(snapshot(SMALL), dtype=torch.bfloat16)
    for i, name in enumerate(["math", "code", "med", "zero"]):
        torch.manual_seed(100 + i)
        cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                              "up_proj", "down_proj"], init_lora_weights=(name == "zero"))
        pm = get_peft_model(hf, cfg)
        if name != "zero":
            with torch.no_grad():
                for n, p in pm.named_parameters():
                    if "lora_B" in n:
                        p.normal_(0, 0.02)
        pm.save_pretrained(d / name)
        paths[name] = d / name
        hf = pm.unload()
    del hf
    stack = load_stack(SMALL)
    for n in ["math", "code", "med", "zero"]:
        stack.load_peft_adapter(n, paths[n])
    return stack, paths


@pytest.fixture(scope="session")
def stack32(stack_and_adapters):
    from dmes.engine import load_stack
    from dmes.paths import SMALL
    _, paths = stack_and_adapters
    st = load_stack(SMALL, dtype=torch.float32)
    for n in ["math", "code", "med", "zero"]:
        st.load_peft_adapter(n, paths[n])
    return st
