"""Phase 0 acceptance gates (spec section 7.0): scaffold.

Repo importable, configs sane, base model loads and generates on every
available device. The real-3B "coherent text" check needs the actual base
weights + GPU; here the gate is exercised with a tiny randomly initialised
GQA+RoPE model of the same architecture family on every device present
(cpu always; cuda/mps when available), which is what this container can verify.
"""

import dataclasses

import pytest
import torch

from lbca.config import ModelConfig, TrainConfig, EvalConfig
from lbca.schedule import block_size_for, WarmupSchedule, LengthStages


def test_configs_are_dataclasses_with_spec_defaults():
    m, t, e = ModelConfig(), TrainConfig(), EvalConfig()
    assert dataclasses.is_dataclass(m)
    assert m.retrofit_layers == "even"
    assert m.block_size_schedule == {0: 16, 16384: 64}
    assert m.local_window == 128
    assert m.per_head_scores is False
    assert m.compressed_rope == "block_last"
    assert t.lora_rank == 8 and t.lora_alpha == 16
    assert t.lr == 2e-4 and t.batch_size == 4 and t.max_steps <= 5000
    assert e.n_repeats >= 3


def test_block_size_schedule_lookup():
    sched = {0: 16, 16384: 64}
    assert block_size_for(sched, 4096) == 16
    assert block_size_for(sched, 16384) == 64
    assert block_size_for(sched, 131072) == 64


def test_warmup_schedules():
    hard = WarmupSchedule(mode="hard", steps=1000)
    assert hard.gate(0) == 0.0 and hard.gate(999) == 0.0 and hard.gate(1000) == 1.0
    ramp = WarmupSchedule(mode="gate", steps=1000)
    assert ramp.gate(0) == 0.0 and ramp.gate(500) == 0.5 and ramp.gate(5000) == 1.0


def test_length_stages():
    st = LengthStages({0: 4096, 2000: 16384, 3500: 65536})
    assert st.ctx_len(0) == 4096
    assert st.ctx_len(1999) == 4096
    assert st.ctx_len(2000) == 16384
    assert st.ctx_len(4000) == 65536


def test_base_model_loads_and_generates(tiny_model, device):
    """Gate: baseline generates text on every available device."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    model = tiny_model.to(device)
    ids = torch.randint(0, 255, (1, 8), device=device)
    out = model.generate(
        ids, max_new_tokens=8, do_sample=False, pad_token_id=0
    )
    assert out.shape == (1, 16)
    assert torch.isfinite(model(ids).logits).all()


@pytest.mark.real_model
def test_real_base_model_generates_coherent_text():
    """Full Phase-0 gate against the real 3B base; needs weights + GPU.
    Run with: pytest -m real_model"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = ModelConfig()
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, dtype=torch.bfloat16, device_map="auto"
    )
    prompt = "The capital of France is"
    ids = tok(prompt, return_tensors="pt").to(model.device)
    # Llama-3.2 ships generation_config with do_sample=True (temperature 0.6),
    # which makes this nondeterministic ("...a city of love and romance").
    # Force greedy decoding for a stable factual continuation.
    out = tok.decode(model.generate(**ids, max_new_tokens=8, do_sample=False)[0])
    assert "Paris" in out
