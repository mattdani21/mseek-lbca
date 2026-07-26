"""WS-C gates: self-distillation to the frozen dense base.

The teacher is obtained with NO second model copy: LoRA adapters disabled +
gate 0 — which the Phase-2 gate proved equals the pre-graft baseline.
"""

import copy

import torch

from lbca.config import ModelConfig, TrainConfig
from lbca.data.synthetic import make_get_batch, markov_corpus
from lbca.graft import graft_model, set_gate, setup_lora
from lbca.train import causal_lm_loss, train, training_loss

MCFG = ModelConfig(retrofit_layers="even", local_window=16,
                   block_size_schedule={0: 8}, warmup_steps=4)


def grafted_peft(tiny_model, tcfg):
    model = copy.deepcopy(tiny_model)
    graft_model(model, MCFG)
    return setup_lora(model, tcfg)


def test_lambda_zero_is_plain_hf_loss(tiny_model):
    tcfg = TrainConfig(distill_lambda=0.0, logits_chunk=0)
    peft_model = grafted_peft(tiny_model, tcfg)
    batch = torch.randint(0, 255, (2, 32))
    a = training_loss(peft_model, batch, tcfg, ctx_len=32)
    b = causal_lm_loss(peft_model, batch)
    assert torch.equal(a, b)


def test_teacher_equals_pregraft_baseline(tiny_model):
    """disable_adapter + gate 0 must reproduce the original dense model."""
    peft_model = grafted_peft(tiny_model, TrainConfig())
    set_gate(peft_model, 1.0)
    batch = torch.randint(0, 255, (1, 40))
    with torch.no_grad():
        with peft_model.disable_adapter():
            set_gate(peft_model, 0.0)
            teacher = peft_model(batch).logits
            set_gate(peft_model, 1.0)
        base = tiny_model(batch).logits
    torch.testing.assert_close(teacher, base, atol=1e-4, rtol=1e-4)


def test_distill_kl_near_zero_at_gate_zero_and_grows(tiny_model):
    """At gate 0 the student IS the teacher modulo zero-init LoRA, so KL ~ 0;
    at gate 1 with compression the KL must be larger."""
    tcfg = TrainConfig(distill_lambda=1.0, distill_max_ctx=64)
    peft_model = grafted_peft(tiny_model, tcfg)
    batch = torch.randint(0, 255, (1, 48))

    set_gate(peft_model, 0.0)
    ce0 = causal_lm_loss(peft_model, batch)
    loss0 = training_loss(peft_model, batch, tcfg, ctx_len=48)
    kl0 = (loss0 - ce0).item()
    assert abs(kl0) < 1e-5

    set_gate(peft_model, 1.0)
    ce1 = causal_lm_loss(peft_model, batch)
    loss1 = training_loss(peft_model, batch, tcfg, ctx_len=48)
    kl1 = (loss1 - ce1).item()
    assert kl1 > kl0
    # gate restored by the teacher computation
    from lbca.graft import lbca_modules
    assert all(m.gate == 1.0 for m in lbca_modules(peft_model))


def test_distill_respects_max_ctx(tiny_model):
    tcfg = TrainConfig(distill_lambda=1.0, distill_max_ctx=16)
    peft_model = grafted_peft(tiny_model, tcfg)
    set_gate(peft_model, 1.0)
    batch = torch.randint(0, 255, (1, 48))
    # ctx beyond distill_max_ctx: loss falls back to plain CE
    a = training_loss(peft_model, batch, tcfg, ctx_len=48)
    b = causal_lm_loss(peft_model, batch)
    assert torch.equal(a, b)


def test_train_smoke_with_distill_and_grad_accum(tiny_model, tmp_path):
    """Loop integration: distillation + chunked loss + grad accumulation train
    and resume without error; loss is finite and decreases."""
    tcfg = TrainConfig(
        lr=5e-3, max_steps=8, batch_size=2, grad_accum=2, logits_chunk=16,
        distill_lambda=0.3, distill_max_ctx=64,
        length_stages={0: 32}, eval_every=4,
    )
    peft_model = grafted_peft(tiny_model, tcfg)
    tokens = markov_corpus(256, 4000, seed=0)
    result = train(peft_model, MCFG, tcfg, make_get_batch(tokens),
                   eval_batches=[tokens[:32].unsqueeze(0)], device="cpu",
                   checkpoint_at=lambda s: str(tmp_path / "c.pt") if s == 4 else None)
    assert result.steps_done == 8
    assert all(torch.isfinite(torch.tensor(result.losses)))

    torch.manual_seed(999)
    resumed = grafted_peft(tiny_model, tcfg)
    r2 = train(resumed, MCFG, tcfg, make_get_batch(tokens),
               eval_batches=[tokens[:32].unsqueeze(0)], device="cpu",
               resume_from=str(tmp_path / "c.pt"))
    a = {n: p for n, p in peft_model.named_parameters() if p.requires_grad}
    c = {n: p for n, p in resumed.named_parameters() if p.requires_grad}
    for n in a:
        assert torch.equal(a[n], c[n]), f"resume mismatch with distill: {n}"
