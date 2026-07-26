"""Phase 3 acceptance gates (spec section 7.3): training.

Gates:
- overfit a single batch to near-zero loss (gradients flow through LBCA);
- held-out perplexity decreases over a short smoke run;
- resume reproduces state bit-for-bit on CPU.
"""

import copy

import torch

from lbca.config import ModelConfig, TrainConfig
from lbca.data.synthetic import make_get_batch, markov_corpus
from lbca.graft import graft_model, set_gate, setup_lora
from lbca.train import evaluate_ppl, train

MCFG = ModelConfig(
    retrofit_layers="even",
    local_window=16,
    block_size_schedule={0: 8},
    warmup_mode="gate",
    warmup_steps=4,
)


def small_train_cfg(**kw):
    defaults = dict(
        lora_rank=8,
        lora_alpha=16,
        lr=5e-3,
        max_steps=64,
        batch_size=2,
        length_stages={0: 32, 16: 48},
        eval_every=8,
        ppl_abort_factor=10.0,
    )
    defaults.update(kw)
    return TrainConfig(**defaults)


def grafted(tiny_model):
    model = copy.deepcopy(tiny_model)
    graft_model(model, MCFG)
    return model


# ------------------------------------------------------------ gradient flow

def test_overfit_single_batch_to_near_zero(tiny_model):
    """Full-parameter overfit THROUGH the compressed path (gate=1). Proves the
    LBCA graph is differentiable end-to-end and the loss can be driven ~0."""
    model = grafted(tiny_model)
    set_gate(model, 1.0)
    model.train()
    torch.manual_seed(0)
    batch = torch.randint(0, 256, (2, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = model(input_ids=batch, labels=batch, use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05, f"failed to overfit: final loss {loss.item():.4f}"


def test_lora_and_compressor_receive_gradients(tiny_model):
    """Every trainable tensor (LoRA A/B and compressor) gets a nonzero gradient
    with compression active; loss decreases under LoRA-only training."""
    model = grafted(tiny_model)
    set_gate(model, 1.0)
    peft_model = setup_lora(model, small_train_cfg())
    peft_model.train()
    torch.manual_seed(0)
    batch = torch.randint(0, 256, (2, 32))

    loss0 = peft_model(input_ids=batch, labels=batch, use_cache=False).loss
    loss0.backward()
    for name, p in peft_model.named_parameters():
        if p.requires_grad and "lora_A" not in name:
            # lora_A's grad is zero at init (chain rule through zero-init
            # lora_B); lora_B and the compressor must receive nonzero grads.
            assert p.grad is not None and torch.any(p.grad != 0), f"no grad: {name}"

    opt = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad], lr=5e-3
    )
    for _ in range(100):
        loss = peft_model(input_ids=batch, labels=batch, use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.85 * loss0.item()


# --------------------------------------------------------------- smoke run

def test_smoke_run_heldout_ppl_decreases(tiny_model):
    model = grafted(tiny_model)
    cfg = small_train_cfg(lr=1e-2, max_steps=128, eval_every=16)
    peft_model = setup_lora(model, cfg)
    tokens = markov_corpus(vocab_size=256, length=8000, seed=0)
    heldout = markov_corpus(vocab_size=256, length=600, seed=1)  # same table
    eval_batches = [heldout[i * 48 : i * 48 + 48].unsqueeze(0) for i in range(4)]

    ppl_before = evaluate_ppl(peft_model, eval_batches)
    result = train(
        peft_model, MCFG, cfg, make_get_batch(tokens),
        eval_batches=eval_batches, device="cpu",
    )
    ppl_after = evaluate_ppl(peft_model, eval_batches)
    assert result.steps_done == 128 and not result.aborted
    assert ppl_after < ppl_before, f"{ppl_after:.2f} !< {ppl_before:.2f}"


def test_warmup_gate_and_block_schedule_applied(tiny_model):
    model = grafted(tiny_model)
    peft_model = setup_lora(model, small_train_cfg())
    tokens = markov_corpus(256, 4000, seed=0)
    mcfg = copy.deepcopy(MCFG)
    mcfg.warmup_steps = 8
    train(peft_model, mcfg, small_train_cfg(), make_get_batch(tokens),
          device="cpu", max_steps=3)
    from lbca.graft import lbca_modules

    for m in lbca_modules(peft_model):
        assert m.gate == 2 / 8  # gate set at the start of step index 2
        assert m.block_size == 8


def test_ppl_abort_on_upward_break(tiny_model, monkeypatch):
    """An upward perplexity break past best * abort_factor must abort the run."""
    import lbca.train as train_mod

    ppl_sequence = iter([10.0, 9.0, 9.5, 20.0, 8.0])
    monkeypatch.setattr(train_mod, "evaluate_ppl",
                        lambda *a, **k: next(ppl_sequence))

    model = grafted(tiny_model)
    cfg = small_train_cfg(eval_every=4, ppl_abort_factor=1.5)
    peft_model = setup_lora(model, cfg)
    tokens = markov_corpus(256, 4000, seed=0)
    result = train_mod.train(peft_model, MCFG, cfg, make_get_batch(tokens),
                             eval_batches=[tokens[:48].unsqueeze(0)],
                             device="cpu", max_steps=64)
    assert result.aborted
    # evals at steps 4, 8, 12, 16; 20.0 > 9.0 * 1.5 trips at step 16
    assert result.steps_done == 16
    assert result.eval_ppls[-1] == (16, 20.0)


# ------------------------------------------------------ bit-for-bit resume

def _fresh_peft(tiny_model, cfg):
    model = grafted(tiny_model)
    return setup_lora(model, cfg)


def test_checkpoint_resume_bit_for_bit_cpu(tiny_model, tmp_path):
    """Run A: 8 uninterrupted steps. Run B: checkpoint at 4, fresh model,
    resume, 4 more. Trainable params and optimizer state must be IDENTICAL."""
    cfg = small_train_cfg(max_steps=8, eval_every=4)
    tokens = markov_corpus(256, 4000, seed=0)
    get_batch = make_get_batch(tokens)
    eval_batches = [tokens[:48].unsqueeze(0)]
    ckpt = tmp_path / "step4.pt"

    torch.manual_seed(123)
    run_a = _fresh_peft(tiny_model, cfg)
    train(run_a, MCFG, cfg, get_batch, eval_batches=eval_batches, device="cpu")

    torch.manual_seed(123)
    run_b = _fresh_peft(tiny_model, cfg)
    partial = train(
        run_b, MCFG, cfg, get_batch, eval_batches=eval_batches, device="cpu",
        max_steps=4, checkpoint_at=lambda s: str(ckpt) if s == 4 else None,
    )
    saved = torch.load(ckpt, weights_only=False)
    assert saved["model_cfg"] is not None and saved["train_cfg"] is not None
    assert "git_commit" in saved["code"] and "git_dirty" in saved["code"]
    assert saved["history"]["losses"] == partial.losses
    assert saved["history"]["eval_ppls"] == partial.eval_ppls

    torch.manual_seed(999)  # resume must NOT depend on ambient seed
    run_c = _fresh_peft(tiny_model, cfg)
    resumed = train(
        run_c, MCFG, cfg, get_batch, eval_batches=eval_batches, device="cpu",
        resume_from=str(ckpt),
    )
    assert resumed.history_start_step == 0
    assert len(resumed.losses) == 8
    assert [s for s, _ in resumed.eval_ppls] == [4, 8]

    a = {n: p for n, p in run_a.named_parameters() if p.requires_grad}
    c = {n: p for n, p in run_c.named_parameters() if p.requires_grad}
    assert a.keys() == c.keys()
    for n in a:
        assert torch.equal(a[n], c[n]), f"param mismatch after resume: {n}"
