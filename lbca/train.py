"""Continued pretraining: LoRA on attention projections + full compressor
training; dense warm-up; staged context length; perplexity abort signal;
exact checkpoint/resume (spec section 5).

Determinism contract for bit-for-bit resume (spec gate 7.3): batches are a pure
function of the step index (see lbca.data.synthetic.make_get_batch) and all RNG
states are captured in the checkpoint, so resuming at step j and training to k
reproduces the uninterrupted run exactly on CPU.
"""

import math
import os
import random
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from lbca.config import ModelConfig, TrainConfig
from lbca.graft import set_block_size, set_gate, set_local_window
from lbca.schedule import LengthStages, WarmupSchedule, block_size_for


@dataclass
class TrainResult:
    steps_done: int
    losses: list = field(default_factory=list)
    eval_ppls: list = field(default_factory=list)
    aborted: bool = False
    best_ppl: Optional[float] = None
    # Absolute step preceding losses[0]. Normally zero; when resuming a legacy
    # checkpoint that did not store history it is the checkpoint step.
    history_start_step: int = 0


def enable_gradient_checkpointing(model) -> int:
    """Turn on layer-level activation checkpointing on a (possibly PEFT-wrapped)
    base model, robustly.

    The chunked attention and chunked LM loss bound *their* memory, but without
    this every decoder layer retains full MLP/norm activations for backward
    (~tens of GiB at 4-16K, an OOM at 64K on the real 3B). Two failure modes
    this guards against, both observed on the A100:

    1. Calling ``peft_model.gradient_checkpointing_enable()`` can silently fail
       to propagate the flag to the wrapped model's decoder layers, so the
       layers keep taking the non-checkpointed path. We therefore set the flag
       *directly* on every ``GradientCheckpointingLayer`` as well.
    2. With a frozen (LoRA) base, the embedding outputs don't require grad, so a
       checkpointed segment has no gradient path and checkpointing becomes a
       no-op / errors. ``enable_input_require_grads`` fixes that.

    Recompute is deterministic (``use_reentrant=False``; attention has no
    dropout), so bit-for-bit resume is unaffected. Returns the number of layers
    enabled and prints it, so the training log proves checkpointing is active.
    """
    from functools import partial

    import torch.utils.checkpoint as _ckpt

    # (2) gradient path through the frozen base
    for m in (model, getattr(model, "get_base_model", lambda: None)()):
        if m is not None and hasattr(m, "enable_input_require_grads"):
            try:
                m.enable_input_require_grads()
            except Exception:
                pass

    # official API on the underlying HF model (sets up the func correctly)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "gradient_checkpointing_enable"):
        try:
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            base.gradient_checkpointing_enable()

    # (1) belt-and-suspenders: force the flag on every checkpointing layer
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        GradientCheckpointingLayer = None
    gc_func = partial(_ckpt.checkpoint, use_reentrant=False)
    n = 0
    for module in model.modules():
        is_ckpt_layer = (
            isinstance(module, GradientCheckpointingLayer)
            if GradientCheckpointingLayer is not None
            else hasattr(module, "gradient_checkpointing")
        )
        if is_ckpt_layer:
            module.gradient_checkpointing = True
            if hasattr(module, "_gradient_checkpointing_func"):
                module._gradient_checkpointing_func = gc_func
            n += 1
    print(f"[train] gradient checkpointing active on {n} layers")
    return n


def causal_lm_loss(model, batch: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=batch, labels=batch, use_cache=False)
    return out.loss


def _ce_from_hidden(lm_head, hidden, batch, chunk: int) -> torch.Tensor:
    """Cross-entropy over hidden-state slices, never materialising the full
    [B, T, V] logits. Each slice's lm_head+CE is checkpointed so backward
    holds one chunk of logits at a time."""
    import torch.nn.functional as F

    T = batch.shape[1]

    def ce(h, tgt):
        logits = lm_head(h)
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            tgt.reshape(-1),
            reduction="sum",
        )

    total, count = None, 0
    for s in range(0, T - 1, chunk):
        e = min(s + chunk, T - 1)
        h, tgt = hidden[:, s:e], batch[:, s + 1 : e + 1]
        if torch.is_grad_enabled() and hidden.requires_grad:
            loss = torch.utils.checkpoint.checkpoint(ce, h, tgt, use_reentrant=False)
        else:
            loss = ce(h, tgt)
        total = loss if total is None else total + loss
        count += tgt.numel()
    return total / count


def chunked_causal_lm_loss(model, batch: torch.Tensor, logits_chunk: int) -> torch.Tensor:
    """Equals the HF loss (shifted CE, fp32, mean over tokens) without the
    full-logits OOM. Required at the 64K stage."""
    hidden = model.get_decoder()(input_ids=batch, use_cache=False).last_hidden_state
    return _ce_from_hidden(model.get_output_embeddings(), hidden, batch, logits_chunk)


def _distill_kl(model, student_hidden, batch, train_cfg: TrainConfig) -> torch.Tensor:
    """KL(student ‖ teacher) at strided positions. The teacher is the frozen
    dense base obtained with NO second model copy: LoRA adapters disabled +
    gate 0 (the Phase-2 gate proved this equals the pre-graft baseline)."""
    import torch.nn.functional as F

    from lbca.graft import lbca_modules, set_gate

    positions = torch.arange(0, batch.shape[1], train_cfg.distill_stride,
                             device=batch.device)
    lm_head = model.get_output_embeddings()
    with torch.no_grad():
        saved = [(m, m.gate) for m in lbca_modules(model)]
        set_gate(model, 0.0)
        try:
            if hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    t_hidden = model.get_decoder()(
                        input_ids=batch, use_cache=False
                    ).last_hidden_state
            else:
                t_hidden = model.get_decoder()(
                    input_ids=batch, use_cache=False
                ).last_hidden_state
        finally:
            for m, g in saved:
                m.gate = g
        t_logits = lm_head(t_hidden[:, positions]).float()
    s_logits = lm_head(student_hidden[:, positions]).float()
    return F.kl_div(
        F.log_softmax(s_logits, dim=-1),
        F.log_softmax(t_logits, dim=-1),
        log_target=True,
        reduction="batchmean",
    )


def training_loss(model, batch, train_cfg: TrainConfig, ctx_len: int) -> torch.Tensor:
    """Dispatch: plain HF loss when no chunking/distillation is configured
    (bit-identical to the original behaviour), else the hidden-state path."""
    distill = (
        train_cfg.distill_lambda > 0 and ctx_len <= train_cfg.distill_max_ctx
    )
    if train_cfg.logits_chunk <= 0 and not distill:
        return causal_lm_loss(model, batch)
    chunk = train_cfg.logits_chunk if train_cfg.logits_chunk > 0 else batch.shape[1]
    hidden = model.get_decoder()(input_ids=batch, use_cache=False).last_hidden_state
    loss = _ce_from_hidden(model.get_output_embeddings(), hidden, batch, chunk)
    if distill:
        loss = loss + train_cfg.distill_lambda * _distill_kl(
            model, hidden, batch, train_cfg
        )
    return loss


@torch.no_grad()
def evaluate_ppl(model, eval_batches, logits_chunk: int = 0) -> float:
    model.eval()
    total_loss, n = 0.0, 0
    for batch in eval_batches:
        if logits_chunk > 0:
            total_loss += chunked_causal_lm_loss(model, batch, logits_chunk).item()
        else:
            total_loss += causal_lm_loss(model, batch).item()
        n += 1
    model.train()
    return math.exp(total_loss / max(n, 1))


def _trainable_state(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def _load_trainable_state(model, state: dict) -> None:
    params = dict(model.named_parameters())
    missing = [n for n in state if n not in params]
    if missing:
        raise KeyError(f"checkpoint params not in model: {missing[:5]} ...")
    with torch.no_grad():
        for n, t in state.items():
            params[n].copy_(t)


def _rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def code_metadata() -> dict:
    """Best-effort source revision for checkpoints and result manifests."""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_checkpoint(path, model, optimizer, scheduler, step, stages: LengthStages,
                    warmup: WarmupSchedule, best_ppl: float,
                    model_cfg: ModelConfig = None,
                    train_cfg: TrainConfig = None,
                    result: TrainResult = None) -> None:
    """Save a resumable and self-describing training checkpoint.

    Config and history fields were added after the first flagship run began;
    loaders intentionally tolerate their absence so the existing step-4000
    checkpoint remains usable.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "trainable": _trainable_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "stages": stages.state_dict(),
            "warmup": {"mode": warmup.mode, "steps": warmup.steps},
            "best_ppl": best_ppl,
            "rng": _rng_state(),
            "code": code_metadata(),
            "model_cfg": asdict(model_cfg) if model_cfg is not None else None,
            "train_cfg": asdict(train_cfg) if train_cfg is not None else None,
            "history": {
                "losses": list(result.losses),
                "eval_ppls": list(result.eval_ppls),
                "history_start_step": result.history_start_step,
            } if result is not None else None,
        },
        path,
    )


def load_trainable_only(path, model) -> int:
    """Load just the trainable parameters (LoRA + compressor) from a training
    checkpoint into an already-grafted, LoRA-wrapped model — the eval-only
    path (e.g. evaluating a CUDA-trained retrofit on the Apple-silicon
    device). Returns the checkpoint's step for logging."""
    ckpt = torch.load(path, weights_only=False, map_location="cpu")
    _load_trainable_state(model, ckpt["trainable"])
    return ckpt["step"]


def _validate_checkpoint_config(ckpt, model_cfg: ModelConfig,
                                train_cfg: TrainConfig) -> None:
    """Fail fast if a self-describing checkpoint is resumed with other knobs."""
    expected = {
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(train_cfg),
    }
    for key, current in expected.items():
        saved = ckpt.get(key)
        if saved is not None and saved != current:
            changed = sorted(
                k for k in set(saved) | set(current)
                if saved.get(k) != current.get(k)
            )
            raise ValueError(
                f"checkpoint {key} does not match this run; changed fields: "
                f"{', '.join(changed)}"
            )


def load_checkpoint(path, model, optimizer, scheduler, stages: LengthStages,
                    warmup: WarmupSchedule, model_cfg: ModelConfig = None,
                    train_cfg: TrainConfig = None):
    ckpt = torch.load(path, weights_only=False)
    if model_cfg is not None and train_cfg is not None:
        _validate_checkpoint_config(ckpt, model_cfg, train_cfg)
        if ckpt.get("model_cfg") is None or ckpt.get("train_cfg") is None:
            print(
                "[resume] legacy checkpoint has no saved config; compatibility "
                "cannot be verified until the next checkpoint"
            )
    _load_trainable_state(model, ckpt["trainable"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    stages.load_state_dict(ckpt["stages"])
    warmup.mode = ckpt["warmup"]["mode"]
    warmup.steps = ckpt["warmup"]["steps"]
    _set_rng_state(ckpt["rng"])
    history = ckpt.get("history")
    if not history:
        print(
            f"[resume] legacy checkpoint has no metric history; recovery "
            f"records will begin at step {ckpt['step']:,}"
        )
        history = {
            "losses": [],
            "eval_ppls": [],
            "history_start_step": ckpt["step"],
        }
    return ckpt["step"], ckpt["best_ppl"], history


def make_optimizer_and_scheduler(model, cfg: TrainConfig, stages: LengthStages = None):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_lambda(step):
        base = 0.5 * (1.0 + math.cos(math.pi * min(step, cfg.max_steps) / cfg.max_steps))
        if stages is not None and cfg.stage_lr_scale:
            # per-stage rescale to soften 16K/64K transitions (spec pitfall 3)
            base *= cfg.stage_lr_scale.get(stages.ctx_len(step), 1.0)
        return base

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def apply_step_schedules(model, model_cfg: ModelConfig,
                         warmup: WarmupSchedule, ctx_len: int, step: int) -> int:
    """Apply block/window/gate schedules and return the active block size."""
    block_size = block_size_for(model_cfg.block_size_schedule, ctx_len)
    set_block_size(model, block_size)
    if model_cfg.kv_mode == "swa":
        from lbca.eval.efficiency import equal_memory_window

        set_local_window(
            model,
            equal_memory_window(
                ctx_len, block_size, model_cfg.local_window, model_cfg.n_sink
            ),
        )
    set_gate(model, warmup.gate(step))
    return block_size


def train(
    model,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    get_batch: Callable[[int, int, int], torch.Tensor],
    eval_batches=None,
    device: str = "cpu",
    max_steps: Optional[int] = None,
    resume_from: Optional[str] = None,
    checkpoint_at: Optional[Callable[[int], Optional[str]]] = None,
    log_every: int = 50,
) -> TrainResult:
    """The continued-pretraining loop.

    get_batch(step, ctx_len, batch_size) -> LongTensor [B, ctx_len]
    checkpoint_at(step) -> path or None (called AFTER completing `step`).
    """
    max_steps = max_steps if max_steps is not None else train_cfg.max_steps
    model = model.to(device)
    model.train()
    if getattr(train_cfg, "gradient_checkpointing", True):
        enable_gradient_checkpointing(model)

    warmup = WarmupSchedule(mode=model_cfg.warmup_mode, steps=model_cfg.warmup_steps)
    stages = LengthStages(train_cfg.length_stages)
    optimizer, scheduler = make_optimizer_and_scheduler(model, train_cfg, stages)

    start_step, best_ppl = 0, float("inf")
    history = {"losses": [], "eval_ppls": [], "history_start_step": 0}
    if resume_from:
        start_step, best_ppl, history = load_checkpoint(
            resume_from, model, optimizer, scheduler, stages, warmup,
            model_cfg=model_cfg, train_cfg=train_cfg,
        )

    result = TrainResult(
        steps_done=start_step,
        losses=list(history.get("losses", [])),
        eval_ppls=[tuple(x) for x in history.get("eval_ppls", [])],
        best_ppl=best_ppl if math.isfinite(best_ppl) else None,
        history_start_step=int(history.get("history_start_step", 0)),
    )
    for step in range(start_step, max_steps):
        ctx_len = stages.ctx_len(step)
        # For SWA this applies the equal-memory window during training as well
        # as evaluation. The old path trained with the raw config window.
        block_size = apply_step_schedules(
            model, model_cfg, warmup, ctx_len, step
        )

        batch = get_batch(step, ctx_len, train_cfg.batch_size).to(device)
        optimizer.zero_grad(set_to_none=True)
        # Gradient accumulation: the deterministic step batch is split into
        # micro-batches; losses are weighted so the total equals the full-batch
        # mean. Batches stay a pure function of step (resume contract).
        micro = max(1, batch.shape[0] // max(1, train_cfg.grad_accum))
        step_loss = 0.0
        for i in range(0, batch.shape[0], micro):
            mb = batch[i : i + micro]
            loss = training_loss(model, mb, train_cfg, ctx_len) * (
                mb.shape[0] / batch.shape[0]
            )
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], train_cfg.grad_clip
        )
        optimizer.step()
        scheduler.step()
        result.losses.append(step_loss)
        result.steps_done = step + 1

        if log_every and (step + 1) % log_every == 0:
            print(
                f"[train] step={step + 1} ctx={ctx_len} block={block_size} "
                f"gate={warmup.gate(step):.3f} loss={step_loss:.6f}"
            )

        if eval_batches is not None and (step + 1) % train_cfg.eval_every == 0:
            ppl = evaluate_ppl(model, eval_batches, train_cfg.logits_chunk)
            result.eval_ppls.append((step + 1, ppl))
            print(f"[eval] step={step + 1} heldout_ppl={ppl:.6f}")
            if ppl < best_ppl:
                best_ppl = ppl
                result.best_ppl = ppl
            elif ppl > best_ppl * train_cfg.ppl_abort_factor:
                # Upward perplexity break: the abort signal (spec section 5).
                result.aborted = True
                break

        if checkpoint_at is not None:
            path = checkpoint_at(step + 1)
            if path:
                save_checkpoint(path, model, optimizer, scheduler, step + 1,
                                stages, warmup, best_ppl, model_cfg=model_cfg,
                                train_cfg=train_cfg, result=result)
    return result
