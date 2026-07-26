"""Dataclass configs for model surgery, training, and evaluation.

Every value the spec calls a "knob" lives here (spec section 9). Nothing in the
package hardcodes these; they are the ablation axes.
"""

from dataclasses import dataclass, field
from typing import Union


@dataclass
class ModelConfig:
    """Configuration of the retrofit itself."""

    # Campaign default is Llama-3.2-3B: natively 128K RoPE (Qwen2.5-3B is 32K
    # native, so the dense baseline itself collapses past 32K, contaminating
    # >=64K comparisons), and its n_kv=8 GQA means dense KV at 128K is ~14 GiB
    # -- almost all of the ~16.1 GiB cache budget remaining on the 24 GiB
    # target after weights/overhead, and infeasible on a 16 GiB laptop.
    # Qwen2.5-3B remains a supported proxy/robustness base (graft.py discovers
    # attention structurally, so any GQA+RoPE decoder works).
    base_model: str = "meta-llama/Llama-3.2-3B"
    # Which layers get LBCA: "even" | "upper_half" | "all" | list of indices.
    # NOTE: "even" caps total KV savings below 2x (the dense half dominates);
    # the memory headline requires retrofitting more than half the layers.
    retrofit_layers: Union[str, list] = "even"
    # ctx_len -> block size b. Resolved with schedule.block_size_for().
    block_size_schedule: dict = field(default_factory=lambda: {0: 16, 16384: 64})
    # Number of most-recent tokens kept uncompressed (knob).
    local_window: int = 128
    # Scalar score per token (False, default) vs one score per kv head (True).
    per_head_scores: bool = False
    # Representative RoPE position for a compressed block: "block_last" | "block_center".
    # A knowing approximation, see spec section 3.4.
    compressed_rope: str = "block_last"
    # Warm-up: "hard" switch dense->compressed, or "gate" linear ramp 0->1 (knob).
    warmup_mode: str = "gate"
    warmup_steps: int = 1000
    # Attention backend for the stateless (training/full-forward) path:
    # "legacy"  - reference implementation, materialises full TxT local logits;
    # "chunked" - query-chunked banded attention, O(T*(C+W+b)) local memory,
    #             numerically equivalent to legacy (default);
    # "flex"    - FlexAttention fused kernel (CUDA only);
    # "auto"    - flex on CUDA, chunked elsewhere.
    attn_backend: str = "chunked"
    # Query chunk size C for the chunked backend. Config-pinned (never adaptive)
    # so checkpoint resume stays deterministic; recorded in checkpoints.
    query_chunk: int = 1024
    # Recompute chunk attention in backward (torch.utils.checkpoint) to bound
    # activation memory during training.
    checkpoint_chunks: bool = True
    # KV mode: "lbca" (compressed blocks + local window) or "swa" (StreamingLLM
    # -style equal-memory baseline: sink tokens + sliding window, NO learned
    # compression -- the scientific control for the compressor's value).
    kv_mode: str = "lbca"
    # Number of attention-sink tokens kept verbatim in "swa" mode.
    n_sink: int = 4


@dataclass
class TrainConfig:
    """Continued-pretraining hyperparameters (spec section 5)."""

    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    # All attention projections get LoRA; compressor is trained fully.
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    max_steps: int = 5000
    batch_size: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # step -> context length. Staged 4K -> 16K -> 64K by default.
    length_stages: dict = field(
        default_factory=lambda: {0: 4096, 2000: 16384, 3500: 65536}
    )
    eval_every: int = 100
    # Abort if held-out ppl exceeds best * this factor (upward break signal).
    ppl_abort_factor: float = 1.5
    checkpoint_every: int = 500
    checkpoint_dir: str = "checkpoints"
    seed: int = 0

    # Gradient accumulation: the deterministic step batch is split into this
    # many micro-batches (64K stage: micro-batch 1 x accum 4).
    grad_accum: int = 1
    # Layer-level gradient checkpointing on the base model during CPT.
    # Chunked attention/loss bound their own memory, but without this the 28
    # decoder layers retain full MLP/norm activations for backward — ~tens of
    # GiB at 4-16K and an OOM at 64K on the real 3B. Required on real runs.
    gradient_checkpointing: bool = True
    # Chunked LM loss: 0 = plain HF loss (full [B,T,V] logits); >0 = compute
    # lm_head + cross-entropy over hidden-state slices of this many tokens
    # (checkpointed), never materialising full logits. Required at 64K.
    logits_chunk: int = 0
    # Self-distillation to the frozen dense base (teacher = adapters disabled
    # + gate 0, no second model copy). 0 disables; loss = CE + lambda * KL.
    distill_lambda: float = 0.0
    # Distil only while the staged context length is <= this (the 4K stage,
    # where the warm-up gate ramps and the teacher is trustworthy).
    distill_max_ctx: int = 4096
    # Token-position subsampling stride for the distillation term.
    distill_stride: int = 1
    # Per-stage LR rescale: ctx_len -> multiplier (e.g. {65536: 0.5} to soften
    # the 64K transition, spec pitfall 3).
    stage_lr_scale: dict = field(default_factory=dict)


@dataclass
class EvalConfig:
    """Evaluation settings (spec section 6)."""

    context_lengths: tuple = (4096, 16384, 32768, 65536, 131072)
    niah_depths: tuple = (0.1, 0.25, 0.5, 0.75, 0.9)
    n_repeats: int = 3            # >= 3 per configuration
    bootstrap_iters: int = 1000
    bootstrap_alpha: float = 0.05
    # Evaluation-device memory budget. Default is the 24 GiB unified memory of
    # the Apple-silicon evaluation machine (the study's target device).
    memory_budget_gb: float = 24.0
    # Non-KV runtime overhead (activations, allocator slack) subtracted along
    # with model weights when computing the max-context-in-budget headline.
    runtime_overhead_gb: float = 1.5
    kv_dtype_bytes: int = 2       # bf16/fp16 KV cache
    devices: tuple = ("cuda", "mps")
