"""Surgery: swap LBCA into selected attention layers of a HF model (spec section 4).

Layer/attention modules are discovered by attribute shape (q/k/v/o projections),
never by class name, so any GQA+RoPE decoder-only HF model works. Original
projection weights are REUSED (the very same nn.Linear objects); only the
compressor is new, zero-initialised so step-0 pooling is uniform mean pooling
and the grafted model stays close to the dense base.
"""

from typing import List, Tuple

import torch.nn as nn

from lbca.config import ModelConfig, TrainConfig
from lbca.lbca_attention import LBCAttention
from lbca.schedule import block_size_for

PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


def find_attention_modules(model: nn.Module) -> List[Tuple[nn.Module, str, nn.Module]]:
    """Discover (parent_layer, attr_name, attention_module) triples, in layer order.

    An "attention module" is any submodule owning all four projection Linears.
    """
    found = []
    for parent in model.modules():
        for name, child in parent.named_children():
            if all(isinstance(getattr(child, p, None), nn.Linear) for p in PROJ_NAMES):
                found.append((parent, name, child))
    if not found:
        raise ValueError("no attention modules with q/k/v/o projections found")
    return found


def find_rotary_emb(model: nn.Module):
    """Find the host model's rotary embedding so the retrofit inherits its
    exact RoPE (including any rope scaling)."""
    for module in model.modules():
        for name, child in module.named_children():
            if "rotary" in name.lower():
                return child
    return None


def select_layers(n_layers: int, spec) -> List[int]:
    if isinstance(spec, (list, tuple)):
        idxs = sorted(int(i) for i in spec)
        if any(i < 0 or i >= n_layers for i in idxs):
            raise ValueError(f"retrofit layer index out of range for {n_layers} layers")
        return idxs
    if spec == "even":
        return list(range(0, n_layers, 2))
    if spec == "upper_half":
        return list(range(n_layers // 2, n_layers))
    if spec == "all":
        return list(range(n_layers))
    raise ValueError(f"unknown retrofit_layers spec {spec!r}")


def graft_model(model: nn.Module, cfg: ModelConfig, ctx_len: int = 4096):
    """Replace attention in the selected layers with LBCAttention in place.

    Returns the list of grafted LBCAttention modules (gate defaults to 0.0 =
    dense, matching the warm-up start of spec section 5).
    """
    attn_sites = find_attention_modules(model)
    n_layers = len(attn_sites)
    targets = set(select_layers(n_layers, cfg.retrofit_layers))
    rotary = find_rotary_emb(model)
    b = block_size_for(cfg.block_size_schedule, ctx_len)

    hf_cfg = model.config
    head_dim = getattr(hf_cfg, "head_dim", None) or (
        hf_cfg.hidden_size // hf_cfg.num_attention_heads
    )

    grafted = []
    for layer_idx, (parent, attr, old) in enumerate(attn_sites):
        if layer_idx not in targets:
            continue
        new = LBCAttention(
            hidden_size=hf_cfg.hidden_size,
            num_heads=hf_cfg.num_attention_heads,
            num_kv_heads=hf_cfg.num_key_value_heads,
            head_dim=head_dim,
            block_size=b,
            local_window=cfg.local_window,
            per_head_scores=cfg.per_head_scores,
            compressed_rope=cfg.compressed_rope,
            rope_theta=getattr(hf_cfg, "rope_theta", 10000.0),
            layer_idx=layer_idx,
            attn_backend=cfg.attn_backend,
            query_chunk=cfg.query_chunk,
            checkpoint_chunks=cfg.checkpoint_chunks,
            kv_mode=cfg.kv_mode,
            n_sink=cfg.n_sink,
        )
        # Reuse the original projections: same objects, same weights.
        new.q_proj = old.q_proj
        new.k_proj = old.k_proj
        new.v_proj = old.v_proj
        new.o_proj = old.o_proj
        if rotary is not None:
            new.rotary_emb = rotary
        new.gate = 0.0  # start dense (warm-up); training ramps this up
        new.to(next(old.parameters()).device, next(old.parameters()).dtype)
        setattr(parent, attr, new)
        grafted.append(new)
    return grafted


def lbca_modules(model: nn.Module) -> List[LBCAttention]:
    return [m for m in model.modules() if isinstance(m, LBCAttention)]


def set_gate(model: nn.Module, gate: float) -> None:
    for m in lbca_modules(model):
        m.gate = float(gate)


def set_block_size(model: nn.Module, block_size: int) -> None:
    for m in lbca_modules(model):
        m.block_size = int(block_size)


def set_local_window(model: nn.Module, local_window: int) -> None:
    for m in lbca_modules(model):
        m.local_window = int(local_window)


def setup_lora(model: nn.Module, train_cfg: TrainConfig):
    """LoRA on all attention projections; compressor trained fully; rest frozen
    (spec section 5)."""
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=train_cfg.lora_rank,
        lora_alpha=train_cfg.lora_alpha,
        lora_dropout=train_cfg.lora_dropout,
        target_modules=list(train_cfg.lora_targets),
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    # peft freezes everything non-LoRA; re-enable full training of compressors.
    for name, p in peft_model.named_parameters():
        if "compressor" in name:
            p.requires_grad = True
    return peft_model


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
