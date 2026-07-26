"""Phase 2 acceptance gates (spec section 7.2): grafting.

Gates:
- grafted forward shape correct;
- with compressor at init + dense warm-up mode, grafted logits match the dense
  baseline within tolerance (wiring intact);
- LoRA targets and trainable-parameter count match config.
"""

import copy

import pytest
import torch

from lbca.config import ModelConfig, TrainConfig
from lbca.graft import (
    graft_model,
    lbca_modules,
    select_layers,
    setup_lora,
    set_gate,
    set_block_size,
    trainable_parameter_count,
)
from lbca.lbca_attention import LBCAttention, LBCACache

CFG = ModelConfig(retrofit_layers="even", local_window=16,
                  block_size_schedule={0: 8})


def test_select_layers():
    assert select_layers(8, "even") == [0, 2, 4, 6]
    assert select_layers(8, "upper_half") == [4, 5, 6, 7]
    assert select_layers(8, "all") == list(range(8))
    assert select_layers(8, [1, 5]) == [1, 5]
    with pytest.raises(ValueError):
        select_layers(4, [9])


def test_graft_replaces_selected_layers_and_reuses_projections(tiny_model):
    model = copy.deepcopy(tiny_model)
    originals = {
        i: layer.self_attn.q_proj for i, layer in enumerate(model.model.layers)
    }
    grafted = graft_model(model, CFG)
    assert [m.layer_idx for m in grafted] == [0, 2]
    for i, layer in enumerate(model.model.layers):
        is_lbca = isinstance(layer.self_attn, LBCAttention)
        assert is_lbca == (i in (0, 2))
        if is_lbca:
            # the very same nn.Linear objects: weights reused, not copied
            assert layer.self_attn.q_proj is originals[i]
            # rotary shared with the host model
            assert layer.self_attn.rotary_emb is model.model.rotary_emb


def test_grafted_forward_shape(tiny_model):
    model = graft_and_return(tiny_model)
    ids = torch.randint(0, 255, (2, 33))
    out = model(ids).logits
    assert out.shape == (2, 33, model.config.vocab_size)
    assert torch.isfinite(out).all()


def graft_and_return(tiny_model):
    model = copy.deepcopy(tiny_model)
    graft_model(model, CFG)
    return model


def test_dense_mode_logits_match_baseline(tiny_model):
    """Wiring gate: gate=0 (warm-up dense) must reproduce the base model."""
    model = graft_and_return(tiny_model)
    set_gate(model, 0.0)
    ids = torch.randint(0, 255, (2, 40))
    with torch.no_grad():
        base = tiny_model(ids).logits
        grafted = model(ids).logits
    torch.testing.assert_close(grafted, base, atol=1e-4, rtol=1e-4)


def test_compressor_init_keeps_compressed_mode_close_to_dense(tiny_model):
    """Zero-init compressor = mean pooling; with gate=1 the model must still
    produce finite, roughly-baseline-scaled logits (not equality — compression
    is lossy — but the graft must not explode at step 0)."""
    model = graft_and_return(tiny_model)
    set_gate(model, 1.0)
    ids = torch.randint(0, 255, (1, 64))
    with torch.no_grad():
        base = tiny_model(ids).logits
        comp = model(ids).logits
    assert torch.isfinite(comp).all()
    # short context (< local_window after snapping): mostly dense-visible
    assert (comp - base).abs().max() < 10 * base.abs().max()


def test_generation_with_lbca_cache_matches_full_forward(tiny_model):
    """Generation compatibility (spec section 4): greedy decode through
    LBCACache equals argmax over the stateless full forward at each step."""
    model = graft_and_return(tiny_model)
    set_gate(model, 1.0)
    ids = torch.randint(0, 255, (1, 12))
    seq = ids.clone()
    cache = LBCACache()
    with torch.no_grad():
        logits = model(ids, past_key_values=cache, use_cache=True).logits
        for _ in range(8):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            logits = model(nxt, past_key_values=cache, use_cache=True).logits
        full = model(seq).logits
        cached_last = logits[:, -1]
    torch.testing.assert_close(cached_last, full[:, -1], atol=1e-4, rtol=1e-4)


def test_lora_targets_and_trainable_param_count(tiny_model):
    model = graft_and_return(tiny_model)
    tcfg = TrainConfig()
    peft_model = setup_lora(model, tcfg)

    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    q_out = cfg.num_attention_heads * head_dim
    kv_out = cfg.num_key_value_heads * head_dim
    r = tcfg.lora_rank
    per_layer_lora = (
        r * (cfg.hidden_size + q_out)        # q_proj
        + 2 * r * (cfg.hidden_size + kv_out)  # k_proj, v_proj
        + r * (q_out + cfg.hidden_size)       # o_proj
    )
    expected_lora = per_layer_lora * cfg.num_hidden_layers
    expected_compressor = 2 * cfg.hidden_size  # 2 grafted layers, scalar score, no bias
    assert trainable_parameter_count(peft_model) == expected_lora + expected_compressor

    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert all(("lora_" in n) or ("compressor" in n) for n in trainable_names)
    for t in tcfg.lora_targets:
        assert any(t in n for n in trainable_names)
    assert any("compressor" in n for n in trainable_names)


def test_set_block_size_and_gate_helpers(tiny_model):
    model = graft_and_return(tiny_model)
    set_block_size(model, 32)
    set_gate(model, 0.5)
    for m in lbca_modules(model):
        assert m.block_size == 32 and m.gate == 0.5
