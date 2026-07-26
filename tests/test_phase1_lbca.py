"""Phase 1 acceptance gates (spec section 7.1): LBCAttention in isolation.

Gates:
- Shape: [B, T, d] -> [B, T, d].
- Compression: stored KV entries == ceil-style analytic count, not T.
- Causality (HARD GATE): d output[:, t] / d input[:, t'] == 0 exactly for t' > t.
- Dense-equivalence oracle: b=1, local_window >= T, uniform compressor ->
  matches standard causal attention within 1e-4.
"""

import pytest
import torch

from lbca.lbca_attention import LBCAttention, LBCACache, compress_kv

B, T, D = 2, 64, 64
HEADS, KV_HEADS = 4, 2


def make_module(**kw):
    torch.manual_seed(0)
    defaults = dict(
        hidden_size=D,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        block_size=8,
        local_window=16,
    )
    defaults.update(kw)
    m = LBCAttention(**defaults)
    m.eval()
    return m


def reference_dense_attention(module, x):
    """Vanilla causal attention using the module's own projections and RoPE."""
    q, k, v = module._qkv(x)
    pos = torch.arange(x.shape[1])
    cos, sin = module.rope(x, pos.unsqueeze(0))
    from lbca.lbca_attention import apply_rope

    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    k, v = module._expand_kv(k), module._expand_kv(v)
    logits = q @ k.transpose(-1, -2) * module.scaling
    mask = torch.tril(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool))
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    attn = torch.softmax(logits, dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
    return module.o_proj(out)


# ---------------------------------------------------------------- shape gate

def test_output_shape():
    m = make_module()
    x = torch.randn(B, T, D)
    out, _ = m(x)
    assert out.shape == (B, T, D)


@pytest.mark.parametrize("per_head", [False, True])
@pytest.mark.parametrize("rope_rule", ["block_last", "block_center"])
def test_knob_variants_shape(per_head, rope_rule):
    m = make_module(per_head_scores=per_head, compressed_rope=rope_rule)
    out, _ = m(torch.randn(B, T, D))
    assert out.shape == (B, T, D)


def test_compress_kv_shapes():
    K = torch.randn(B, 21, KV_HEADS, 16)
    V = torch.randn(B, 21, KV_HEADS, 16)
    s = torch.randn(B, 21, 1)
    Kc, Vc, Tc = compress_kv(K, V, s, b=8)
    assert Tc == 3  # ceil(21 / 8)
    assert Kc.shape == (B, 3, KV_HEADS, 16)
    assert Vc.shape == (B, 3, KV_HEADS, 16)


def test_compress_kv_uniform_is_mean_pool():
    K = torch.randn(B, 16, KV_HEADS, 8)
    V = torch.randn(B, 16, KV_HEADS, 8)
    s = torch.zeros(B, 16, 1)  # uniform scores -> mean pooling
    Kc, _, _ = compress_kv(K, V, s, b=8)
    torch.testing.assert_close(Kc[:, 0], K[:, :8].mean(1), atol=1e-6, rtol=0)


# ---------------------------------------------------------- compression gate

def test_cache_entry_count_is_compressed_not_T():
    """Stored entries == complete blocks + raw tail, far fewer than T."""
    b, W = 8, 16
    m = make_module(block_size=b, local_window=W)
    cache = LBCACache()
    torch.manual_seed(1)
    n_tokens = 128
    for t in range(n_tokens):
        m(torch.randn(1, 1, D), past_key_values=cache)
    n_compressed = n_tokens // b
    t_last = n_tokens - 1
    raw_keep_from = (max(0, t_last - W + 1) // b) * b
    expected_raw = n_tokens - raw_keep_from
    assert cache.entries(0) == n_compressed + expected_raw
    assert cache.entries(0) < n_tokens
    # spec section 3.1: ~ceil(T/b) compressed + a fixed-order local tail
    assert expected_raw <= W + b - 1


# ------------------------------------------------------- causality HARD gate

@pytest.mark.parametrize("query_t", [0, 5, 17, 31, 47, 62])
def test_causality_exact_zero_gradient(query_t):
    """Backprop from a single query position: gradient on every future input
    must be EXACTLY zero (spec sections 3.3, 7.1). Non-negotiable."""
    torch.manual_seed(2)
    m = make_module(block_size=8, local_window=8).double()
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    out, _ = m(x)
    out[:, query_t].sum().backward()
    future = x.grad[:, query_t + 1 :]
    assert torch.all(future == 0), (
        f"causal leak: nonzero grad at positions > {query_t}; "
        f"max |grad| = {future.abs().max().item()}"
    )
    # sanity: the gradient is not trivially zero everywhere
    assert x.grad[:, : query_t + 1].abs().sum() > 0


def test_causality_with_per_head_scores_and_center_rope():
    torch.manual_seed(3)
    m = make_module(
        block_size=4, local_window=4, per_head_scores=True,
        compressed_rope="block_center",
    ).double()
    x = torch.randn(1, 33, D, dtype=torch.float64, requires_grad=True)
    out, _ = m(x)
    t = 14
    out[:, t].sum().backward()
    assert torch.all(x.grad[:, t + 1 :] == 0)


# ------------------------------------------------- dense-equivalence oracles

def test_dense_oracle_b1_full_window():
    """b=1, local_window >= T, uniform compressor -> matches dense within 1e-4."""
    m = make_module(block_size=1, local_window=T)
    x = torch.randn(B, T, D)
    out, _ = m(x)
    ref = reference_dense_attention(m, x)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_dense_oracle_b1_window1_exercises_compressed_path():
    """Stronger oracle: with b=1 every 'block' is a single token, so the
    compressed history IS the token history (block_last rope == true position).
    Even with local_window=1 the output must match dense attention. This
    actually exercises the compressed branch, unlike the W >= T oracle."""
    m = make_module(block_size=1, local_window=1)
    # non-uniform compressor weights must not matter when b == 1
    torch.nn.init.normal_(m.compressor.proj.weight, std=0.5)
    x = torch.randn(B, T, D)
    out, _ = m(x)
    ref = reference_dense_attention(m, x)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_gate_zero_equals_dense():
    m = make_module()
    m.gate = 0.0
    x = torch.randn(B, T, D)
    out, _ = m(x)
    ref = reference_dense_attention(m, x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_gate_blend_is_convex_combination():
    m = make_module()
    x = torch.randn(B, T, D)
    m.gate = 0.0
    dense, _ = m(x)
    m.gate = 1.0
    comp, _ = m(x)
    m.gate = 0.25
    blend, _ = m(x)
    torch.testing.assert_close(blend, 0.75 * dense + 0.25 * comp, atol=1e-5, rtol=1e-5)


# ------------------------------------------- incremental decoding equivalence

def test_prefill_matches_incremental_decode():
    """Token-by-token decoding through LBCACache must reproduce the stateless
    full forward at every position (same math, cached)."""
    torch.manual_seed(4)
    m = make_module(block_size=4, local_window=8)
    x = torch.randn(1, 40, D)
    full, _ = m(x)
    cache = LBCACache()
    step_outs = []
    for t in range(40):
        out, _ = m(x[:, t : t + 1], past_key_values=cache)
        step_outs.append(out)
    inc = torch.cat(step_outs, dim=1)
    torch.testing.assert_close(inc, full, atol=1e-4, rtol=1e-4)


def test_chunked_prefill_matches_full():
    torch.manual_seed(5)
    m = make_module(block_size=4, local_window=8)
    x = torch.randn(1, 37, D)
    full, _ = m(x)
    cache = LBCACache()
    outs = []
    for lo, hi in [(0, 10), (10, 23), (23, 37)]:
        out, _ = m(x[:, lo:hi], past_key_values=cache)
        outs.append(out)
    torch.testing.assert_close(torch.cat(outs, dim=1), full, atol=1e-4, rtol=1e-4)
