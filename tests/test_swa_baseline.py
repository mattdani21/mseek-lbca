"""WS-B gates: the equal-memory sliding-window (StreamingLLM-style) baseline.

Proves the harness can run a no-compression control at matched KV budget:
entry accounting, causality, dense reduction, prefill/decode equivalence.
"""

import pytest
import torch

from lbca.eval.efficiency import (
    analytic_entries,
    analytic_entries_swa,
    equal_memory_window,
)
from lbca.lbca_attention import LBCACache, LBCAttention

D, HEADS, KV_HEADS = 64, 4, 2


def make_swa(W, n_sink, **kw):
    torch.manual_seed(0)
    m = LBCAttention(
        hidden_size=D, num_heads=HEADS, num_kv_heads=KV_HEADS,
        block_size=8, local_window=W, kv_mode="swa", n_sink=n_sink,
        query_chunk=kw.pop("query_chunk", 16), **kw,
    )
    m.eval()
    return m


def test_swa_cache_entries_match_formula():
    for T, W, ns in [(7, 16, 4), (40, 16, 4), (128, 16, 0), (100, 32, 8)]:
        m = make_swa(W, ns)
        cache = LBCACache()
        with torch.no_grad():
            for t in range(T):
                m(torch.randn(1, 1, D), past_key_values=cache)
        assert cache.entries(0) == analytic_entries_swa(T, W, ns), (T, W, ns)
        assert cache.layers[0]["kc"].shape[2] == 0  # nothing compressed


@pytest.mark.parametrize("query_t", [0, 9, 23, 39])
def test_swa_causality_exact_zero_gradient(query_t):
    torch.manual_seed(1)
    m = make_swa(W=8, n_sink=4).double()
    x = torch.randn(2, 40, D, dtype=torch.float64, requires_grad=True)
    out, _ = m(x)
    out[:, query_t].sum().backward()
    assert torch.all(x.grad[:, query_t + 1 :] == 0)
    assert x.grad[:, : query_t + 1].abs().sum() > 0


def test_swa_full_window_no_sink_equals_dense():
    """W >= T, n_sink=0: swa degenerates to dense causal attention."""
    m = make_swa(W=64, n_sink=0)
    x = torch.randn(2, 64, D)
    out, _ = m(x)
    m.gate = 0.0
    ref, _ = m(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_swa_prefill_matches_incremental_decode():
    torch.manual_seed(2)
    m = make_swa(W=8, n_sink=4)
    x = torch.randn(1, 40, D)
    full, _ = m(x)
    cache = LBCACache()
    outs = [m(x[:, t : t + 1], past_key_values=cache)[0] for t in range(40)]
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-4, rtol=1e-4)


def test_swa_chunked_prefill_matches_full():
    torch.manual_seed(3)
    m = make_swa(W=8, n_sink=4)
    x = torch.randn(1, 37, D)
    full, _ = m(x)
    cache = LBCACache()
    outs = []
    for lo, hi in [(0, 13), (13, 25), (25, 37)]:
        outs.append(m(x[:, lo:hi], past_key_values=cache)[0])
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-4, rtol=1e-4)


def test_equal_memory_window_matches_lbca_budget():
    T, b, W, ns = 4096, 16, 128, 4
    W_eq = equal_memory_window(T, b, W, ns)
    assert analytic_entries_swa(T, W_eq, ns) == analytic_entries(T, b, W)


def test_swa_sinks_actually_attended_at_long_range():
    """A query far past the window must still see sink tokens: perturbing a
    sink token changes the output; perturbing an evicted non-sink token does
    not (eviction is the point of the baseline)."""
    torch.manual_seed(4)
    m = make_swa(W=8, n_sink=2).double()
    x = torch.randn(1, 64, D, dtype=torch.float64)
    base, _ = m(x)
    x_sink = x.clone()
    x_sink[:, 1] += 1.0  # sink position
    out_sink, _ = m(x_sink)
    assert (out_sink[:, -1] - base[:, -1]).abs().max() > 0
    x_evicted = x.clone()
    x_evicted[:, 20] += 1.0  # neither sink nor within window of t=63
    out_ev, _ = m(x_evicted)
    torch.testing.assert_close(out_ev[:, -1], base[:, -1], atol=0, rtol=0)
