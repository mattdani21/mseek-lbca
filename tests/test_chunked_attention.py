"""WS-A gates: the chunked backend must be numerically equivalent to the
legacy reference over an adversarial grid, preserve the causality hard gate,
and the chunked LM loss must equal the HF loss.
"""

import pytest
import torch

from lbca.lbca_attention import LBCAttention

D, HEADS, KV_HEADS = 64, 4, 2


def make(backend, b, W, C, T_hint=None, **kw):
    torch.manual_seed(0)
    m = LBCAttention(
        hidden_size=D, num_heads=HEADS, num_kv_heads=KV_HEADS,
        block_size=b, local_window=W,
        attn_backend=backend, query_chunk=C, **kw,
    )
    m.eval()
    return m


@pytest.mark.parametrize("T", [7, 37, 64, 130])
@pytest.mark.parametrize("C", [5, 16, 1024])
@pytest.mark.parametrize("b,W", [(1, 1), (4, 4), (4, 8), (8, 4), (8, 130)])
def test_chunked_equals_legacy_grid(T, C, b, W):
    """fp64 equivalence: band-sliced columns are exactly the masked ones."""
    torch.manual_seed(1)
    legacy = make("legacy", b, W, C).double()
    chunked = make("chunked", b, W, C).double()
    chunked.load_state_dict(legacy.state_dict())
    # non-trivial compressor so compressed entries differ from mean pooling
    with torch.no_grad():
        torch.nn.init.normal_(legacy.compressor.proj.weight, std=0.5)
        chunked.compressor.proj.weight.copy_(legacy.compressor.proj.weight)
    x = torch.randn(2, T, D, dtype=torch.float64)
    out_l, _ = legacy(x)
    out_c, _ = chunked(x)
    torch.testing.assert_close(out_c, out_l, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("per_head", [False, True])
@pytest.mark.parametrize("rope_rule", ["block_last", "block_center"])
def test_chunked_equals_legacy_knob_variants(per_head, rope_rule):
    torch.manual_seed(2)
    kw = dict(per_head_scores=per_head, compressed_rope=rope_rule)
    legacy = make("legacy", 4, 8, 11, **kw).double()
    chunked = make("chunked", 4, 8, 11, **kw).double()
    chunked.load_state_dict(legacy.state_dict())
    x = torch.randn(1, 53, D, dtype=torch.float64)
    torch.testing.assert_close(chunked(x)[0], legacy(x)[0], atol=1e-12, rtol=1e-12)


def test_chunked_trailing_partial_block_never_visible():
    """b does not divide T and queries sit in the final partial block: the
    padded compressed entry must stay invisible (fp64 vs legacy)."""
    legacy = make("legacy", 8, 4, 6).double()
    chunked = make("chunked", 8, 4, 6).double()
    chunked.load_state_dict(legacy.state_dict())
    x = torch.randn(1, 29, D, dtype=torch.float64)  # 29 = 3*8 + 5
    torch.testing.assert_close(chunked(x)[0], legacy(x)[0], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("backend", ["legacy", "chunked"])
@pytest.mark.parametrize("query_t", [0, 13, 31, 47])
def test_causality_hard_gate_per_backend(backend, query_t):
    """The Phase-1 hard gate, re-parametrized over attention backends."""
    torch.manual_seed(3)
    m = make(backend, 8, 8, 7).double()
    x = torch.randn(2, 48, D, dtype=torch.float64, requires_grad=True)
    out, _ = m(x)
    out[:, query_t].sum().backward()
    assert torch.all(x.grad[:, query_t + 1 :] == 0)
    assert x.grad[:, : query_t + 1].abs().sum() > 0


def test_checkpointed_chunks_match_uncheckpointed_gradients():
    torch.manual_seed(4)
    base = make("chunked", 4, 8, 8, checkpoint_chunks=False).double()
    ckpt = make("chunked", 4, 8, 8, checkpoint_chunks=True).double()
    ckpt.load_state_dict(base.state_dict())
    base.train(), ckpt.train()
    x = torch.randn(1, 40, D, dtype=torch.float64)

    xa = x.clone().requires_grad_(True)
    base(xa)[0].sum().backward()
    xb = x.clone().requires_grad_(True)
    ckpt(xb)[0].sum().backward()
    torch.testing.assert_close(xa.grad, xb.grad, atol=1e-12, rtol=1e-12)
    for (na, pa), (nb, pb) in zip(
        base.named_parameters(), ckpt.named_parameters()
    ):
        if pa.grad is not None:
            torch.testing.assert_close(pa.grad, pb.grad, atol=1e-12, rtol=1e-12)


def test_chunked_matches_cached_decode():
    """Chunked stateless forward == token-by-token LBCACache decode."""
    from lbca.lbca_attention import LBCACache

    torch.manual_seed(5)
    m = make("chunked", 4, 8, 9)
    x = torch.randn(1, 40, D)
    full, _ = m(x)
    cache = LBCACache()
    outs = [m(x[:, t : t + 1], past_key_values=cache)[0] for t in range(40)]
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_flex_matches_chunked_on_cuda():
    """FlexAttention fast path vs chunked, bf16 tolerance (online softmax is
    not bit-identical). Runs during GPU bring-up: pytest -m gpu"""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(6)
    chunked = make("chunked", 8, 16, 64).cuda()
    flex = make("flex", 8, 16, 64).cuda()
    flex.load_state_dict(chunked.state_dict())
    x = torch.randn(2, 256, D, device="cuda")
    torch.testing.assert_close(flex(x)[0], chunked(x)[0], atol=2e-3, rtol=2e-3)


# ------------------------------------------------------------ chunked LM loss

def test_chunked_lm_loss_matches_hf(tiny_model):
    from lbca.train import causal_lm_loss, chunked_causal_lm_loss

    torch.manual_seed(7)
    batch = torch.randint(0, 255, (2, 37))
    ref = causal_lm_loss(tiny_model, batch)
    for chunk in (5, 16, 100):
        got = chunked_causal_lm_loss(tiny_model, batch, logits_chunk=chunk)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)


def test_chunked_lm_loss_gradients_match_hf(tiny_model):
    import copy

    from lbca.train import causal_lm_loss, chunked_causal_lm_loss

    a = copy.deepcopy(tiny_model)
    b = copy.deepcopy(tiny_model)
    batch = torch.randint(0, 255, (1, 24))
    causal_lm_loss(a, batch).backward()
    chunked_causal_lm_loss(b, batch, logits_chunk=7).backward()
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, atol=1e-6, rtol=1e-5)
