"""Efficiency measurements (spec section 6): KV-cache size, decode latency,
max context under a memory budget. The cache size is analytically predictable;
the acceptance gate asserts measured == formula.

Stored entries per LBCA layer after T tokens (mirrors LBCACache exactly):

    compressed = T // b                                  (every complete block)
    raw        = T - (max(0, T - W) // b) * b            (snapped local tail)

A dense layer stores T entries. Each entry is K + V = 2 * n_kv * head_dim
elements.
"""

import time
from dataclasses import dataclass

import torch


# ----------------------------------------------------------------- analytic


def analytic_entries(T: int, block_size: int, local_window: int) -> int:
    """KV entries stored by one LBCA layer after T tokens (post-trim)."""
    if T <= 0:
        return 0
    compressed = T // block_size
    keep_from = (max(0, T - local_window) // block_size) * block_size
    raw = T - keep_from
    return compressed + raw


def analytic_entries_swa(T: int, local_window: int, n_sink: int) -> int:
    """KV entries stored by one swa-mode layer (sinks + sliding window)."""
    if T <= 0:
        return 0
    return min(T, local_window) + min(n_sink, max(0, T - local_window))


def equal_memory_window(T: int, block_size: int, local_window: int,
                        n_sink: int) -> int:
    """Sliding-window size W' giving the swa baseline the same KV budget as an
    LBCA layer at length T (length-dependent: LBCA entries grow ~T/b)."""
    return max(1, analytic_entries(T, block_size, local_window) - n_sink)


def analytic_kv_bytes(
    T: int,
    block_size: int,
    local_window: int,
    n_lbca_layers: int,
    n_dense_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    batch: int = 1,
) -> int:
    """Total KV-cache bytes for a retrofitted model at context length T."""
    per_entry = 2 * n_kv_heads * head_dim * dtype_bytes * batch  # K and V
    lbca = analytic_entries(T, block_size, local_window) * n_lbca_layers
    dense = T * n_dense_layers
    return (lbca + dense) * per_entry


def kv_bytes_per_token(T: int, **kw) -> float:
    return analytic_kv_bytes(T, **kw) / max(T, 1)


def max_context_within_budget(budget_bytes: int, hi: int = 1 << 26, **kw) -> int:
    """Largest T whose analytic KV cache fits the budget (binary search;
    analytic_kv_bytes is monotone in T)."""
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if analytic_kv_bytes(mid, **kw) <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo


# ----------------------------------------------------------------- measured


def measure_cache_entries(module, T: int, batch: int = 1, chunk: int = 64) -> int:
    """Run T tokens through a standalone LBCAttention with an LBCACache and
    count what is actually stored. Gate: equals analytic_entries(T, b, W)."""
    from lbca.lbca_attention import LBCACache

    cache = LBCACache()
    device = next(module.parameters()).device
    with torch.no_grad():
        done = 0
        while done < T:
            n = min(chunk, T - done)
            x = torch.randn(batch, n, module.hidden_size, device=device)
            module(x, past_key_values=cache)
            done += n
    return cache.entries(module.layer_idx)


def measured_cache_bytes(cache, dtype_bytes: int = None) -> int:
    """Bytes actually held by an LBCACache (all layers, raw + compressed +
    dense slots)."""
    total = 0
    for st in cache.layers.values():
        for key in ("k_raw", "v_raw", "kc", "vc"):
            t = st[key]
            total += t.numel() * (dtype_bytes or t.element_size())
    for k, v in cache.dense.values():
        total += (k.numel() + v.numel()) * (dtype_bytes or k.element_size())
    return total


@dataclass
class LatencyResult:
    seconds_per_token: float
    n_tokens: int
    context_len: int
    device: str


def _sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


@torch.no_grad()
def measure_decode_latency(
    model,
    prompt_len: int,
    n_tokens: int = 32,
    device: str = "cpu",
    use_lbca_cache: bool = True,
    vocab_size: int = None,
    warmup: int = 4,
) -> LatencyResult:
    """Per-token decode latency at a given context length, LBCA or dense cache."""
    from lbca.lbca_attention import LBCACache

    vocab = vocab_size or model.config.vocab_size
    ids = torch.randint(0, vocab, (1, prompt_len), device=device)
    model.eval()

    if use_lbca_cache:
        from lbca.generate import prefill_chunked

        cache = LBCACache()
        logits = prefill_chunked(model, ids, cache)
    else:
        from transformers import DynamicCache

        cache = DynamicCache()
        logits = model(ids, past_key_values=cache, use_cache=True).logits
    nxt = logits[:, -1].argmax(-1, keepdim=True)

    for i in range(warmup + n_tokens):
        if i == warmup:
            _sync(device)
            t0 = time.perf_counter()
        logits = model(nxt, past_key_values=cache, use_cache=True).logits
        nxt = logits[:, -1].argmax(-1, keepdim=True)
    _sync(device)
    dt = time.perf_counter() - t0
    return LatencyResult(
        seconds_per_token=dt / n_tokens,
        n_tokens=n_tokens,
        context_len=prompt_len + warmup + n_tokens,
        device=device,
    )
