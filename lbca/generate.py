"""Greedy/sampled generation through LBCACache (spec section 4: generation
compatibility). HF `generate` drives foreign caches that LBCA layers refuse in
compressed mode, so compressed decoding goes through this loop instead."""

from typing import Optional

import torch

from lbca.lbca_attention import LBCACache


@torch.no_grad()
def prefill_chunked(model, input_ids: torch.Tensor, cache: LBCACache,
                    chunk: int = 4096):
    """Prefill through the cache in chunks. The cached attention path computes
    logits only against the trimmed raw tail + compressed entries, so chunked
    prefill is O(chunk * (T/b + W + chunk)) per step instead of the O(T^2) a
    single-shot prefill would materialise. Returns the last chunk's logits."""
    logits = None
    for s in range(0, input_ids.shape[1], chunk):
        logits = model(
            input_ids[:, s : s + chunk], past_key_values=cache, use_cache=True
        ).logits
    return logits


@torch.no_grad()
def lbca_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    eos_token_id: Optional[int] = None,
    prefill_chunk: int = 4096,
) -> torch.Tensor:
    """Chunked prefill, then decode token-by-token with a shared LBCACache.
    temperature 0 = greedy."""
    model.eval()
    cache = LBCACache()
    seq = input_ids
    logits = prefill_chunked(model, input_ids, cache, chunk=prefill_chunk)
    for _ in range(max_new_tokens):
        step = logits[:, -1]
        if temperature > 0:
            probs = torch.softmax(step / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1)
        else:
            nxt = step.argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
        if eos_token_id is not None and bool((nxt == eos_token_id).all()):
            break
        logits = model(nxt, past_key_values=cache, use_cache=True).logits
    return seq
