# LBCA Study Guide — Track 2: Advanced

*Assumes comfort with basic deep learning. Sections are numbered to match the
[beginner track](study-guide-beginner.md). Every claim here is either tested
in `tests/` or computable from `lbca/eval/efficiency.py` — references inline.
The spec of record is [../architecture.md](../architecture.md).*

---

## 1–3. Exact attention

For queries/keys/values `Q, K, V ∈ ℝ^{T×d}` per head:

```
Attention(Q, K, V) = softmax(QKᵀ / √d + M) V
```

with causal mask `M_{tu} = 0` if `u ≤ t`, else `−∞`. Reference implementation:
`reference_dense_attention` in `tests/test_phase1_lbca.py` — the oracle every
LBCA configuration is checked against.

**RoPE** (rotary position embeddings): instead of adding position vectors,
each (q, k) pair of channels is rotated by an angle proportional to absolute
position, `θ_i = pos · base^{−2i/d}`. Because rotations compose, `q_t · k_u`
depends only on the *relative* offset `t − u`. Implementation mirroring HF
exactly: `LBCARotaryEmbedding`, `rotate_half`, `apply_rope` in
`lbca/lbca_attention.py`. This is also the root of LBCA's one knowing
approximation (section 8).

**GQA** (grouped-query attention): `n_kv < n_q` — several query heads share
one KV head, dividing cache size by `n_q / n_kv`. The KV tensors are expanded
back to `n_q` heads at attention time (`LBCAttention._expand_kv`; spec pitfall
5: never assume `n_q == n_kv`).

## 4–6. KV-cache memory arithmetic

Per token, per layer, a dense cache stores K and V for each KV head:

```
bytes/token = 2 · n_layers · n_kv · head_dim · dtype_bytes
```

(`analytic_kv_bytes` in `lbca/eval/efficiency.py`.) Worked table, bf16:

| model | layers | n_kv | hd | KiB/token | @4K | @32K | @128K | native ctx |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | 36 | 2 | 128 | 36 | 0.14 GiB | 1.1 GiB | 4.5 GiB | 32K |
| Llama-3.2-3B | 28 | 8 | 128 | 112 | 0.44 GiB | 3.5 GiB | **14.0 GiB** | 128K |

Inverting the formula against the evaluated deployment budget
(`max_context_within_budget`): 24 GiB minus 6,425,585,664 bytes of model
weights and 1.5 GiB of runtime allowance leaves 17,733,605,376 bytes
(approximately 16.5 GiB) for KV. That gives a dense analytic maximum of
**154,624 tokens** and **304,343 tokens** for the evaluated half-layer LBCA
retrofit. Semantic quality was measured only through the model's native 128K
range, so the latter is a storage boundary rather than a quality result.

Two campaign-relevant corollaries (see plan WS-0):

- Qwen2.5-3B is a *weak showcase*: extreme GQA means its dense 128K cache
  nearly fits anyway, and its 32K-native RoPE poisons any ≥64K comparison.
- Retrofitting only half the layers caps total savings below 2× because the
  untouched dense half dominates. The evaluated configuration reaches 1.97×
  analytic capacity under the stated KV budget.

## 7a. LBCA compression math

For a layer's K, V `[B, T, n_kv, hd]` and per-token scores `s = compressor(H)`
(`[B, T, S]`, `S ∈ {1, n_kv}`): partition the sequence into blocks of `b`
tokens; within block `j`,

```
w = softmax(s[j·b : (j+1)·b])            # within-block, per kv-head if S=n_kv
K̃_j = Σ_i w_i K_{j·b+i}     Ṽ_j = Σ_i w_i V_{j·b+i}
```

— one compressed entry per block (`compress_kv`, verified against the spec
sketch in `tests/test_phase1_lbca.py::test_compress_kv_*`). Two deliberate
design points:

- **Zero-init ⇒ exact mean pooling.** The compressor's weight starts at 0, so
  scores are constant, the within-block softmax is uniform, and step-0
  behaviour is the least-surprising summary (spec §4).
- **No bias, on purpose.** A bias shifts every score in a block equally, and
  softmax is shift-invariant — the parameter would be *structurally
  gradient-dead* (`Compressor` docstring).

## 7b. The visibility rule and the entry-count formula

The spec left the attention assembly to the implementer ("the masking is
exactly where bugs hide"). This repo's rule, for a query at position `t` with
window `W` and block size `b`:

```
win_start = max(0, t − W + 1)
n_vis     = win_start // b           # blocks ENTIRELY older than the window
visible   = compressed blocks 0..n_vis−1  ∪  raw tokens n_vis·b .. t
```

The raw span *snaps down* to a block boundary. Proof sketch of exactly-once
coverage: token `u ≤ t` in block `j` — if `j < n_vis` its block is complete
and entirely pre-window, so it is seen compressed (once); else `u ≥ n_vis·b`,
so it is seen raw (once). No overlap, no gap. Two corollaries, both tested:

- **b=1 reduction:** with `b = 1`, blocks are single tokens and the compressed
  entry *is* the token (softmax over one element), so LBCA is exactly dense
  attention — both Phase-1 oracles
  (`test_dense_oracle_b1_full_window`, `..._b1_window1_exercises_compressed_path`).
- **Entry count** after `T` tokens (`analytic_entries`, and the measured==
  formula gate in `tests/test_phase4_eval.py`):

```
entries(T) = T//b  +  T − (max(0, T−W) // b)·b      ≈ T/b + (W..W+b−1)
```

E.g. `T=131072, b=64, W=256` → 2048 + 256 = **2304 entries vs 131072 dense
(56.9×)**.

## 7c. The causality invariant and how it is tested

A query must never see its own block's compressed entry — that entry contains
its future. The rule above guarantees it (`n_vis·b ≤ win_start ≤ t`, so the
query's own block is never "entirely older"). The test is stronger than the
usual "loss looks fine": backprop from a single output position and assert the
gradient on every later *input* is **exactly zero** —
`test_causality_exact_zero_gradient`. Exactness is achievable because masked
logits are filled with the dtype minimum: `exp(min − max)` underflows to
`0.0`, so blocked paths carry literally no gradient. (Fill with `−1e9` and the
test still passes; fill via multiplication tricks and it won't.)

## 8. RoPE on compressed keys — the knowing approximation

Rotations don't sum linearly: `Σ w_i R(θ_i) k_i ≠ R(θ̃) Σ w_i k_i`. LBCA pools
the **un-rotated** keys, then rotates the compressed key *once* at a
representative position — the block's last token by default
(`compressed_rope="block_last"`; `"block_center"` is the ablation knob, P8 in
the campaign). Every key in a block is therefore treated as if it sat at one
position — up to `b−1` positions of error at `b=64`. This is a stated
limitation, not a bug: the NIAH depth×length heatmap
(`plot_niah_heatmap`) localizes where it bites, and the raw-window boundary
`depth = 1 − W/T` is drawn on the figure because needles newer than that line
are seen raw and should be unaffected.

## 9. Retrofit engineering

- **Grafting** (`lbca/graft.py`): attention modules are discovered
  *structurally* (any submodule owning q/k/v/o projection Linears), never by
  class name; the original `nn.Linear` objects are reused — the Phase-2 gate
  asserts object identity, and that dense-mode (gate 0) grafted logits equal
  the baseline's.
- **Trainables**: LoRA (r=8, α=16) on q/k/v/o + the compressor trained fully;
  everything else frozen. The Phase-2 gate checks the trainable-parameter
  count against the closed-form expectation.
- **Warm-up** is a convex blend `out = (1−g)·dense + g·compressed`
  (`WarmupSchedule`; hard-switch mode is the knob). Gate 0 is *exactly* the
  base model — which is also the self-distillation trick: the teacher is
  obtained by disabling the LoRA adapters and setting gate 0, no second model
  copy (`_distill_kl` in `lbca/train.py`).
- **Stability**: staged lengths 4K→16K→64K, per-stage LR rescale, a held-out
  perplexity *abort signal*, and bit-for-bit checkpoint resume (batches are a
  pure function of the step index — `tests/test_phase3_train.py`).

## 10. Inference: the cache lifecycle and chunking

`LBCACache` per layer holds compressed entries (rotated, for all *complete*
blocks) plus an un-rotated raw tail. Per forward:
`append → compress_completed → attend → trim`, where trim drops raw entries
older than any future query's snapped window start. A block's compressed entry
exists from the moment the block completes but only becomes *attendable* once
it is entirely outside the window.

Long contexts never materialize T×T logits anywhere:

- **Training/prefill** use the query-chunked backend
  (`_compressed_attend_chunked`): per query chunk `[s, e)`, attend to the
  compressed slice `[0, n_vis(e−1))` plus the raw band
  `[n_vis(s)·b, e)` (width ≤ C+W+b−2), one *joint* softmax. Dropped columns
  are exactly the always-masked ones, so this is numerically equivalent to
  the reference path (fp64 grid test, `tests/test_chunked_attention.py`).
  A FlexAttention fused kernel covers CUDA (`attn_backend="flex"`).
- **The LM loss is chunked too** (`chunked_causal_lm_loss`): at 64K with a
  128K vocabulary, full logits are ~16 GiB *per sequence* — attention was not
  the only OOM.

## 11. The comparison landscape

| approach | what is stored for old tokens | what is learned | when introduced | retrofit-friendly? |
|---|---|---|---|---|
| sliding window + sinks (StreamingLLM) | nothing (evicted) + a few sink tokens | nothing | inference-time | yes — and it is this repo's equal-memory control (`kv_mode="swa"`) |
| H2O | a score-selected subset; rest evicted | nothing (heuristic on attention mass) | inference-time | yes |
| **LBCA (this repo)** | **one learned weighted summary per block** | **tiny scorer + LoRA** | **retrofit + short CPT** | **by design** |
| DeepSeek MLA | full history, but each token's KV projected to a low-rank latent | projections, at pretrain time | pretraining | no (changes the architecture) |
| landmark / gist tokens | learned summary *tokens* trained through attention | the summary tokens' embeddings | finetune | partially |

The swa row is the scientific control: at *matched KV budget*
(`equal_memory_window`), it provides a descriptive comparison between eviction
and learned summaries. Because the trained arms differ in exposure and
trainable structure, a quality gap is not an architecture-only causal effect.

## 12. Exercises

1. **Derive** `analytic_entries` from the visibility rule, then verify against
   a live cache: `measure_cache_entries` vs the formula for `(T, b, W) =
   (1000, 16, 128)`.
2. **Implement** a `block_first` representative-position rule in
   `representative_positions` and run the Phase-1 gates
   (`pytest tests/test_phase1_lbca.py`). Which tests care, and why not all?
3. **Break causality on purpose:** in `visible_blocks`, change `// b` so a
   query can see its own block's compressed entry, and watch
   `test_causality_exact_zero_gradient` fail with a nonzero future gradient.
   Note *which* positions leak — does it match your prediction?
4. **Equal-memory windows:** compute `equal_memory_window(T, 64, 256, 4)` for
   T ∈ {4K, 32K, 128K}. Why must W′ grow with T for the comparison to be fair?
5. **Reproduce the headline:** using `max_context_within_budget`, confirm that
   the stated approximately 16.5 GiB KV budget gives 154,624 dense tokens and
   304,343 tokens for the evaluated half-layer retrofit. Then explain why the
   second value is an analytic storage boundary rather than evidence of useful
   generation beyond the native 128K range.
