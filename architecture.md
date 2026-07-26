# LBCA Retrofit — Architecture & Build Specification

**Artifact:** a 3B open-weight dense LLM retrofitted with Lightweight Block-Compressed Attention (LBCA), continued-pretrained to recover quality, and benchmarked for long-context efficiency on commodity hardware.

**Audience:** an autonomous coding agent (e.g. Claude Code). This document is the spec of record. Build against it phase by phase; do not skip the acceptance gates.

-----

## 0. How to use this document

1. Work in the phases defined in §7, in order. Each phase has acceptance tests. **Do not start a phase until the previous phase’s tests pass.** Report results at each gate and stop for review.
1. Spec-driven development: write the acceptance test for a component *before* its implementation where practical.
1. There is an open-source DeepSeek-V4 inference implementation. Treat it as a **correctness reference (oracle)**, not a base to fork. LBCA is a deliberately simplified, single-branch derivative.
1. The single most important invariant is **causality** (§3.3). The Phase-1 causality test is non-negotiable; a model that fails it is invalid regardless of how good its loss looks.
1. Where this spec says “knob” or “design decision,” the value is a default I chose — flag it, keep it configurable, do not hardcode.

-----

## 1. System overview

The base model is a pretrained dense decoder-only transformer (~3B params) using RoPE and grouped-query attention (GQA). LBCA replaces the **key/value path** of a configurable subset of attention layers. Query and output projections are untouched. A new, small, trainable compressor learns to pool every `b` tokens of K and V into one entry. After grafting, a short continued-pretraining phase (LoRA on attention projections + full training of the compressor) recovers language quality. Evaluation measures the efficiency-versus-quality frontier.

Repo layout:

```
lbca/
  config.py            # dataclass configs (model, train, eval)
  lbca_attention.py    # the LBCA nn.Module (the core artefact)
  graft.py             # surgery: swap attention in selected layers of a HF model
  schedule.py          # dense->compressed warm-up + block-size schedule
  train.py             # continued-pretraining loop (LoRA + compressor)
  data/                # corpus loaders (C4/RedPajama subset; synthetic eval corpus)
  eval/
    niah.py            # needle-in-a-haystack
    multihop.py        # multi-hop QA over synthetic regulated docs
    efficiency.py      # KV-cache, latency, max-context measurements
    frontier.py        # join quality+efficiency, bootstrap CIs, plots
  tests/               # acceptance tests per phase
```

Stack: PyTorch, Hugging Face `transformers` + `peft`, `datasets`, `numpy`, `matplotlib`. Training on CUDA (GCP L4/A100). Evaluation on Apple-silicon MPS **and** the CUDA box (two hardware profiles).

-----

## 2. Base model & configuration

Default base: `Qwen2.5-3B` or `Llama-3.2-3B` (both GQA + RoPE). Make the base a config field; do not assume layer-class names — discover the attention module class at runtime.

```python
@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-3B"
    retrofit_layers: str = "even"     # "even" | "upper_half" | list[int]; knob
    block_size_schedule: dict = field(default_factory=lambda: {0: 16, 16384: 64})  # ctx_len -> b
    local_window: int = 128           # uncompressed recent tokens; knob
    per_head_scores: bool = False     # scalar score per token (default) vs per-kv-head; knob
    compressed_rope: str = "block_last"  # representative position rule; knob
```

> **Design decision:** start by retrofitting *half* the layers (`"even"`), not all. Fraction of retrofitted layers is your primary ablation axis and your safety margin — fewer compressed layers means less quality loss.

-----

## 3. LBCA mechanism (the core)

### 3.1 What it computes

For a layer’s K and V (shape `[B, T, n_kv, hd]`) and a per-token score `s = compressor(H)`:

1. Partition the sequence into contiguous blocks of `b` tokens.
1. Within each block, softmax the scores and take a weighted sum of the K and V vectors → one compressed K and one compressed V per block. Result: `[B, ceil(T/b), n_kv, hd]`.
1. A query at position `t` (in block `i = t // b`) attends to: **(a)** the compressed entries of blocks `0 … i-1`, plus **(b)** the *uncompressed* keys/values of the recent `local_window` tokens up to and including `t`.

The KV cache stored per layer is therefore `~ceil(T/b)` compressed entries plus a fixed `local_window` of uncompressed entries — that is the efficiency win.

### 3.2 Reference sketch — compression step (agent must verify against §7 tests)

```python
def compress_kv(K, V, scores, b):
    # K,V: [B,T,H,hd]; scores: [B,T,S] with S in {1, H}
    B, T, H, hd = K.shape
    pad = (b - T % b) % b
    if pad:
        K = F.pad(K, (0,0,0,0,0,pad)); V = F.pad(V, (0,0,0,0,0,pad))
        scores = F.pad(scores, (0,0,0,pad), value=float("-inf"))
    Tc = (T + pad) // b
    K = K.view(B, Tc, b, H, hd); V = V.view(B, Tc, b, H, hd)
    w = torch.softmax(scores.view(B, Tc, b, -1), dim=2)   # within-block
    if w.shape[-1] == 1: w = w.expand(-1, -1, -1, H)
    w = w.unsqueeze(-1)                                    # [B,Tc,b,H,1]
    Kc = (w * K).sum(2); Vc = (w * V).sum(2)              # [B,Tc,H,hd]
    return Kc, Vc, Tc
```

The attention assembly (combine compressed-history + local-window, build the causal mask, apply GQA head expansion, softmax, weighted sum of values, then `o_proj`) is left to the agent to implement **against the tests in §7.1**, because the masking is exactly where bugs hide.

### 3.3 Causality (the invariant that must not break)

- A query in block `i` may attend to compressed blocks `0 … i-1` only. It must **never** see the compressed entry of its own block `i` (that entry contains future tokens of the same block).
- Intra-block dependence is recovered through the uncompressed local window, masked causally in the normal way (`key_pos <= query_pos`).
- During incremental decoding, a block’s compressed entry becomes attendable only once the block is *complete*; until then its tokens live in the local window.

### 3.4 RoPE handling (a knowing approximation)

Rotations do not sum linearly, so compressing RoPE’d keys is not exact. Default scheme (`compressed_rope="block_last"`): apply RoPE to queries at their true position; apply RoPE to each **compressed** key once, using the position of its block’s last token; apply RoPE to local-window keys at their true positions. This is an approximation and a stated limitation of the study. Keep the rule configurable; an alternative knob is block-centre position.

-----

## 4. Grafting (`graft.py`)

- Load the HF model. For each layer index in `retrofit_layers`, replace its attention module with an `LBCAttention` that **reuses the original `q_proj`, `k_proj`, `v_proj`, `o_proj` weights** and adds the new `compressor`.
- Initialise the compressor so that, at step 0, behaviour is close to the dense model: initialise compressor weights to ~0 so within-block weights start near-uniform (mean pooling), and set the schedule so the model runs effectively dense during warm-up (see §5).
- Preserve the model’s `forward` signature, KV-cache interface, and generation compatibility.

-----

## 5. Continued pretraining (`train.py`, `schedule.py`)

- **Warm-up:** first 1000 steps run the retrofitted layers in *dense* mode (bypass compression) so optimisation starts from the intact model; then switch on compression. (Implement as a hard switch or a gate that ramps 0→1; gate is gentler — knob.)
- **Trainable params:** LoRA (rank 8, alpha 16) on all attention projection matrices; the compressor trained fully. Everything else frozen.
- **Staged length:** 4K → 16K → 64K. Apply `block_size_schedule` so `b` rises with context (16 then 64).
- **Optim:** ≤5000 steps, batch 4, lr 2e-4, cosine decay, grad clip 1.0.
- **Budget:** ~150 GPU-hours on L4/A100 (GCP). Log perplexity on a held-out long-document set every N steps; an upward perplexity break is the abort signal.
- **Corpus:** subset of C4 or RedPajama, packed to the target length.
- Checkpoint + resume must be exact (save LoRA + compressor + schedule state + optimizer).

-----

## 6. Evaluation (`eval/`)

**Efficiency** (analytically predictable — assert measured ≈ formula): KV-cache bytes/token, total KV memory at each length, per-token decode latency, max context within the 24 GiB unified-memory budget of the target Apple-silicon device. Run on both hardware profiles (Apple-silicon MPS, single CUDA GPU); report each separately — unified vs discrete memory may change the curve shape, which is itself a finding.

**Quality:** needle-in-a-haystack retrieval accuracy (fact at varying depths) and exact-match on a multi-hop QA set over synthetic actuarial/legal reports where the answer must be assembled from several sections.

**Stats:** ≥3 repeats per configuration; report bootstrap confidence intervals (not small-sample t-tests).

**Output:** `frontier.py` joins quality and efficiency into the efficiency-versus-quality frontier (the headline figure), dense baseline vs retrofit across sequence length.

-----

## 7. Build plan with acceptance gates

### Phase 0 — Scaffold

Repo, configs, deps; load base model; generate coherent text on CUDA and MPS.
**Gate:** `pytest` green; baseline generates sane text on both devices.

### Phase 1 — LBCA in isolation (the critical phase)

Implement `LBCAttention` standalone.
**Gates (all must pass):**

- *Shape:* `[B,T,d] → [B,T,d]`.
- *Compression:* stored KV entries `== ceil(T/b) + local_window`, not `T`.
- **Causality (hard gate):** for random input, `∂ output[:, t] / ∂ input[:, t']` is exactly zero for every `t' > t`. Implement by backprop from a single query position and asserting zero gradient on all future inputs. *If this fails, stop and fix before anything else.*
- *Dense-equivalence oracle:* with `b=1`, `local_window>=T`, and uniform compressor weights, LBCA output matches standard causal attention within `1e-4`.

### Phase 2 — Graft

Swap attention in selected layers; reuse projections; add compressor.
**Gates:** grafted forward shape correct; with compressor at init (near-uniform) + warm-up dense mode, grafted-model logits match the dense baseline within tolerance (proves wiring is intact); LoRA targets and trainable-param count match config.

### Phase 3 — Training

LoRA + compressor loop, warm-up, staged length, perplexity logging, checkpoint/resume.
**Gates:** overfit a single batch to near-zero loss (gradients flow); held-out perplexity decreases over a short smoke run; resume reproduces state bit-for-bit on CPU.

### Phase 4 — Evaluation

NIAH, multi-hop, efficiency, bootstrap CIs, both devices.
**Gates:** dense baseline scores near-ceiling NIAH at short context (sanity); measured KV memory matches the analytical formula; frontier plot renders.

### Phase 5 — Experiments

Full runs across 4K–128K, retrofit vs baseline, produce the two figures and the deployment-guidance table.

-----

## 8. Pitfalls (read before coding)

1. **Causal leak** via the current block’s compressed entry — the #1 failure. The Phase-1 causality gate exists to catch it.
1. **RoPE-on-compressed** is approximate (§3.4); document it, don’t pretend it’s exact.
1. **Length-extension instability** at the 16K/64K transitions; mitigate with the dense warm-up, LoRA, and the perplexity abort signal.
1. **MPS quirks:** some ops/dtypes are unsupported on Apple-silicon; keep eval in fp32 or bf16 and guard device-specific paths. Train on CUDA only.
1. **GQA layout:** compress the `n_kv` heads, expand to `n_q` heads at attention time; don’t assume `n_q == n_kv`.
1. **Don’t fork DeepSeek-V4 kernels** (TileLang/MegaMoE); they won’t port. Pure PyTorch, correctness over speed.

-----

## 9. Open knobs to expose (not hardcode)

`retrofit_layers` fraction · `block_size` schedule · `local_window` · `per_head_scores` · `compressed_rope` rule · warm-up (hard switch vs gate) · LoRA rank/alpha. These are your ablation axes and your thesis’s “design search” (Hevner guideline six).
