"""LBCAttention: the core LBCA nn.Module (spec section 3).

Visibility rule (design decision, flagged per spec section 0.5)
----------------------------------------------------------------
For a query at absolute position t with local window W and block size b:

    win_start = max(0, t - W + 1)
    n_vis     = win_start // b           # blocks ENTIRELY older than the window

- Compressed entries visible: blocks 0 .. n_vis-1 (each fully complete and fully
  outside the local window -> never the query's own block: causality, section 3.3).
- Uncompressed keys visible: positions n_vis*b .. t. The window is snapped DOWN
  to the block boundary so a block straddling the window edge is seen raw, not
  twice and not partially. Every past token is attendable exactly once, either
  compressed or raw. With b=1 and W >= T this reduces exactly to dense causal
  attention (the section 7.1 oracle).

RoPE (section 3.4, knowing approximation): queries and raw local keys are
rotated at true positions; K is compressed UN-rotated and the compressed key is
rotated once at the block's representative position ("block_last" default,
"block_center" alternative knob).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RoPE helpers (mirror HF Llama/Qwen2 conventions so grafting is drop-in)
# ---------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd]; cos/sin: [B, T, hd]."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


class LBCARotaryEmbedding(nn.Module):
    """Standard RoPE; same math as HF default rotary embeddings."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        """position_ids: [B, T] -> cos, sin [B, T, head_dim] in x.dtype."""
        inv_freq = self.inv_freq.to(device=position_ids.device)
        freqs = position_ids[..., None].float() * inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


# ---------------------------------------------------------------------------
# Compression step (reference sketch from spec section 3.2, verified by tests)
# ---------------------------------------------------------------------------


def compress_kv(K: torch.Tensor, V: torch.Tensor, scores: torch.Tensor, b: int):
    """Pool every b tokens of K and V into one entry via score-softmax weights.

    K, V: [B, T, H, hd]; scores: [B, T, S] with S in {1, H}.
    Returns Kc, Vc: [B, Tc, H, hd] and Tc = ceil(T / b).
    """
    B, T, H, hd = K.shape
    pad = (b - T % b) % b
    if pad:
        K = F.pad(K, (0, 0, 0, 0, 0, pad))
        V = F.pad(V, (0, 0, 0, 0, 0, pad))
        scores = F.pad(scores, (0, 0, 0, pad), value=float("-inf"))
    Tc = (T + pad) // b
    K = K.view(B, Tc, b, H, hd)
    V = V.view(B, Tc, b, H, hd)
    w = torch.softmax(scores.view(B, Tc, b, -1), dim=2)  # within-block
    if w.shape[-1] == 1:
        w = w.expand(-1, -1, -1, H)
    w = w.unsqueeze(-1)  # [B, Tc, b, H, 1]
    Kc = (w * K).sum(2)
    Vc = (w * V).sum(2)  # [B, Tc, H, hd]
    return Kc, Vc, Tc


def representative_positions(
    Tc: int, b: int, total_len: int, rule: str, device, offset_blocks: int = 0
) -> torch.Tensor:
    """Absolute RoPE position assigned to each compressed block (section 3.4)."""
    j = torch.arange(offset_blocks, offset_blocks + Tc, device=device)
    if rule == "block_last":
        pos = j * b + (b - 1)
    elif rule == "block_center":
        pos = j * b + (b - 1) // 2
    else:
        raise ValueError(f"unknown compressed_rope rule {rule!r}")
    return pos.clamp(max=max(total_len - 1, 0))


# ---------------------------------------------------------------------------
# KV cache for incremental decoding (spec sections 3.1, 3.3)
# ---------------------------------------------------------------------------


class LBCACache:
    """Per-layer cache: compressed entries for complete blocks + raw recent tail.

    Raw entries are stored UN-rotated (rotated on the fly at their absolute
    positions); compressed entries are stored rotated at their representative
    position. A block's compressed entry is created the moment the block
    completes, but only becomes *attendable* once it is fully outside the local
    window (visibility rule in the module). Raw entries older than every future
    query's snapped window start are trimmed.

    Also implements enough of the HF Cache protocol (`update`,
    `get_seq_length`, `get_mask_sizes`) that the NON-grafted dense layers of a
    mixed model can use the same cache object during generation.
    """

    is_compileable = False

    def __init__(self):
        self.layers: dict = {}   # grafted layers: LBCA state
        self.dense: dict = {}    # non-grafted layers: plain (k, v) tensors

    def seen(self, layer_idx: int) -> int:
        st = self.layers.get(layer_idx)
        return 0 if st is None else st["seen"]

    # ---- HF Cache protocol (for dense layers / model-level masking) --------

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        """Plain dense-cache append, used by non-grafted attention layers."""
        if layer_idx in self.dense:
            k, v = self.dense[layer_idx]
            key_states = torch.cat([k, key_states], dim=2)
            value_states = torch.cat([v, value_states], dim=2)
        self.dense[layer_idx] = (key_states, value_states)
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self.layers:
            return self.layers[layer_idx]["seen"]
        if layer_idx in self.dense:
            return self.dense[layer_idx][0].shape[2]
        return 0

    def get_mask_sizes(self, q_length: int, layer_idx: int):
        return self.get_seq_length(layer_idx) + q_length, 0

    def entries(self, layer_idx: int) -> int:
        """Stored KV entries (compressed + raw + sinks) for the accounting."""
        st = self.layers[layer_idx]
        return st["kc"].shape[2] + st["k_raw"].shape[2] + st["k_sink"].shape[2]

    def append(self, layer_idx, k, v, scores):
        """k, v: [B, n_kv, S, hd] un-rotated; scores: [B, S, S_dim]."""
        st = self.layers.get(layer_idx)
        if st is None:
            B, H, _, hd = k.shape
            st = {
                "k_raw": k.new_zeros(B, H, 0, hd),
                "v_raw": v.new_zeros(B, H, 0, hd),
                "scores_raw": scores.new_zeros(B, 0, scores.shape[-1]),
                "kc": k.new_zeros(B, H, 0, hd),
                "vc": v.new_zeros(B, H, 0, hd),
                "k_sink": k.new_zeros(B, H, 0, hd),   # swa mode only
                "v_sink": v.new_zeros(B, H, 0, hd),
                "raw_start": 0,
                "seen": 0,
            }
            self.layers[layer_idx] = st
        st["k_raw"] = torch.cat([st["k_raw"], k], dim=2)
        st["v_raw"] = torch.cat([st["v_raw"], v], dim=2)
        st["scores_raw"] = torch.cat([st["scores_raw"], scores], dim=1)
        st["seen"] += k.shape[2]
        return st

    def compress_completed(self, layer_idx, module):
        """Compress every complete block not yet compressed (no-op in swa mode)."""
        st = self.layers[layer_idx]
        if module.kv_mode == "swa":
            return
        b = module.block_size
        n_complete = st["seen"] // b
        n_done = st["kc"].shape[2]
        if n_complete <= n_done:
            return
        lo = n_done * b - st["raw_start"]          # raw index of first new block
        hi = n_complete * b - st["raw_start"]
        k_blk = st["k_raw"][:, :, lo:hi]           # [B, H, nb*b, hd]
        v_blk = st["v_raw"][:, :, lo:hi]
        s_blk = st["scores_raw"][:, lo:hi]
        Kc, Vc, Tc = compress_kv(
            k_blk.transpose(1, 2), v_blk.transpose(1, 2), s_blk, b
        )
        rep = representative_positions(
            Tc, b, total_len=st["seen"], rule=module.compressed_rope,
            device=k_blk.device, offset_blocks=n_done,
        )
        cos, sin = module.rope(k_blk, rep.unsqueeze(0))
        Kc = apply_rope(Kc.transpose(1, 2), cos, sin)  # [B, H, Tc, hd]
        st["kc"] = torch.cat([st["kc"], Kc], dim=2)
        st["vc"] = torch.cat([st["vc"], Vc.transpose(1, 2)], dim=2)

    def trim(self, layer_idx, module):
        """Drop raw entries no future query can see.

        lbca mode: snapped-window rule (raw kept back to the block boundary).
        swa mode: plain sliding window, but sink tokens (abs pos < n_sink) are
        captured into a separate store before they fall out of the tail.
        """
        st = self.layers[layer_idx]
        W = module.local_window
        t_last = st["seen"] - 1
        if module.kv_mode == "swa":
            keep_from = max(0, t_last - W + 1)
            ns = module.n_sink
            have = st["k_sink"].shape[2]
            want = min(ns, keep_from)
            if want > have:
                lo = have - st["raw_start"]
                hi = want - st["raw_start"]
                st["k_sink"] = torch.cat(
                    [st["k_sink"], st["k_raw"][:, :, lo:hi]], dim=2)
                st["v_sink"] = torch.cat(
                    [st["v_sink"], st["v_raw"][:, :, lo:hi]], dim=2)
        else:
            n_vis = max(0, t_last - W + 1) // module.block_size
            keep_from = n_vis * module.block_size
        drop = keep_from - st["raw_start"]
        if drop > 0:
            st["k_raw"] = st["k_raw"][:, :, drop:]
            st["v_raw"] = st["v_raw"][:, :, drop:]
            st["scores_raw"] = st["scores_raw"][:, drop:]
            st["raw_start"] = keep_from


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class Compressor(nn.Module):
    """Per-token pooling scores. Zero-init so step-0 pooling is uniform (mean),
    keeping the grafted model close to the dense base (spec section 4).
    No bias: within-block softmax is invariant to a constant score shift, so a
    bias would be a structurally gradient-dead parameter."""

    def __init__(self, hidden_size: int, n_scores: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, n_scores, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


class LBCAttention(nn.Module):
    """Drop-in causal attention with block-compressed KV history.

    `gate` in [0, 1] blends dense (0) and compressed (1) outputs — the warm-up
    knob from spec section 5. Dense mode (gate == 0) skips compression entirely.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: Optional[int] = None,
        block_size: int = 16,
        local_window: int = 128,
        per_head_scores: bool = False,
        compressed_rope: str = "block_last",
        rope_theta: float = 10000.0,
        qkv_bias: bool = True,
        layer_idx: int = 0,
        attn_backend: str = "chunked",
        query_chunk: int = 1024,
        checkpoint_chunks: bool = True,
        kv_mode: str = "lbca",
        n_sink: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim or hidden_size // num_heads
        self.n_rep = num_heads // num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.block_size = block_size
        self.local_window = local_window
        self.per_head_scores = per_head_scores
        self.compressed_rope = compressed_rope
        self.layer_idx = layer_idx
        self.attn_backend = attn_backend
        self.query_chunk = query_chunk
        self.checkpoint_chunks = checkpoint_chunks
        self.kv_mode = kv_mode
        self.n_sink = n_sink
        self.gate = 1.0
        self.is_causal = True

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)
        self.compressor = Compressor(hidden_size, num_kv_heads if per_head_scores else 1)
        # Replaced with the host model's rotary embedding when grafted, so the
        # retrofit inherits any rope scaling of the base.
        self.rotary_emb = LBCARotaryEmbedding(self.head_dim, rope_theta)

    # -- helpers -----------------------------------------------------------

    @property
    def dense_mode(self) -> bool:
        return self.gate <= 0.0

    def rope(self, x_like: torch.Tensor, position_ids: torch.Tensor):
        """cos, sin at arbitrary absolute positions, shape [B, P, head_dim]."""
        return self.rotary_emb(x_like, position_ids)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        """GQA: [B, n_kv, T, hd] -> [B, n_q, T, hd] (spec pitfall 5)."""
        if self.n_rep == 1:
            return x
        return x.repeat_interleave(self.n_rep, dim=1)

    def _qkv(self, hidden_states: torch.Tensor):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    @staticmethod
    def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """mask True = attendable. Uses dtype-min fill: masked weights underflow
        to exactly 0, so the causality gradient test can demand exact zeros.
        Softmax is upcast to fp32 only from half precision — fp32/fp64 stay in
        native dtype (a downcast would break chunked==legacy equivalence)."""
        dt = logits.dtype
        neg = torch.finfo(dt).min
        logits = logits.masked_fill(~mask, neg)
        if dt in (torch.float16, torch.bfloat16):
            return torch.softmax(logits.float(), dim=-1).to(dt)
        return torch.softmax(logits, dim=-1)

    # -- visibility rule (single source of truth) ---------------------------

    def visible_blocks(self, query_pos: torch.Tensor) -> torch.Tensor:
        """Number of compressed blocks attendable by each query position."""
        win_start = (query_pos - self.local_window + 1).clamp(min=0)
        return win_start // self.block_size

    # -- dense path ---------------------------------------------------------

    def _dense_attend(self, q, k, v, query_pos, key_pos):
        """Standard causal attention. q roped, k roped, [B, H, *, hd]."""
        k = self._expand_kv(k)
        v = self._expand_kv(v)
        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
        mask = key_pos[None, :] <= query_pos[:, None]  # [Tq, Tk]
        attn = self._masked_softmax(logits, mask[None, None])
        return torch.matmul(attn, v)  # [B, H, Tq, hd]

    # -- compressed path (stateless full forward) ----------------------------

    def _compressed_attend_full(self, hidden_states, q_roped, k_unroped, v, scores, pos):
        B, _, T, hd = k_unroped.shape
        b, W = self.block_size, self.local_window
        device = hidden_states.device

        Kc, Vc, Tc = compress_kv(
            k_unroped.transpose(1, 2), v.transpose(1, 2), scores, b
        )  # [B, Tc, n_kv, hd]
        rep = representative_positions(Tc, b, total_len=T, rule=self.compressed_rope, device=device)
        cos_r, sin_r = self.rope(hidden_states, rep.unsqueeze(0))
        Kc = apply_rope(Kc.transpose(1, 2), cos_r, sin_r)  # [B, n_kv, Tc, hd]
        Vc = Vc.transpose(1, 2)

        cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
        k_local = apply_rope(k_unroped, cos, sin)

        Kc, Vc = self._expand_kv(Kc), self._expand_kv(Vc)
        k_local, v_local = self._expand_kv(k_local), self._expand_kv(v)

        logits_c = torch.matmul(q_roped, Kc.transpose(-1, -2)) * self.scaling  # [B,H,T,Tc]
        logits_l = torch.matmul(q_roped, k_local.transpose(-1, -2)) * self.scaling  # [B,H,T,T]

        n_vis = self.visible_blocks(pos)  # [T]
        j = torch.arange(Tc, device=device)
        u = pos
        mask_c = j[None, :] < n_vis[:, None]                                   # [T, Tc]
        mask_l = (u[None, :] >= (n_vis * b)[:, None]) & (u[None, :] <= pos[:, None])  # [T, T]

        logits = torch.cat([logits_c, logits_l], dim=-1)
        mask = torch.cat([mask_c, mask_l], dim=-1)[None, None]
        attn = self._masked_softmax(logits, mask)
        out = torch.matmul(attn[..., :Tc], Vc) + torch.matmul(attn[..., Tc:], v_local)
        return out  # [B, H, T, hd]

    # -- compressed path, query-chunked backend (the long-context default) ----
    #
    # Numerically equivalent to the legacy full path: the columns excluded by
    # band-slicing are exactly those the legacy mask kills, and dtype-min fill
    # underflows to weight 0.0, so dropping them changes neither the softmax
    # denominator nor the value sum. Peak memory per chunk is
    # [B, H, C, T/b + C + W + b] instead of [B, H, T, T].

    def _compressed_attend_chunked(self, hidden_states, q_roped, k_unroped, v, scores, pos):
        B, _, T, hd = k_unroped.shape
        b, C = self.block_size, self.query_chunk
        device = hidden_states.device

        Kc, Vc, Tc = compress_kv(
            k_unroped.transpose(1, 2), v.transpose(1, 2), scores, b
        )
        rep = representative_positions(Tc, b, total_len=T, rule=self.compressed_rope, device=device)
        cos_r, sin_r = self.rope(hidden_states, rep.unsqueeze(0))
        Kc = apply_rope(Kc.transpose(1, 2), cos_r, sin_r)  # [B, n_kv, Tc, hd]
        Vc = Vc.transpose(1, 2)
        cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
        k_local = apply_rope(k_unroped, cos, sin)          # [B, n_kv, T, hd]

        n_vis_all = self.visible_blocks(pos)               # [T]
        use_ckpt = self.checkpoint_chunks and self.training and torch.is_grad_enabled()

        outs = []
        for s in range(0, T, C):
            e = min(s + C, T)
            # Band start from the chunk's FIRST query (smallest n_vis) — using
            # the last query's would silently truncate keys still visible to
            # earlier queries in the chunk.
            n_lo = int(n_vis_all[s])
            n_hi = int(n_vis_all[e - 1])
            band_lo = n_lo * b
            args = (
                q_roped[:, :, s:e],
                Kc[:, :, :n_hi], Vc[:, :, :n_hi],
                k_local[:, :, band_lo:e], v[:, :, band_lo:e],
                n_vis_all[s:e], pos[s:e], pos[band_lo:e],
            )
            if use_ckpt:
                out = torch.utils.checkpoint.checkpoint(
                    self._attend_chunk, *args, use_reentrant=False
                )
            else:
                out = self._attend_chunk(*args)
            outs.append(out)
        return torch.cat(outs, dim=2)

    def _attend_chunk(self, q, kc, vc, kb, vb, n_vis, qpos, upos):
        """One query chunk against its compressed slice + raw band.
        Single JOINT softmax over [compressed ‖ band] — never two attentions
        merged post-hoc. All positions absolute."""
        b = self.block_size
        kc, vc = self._expand_kv(kc), self._expand_kv(vc)
        kb, vb = self._expand_kv(kb), self._expand_kv(vb)
        logits_c = torch.matmul(q, kc.transpose(-1, -2)) * self.scaling
        logits_l = torch.matmul(q, kb.transpose(-1, -2)) * self.scaling
        j = torch.arange(kc.shape[2], device=q.device)
        mask_c = j[None, :] < n_vis[:, None]
        mask_l = (upos[None, :] >= (n_vis * b)[:, None]) & (
            upos[None, :] <= qpos[:, None]
        )
        logits = torch.cat([logits_c, logits_l], dim=-1)
        mask = torch.cat([mask_c, mask_l], dim=-1)[None, None]
        attn = self._masked_softmax(logits, mask)
        nc = kc.shape[2]
        return torch.matmul(attn[..., :nc], vc) + torch.matmul(attn[..., nc:], vb)

    # -- compressed path, FlexAttention fused kernel (CUDA fast path) ----------

    _flex_compiled = None  # class-level cache: compile flex_attention once

    @classmethod
    def _get_flex_attention(cls):
        """flex_attention must be torch.compile'd to emit a fused kernel —
        called eager it materializes the full scores matrix, defeating the
        point of the fast path. Compile lazily once; fall back to eager if
        compilation is unavailable (correctness is identical, only memory/
        speed differ, and the chunked backend remains the campaign default)."""
        if cls._flex_compiled is None:
            from torch.nn.attention.flex_attention import flex_attention

            try:
                cls._flex_compiled = torch.compile(flex_attention, dynamic=False)
            except Exception:
                cls._flex_compiled = flex_attention
        return cls._flex_compiled

    def _compressed_attend_flex(self, hidden_states, q_roped, k_unroped, v, scores, pos):
        """One fused kernel over keys = [compressed ‖ local] with the
        visibility rule as a purely arithmetic mask_mod. CUDA only; validated
        against the chunked backend during GPU bring-up (online softmax is not
        bit-identical — tolerance-tested, see tests marked `gpu`)."""
        from torch.nn.attention.flex_attention import create_block_mask

        flex_attention = self._get_flex_attention()

        B, _, T, hd = k_unroped.shape
        b, W = self.block_size, self.local_window
        device = hidden_states.device

        Kc, Vc, Tc = compress_kv(
            k_unroped.transpose(1, 2), v.transpose(1, 2), scores, b
        )
        rep = representative_positions(Tc, b, total_len=T, rule=self.compressed_rope, device=device)
        cos_r, sin_r = self.rope(hidden_states, rep.unsqueeze(0))
        Kc = apply_rope(Kc.transpose(1, 2), cos_r, sin_r)
        Vc = Vc.transpose(1, 2)
        cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
        k_local = apply_rope(k_unroped, cos, sin)

        keys = torch.cat([Kc, k_local], dim=2)   # [B, n_kv, Tc+T, hd]
        vals = torch.cat([Vc, v], dim=2)

        def mask_mod(b_, h_, q_idx, kv_idx):
            n_vis = torch.clamp(q_idx - W + 1, min=0) // b
            u = kv_idx - Tc
            return torch.where(
                kv_idx < Tc,
                kv_idx < n_vis,
                (u >= n_vis * b) & (u <= q_idx),
            )

        block_mask = create_block_mask(
            mask_mod, B=None, H=None, Q_LEN=T, KV_LEN=Tc + T, device=str(device)
        )
        return flex_attention(
            q_roped, keys, vals, block_mask=block_mask,
            scale=self.scaling, enable_gqa=self.n_rep > 1,
        )

    # -- swa baseline path (StreamingLLM-style: sinks + sliding window) --------

    def _swa_attend_full(self, hidden_states, q_roped, k_unroped, v, pos):
        """Equal-memory eviction baseline: no compression, no learning — the
        scientific control. Visible set = sink tokens [0, n_sink) ∪ causal
        window [t-W+1, t]. Query-chunked like the lbca backend."""
        B, _, T, hd = k_unroped.shape
        W, C, ns = self.local_window, self.query_chunk, self.n_sink
        cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
        k_roped = apply_rope(k_unroped, cos, sin)

        outs = []
        for s in range(0, T, C):
            e = min(s + C, T)
            ws = max(0, s - W + 1)
            sink_hi = min(ns, ws)  # sinks not already inside the band
            kk = torch.cat([k_roped[:, :, :sink_hi], k_roped[:, :, ws:e]], dim=2)
            vv = torch.cat([v[:, :, :sink_hi], v[:, :, ws:e]], dim=2)
            upos = torch.cat([pos[:sink_hi], pos[ws:e]])
            outs.append(self._swa_attend_chunk(
                q_roped[:, :, s:e], kk, vv, pos[s:e], upos))
        return torch.cat(outs, dim=2)

    def _swa_attend_chunk(self, q, kk, vv, qpos, upos):
        W, ns = self.local_window, self.n_sink
        kk, vv = self._expand_kv(kk), self._expand_kv(vv)
        logits = torch.matmul(q, kk.transpose(-1, -2)) * self.scaling
        win_start = (qpos - W + 1).clamp(min=0)
        mask = ((upos[None, :] >= win_start[:, None]) | (upos[None, :] < ns)) & (
            upos[None, :] <= qpos[:, None]
        )
        attn = self._masked_softmax(logits, mask[None, None])
        return torch.matmul(attn, vv)

    def _swa_attend_cached(self, hidden_states, q_roped, pos, cache: "LBCACache"):
        st = cache.layers[self.layer_idx]
        device = hidden_states.device
        n_sink_held = st["k_sink"].shape[2]
        sink_pos = torch.arange(0, n_sink_held, device=device)
        raw_pos = torch.arange(st["raw_start"], st["seen"], device=device)
        cos_s, sin_s = self.rope(hidden_states, sink_pos.unsqueeze(0))
        cos_r, sin_r = self.rope(hidden_states, raw_pos.unsqueeze(0))
        kk = torch.cat([
            apply_rope(st["k_sink"], cos_s, sin_s),
            apply_rope(st["k_raw"], cos_r, sin_r),
        ], dim=2)
        vv = torch.cat([st["v_sink"], st["v_raw"]], dim=2)
        upos = torch.cat([sink_pos, raw_pos])
        return self._swa_attend_chunk(q_roped, kk, vv, pos, upos)

    # -- dense stateless branch via SDPA (O(T) memory for the warm-up blend) --

    def _dense_attend_stateless(self, q_roped, k_roped, v):
        k = self._expand_kv(k_roped)
        v = self._expand_kv(v)
        return F.scaled_dot_product_attention(
            q_roped, k, v, is_causal=True, scale=self.scaling
        )

    def _resolve_backend(self, device) -> str:
        if self.attn_backend == "auto":
            return "flex" if device.type == "cuda" else "chunked"
        return self.attn_backend

    # -- compressed path (with LBCACache: prefill chunks or decode steps) -----

    def _compressed_attend_cached(self, hidden_states, q_roped, pos, cache: LBCACache):
        st = cache.layers[self.layer_idx]
        b = self.block_size
        device = hidden_states.device

        kc, vc = st["kc"], st["vc"]            # [B, n_kv, Nc, hd] (roped)
        Nc = kc.shape[2]
        raw_pos = torch.arange(st["raw_start"], st["seen"], device=device)
        cos, sin = self.rope(hidden_states, raw_pos.unsqueeze(0))
        k_local = apply_rope(st["k_raw"], cos, sin)
        v_local = st["v_raw"]

        kc, vc = self._expand_kv(kc), self._expand_kv(vc)
        k_local, v_local = self._expand_kv(k_local), self._expand_kv(v_local)

        logits_c = torch.matmul(q_roped, kc.transpose(-1, -2)) * self.scaling
        logits_l = torch.matmul(q_roped, k_local.transpose(-1, -2)) * self.scaling

        n_vis = self.visible_blocks(pos)  # [S]
        j = torch.arange(Nc, device=device)
        mask_c = j[None, :] < n_vis[:, None]
        mask_l = (raw_pos[None, :] >= (n_vis * b)[:, None]) & (
            raw_pos[None, :] <= pos[:, None]
        )
        logits = torch.cat([logits_c, logits_l], dim=-1)
        mask = torch.cat([mask_c, mask_l], dim=-1)[None, None]
        attn = self._masked_softmax(logits, mask)
        out = torch.matmul(attn[..., :Nc], vc) + torch.matmul(attn[..., Nc:], v_local)
        return out

    # -- forward (HF-compatible signature) ------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        B, T, _ = hidden_states.shape
        device = hidden_states.device
        g = float(self.gate)

        if past_key_values is not None and not isinstance(past_key_values, LBCACache) \
                and not self.dense_mode:
            # Foreign (HF) cache with compression on. A fresh full forward
            # (cache_position starts at 0, e.g. HF auto-created a DynamicCache
            # for a plain model(ids) call) can safely run stateless; an actual
            # continuation cannot, and must fail loudly rather than decode
            # garbage — use LBCACache / lbca.generate for compressed decoding.
            start = (
                int(cache_position[0]) if cache_position is not None
                else past_key_values.get_seq_length(self.layer_idx)
            )
            if start > 0:
                raise ValueError(
                    "LBCAttention with compression requires an LBCACache for "
                    "incremental decoding; HF caches are only supported in "
                    "dense (warm-up) mode."
                )
            past_key_values = None

        q, k, v = self._qkv(hidden_states)
        if isinstance(past_key_values, LBCACache):
            start = past_key_values.seen(self.layer_idx)
            pos = torch.arange(start, start + T, device=device)
            cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
            q_roped = apply_rope(q, cos, sin)
            if self.kv_mode == "swa":
                scores = hidden_states.new_zeros(B, T, 1)  # unused, keeps cache layout
            else:
                scores = self.compressor(hidden_states)
            past_key_values.append(self.layer_idx, k, v, scores)
            past_key_values.compress_completed(self.layer_idx, self)
            if self.kv_mode == "swa":
                out = self._swa_attend_cached(hidden_states, q_roped, pos, past_key_values)
            else:
                out = self._compressed_attend_cached(hidden_states, q_roped, pos, past_key_values)
            past_key_values.trim(self.layer_idx, self)
        elif past_key_values is not None:
            # Foreign (HF) cache, dense mode: standard cached causal attention.
            start = past_key_values.get_seq_length(self.layer_idx)
            pos = torch.arange(start, start + T, device=device)
            cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
            q_roped = apply_rope(q, cos, sin)
            k_roped = apply_rope(k, cos, sin)
            k_all, v_all = past_key_values.update(k_roped, v, self.layer_idx)
            key_pos = torch.arange(k_all.shape[2], device=device)
            out = self._dense_attend(q_roped, k_all, v_all, pos, key_pos)
        else:
            pos = torch.arange(T, device=device)
            cos, sin = self.rope(hidden_states, pos.unsqueeze(0))
            q_roped = apply_rope(q, cos, sin)
            dense = comp = None
            if g < 1.0:
                k_roped = apply_rope(k, cos, sin)
                dense = self._dense_attend_stateless(q_roped, k_roped, v)
            if g > 0.0:
                if self.kv_mode == "swa":
                    comp = self._swa_attend_full(hidden_states, q_roped, k, v, pos)
                else:
                    backend = self._resolve_backend(device)
                    scores = self.compressor(hidden_states)
                    if backend == "legacy":
                        comp = self._compressed_attend_full(
                            hidden_states, q_roped, k, v, scores, pos)
                    elif backend == "flex":
                        comp = self._compressed_attend_flex(
                            hidden_states, q_roped, k, v, scores, pos)
                    elif backend == "chunked":
                        comp = self._compressed_attend_chunked(
                            hidden_states, q_roped, k, v, scores, pos)
                    else:
                        raise ValueError(f"unknown attn_backend {backend!r}")
            if g <= 0.0:
                out = dense
            elif g >= 1.0:
                out = comp
            else:
                out = (1.0 - g) * dense + g * comp

        out = out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out), None
