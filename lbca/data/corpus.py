"""Real continued-pretraining corpora.

C4 averages ~400 tokens/doc — packing it to 64K teaches nothing about
long-range structure. The campaign default is a weighted mixture dominated by
genuinely long documents (books, papers), packed document-aware (long docs
contiguous, EOS-separated) so the 64K stage sees real long-range dependencies.

Determinism/holdout contract: the held-out split is by DOCUMENT (never by
offset within the flat stream), and the result is a flat token tensor consumed
through lbca.data.synthetic.make_get_batch, keeping batches a pure function of
the step index (the bit-for-bit resume gate relies on this).
"""

import os
from dataclasses import dataclass
from typing import Callable, List, Optional

import torch

# Phrases that must never appear in training data: they would contaminate the
# NIAH / multi-hop evaluations (lbca/data/synthetic.py templates).
CONTAMINATION_MARKERS = (
    "secret code for project",
    "is administered by",
    "reports to regulator",
)

# Campaign default mixture: ~50% books, ~20% papers, ~30% general web.
DEFAULT_MIXTURE = (
    {"name": "emozilla/pg19", "config": None, "split": "train",
     "weight": 0.5, "text_field": "text", "min_doc_tokens": 8192},
    # arxiv papers, parquet-native (armanc/scientific_papers ships a loader
    # script, which recent `datasets` refuses: "Dataset scripts are no longer
    # supported"). arxiver stores full paper text in the `markdown` field.
    {"name": "neuralwork/arxiver", "config": None, "split": "train",
     "weight": 0.2, "text_field": "markdown", "min_doc_tokens": 2048},
    {"name": "allenai/c4", "config": "en", "split": "train",
     "weight": 0.3, "text_field": "text", "min_doc_tokens": 0},
)


@dataclass
class MixtureResult:
    train: torch.Tensor
    heldout: torch.Tensor
    doc_counts: dict


def _tokenize_stream(tokenizer, stream, text_field, min_doc_tokens, eos):
    for doc in stream:
        text = doc[text_field]
        if any(marker in text for marker in CONTAMINATION_MARKERS):
            continue  # eval-contamination guard
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) < min_doc_tokens:
            continue
        if eos is not None:
            ids = ids + [eos]
        yield torch.tensor(ids, dtype=torch.long)


def load_mixture(
    tokenizer,
    specs=DEFAULT_MIXTURE,
    n_tokens: int = 1_000_000_000,
    holdout_every: int = 50,
    cache_path: Optional[str] = None,
    _loader: Optional[Callable] = None,
) -> MixtureResult:
    """Stream each source until its token quota (weight * n_tokens) is filled.
    Every `holdout_every`-th accepted document goes to the held-out split.
    Pre-tokenized result is cached to `cache_path` (re-streaming a 1B-token
    corpus per run wastes GPU-box wall time).

    `_loader(name, config, split)` is injectable for tests; defaults to
    datasets.load_dataset(..., streaming=True).
    """
    if cache_path and os.path.exists(cache_path):
        blob = torch.load(cache_path, weights_only=True)
        return MixtureResult(blob["train"], blob["heldout"], blob["doc_counts"])

    if _loader is None:
        from datasets import load_dataset

        def _loader(name, config, split):
            return load_dataset(name, config, split=split, streaming=True)

    eos = tokenizer.eos_token_id
    train_chunks: List[torch.Tensor] = []
    heldout_chunks: List[torch.Tensor] = []
    doc_counts = {}
    for spec in specs:
        quota = int(spec["weight"] * n_tokens)
        got, n_docs = 0, 0
        # A single unavailable/renamed/script-based source must not sink the
        # whole build: skip it with a warning and carry on with the rest. The
        # corpus is then smaller (fewer tokens), which train() tolerates —
        # get_batch wraps around the available stream.
        try:
            stream = _loader(spec["name"], spec.get("config"), spec["split"])
            for ids in _tokenize_stream(
                tokenizer, stream, spec["text_field"], spec["min_doc_tokens"], eos
            ):
                n_docs += 1
                if n_docs % holdout_every == 0:
                    heldout_chunks.append(ids)
                else:
                    train_chunks.append(ids)
                    got += ids.shape[0]
                if got >= quota:
                    break
        except Exception as e:
            print(f"[load_mixture] WARNING: skipping source {spec['name']!r} "
                  f"({type(e).__name__}: {e}); corpus will be smaller.")
        doc_counts[spec["name"]] = n_docs

    result = MixtureResult(
        train=torch.cat(train_chunks) if train_chunks else torch.zeros(0, dtype=torch.long),
        heldout=torch.cat(heldout_chunks) if heldout_chunks else torch.zeros(0, dtype=torch.long),
        doc_counts=doc_counts,
    )
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(
            {"train": result.train, "heldout": result.heldout,
             "doc_counts": result.doc_counts},
            cache_path,
        )
    return result


def load_packed_corpus(
    tokenizer,
    dataset_name: str = "allenai/c4",
    dataset_config: str = "en",
    split: str = "train",
    n_tokens: int = 50_000_000,
    text_field: str = "text",
):
    """Single-source packing (kept for compatibility; prefer load_mixture for
    long-context CPT)."""
    spec = {"name": dataset_name, "config": dataset_config, "split": split,
            "weight": 1.0, "text_field": text_field, "min_doc_tokens": 0}
    return load_mixture(tokenizer, specs=(spec,), n_tokens=n_tokens,
                        holdout_every=10**9).train[:n_tokens]
