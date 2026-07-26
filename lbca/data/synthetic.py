"""Synthetic corpora: learnable token streams for training smoke tests, and the
NIAH / multi-hop evaluation generators (spec section 6).

Everything here is deterministic given a seed, which is what makes the
bit-for-bit resume gate (spec section 7.3) testable: batches are a pure
function of the step index, never of iterator state.
"""

import string
from dataclasses import dataclass

import numpy as np
import torch


# ---------------------------------------------------------------- training


def markov_corpus(vocab_size: int, length: int, seed: int = 0, branching: int = 4,
                  table_seed: int = 42):
    """Token stream from a sparse random Markov chain: high-structure, so a
    small model's held-out perplexity can visibly decrease in a short run.

    `table_seed` fixes the transition TABLE (the language); `seed` varies the
    sampled STREAM — held-out data must share the table, not the stream.
    """
    table_rng = np.random.default_rng(table_seed)
    nxt = table_rng.integers(0, vocab_size, size=(vocab_size, branching))
    rng = np.random.default_rng(seed)
    out = np.empty(length, dtype=np.int64)
    tok = int(rng.integers(0, vocab_size))
    for i in range(length):
        out[i] = tok
        tok = int(nxt[tok, rng.integers(0, branching)])
    return torch.from_numpy(out)


def make_get_batch(tokens: torch.Tensor):
    """Deterministic batch indexer: batch is a pure function of (step, shape)."""

    def get_batch(step: int, ctx_len: int, batch_size: int) -> torch.Tensor:
        n_starts = max(1, tokens.shape[0] - ctx_len)
        rows = []
        for i in range(batch_size):
            start = (step * batch_size + i) * 7919 % n_starts  # prime stride
            rows.append(tokens[start : start + ctx_len])
        return torch.stack(rows)

    return get_batch


# ------------------------------------------------------------------- NIAH

FILLER_SENTENCES = [
    "The committee reviewed the quarterly filings without further comment.",
    "Standard provisions apply to all parties unless otherwise stated.",
    "The audit proceeded according to the published schedule.",
    "No material deviations were recorded during the reporting period.",
    "Counsel advised that the existing framework remained adequate.",
    "The board took note of the regional market conditions.",
    "Subsequent amendments shall be circulated to all signatories.",
    "The actuary confirmed the assumptions were within tolerance.",
]


@dataclass
class NIAHCase:
    prompt: str
    answer: str
    depth: float
    target_chars: int


def build_niah_prompt(target_chars: int, depth: float, seed: int = 0) -> NIAHCase:
    """Haystack of filler with one needle fact at fractional `depth`; the
    question asks for the needle's value (exact-match scoring)."""
    rng = np.random.default_rng(seed)
    key = "".join(rng.choice(list(string.ascii_uppercase), size=6))
    value = str(rng.integers(100000, 999999))
    needle = f"The secret code for project {key} is {value}."
    question = (
        f"\n\nQuestion: What is the secret code for project {key}?\nAnswer: The"
        f" secret code for project {key} is"
    )

    body = []
    n_chars = 0
    while n_chars < target_chars:
        s = FILLER_SENTENCES[int(rng.integers(0, len(FILLER_SENTENCES)))]
        body.append(s)
        n_chars += len(s) + 1
    insert_at = int(depth * len(body))
    body.insert(insert_at, needle)
    return NIAHCase(
        prompt=" ".join(body) + question,
        answer=value,
        depth=depth,
        target_chars=target_chars,
    )


# -------------------------------------------------------------- multi-hop

NAMES = ["Arden", "Bellweather", "Corvus", "Danforth", "Eldridge", "Fenwick",
         "Garrick", "Halloway", "Iverson", "Jessop"]
DEPTS = ["Solvency", "Claims", "Reinsurance", "Compliance", "Underwriting",
         "Reserving", "Actuarial", "Audit"]


@dataclass
class MultiHopCase:
    document: str
    question: str
    answer: str
    n_hops: int


def build_multihop_corpus(n_cases: int, filler_chars: int = 2000, seed: int = 0):
    """Synthetic regulated reports: the answer must be assembled across
    sections (policy -> manager -> department -> regulator: 3 hops)."""
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(n_cases):
        policy = f"P-{rng.integers(1000, 9999)}"
        manager = NAMES[int(rng.integers(0, len(NAMES)))]
        dept = DEPTS[int(rng.integers(0, len(DEPTS)))]
        regulator = f"R{rng.integers(10, 99)}"

        facts = [
            f"Section 2 (Portfolio): Policy {policy} is administered by {manager}.",
            f"Section 5 (Personnel): {manager} heads the {dept} department.",
            f"Section 9 (Oversight): The {dept} department reports to regulator {regulator}.",
        ]
        sections = []
        for fact in facts:
            filler = []
            n = 0
            while n < filler_chars // 3:
                s = FILLER_SENTENCES[int(rng.integers(0, len(FILLER_SENTENCES)))]
                filler.append(s)
                n += len(s)
            sections.append(" ".join(filler[: len(filler) // 2]) + " " + fact + " "
                            + " ".join(filler[len(filler) // 2 :]))
        doc = "\n\n".join(sections)
        question = (
            f"\n\nQuestion: Which regulator oversees policy {policy}? "
            f"(Trace: policy -> administrator -> department -> regulator.)\n"
            f"Answer: regulator"
        )
        cases.append(MultiHopCase(document=doc, question=question,
                                  answer=regulator, n_hops=3))
    return cases
