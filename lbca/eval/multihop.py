"""Multi-hop QA over synthetic regulated documents (spec section 6): the answer
must be assembled from facts spread across sections; exact match on the final
hop's value. Evaluated at every eval context length (filler scaled to target).
"""

from lbca.config import EvalConfig
from lbca.data.synthetic import build_multihop_corpus
from lbca.eval.niah import default_generate, prompt_ids


def run_multihop(
    model,
    tokenizer,
    cfg: EvalConfig,
    n_cases: int = 20,
    chars_per_token: float = 4.0,
    generate_fn=None,
    config_label: str = "retrofit",
    context_lengths=None,
    filler_chars: int = None,
    context_len: int = None,
    length_setup=None,
):
    """Returns one record per (length, case, repeat) with exact-match 'correct'.

    Filler is scaled so each document targets the given context length. The
    legacy (filler_chars, context_len) single-length form is still accepted.
    """
    use_default_generate = generate_fn is None
    if context_lengths is None:
        context_lengths = (context_len or min(cfg.context_lengths),)

    records = []
    for length in context_lengths:
        setup_meta = {}
        if length_setup is not None:
            setup_meta = length_setup(model, length) or {}
        chars = filler_chars if filler_chars is not None else int(
            length * chars_per_token
        )
        # Calibrate once per target length with a representative case. Exact
        # per-case lengths are still recorded below.
        if tokenizer is not None and filler_chars is None:
            best = None
            for _ in range(5):
                probe = build_multihop_corpus(1, filler_chars=chars, seed=0)[0]
                probe_ids = prompt_ids(tokenizer, probe.document + probe.question)
                actual = int(probe_ids.shape[1])
                distance = abs(actual - length)
                if best is None or distance < best[0]:
                    best = (distance, chars)
                if distance <= max(8, length * 0.002):
                    break
                chars = max(1, int(chars * length / max(actual, 1)))
            chars = best[1]
        for rep in range(cfg.n_repeats):
            cases = build_multihop_corpus(n_cases, filler_chars=chars, seed=rep)
            encoded = [
                prompt_ids(tokenizer, c.document + c.question)
                for c in cases
            ] if tokenizer is not None else [None] * len(cases)
            for i, case in enumerate(cases):
                ids = encoded[i]
                completion = (
                    default_generate(model, tokenizer, input_ids=ids)
                    if use_default_generate
                    else generate_fn(case.document + case.question)
                )
                records.append(
                    {
                        "task": "multihop",
                        "config": config_label,
                        "context_len": length,
                        "case": i,
                        "repeat": rep,
                        "correct": int(case.answer in completion),
                        "answer": case.answer,
                        "actual_context_len": (
                            int(ids.shape[1]) if ids is not None else None
                        ),
                        **setup_meta,
                    }
                )
    return records
