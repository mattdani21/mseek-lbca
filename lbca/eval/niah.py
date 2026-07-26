"""Needle-in-a-haystack retrieval accuracy (spec section 6): one fact planted
at varying fractional depths in filler text; exact-match on the retrieved value.
"""

from dataclasses import asdict

from lbca.config import EvalConfig
from lbca.data.synthetic import build_niah_prompt
from lbca.generate import lbca_generate


def prompt_ids(tokenizer, prompt: str):
    return tokenizer(prompt, return_tensors="pt").input_ids


def default_generate(model, tokenizer, prompt: str = None,
                     max_new_tokens: int = 12, input_ids=None) -> str:
    ids = input_ids if input_ids is not None else prompt_ids(tokenizer, prompt)
    ids = ids.to(next(model.parameters()).device)
    out = lbca_generate(model, ids, max_new_tokens=max_new_tokens,
                        eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def calibrated_niah_case(tokenizer, target_tokens: int, depth: float, seed: int,
                         chars_per_token: float = 4.0, attempts: int = 6):
    """Build a tokenizer-aware prompt close to the requested token length.

    The synthetic generator works in characters. Iteratively rescaling its
    character target removes the fixed four-chars-per-token assumption while
    preserving the human-readable prompt and deterministic case identity.
    Returns the closest case and its already-tokenized ids.
    """
    target_chars = max(1, int(target_tokens * chars_per_token))
    best = None
    for _ in range(attempts):
        case = build_niah_prompt(target_chars, depth, seed=seed)
        ids = prompt_ids(tokenizer, case.prompt)
        actual = int(ids.shape[1])
        distance = abs(actual - target_tokens)
        if best is None or distance < best[0]:
            best = (distance, case, ids)
        if distance <= max(8, int(target_tokens * 0.002)):
            break
        scaled = max(1, int(target_chars * target_tokens / max(actual, 1)))
        if scaled == target_chars:
            scaled += 1 if actual < target_tokens else -1
        target_chars = max(1, scaled)
    return best[1], best[2]


def run_niah(
    model,
    tokenizer,
    cfg: EvalConfig,
    chars_per_token: float = 4.0,
    generate_fn=None,
    config_label: str = "retrofit",
    length_setup=None,
):
    """Returns one record per (length, depth, repeat): {..., 'correct': 0/1}.
    generate_fn(prompt) -> completion string; defaults to greedy LBCA decode.
    length_setup(model, length), if given, is called before each context length
    (e.g. apply the block-size schedule, or the swa equal-memory window). It may
    return a mapping of active evaluation settings to store on every record."""
    use_default_generate = generate_fn is None

    records = []
    for length in cfg.context_lengths:
        setup_meta = {}
        if length_setup is not None:
            setup_meta = length_setup(model, length) or {}
        for depth in cfg.niah_depths:
            for rep in range(cfg.n_repeats):
                seed = hash((length, depth, rep)) % (2**31)
                ids = None
                if tokenizer is not None:
                    case, ids = calibrated_niah_case(
                        tokenizer, length, depth, seed, chars_per_token
                    )
                else:
                    case = build_niah_prompt(
                        int(length * chars_per_token), depth, seed=seed
                    )
                completion = (
                    default_generate(model, tokenizer, input_ids=ids)
                    if use_default_generate
                    else generate_fn(case.prompt)
                )
                records.append(
                    {
                        "task": "niah",
                        "config": config_label,
                        "context_len": length,
                        "repeat": rep,
                        "correct": int(case.answer in completion),
                        "actual_context_len": (
                            int(ids.shape[1]) if ids is not None else None
                        ),
                        **setup_meta,
                        **{k: v for k, v in asdict(case).items()
                           if k in ("depth", "answer")},
                    }
                )
    return records
