#!/usr/bin/env python3
"""WS-F proxy ablation campaign over the spec section-9 knobs.

Proxy recipe: 800 steps @4K + 400 steps @16K (deliberately crossing the first
stage transition), then quality + efficiency evals. One-factor-at-a-time off
the P0 spec-default anchor; Round 2 ("best") configs are filled in manually
after inspecting the summary CSV.

    python scripts/run_ablations.py --device cuda --out runs/ablations \
        --ids P0 P1 P2 P3
    python scripts/run_ablations.py --smoke --out runs/ablations-smoke

Each run writes runs/ablations/<ID>/ via the standard pipeline, plus one row
in runs/ablations/summary.csv.

Resumable by construction: each ablation ID checkpoints under
<out>/<ID>/ckpt/ every TrainConfig.checkpoint_every steps, and re-invoking
with the same --out/--ids automatically (a) skips any ID whose
records.json already exists (completed) and (b) resumes any ID whose
checkpoint directory has a partial run, from its latest step. This is what
makes the campaign safe to run across interrupted sessions (Spot preemption
or a Colab disconnect) with no flags to remember.
"""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lbca.config import EvalConfig, ModelConfig, TrainConfig

# One-factor-at-a-time ablation matrix (plan WS-F). "layers" fractions assume
# the campaign base (Llama-3.2-3B, 28 layers); "upper_3q" = upper three
# quarters. P4-P9 start from P0 but are meant to be re-pointed at the proxy
# winner before Round 2 — edit BEST_BASE after inspecting summary.csv.
BEST_BASE = "P0"

ABLATIONS = {
    "P0": {},  # spec-default anchor
    "P1": {"retrofit_layers": "upper_half"},
    "P2": {"retrofit_layers": "upper_3q"},
    "P3": {"retrofit_layers": "all", "local_window": 256},
    "P4": {"local_window": 256},
    "P5": {"local_window": 512},
    "P6": {"block_size_schedule": {0: 32}},
    "P7": {"per_head_scores": True},
    "P8": {"compressed_rope": "block_center"},
    "P9": {"_train": {"distill_lambda": 0.5}},
}


def resolve_layers(spec, n_layers):
    if spec == "upper_3q":
        return list(range(n_layers // 4, n_layers))
    return spec


def proxy_configs(args, n_layers):
    model_cfg = ModelConfig(base_model=args.base_model, warmup_steps=300)
    train_cfg = TrainConfig(
        max_steps=1200,
        length_stages={0: 4096, 800: 16384},
        eval_every=100,
        logits_chunk=2048,
        grad_accum=2,
    )
    eval_cfg = EvalConfig(context_lengths=(4096, 16384), n_repeats=3)
    return model_cfg, train_cfg, eval_cfg


def smoke_configs():
    model_cfg = ModelConfig(retrofit_layers="even", local_window=32,
                            block_size_schedule={0: 8}, warmup_steps=8)
    train_cfg = TrainConfig(max_steps=16, batch_size=2,
                            length_stages={0: 64}, eval_every=8)
    eval_cfg = EvalConfig(context_lengths=(192, 384), niah_depths=(0.25, 0.75),
                          n_repeats=2, bootstrap_iters=100, kv_dtype_bytes=4)
    return model_cfg, train_cfg, eval_cfg


def training_metrics(records):
    """Compact held-out/recovery fields repeated on each summary row."""
    training = records.get("training", {})
    result = next(iter(training.values()), None)
    if not result:
        return {
            "steps_done": None, "aborted": None,
            "best_ppl": None, "final_ppl": None, "final_loss": None,
        }
    ppls = result.get("eval_ppls", [])
    return {
        "steps_done": result.get("steps_done"),
        "aborted": result.get("aborted"),
        "best_ppl": result.get("best_ppl"),
        "final_ppl": ppls[-1][1] if ppls else None,
        "final_loss": result.get("losses", [None])[-1]
        if result.get("losses") else None,
    }


def append_summary_rows(rows, aid, records):
    metrics = training_metrics(records)
    for point in records["frontier"]:
        if point.get("kind") == "retrofit" or point["config"] == "retrofit":
            rows.append({"id": aid, **point, **metrics})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=list(ABLATIONS))
    ap.add_argument("--base-model", default=ModelConfig.base_model)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/ablations")
    ap.add_argument("--corpus-cache", default="runs/corpus_cache.pt")
    ap.add_argument("--corpus-tokens", type=int, default=60_000_000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="rerun IDs even if already completed")
    args = ap.parse_args()

    from lbca.experiments import ByteTokenizer, run_pipeline

    if args.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from lbca.data.synthetic import markov_corpus

        torch.manual_seed(0)
        base = Qwen2ForCausalLM(
            Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=4, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=2048,
                        tie_word_embeddings=False, attn_implementation="eager"))
        tok = ByteTokenizer()
        model_cfg0, train_cfg0, eval_cfg = smoke_configs()
        tokens = markov_corpus(256, 8000, seed=0)
        heldout = markov_corpus(256, 1000, seed=1)
        steps = train_cfg0.max_steps
        device = "cpu"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from lbca.data.corpus import load_mixture

        tok = AutoTokenizer.from_pretrained(args.base_model)
        base = AutoModelForCausalLM.from_pretrained(args.base_model,
                                                    dtype=torch.bfloat16)
        model_cfg0, train_cfg0, eval_cfg = proxy_configs(
            args, base.config.num_hidden_layers)
        mix = load_mixture(tok, n_tokens=args.corpus_tokens,
                           cache_path=args.corpus_cache)
        tokens, heldout = mix.train, mix.heldout
        steps = train_cfg0.max_steps
        device = args.device

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "summary.csv"
    rows = []
    for aid in args.ids:
        out_dir = out_root / aid
        records_path = out_dir / "records.json"
        if records_path.exists() and not args.force:
            print(f"=== {aid}: already completed, skipping "
                  f"(rerun with --force to redo)")
            records = json.loads(records_path.read_text())
            append_summary_rows(rows, aid, records)
            continue

        overrides = dict(ABLATIONS[aid])
        train_overrides = overrides.pop("_train", {})
        if "retrofit_layers" in overrides:
            overrides["retrofit_layers"] = resolve_layers(
                overrides["retrofit_layers"], base.config.num_hidden_layers)
        model_cfg = replace(model_cfg0, **overrides)
        train_cfg = replace(train_cfg0, **train_overrides)

        ckpt_dir = out_dir / "ckpt"
        resume_from = None
        existing = sorted((ckpt_dir / "retrofit").glob("step*.pt")) \
            if (ckpt_dir / "retrofit").exists() else []
        if existing:
            resume_from = str(existing[-1])
            print(f"=== {aid}: resuming from {resume_from}")
        else:
            print(f"=== {aid}: {overrides or 'anchor'} {train_overrides or ''}")

        paths = run_pipeline(base, tok, model_cfg, train_cfg, eval_cfg,
                             str(out_dir), device=device, train_tokens=tokens,
                             train_steps=steps, include_swa=(aid == "P0"),
                             eval_tokens=heldout, run_label=aid,
                             checkpoint_dir=str(ckpt_dir),
                             resume_from=resume_from)
        records = json.loads(Path(paths["records_json"]).read_text())
        append_summary_rows(rows, aid, records)

        # write the summary incrementally so a crash mid-sweep doesn't lose
        # the rows already earned
        with open(summary_path, "w", newline="") as f:
            fields = []
            for row in rows:
                fields.extend(k for k in row if k not in fields)
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
