#!/usr/bin/env python3
"""Campaign entry point: full retrofit-vs-baseline experiment.

Real run (CUDA GPU):
    python scripts/run_experiments.py --device cuda --out runs/f1 \
        --run-label f1 --checkpoint-dir runs/f1/ckpt

Resume after a spot preemption:
    python scripts/run_experiments.py --device cuda --out runs/f1 \
        --run-label f1 --checkpoint-dir runs/f1/ckpt \
        --resume-from runs/f1/ckpt/retrofit/step002500.pt

Apple-silicon evaluation profile (evaluates the CUDA-trained checkpoint):
    python scripts/run_experiments.py --device mps --eval-only \
        --run-label f1 --arms dense,retrofit \
        --load-checkpoint runs/f1/ckpt/retrofit/step004000.pt --out runs/mps_f1

Tiny smoke (no downloads, CPU, ~2 min) — same code path as the test suite:
    python scripts/run_experiments.py --smoke --out runs/smoke
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lbca.config import EvalConfig, ModelConfig, TrainConfig


def parse_schedule(text):
    """'0:16,16384:64' -> {0: 16, 16384: 64}"""
    out = {}
    for part in text.split(","):
        k, v = part.split(":")
        out[int(k)] = int(v)
    return out


def tiny_setup(args):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from lbca.data.synthetic import markov_corpus
    from lbca.experiments import ByteTokenizer

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(
        Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                    num_hidden_layers=4, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=2048,
                    tie_word_embeddings=False, attn_implementation="eager")
    )
    model_cfg = ModelConfig(retrofit_layers="even", local_window=32,
                            block_size_schedule={0: 8}, warmup_steps=8)
    train_cfg = TrainConfig(max_steps=32, batch_size=2,
                            length_stages={0: 64}, eval_every=16,
                            checkpoint_every=16)
    eval_cfg = EvalConfig(context_lengths=(256, 512), niah_depths=(0.25, 0.75),
                          n_repeats=3, bootstrap_iters=300, kv_dtype_bytes=4)
    tokens = markov_corpus(256, 16000, seed=0)
    heldout = markov_corpus(256, 600, seed=1)
    return model, ByteTokenizer(), model_cfg, train_cfg, eval_cfg, tokens, heldout, 32


def real_setup(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lbca.data.corpus import load_mixture

    model_cfg = ModelConfig(base_model=args.base_model,
                            retrofit_layers=args.retrofit_layers)
    # 64K training requires the chunked loss + micro-batching (WS-A)
    train_cfg = TrainConfig(logits_chunk=2048, grad_accum=4,
                            stage_lr_scale={65536: 0.5})
    eval_cfg = EvalConfig()
    tok = AutoTokenizer.from_pretrained(model_cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.base_model, dtype=torch.bfloat16
    )
    hf = model.config
    native_ctx = getattr(hf, "max_position_embeddings", 0)
    assert hf.num_key_value_heads < hf.num_attention_heads, \
        "base must be GQA (spec section 2)"
    if native_ctx < max(eval_cfg.context_lengths):
        print(f"WARNING: base native context {native_ctx} < eval max "
              f"{max(eval_cfg.context_lengths)}; the dense baseline will "
              f"degrade past its trained range and confound long-length "
              f"comparisons (dissertation section 3.2).")
    tokens = heldout = None
    if not args.eval_only:
        mix = load_mixture(tok, n_tokens=args.corpus_tokens,
                           cache_path=args.corpus_cache)
        tokens, heldout = mix.train, mix.heldout
    return model, tok, model_cfg, train_cfg, eval_cfg, tokens, heldout, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny random model, CPU, no downloads")
    ap.add_argument("--base-model", default=ModelConfig.base_model)
    ap.add_argument("--retrofit-layers", default="even",
                    help='"even" | "upper_half" | "all" | comma list of indices')
    ap.add_argument("--local-window", type=int, default=None)
    ap.add_argument("--block-schedule", default=None,
                    help='e.g. "0:16,16384:64" or "0:64" (F2 flat schedule)')
    ap.add_argument("--lengths", default=None,
                    help='eval context lengths, e.g. "4096,16384,32768,65536,131072"')
    ap.add_argument("--depths", default=None,
                    help='NIAH depths, e.g. "0.1,0.2,...,0.9" (widen for the heatmap)')
    ap.add_argument("--steps", type=int, default=None,
                    help="override train steps (proxy runs)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/out")
    ap.add_argument("--run-label", default=None,
                    help="stable result identity; non-dense arms become "
                         "<label>_retrofit / <label>_swa")
    ap.add_argument("--arms", default=None,
                    help='subset to run, e.g. "dense,retrofit" or "swa"')
    ap.add_argument("--train-swa", action="store_true",
                    help="give the eviction arm the matched CPT budget")
    ap.add_argument("--checkpoint-dir", default=None,
                    help="root for resumable checkpoints (per-arm subdirs)")
    ap.add_argument("--resume-from", default=None,
                    help="explicit checkpoint; with --checkpoint-dir set, the "
                         "latest checkpoint is AUTO-resumed when omitted")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore existing checkpoints and restart from step 0")
    ap.add_argument("--swa-resume-from", default=None)
    ap.add_argument("--load-checkpoint", default=None,
                    help="eval-only: load trained retrofit state (MPS profile)")
    ap.add_argument("--swa-load-checkpoint", default=None)
    ap.add_argument("--corpus-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--corpus-cache", default="runs/corpus_cache.pt")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip continued pretraining (e.g. MPS eval profile)")
    args = ap.parse_args()

    from lbca.experiments import run_pipeline

    setup = tiny_setup if args.smoke else real_setup
    model, tok, mcfg, tcfg, ecfg, tokens, heldout, steps = setup(args)
    device = "cpu" if args.smoke else args.device

    if args.retrofit_layers not in ("even", "upper_half", "all") and not args.smoke:
        mcfg.retrofit_layers = [int(i) for i in args.retrofit_layers.split(",")]
    if args.local_window is not None:
        mcfg.local_window = args.local_window
    if args.block_schedule:
        mcfg.block_size_schedule = parse_schedule(args.block_schedule)
    if args.lengths:
        ecfg.context_lengths = tuple(int(x) for x in args.lengths.split(","))
    if args.depths:
        ecfg.niah_depths = tuple(float(x) for x in args.depths.split(","))
    if args.steps is not None:
        steps = args.steps
    arms = tuple(args.arms.split(",")) if args.arms else None

    paths = run_pipeline(
        model, tok, mcfg, tcfg, ecfg, args.out, device=device,
        train_tokens=tokens, train_steps=steps, eval_tokens=heldout,
        arms=arms, train_swa=args.train_swa,
        checkpoint_dir=args.checkpoint_dir, fresh=args.fresh,
        resume_from=args.resume_from, swa_resume_from=args.swa_resume_from,
        load_trained=args.load_checkpoint,
        swa_load_trained=args.swa_load_checkpoint,
        run_label=args.run_label,
    )
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
