#!/usr/bin/env python3
"""Live demo: chat with a whole book on commodity hardware.

Prefills the document through LBCACache in chunks with a live KV counter
showing actual stored entries/bytes against the projected DENSE requirement,
then drops into interactive Q&A (greedy decode through the same cache).

    python scripts/demo_chat.py --model <hf-id-or-path> --file book.txt \
        --device mps --retrofit-layers all
    python scripts/demo_chat.py --smoke --file book.txt   # tiny model, CPU
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lbca.config import ModelConfig
from lbca.eval.efficiency import measured_cache_bytes
from lbca.experiments import ByteTokenizer, model_geometry
from lbca.graft import graft_model, set_gate
from lbca.lbca_attention import LBCACache


def load(args):
    if args.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        model = Qwen2ForCausalLM(
            Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=4, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=131072,
                        tie_word_embeddings=False, attn_implementation="eager"))
        return model, ByteTokenizer(), "cpu"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    return model, tok, args.device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ModelConfig.base_model)
    ap.add_argument("--load-checkpoint",
                    help="trained campaign checkpoint (.pt) to load the "
                         "LoRA+compressor state from; omit for the untrained "
                         "graft (zero-init = mean pooling)")
    ap.add_argument("--file", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--retrofit-layers", default="all")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--local-window", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--compare-dense", action="store_true",
                    help="also print what a dense cache would need")
    args = ap.parse_args()

    model, tok, device = load(args)
    model = model.to(device).eval()
    layers = (args.retrofit_layers if args.retrofit_layers in
              ("even", "upper_half", "all")
              else [int(i) for i in args.retrofit_layers.split(",")])
    cfg = ModelConfig(retrofit_layers=layers,
                      block_size_schedule={0: args.block_size},
                      local_window=args.local_window)
    graft_model(model, cfg)
    if args.load_checkpoint:
        from lbca.config import TrainConfig
        from lbca.graft import setup_lora
        from lbca.train import load_trainable_only

        model = setup_lora(model, TrainConfig())
        step = load_trainable_only(args.load_checkpoint, model)
        print(f"loaded trained state from {args.load_checkpoint} (step {step})")
    set_gate(model, 1.0)
    geo = model_geometry(model)

    text = Path(args.file).read_text(errors="replace")
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    T = ids.shape[1]
    dtype_bytes = next(model.parameters()).element_size()
    per_entry = 2 * geo["n_kv_heads"] * geo["head_dim"] * dtype_bytes
    n_layers = geo["n_lbca_layers"] + geo["n_dense_layers"]
    dense_bytes = T * n_layers * per_entry
    print(f"document: {T:,} tokens | layers retrofitted: "
          f"{geo['n_lbca_layers']}/{n_layers}")
    if args.compare_dense:
        print(f"projected DENSE KV cache at this length: "
              f"{dense_bytes / 2**30:.2f} GiB")

    cache = LBCACache()
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, T, args.chunk):
            logits = model(ids[:, s:s + args.chunk], past_key_values=cache,
                           use_cache=True).logits
            done = min(s + args.chunk, T)
            held = measured_cache_bytes(cache)
            print(f"\r  prefill {done:,}/{T:,} tokens | cache: "
                  f"{held / 2**20:,.1f} MiB (dense would be "
                  f"{done * n_layers * per_entry / 2**20:,.1f} MiB)",
                  end="", flush=True)
    print(f"\nprefill done in {time.perf_counter() - t0:.1f}s; final cache "
          f"{measured_cache_bytes(cache) / 2**20:,.1f} MiB vs dense "
          f"{dense_bytes / 2**20:,.1f} MiB "
          f"({dense_bytes / max(measured_cache_bytes(cache), 1):.1f}x)")

    print("\nAsk about the document (empty line to quit).")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        prompt = f"\n\nQuestion: {q}\nAnswer:"
        q_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            logits = model(q_ids, past_key_values=cache, use_cache=True).logits
            out = []
            for _ in range(64):
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                tok_id = int(nxt)
                if tok.eos_token_id is not None and tok_id == tok.eos_token_id:
                    break
                out.append(tok_id)
                logits = model(nxt, past_key_values=cache,
                               use_cache=True).logits
        print(tok.decode(out, skip_special_tokens=True))


if __name__ == "__main__":
    main()
