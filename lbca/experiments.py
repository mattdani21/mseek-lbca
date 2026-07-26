"""Phase 5 driver: retrofit vs dense baseline vs equal-memory eviction (swa)
across context lengths, producing the headline figures and the
deployment-guidance table.

The pipeline is scale-agnostic: the CI smoke test runs it end-to-end on a tiny
random model with short contexts; scripts/run_experiments.py runs it on the
real 3B base across 4K-128K on GPU hardware.
"""

import copy
import json
import os
import platform
import sys
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version

import torch

from lbca.config import EvalConfig, ModelConfig, TrainConfig
from lbca.data.synthetic import make_get_batch
from lbca.eval.efficiency import (
    analytic_entries,
    analytic_entries_swa,
    analytic_kv_bytes,
    equal_memory_window,
    max_context_within_budget,
    measure_decode_latency,
)
from lbca.eval.frontier import build_frontier, plot_frontier, write_csv
from lbca.eval.multihop import run_multihop
from lbca.eval.niah import run_niah
from lbca.graft import (
    graft_model,
    lbca_modules,
    set_block_size,
    set_gate,
    set_local_window,
    setup_lora,
)
from lbca.schedule import block_size_for
from lbca.train import code_metadata, train


class ByteTokenizer:
    """Minimal byte-level tokenizer (vocab 256) so the tiny-model smoke
    pipeline can run NIAH/multi-hop without downloading a real tokenizer."""

    eos_token_id = None

    def __call__(self, text: str, return_tensors: str = "pt", **kw):
        ids = torch.tensor([list(text.encode("utf-8", errors="replace"))])

        class _Enc:
            input_ids = ids

        return _Enc()

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace")


# ---------------------------------------------------------------- geometry


def model_geometry(model):
    hf = model.config
    n_lbca = len(lbca_modules(model))
    return {
        "n_lbca_layers": n_lbca,
        "n_dense_layers": hf.num_hidden_layers - n_lbca,
        "n_kv_heads": hf.num_key_value_heads,
        "head_dim": getattr(hf, "head_dim", None)
        or hf.hidden_size // hf.num_attention_heads,
    }


def weights_bytes(model) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def runtime_metadata(device: str) -> dict:
    """Environment and invocation provenance stored beside every result set."""
    packages = {}
    for name in ("torch", "transformers", "peft", "datasets", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "argv": list(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "packages": packages,
        "code": code_metadata(),
        "cuda_device": (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if device.startswith("cuda") and torch.cuda.is_available()
            else None
        ),
    }


def arm_record_label(arm: str, run_label: str = None) -> str:
    """Stable identity used in records; dense is shared across campaigns."""
    return f"{run_label}_{arm}" if run_label and arm != "dense" else arm


def _entries_for(config_kind, length, model_cfg: ModelConfig):
    b = block_size_for(model_cfg.block_size_schedule, length)
    if config_kind == "dense":
        return length, b
    if config_kind == "swa":
        w_eq = equal_memory_window(length, b, model_cfg.local_window,
                                   model_cfg.n_sink)
        return analytic_entries_swa(length, w_eq, model_cfg.n_sink), b
    return analytic_entries(length, b, model_cfg.local_window), b


def efficiency_records(model, model_cfg: ModelConfig, eval_cfg: EvalConfig,
                       config_label: str, config_kind: str = None):
    """Analytic KV bytes per (config, length). config_kind: dense|retrofit|swa."""
    kind = config_kind or config_label
    geo = model_geometry(model)
    per_entry = 2 * geo["n_kv_heads"] * geo["head_dim"] * eval_cfg.kv_dtype_bytes
    n_layers = geo["n_lbca_layers"] + geo["n_dense_layers"]
    recs = []
    for length in eval_cfg.context_lengths:
        entries, b = _entries_for(kind, length, model_cfg)
        if kind == "dense":
            kv = length * n_layers * per_entry
        else:
            kv = (entries * geo["n_lbca_layers"]
                  + length * geo["n_dense_layers"]) * per_entry
        recs.append({"config": config_label, "context_len": length,
                     "block_size": b, "kv_bytes": kv})
    return recs


# ----------------------------------------------------------- config runner


def length_setup_for(model, model_cfg: ModelConfig):
    """Per-length eval setup: apply the block-size schedule, and in swa mode
    the length-dependent equal-memory window."""

    def setup(m, length):
        b = block_size_for(model_cfg.block_size_schedule, length)
        set_block_size(model, b)
        active_window = model_cfg.local_window
        if model_cfg.kv_mode == "swa":
            active_window = equal_memory_window(
                length, b, model_cfg.local_window, model_cfg.n_sink
            )
            set_local_window(model, active_window)
        return {"eval_block_size": b, "eval_local_window": active_window}

    return setup


def quality_records(model, tokenizer, eval_cfg: EvalConfig, config_label: str,
                    model_cfg: ModelConfig = None, multihop_cases: int = 8):
    setup = length_setup_for(model, model_cfg) if model_cfg else None
    recs = run_niah(model, tokenizer, eval_cfg, config_label=config_label,
                    length_setup=setup)
    recs += run_multihop(model, tokenizer, eval_cfg, n_cases=multihop_cases,
                         config_label=config_label,
                         context_lengths=eval_cfg.context_lengths,
                         length_setup=setup)
    return recs


def latency_records(model, eval_cfg: EvalConfig, config_label: str,
                    device: str, use_lbca_cache: bool, n_tokens: int = 16):
    recs = []
    for length in eval_cfg.context_lengths:
        r = measure_decode_latency(model, prompt_len=length, n_tokens=n_tokens,
                                   device=device, use_lbca_cache=use_lbca_cache)
        recs.append({"config": config_label, "context_len": length,
                     "seconds_per_token": r.seconds_per_token, "device": device})
    return recs


def run_config(label, kind, base_model, tokenizer, model_cfg, train_cfg,
               eval_cfg, device, train_tokens=None, train_steps=None,
               checkpoint_dir=None, resume_from=None, load_trained=None,
               eval_batches=None, fresh=False):
    """One arm of the experiment: (optionally graft + CPT), then quality +
    efficiency + latency records. kind: dense | retrofit | swa.

    checkpoint_dir: save resumable checkpoints every train_cfg.checkpoint_every
        steps plus at the final step (spot-instance safety, spec section 5).
    resume_from: checkpoint path to resume training from.
    load_trained: checkpoint path to load trainable params from WITHOUT
        training (the eval-only path, e.g. MPS evals of a CUDA-trained run).
    eval_batches: held-out batches for the perplexity abort signal.
    """
    if kind == "dense":
        model = base_model
        q = quality_records(model, tokenizer, eval_cfg, label)
        e = efficiency_records(model, model_cfg, eval_cfg, label, "dense")
        l = latency_records(model, eval_cfg, label, device, use_lbca_cache=False)
        for record in q + e + l:
            record["kind"] = kind
        return model, q, e, l, None

    cfg = replace(model_cfg, kv_mode="swa") if kind == "swa" else model_cfg
    model = copy.deepcopy(base_model)
    graft_model(model, cfg, ctx_len=min(eval_cfg.context_lengths))
    result = None
    if train_tokens is not None or load_trained:
        peft_model = setup_lora(model, train_cfg)
    if load_trained:
        from lbca.train import load_trainable_only

        step = load_trainable_only(load_trained, peft_model)
        print(f"[{label}] loaded trained state from {load_trained} (step {step})")
    if train_tokens is not None:
        checkpoint_at = None
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            # AUTO-RESUME: if this arm's checkpoint dir already has progress
            # and no explicit resume_from was given, continue from the latest
            # checkpoint instead of silently restarting at step 0 and
            # overwriting earlier files (pass fresh=True / --fresh to force a
            # restart). Zero-padded names make lexicographic sort == numeric.
            if resume_from is None and not fresh:
                import glob as _glob

                existing = sorted(_glob.glob(os.path.join(checkpoint_dir,
                                                          "step*.pt")))
                if existing:
                    resume_from = existing[-1]
                    print(f"[{label}] auto-resuming from {resume_from} "
                          f"(use --fresh to restart from step 0)")
            every = train_cfg.checkpoint_every
            last = train_steps or train_cfg.max_steps

            def checkpoint_at(step, _d=checkpoint_dir, _e=every, _l=last):
                if step % _e == 0 or step == _l:
                    return os.path.join(_d, f"step{step:06d}.pt")
                return None

        result = train(peft_model, cfg, train_cfg, make_get_batch(train_tokens),
                       eval_batches=eval_batches, device=device,
                       max_steps=train_steps, resume_from=resume_from,
                       checkpoint_at=checkpoint_at)
    set_gate(model, 1.0)
    q = quality_records(model, tokenizer, eval_cfg, label, model_cfg=cfg)
    e = efficiency_records(model, cfg, eval_cfg, label, kind)
    l = latency_records(model, eval_cfg, label, device, use_lbca_cache=True)
    for record in q + e + l:
        record["kind"] = kind
    return model, q, e, l, result


# ------------------------------------------------------------------ figures


def plot_quality_vs_length(points, out_path: str,
                           title: str = "NIAH quality vs context length"):
    """Accuracy across context length, one curve per config."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for cfg in sorted({p["config"] for p in points}):
        pts = sorted((p for p in points if p["config"] == cfg),
                     key=lambda p: p["context_len"])
        xs = [p["context_len"] for p in pts]
        ax.plot(xs, [p["accuracy"] for p in pts], marker="o", label=cfg)
        ax.fill_between(xs, [p["ci_lo"] for p in pts], [p["ci_hi"] for p in pts],
                        alpha=0.2)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("accuracy")
    ax.set_xscale("log", base=2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return fig


def plot_niah_heatmap(niah_records, out_path: str, local_window: int = None):
    """Depth x length accuracy heatmap, one panel per config, plus a
    retrofit-dense difference panel. If local_window is given, the depth
    boundary 1 - W/T (needles older than the raw window) is overlaid on
    non-dense panels — compression effects should appear only above it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    configs = sorted({r["config"] for r in niah_records})
    lengths = sorted({r["context_len"] for r in niah_records})
    depths = sorted({r["depth"] for r in niah_records})

    def grid(config):
        g = np.full((len(depths), len(lengths)), np.nan)
        for i, d in enumerate(depths):
            for j, L in enumerate(lengths):
                vals = [r["correct"] for r in niah_records
                        if r["config"] == config and r["depth"] == d
                        and r["context_len"] == L]
                if vals:
                    g[i, j] = sum(vals) / len(vals)
        return g

    grids = {c: grid(c) for c in configs}
    kinds = {
        c: next((r.get("kind") for r in niah_records
                 if r["config"] == c and r.get("kind")), None)
        for c in configs
    }
    panels = list(configs)
    dense_names = [c for c in configs if kinds[c] == "dense" or c == "dense"]
    retrofit_names = [
        c for c in configs if kinds[c] == "retrofit" or c == "retrofit"
    ]
    if dense_names:
        dense_name = dense_names[0]
        for retrofit_name in retrofit_names:
            diff_name = f"{retrofit_name} - {dense_name}"
            grids[diff_name] = grids[retrofit_name] - grids[dense_name]
            panels.append(diff_name)

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4),
                             squeeze=False)
    for ax, name in zip(axes[0], panels):
        g = grids[name]
        diff = name not in configs
        im = ax.imshow(g, aspect="auto", origin="lower",
                       cmap="RdBu" if diff else "viridis",
                       vmin=-1 if diff else 0, vmax=1)
        ax.set_xticks(range(len(lengths)),
                      [f"{L // 1024}K" if L >= 1024 else str(L) for L in lengths])
        ax.set_yticks(range(len(depths)), [f"{d:.2f}" for d in depths])
        ax.set_xlabel("context length")
        ax.set_ylabel("needle depth")
        ax.set_title(name)
        fallback_window = local_window.get(name) if isinstance(local_window, dict) \
            else local_window
        windows = []
        for length in lengths:
            recorded = next(
                (r.get("eval_local_window") for r in niah_records
                 if r["config"] == name and r["context_len"] == length
                 and r.get("eval_local_window") is not None),
                None,
            )
            windows.append(recorded if recorded is not None else fallback_window)
        if (any(w is not None for w in windows)
                and kinds.get(name) != "dense" and name != "dense" and not diff):
            # needles at depth > 1 - W/T sit inside the raw local window
            boundary = [
                1 - w / length if w is not None else float("nan")
                for w, length in zip(windows, lengths)
            ]
            ys = [min(range(len(depths)),
                      key=lambda i: abs(depths[i] - bd))
                  if bd == bd else float("nan") for bd in boundary]
            ax.plot(range(len(lengths)), ys, "w--", lw=1,
                    label="raw-window boundary")
            ax.legend(fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return fig


def plot_recovery(train_result, warmup, stages, out_path: str):
    """Quality recovery during continued pretraining: loss + held-out ppl with
    the warm-up gate ramp and length-stage transitions marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    first = train_result.history_start_step
    steps = range(first + 1, first + len(train_result.losses) + 1)
    ax.plot(steps, train_result.losses, lw=0.8, alpha=0.6, label="train loss")
    if train_result.eval_ppls:
        import math

        xs = [s for s, _ in train_result.eval_ppls]
        ax.plot(xs, [math.log(p) for _, p in train_result.eval_ppls],
                marker="o", color="tab:red", label="held-out log-ppl")
    ax2 = ax.twinx()
    gate_xs = list(range(first, train_result.steps_done + 1))
    ax2.plot(gate_xs, [warmup.gate(s) for s in gate_xs], color="tab:green",
             ls=":", label="gate")
    ax2.set_ylabel("warm-up gate")
    ax2.set_ylim(-0.05, 1.05)
    for stage_step in sorted(stages.stages):
        if first < stage_step <= train_result.steps_done:
            ax.axvline(stage_step, color="gray", ls="--", lw=0.8)
            ax.annotate(f"{stages.stages[stage_step]} ctx", (stage_step, ax.get_ylim()[1]),
                        fontsize=7, rotation=90, va="top")
    ax.set_xlabel("step")
    ax.set_ylabel("loss / log-ppl")
    ax.set_title("Quality recovery during continued pretraining")
    if first:
        ax.text(
            0.01, 0.01,
            f"history available from step {first:,} (legacy checkpoint)",
            transform=ax.transAxes, fontsize=7, color="gray",
        )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return fig


# ---------------------------------------------------------------- guidance


def headline_max_context(model, model_cfg: ModelConfig, eval_cfg: EvalConfig):
    """Max context fitting the memory budget after weights + runtime overhead
    — the money number. Returns {config: analytic max tokens}."""
    geo = model_geometry(model)
    budget = int(eval_cfg.memory_budget_gb * 2**30) - weights_bytes(model) \
        - int(eval_cfg.runtime_overhead_gb * 2**30)
    budget = max(budget, 0)
    n_layers = geo["n_lbca_layers"] + geo["n_dense_layers"]
    b = block_size_for(model_cfg.block_size_schedule,
                       max(eval_cfg.context_lengths))
    out = {
        "budget_bytes_for_kv": budget,
        "dense": max_context_within_budget(
            budget, block_size=1, local_window=0, n_lbca_layers=0,
            n_dense_layers=n_layers, n_kv_heads=geo["n_kv_heads"],
            head_dim=geo["head_dim"], dtype_bytes=eval_cfg.kv_dtype_bytes),
    }
    if geo["n_lbca_layers"]:
        out["retrofit"] = max_context_within_budget(
            budget, block_size=b, local_window=model_cfg.local_window,
            n_lbca_layers=geo["n_lbca_layers"],
            n_dense_layers=geo["n_dense_layers"],
            n_kv_heads=geo["n_kv_heads"], head_dim=geo["head_dim"],
            dtype_bytes=eval_cfg.kv_dtype_bytes)
    return out


def deployment_table(frontier_points, latency, out_path: str, headline=None):
    """Deployment-guidance markdown: headline max-context block, then per
    context length the memory/latency/quality of each config."""
    by_len = {}
    for p in frontier_points:
        by_len.setdefault(p["context_len"], {})[p["config"]] = p
    lat = {}
    for record in latency:
        key = (record["config"], record["context_len"])
        lat.setdefault(key, []).append(record)

    lines = ["# Deployment guidance", ""]
    if headline:
        headlines = headline if isinstance(headline, list) else [headline]
        lines += ["## Max context within the memory budget (analytic)", ""]
        for item in headlines:
            kv_gib = item["budget_bytes_for_kv"] / 2**30
            label = item.get("config")
            if label:
                lines.append(f"**{label}** — KV budget after weights + "
                             f"overhead: **{kv_gib:.1f} GiB**")
            else:
                lines.append(f"KV budget after weights + overhead: "
                             f"**{kv_gib:.1f} GiB**")
            for k in ("dense", "retrofit"):
                if k in item:
                    lines.append(f"- **{k}**: ~{item[k]:,} tokens")
            lines.append("")
    lines += [
        "| context | config | device | KV memory (MiB) | s/token | accuracy (95% CI) | recommendation |",
        "|---|---|---|---|---|---|---|",
    ]
    for length in sorted(by_len):
        cfgs = by_len[length]
        dense = next((p for p in cfgs.values()
                      if p.get("kind") == "dense" or p["config"] == "dense"), None)
        for name, p in sorted(cfgs.items()):
            rec = ""
            is_retrofit = p.get("kind") == "retrofit" or name == "retrofit"
            if dense and is_retrofit:
                mem_saving = (dense["kv_bytes"] or 1) / max(p["kv_bytes"] or 1, 1)
                quality_drop = dense["accuracy"] - p["accuracy"]
                if quality_drop <= 0.05 and mem_saving >= 2:
                    rec = f"retrofit ({mem_saving:.1f}x KV saving, <=5pt quality drop)"
                elif quality_drop > 0.05:
                    rec = f"dense (retrofit drops {quality_drop:.2f} accuracy)"
                else:
                    rec = "either (marginal memory difference)"
            measurements = lat.get((name, length)) or [None]
            for measurement in sorted(
                measurements, key=lambda value: value.get("device", "") if value else ""
            ):
                device = measurement.get("device", "-") if measurement else "-"
                spt = measurement.get("seconds_per_token") if measurement else None
                lines.append(
                    "| {} | {} | {} | {:.1f} | {} | {:.2f} [{:.2f}, {:.2f}] | {} |".format(
                        length, name, device, (p["kv_bytes"] or 0) / 2**20,
                        f"{spt:.4f}" if spt is not None else "-",
                        p["accuracy"], p["ci_lo"], p["ci_hi"],
                        rec,
                    )
                )
    text = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(text)
    return text


# ------------------------------------------------------------------ pipeline


def run_pipeline(
    base_model,
    tokenizer,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    eval_cfg: EvalConfig,
    out_dir: str,
    device: str = "cpu",
    train_tokens: torch.Tensor = None,
    train_steps: int = None,
    bootstrap_iters: int = None,
    include_swa: bool = True,
    train_swa: bool = False,
    arms: tuple = None,
    checkpoint_dir: str = None,
    resume_from: str = None,
    swa_resume_from: str = None,
    load_trained: str = None,
    swa_load_trained: str = None,
    eval_tokens: torch.Tensor = None,
    fresh: bool = False,
    run_label: str = None,
):
    """Full experiment: dense baseline -> retrofit (graft + CPT) -> swa
    equal-memory control -> figures + tables. Returns artifact paths.

    arms: subset of ("dense", "retrofit", "swa") to run this invocation —
        the campaign can train arms in separate (spot-safe, resumable) runs
        and produce the combined report later with scripts/merge_runs.py.
    checkpoint_dir: root for resumable checkpoints (per-arm subdirectories).
    resume_from / swa_resume_from: resume the arm's training mid-run.
    load_trained / swa_load_trained: eval-only load of a trained checkpoint
        (the MPS profile for a CUDA-trained model).
    eval_tokens: held-out token stream for the perplexity abort signal.
    """
    os.makedirs(out_dir, exist_ok=True)
    iters = bootstrap_iters or eval_cfg.bootstrap_iters
    base_model = base_model.to(device)

    if arms is None:
        arms = ("dense", "retrofit", "swa") if include_swa else ("dense", "retrofit")

    eval_batches = None
    if eval_tokens is not None and eval_tokens.shape[0] > 0:
        span = min(4096, max(32, eval_tokens.shape[0] // 4))
        eval_batches = [
            eval_tokens[i * span : (i + 1) * span].unsqueeze(0).to(device)
            for i in range(min(4, eval_tokens.shape[0] // span))
        ]

    arm_specs = {
        "dense": dict(kind="dense", train_tokens=None, train_steps=None),
        "retrofit": dict(kind="retrofit", train_tokens=train_tokens,
                         train_steps=train_steps, resume_from=resume_from,
                         load_trained=load_trained),
        "swa": dict(kind="swa",
                    train_tokens=train_tokens if train_swa else None,
                    train_steps=train_steps if train_swa else None,
                    resume_from=swa_resume_from,
                    load_trained=swa_load_trained),
    }

    quality, efficiency, latency = [], [], []
    training = {}
    retrofit_result = None
    retrofit_label = None
    for arm in arms:
        spec = dict(arm_specs[arm])
        kind = spec.pop("kind")
        label = arm_record_label(arm, run_label)
        arm_ckpt = os.path.join(checkpoint_dir, arm) if checkpoint_dir else None
        _, q, e, l, result = run_config(
            label, kind, base_model, tokenizer, model_cfg, train_cfg,
            eval_cfg, device, checkpoint_dir=arm_ckpt,
            eval_batches=eval_batches, fresh=fresh, **spec,
        )
        quality += q
        efficiency += e
        latency += l
        if result is not None:
            training[label] = asdict(result)
        if arm == "retrofit":
            retrofit_result = result
            retrofit_label = label
        # Each grafted arm deep-copies the base model on-device; release the
        # copy and allocator slack before the next arm so ~6.4 GiB copies don't
        # stack on top of training activations.
        if torch.cuda.is_available():
            import gc

            gc.collect()
            torch.cuda.empty_cache()

    niah_only = [r for r in quality if r["task"] == "niah"]
    points = build_frontier(niah_only, efficiency, iters=iters,
                            alpha=eval_cfg.bootstrap_alpha)
    multihop_only = [r for r in quality if r["task"] == "multihop"]
    multihop_points = build_frontier(
        multihop_only, efficiency, iters=iters, alpha=eval_cfg.bootstrap_alpha
    ) if multihop_only else []

    paths = {
        "frontier_png": os.path.join(out_dir, "frontier.png"),
        "quality_png": os.path.join(out_dir, "quality_vs_length.png"),
        "multihop_png": os.path.join(out_dir, "multihop_vs_length.png"),
        "heatmap_png": os.path.join(out_dir, "niah_heatmap.png"),
        "frontier_csv": os.path.join(out_dir, "frontier.csv"),
        "multihop_csv": os.path.join(out_dir, "multihop.csv"),
        "records_json": os.path.join(out_dir, "records.json"),
        "guidance_md": os.path.join(out_dir, "deployment_guidance.md"),
    }
    plot_frontier(points, paths["frontier_png"])
    plot_quality_vs_length(points, paths["quality_png"])
    plot_quality_vs_length(
        multihop_points, paths["multihop_png"],
        title="Multi-hop quality vs context length",
    )
    plot_niah_heatmap(niah_only, paths["heatmap_png"],
                      local_window=model_cfg.local_window)

    if retrofit_result is not None:
        from lbca.schedule import LengthStages, WarmupSchedule

        paths["recovery_png"] = os.path.join(out_dir, "recovery.png")
        plot_recovery(
            retrofit_result,
            WarmupSchedule(model_cfg.warmup_mode, model_cfg.warmup_steps),
            LengthStages(train_cfg.length_stages),
            paths["recovery_png"],
        )

    # headline computed on a grafted copy so geometry reflects the retrofit
    grafted = copy.deepcopy(base_model)
    graft_model(grafted, model_cfg, ctx_len=min(eval_cfg.context_lengths))
    headline = headline_max_context(grafted, model_cfg, eval_cfg)
    headline["config"] = retrofit_label
    del grafted

    write_csv(points, paths["frontier_csv"])
    write_csv(multihop_points, paths["multihop_csv"])
    deployment_table(points, latency, paths["guidance_md"], headline=headline)
    with open(paths["records_json"], "w") as f:
        json.dump(
            {
                "model_cfg": asdict(model_cfg),
                "train_cfg": asdict(train_cfg),
                "eval_cfg": asdict(eval_cfg),
                "runtime": runtime_metadata(device),
                "training": training,
                "headline": headline,
                "quality": quality,
                "efficiency": efficiency,
                "latency": latency,
                "frontier": points,
                "multihop_frontier": multihop_points,
            },
            f, indent=2,
        )
    return paths
