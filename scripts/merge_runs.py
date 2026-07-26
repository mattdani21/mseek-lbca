#!/usr/bin/env python3
"""Join records.json files from separate runs into the combined campaign
report. Two jobs:

1. Per-device efficiency curves (CUDA box run + Mac --eval-only run): the
   unified-vs-discrete memory curve-shape difference is a stated finding of
   the spec (section 6).
2. Combined quality report across arms trained/evaluated in separate
   invocations (dense-only run + retrofit run + swa run): rebuilds the
   frontier, the NIAH depth x length heatmap, quality-vs-length, and the
   deployment-guidance table from the merged records.

    python scripts/merge_runs.py runs/cuda/records.json runs/mps/records.json \
        --out-dir runs/combined
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def plot_device_curves(latency, efficiency, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    devices = sorted({r["device"] for r in latency})
    configs = sorted({r["config"] for r in latency})
    styles = {d: s for d, s in zip(devices, ["-", "--", ":", "-."])}
    colors = {c: f"C{i}" for i, c in enumerate(configs)}

    for dev in devices:
        for cfg in configs:
            pts = sorted((r for r in latency
                          if r["device"] == dev and r["config"] == cfg),
                         key=lambda r: r["context_len"])
            if pts:
                ax1.plot([r["context_len"] for r in pts],
                         [r["seconds_per_token"] for r in pts],
                         styles[dev], color=colors[cfg], marker="o",
                         label=f"{cfg} ({dev})")
    ax1.set_xlabel("context length (tokens)")
    ax1.set_ylabel("seconds / token")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_title("Decode latency by device")
    ax1.legend(fontsize=8)

    seen = set()
    for r in efficiency:
        seen.add(r["config"])
    for cfg in sorted(seen):
        pts = {}
        for r in efficiency:
            if r["config"] == cfg:
                pts[r["context_len"]] = r["kv_bytes"]  # dedupe across runs
        xs = sorted(pts)
        ax2.plot(xs, [pts[x] / 2**30 for x in xs], marker="o", label=cfg)
    ax2.set_xlabel("context length (tokens)")
    ax2.set_ylabel("KV cache (GiB)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_title("KV memory (analytic)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def _merge_same(existing, new, fields, description):
    """Merge duplicate device/run records, rejecting contradictory outcomes."""
    for field in fields:
        a, b = existing.get(field), new.get(field)
        if a is not None and b is not None and a != b:
            raise ValueError(
                f"conflicting duplicate {description}: {field}={a!r} vs {b!r}"
            )
        if a is None and b is not None:
            existing[field] = b
    return existing


def dedupe_quality(records):
    out = {}
    for record in records:
        key = (
            record.get("task"), record.get("config"),
            record.get("context_len"), record.get("depth"),
            record.get("case"), record.get("repeat"), record.get("answer"),
        )
        if key in out:
            _merge_same(
                out[key], record,
                ("correct", "kind", "actual_context_len", "eval_block_size",
                 "eval_local_window"),
                f"quality record {key}",
            )
        else:
            out[key] = dict(record)
    return list(out.values())


def dedupe_efficiency(records):
    out = {}
    for record in records:
        key = (record.get("config"), record.get("context_len"))
        if key in out:
            _merge_same(
                out[key], record, ("kv_bytes", "block_size", "kind"),
                f"efficiency record {key}",
            )
        else:
            out[key] = dict(record)
    return list(out.values())


def aggregate_latency(records):
    groups = defaultdict(list)
    for record in records:
        groups[(record.get("config"), record.get("context_len"),
                record.get("device"))].append(record)
    out = []
    for key, values in groups.items():
        base = dict(values[0])
        seconds = [v["seconds_per_token"] for v in values]
        base["seconds_per_token"] = sum(seconds) / len(seconds)
        base["n_measurements"] = len(seconds)
        base["seconds_per_token_min"] = min(seconds)
        base["seconds_per_token_max"] = max(seconds)
        out.append(base)
    return out


def infer_kind(config):
    """Recover arm identity from old records that predate the kind field."""
    if config in ("dense", "retrofit", "swa"):
        return config
    for kind in ("retrofit", "swa"):
        if str(config).endswith(f"_{kind}"):
            return kind
    return None


def normalize_records(blob, legacy_label=None):
    """Add current identity/eval metadata to an old records.json in memory.

    ``legacy_label`` is intentionally explicit: guessing identity from a path
    could silently turn two scientific arms into one. It is only needed for
    records created before ``--run-label`` existed.
    """
    collections = (
        blob.get("quality", []), blob.get("efficiency", []),
        blob.get("latency", []), blob.get("frontier", []),
        blob.get("multihop_frontier", []),
    )
    for records in collections:
        for record in records:
            kind = record.get("kind") or infer_kind(record.get("config"))
            if kind:
                record["kind"] = kind
            if legacy_label and kind and kind != "dense":
                record["config"] = f"{legacy_label}_{kind}"

    # Reconstruct active eval settings where possible. This makes the SWA
    # heatmap annotation length-aware even for the uploaded legacy run.
    cfg = blob.get("model_cfg") or {}
    window = cfg.get("local_window")
    n_sink = cfg.get("n_sink", 4)
    efficiency = {
        (r.get("config"), r.get("context_len")): r
        for r in blob.get("efficiency", [])
    }
    if window is not None:
        from lbca.eval.efficiency import equal_memory_window

        for record in blob.get("quality", []):
            key = (record.get("config"), record.get("context_len"))
            eff = efficiency.get(key, {})
            block = record.get("eval_block_size") or eff.get("block_size")
            if block is not None:
                record.setdefault("eval_block_size", block)
            if record.get("kind") == "swa" and block is not None:
                record.setdefault(
                    "eval_local_window",
                    equal_memory_window(
                        record["context_len"], block, window, n_sink
                    ),
                )
            elif record.get("kind") == "retrofit":
                record.setdefault("eval_local_window", window)

    headline = blob.get("headline")
    has_retrofit = any(
        r.get("kind") == "retrofit" for r in blob.get("quality", [])
    )
    if legacy_label and headline and has_retrofit:
        headline["config"] = f"{legacy_label}_retrofit"
    return blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+", help="records.json paths")
    ap.add_argument("--out-dir", default="runs/combined")
    ap.add_argument("--bootstrap-iters", type=int, default=1000)
    ap.add_argument(
        "--legacy-labels", nargs="*", default=None,
        help="one identity per input records path (e.g. f1 f2 trained zeroshot); "
             "only needed for results created before --run-label",
    )
    args = ap.parse_args()
    if args.legacy_labels is not None \
            and len(args.legacy_labels) != len(args.records):
        ap.error("--legacy-labels must provide exactly one label per records path")

    from lbca.eval.frontier import build_frontier, plot_frontier, write_csv
    from lbca.experiments import (
        deployment_table,
        plot_niah_heatmap,
        plot_quality_vs_length,
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    quality, efficiency, latency = [], [], []
    headlines, local_windows = [], {}
    for index, path in enumerate(args.records):
        label = args.legacy_labels[index] if args.legacy_labels is not None else None
        blob = normalize_records(json.loads(Path(path).read_text()), label)
        quality += blob.get("quality", [])
        efficiency += blob.get("efficiency", [])
        latency += blob.get("latency", [])
        headline = blob.get("headline")
        if headline and headline.get("config"):
            if not any(h.get("config") == headline["config"] for h in headlines):
                headlines.append(headline)
        window = (blob.get("model_cfg") or {}).get("local_window")
        if window is not None:
            for record in blob.get("quality", []):
                if record.get("kind") in ("retrofit", "swa"):
                    local_windows[record["config"]] = window

    quality = dedupe_quality(quality)
    efficiency = dedupe_efficiency(efficiency)
    latency = aggregate_latency(latency)

    plot_device_curves(latency, efficiency, out / "efficiency_by_device.png")

    niah = [r for r in quality if r.get("task") == "niah"]
    if niah:
        points = build_frontier(niah, efficiency, iters=args.bootstrap_iters)
        plot_frontier(points, str(out / "frontier.png"))
        plot_quality_vs_length(points, str(out / "quality_vs_length.png"))
        plot_niah_heatmap(niah, str(out / "niah_heatmap.png"),
                          local_window=local_windows)
        write_csv(points, str(out / "frontier.csv"))
        deployment_table(points, latency, str(out / "deployment_guidance.md"),
                         headline=headlines)
    multihop = [r for r in quality if r.get("task") == "multihop"]
    multihop_points = []
    if multihop:
        multihop_points = build_frontier(
            multihop, efficiency, iters=args.bootstrap_iters
        )
        plot_quality_vs_length(
            multihop_points, str(out / "multihop_vs_length.png"),
            title="Multi-hop quality vs context length",
        )
        write_csv(multihop_points, str(out / "multihop.csv"))
    (out / "records.json").write_text(json.dumps(
        {"quality": quality, "efficiency": efficiency, "latency": latency,
         "headlines": headlines,
         "multihop_frontier": multihop_points}, indent=2))
    print(f"combined report in {out}")


if __name__ == "__main__":
    main()
