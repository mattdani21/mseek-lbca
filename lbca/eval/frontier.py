"""Join quality and efficiency into the efficiency-versus-quality frontier
(spec section 6): bootstrap confidence intervals (not small-sample t-tests),
dense baseline vs retrofit across sequence length. The headline figure.
"""

import csv
from collections import defaultdict

import numpy as np


def bootstrap_ci(values, iters: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Mean with percentile-bootstrap CI. Returns (mean, lo, hi)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("no values to bootstrap")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(iters, values.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def build_frontier(quality_records, efficiency_records, iters=1000, alpha=0.05):
    """quality_records: dicts with config, context_len, correct (0/1).
    efficiency_records: dicts with config, context_len, kv_bytes.
    Returns one frontier point per (config, context_len) with bootstrap CI."""
    by_key = defaultdict(list)
    actual_lengths = defaultdict(list)
    kinds = defaultdict(set)
    for r in quality_records:
        key = (r["config"], r["context_len"])
        by_key[key].append(r["correct"])
        if r.get("kind"):
            kinds[key].add(r["kind"])
        if r.get("actual_context_len") is not None:
            actual_lengths[key].append(
                r["actual_context_len"]
            )
    eff = {(r["config"], r["context_len"]): r["kv_bytes"] for r in efficiency_records}

    points = []
    for (config, length), vals in sorted(by_key.items()):
        mean, lo, hi = bootstrap_ci(vals, iters=iters, alpha=alpha)
        point = {
            "config": config,
            "kind": next(iter(kinds[(config, length)]), None),
            "context_len": length,
            "accuracy": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "n": len(vals),
            "kv_bytes": eff.get((config, length)),
        }
        measured = actual_lengths[(config, length)]
        if measured:
            point.update({
                "actual_context_len_mean": float(np.mean(measured)),
                "actual_context_len_min": int(min(measured)),
                "actual_context_len_max": int(max(measured)),
            })
        points.append(point)
    return points


def write_csv(points, path: str):
    fields = []
    for point in points:
        for key in point:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(points)


def plot_frontier(points, out_path: str, title: str = "LBCA efficiency vs quality"):
    """Accuracy (with CI band) against KV-cache memory, one curve per config,
    annotated by context length. Saves a PNG; returns the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    display_names = {
        "dense": "Dense",
        "retrofit": "LBCA",
        "swa-0shot": "SWA zero-shot",
        "swa-trained": "SWA trained",
    }
    annotation_offsets = {
        "dense": (4, 6),
        "retrofit": (4, -14),
        "swa-0shot": (4, 6),
        "swa-trained": (4, 6),
    }
    configs = sorted({p["config"] for p in points})
    for cfg in configs:
        pts = sorted(
            (p for p in points if p["config"] == cfg and p["kv_bytes"] is not None),
            key=lambda p: p["kv_bytes"],
        )
        xs = [p["kv_bytes"] / 2**20 for p in pts]
        ys = [p["accuracy"] for p in pts]
        ax.plot(xs, ys, marker="o", label=display_names.get(cfg, cfg))
        ax.fill_between(xs, [p["ci_lo"] for p in pts], [p["ci_hi"] for p in pts],
                        alpha=0.2)
        # Dense and the three bounded-memory arms occupy two distinct sets of
        # x-positions. Label each context once per set to keep the figure legible.
        if cfg not in {"dense", "swa-0shot"}:
            continue
        for p, x, y in zip(pts, xs, ys):
            ax.annotate(f"{p['context_len'] // 1024}K", (x, y), fontsize=8,
                        xytext=annotation_offsets.get(cfg, (4, 4)),
                        textcoords="offset points")
    ax.set_xlabel("KV-cache memory (MiB)")
    ax.set_ylabel("accuracy")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    cache_ticks = [256, 512, 1024, 2048, 4096, 8192]
    ax.xaxis.set_major_locator(FixedLocator(cache_ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _position: f"{int(value):,}")
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return fig
