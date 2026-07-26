"""Phase 4 acceptance gates (spec section 7.4): evaluation.

Gates:
- measured KV memory matches the analytical formula;
- bootstrap CIs (not t-tests) behave sanely;
- frontier plot renders;
- NIAH / multi-hop harness mechanics verified with oracle answerers
  (the near-ceiling dense-baseline check needs the real base model: marked).
"""

import copy
import re

import pytest
import torch

from lbca.config import EvalConfig, ModelConfig
from lbca.eval.efficiency import (
    analytic_entries,
    analytic_kv_bytes,
    max_context_within_budget,
    measure_cache_entries,
    measure_decode_latency,
    measured_cache_bytes,
)
from lbca.eval.frontier import bootstrap_ci, build_frontier, plot_frontier, write_csv
from lbca.eval.multihop import run_multihop
from lbca.eval.niah import run_niah
from lbca.graft import graft_model, set_gate
from lbca.lbca_attention import LBCACache, LBCAttention


# --------------------------------------------- measured == analytic (gate)

@pytest.mark.parametrize("T", [7, 64, 100, 257, 512])
@pytest.mark.parametrize("b,W", [(8, 16), (16, 128), (4, 4), (16, 8)])
def test_measured_cache_entries_match_formula(T, b, W):
    torch.manual_seed(0)
    m = LBCAttention(hidden_size=32, num_heads=2, num_kv_heads=1,
                     block_size=b, local_window=W)
    measured = measure_cache_entries(m, T)
    assert measured == analytic_entries(T, b, W), (T, b, W)


def test_measured_bytes_match_formula_for_grafted_model(tiny_model):
    """Whole-model gate: bytes held by the cache (LBCA + dense layers) equal
    the analytic formula at fp32."""
    model = copy.deepcopy(tiny_model)
    cfg = ModelConfig(retrofit_layers="even", local_window=16,
                      block_size_schedule={0: 8})
    graft_model(model, cfg)
    set_gate(model, 1.0)
    T = 200
    cache = LBCACache()
    with torch.no_grad():
        model(torch.randint(0, 255, (1, T)), past_key_values=cache, use_cache=True)
    hf = model.config
    expected = analytic_kv_bytes(
        T, block_size=8, local_window=16,
        n_lbca_layers=2, n_dense_layers=2,
        n_kv_heads=hf.num_key_value_heads,
        head_dim=hf.hidden_size // hf.num_attention_heads,
        dtype_bytes=4,
    )
    assert measured_cache_bytes(cache) == expected


def test_compressed_entries_far_fewer_than_dense():
    T, b, W = 65536, 64, 128
    assert analytic_entries(T, b, W) < T / 32  # >32x reduction at 64K


def test_max_context_within_budget_monotone_and_better_than_dense():
    kw = dict(block_size=64, local_window=128, n_lbca_layers=18,
              n_dense_layers=18, n_kv_heads=2, head_dim=128, dtype_bytes=2)
    budget = int(2 * 2**30)  # 2 GiB of KV budget
    t_lbca = max_context_within_budget(budget, **kw)
    t_dense = max_context_within_budget(
        budget, **{**kw, "n_lbca_layers": 0, "n_dense_layers": 36}
    )
    assert t_lbca > t_dense
    assert analytic_kv_bytes(t_lbca, **kw) <= budget
    assert analytic_kv_bytes(t_lbca + 1, **kw) > budget


def test_decode_latency_measurement_runs(tiny_model):
    model = copy.deepcopy(tiny_model)
    graft_model(model, ModelConfig(retrofit_layers="even", local_window=16,
                                   block_size_schedule={0: 8}))
    set_gate(model, 1.0)
    r = measure_decode_latency(model, prompt_len=64, n_tokens=8, device="cpu")
    assert r.seconds_per_token > 0
    r_dense = measure_decode_latency(tiny_model, prompt_len=64, n_tokens=8,
                                     device="cpu", use_lbca_cache=False)
    assert r_dense.seconds_per_token > 0


# ----------------------------------------------------------- bootstrap CIs

def test_bootstrap_ci_contains_mean_and_is_deterministic():
    vals = [0, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    mean, lo, hi = bootstrap_ci(vals, iters=2000, seed=7)
    assert lo <= mean <= hi
    assert mean == pytest.approx(0.7)
    assert (mean, lo, hi) == bootstrap_ci(vals, iters=2000, seed=7)


def test_bootstrap_ci_narrows_with_more_data():
    import numpy as np

    rng = np.random.default_rng(0)
    small = rng.binomial(1, 0.7, size=10)
    large = rng.binomial(1, 0.7, size=1000)
    _, lo_s, hi_s = bootstrap_ci(small, seed=1)
    _, lo_l, hi_l = bootstrap_ci(large, seed=1)
    assert (hi_l - lo_l) < (hi_s - lo_s)


# ------------------------------------------------------- harness mechanics

def oracle_niah(prompt: str) -> str:
    m = re.search(r"secret code for project (\w+) is (\d+)", prompt)
    return f" {m.group(2)}."


def test_niah_harness_scores_oracle_and_failure():
    cfg = EvalConfig(context_lengths=(512, 1024), niah_depths=(0.1, 0.9),
                     n_repeats=3)
    recs = run_niah(None, None, cfg, generate_fn=oracle_niah, config_label="oracle")
    assert len(recs) == 2 * 2 * 3
    assert all(r["correct"] == 1 for r in recs)
    recs_bad = run_niah(None, None, cfg, generate_fn=lambda p: " 000000.",
                        config_label="bad")
    assert all(r["correct"] == 0 for r in recs_bad)


def oracle_multihop(prompt: str) -> str:
    policy = re.search(r"Policy (P-\d+) is administered by (\w+)", prompt)
    manager = policy.group(2)
    dept = re.search(rf"{manager} heads the (\w+) department", prompt).group(1)
    reg = re.search(rf"The {dept} department reports to regulator (R\d+)", prompt)
    return f" {reg.group(1)}."


def test_multihop_harness_scores_oracle():
    cfg = EvalConfig(n_repeats=3)
    recs = run_multihop(None, None, cfg, n_cases=5, generate_fn=oracle_multihop)
    assert len(recs) == 15
    assert all(r["correct"] == 1 for r in recs)
    assert all(r["task"] == "multihop" for r in recs)


# ----------------------------------------------------------- frontier plot

def test_frontier_join_csv_and_plot_render(tmp_path):
    quality = []
    eff = []
    for config, acc in [("dense", 0.95), ("retrofit", 0.85)]:
        for length in (4096, 16384, 65536):
            for rep in range(6):
                quality.append({"config": config, "context_len": length,
                                "correct": int(rep / 6 < acc)})
            eff.append({
                "config": config,
                "context_len": length,
                "kv_bytes": analytic_kv_bytes(
                    length, block_size=64, local_window=128,
                    n_lbca_layers=18 if config == "retrofit" else 0,
                    n_dense_layers=18 if config == "retrofit" else 36,
                    n_kv_heads=2, head_dim=128),
            })
    points = build_frontier(quality, eff, iters=200)
    assert len(points) == 6
    for p in points:
        assert p["ci_lo"] <= p["accuracy"] <= p["ci_hi"]
        assert p["kv_bytes"] is not None

    png = tmp_path / "frontier.png"
    csvf = tmp_path / "frontier.csv"
    plot_frontier(points, str(png))
    write_csv(points, str(csvf))
    assert png.stat().st_size > 1000  # a real rendered figure, not a stub
    assert csvf.read_text().count("\n") == 7


# -------------------------------------------------- real-model-only gates

@pytest.mark.real_model
def test_dense_baseline_near_ceiling_niah_short_context():
    """Sanity gate: real 3B dense baseline scores near-ceiling NIAH at short
    context. Needs base weights + GPU: pytest -m real_model"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mcfg = ModelConfig()
    tok = AutoTokenizer.from_pretrained(mcfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        mcfg.base_model, dtype=torch.bfloat16, device_map="auto"
    )
    cfg = EvalConfig(context_lengths=(2048,), niah_depths=(0.25, 0.75), n_repeats=3)
    recs = run_niah(model, tok, cfg, config_label="dense")
    acc = sum(r["correct"] for r in recs) / len(recs)
    assert acc >= 0.9, f"dense baseline NIAH accuracy {acc} below ceiling"
