"""Phase 5 (spec section 7.5): the full experiment pipeline, exercised
end-to-end at tiny scale: baseline evals -> graft -> short continued
pretraining -> retrofit evals -> two figures + deployment table.

The full-scale run (4K-128K, real 3B, both hardware profiles) is launched with
scripts/run_experiments.py on GPU hardware; this test proves every joint of
that pipeline works.
"""

import json

import pytest
import torch

from lbca.config import EvalConfig, ModelConfig, TrainConfig
from lbca.data.synthetic import markov_corpus
from lbca.experiments import ByteTokenizer, run_pipeline


def test_byte_tokenizer_roundtrip():
    tok = ByteTokenizer()
    ids = tok("The secret code is 42.").input_ids
    assert ids.shape[0] == 1 and ids.max() < 256
    assert tok.decode(ids[0]) == "The secret code is 42."


@pytest.mark.slow
def test_pipeline_end_to_end_tiny(tiny_model, tmp_path):
    model_cfg = ModelConfig(retrofit_layers="even", local_window=32,
                            block_size_schedule={0: 8}, warmup_steps=8)
    train_cfg = TrainConfig(max_steps=24, batch_size=2,
                            length_stages={0: 64}, eval_every=12)
    eval_cfg = EvalConfig(context_lengths=(192, 384), niah_depths=(0.25, 0.75),
                          n_repeats=3, bootstrap_iters=200, kv_dtype_bytes=4)
    tokens = markov_corpus(256, 8000, seed=0)

    paths = run_pipeline(
        tiny_model, ByteTokenizer(), model_cfg, train_cfg, eval_cfg,
        out_dir=str(tmp_path), device="cpu", train_tokens=tokens, train_steps=24,
    )

    for key in ("frontier_png", "quality_png", "heatmap_png", "frontier_csv",
                "records_json", "guidance_md", "recovery_png"):
        p = tmp_path / paths[key].split("/")[-1]
        assert p.exists() and p.stat().st_size > 0, key

    records = json.loads((tmp_path / "records.json").read_text())
    # all three configs evaluated at every length, with >= 3 repeats
    niah = [r for r in records["quality"] if r["task"] == "niah"]
    for config in ("dense", "retrofit", "swa"):
        for length in (192, 384):
            n = len([r for r in niah if r["config"] == config
                     and r["context_len"] == length])
            assert n == 2 * 3  # depths * repeats
    multihop = [r for r in records["quality"] if r["task"] == "multihop"]
    for config in ("dense", "retrofit", "swa"):
        assert {r["context_len"] for r in multihop
                if r["config"] == config} == {192, 384}
    assert all(r["actual_context_len"] is not None for r in records["quality"])
    assert len(records["multihop_frontier"]) == 6
    assert (tmp_path / "multihop.csv").exists()
    assert (tmp_path / "multihop_vs_length.png").exists()
    # retrofit KV cache must be smaller than dense at the longer length, and
    # the swa control must sit at (approximately) the retrofit's budget
    eff = {(r["config"], r["context_len"]): r["kv_bytes"]
           for r in records["efficiency"]}
    assert eff[("retrofit", 384)] < eff[("dense", 384)]
    assert abs(eff[("swa", 384)] - eff[("retrofit", 384)]) <= eff[("retrofit", 384)] * 0.05
    # headline block present with dense < retrofit analytic max context
    assert records["headline"]["retrofit"] > records["headline"]["dense"]
    # frontier has one point per (config, length) with valid CI bounds
    assert len(records["frontier"]) == 6
    for p in records["frontier"]:
        assert p["ci_lo"] <= p["accuracy"] <= p["ci_hi"]
        assert p["actual_context_len_min"] <= p["actual_context_len_mean"]
        assert p["actual_context_len_mean"] <= p["actual_context_len_max"]
    # guidance table mentions all configs and the headline
    guidance = (tmp_path / "deployment_guidance.md").read_text()
    assert "dense" in guidance and "retrofit" in guidance and "swa" in guidance
    assert "Max context within the memory budget" in guidance
