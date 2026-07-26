"""Campaign-plumbing gates: the pieces the GCP run-book depends on.

- run_pipeline writes resumable per-arm checkpoints when checkpoint_dir is set;
- training can resume from a mid-run checkpoint through the pipeline;
- a trained checkpoint can be loaded eval-only into a fresh graft (the MPS
  profile for a CUDA-trained run) and reproduces the trained weights exactly;
- arm subsets run independently and merge into a combined report.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import torch

from lbca.config import EvalConfig, ModelConfig, TrainConfig
from lbca.data.synthetic import markov_corpus
from lbca.experiments import ByteTokenizer, run_pipeline
from lbca.graft import graft_model, setup_lora
from lbca.train import load_trainable_only

MCFG = ModelConfig(retrofit_layers="even", local_window=32,
                   block_size_schedule={0: 8}, warmup_steps=8)
TCFG = TrainConfig(max_steps=8, batch_size=2, length_stages={0: 64},
                   eval_every=4, checkpoint_every=4)
ECFG = EvalConfig(context_lengths=(192, 384), niah_depths=(0.25, 0.75),
                  n_repeats=2, bootstrap_iters=100, kv_dtype_bytes=4)


def run(tiny_model, tmp_path, **kw):
    return run_pipeline(
        copy.deepcopy(tiny_model), ByteTokenizer(), MCFG, TCFG, ECFG,
        out_dir=str(tmp_path / kw.pop("out", "out")), device="cpu",
        train_tokens=markov_corpus(256, 8000, seed=0), train_steps=8,
        eval_tokens=markov_corpus(256, 600, seed=1), **kw,
    )


def test_pipeline_writes_per_arm_checkpoints_and_resumes(tiny_model, tmp_path):
    ckpt = tmp_path / "ckpt"
    run(tiny_model, tmp_path, checkpoint_dir=str(ckpt),
        arms=("retrofit",), train_swa=False)
    files = sorted(p.name for p in (ckpt / "retrofit").glob("*.pt"))
    # every checkpoint_every=4 steps plus the final step 8
    assert files == ["step000004.pt", "step000008.pt"]

    # resume from the mid checkpoint: completes and writes the final one
    ckpt2 = tmp_path / "ckpt2"
    (ckpt2 / "retrofit").mkdir(parents=True)
    run(tiny_model, tmp_path, out="out2", checkpoint_dir=str(ckpt2),
        arms=("retrofit",),
        resume_from=str(ckpt / "retrofit" / "step000004.pt"))
    assert (ckpt2 / "retrofit" / "step000008.pt").exists()


def test_load_trained_checkpoint_eval_only(tiny_model, tmp_path):
    """The MPS profile: load a trained checkpoint into a fresh graft with NO
    training and get exactly the trained weights."""
    ckpt = tmp_path / "ckpt"
    run(tiny_model, tmp_path, checkpoint_dir=str(ckpt), arms=("retrofit",))
    final = ckpt / "retrofit" / "step000008.pt"

    fresh = copy.deepcopy(tiny_model)
    graft_model(fresh, MCFG)
    peft_model = setup_lora(fresh, TCFG)
    step = load_trainable_only(str(final), peft_model)
    assert step == 8

    trained = torch.load(final, weights_only=False)["trainable"]
    params = dict(peft_model.named_parameters())
    for name, tensor in trained.items():
        assert torch.equal(params[name], tensor), name


def test_arm_subsets_merge_into_combined_report(tiny_model, tmp_path):
    """Arms run in separate invocations; merge_runs rebuilds the full report."""
    p1 = run(tiny_model, tmp_path, out="dense_only", arms=("dense",))
    p2 = run(tiny_model, tmp_path, out="retrofit_only", arms=("retrofit",))

    r1 = json.loads(Path(p1["records_json"]).read_text())
    assert {q["config"] for q in r1["quality"]} == {"dense"}
    r2 = json.loads(Path(p2["records_json"]).read_text())
    assert {q["config"] for q in r2["quality"]} == {"retrofit"}

    combined = tmp_path / "combined"
    subprocess.run(
        [sys.executable, "scripts/merge_runs.py",
         p1["records_json"], p2["records_json"], "--out-dir", str(combined),
         "--bootstrap-iters", "100"],
        check=True, cwd=Path(__file__).resolve().parents[1],
    )
    for name in ("frontier.png", "niah_heatmap.png", "quality_vs_length.png",
                 "deployment_guidance.md", "efficiency_by_device.png"):
        assert (combined / name).stat().st_size > 0, name
    merged = json.loads((combined / "records.json").read_text())
    assert {q["config"] for q in merged["quality"]} == {"dense", "retrofit"}


def test_ppl_abort_signal_wired_through_pipeline(tiny_model, tmp_path, monkeypatch):
    """eval_tokens -> eval_batches -> the perplexity abort path in train()."""
    import lbca.train as train_mod

    seen = {"called": False}
    real = train_mod.evaluate_ppl

    def spy(*a, **k):
        seen["called"] = True
        return real(*a, **k)

    monkeypatch.setattr(train_mod, "evaluate_ppl", spy)
    run(tiny_model, tmp_path, arms=("retrofit",))
    assert seen["called"], "held-out ppl was never evaluated during training"
