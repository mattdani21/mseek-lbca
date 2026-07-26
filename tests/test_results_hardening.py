"""Regression gates for campaign provenance and scientifically safe merging."""

import copy

import pytest
import torch.nn as nn

from lbca.config import ModelConfig, TrainConfig
from lbca.eval.efficiency import equal_memory_window
from lbca.eval.niah import calibrated_niah_case
from lbca.experiments import ByteTokenizer, arm_record_label
from lbca.lbca_attention import LBCAttention
from lbca.schedule import WarmupSchedule
from lbca.train import _validate_checkpoint_config, apply_step_schedules
from scripts.merge_runs import (
    dedupe_efficiency,
    dedupe_quality,
    normalize_records,
)


def test_run_labels_keep_flagships_and_controls_distinct():
    assert arm_record_label("dense", "f1") == "dense"
    assert arm_record_label("retrofit", "f1") == "f1_retrofit"
    assert arm_record_label("retrofit", "f2") == "f2_retrofit"
    assert arm_record_label("swa", "trained") == "trained_swa"
    assert arm_record_label("swa", "zeroshot") == "zeroshot_swa"


def test_merge_dedupes_device_quality_but_rejects_conflicts():
    base = {
        "task": "niah", "config": "f1_retrofit", "kind": "retrofit",
        "context_len": 4096, "depth": 0.5, "repeat": 0,
        "answer": "123456", "correct": 1, "actual_context_len": 4094,
    }
    assert len(dedupe_quality([base, dict(base)])) == 1
    conflict = {**base, "correct": 0}
    with pytest.raises(ValueError, match="conflicting duplicate"):
        dedupe_quality([base, conflict])


def test_merge_never_collapses_distinct_flagships():
    rows = [
        {"config": "f1_retrofit", "kind": "retrofit",
         "context_len": 4096, "block_size": 16, "kv_bytes": 100},
        {"config": "f2_retrofit", "kind": "retrofit",
         "context_len": 4096, "block_size": 64, "kv_bytes": 30},
    ]
    assert len(dedupe_efficiency(rows)) == 2


def test_legacy_swa_records_can_be_labeled_without_rerun():
    blob = {
        "model_cfg": {"local_window": 256, "n_sink": 4},
        "quality": [{"task": "niah", "config": "swa",
                     "context_len": 4096, "correct": 0}],
        "efficiency": [{"config": "swa", "context_len": 4096,
                        "block_size": 16, "kv_bytes": 100}],
        "latency": [{"config": "swa", "context_len": 4096,
                     "device": "cuda", "seconds_per_token": 0.1}],
    }
    normalized = normalize_records(blob, "zeroshot")
    quality = normalized["quality"][0]
    assert quality["config"] == "zeroshot_swa"
    assert quality["kind"] == "swa"
    assert quality["eval_local_window"] == equal_memory_window(4096, 16, 256, 4)


def test_checkpoint_config_validation_fails_fast_on_changed_knob():
    mcfg, tcfg = ModelConfig(), TrainConfig()
    saved = {"model_cfg": vars(copy.deepcopy(mcfg)),
             "train_cfg": vars(copy.deepcopy(tcfg))}
    _validate_checkpoint_config(saved, mcfg, tcfg)
    changed = copy.deepcopy(mcfg)
    changed.local_window += 1
    with pytest.raises(ValueError, match="local_window"):
        _validate_checkpoint_config(saved, changed, tcfg)


def test_swa_training_schedule_uses_equal_memory_window():
    module = LBCAttention(
        hidden_size=32, num_heads=2, num_kv_heads=1,
        block_size=16, local_window=128, kv_mode="swa", n_sink=4,
    )
    model = nn.Sequential(module)
    cfg = ModelConfig(
        block_size_schedule={0: 16, 16384: 64},
        local_window=128, kv_mode="swa", n_sink=4,
    )
    block = apply_step_schedules(
        model, cfg, WarmupSchedule("gate", 1000), ctx_len=4096, step=500
    )
    assert block == 16
    assert module.local_window == equal_memory_window(4096, 16, 128, 4)
    assert module.gate == 0.5


def test_niah_prompt_is_tokenizer_calibrated_and_records_exact_size():
    target = 512
    _, ids = calibrated_niah_case(
        ByteTokenizer(), target_tokens=target, depth=0.5, seed=7
    )
    assert abs(ids.shape[1] - target) <= 64
