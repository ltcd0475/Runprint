"""Unit tests for metric tags, stage grouping, model summary, and parameter precedence."""

import sys
import tempfile
import pytest
from pathlib import Path
from click.testing import CliRunner

import qr
from qr.cli import main, extract_cli_parameters
from qr.sdk import canonical_param_key, _normalize_tags, TAG_FLAG_KEYS
from qr.storage.local import RunStorage


def test_canonical_param_key_and_tags():
    assert canonical_param_key("--batch-size") == "batch_size"
    assert canonical_param_key("---learning_rate") == "learning_rate"
    assert canonical_param_key("num_workers") == "num_workers"
    
    tags = _normalize_tags(["train", "baseline", "train"])
    assert tags == ["train", "baseline"]
    
    tags2 = _normalize_tags("stage1, stage2, stage1")
    assert tags2 == ["stage1", "stage2"]


def test_extract_cli_parameters_separates_tags():
    cmd = [
        "python", "train.py",
        "--batch-size", "32",
        "--lr", "0.001",
        "--tag", "vit-base",
        "--run_tag", "sweep-1",
        "--epochs", "10"
    ]
    cfgs, params, detected_tags = extract_cli_parameters(cmd)
    
    assert params["batch_size"] == 32
    assert params["lr"] == 0.001
    assert params["epochs"] == 10
    
    # Tag flags should be separated and NOT inside params
    assert "tag" not in params
    assert "run_tag" not in params
    assert "vit-base" in detected_tags
    assert "sweep-1" in detected_tags


def test_qr_log_with_tags_and_model_summary(tmp_path):
    with qr.run(run_dir=tmp_path) as ctx:
        # Test all log methods with tag
        ctx.log_metric("loss", 0.45, step=1, epoch=0, tag="train", main="loss")
        ctx.log_metric("acc", 0.88, step=1, epoch=0, tag="train")
        ctx.log_metric("val_loss", 0.52, step=1, epoch=0, tag="val", main="val_loss")
        ctx.log_metric("test_acc", 0.86, tag="test")

        # Aliases
        ctx.metric("f1_score", 0.87, tag="val")
        ctx.config("lr", 0.001, tag="train")
        ctx.note("Training commenced smoothly", tag="train")

        # Model summary
        ctx.log_model_summary({
            "total_parameters": 3280000000,
            "trainable_parameters": 3280000000,
            "non_trainable_parameters": 0,
            "model_class": "VisionTransformer",
            "memory_footprint_mb": 13120.0
        })

        # Generic log with tag and phase
        ctx.log({"train_loss_step": 0.44}, step=2, tag="train")
        ctx.log({"val_loss_step": 0.50}, step=2, phase="val")

    # Read back metrics from the active run directory
    metrics_file = ctx.run_dir / "metrics.jsonl"
    assert metrics_file.exists()
    
    import json
    lines = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
    assert len(lines) >= 6

    # Verify tags and main preserved
    train_metrics = [m for m in lines if m.get("tag") == "train" or m.get("phase") == "train"]
    val_metrics = [m for m in lines if m.get("tag") == "val" or m.get("phase") == "val"]
    test_metrics = [m for m in lines if m.get("tag") == "test"]

    assert len(train_metrics) >= 2
    assert len(val_metrics) >= 2
    assert len(test_metrics) >= 1

    # Verify model summary artifact
    model_sum_file = ctx.run_dir / "model_summary.json"
    assert model_sum_file.exists()
    model_data = json.loads(model_sum_file.read_text())
    assert model_data["total_parameters"] == 3280000000
    assert model_data["model_class"] == "VisionTransformer"


def test_cli_run_tags_and_precedence():
    runner = CliRunner(env={"COLUMNS": "160"})
    with runner.isolated_filesystem():
        runner.invoke(main, ["init"])

        script_code = """
import qr

with qr.init(
    parameters={"batch_size": 16, "learning_rate": 0.01, "optimizer": "adam"},
    tags=["in-code-tag"]
) as run:
    qr.log_metric("loss", 0.5, tag="train", main="loss")
    qr.log_metric("val_loss", 0.6, tag="val")
    print("FINISHED RUN")
"""
        Path("train_script.py").write_text(script_code)

        # Execute via qr run with CLI override for batch_size and extra CLI tag
        res = runner.invoke(main, [
            "run",
            "--tag", "cli-tag",
            "--",
            sys.executable, "train_script.py",
            "--batch-size", "64",
            "--tag", "arg-tag"
        ])
        assert res.exit_code == 0
        assert "FINISHED RUN" in res.output

        # Inspect stored manifest via RunStorage.list_all_runs
        runs = RunStorage.list_all_runs(Path(".qr"))
        assert len(runs) >= 1
        manifest = runs[0]

        # 1. Tags should contain cli-tag, in-code-tag, and arg-tag without duplicates
        assert "cli-tag" in manifest.tags
        assert "in-code-tag" in manifest.tags
        assert "arg-tag" in manifest.tags

        # 2. Tag keys must NOT be present in parameters
        for tag_k in TAG_FLAG_KEYS:
            assert tag_k not in manifest.inputs.parameters

        # 3. CLI override precedence: batch_size must be 64, not 16!
        assert manifest.inputs.parameters["batch_size"] == 64
        assert manifest.inputs.parameters["learning_rate"] == 0.01
        assert manifest.inputs.parameters["optimizer"] == "adam"

        # 4. parameter_overrides should record the override
        assert "batch_size" in manifest.inputs.parameter_overrides
        ov = manifest.inputs.parameter_overrides["batch_size"]
        assert (ov["cli_value"] if isinstance(ov, dict) else ov) == 64
