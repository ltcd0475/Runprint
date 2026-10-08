import argparse
import json
import os
import sys
from pathlib import Path
from click.testing import CliRunner
import pytest

import qr
from qr.cli import main
from qr.project import init_project
from qr.sdk import _reset_sdk_state, disable_argparse_autolog, enable_argparse_autolog
from qr.storage.local import RunStorage


@pytest.fixture(autouse=True)
def clean_sdk():
    _reset_sdk_state()
    yield
    _reset_sdk_state()


def test_cli_ast_defaults_sniffing(tmp_path):
    """Verify that qr run automatically sniffs default parameters declared in argparse via AST."""
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    init_project(proj_dir)

    # Create a dummy training script that defines argparse arguments with defaults
    script_content = '''
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--optimizer", type=str, default="adam")
args = parser.parse_args()

print(f"Running with lr={args.lr}, batch_size={args.batch_size}, optimizer={args.optimizer}")
'''
    script_path = proj_dir / "train.py"
    script_path.write_text(script_content, encoding="utf-8")

    runner = CliRunner()
    # Run without passing any CLI parameters
    res_run = runner.invoke(
        main,
        ["run", "--cwd", str(proj_dir), "--", sys.executable, "train.py"],
    )
    assert res_run.exit_code == 0

    # Retrieve the manifest and config.json
    qr_dir = proj_dir / ".qr"
    run_dirs = [d for d in (qr_dir / "runs").iterdir() if d.is_dir()]
    assert len(run_dirs) == 1
    run_id = run_dirs[0].name

    storage = RunStorage(qr_dir, run_id)
    manifest = storage.load_manifest()
    assert manifest is not None
    params = manifest.inputs.parameters
    assert params.get("lr") == 0.001
    assert params.get("batch_size") == 32
    assert params.get("optimizer") == "adam"

    # Verify config.json was written to the run directory
    config_file = qr_dir / "runs" / run_id / "config.json"
    assert config_file.exists()
    config_data = json.loads(config_file.read_text(encoding="utf-8"))
    assert config_data.get("lr") == 0.001
    assert config_data.get("batch_size") == 32
    assert config_data.get("optimizer") == "adam"


def test_cli_overrides_ast_defaults(tmp_path):
    """Verify that explicit CLI arguments override AST sniffed defaults and track overrides."""
    proj_dir = tmp_path / "proj_override"
    proj_dir.mkdir()
    init_project(proj_dir)

    script_content = '''
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--epochs", type=int, default=10)
args = parser.parse_args()
'''
    script_path = proj_dir / "train.py"
    script_path.write_text(script_content, encoding="utf-8")

    runner = CliRunner()
    # Run with explicit --lr 0.05 CLI argument
    res_run = runner.invoke(
        main,
        ["run", "--cwd", str(proj_dir), "--", sys.executable, "train.py", "--lr", "0.05"],
    )
    assert res_run.exit_code == 0

    qr_dir = proj_dir / ".qr"
    run_dirs = [d for d in (qr_dir / "runs").iterdir() if d.is_dir()]
    assert len(run_dirs) == 1
    run_id = run_dirs[0].name

    storage = RunStorage(qr_dir, run_id)
    manifest = storage.load_manifest()

    params = manifest.inputs.parameters
    assert params.get("lr") == 0.05
    assert params.get("epochs") == 10

    # Verify parameter_overrides tracked the divergence between CLI and code default
    overrides = manifest.inputs.parameter_overrides
    assert "lr" in overrides
    assert overrides["lr"]["cli_value"] == 0.05
    assert overrides["lr"]["code_value"] == 0.001


def test_sdk_argparse_autolog_hook(tmp_path):
    """Verify that calling parser.parse_args() automatically logs parameters into qr.init()."""
    init_project(tmp_path)
    enable_argparse_autolog()

    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--model-name", type=str, default="resnet18")
    # Simulate parsing without CLI arguments (using defaults)
    args = parser.parse_args([])

    # Now call qr.init()
    run_id = qr.init(cwd=tmp_path)
    try:
        qr.log_metric({"loss": 0.42})
    finally:
        qr.finish()

    storage = RunStorage(tmp_path / ".qr", run_id)
    manifest = storage.load_manifest()
    assert manifest is not None
    params = manifest.inputs.parameters
    assert params.get("hidden_dim") == 128
    assert params.get("model_name") == "resnet18"


def test_sdk_argparse_autolog_with_init_first(tmp_path):
    """Verify that parser.parse_args() logs parameters even if qr.init() was called first."""
    init_project(tmp_path)
    enable_argparse_autolog()

    run_id = qr.init(cwd=tmp_path)
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--dropout", type=float, default=0.25)
        args = parser.parse_args([])
        qr.log_metric({"acc": 0.95})
    finally:
        qr.finish()

    storage = RunStorage(tmp_path / ".qr", run_id)
    manifest = storage.load_manifest()
    assert manifest is not None
    params = manifest.inputs.parameters
    assert params.get("dropout") == 0.25


def test_sdk_disable_argparse_autolog(tmp_path):
    """Verify that disable_argparse_autolog() prevents automatic parameter capture."""
    init_project(tmp_path)
    disable_argparse_autolog()

    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--secret-flag", type=int, default=999)
        args = parser.parse_args([])

        run_id = qr.init(cwd=tmp_path)
        qr.finish()

        storage = RunStorage(tmp_path / ".qr", run_id)
        manifest = storage.load_manifest()
        assert "secret_flag" not in manifest.inputs.parameters
    finally:
        enable_argparse_autolog()


def test_env_disable_argparse_hook(tmp_path, monkeypatch):
    """Verify that QR_DISABLE_ARGPARSE_HOOK=1 env var skips hooking."""
    import importlib
    monkeypatch.setenv("QR_DISABLE_ARGPARSE_HOOK", "1")
    init_project(tmp_path)

    # When disabled, calling disable_argparse_autolog or parsing args shouldn't fail
    disable_argparse_autolog()
    parser = argparse.ArgumentParser()
    parser.add_argument("--untracked", type=int, default=42)
    args = parser.parse_args([])

    run_id = qr.init(cwd=tmp_path)
    qr.finish()

    storage = RunStorage(tmp_path / ".qr", run_id)
    manifest = storage.load_manifest()
    assert "untracked" not in manifest.inputs.parameters
    enable_argparse_autolog()

