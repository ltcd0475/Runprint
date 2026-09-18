"""
Unit tests for the UI AST Script & Parameter Inspector Engine
"""

from pathlib import Path
from qr.ui.inspector import (
    discover_runnable_scripts,
    inspect_script_ast,
    merge_script_parameters,
)


def test_inspect_script_ast_argparse(tmp_path: Path):
    script_file = tmp_path / "train_argparse.py"
    script_file.write_text(
        """
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", "-b", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--use-cuda", action="store_true", help="Enable CUDA")
    parser.add_argument("--model-name", type=str, default="resnet50")
    args = parser.parse_args()

if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )

    params = inspect_script_ast(script_file)
    assert len(params) == 4

    names = {p["name"]: p for p in params}
    assert "batch_size" in names
    assert names["batch_size"]["type"] == "int"
    assert names["batch_size"]["default"] == 32
    assert names["batch_size"]["help"] == "Mini-batch size"

    assert "lr" in names
    assert names["lr"]["type"] == "float"
    assert names["lr"]["default"] == 0.001

    assert "use_cuda" in names
    assert names["use_cuda"]["type"] == "bool"
    assert names["use_cuda"]["default"] is False

    assert "model_name" in names
    assert names["model_name"]["type"] == "str"
    assert names["model_name"]["default"] == "resnet50"


def test_inspect_script_ast_click(tmp_path: Path):
    script_file = tmp_path / "train_click.py"
    script_file.write_text(
        """
import click

@click.command()
@click.option("--epochs", default=10, type=int, help="Number of training epochs")
@click.option("--fp16", is_flag=True, help="Enable mixed precision")
def train(epochs, fp16):
    pass

if __name__ == "__main__":
    train()
""",
        encoding="utf-8",
    )

    params = inspect_script_ast(script_file)
    assert len(params) == 2
    names = {p["name"]: p for p in params}

    assert "epochs" in names
    assert names["epochs"]["default"] == 10
    assert names["epochs"]["type"] == "int"

    assert "fp16" in names
    assert names["fp16"]["type"] == "bool"


def test_merge_script_parameters_handles_modified_file(tmp_path: Path):
    """
    Test when a user ran a script previously with:
      lr = 0.0005 (customized, old default was 0.001)
      old_flag = "deprecated"
    Then modified the script in IDE:
      - kept --lr (default changed to 0.0002)
      - removed --old-flag
      - added --weight-decay (default 0.01)
    """
    script_file = tmp_path / "modified_train.py"
    script_file.write_text(
        """
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
parser.add_argument("--weight-decay", type=float, default=0.01, help="L2 Regularization")
args = parser.parse_args()
""",
        encoding="utf-8",
    )

    historical_params = {
        "lr": 0.0005,
        "old_flag": "deprecated",
    }

    merged = merge_script_parameters(script_file, historical_params)
    assert len(merged) == 3

    by_name = {p["name"]: p for p in merged}

    # 1. Matched parameter: lr
    assert "lr" in by_name
    assert by_name["lr"]["status"] == "matched"
    assert by_name["lr"]["value"] == 0.0005
    assert by_name["lr"]["code_default"] == 0.0002

    # 2. Newly added parameter in code: weight_decay
    assert "weight_decay" in by_name
    assert by_name["weight_decay"]["status"] == "new_in_code"
    assert by_name["weight_decay"]["value"] == 0.01
    assert by_name["weight_decay"]["code_default"] == 0.01

    # 3. Parameter removed from code: old_flag
    assert "old_flag" in by_name
    assert by_name["old_flag"]["status"] == "removed_in_code"
    assert by_name["old_flag"]["value"] == "deprecated"


def test_discover_runnable_scripts(tmp_path: Path):
    proj_root = tmp_path / "repo"
    proj_root.mkdir()
    qr_dir = proj_root / ".qr"
    qr_dir.mkdir()

    # Create dummy runnable scripts
    script1 = proj_root / "run_eval.py"
    script1.write_text("if __name__ == '__main__':\n    print('eval')", encoding="utf-8")

    sub_dir = proj_root / "scripts"
    sub_dir.mkdir()
    script2 = sub_dir / "train.py"
    script2.write_text("print('training')", encoding="utf-8")

    # Ignored directory
    venv_dir = proj_root / ".venv"
    venv_dir.mkdir()
    (venv_dir / "should_ignore.py").write_text("print('skip')", encoding="utf-8")

    res = discover_runnable_scripts(proj_root, qr_dir)
    assert "project" in res
    assert "recent" in res

    paths = [s["path"] for s in res["project"]]
    assert "run_eval.py" in paths
    assert "scripts/train.py" in paths
    assert not any(".venv" in p for p in paths)
