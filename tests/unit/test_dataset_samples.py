"""Unit tests for dataset sample count and preview support."""

import json
from pathlib import Path
import pytest
import qr


def test_dataset_explicit_samples_and_tag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / ".qr" / "runs" / "TEST-DS-01"
    run_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QR_RUN_DIR", str(run_dir))
    monkeypatch.setenv("QR_RUN_ID", "TEST-DS-01")

    # Create sample dummy file
    dummy_csv = tmp_path / "data.csv"
    dummy_csv.write_text("id,val\n1,10\n2,20\n", encoding="utf-8")

    qr.dataset("train_set", path=str(dummy_csv), tag="train", samples=5000)
    qr.dataset("test_set", path=str(dummy_csv), tag="test", samples=1000)

    # Check saved inputs_datasets.json
    saved_file = run_dir / "inputs_datasets.json"
    assert saved_file.exists()
    saved_data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert len(saved_data) == 2
    assert saved_data[0]["name"] == "train_set"
    assert saved_data[0]["tag"] == "train"
    assert saved_data[0]["samples"] == 5000

    assert saved_data[1]["name"] == "test_set"
    assert saved_data[1]["tag"] == "test"
    assert saved_data[1]["samples"] == 1000


def test_dataset_auto_sample_count_and_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / ".qr" / "runs" / "TEST-DS-AUTO"
    run_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QR_RUN_DIR", str(run_dir))
    monkeypatch.setenv("QR_RUN_ID", "TEST-DS-AUTO")

    # Create CSV with header + 8 rows
    csv_file = tmp_path / "train_auto.csv"
    lines = ["feat1,feat2,label"] + [f"0.{i},1.{i},{i % 2}" for i in range(8)]
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    qr.dataset(tag="train", path=str(csv_file))

    saved_file = run_dir / "inputs_datasets.json"
    assert saved_file.exists()
    saved_data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert len(saved_data) == 1
    ds = saved_data[0]
    assert ds["tag"] == "train"
    assert ds["samples"] == 8  # 8 data rows
    assert ds["preview"] is not None
    assert len(ds["preview"]) == 5  # first 5 rows previewed
    assert ds["preview"][0]["feat1"] == "0.0"


def test_dataset_custom_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / ".qr" / "runs" / "TEST-DS-CUSTOM"
    run_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QR_RUN_DIR", str(run_dir))
    monkeypatch.setenv("QR_RUN_ID", "TEST-DS-CUSTOM")

    dummy_file = tmp_path / "custom.txt"
    dummy_file.write_text("hello", encoding="utf-8")

    custom_rows = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    qr.dataset("custom_ds", path=str(dummy_file), tag="val", samples=250, preview=custom_rows)

    saved_file = run_dir / "inputs_datasets.json"
    assert saved_file.exists()
    saved_data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert len(saved_data) == 1
    assert saved_data[0]["samples"] == 250
    assert saved_data[0]["preview"] == custom_rows
