"""
Unit tests for Runprint Evaluation Suite (Phase 2) SDK & Storage
"""

import json
from pathlib import Path
import pytest

import qr
from qr.storage.local import RunStorage
from qr.sdk import _reset_sdk_state


@pytest.fixture(autouse=True)
def clean_sdk_state():
    _reset_sdk_state()
    yield
    _reset_sdk_state()


def test_eval_storage_paths(tmp_path: Path):
    storage = RunStorage(tmp_path, "QR-TEST-EVAL-01")
    assert storage.eval_dir == tmp_path / "runs" / "QR-TEST-EVAL-01" / "eval"
    assert storage.confusion_matrix_path == storage.eval_dir / "confusion_matrix.json"
    assert storage.classification_report_path == storage.eval_dir / "classification_report.json"
    assert storage.tables_path == storage.eval_dir / "tables.json"

    storage.init_eval_dir()
    assert storage.eval_dir.is_dir()


def test_log_confusion_matrix_and_aliases(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)
    
    with qr.run(cwd=tmp_path) as run:
        matrix = [
            [45, 2, 3],
            [1, 48, 1],
            [4, 2, 44]
        ]
        labels = ["Cat", "Dog", "Bird"]
        qr.log_confusion_matrix(matrix, labels=labels, step=1)

    storage = RunStorage(tmp_path / ".qr", run.id)
    assert storage.confusion_matrix_path.is_file()
    cm_data = json.loads(storage.confusion_matrix_path.read_text(encoding="utf-8"))
    assert cm_data["matrix"] == matrix
    assert cm_data["labels"] == labels
    assert cm_data["step"] == 1

    # Test non-log alias: qr.confusion_matrix
    with qr.run(cwd=tmp_path) as run2:
        qr.confusion_matrix([[10, 0], [1, 9]], labels=["A", "B"])

    storage2 = RunStorage(tmp_path / ".qr", run2.id)
    assert storage2.confusion_matrix_path.is_file()
    cm2 = json.loads(storage2.confusion_matrix_path.read_text(encoding="utf-8"))
    assert cm2["matrix"] == [[10, 0], [1, 9]]
    assert cm2["labels"] == ["A", "B"]


def test_log_classification_report_and_aliases(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    report = {
        "cat": {"precision": 0.90, "recall": 0.88, "f1-score": 0.89, "support": 50},
        "dog": {"precision": 0.92, "recall": 0.94, "f1-score": 0.93, "support": 50},
        "accuracy": 0.91,
        "macro avg": {"precision": 0.91, "recall": 0.91, "f1-score": 0.91, "support": 100},
        "weighted avg": {"precision": 0.91, "recall": 0.91, "f1-score": 0.91, "support": 100},
    }

    with qr.run(cwd=tmp_path) as run:
        qr.log_classification_report(report, step=5)

    storage = RunStorage(tmp_path / ".qr", run.id)
    assert storage.classification_report_path.is_file()
    saved = json.loads(storage.classification_report_path.read_text(encoding="utf-8"))
    assert saved["report"]["accuracy"] == 0.91
    assert saved["report"]["cat"]["f1-score"] == 0.89
    assert saved["step"] == 5

    # Test non-log alias: qr.classification_report
    with qr.run(cwd=tmp_path) as run2:
        qr.classification_report(report)

    storage2 = RunStorage(tmp_path / ".qr", run2.id)
    assert storage2.classification_report_path.is_file()


def test_log_table_and_aliases(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    with qr.run(cwd=tmp_path) as run:
        # Table with explicit columns and rows
        qr.log_table(
            name="error_analysis",
            columns=["sample_id", "true_class", "predicted_class", "loss"],
            data=[
                [101, "cat", "dog", 1.85],
                [204, "dog", "bird", 2.10],
            ]
        )
        # Non-log alias: qr.table with list of dicts
        qr.table(
            name="class_iou",
            data=[
                {"class": "road", "iou": 0.94},
                {"class": "car", "iou": 0.88},
            ]
        )

    storage = RunStorage(tmp_path / ".qr", run.id)
    assert storage.tables_path.is_file()
    tables = json.loads(storage.tables_path.read_text(encoding="utf-8"))
    assert len(tables) == 2
    assert tables[0]["name"] == "error_analysis"
    assert tables[0]["columns"] == ["sample_id", "true_class", "predicted_class", "loss"]
    assert len(tables[0]["data"]) == 2

    assert tables[1]["name"] == "class_iou"
    assert tables[1]["columns"] == ["class", "iou"]
    assert tables[1]["data"][0] == ["road", 0.94]


def test_smart_auto_detection_in_qr_log(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    report = {
        "0": {"precision": 0.8, "recall": 0.8, "f1-score": 0.8, "support": 10},
        "1": {"precision": 0.9, "recall": 0.9, "f1-score": 0.9, "support": 10},
        "accuracy": 0.85,
        "macro avg": {"precision": 0.85, "recall": 0.85, "f1-score": 0.85, "support": 20},
        "weighted avg": {"precision": 0.85, "recall": 0.85, "f1-score": 0.85, "support": 20},
    }
    cm = [[8, 2], [1, 9]]

    with qr.run(cwd=tmp_path) as run:
        # 1. Structural auto-detection: passing dict with macro avg
        qr.log(report)
        # 2. Structural auto-detection: passing 2D square matrix list
        qr.log(cm)
        # 3. Keyword-arg auto-detection: table
        qr.log(table={"name": "custom_kpis", "data": [{"kpi": "latency", "val": 12.5}]})

    storage = RunStorage(tmp_path / ".qr", run.id)
    assert storage.classification_report_path.is_file()
    assert storage.confusion_matrix_path.is_file()
    assert storage.tables_path.is_file()

    cm_data = json.loads(storage.confusion_matrix_path.read_text(encoding="utf-8"))
    assert cm_data["matrix"] == cm

    rep_data = json.loads(storage.classification_report_path.read_text(encoding="utf-8"))
    assert rep_data["report"]["accuracy"] == 0.85

    tbl_data = json.loads(storage.tables_path.read_text(encoding="utf-8"))
    assert tbl_data[0]["name"] == "custom_kpis"


def test_run_context_eval_methods(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    with qr.run(cwd=tmp_path) as run:
        run.confusion_matrix([[5, 0], [0, 5]], labels=["Yes", "No"])
        run.classification_report({"accuracy": 1.0, "macro avg": {"f1-score": 1.0}})
        run.table("benchmarks", columns=["model", "f1"], data=[["Runprint", 0.99]])

    storage = RunStorage(tmp_path / ".qr", run.id)
    assert storage.confusion_matrix_path.is_file()
    assert storage.classification_report_path.is_file()
    assert storage.tables_path.is_file()


def test_serializable_conversions(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("QR_RUN_DIR", raising=False)
    monkeypatch.delenv("QR_RUN_ID", raising=False)

    class MockTensor:
        def __init__(self, data):
            self._data = data
        def tolist(self):
            return self._data

    class MockDataFrame:
        def __init__(self, cols, data):
            self.columns = cols
            self.values = data

    mock_matrix = MockTensor([[10, 2], [1, 15]])
    mock_df = MockDataFrame(["epoch", "loss"], [[1, 0.5], [2, 0.3]])

    with qr.run(cwd=tmp_path) as run:
        qr.confusion_matrix(mock_matrix, labels=["Pos", "Neg"])
        qr.table("loss_table", data=mock_df)

    storage = RunStorage(tmp_path / ".qr", run.id)
    cm_data = json.loads(storage.confusion_matrix_path.read_text(encoding="utf-8"))
    assert cm_data["matrix"] == [[10, 2], [1, 15]]

    tbl_data = json.loads(storage.tables_path.read_text(encoding="utf-8"))
    assert tbl_data[0]["columns"] == ["epoch", "loss"]
    assert tbl_data[0]["data"] == [[1, 0.5], [2, 0.3]]
