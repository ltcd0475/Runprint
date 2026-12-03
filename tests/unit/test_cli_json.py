import json

from click.testing import CliRunner

from qr.cli import main
from qr.manifest import RunManifest
from qr.storage.local import RunStorage


def save_run(qr_dir, run_id, *, packages=None, **fields):
    storage = RunStorage(qr_dir, run_id)
    storage.init_run_dir()
    if packages is not None:
        (storage.run_dir / "pip-freeze.txt").write_text(packages, encoding="utf-8")
    storage.save_manifest(RunManifest.model_validate({
        "run_id": run_id,
        "command": ["python", "train.py"],
        "cwd": str(qr_dir.parent),
        "runtime": {
            "os": "test",
            "python_version": "3.12",
            "python_executable": "python",
            "packages_lock": "pip-freeze.txt",
        },
        "hardware": {},
        **fields,
    }))
    return storage


def test_show_json_separates_process_exit_from_failed_status(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    storage = save_run(tmp_path / ".qr", "QR-example-v1", status="failed", exit_code=0)
    storage.stderr_path.write_text("RuntimeError: CUDA error: out of memory\n", encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(main, ["show", "QR-example", "--json"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["run_id"] == "QR-example-v1"
    assert report["status"] == "failed"
    assert report["exit_code"] == 0
    assert report["error_evidence"]["category"] == "cuda_oom"
    assert report["error_evidence"]["path"] == str(storage.stderr_path)
    assert report["logs"]["stdout"] is None
    assert "FAILED" in runner.invoke(main, ["show", "QR-example"]).output


def test_diff_json_compares_saved_evidence_and_marks_unknown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    qr_dir = tmp_path / ".qr"
    old = save_run(qr_dir, "old", packages="torch==1\nnumpy==2\n", inputs={
        "parameters": {"batch_size": 16, "seed": 42},
        "datasets": [{"name": "data", "tag": "train", "uri": "data", "fingerprint": "sha256:abc"}],
    })
    new = save_run(qr_dir, "new", packages="torch==2\nrich==1\n", inputs={
        "parameters": {"batch_size": 32, "seed": 42},
        "datasets": [
            {"name": "data", "tag": "train", "uri": "data", "sha256": "abc"},
            {"name": "data", "tag": "test", "uri": "data"},
        ],
    })
    old.metrics_path.write_text('{"step": 1, "loss": 0.5}\n', encoding="utf-8")
    new.metrics_path.write_text('{"step": 2, "loss": NaN}\n', encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(main, ["diff", "old", "new", "--json"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["parameters"]["batch_size"] == {"status": "changed", "baseline": 16, "current": 32}
    assert report["parameters"]["seed"]["status"] == "unchanged"
    assert report["latest_metrics"] == {"loss": {"status": "unknown", "baseline": 0.5, "current": None}}
    assert {name: item["status"] for name, item in report["packages"]["changes"].items()} == {
        "torch": "changed", "numpy": "removed", "rich": "added",
    }
    assert {item["tag"]: item["status"] for item in report["datasets"]} == {
        "train": "unchanged", "test": "unknown",
    }

    (new.run_dir / "pip-freeze.txt").unlink()
    result = runner.invoke(main, ["diff", "old", "new", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["packages"] == {"status": "unknown", "missing": ["current"], "changes": {}}


def test_json_lookup_errors_use_stderr_and_nonzero_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    qr_dir = tmp_path / ".qr"
    storage = save_run(qr_dir, "existing")
    runner = CliRunner()

    for args in (["show", "missing", "--json"], ["diff", "existing", "missing", "--json"]):
        result = runner.invoke(main, args)
        assert result.exit_code == 1
        assert result.stdout == ""
        assert "Run 'missing' not found" in result.stderr

    storage.manifest_path.write_text("invalid JSON", encoding="utf-8")
    result = runner.invoke(main, ["show", "existing", "--json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Cannot read the manifest" in result.stderr
