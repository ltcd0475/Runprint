"""
Unit tests for Runprint UI Web Server & REST Endpoints
"""

import json
import threading
import time
import urllib.request
from pathlib import Path
from qr.manifest import ArtifactItem, DatasetInput, HardwareSnapshot, RunInputs, RunManifest, RuntimeSnapshot, Timestamps
from qr.scoring import calculate_restorability_score
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage
from qr.ui.server import create_server


def setup_sample_project(tmp_path: Path):
    proj_root = tmp_path / "test_project"
    proj_root.mkdir()
    qr_dir = proj_root / ".qr"
    qr_dir.mkdir()
    runs_dir = qr_dir / "runs"
    runs_dir.mkdir()

    rt = RuntimeSnapshot(os="Windows", python_version="3.11.0", python_executable="python.exe")
    hw = HardwareSnapshot(cpu="Intel Core", cpu_count=8, ram_gb=16.0)

    # Create Run 1
    run1_id = "QR-20260918-AAAA-v1"
    storage1 = RunStorage(qr_dir, run1_id)
    storage1.init_run_dir()
    manifest1 = RunManifest(
        run_id=run1_id,
        command=["python", "train.py", "--lr", "0.001"],
        cwd=str(proj_root),
        tags=["baseline", "test"],
        notes="Initial baseline run",
        status="completed",
        timestamps=Timestamps(started_at="2026-09-18T00:00:00Z", finished_at="2026-09-18T00:01:00Z"),
        duration_seconds=60.0,
        runtime=rt,
        hardware=hw,
        inputs=RunInputs(
            parameters={"lr": 0.001, "batch_size": 32},
            datasets=[DatasetInput(name="train_set", uri="data/train.csv", sha256="abc1234567890")],
        ),
        outputs=None,
        restorability_score=92,
        restorability_status="high",
    )
    storage1.save_manifest(manifest1)
    storage1.stdout_path.write_text("Epoch 1/10: loss=0.5\nEpoch 2/10: loss=0.3\n", encoding="utf-8")
    storage1.metrics_path.write_text('{"step": 1, "loss": 0.5, "acc": 0.8}\n{"step": 2, "loss": 0.3, "acc": 0.9}\n', encoding="utf-8")

    # Create Run 2 (Rerun child)
    run2_id = "QR-20260918-AAAA-v2"
    storage2 = RunStorage(qr_dir, run2_id)
    storage2.init_run_dir()
    manifest2 = RunManifest(
        run_id=run2_id,
        parent_run_id=run1_id,
        command=["python", "train.py", "--lr", "0.0005"],
        cwd=str(proj_root),
        tags=["stage1"],
        status="completed",
        timestamps=Timestamps(started_at="2026-09-18T00:05:00Z", finished_at="2026-09-18T00:06:00Z"),
        duration_seconds=60.0,
        runtime=rt,
        hardware=hw,
        inputs=RunInputs(parameters={"lr": 0.0005, "batch_size": 32}),
        restorability_score=95,
        restorability_status="high",
    )
    storage2.save_manifest(manifest2)
    storage2.metrics_path.write_text('{"step": 1, "loss": 0.4, "acc": 0.85}\n{"step": 2, "loss": 0.2, "acc": 0.94}\n', encoding="utf-8")

    # Populate index
    index = RunIndex(qr_dir / "index.sqlite")
    index.upsert_run(manifest1)
    index.upsert_run(manifest2)

    return proj_root, qr_dir, run1_id, run2_id


def test_ui_server_rest_endpoints(tmp_path: Path):
    proj_root, qr_dir, run1_id, run2_id = setup_sample_project(tmp_path)

    server = create_server(host="127.0.0.1", port=0, project_root=proj_root, qr_dir=qr_dir)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.2)

    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base_url}/") as res:
            assert res.status == 200
            html_body = res.read().decode("utf-8")
            assert "Runprint Hub" in html_body
            assert "/static/runprint-icon.png" in html_body

        # 1.5 GET /static/runprint-icon.png & /favicon.ico
        for icon_route in ("/static/runprint-icon.png", "/favicon.ico"):
            with urllib.request.urlopen(f"{base_url}{icon_route}") as res:
                assert res.status == 200
                assert res.headers.get("Content-Type") == "image/png"
                png_bytes = res.read()
                assert png_bytes.startswith(b"\x89PNG")

        # 2. GET /api/runs
        with urllib.request.urlopen(f"{base_url}/api/runs") as res:
            assert res.status == 200
            data = json.loads(res.read().decode("utf-8"))
            assert len(data["runs"]) == 2
            ids = [r["run_id"] for r in data["runs"]]
            assert run1_id in ids
            assert run2_id in ids
            r1 = next(r for r in data["runs"] if r["run_id"] == run1_id)
            r2 = next(r for r in data["runs"] if r["run_id"] == run2_id)
            assert r1.get("latest_metrics", {}).get("loss") == 0.3
            assert r1.get("latest_metrics", {}).get("acc") == 0.9
            assert r2.get("latest_metrics", {}).get("loss") == 0.2
            assert r2.get("latest_metrics", {}).get("acc") == 0.94

        # 3. GET /api/runs/<run_id>
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}") as res:
            assert res.status == 200
            detail = json.loads(res.read().decode("utf-8"))
            assert detail["manifest"]["run_id"] == run1_id
            assert "restorability" in detail

        # 4. GET /api/runs/<run_id>/logs
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}/logs") as res:
            assert res.status == 200
            log_data = json.loads(res.read().decode("utf-8"))
            assert "Epoch 1/10" in log_data["stdout"]

        # 5. GET /api/runs/<run_id>/metrics
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}/metrics") as res:
            assert res.status == 200
            metrics_data = json.loads(res.read().decode("utf-8"))
            assert len(metrics_data["metrics"]) == 2
            assert metrics_data["metrics"][0]["loss"] == 0.5

        # 6. GET /api/runs/<run_id>/report (Markdown)
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}/report") as res:
            assert res.status == 200
            rep_md = res.read().decode("utf-8")
            assert f"# Runprint Reproducibility Report: `{run1_id}`" in rep_md

        # 7. GET /api/runs/<run_id>/report?format=html
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}/report?format=html") as res:
            assert res.status == 200
            rep_html = res.read().decode("utf-8")
            assert "<!DOCTYPE html>" in rep_html

        # 8. GET /api/compare?run_a=...&run_b=...
        with urllib.request.urlopen(f"{base_url}/api/compare?run_a={run1_id}&run_b={run2_id}") as res:
            assert res.status == 200
            comp = json.loads(res.read().decode("utf-8"))
            assert comp["run_a"]["id"] == run1_id
            assert comp["run_b"]["id"] == run2_id
            assert len(comp["parameters_diff"]) >= 2
            # lr changed from 0.001 to 0.0005
            lr_diff = [p for p in comp["parameters_diff"] if p["key"] == "lr"][0]
            assert lr_diff["changed"] is True

        # 9. PATCH /api/runs/<run_id>/metadata
        req = urllib.request.Request(
            f"{base_url}/api/runs/{run1_id}/metadata",
            data=json.dumps({"notes": "Updated research notes", "tags": ["baseline", "v2-ready"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="PATCH",
        )
        with urllib.request.urlopen(req) as res:
            assert res.status == 200
            patch_data = json.loads(res.read().decode("utf-8"))
            assert patch_data["notes"] == "Updated research notes"
            assert "v2-ready" in patch_data["tags"]

        # 10. DELETE /api/runs/<run_id>
        del_req = urllib.request.Request(f"{base_url}/api/runs/{run2_id}", method="DELETE")
        with urllib.request.urlopen(del_req) as res:
            assert res.status == 200
            del_data = json.loads(res.read().decode("utf-8"))
            assert del_data["deleted_run_id"] == run2_id

        # Verify run2 is gone
        with urllib.request.urlopen(f"{base_url}/api/runs") as res:
            assert res.status == 200
            runs_after = json.loads(res.read().decode("utf-8"))["runs"]
            assert len(runs_after) == 1
            assert runs_after[0]["run_id"] == run1_id

        # 11. GET /api/scripts & GET /api/scripts/inspect
        dummy_script = proj_root / "sample_eval.py"
        dummy_script.write_text(
            "import argparse\nparser = argparse.ArgumentParser()\nparser.add_argument('--threshold', type=float, default=0.5)\n",
            encoding="utf-8",
        )
        with urllib.request.urlopen(f"{base_url}/api/scripts") as res:
            assert res.status == 200
            scripts_data = json.loads(res.read().decode("utf-8"))
            assert "project" in scripts_data

        with urllib.request.urlopen(f"{base_url}/api/scripts/inspect?path=sample_eval.py") as res:
            assert res.status == 200
            inspect_data = json.loads(res.read().decode("utf-8"))
            assert len(inspect_data["parameters"]) == 1
            assert inspect_data["parameters"][0]["name"] == "threshold"

        # 12. POST /api/runs/launch
        launch_req = urllib.request.Request(
            f"{base_url}/api/runs/launch",
            data=json.dumps({"command": "python -c 'print(1)'", "tags": ["launched"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(launch_req) as res:
            assert res.status == 200
            launch_data = json.loads(res.read().decode("utf-8"))
            launched_id = launch_data["run_id"]
            assert launched_id.startswith("QR-")

        # 13. POST /api/runs/<run_id>/abort
        abort_req = urllib.request.Request(
            f"{base_url}/api/runs/{launched_id}/abort",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(abort_req) as res:
            assert res.status == 200
            abort_data = json.loads(res.read().decode("utf-8"))
            assert abort_data["success"] is True

        # 14. POST /api/sync
        sync_req = urllib.request.Request(
            f"{base_url}/api/sync",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(sync_req) as res:
            assert res.status == 200
            sync_data = json.loads(res.read().decode("utf-8"))
            assert sync_data["status"] == "success"
            assert "scanned_disk" in sync_data

        # 15. POST /api/runs/<run_id>/notes (Dynamic research note appending)
        note_req = urllib.request.Request(
            f"{base_url}/api/runs/{run1_id}/notes",
            data=json.dumps({"text": "Observed gradient spike at step 2", "tag": "anomaly"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(note_req) as res:
            assert res.status == 200
            note_res = json.loads(res.read().decode("utf-8"))
            assert note_res["success"] is True
            assert note_res["note"]["tag"] == "anomaly"
            assert note_res["note"]["text"] == "Observed gradient spike at step 2"

        # Verify GET /api/runs/<run_id> now returns notes_log
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}") as res:
            assert res.status == 200
            detail_with_notes = json.loads(res.read().decode("utf-8"))
            assert "notes_log" in detail_with_notes
            assert len(detail_with_notes["notes_log"]) == 1
            assert detail_with_notes["notes_log"][0]["tag"] == "anomaly"

        # 16. Evaluation Suite: GET /api/runs/<run_id>/eval
        # First verify empty eval returns has_eval: False
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}/eval") as res:
            assert res.status == 200
            eval_empty = json.loads(res.read().decode("utf-8"))
            assert eval_empty["has_eval"] is False
            assert eval_empty["confusion_matrix"] is None
            assert eval_empty["classification_report"] is None
            assert eval_empty["tables"] == []

        # Populate evaluation artifacts on disk
        storage1 = RunStorage(qr_dir, run1_id)
        storage1.init_eval_dir()
        storage1.confusion_matrix_path.write_text(
            json.dumps({"matrix": [[45, 5], [2, 48]], "labels": ["Cat", "Dog"]}),
            encoding="utf-8"
        )
        storage1.classification_report_path.write_text(
            json.dumps({"accuracy": 0.93, "macro avg": {"f1-score": 0.93}}),
            encoding="utf-8"
        )
        storage1.tables_path.write_text(
            json.dumps([{"name": "test_table", "columns": ["id", "val"], "data": [[1, 10]]}]),
            encoding="utf-8"
        )

        # Re-fetch /eval
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}/eval") as res:
            assert res.status == 200
            eval_data = json.loads(res.read().decode("utf-8"))
            assert eval_data["has_eval"] is True
            assert eval_data["confusion_matrix"]["matrix"] == [[45, 5], [2, 48]]
            assert eval_data["classification_report"]["accuracy"] == 0.93
            assert len(eval_data["tables"]) == 1
            assert eval_data["tables"][0]["name"] == "test_table"

        # Verify GET /api/runs/<run1_id> returns has_eval: True
        with urllib.request.urlopen(f"{base_url}/api/runs/{run1_id}") as res:
            assert res.status == 200
            run1_detail = json.loads(res.read().decode("utf-8"))
            assert run1_detail["has_eval"] is True

    finally:
        server.shutdown()
        server.server_close()
