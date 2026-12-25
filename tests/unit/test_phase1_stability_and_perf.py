"""
Comprehensive Phase 1 Regression, Security, and Performance Verification Suite
==============================================================================
Covers all 12 verified P0 correctness/security/data-loss fixes, pure-Python
caching & speedup primitives, and binary streaming with Smart CR collapse.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import qr
import runprint
from qr.bundle import create_reproducibility_bundle, unpack_reproducibility_bundle
from qr.cli import main as cli_main
from qr.env import diff_environments, get_current_environment_packages
from qr.manifest import (
    HardwareSnapshot,
    RunInputs,
    RunManifest,
    RuntimeSnapshot,
    Timestamps,
)
from qr.project import WorkspaceManager, get_qr_dir, init_project
from qr.sdk import _reset_sdk_state
from qr.snapshot import hardware as hw_mod
from qr.snapshot import runtime as rt_mod
from qr.snapshot.git import (
    capture_git_snapshot,
    compute_git_patch_hash,
    compute_working_tree_patch_hash,
)
from qr.storage.index import RunIndex, compute_execution_fingerprint
from qr.storage.local import RunStorage
from qr.subprocess_runner import _stream_pipe_binary, run_command_with_tee
from qr.ui.server import create_server


# ---------------------------------------------------------------------------
# 1. CLI fixes: qr fork, qr pack, qr bundle (Defects #1 & #2)
# ---------------------------------------------------------------------------

def test_cli_pack_bundle_and_fork_commands(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("qr.cli.find_project_root", lambda *args, **kwargs: tmp_path)
    init_project(tmp_path)

    script = tmp_path / "train.py"
    script.write_text("print('phase1_cli_ok')\n", encoding="utf-8")

    runner = CliRunner()
    res_run = runner.invoke(cli_main, ["run", "--", "python", "train.py"])
    assert res_run.exit_code == 0, res_run.output
    assert "phase1_cli_ok" in res_run.output

    qr_dir = get_qr_dir(tmp_path)
    runs = RunStorage.list_all_runs(qr_dir)
    assert len(runs) == 1
    run_id = runs[0].run_id
    short_suffix = run_id[-6:]

    # qr pack with short suffix (exercises fixed resolve_run_id(qr_dir, run_id) arg order)
    pack_zip = tmp_path / "packed_out.zip"
    res_pack = runner.invoke(cli_main, ["pack", short_suffix, "-o", str(pack_zip)])
    assert res_pack.exit_code == 0, res_pack.output
    assert pack_zip.is_file()

    # qr bundle alias (exercises fixed ctx.invoke(pack_cmd, ...))
    bundle_zip = tmp_path / "bundled_out.zip"
    res_bundle = runner.invoke(cli_main, ["bundle", run_id, "-o", str(bundle_zip)])
    assert res_bundle.exit_code == 0, res_bundle.output
    assert bundle_zip.is_file()

    # qr fork (exercises fixed resolve_run_id(qr_dir, run_id) arg order)
    res_fork = runner.invoke(cli_main, ["fork", short_suffix, "--force"])
    assert res_fork.exit_code == 0, res_fork.output
    assert run_id in res_fork.output


# ---------------------------------------------------------------------------
# 2. Bundle pack/unpack completeness, safe quoting, and Zip-Slip guard (#3)
# ---------------------------------------------------------------------------

def test_bundle_roundtrip_direct_packages_stderr_artifacts_notes_and_escaping(tmp_path: Path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    script_name = "my train script.py"
    (repo_root / script_name).write_text("print('quoted ok')\n", encoding="utf-8")

    run_dir = tmp_path / "src_qr" / "runs" / "QR-PACK-001"
    (run_dir / "code_snapshot").mkdir(parents=True)
    (run_dir / "environment").mkdir(parents=True)
    (run_dir / "code_snapshot" / script_name).write_text("print('quoted ok')\n", encoding="utf-8")
    (run_dir / "environment" / "pip-freeze.txt").write_text("click==8.1.7\n", encoding="utf-8")
    (run_dir / "environment" / "direct-packages.txt").write_text("click==8.1.7\n", encoding="utf-8")
    (run_dir / "stdout.log").write_text("stdout ok\n", encoding="utf-8")
    (run_dir / "stderr.log").write_text("stderr warning\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text('{"loss": 0.1}\n', encoding="utf-8")
    (run_dir / "artifacts.json").write_text('[{"path": "model.pt", "kind": "model"}]\n', encoding="utf-8")
    (run_dir / "notes.jsonl").write_text('{"text": "good run", "tag": "note"}\n', encoding="utf-8")

    manifest = RunManifest(
        run_id="QR-PACK-001",
        command=["python", script_name, "--label", "hello world"],
        cwd=str(repo_root),
        entrypoint=script_name,
        timestamps=Timestamps(started_at="2026-10-01T00:00:00Z"),
        runtime=RuntimeSnapshot(
            os="Windows 11",
            python_version="3.11.0",
            python_executable="python",
            packages_lock="environment/pip-freeze.txt",
            packages_direct_file="environment/direct-packages.txt",
        ),
        hardware=HardwareSnapshot(),
        status="completed",
    )
    (run_dir / "manifest.json").write_text(manifest.to_json(indent=2), encoding="utf-8")

    out_zip = tmp_path / "bundle_QR-PACK-001.zip"
    create_reproducibility_bundle(manifest, repo_root, run_dir, output_zip_path=out_zip)

    prefix = "bundle_QR-PACK-001"
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert f"{prefix}/environment/packages.lock" in names
        assert f"{prefix}/environment/direct_packages.txt" in names
        assert f"{prefix}/logs/stderr.log" in names
        assert f"{prefix}/metadata/artifacts.json" in names
        assert f"{prefix}/logs/notes.jsonl" in names

        bat = zf.read(f"{prefix}/run_reproduce.bat").decode("utf-8")
        assert '"my train script.py"' in bat
        assert '"hello world"' in bat
        # Every pause statement must be guarded by QR_BATCH_PAUSE
        for line in bat.splitlines():
            stripped = line.strip().lower()
            if stripped == "pause":
                pytest.fail("Found unguarded 'pause' in run_reproduce.bat")
        assert bat.count('if "%QR_BATCH_PAUSE%"=="1" pause') == 2

        sh = zf.read(f"{prefix}/run_reproduce.sh").decode("utf-8")
        assert "'my train script.py'" in sh
        assert "'hello world'" in sh

    # Round-trip unpack into fresh QR repo
    dst_qr = tmp_path / "dst_qr"
    (dst_qr / "runs").mkdir(parents=True)
    imported_id = unpack_reproducibility_bundle(out_zip, dst_qr)
    assert imported_id == "QR-PACK-001"

    imp_dir = dst_qr / "runs" / imported_id
    assert (imp_dir / "environment" / "pip-freeze.txt").is_file()
    assert (imp_dir / "environment" / "direct-packages.txt").is_file()
    assert (imp_dir / "stderr.log").read_text(encoding="utf-8") == "stderr warning\n"
    assert (imp_dir / "artifacts.json").is_file()
    assert (imp_dir / "notes.jsonl").is_file()


def test_bundle_unpack_blocks_zip_slip_unsafe_run_id_and_symlinks(tmp_path: Path):
    dst_qr = tmp_path / "dst_qr"
    (dst_qr / "runs").mkdir(parents=True)

    base_manifest = RunManifest(
        run_id="QR-SAFE-1",
        command=["python", "a.py"],
        cwd=str(tmp_path),
        runtime=RuntimeSnapshot(os="Linux", python_version="3.11.0", python_executable="python"),
        hardware=HardwareSnapshot(),
    )

    # Case A: Zip-Slip in code_snapshot
    slip_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("bundle_QR-SAFE-1/metadata/manifest.json", base_manifest.to_json())
        zf.writestr("bundle_QR-SAFE-1/code_snapshot/../../pwned.txt", "evil")
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        unpack_reproducibility_bundle(slip_zip, dst_qr)
    assert not (dst_qr / "pwned.txt").exists()

    # Case B: Unsafe run_id in manifest
    bad_id_manifest = base_manifest.model_copy(update={"run_id": "../escape"})
    bad_id_zip = tmp_path / "bad_id.zip"
    with zipfile.ZipFile(bad_id_zip, "w") as zf:
        zf.writestr("bundle_x/metadata/manifest.json", bad_id_manifest.to_json())
    with pytest.raises(ValueError, match="Unsafe.*run_id"):
        unpack_reproducibility_bundle(bad_id_zip, dst_qr)

    # Case C: Symlink entry inside zip
    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("bundle_QR-SAFE-1/metadata/manifest.json", base_manifest.to_json())
        info = zipfile.ZipInfo("bundle_QR-SAFE-1/code_snapshot/link.py")
        info.external_attr = (0o120777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="Symlink"):
        unpack_reproducibility_bundle(symlink_zip, dst_qr)


# ---------------------------------------------------------------------------
# 3. Workspace POST /api/sync, Path-Traversal Guard, Rerun restore_env (#4, #5, #6, #12c)
# ---------------------------------------------------------------------------

def _make_manifest(run_id: str, cwd: Path, lock_rel: str | None = None) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        command=["python", "train.py"],
        cwd=str(cwd),
        timestamps=Timestamps(started_at="2026-10-01T00:00:00Z", finished_at="2026-10-01T00:00:05Z"),
        runtime=RuntimeSnapshot(
            os="TestOS",
            python_version="3.11.0",
            python_executable=sys.executable,
            packages_lock=lock_rel,
        ),
        hardware=HardwareSnapshot(),
        status="completed",
        exit_code=0,
        duration_seconds=5.0,
    )


def test_workspace_api_sync_returns_unified_list_schema(tmp_path: Path):
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()
    init_project(proj_a, "ProjA")
    init_project(proj_b, "ProjB")

    # Write runs on disk WITHOUT indexing them yet
    for proj, rid in ((proj_a, "QR-A-UNINDEXED"), (proj_b, "QR-B-UNINDEXED")):
        qr_dir = get_qr_dir(proj)
        st = RunStorage(qr_dir, rid)
        st.init_run_dir()
        st.save_manifest(_make_manifest(rid, proj))

    wm = WorkspaceManager(tmp_path)
    server = create_server(host="127.0.0.1", port=0, project_root=tmp_path, workspace_manager=wm, is_workspace=True)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/sync", data=b"{}", method="POST")
        with urllib.request.urlopen(req) as res:
            assert res.status == 200
            data = json.loads(res.read().decode("utf-8"))
            assert data["status"] == "success"
            assert isinstance(data["added"], list)
            assert isinstance(data["updated"], list)
            assert isinstance(data["pruned"], list)
            assert set(data["added"]) == {"QR-A-UNINDEXED", "QR-B-UNINDEXED"}
            assert data["scanned_disk"] == 2
            assert data["total_changes"] >= 2
    finally:
        server.shutdown()
        server.server_close()


def test_server_path_traversal_guard_and_rerun_restore_env(tmp_path: Path):
    proj = tmp_path / "proj"
    proj.mkdir()
    init_project(proj)
    qr_dir = get_qr_dir(proj)

    rid = "QR-SEC-001"
    st = RunStorage(qr_dir, rid)
    st.init_run_dir()
    (st.run_dir / "environment").mkdir(exist_ok=True)
    (st.run_dir / "environment" / "pip-freeze.txt").write_text("click==8.1.7\n", encoding="utf-8")
    mf = _make_manifest(rid, proj, lock_rel="environment/pip-freeze.txt")
    st.save_manifest(mf)
    RunIndex(qr_dir / "index.sqlite").upsert_run(mf)

    server = create_server(host="127.0.0.1", port=0, project_root=proj, qr_dir=qr_dir)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. DELETE /api/runs/. MUST return 400 and NEVER wipe .qr/runs/
        req = urllib.request.Request(f"{base_url}/api/runs/.", method="DELETE")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req)
        assert exc_info.value.code == 400
        assert (qr_dir / "runs" / rid / "manifest.json").is_file()

        # 2. Encoded traversal on GET /api/runs/..%2Fsecret and double-encoded
        for bad_path in (
            "/api/runs/..%2Fsecret",
            "/api/runs/..%252Fsecret",
            "/api/runs/..%5Csecret",
            "/api/compare?run_a=..&run_b=QR-SEC-001",
            "/api/scripts/inspect?path=../../etc/passwd",
            "/api/scripts/inspect?path=train.py&base_run_id=..",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{base_url}{bad_path}")
            assert exc_info.value.code == 400, f"Expected 400 for {bad_path}"

        # 3. POST /api/runs/<id>/rerun with restore_env=True wires create_isolated_environment -> venv_python
        fake_venv_py = tmp_path / "fake_venv" / "python"
        with patch("qr.env.create_isolated_environment", return_value=fake_venv_py) as mock_env, \
             patch.object(server.RequestHandlerClass.supervisor, "launch_run", return_value="QR-SEC-001-v2") as mock_launch:
            rerun_req = urllib.request.Request(
                f"{base_url}/api/runs/{rid}/rerun",
                data=json.dumps({"restore_env": True, "allow_env_mismatch": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(rerun_req) as res:
                assert res.status == 200
                body = json.loads(res.read().decode("utf-8"))
                assert body["run_id"] == "QR-SEC-001-v2"

            mock_env.assert_called_once()
            mock_launch.assert_called_once()
            assert mock_launch.call_args.kwargs.get("venv_python") == str(fake_venv_py)
    finally:
        server.shutdown()
        server.server_close()


def test_index_html_launch_studio_endpoint_and_delta_rendering():
    html_path = Path(__file__).resolve().parents[2] / "src" / "qr" / "ui" / "static" / "index.html"
    content = html_path.read_text(encoding="utf-8")
    assert "/api/preflight/duplicate" not in content
    assert "/api/runs/check-duplicate?cmd=" in content
    assert "studio-target-project-select" in content
    assert "Object.entries(d.changed || {})" in content


# ---------------------------------------------------------------------------
# 4. SDK Serialization, runprint parity, with qr.run env & DDP guard (#7, #11)
# ---------------------------------------------------------------------------

class _DummyTensorScalar:
    """Mimics a 0-d PyTorch/NumPy scalar exposing both .item() and .tolist()."""
    def __init__(self, value: float):
        self._v = value

    def item(self):
        return self._v

    def tolist(self):
        return [self._v]


class _DummyFloatLike:
    def __float__(self):
        return 3.25


def test_sdk_serialization_non_json_types_and_runprint_parity(tmp_path: Path, monkeypatch):
    _reset_sdk_state()
    monkeypatch.chdir(tmp_path)
    init_project(tmp_path)

    # 1. Verify 100% export parity between import runprint and import qr
    assert set(runprint.__all__) == set(qr.__all__)
    for name in qr.__all__:
        assert getattr(runprint, name) is getattr(qr, name), f"Mismatch for runprint.{name}"

    # 2. Verify non-JSON types serialize cleanly across log_metric, log_config, log_model_summary, activate
    run_id = qr.activate(
        cwd=tmp_path,
        finalize=False,
        params={"data_dir": tmp_path / "data", "lr": _DummyTensorScalar(0.01), "tags_set": {"a"}},
    )
    assert run_id
    qr.log_metric({"loss": _DummyTensorScalar(0.42), "score": _DummyFloatLike(), "ckpt": tmp_path / "m.pt"}, step=1)
    qr.log_config({"weights_path": tmp_path / "w.bin", "alpha": _DummyTensorScalar(0.5)})
    qr.log_model_summary({"total_parameters": _DummyTensorScalar(1024), "export_dir": tmp_path})
    qr.finish()

    run_dir = get_qr_dir(tmp_path) / "runs" / run_id
    metrics_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) == 1
    m_row = json.loads(metrics_lines[0])
    assert m_row["loss"] == pytest.approx(0.42)
    assert m_row["score"] == pytest.approx(3.25)
    assert m_row["ckpt"] == str(tmp_path / "m.pt")

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["weights_path"] == str(tmp_path / "w.bin")
    assert cfg["alpha"] == pytest.approx(0.5)

    ms = json.loads((run_dir / "model_summary.json").read_text(encoding="utf-8"))
    assert ms["total_parameters"] == 1024
    assert ms["export_dir"] == str(tmp_path)

    _reset_sdk_state()


def test_with_qr_run_restores_outer_env_and_ddp_noop(tmp_path: Path, monkeypatch):
    _reset_sdk_state()
    monkeypatch.chdir(tmp_path)
    init_project(tmp_path)
    qr_dir = get_qr_dir(tmp_path)

    # Outer CLI environment must be preserved after exiting with qr.run(...)
    monkeypatch.setenv("QR_RUN_ID", "QR-OUTER-CLI")
    monkeypatch.setenv("QR_RUN_DIR", str(tmp_path / "outer"))

    with qr.run(cwd=tmp_path, command=["python", "grid.py"], params={"lr": 0.001}) as ctx:
        assert ctx.run_id != "QR-OUTER-CLI"
        assert os.environ["QR_RUN_ID"] == ctx.run_id
        assert (ctx.run_dir / "config.json").is_file()
        assert (ctx.run_dir / "run.pid").is_file()
        # Live running row must be visible in SQLite before __exit__
        idx = RunIndex(qr_dir / "index.sqlite")
        rows = {r["run_id"]: r for r in idx.list_runs(auto_reconcile=False)}
        assert rows[ctx.run_id]["status"] == "running"
        assert rows[ctx.run_id]["parent_run_id"] == "QR-OUTER-CLI"

    assert os.environ.get("QR_RUN_ID") == "QR-OUTER-CLI"
    assert os.environ.get("QR_RUN_DIR") == str(tmp_path / "outer")

    # DDP non-main process (RANK=1) must be a clean no-op
    runs_before = {p.name for p in (qr_dir / "runs").iterdir()}
    monkeypatch.setenv("RANK", "1")
    with qr.run(cwd=tmp_path, command=["python", "ddp.py"]) as noop_ctx:
        qr.log_metric({"loss": 0.9})
        assert noop_ctx.run_id == "QR-OUTER-CLI"
    runs_after = {p.name for p in (qr_dir / "runs").iterdir()}
    assert runs_after == runs_before

    _reset_sdk_state()


# ---------------------------------------------------------------------------
# 5. Git unborn HEAD, .qr/ exclusion, and dirty patch hash fingerprint (#8)
# ---------------------------------------------------------------------------

def test_git_unborn_head_excludes_qr_and_distinguishes_dirty_trees(tmp_path: Path):
    repo = tmp_path / "git_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)

    # Unborn HEAD: create tracked-candidate file + .qr/ run dir
    (repo / "train.py").write_text("print('v0')\n", encoding="utf-8")
    fake_qr_file = repo / ".qr" / "runs" / "r1" / "manifest.json"
    fake_qr_file.parent.mkdir(parents=True)
    fake_qr_file.write_text('{"run_id": "r1"}\n', encoding="utf-8")

    run_dir_0 = repo / ".qr" / "runs" / "r0"
    run_dir_0.mkdir(parents=True)
    snap0 = capture_git_snapshot(repo, run_dir_0)
    assert snap0 is not None
    assert snap0.commit is None
    assert snap0.dirty is True
    assert "train.py" in snap0.modified_files
    assert not any(f.startswith(".qr") for f in snap0.modified_files)
    assert snap0.diff_file is not None
    assert compute_git_patch_hash(run_dir_0 / snap0.diff_file) is not None

    # Commit v0, then test two distinct dirty edits on the SAME HEAD commit
    subprocess.run(["git", "add", "train.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    (repo / "train.py").write_text("print('dirty edit A')\n", encoding="utf-8")
    h1 = compute_working_tree_patch_hash(repo)
    fp1 = compute_execution_fingerprint(["python", "train.py"], git_commit=head_sha, git_dirty=True, git_patch_hash=h1)

    (repo / "train.py").write_text("print('dirty edit B')\n", encoding="utf-8")
    h2 = compute_working_tree_patch_hash(repo)
    fp2 = compute_execution_fingerprint(["python", "train.py"], git_commit=head_sha, git_dirty=True, git_patch_hash=h2)

    assert h1 is not None and h2 is not None
    assert h1 != h2
    assert fp1 != fp2


# ---------------------------------------------------------------------------
# 6. qr doctor live PID preservation and read-only check (#9)
# ---------------------------------------------------------------------------

def test_doctor_preserves_live_pid_and_is_readonly_without_fix(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("qr.cli.find_project_root", lambda *args, **kwargs: tmp_path)
    init_project(tmp_path)
    qr_dir = get_qr_dir(tmp_path)

    # Live running process (current PID)
    live_st = RunStorage(qr_dir, "QR-LIVE-PID")
    live_st.init_run_dir()
    live_mf = RunManifest(
        run_id="QR-LIVE-PID",
        command=["python", "train.py"],
        cwd=str(tmp_path),
        timestamps=Timestamps(),
        runtime=RuntimeSnapshot(os="TestOS", python_version="3.11.0", python_executable="python", pid=os.getpid()),
        hardware=HardwareSnapshot(),
        pid=os.getpid(),
        status="running",
    )
    live_st.save_manifest(live_mf)

    # Dead orphaned process
    dead_st = RunStorage(qr_dir, "QR-DEAD-PID")
    dead_st.init_run_dir()
    dead_mf = RunManifest(
        run_id="QR-DEAD-PID",
        command=["python", "train.py"],
        cwd=str(tmp_path),
        timestamps=Timestamps(),
        runtime=RuntimeSnapshot(os="TestOS", python_version="3.11.0", python_executable="python", pid=99999999),
        hardware=HardwareSnapshot(),
        pid=99999999,
        status="running",
    )
    dead_st.save_manifest(dead_mf)

    runner = CliRunner()
    # Read-only doctor must report ONLY 1 orphaned run and must NOT mutate manifests on disk
    res_check = runner.invoke(cli_main, ["doctor"])
    assert res_check.exit_code == 0, res_check.output
    assert "Found 1 run(s) stuck in 'running'" in res_check.output
    assert live_st.load_manifest().status == "running"
    assert dead_st.load_manifest().status == "running"

    # Doctor --fix repairs dead run (computing duration_seconds) while keeping live run untouched
    res_fix = runner.invoke(cli_main, ["doctor", "--fix"])
    assert res_fix.exit_code == 0, res_fix.output
    assert live_st.load_manifest().status == "running"
    repaired = dead_st.load_manifest()
    assert repaired.status == "interrupted"
    assert repaired.duration_seconds is not None and repaired.duration_seconds >= 0.0


# ---------------------------------------------------------------------------
# 7. Hardware / Runtime / Env caches, QR_NO_CACHE=1, RECORD fallback
# ---------------------------------------------------------------------------

def test_caches_no_cache_bypass_env_parity_and_record_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("QR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("QR_NO_CACHE", raising=False)
    hw_mod._clear_caches()
    rt_mod._clear_caches()

    # 1. Hardware snapshot returns isolated deep copy and respects cache / QR_NO_CACHE=1
    hw1 = hw_mod.capture_hardware_snapshot()
    hw1.gpu.append("MUTATED_GPU")
    hw2 = hw_mod.capture_hardware_snapshot()
    assert "MUTATED_GPU" not in hw2.gpu
    assert (tmp_path / "cache" / "hardware.json").is_file()

    monkeypatch.setenv("QR_NO_CACHE", "1")
    hw_mod._clear_caches()
    hw3 = hw_mod.capture_hardware_snapshot()
    assert isinstance(hw3, HardwareSnapshot)
    monkeypatch.delenv("QR_NO_CACHE", raising=False)

    # 2. generate_pip_freeze_text excludes bootstrap packages and matches diff_environments cleanly
    freeze_txt = rt_mod.generate_pip_freeze_text()
    assert freeze_txt is not None
    pkgs = get_current_environment_packages()
    for excluded in ("pip", "setuptools", "wheel", "distribute"):
        assert excluded not in pkgs
    drift = diff_environments(freeze_txt)
    assert not drift.has_drift

    # 3. PEP 517 wheel without top_level.txt resolves via RECORD fallback
    fake_dist = MagicMock()
    fake_dist.metadata = {"Name": "modern-ml-lib"}
    fake_dist.version = "1.2.3"

    def _fake_read_text(name: str):
        if name == "top_level.txt":
            return None
        if name == "RECORD":
            return (
                "modern_ml/__init__.py,sha256=abc,10\n"
                "modern_ml/core.py,sha256=def,20\n"
                "modern_ml_lib-1.2.3.dist-info/METADATA,sha256=xyz,30\n"
            )
        return None

    fake_dist.read_text.side_effect = _fake_read_text

    rt_mod._clear_caches()
    with patch("qr.snapshot.runtime.md.distributions", return_value=[fake_dist]):
        mod_to_pkg, canon_to_pkg = rt_mod._get_module_to_package_maps(None)
    assert mod_to_pkg.get("modern_ml") == ("modern-ml-lib", "1.2.3")
    assert canon_to_pkg.get("modern-ml-lib") == ("modern-ml-lib", "1.2.3")
    rt_mod._clear_caches()


# ---------------------------------------------------------------------------
# 8. Binary Subprocess Streaming: PYTHONUNBUFFERED=1, chunk CRLF, Smart CR
# ---------------------------------------------------------------------------

def test_subprocess_runner_unbuffered_on_start_crlf_and_smart_cr(tmp_path: Path):
    # 1. Direct _stream_pipe_binary test: chunk-boundary \r\n, raw \r to terminal, Smart CR in log
    r_fd, w_fd = os.pipe()
    log_buf = io.StringIO()
    term_raw = io.BytesIO()

    class _FakeTerminal:
        def __init__(self, raw_buf: io.BytesIO):
            self.buffer = raw_buf

        def write(self, s: str):
            self.buffer.write(s.encode("utf-8"))

        def flush(self):
            pass

    term_stream = _FakeTerminal(term_raw)
    write_lock = threading.Lock()
    stop_event = threading.Event()

    def _producer():
        with os.fdopen(w_fd, "wb", buffering=0) as wf:
            # Split \r\n across separate OS writes (chunk boundary)
            wf.write(b"hello\r")
            time.sleep(0.02)
            wf.write(b"\nworld\r\n")
            time.sleep(0.02)
            for i in range(50):
                wf.write(f"\rStep {i}/50".encode("utf-8"))
            wf.write(b"\n")

    prod_t = threading.Thread(target=_producer)
    prod_t.start()
    with os.fdopen(r_fd, "rb", buffering=0) as rf:
        _stream_pipe_binary(rf, log_buf, term_stream, write_lock, stop_event, cr_flush_interval=10.0)
    prod_t.join(timeout=5)

    # Terminal received raw \r untouched for smooth tqdm rendering
    assert b"\rStep 0/50\rStep 1/50" in term_raw.getvalue()
    # Log file emits initial progress frame immediately, throttles intermediate redraws,
    # commits final frame on newline, and preserves split \r\n without extra blank lines
    assert log_buf.getvalue().splitlines() == ["hello", "world", "Step 0/50", "Step 49/50"]

    # 2. Live execution test: PYTHONUNBUFFERED=1, on_start PID, and Smart CR collapse in stdout.log
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    seen_pids: list[int] = []

    code = (
        "import os, sys; "
        "print('UNBUF=' + os.environ.get('PYTHONUNBUFFERED', '')); "
        "[sys.stdout.write(f'\\rProg {i}/40') or sys.stdout.flush() for i in range(41)]; "
        "print()"
    )
    result = run_command_with_tee(
        command=[sys.executable, "-c", code],
        cwd=tmp_path,
        stdout_log_path=stdout_log,
        stderr_log_path=stderr_log,
        on_start=lambda pid: seen_pids.append(pid),
    )

    assert result.exit_code == 0
    assert len(seen_pids) == 1 and seen_pids[0] > 0

    log_lines = [ln for ln in stdout_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert "UNBUF=1" in log_lines
    assert any("Prog 40/40" in ln for ln in log_lines)
    # Collapsed progress lines must be far fewer than 41
    assert len(log_lines) < 10


# ---------------------------------------------------------------------------
# 9. EGM Audit Hardening Regressions (B1–B8, M1–M11)
# ---------------------------------------------------------------------------

def test_b1_delete_and_abort_completed_run_never_kills_reused_pid(tmp_path: Path):
    proj = tmp_path / "proj"
    proj.mkdir()
    init_project(proj)
    qr_dir = get_qr_dir(proj)

    rid = "QR-DONE-PID-REUSE"
    st = RunStorage(qr_dir, rid)
    st.init_run_dir()
    mf = _make_manifest(rid, proj)
    # Simulate OS PID reuse: historical completed run carries a currently-live PID
    mf.pid = os.getpid()
    st.save_manifest(mf)
    (st.run_dir / "run.pid").write_text(str(os.getpid()), encoding="utf-8")
    RunIndex(qr_dir / "index.sqlite").upsert_run(mf)

    server = create_server(host="127.0.0.1", port=0, project_root=proj, qr_dir=qr_dir)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with patch("qr.ui.server.subprocess.run") as mock_sub_run:
            # POST /abort on a completed run must NOT kill anything and must NOT overwrite status
            abort_req = urllib.request.Request(
                f"{base_url}/api/runs/{rid}/abort",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(abort_req) as res:
                assert res.status == 200
            assert st.load_manifest().status == "completed"
            mock_sub_run.assert_not_called()

            # DELETE /api/runs/<id> on a completed run must delete cleanly without calling taskkill
            del_req = urllib.request.Request(f"{base_url}/api/runs/{rid}", method="DELETE")
            with urllib.request.urlopen(del_req) as res:
                assert res.status == 200
            mock_sub_run.assert_not_called()
            assert not st.run_dir.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_b2_reconcile_active_runs_toctou_and_wrapper_pid_guard(tmp_path: Path):
    init_project(tmp_path)
    qr_dir = get_qr_dir(tmp_path)
    idx = RunIndex(qr_dir / "index.sqlite")

    # Case 1: SQLite still says 'running' with dead PID, but manifest.json already completed
    rid_done = "QR-TOCTOU-DONE"
    st_done = RunStorage(qr_dir, rid_done)
    st_done.init_run_dir()
    mf_running = _make_manifest(rid_done, tmp_path)
    mf_running.status = "running"
    mf_running.pid = 99999999
    mf_running.runtime.pid = 99999999
    mf_running.timestamps.finished_at = None
    mf_running.duration_seconds = None
    st_done.save_manifest(mf_running)
    idx.upsert_run(mf_running)

    # Simulate run completing on disk right before reconcile_active_runs reads manifest.json
    mf_running.status = "completed"
    mf_running.exit_code = 0
    mf_running.timestamps.finished_at = "2026-10-01T00:00:10Z"
    st_done.save_manifest(mf_running)

    # Case 2: Child PID exited (dead), but wrapper runtime.pid is still alive finalizing
    rid_finishing = "QR-WRAPPER-ALIVE"
    st_fin = RunStorage(qr_dir, rid_finishing)
    st_fin.init_run_dir()
    mf_fin = _make_manifest(rid_finishing, tmp_path)
    mf_fin.status = "running"
    mf_fin.pid = 99999998
    mf_fin.runtime.pid = os.getpid()  # wrapper still alive
    mf_fin.timestamps.finished_at = None
    mf_fin.duration_seconds = None
    st_fin.save_manifest(mf_fin)
    idx.upsert_run(mf_fin)

    reconciled = idx.reconcile_active_runs(qr_dir)
    assert rid_done not in reconciled
    assert rid_finishing not in reconciled
    assert st_done.load_manifest().status == "completed"
    assert st_fin.load_manifest().status == "running"


def test_b4_b5_env_file_url_editable_parity_and_runtime_record_filter(tmp_path: Path, monkeypatch):
    from qr.env import sanitize_freeze_for_install

    # 1. Local file:// path with spaces (%20) survives sanitize_freeze_for_install
    spaced_pkg = tmp_path / "my local pkg"
    spaced_pkg.mkdir()
    uri = spaced_pkg.as_uri()
    sanitized = sanitize_freeze_for_install(f"my-local-pkg @ {uri}\n")
    assert f"my-local-pkg @ {uri}" in sanitized

    # 2. Legacy `-e ...#egg=my-pkg` matches Phase 1 `file:///...` without false drift
    drift = diff_environments(
        "-e git+https://example.com/repo.git#egg=my-pkg\n",
        current_packages={"my-pkg": "file:///C:/Projects/my-pkg"},
    )
    assert not drift.has_drift

    # 3. PEP 610 subdirectory preserved by _format_distribution_line
    sub_dist = MagicMock()
    sub_dist.metadata = {"Name": "mono-subpkg"}
    sub_dist.version = "0.1.0"
    sub_dist.read_text.return_value = json.dumps(
        {
            "url": "https://github.com/org/mono.git",
            "subdirectory": "packages/sub",
            "vcs_info": {"vcs": "git", "commit_id": "abcdef1234"},
        }
    )
    formatted = rt_mod._format_distribution_line(sub_dist)
    assert formatted == ("mono-subpkg", "mono-subpkg @ git+https://github.com/org/mono.git@abcdef1234#subdirectory=packages/sub")

    # 4. RECORD fallback ignores non-Python files (LICENSE.txt, config.yaml, helper.dll)
    fake_dist = MagicMock()
    fake_dist.metadata = {"Name": "clean-wheel"}
    fake_dist.version = "2.0.0"

    def _rec_read(name: str):
        if name == "top_level.txt":
            return None
        if name == "RECORD":
            return (
                "LICENSE.txt,sha256=a,1\n"
                "README.md,sha256=b,2\n"
                "config.yaml,sha256=c,3\n"
                "helper.dll,sha256=d,4\n"
                "fast_ext.cp313-win_amd64.pyd,sha256=e,5\n"
                "real_pkg/__init__.py,sha256=f,6\n"
            )
        return None

    fake_dist.read_text.side_effect = _rec_read
    rt_mod._clear_caches()
    monkeypatch.setenv("QR_NO_CACHE", "1")
    with patch("qr.snapshot.runtime.md.distributions", return_value=[fake_dist]):
        mod_map, _ = rt_mod._get_module_to_package_maps(None)
    assert "real_pkg" in mod_map
    assert "fast_ext" in mod_map
    for bogus in ("LICENSE", "README", "config", "helper"):
        assert bogus not in mod_map
    rt_mod._clear_caches()


def test_b6_m2_bundle_cmd_injection_ads_zip_bomb_and_legacy_prefix(tmp_path: Path):
    from qr.bundle import _generate_bat_script, _generate_sh_script
    from qr.storage.local import is_safe_run_id

    # 1. Strict allowlist rejects shell/batch metacharacters, reserved device names, and trailing dot/space
    for bad in ("$(id)", "r1&calc", "CON", "NUL.txt", ".. ", "foo.", "a\nb", "a\"b"):
        assert not is_safe_run_id(bad), f"Should reject unsafe run_id: {bad!r}"
    assert is_safe_run_id("QR-261007-0132-7IJdTapI-v1")

    # 2. Batch script defends against cmd.exe metacharacters (&, |, %) via manifest JSON execution
    inj_mf = _make_manifest("QR-INJ-1", tmp_path)
    inj_mf.command = ["python", "train.py", "--tag", "a&whoami", "--fmt", "%PATH%"]
    bat = _generate_bat_script(inj_mf)
    assert "subprocess.call(cmd, cwd='code_snapshot')" in bat
    assert "a^&whoami" in bat
    assert "%%PATH%%" in bat
    sh = _generate_sh_script(inj_mf)
    assert "printf '  Target Run: %s\\n' QR-INJ-1" in sh

    # 3. Unpack blocks Windows NTFS ADS colon in nested filename
    dst_qr = tmp_path / "dst_qr"
    (dst_qr / "runs").mkdir(parents=True)
    ads_zip = tmp_path / "ads.zip"
    with zipfile.ZipFile(ads_zip, "w") as zf:
        zf.writestr("bundle_QR-SAFE-1/metadata/manifest.json", _make_manifest("QR-SAFE-1", tmp_path).to_json())
        zf.writestr("bundle_QR-SAFE-1/code_snapshot/train.py:hidden_stream", "evil")
    with pytest.raises(ValueError, match="ADS|Unsafe"):
        unpack_reproducibility_bundle(ads_zip, dst_qr)

    # 4. Legacy <prefix>/manifest.json unpacks sibling logs cleanly
    legacy_zip = tmp_path / "legacy.zip"
    with zipfile.ZipFile(legacy_zip, "w") as zf:
        zf.writestr("bundle_QR-LEG-1/manifest.json", _make_manifest("QR-LEG-1", tmp_path).to_json())
        zf.writestr("bundle_QR-LEG-1/stdout.log", "legacy stdout ok\n")
    imp_id = unpack_reproducibility_bundle(legacy_zip, dst_qr)
    assert imp_id == "QR-LEG-1"
    assert (dst_qr / "runs" / "QR-LEG-1" / "stdout.log").read_text(encoding="utf-8") == "legacy stdout ok\n"


def test_b7_m8_server_security_hardening_and_ast_duplicate_parity(tmp_path: Path):
    proj = tmp_path / "proj"
    proj.mkdir()
    init_project(proj)
    qr_dir = get_qr_dir(proj)

    # Create script with argparse default so AST merging matches CLI run fingerprint
    script = proj / "train_ast.py"
    script.write_text(
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('--epochs', type=int, default=10)\n",
        encoding="utf-8",
    )

    rid = "QR-AST-001"
    st = RunStorage(qr_dir, rid)
    st.init_run_dir()
    mf = _make_manifest(rid, proj, lock_rel="../../outside_secret.txt")
    mf.command = ["python", "train_ast.py"]
    mf.entrypoint = "train_ast.py"
    mf.inputs = RunInputs(parameters={"epochs": 10})
    mf.execution_fingerprint = compute_execution_fingerprint(
        ["python", "train_ast.py"], parameters={"epochs": 10}
    )
    st.save_manifest(mf)
    RunIndex(qr_dir / "index.sqlite").upsert_run(mf)

    # Secret file outside run_dir
    (tmp_path / "outside_secret.txt").write_text("TOP_SECRET_DATA", encoding="utf-8")

    server = create_server(host="127.0.0.1", port=0, project_root=proj, qr_dir=qr_dir)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. No wildcard Access-Control-Allow-Origin: *
        with urllib.request.urlopen(f"{base_url}/api/runs") as res:
            assert res.headers.get("Access-Control-Allow-Origin") != "*"

        # 2. Cross-origin POST blocked with 403
        evil_post = urllib.request.Request(
            f"{base_url}/api/runs/launch",
            data=json.dumps({"command": "python -c pass"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(evil_post)
        assert exc.value.code == 403

        # 2b. Implicit default-port localhost Origin (http://localhost -> port 80 != ephemeral port) blocked with 403
        default_port_post = urllib.request.Request(
            f"{base_url}/api/runs/launch",
            data=json.dumps({"command": "python -c pass"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "http://localhost"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(default_port_post)
        assert exc.value.code == 403

        # 3. DNS rebinding Host header & malformed IPv6 Host blocked with 403 (not 500)
        for bad_host in ("attacker.evil:8765", "[bad"):
            rebind_req = urllib.request.Request(f"{base_url}/api/runs", headers={"Host": bad_host})
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(rebind_req)
            assert exc.value.code == 403

        # 4. Out-of-project cwd blocked with 400
        bad_cwd = urllib.request.Request(
            f"{base_url}/api/runs/launch",
            data=json.dumps({"command": "python -c pass", "cwd": str(tmp_path.parent)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_cwd)
        assert exc.value.code == 400

        # 5. Malformed JSON returns 400 (not 500)
        bad_json = urllib.request.Request(
            f"{base_url}/api/runs/launch",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_json)
        assert exc.value.code == 400

        # 6. Arbitrary local file read via manifest.runtime.packages_lock blocked
        with urllib.request.urlopen(f"{base_url}/api/runs/{rid}/packages") as res:
            pkg_data = json.loads(res.read().decode("utf-8"))
            assert "TOP_SECRET_DATA" not in pkg_data["packages"]

        # 7. Git option injection via fork branch_name="--force" blocked with 400
        bad_fork = urllib.request.Request(
            f"{base_url}/api/runs/{rid}/fork",
            data=json.dumps({"branch_name": "--force"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_fork)
        assert exc.value.code == 400

        # 8. Trailing space/dot NTFS bypass rejected with 400
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(urllib.request.Request(f"{base_url}/api/runs/..%20", method="DELETE"))
        assert exc.value.code == 400

        # 9. /api/runs/check-duplicate merges AST defaults and detects exact 'identical' match
        with urllib.request.urlopen(f"{base_url}/api/runs/check-duplicate?cmd=python%20train_ast.py") as res:
            dup_res = json.loads(res.read().decode("utf-8"))
            assert dup_res["is_duplicate"] is True
            assert dup_res["match_type"] == "identical"
            assert dup_res["run_id"] == rid
    finally:
        server.shutdown()
        server.server_close()

    # 10. Modal 1 XSS escapes (including code_modified branch) & Launch Studio out-of-order guard
    html_path = Path(__file__).resolve().parents[2] / "src" / "qr" / "ui" / "static" / "index.html"
    content = html_path.read_text(encoding="utf-8")
    assert "const safeRunId = escapeHtml(String(data.run_id || ''))" in content
    assert "previously executed in <strong style=\"color:var(--text-main);\">${escapeHtml(String(data.run_id || ''))}</strong>" in content
    assert "studioDupCheckSeq" in content


def test_b8_sdk_serializes_step_epoch_metadata_preview_and_eval(tmp_path: Path, monkeypatch):
    _reset_sdk_state()
    monkeypatch.chdir(tmp_path)
    init_project(tmp_path)

    run_id = qr.activate(cwd=tmp_path, finalize=False)
    qr.log_metric({"loss": _DummyTensorScalar(0.15)}, step=_DummyTensorScalar(7), epoch=_DummyTensorScalar(2))
    qr.log_artifact(str(tmp_path / "ckpt.pt"), kind="model", metadata={"dir": tmp_path, "acc": _DummyTensorScalar(0.91)})
    qr.log_dataset("ds", str(tmp_path), fingerprint="abc123", preview={"root": tmp_path, "n": _DummyTensorScalar(42)})
    qr.log_confusion_matrix([[5, 1], [0, 4]], labels=["A", "B"], step=_DummyTensorScalar(7), epoch=_DummyTensorScalar(2))
    qr.finish()

    run_dir = get_qr_dir(tmp_path) / "runs" / run_id
    m_row = json.loads((run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert m_row["step"] == 7 and m_row["epoch"] == 2 and m_row["loss"] == pytest.approx(0.15)

    art = json.loads((run_dir / "artifacts.json").read_text(encoding="utf-8"))
    assert len(art) == 1 and art[0]["metadata"]["dir"] == str(tmp_path)

    ds = json.loads((run_dir / "inputs_datasets.json").read_text(encoding="utf-8"))
    assert len(ds) == 1 and ds[0]["preview"]["root"] == str(tmp_path) and ds[0]["preview"]["n"] == 42

    cm = json.loads((run_dir / "eval" / "confusion_matrix.json").read_text(encoding="utf-8"))
    assert cm["step"] == 7 and cm["epoch"] == 2
    _reset_sdk_state()


def test_m1_git_gitignore_monorepo_subdir_and_parallel_lockfree(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    repo = tmp_path / "monorepo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)

    (repo / ".gitignore").write_text("__pycache__/\n*.secret\n", encoding="utf-8")
    (repo / "README.md").write_text("mono\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)

    # Initialize .qr/ INSIDE the monorepo subdirectory so subproj/.qr/project.json exists
    subproj = repo / "subproj"
    subproj.mkdir()
    init_project(subproj)
    # Also verify clean subproj with only subproj/.qr/ is NOT falsely marked dirty
    rd_clean = subproj / ".qr" / "runs" / "r_clean"
    rd_clean.mkdir(parents=True, exist_ok=True)
    snap_clean = capture_git_snapshot(subproj, rd_clean)
    assert snap_clean is not None and snap_clean.dirty is False

    # New untracked subdir containing both legitimate code and .gitignore'd files
    pkg_dir = subproj / "new_pkg"
    (pkg_dir / "__pycache__").mkdir(parents=True)
    (pkg_dir / "model.py").write_text("class Net: pass\n", encoding="utf-8")
    (pkg_dir / "__pycache__" / "model.cpython-313.pyc").write_bytes(b"bytecode")
    (pkg_dir / "api.secret").write_text("sk-secret\n", encoding="utf-8")

    # Run from monorepo subdirectory AND concurrently across 4 threads (lock-free GIT_INDEX_FILE)
    def _run_one(idx: int):
        rd = subproj / ".qr" / "runs" / f"r_{idx}"
        rd.mkdir(parents=True, exist_ok=True)
        snap = capture_git_snapshot(subproj, rd)
        return snap, (rd / "git.diff").read_text(encoding="utf-8") if (snap and snap.diff_file) else ""

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, range(4)))

    diffs = []
    for snap, diff_txt in results:
        assert snap is not None and snap.dirty is True
        assert "subproj/new_pkg/model.py" in diff_txt
        assert "class Net: pass" in diff_txt
        assert "api.secret" not in diff_txt
        assert "model.cpython-313.pyc" not in diff_txt
        assert "subproj/.qr" not in diff_txt
        assert not any(".qr" in f.split("/") for f in snap.modified_files)
        diffs.append(diff_txt)
    assert len(set(diffs)) == 1


def test_m9_m11_hardware_cache_spy_and_dataset_hash_threshold(tmp_path: Path, monkeypatch):
    from qr.sdk import calculate_path_fingerprint

    monkeypatch.setenv("QR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("QR_NO_CACHE", raising=False)
    hw_mod._clear_caches()

    # Spy on _collect_hardware_snapshot_uncached to verify real mem + disk cache hits & QR_NO_CACHE bypass
    with patch(
        "qr.snapshot.hardware._collect_hardware_snapshot_uncached",
        wraps=hw_mod._collect_hardware_snapshot_uncached,
    ) as spy_hw:
        hw_mod.capture_hardware_snapshot()
        assert spy_hw.call_count == 1
        # Hit in-memory cache
        hw_mod.capture_hardware_snapshot()
        assert spy_hw.call_count == 1
        # Clear mem cache -> hit disk cache (hardware.json)
        hw_mod._clear_caches()
        hw_mod.capture_hardware_snapshot()
        assert spy_hw.call_count == 1
        # QR_NO_CACHE=1 -> must bypass both caches
        monkeypatch.setenv("QR_NO_CACHE", "1")
        hw_mod.capture_hardware_snapshot()
        assert spy_hw.call_count == 2

    monkeypatch.delenv("QR_NO_CACHE", raising=False)

    # Dataset hash cache threshold: < 1 MB uncached & no stray .qr/ created; >= 1 MB cached
    work = tmp_path / "isolated_dir"
    work.mkdir()
    monkeypatch.chdir(work)
    small_f = work / "small.bin"
    small_f.write_bytes(b"x" * 1024)
    d1 = calculate_path_fingerprint(small_f)
    assert d1 and d1.startswith("sha256:")
    assert not (work / ".qr").exists()
    assert not (tmp_path / "cache" / "hash_cache.json").exists()

    big_f = work / "big.bin"
    big_f.write_bytes(b"y" * (1024 * 1024 + 16))
    d_big1 = calculate_path_fingerprint(big_f)
    assert (tmp_path / "cache" / "hash_cache.json").is_file()
    assert not (work / ".qr").exists()
    d_big2 = calculate_path_fingerprint(big_f)
    assert d_big1 == d_big2

