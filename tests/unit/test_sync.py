"""Unit tests for qr sync command and synchronization engine."""

import shutil
from pathlib import Path
from click.testing import CliRunner
from qr.cli import main
from qr.manifest import HardwareSnapshot, RunManifest, RuntimeSnapshot, Timestamps
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage


def _create_sample_manifest(run_id: str, qr_dir: Path, tag: str = "baseline") -> RunManifest:
    storage = RunStorage(qr_dir, run_id)
    storage.init_run_dir()
    manifest = RunManifest(
        run_id=run_id,
        command=["python", "train.py", "--lr", "0.01"],
        cwd=str(qr_dir.parent),
        tags=[tag],
        timestamps=Timestamps(),
        runtime=RuntimeSnapshot(
            os="TestOS",
            python_version="3.13.0",
            python_executable="python",
        ),
        hardware=HardwareSnapshot(),
        status="completed",
        exit_code=0,
        duration_seconds=12.5,
    )
    storage.save_manifest(manifest)
    return manifest


def test_sync_indexes_unindexed_runs_from_disk():
    runner = CliRunner()
    with runner.isolated_filesystem():
        runner.invoke(main, ["init"])
        qr_dir = Path.cwd() / ".qr"
        db_path = qr_dir / "index.sqlite"
        index = RunIndex(db_path)

        # 1. Initially DB is empty
        assert len(index.list_runs()) == 0

        # 2. Simulate pasting a run from Machine B directly into .qr/runs/
        pasted_run_id = "QR-MACHINE-B-1"
        _create_sample_manifest(pasted_run_id, qr_dir)

        # Confirm DB still has 0 rows before sync
        with index._get_connection() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM runs")
            assert cur.fetchone()[0] == 0

        # 3. Run qr sync
        res = runner.invoke(main, ["sync"])
        assert res.exit_code == 0
        assert "Sync complete" in res.output
        assert "+1" in res.output

        # 4. Verify run is now in SQLite
        runs_in_db = index.list_runs()
        assert len(runs_in_db) == 1
        assert runs_in_db[0]["run_id"] == pasted_run_id

        # 5. Running sync again should show 0 new runs
        res2 = runner.invoke(main, ["sync"])
        assert res2.exit_code == 0
        assert "All runs are already synchronized" in res2.output


def test_sync_pruning_deleted_runs():
    runner = CliRunner()
    with runner.isolated_filesystem():
        runner.invoke(main, ["init"])
        qr_dir = Path.cwd() / ".qr"
        db_path = qr_dir / "index.sqlite"
        index = RunIndex(db_path)

        # Create and sync 2 runs
        run1 = "QR-RUN-1"
        run2 = "QR-RUN-2"
        _create_sample_manifest(run1, qr_dir)
        _create_sample_manifest(run2, qr_dir)
        runner.invoke(main, ["sync"])
        assert len(index.list_runs()) == 2

        # Manually delete RUN-2 folder from disk
        shutil.rmtree(qr_dir / "runs" / run2)

        # Run sync without prune: RUN-2 stays in DB
        res_no_prune = runner.invoke(main, ["sync", "--no-prune"])
        assert res_no_prune.exit_code == 0
        assert len(index.list_runs()) == 2

        # Run sync with default prune: RUN-2 is pruned
        res_prune = runner.invoke(main, ["sync"])
        assert res_prune.exit_code == 0
        assert "-1" in res_prune.output
        remaining = index.list_runs()
        assert len(remaining) == 1
        assert remaining[0]["run_id"] == run1


def test_sync_from_external_directory():
    runner = CliRunner()
    with runner.isolated_filesystem():
        runner.invoke(main, ["init"])
        qr_dir = Path.cwd() / ".qr"

        # Create external folder simulating a USB drive or backup: external/runs/QR-EXTERNAL-99
        ext_dir = Path.cwd() / "usb_backup" / "runs"
        ext_run_id = "QR-EXTERNAL-99"
        storage = RunStorage(ext_dir.parent, ext_run_id)
        storage.init_run_dir()
        manifest = RunManifest(
            run_id=ext_run_id,
            command=["python", "eval.py"],
            cwd=str(ext_dir.parent),
            timestamps=Timestamps(),
            runtime=RuntimeSnapshot(
                os="Linux",
                python_version="3.11.0",
                python_executable="python",
            ),
            hardware=HardwareSnapshot(),
            status="completed",
        )
        storage.save_manifest(manifest)

        # Run qr sync --from
        res = runner.invoke(main, ["sync", "--from", str(ext_dir.parent)])
        assert res.exit_code == 0
        assert "Imported 1 run(s)" in res.output or "Imported (--from)" in res.output

        # Verify folder was copied into local .qr/runs/
        assert (qr_dir / "runs" / ext_run_id / "manifest.json").is_file()

        # Verify indexed into local SQLite
        index = RunIndex(qr_dir / "index.sqlite")
        indexed_runs = index.list_runs()
        assert any(r["run_id"] == ext_run_id for r in indexed_runs)


def test_auto_sync_on_list():
    runner = CliRunner()
    with runner.isolated_filesystem():
        runner.invoke(main, ["init"])
        qr_dir = Path.cwd() / ".qr"

        # Paste run directly into .qr/runs/ without running sync
        auto_run_id = "QR-PASTED-AUTO"
        _create_sample_manifest(auto_run_id, qr_dir)

        # Directly run qr list
        res = runner.invoke(main, ["list"])
        assert res.exit_code == 0
        assert auto_run_id in res.output

        # Verify it got auto-indexed in SQLite
        index = RunIndex(qr_dir / "index.sqlite")
        assert any(r["run_id"] == auto_run_id for r in index.list_runs())


def test_sync_rebuilds_wiped_sqlite():
    runner = CliRunner()
    with runner.isolated_filesystem():
        runner.invoke(main, ["init"])
        qr_dir = Path.cwd() / ".qr"

        # Create 2 runs
        _create_sample_manifest("QR-A1", qr_dir)
        _create_sample_manifest("QR-A2", qr_dir)
        runner.invoke(main, ["sync"])

        # Wipe SQLite database file completely
        import gc
        gc.collect()
        sqlite_file = qr_dir / "index.sqlite"
        if sqlite_file.exists():
            sqlite_file.unlink()

        # Run sync to rebuild from manifests
        res = runner.invoke(main, ["sync"])
        assert res.exit_code == 0
        assert "Sync complete: 2 run(s)" in res.output

        index = RunIndex(sqlite_file)
        assert len(index.list_runs()) == 2
