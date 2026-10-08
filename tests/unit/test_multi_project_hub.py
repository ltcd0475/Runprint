"""
Tests for Phase 2: Multi-Project Workspace Hub
=============================================
Verifies multi-project automatic discovery, WorkspaceManager run routing,
aggregated and filtered API endpoints, and zero parent directory pollution.
"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from qr.manifest import HardwareSnapshot, RunManifest, RuntimeSnapshot, Timestamps
from qr.project import (
    WorkspaceManager,
    find_project_root,
    find_workspace_child_projects,
    find_workspace_projects,
    get_qr_dir,
    init_project,
)
from qr.storage.index import RunIndex
from qr.storage.local import RunStorage
from qr.ui.server import create_server


class TestMultiProjectWorkspaceHub(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.workspace_root = Path(self.temp_dir)

        # Create two child projects
        self.proj_a = self.workspace_root / "project_alpha"
        self.proj_a.mkdir(parents=True)
        init_project(self.proj_a, project_name="Project Alpha")

        self.proj_b = self.workspace_root / "project_beta"
        self.proj_b.mkdir(parents=True)
        init_project(self.proj_b, project_name="Project Beta")

        # Create dummy ignored directory (e.g. node_modules, venv, .git)
        (self.workspace_root / ".git").mkdir()
        (self.workspace_root / "node_modules").mkdir()

        # Add runs to project_alpha
        self.qr_a = get_qr_dir(self.proj_a)
        self.index_a = RunIndex(self.qr_a / "index.sqlite")
        self._create_dummy_run(self.qr_a, self.index_a, "QR-ALPHA-001", "python train_a.py", ["alpha", "baseline"])
        self._create_dummy_run(self.qr_a, self.index_a, "QR-ALPHA-002", "python train_a.py --lr 0.01", ["alpha"])

        # Add runs to project_beta
        self.qr_b = get_qr_dir(self.proj_b)
        self.index_b = RunIndex(self.qr_b / "index.sqlite")
        self._create_dummy_run(self.qr_b, self.index_b, "QR-BETA-001", "python train_b.py", ["beta", "exp1"])

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_dummy_run(self, qr_dir: Path, index: RunIndex, run_id: str, cmd: str, tags: list):
        storage = RunStorage(qr_dir, run_id)
        storage.init_run_dir()
        manifest = RunManifest(
            run_id=run_id,
            command=cmd.split(),
            cwd=str(qr_dir.parent),
            tags=tags,
            timestamps=Timestamps(started_at="2026-10-06T12:00:00Z", finished_at="2026-10-06T12:05:00Z"),
            status="completed",
            exit_code=0,
            duration_seconds=300.0,
            restorability_score=95,
            restorability_status="platinum",
            runtime=RuntimeSnapshot(os="TestOS", python_version="3.13.0", python_executable="python"),
            hardware=HardwareSnapshot(cpu="Test CPU", cpu_count=8, ram_gb=16.0),
        )
        storage.save_manifest(manifest)
        index.upsert_run(manifest)

    def test_find_workspace_projects_discovers_child_projects(self):
        projects = find_workspace_projects(self.workspace_root, max_depth=2)
        self.assertEqual(len(projects), 2)
        names = [p["name"] for p in projects]
        self.assertIn("Project Alpha", names)
        self.assertIn("Project Beta", names)

        # Parent directory must NOT have .qr
        self.assertFalse((self.workspace_root / ".qr").exists())

    def test_workspace_discovery_with_empty_parent_qr(self):
        # Simulate user having an accidental empty .qr folder in the parent workspace dir
        parent_qr = self.workspace_root / ".qr"
        parent_qr.mkdir(parents=True, exist_ok=True)
        (parent_qr / "project.json").write_text(json.dumps({"project_name": "RootContainer"}), encoding="utf-8")
        (parent_qr / "runs").mkdir(parents=True, exist_ok=True)

        # Child projects must be detected
        children = find_workspace_child_projects(self.workspace_root, max_depth=2)
        self.assertEqual(len(children), 2)

        # find_workspace_projects must omit the 0-run parent and keep only active subprojects
        projects = find_workspace_projects(self.workspace_root, max_depth=2)
        self.assertEqual(len(projects), 2)
        names = [p["name"] for p in projects]
        self.assertNotIn("RootContainer", names)
        self.assertIn("Project Alpha", names)
        self.assertIn("Project Beta", names)

    def test_workspace_manager_routing(self):
        wm = WorkspaceManager(self.workspace_root)
        self.assertEqual(len(wm.projects), 2)

        # Project lookup
        p_alpha = wm.get_project("Project Alpha")
        self.assertIsNotNone(p_alpha)
        self.assertEqual(p_alpha["name"], "Project Alpha")

        # Run routing: find which project owns QR-ALPHA-001
        owner_a = wm.find_project_for_run("QR-ALPHA-001")
        self.assertIsNotNone(owner_a)
        self.assertEqual(owner_a["name"], "Project Alpha")

        # Run routing: find which project owns QR-BETA-001
        owner_b = wm.find_project_for_run("QR-BETA-001")
        self.assertIsNotNone(owner_b)
        self.assertEqual(owner_b["name"], "Project Beta")

        # Non-existent run
        self.assertIsNone(wm.find_project_for_run("QR-NONEXISTENT"))

    def test_workspace_api_endpoints(self):
        import threading
        import time
        import urllib.request

        wm = WorkspaceManager(self.workspace_root)
        server = create_server(
            host="127.0.0.1",
            port=0,
            project_root=self.workspace_root,
            workspace_manager=wm,
            is_workspace=True,
        )
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        time.sleep(0.2)

        try:
            # 1. Test /api/workspace
            req = urllib.request.Request(f"{base_url}/api/workspace")
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["is_workspace"])
                self.assertEqual(len(data["projects"]), 2)

            # 2. Test /api/runs (aggregated across all projects)
            req = urllib.request.Request(f"{base_url}/api/runs")
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                runs = data["runs"]
                self.assertEqual(len(runs), 3)
                run_ids = [r["run_id"] for r in runs]
                self.assertIn("QR-ALPHA-001", run_ids)
                self.assertIn("QR-ALPHA-002", run_ids)
                self.assertIn("QR-BETA-001", run_ids)

                # Check project metadata enrichment
                alpha_run = next(r for r in runs if r["run_id"] == "QR-ALPHA-001")
                self.assertEqual(alpha_run["project_name"], "Project Alpha")
                self.assertIn("project_id", alpha_run)

            # 3. Test /api/runs filtered by specific project
            req = urllib.request.Request(f"{base_url}/api/runs?project=Project%20Beta")
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                runs = data["runs"]
                self.assertEqual(len(runs), 1)
                self.assertEqual(runs[0]["run_id"], "QR-BETA-001")

            # 4. Test /api/runs/<run_id> routing automatically without project param
            req = urllib.request.Request(f"{base_url}/api/runs/QR-ALPHA-001")
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["manifest"]["run_id"], "QR-ALPHA-001")
                self.assertEqual(data["project"]["name"], "Project Alpha")

            # 5. Test parent directory is still completely clean (no .qr)
            self.assertFalse((self.workspace_root / ".qr").exists())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
