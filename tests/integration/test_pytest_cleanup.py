"""Check cleanup from outside the pytest process, including Windows SQLite locks."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("fail", [False, True])
def test_session_removes_only_its_own_files(tmp_path, fail):
    suite = tmp_path / "suite"
    suite.mkdir()
    temp = tmp_path / "scratch"
    temp.mkdir()
    sentinel = temp / "other-session"
    sentinel.write_text("keep", encoding="utf-8")
    tests = Path(__file__).resolve().parents[1]
    shutil.copyfile(tests / "conftest.py", suite / "conftest.py")
    probe = suite / "test_probe.py"
    probe.write_text(
        """import os
import tempfile
from pathlib import Path
from llm_platform.database import engine

def test_probe(tmp_path):
    root = Path(tempfile.gettempdir())
    assert Path(engine.url.database).is_relative_to(root)
    assert (root / "test.db").is_file()
    assert tmp_path.is_relative_to(root)
    assert Path(os.environ["TMP"]) == root
    workspace = Path(tempfile.mkdtemp(prefix="binding-project-"))
    (workspace / "result.txt").write_text("temporary")
    assert not int(os.environ["PROBE_FAIL"]), "expected probe failure"
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update({key: str(temp) for key in ("TMP", "TEMP", "TMPDIR")})
    env["PROBE_FAIL"] = str(int(fail))
    env["PYTHONPATH"] = os.pathsep.join(
        str(tests.parent / p) for p in ("apps/api", "apps/worker", "packages")
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "--confcutdir",
            str(suite),
            str(probe),
        ],
        cwd=tests.parent,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=90,
    )
    assert run.returncode == int(fail), run.stdout + run.stderr
    if fail:
        assert "expected probe failure" in run.stdout
    assert list(temp.iterdir()) == [sentinel]
    assert sentinel.read_text(encoding="utf-8") == "keep"
