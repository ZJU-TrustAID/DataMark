"""Exercise source updates against local Git repositories."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


CHAPTER = Path(__file__).resolve().parents[2]
SCRIPT = Path("scripts/one_click_update.py")
VERSION = Path("toolkit/datamark/version.py")
pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"),
                                reason="The source updater runs on Linux with Git")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *map(str, args)], check=True,
                          capture_output=True, text=True).stdout.strip()


def invoke(root, remote=None):
    env = dict(os.environ, PYTHONPATH=str(root.parent), TRUSTLLM_UPDATE_BRANCH="main", TRUSTLLM_UPDATE_REPORT_URL="")
    if remote is None:
        env.pop("TRUSTLLM_UPDATE_REMOTE", None)
    else:
        env["TRUSTLLM_UPDATE_REMOTE"] = str(remote)
    run = subprocess.run([sys.executable, str(root / SCRIPT)], env=env, text=True,
                         capture_output=True, timeout=20)
    result = json.loads(run.stdout)
    assert (run.returncode == 0) == result["ok"]
    return result


def test_chapter_update_fast_forwards_only_its_checkout(tmp_path):
    (tmp_path / "pip.py").write_text("pass")
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "--initial-branch=main", origin)
    publisher = tmp_path / "publisher"
    git(tmp_path, "init", "--initial-branch=main", publisher)
    git(publisher, "remote", "add", "origin", origin)
    (publisher / SCRIPT).parent.mkdir()
    shutil.copyfile(CHAPTER / SCRIPT, publisher / SCRIPT)
    version = publisher / VERSION
    version.parent.mkdir(parents=True)
    version.write_text('__version__ = "1.0.0"')
    git(publisher, "config", "user.name", "DataMark test")
    git(publisher, "config", "user.email", "test@example.org")
    git(publisher, "add", ".")
    git(publisher, "commit", "-m", "initial")
    git(publisher, "push", "origin", "main")

    installed = tmp_path / "installed"
    git(tmp_path, "clone", origin, installed)
    assert invoke(installed)["error"] == "WRONG_REMOTE"
    nested = installed / "chapters" / "datamark"
    (nested / SCRIPT).parent.mkdir(parents=True)
    shutil.copyfile(CHAPTER / SCRIPT, nested / SCRIPT)
    assert invoke(nested, origin)["error"] == "NOT_A_GIT_CHECKOUT"

    version.write_text('__version__ = "1.0.1"')
    git(publisher, "commit", "-am", "increment version")
    git(publisher, "push", "origin", "main")
    installed_version = installed / VERSION
    installed_version.write_text("local = True")
    assert invoke(installed, origin)["error"] == "WORKTREE_DIRTY"
    assert installed_version.read_text() == "local = True"
    installed_version.write_text('__version__ = "1.0.0"')

    result = invoke(installed, origin)
    assert result["updated"] and result["versions"] == {"datamark": "1.0.1"}
    assert result["changed"] == [{"component": "datamark", "from_version": "1.0.0", "to_version": "1.0.1"}]
    assert git(installed, "rev-parse", "HEAD") == git(publisher, "rev-parse", "HEAD")
    assert not invoke(installed, origin)["updated"]
