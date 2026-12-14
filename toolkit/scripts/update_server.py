"""Local source-update helpers shared by DataMark's two HTTP servers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
UPDATE_SCRIPT = REPO_ROOT / "scripts" / "one_click_update.py"

try:
    VERSION = json.loads((REPO_ROOT / "versions.json").read_text(encoding="utf-8"))["datamark"]
except (OSError, ValueError, KeyError):
    VERSION = ""


def loopback_origin_ok(origin: str) -> bool:
    if not origin:
        return True
    parsed = urlsplit(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost")


def run_update(install_id: str) -> dict:
    if not UPDATE_SCRIPT.is_file():
        return {"ok": False, "error": "UPDATER_MISSING", "message": "缺少 scripts/one_click_update.py"}
    try:
        proc = subprocess.run(
            [sys.executable, str(UPDATE_SCRIPT), "--component", "datamark", "--install-id", install_id],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=2100,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "UPDATE_TIMEOUT", "message": "一键更新超时，请检查网络后重试"}
    except OSError as exc:
        return {"ok": False, "error": "UPDATER_FAILED", "message": str(exc)}
    try:
        result = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": "UPDATER_OUTPUT", "message": (proc.stderr or proc.stdout or "更新脚本没有返回结果").strip()[-400:]}
    return result if isinstance(result, dict) else {"ok": False, "error": "UPDATER_OUTPUT", "message": "更新脚本返回格式错误"}


def error_status(result: dict) -> int:
    return 409 if result.get("error") in {
        "WORKTREE_DIRTY", "UPDATE_IN_PROGRESS", "WRONG_BRANCH", "WRONG_REMOTE",
        "NOT_A_GIT_CHECKOUT", "NOT_FAST_FORWARD",
    } else 500


def schedule_restart() -> None:
    if os.environ.get("TRUSTLLM_UPDATE_NO_RESTART"):
        return

    def restart() -> None:
        time.sleep(1)
        args = getattr(sys, "orig_argv", [sys.executable, *sys.argv])
        os.execv(sys.executable, [sys.executable, *args[1:]])

    threading.Thread(target=restart, daemon=True).start()
