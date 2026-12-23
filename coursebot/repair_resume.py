"""Rebuild and relaunch CourseBot after an auto-repair reports success."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .repair_dispatch import repair_outcome, source_directory


AUTO_CONTINUE_FLAG = "--continue-after-repair"
WATCHABLE_REPAIR_STATES = frozenset({
    "queued", "queued_resume_unconfirmed", "delivery_unknown", "dsh_started", "codex_started",
})
_LABEL = re.compile(r"[A-Za-z0-9.-]+\Z")
_DEFAULT_WAIT = 2 * 60 * 60


class AutoContinueError(RuntimeError):
    """Raised when a repaired build cannot be prepared or started."""


@dataclass(frozen=True)
class AutoContinueBuild:
    label: str
    workspace: Path
    app_dir: Path
    exe: Path
    log_path: Path | None = None


def wait_for_repair_result(receipt: Path, attempt: str, *, stop_event: threading.Event,
                           timeout: float = _DEFAULT_WAIT, interval: float = 1.0) -> str | None:
    """Poll the result file for this exact attempt until it closes or the stop event fires."""
    deadline = time.monotonic() + max(0.0, timeout)
    while not stop_event.is_set():
        outcome = repair_outcome(receipt, attempt)
        if outcome is not None:
            return outcome
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        stop_event.wait(min(max(0.01, interval), remaining))
    return None


def find_python(workspace: Path) -> str:
    """Locate the interpreter used to run tests and PyInstaller for this checkout."""
    candidates: list[str] = []
    if not getattr(sys, "frozen", False):
        candidates.append(sys.executable)
    for relative in (Path(".venv") / "Scripts" / "python.exe",
                     Path("venv") / "Scripts" / "python.exe",
                     Path(".venv") / "bin" / "python",
                     Path("venv") / "bin" / "python"):
        candidates.append(str(workspace / relative))
    for name in ("python", "python3"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for pattern in (r"C:\Python3*\python.exe",
                    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python", "Python3*", "python.exe")):
        candidates.extend(sorted(glob.glob(pattern), reverse=True))
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return str(path)
    raise AutoContinueError("自动重新打包需要本机 Python；未在 PATH 或源码目录的虚拟环境中找到 python。")


def _unique_label(workspace: Path, now: datetime | None = None) -> str:
    stamp = (now or datetime.now()).strftime("auto-%Y%m%d-%H%M%S")
    root = workspace / "release" / "auto"
    for index in range(100):
        label = stamp if index == 0 else f"{stamp}-{index}"
        if not (root / label).exists():
            return label
    raise AutoContinueError("无法创建新的自动打包目录：目录名已用尽。")


def run_regression_tests(workspace: Path, python: str, *, timeout: float = 900.0) -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    command = [python, "-m", "unittest", "discover", "-s", "tests", "-q"]
    try:
        completed = subprocess.run(
            command, cwd=workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise AutoContinueError("全量回归测试超时，未自动重启。") from exc
    except OSError as exc:
        raise AutoContinueError(f"无法运行全量回归测试：{exc}") from exc
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout or "").splitlines()[-20:])
        raise AutoContinueError("修复后的源码未通过全量回归测试，未自动重启。" + (f"\n{tail}" if tail else ""))


def build_auto(workspace: Path, python: str, *, label: str | None = None, timeout: float = 1800.0,
               log: Callable[[str], None] | None = None) -> AutoContinueBuild:
    workspace = workspace.resolve()
    for relative in ("main.py", "CourseBot.spec", "build_auto.ps1", "coursebot/automation.py"):
        if not (workspace / relative).is_file():
            raise AutoContinueError(f"源码目录缺少 {relative}，无法自动重新打包。")
    label = label or _unique_label(workspace)
    if not isinstance(label, str) or not _LABEL.fullmatch(label):
        raise AutoContinueError("自动打包标签不合法。")
    app_dir = workspace / "release" / "auto" / label
    if app_dir.exists():
        raise AutoContinueError(f"自动打包目录已存在：{app_dir}")
    shell = shutil.which("powershell.exe") or shutil.which("pwsh.exe")
    if not shell:
        raise AutoContinueError("未找到 PowerShell，无法自动重新打包。")
    script = workspace / "build_auto.ps1"
    if log is not None:
        log("正在自动重新打包修复后的版本……")
    try:
        completed = subprocess.run(
            [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
             "-Label", label, "-Python", python],
            cwd=workspace, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise AutoContinueError("自动重新打包超时，未自动重启。") from exc
    except OSError as exc:
        raise AutoContinueError(f"无法启动自动打包：{exc}") from exc
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout or "").splitlines()[-30:])
        raise AutoContinueError("自动重新打包失败，未自动重启。" + (f"\n{tail}" if tail else ""))
    exe = app_dir / "CourseBot.exe"
    if not exe.is_file():
        raise AutoContinueError(f"自动打包完成后未找到程序：{exe}")
    return AutoContinueBuild(label, workspace, app_dir, exe,
                             workspace / "release" / "auto" / f"{label}-build.log")


def prepare_auto_continue(settings, *, python: str | None = None,
                          log: Callable[[str], None] | None = None) -> AutoContinueBuild:
    workspace = source_directory(settings.repair_workspace)
    if workspace is None:
        raise AutoContinueError("未找到 CourseBot 源码目录，无法自动重新打包。")
    workspace = workspace.resolve()
    python = python or find_python(workspace)
    if log is not None:
        log("正在重新运行全量回归测试……")
    run_regression_tests(workspace, python)
    if log is not None:
        log("回归测试通过。")
    build = build_auto(workspace, python, log=log)
    if log is not None:
        log(f"重新打包完成：{build.app_dir}")
    return build


def launch_repaired_app(build: AutoContinueBuild, config_path: Path) -> subprocess.Popen:
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise AutoContinueError("未找到当前配置，无法自动重启。")
    if not build.exe.is_file():
        raise AutoContinueError(f"修复后的程序不存在：{build.exe}")
    shutil.copy2(config_path, build.app_dir / "config.json")
    try:
        process = subprocess.Popen(
            [str(build.exe), AUTO_CONTINUE_FLAG], cwd=build.app_dir, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    except OSError as exc:
        raise AutoContinueError(f"无法启动修复后的程序：{exc}") from exc
    time.sleep(0.8)
    code = process.poll()
    if code is not None:
        raise AutoContinueError(f"修复后的程序启动后立即退出（退出码 {code}）。")
    return process
