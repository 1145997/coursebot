import json
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from coursebot.config import Settings
from coursebot.repair_dispatch import repair_outcome
from coursebot.repair_resume import (
    AUTO_CONTINUE_FLAG,
    AutoContinueBuild,
    AutoContinueError,
    build_auto,
    find_python,
    launch_repaired_app,
    prepare_auto_continue,
    run_regression_tests,
    wait_for_repair_result,
)


class RepairResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.workspace = self.directory / "workspace"
        (self.workspace / "coursebot").mkdir(parents=True)
        (self.workspace / "coursebot" / "automation.py").write_text("", encoding="utf-8")
        (self.workspace / "main.py").write_text("", encoding="utf-8")
        (self.workspace / "CourseBot.spec").write_text("", encoding="utf-8")
        (self.workspace / "build_auto.ps1").write_text("", encoding="utf-8")
        self.receipt = self.directory / ("a" * 64 + ".json")
        self.attempt = "b" * 32

    def _result(self, attempt, outcome):
        self.receipt.with_suffix(".result.json").write_text(
            json.dumps({"attempt": attempt, "outcome": outcome}), encoding="utf-8"
        )

    def test_repair_outcome_requires_matching_attempt_and_known_outcome(self):
        self._result(self.attempt, "fixed")
        self.assertEqual(repair_outcome(self.receipt, self.attempt), "fixed")
        self.assertIsNone(repair_outcome(self.receipt, "c" * 32))
        self.assertIsNone(repair_outcome(self.receipt, "not-an-attempt"))
        self._result(self.attempt, "unknown")
        self.assertIsNone(repair_outcome(self.receipt, self.attempt))

    def test_wait_for_repair_result_returns_result_and_times_out(self):
        stop = threading.Event()
        self._result(self.attempt, "fixed")
        self.assertEqual(
            wait_for_repair_result(self.receipt, self.attempt, stop_event=stop, timeout=0.1, interval=0.01),
            "fixed",
        )
        self._result("c" * 32, "fixed")
        self.assertIsNone(
            wait_for_repair_result(self.receipt, self.attempt, stop_event=stop, timeout=0.03, interval=0.005)
        )
        stop.set()
        self._result(self.attempt, "fixed")
        self.assertIsNone(
            wait_for_repair_result(self.receipt, self.attempt, stop_event=stop, timeout=0.1, interval=0.01)
        )

    def test_find_python_prefers_virtual_environment_when_frozen(self):
        venv_python = self.workspace / ".venv" / "Scripts" / "python.exe"
        venv_python.parent.mkdir(parents=True)
        venv_python.write_bytes(b"")
        with (patch.object(sys, "frozen", True, create=True),
              patch("coursebot.repair_resume.shutil.which", return_value=None),
              patch("coursebot.repair_resume.glob.glob", return_value=[])):
            self.assertEqual(find_python(self.workspace), str(venv_python))
        self.assertEqual(find_python(self.workspace), sys.executable)

    def test_find_python_reports_when_no_interpreter_is_available(self):
        with (patch.object(sys, "frozen", True, create=True),
              patch("coursebot.repair_resume.shutil.which", return_value=None),
              patch("coursebot.repair_resume.glob.glob", return_value=[]),
              self.assertRaises(AutoContinueError) as caught):
            find_python(self.directory)
        self.assertIn("需要本机 Python", str(caught.exception))

    def test_run_regression_tests_runs_the_full_suite(self):
        reply = subprocess.CompletedProcess([], 0, "Ran 3 tests in 0.1s\n\nOK\n", "")
        with patch("coursebot.repair_resume.subprocess.run", return_value=reply) as run:
            run_regression_tests(self.workspace, "python.exe")
        command = run.call_args.args[0]
        self.assertEqual(command, ["python.exe", "-m", "unittest", "discover", "-s", "tests", "-q"])
        self.assertEqual(run.call_args.kwargs["cwd"], self.workspace)
        self.assertEqual(run.call_args.kwargs["stderr"], subprocess.STDOUT)

    def test_run_regression_tests_reports_failure_tail_and_timeout(self):
        failed = subprocess.CompletedProcess([], 1, "first\nFAILED (failures=1)\n", "")
        with patch("coursebot.repair_resume.subprocess.run", return_value=failed):
            with self.assertRaises(AutoContinueError) as caught:
                run_regression_tests(self.workspace, "python.exe")
        self.assertIn("未通过全量回归测试", str(caught.exception))
        self.assertIn("FAILED (failures=1)", str(caught.exception))

        with patch("coursebot.repair_resume.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("python.exe", 900)):
            with self.assertRaises(AutoContinueError) as caught:
                run_regression_tests(self.workspace, "python.exe")
        self.assertIn("超时", str(caught.exception))

    def test_build_auto_invokes_script_and_returns_the_new_app(self):
        label = "auto-test"

        def fake_run(command, **kwargs):
            app_dir = self.workspace / "release" / "auto" / label
            self.assertEqual(command[-4:], ["-Label", label, "-Python", "python.exe"])
            app_dir.mkdir(parents=True)
            (app_dir / "CourseBot.exe").write_bytes(b"MZ")
            return subprocess.CompletedProcess(command, 0, f"Ready: {app_dir}\n", "")

        with (patch("coursebot.repair_resume.shutil.which", return_value="powershell.exe"),
              patch("coursebot.repair_resume.subprocess.run", side_effect=fake_run) as run):
            build = build_auto(self.workspace, "python.exe", label=label)
        self.assertEqual(build.label, label)
        self.assertEqual(build.app_dir, (self.workspace / "release" / "auto" / label).resolve())
        self.assertTrue(build.exe.is_file())
        self.assertEqual(build.log_path,
                         (self.workspace / "release" / "auto" / f"{label}-build.log").resolve())
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["powershell.exe", "-NoProfile"])
        self.assertEqual(command[command.index("-File") + 1],
                         str((self.workspace / "build_auto.ps1").resolve()))
        self.assertEqual(run.call_args.kwargs["cwd"], self.workspace.resolve())

    def test_build_auto_rejects_missing_files_and_reports_failed_builds(self):
        (self.workspace / "build_auto.ps1").unlink()
        with self.assertRaises(AutoContinueError) as caught:
            build_auto(self.workspace, "python.exe")
        self.assertIn("build_auto.ps1", str(caught.exception))

        (self.workspace / "build_auto.ps1").write_text("", encoding="utf-8")
        failed = subprocess.CompletedProcess([], 1, "PyInstaller error\nlast line\n", "")
        with (patch("coursebot.repair_resume.shutil.which", return_value="powershell.exe"),
              patch("coursebot.repair_resume.subprocess.run", return_value=failed)):
            with self.assertRaises(AutoContinueError) as caught:
                build_auto(self.workspace, "python.exe", label="auto-test")
        self.assertIn("自动重新打包失败", str(caught.exception))
        self.assertIn("last line", str(caught.exception))

    def test_prepare_auto_continue_tests_then_builds_configured_workspace(self):
        calls = []
        expected = object()

        def tests(*args, **kwargs):
            calls.append(("tests", args, kwargs))

        def build(*args, **kwargs):
            calls.append(("build", args, kwargs))
            return expected

        settings = Settings(repair_workspace=str(self.workspace))
        with (patch("coursebot.repair_resume.find_python", return_value="python.exe") as python,
              patch("coursebot.repair_resume.run_regression_tests", side_effect=tests) as run_tests,
              patch("coursebot.repair_resume.build_auto", side_effect=build) as run_build):
            result = prepare_auto_continue(settings)
        self.assertIs(result, expected)
        self.assertEqual([call[0] for call in calls], ["tests", "build"])
        python.assert_called_once_with(self.workspace.resolve())
        run_tests.assert_called_once_with(self.workspace.resolve(), "python.exe")
        run_build.assert_called_once_with(self.workspace.resolve(), "python.exe", log=None)

    def test_prepare_auto_continue_requires_a_source_directory(self):
        settings = Settings(repair_workspace=str(self.directory / "missing-source"))
        with self.assertRaises(AutoContinueError) as caught:
            prepare_auto_continue(settings)
        self.assertIn("未找到 CourseBot 源码目录", str(caught.exception))

    def _build(self):
        app_dir = self.workspace / "release" / "auto" / "auto-test"
        app_dir.mkdir(parents=True)
        exe = app_dir / "CourseBot.exe"
        exe.write_bytes(b"MZ")
        build = AutoContinueBuild(
            "auto-test", self.workspace.resolve(), app_dir.resolve(), exe.resolve(),
            (self.workspace / "release" / "auto" / "auto-test-build.log").resolve(),
        )
        return build

    def test_launch_repaired_app_copies_config_and_passes_the_continue_flag(self):
        build = self._build()
        config = self.directory / "config.json"
        config.write_text('{"auto": true}', encoding="utf-8")
        process = MagicMock()
        process.poll.return_value = None
        with (patch("coursebot.repair_resume.subprocess.Popen", return_value=process) as popen,
              patch("coursebot.repair_resume.time.sleep")):
            result = launch_repaired_app(build, config)
        self.assertIs(result, process)
        self.assertEqual(popen.call_args.args[0], [str(build.exe), AUTO_CONTINUE_FLAG])
        self.assertEqual(popen.call_args.kwargs["cwd"], build.app_dir)
        self.assertEqual((build.app_dir / "config.json").read_text(encoding="utf-8"),
                         '{"auto": true}')

    def test_launch_repaired_app_requires_config_and_fails_if_the_app_exits(self):
        build = self._build()
        with self.assertRaises(AutoContinueError) as caught:
            launch_repaired_app(build, self.directory / "missing-config.json")
        self.assertIn("未找到当前配置", str(caught.exception))

        config = self.directory / "config.json"
        config.write_text("{}", encoding="utf-8")
        process = MagicMock()
        process.poll.return_value = 7
        with (patch("coursebot.repair_resume.subprocess.Popen", return_value=process),
              patch("coursebot.repair_resume.time.sleep")):
            with self.assertRaises(AutoContinueError) as caught:
                launch_repaired_app(build, config)
        self.assertIn("立即退出", str(caught.exception))
        self.assertIn("7", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
