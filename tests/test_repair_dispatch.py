import json
import queue
import subprocess
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from coursebot.automation import AutomationWorker, NavigationFailed, StopAutomation
from coursebot.capture import Frame
from coursebot.config import Settings
from coursebot.repair_dispatch import dispatch_repair, finish_repair, pending_repairs
from coursebot.repair_event import build_event
from coursebot.windows import WindowInfo
from test_repair_event import capture


THREAD = "7e789374-462c-4af9-aaa1-d72d9205af00"


class RepairDispatchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.event = build_event(capture(TypeError("PRIVATE_EXCEPTION")))
        codex = patch("coursebot.repair_dispatch.shutil.which", return_value="codex.exe")
        codex.start()
        self.addCleanup(codex.stop)
        daemon = patch("coursebot.repair_dispatch._start_codex_daemon", return_value=True)
        self.daemon = daemon.start()
        self.addCleanup(daemon.stop)

    def test_persists_before_launch_and_deduplicates_while_pending(self):
        path = self.directory / f"{self.event['signature']}.json"

        def queue_event(command, **kwargs):
            before = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(before["state"], "dispatching")
            self.assertEqual(command[:5], ["codex.exe", "queue", "--thread", THREAD, "--message"])
            self.assertEqual(command[-1], "--resume")
            self.assertNotIn("PRIVATE_EXCEPTION", command[-2])
            self.assertIn("target.png", command[-2])
            self.assertIn("recent.log", command[-2])
            self.assertIn("context.json", command[-2])
            self.assertIn('"exception_kind":"TypeError"', command[-2])
            self.assertIn("近期运行摘要", command[-2])
            self.assertEqual(kwargs["timeout"], 30)
            return subprocess.CompletedProcess(command, 0, "Queued message.", "")

        run_log = self.directory / "run.log"
        run_log.write_text("2026-11-01 07:08:09,001 [ERROR] unknown error\n", encoding="utf-8")
        screenshot = np.full((32, 32, 3), 220, np.uint8)
        with patch("coursebot.repair_dispatch.subprocess.run", side_effect=queue_event) as run:
            first = dispatch_repair(self.event, THREAD, self.directory, screenshot=screenshot,
                                    run_log=run_log)
            self.assertEqual(first.state, "queued")
            self.assertRegex(first.attempt, r"[0-9a-f]{32}")
            with patch("coursebot.repair_dispatch.time.time", return_value=10**11):
                duplicate = dispatch_repair(self.event, THREAD, self.directory)
                self.assertEqual(duplicate.state, "duplicate")
                self.assertEqual(duplicate.attempt, first.attempt)
            run.assert_called_once()
        self.assertEqual(pending_repairs(self.directory)[0]["event"], self.event)

    def test_dsh_only_launches_selected_target_with_artifacts(self):
        screenshot = np.full((32, 32, 3), 220, np.uint8)
        with (patch("coursebot.repair_dispatch._dsh_command", return_value=(["dsh.exe"], None)),
              patch("coursebot.repair_dispatch._launch_agent", return_value="dsh_started") as dsh,
              patch("coursebot.repair_dispatch._send_codex") as codex):
            delivery = dispatch_repair(self.event, "", self.directory, provider="dsh", screenshot=screenshot)
        self.assertEqual(delivery.state, "dsh_started")
        codex.assert_not_called()
        command, workspace, output = dsh.call_args.args[:3]
        evidence = output.parent
        self.assertEqual(command[:2], ["dsh.exe", "headless"])
        self.assertIn(str(evidence / "target.png"), command[2])
        self.assertTrue((evidence / "target.png").is_file())
        self.assertTrue((workspace / "main.py").is_file())

    def test_unavailable_codex_daemon_launches_an_independent_task_once_with_image(self):
        self.daemon.return_value = False
        with (patch("coursebot.repair_dispatch._launch_agent", return_value="codex_started") as launch,
              patch("coursebot.repair_dispatch._send_codex") as queue_message):
            delivery = dispatch_repair(self.event, THREAD, self.directory, screenshot=np.zeros((24, 24, 3), np.uint8))
            self.assertEqual(dispatch_repair(self.event, THREAD, self.directory).state, "duplicate")
        self.assertEqual(delivery.state, "codex_started")
        launch.assert_called_once()
        queue_message.assert_not_called()
        command, _, output, kind = launch.call_args.args
        self.assertEqual(command[1:3], ["exec", "fork"])
        self.assertEqual(command[command.index("--image") + 1], str(output.parent / "target.png"))
        self.assertEqual(command[-2], THREAD)

    def test_resume_warning_preserves_queue_acceptance_and_allows_completion(self):
        reply = subprocess.CompletedProcess([], 0, "Queued message.", "Warning: failed to resume thread")
        with patch("coursebot.repair_dispatch.subprocess.run", return_value=reply):
            delivery = dispatch_repair(self.event, THREAD, self.directory, smoke=True)
        self.assertEqual(delivery.state, "queued_resume_unconfirmed")
        pending, = pending_repairs(self.directory)
        self.assertTrue(pending["smoke"])
        signature = self.event["signature"]
        with self.assertRaises(ValueError):
            finish_repair(self.directory, signature, "0" * 32, "smoke_received")
        finish_repair(self.directory, signature, pending["attempt"], "smoke_received")
        self.assertEqual(pending_repairs(self.directory), [])
        with self.assertRaises(ValueError):
            finish_repair(self.directory, signature, pending["attempt"], "fixed")

    def test_resumed_consumer_can_finish_before_queue_returns(self):
        def resume_before_return(command, **kwargs):
            pending, = pending_repairs(self.directory)
            self.assertEqual(pending["state"], "dispatching")
            finish_repair(self.directory, self.event["signature"], pending["attempt"], "smoke_received")
            return subprocess.CompletedProcess(command, 0, "Queued message.", "")

        with patch("coursebot.repair_dispatch.subprocess.run", side_effect=resume_before_return):
            self.assertEqual(dispatch_repair(self.event, THREAD, self.directory, smoke=True).state, "queued")
        self.assertEqual(pending_repairs(self.directory), [])

    def test_timeout_preserves_uncertain_delivery(self):
        with patch("coursebot.repair_dispatch.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("codex.exe", 30)) as run:
            self.assertEqual(dispatch_repair(self.event, THREAD, self.directory).state, "delivery_unknown")
            self.assertEqual(dispatch_repair(self.event, THREAD, self.directory).state, "duplicate")
            run.assert_called_once()

    def test_invalid_thread_does_not_launch_codex_and_malformed_record_is_ignored(self):
        with patch("coursebot.repair_dispatch.subprocess.run") as run:
            delivery = dispatch_repair(self.event, "--resume", self.directory)
            run.assert_not_called()
        self.assertEqual(delivery.state, "missing_thread")
        self.assertEqual(len(pending_repairs(self.directory)), 1)
        bad = json.loads(delivery.receipt.read_text(encoding="utf-8"))
        bad["state"] = ["queued"]
        delivery.receipt.write_text(json.dumps(bad), encoding="utf-8")
        self.assertEqual(pending_repairs(self.directory), [])

    def test_worker_stops_then_records_synthetic_failure_in_shared_inbox(self):
        worker = AutomationWorker(Settings(auto_repair=True, repair_thread_id=THREAD),
                                  WindowInfo(1, "test", "test", 0, 0, 1000, 800),
                                  queue.Queue(), threading.Event())
        failure = capture(TypeError("PRIVATE_EXCEPTION"))
        reply = subprocess.CompletedProcess([], 0, "Queued message.", "")
        with (patch.dict("os.environ", {"LOCALAPPDATA": str(self.directory)}),
              patch.object(worker, "_setup_logging"), patch.object(worker, "_log"),
              patch.object(worker, "_preflight"), patch.object(worker, "_start"),
              patch.object(worker, "_main_loop", side_effect=failure),
              patch.object(worker, "_cleanup") as cleanup, patch.object(worker.logger, "error"),
              patch("coursebot.repair_dispatch.subprocess.run", return_value=reply) as run):
            worker.run()
            cleanup.assert_called_once()
            run.assert_called_once()
        recorded, = pending_repairs(self.directory / "CourseBot" / "repairs" / THREAD)
        self.assertEqual(recorded["event"]["signature"], self.event["signature"])
        self.assertEqual(recorded["event"]["frames"][-1], self.event["frames"][-1])
        self.assertEqual(worker.queue.get_nowait()["type"], "stopped")
        self.assertEqual(worker.queue.get_nowait()["type"], "log")
        repair = worker.queue.get_nowait()
        self.assertEqual(repair["type"], "repair")
        self.assertEqual(repair["state"], "queued")
        self.assertEqual(repair["attempt"], recorded["attempt"])
        self.assertEqual(repair["receipt"],
                         str(self.directory / "CourseBot" / "repairs" / THREAD /
                             f"{self.event['signature']}.json"))
        self.assertEqual(repair["provider"], "codex")
        self.assertEqual(repair["reason"], worker._stop_reason)

    def test_worker_reports_skipped_repair_with_reason_when_disabled(self):
        worker = AutomationWorker(Settings(auto_repair=False, repair_thread_id=THREAD),
                                  WindowInfo(1, "test", "test", 0, 0, 1000, 800),
                                  queue.Queue(), threading.Event())
        failure = capture(TypeError("PRIVATE_EXCEPTION"))
        with (patch.object(worker, "_setup_logging"), patch.object(worker, "_log"),
              patch.object(worker, "_preflight"), patch.object(worker, "_start"),
              patch.object(worker, "_main_loop", side_effect=failure),
              patch.object(worker, "_cleanup"), patch.object(worker.logger, "error")):
            worker.run()
        self.assertEqual(worker.queue.get_nowait()["type"], "stopped")
        skipped = worker.queue.get_nowait()
        self.assertEqual(skipped["type"], "repair_skipped")
        self.assertEqual(skipped["reason"], worker._stop_reason)
        self.assertEqual(skipped["provider"], "codex")
        self.assertFalse(skipped["enabled"])
        self.assertTrue(worker.queue.empty())

    def test_normal_stop_and_pending_submission_do_not_dispatch(self):
        worker = AutomationWorker(Settings(auto_repair=True, repair_thread_id=THREAD),
                                  WindowInfo(1, "test", "test", 0, 0, 1000, 800),
                                  queue.Queue(), threading.Event())
        with (patch.dict("os.environ", {"LOCALAPPDATA": str(self.directory)}),
              patch.object(worker, "_setup_logging"), patch.object(worker, "_log"),
              patch.object(worker, "_preflight"), patch.object(worker, "_start"),
              patch.object(worker, "_main_loop") as loop,
              patch.object(worker, "_cleanup"), patch.object(worker.logger, "error"),
              patch("coursebot.repair_dispatch.subprocess.run") as run):
            loop.side_effect = StopAutomation()
            worker.run()
            worker._popup_pending_submission = object()
            loop.side_effect = capture(TypeError("after uncertain input"))
            worker.run()
            run.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_terminal_popup_pending_dispatches_with_screenshot_and_no_resubmission(self):
        worker = AutomationWorker(Settings(auto_repair=True, repair_thread_id=THREAD),
                                  WindowInfo(1, "test", "test", 0, 0, 1000, 800),
                                  queue.Queue(), threading.Event())
        message = "组合 A,B 已提交但反馈仍未确认；保留 pending，未重复提交或认定错误"
        worker._popup_pending_submission = {"status": "unknown", "answer": ["A", "B"]}
        worker._repair_frame = Frame(np.zeros((24, 24, 3), np.uint8), 0, 0, 0)
        worker.log_file = self.directory / "run.log"
        worker.log_file.write_text(f"2026-12-23 17:50:05,470 [ERROR] {message}\n", encoding="utf-8")
        reply = subprocess.CompletedProcess([], 0, "Queued message.", "")
        with (patch.dict("os.environ", {"LOCALAPPDATA": str(self.directory)}),
              patch.object(worker, "_setup_logging"), patch.object(worker, "_log"),
              patch.object(worker, "_preflight"), patch.object(worker, "_start"),
              patch.object(worker, "_main_loop", side_effect=capture(NavigationFailed(message))),
              patch.object(worker, "_cleanup"), patch.object(worker, "_submit_popup_answer") as submit,
              patch("coursebot.repair_dispatch.subprocess.run", return_value=reply) as run):
            worker.run()
            run.assert_called_once()
            submit.assert_not_called()
        inbox = self.directory / "CourseBot" / "repairs" / THREAD
        report, = pending_repairs(inbox)
        self.assertEqual(report["event"]["category"], "popup_feedback_unconfirmed")
        self.assertTrue((inbox / report["attempt"] / "target.png").is_file())
        self.assertIn("已保留提交状态并停止", (inbox / report["attempt"] / "recent.log").read_text(encoding="utf-8"))
        self.assertEqual(worker._popup_pending_submission["status"], "unknown")
