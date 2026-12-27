"""Local-only run data collection: opt-in settings, compression and worker hooks."""
from __future__ import annotations

import gzip
import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from coursebot.automation import AutomationWorker, StopAutomation
from coursebot.capture import Frame
from coursebot.collector import RunDataCollector, start_collector
from coursebot.config import Settings
from coursebot.ocr import OcrLine
from coursebot.vision import PageView
from coursebot.windows import WindowInfo


def _frame(value: int = 0) -> Frame:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:] = (value, 0, 0)
    return Frame(image, left=10, top=20, timestamp=123.5)


def _line(text: str = "第1题") -> OcrLine:
    return OcrLine(text=text, score=0.98, x0=1, y0=2, x1=30, y1=20)


def _events(collector: RunDataCollector) -> list[dict]:
    with gzip.open(collector.events_path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _worker(settings: Settings) -> AutomationWorker:
    return AutomationWorker(
        settings,
        WindowInfo(1, "test", "test", 0, 0, 1000, 800),
        queue.Queue(),
        threading.Event(),
    )


class CollectionSettingsTests(unittest.TestCase):
    def test_collect_data_defaults_off_and_round_trips(self):
        self.assertFalse(Settings().collect_data)
        self.assertIn("collect_data", Settings().to_dict())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            Settings(collect_data=True).save(path)
            self.assertTrue(Settings.load(path).collect_data)
            path.write_text(json.dumps({"window_title": "legacy"}), encoding="utf-8")
            self.assertFalse(Settings.load(path).collect_data)


class RunDataCollectorTests(unittest.TestCase):
    def test_disabled_or_broken_collection_stays_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(start_collector(Settings(collect_data=False), root=root))
            self.assertEqual(list(root.iterdir()), [])
            blocked = root / "not-a-directory"
            blocked.write_text("x", encoding="utf-8")
            self.assertIsNone(start_collector(Settings(collect_data=True), root=blocked))

    def test_scan_ui_image_events_are_compressed_deduplicated_and_redacted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_file = root / "run_fake.log"
            log_file.write_text("2026-12-27 run log line\n", encoding="utf-8")
            collector = RunDataCollector(
                Settings(collect_data=True, api_key="TOP-SECRET", local_model="qwen3:4b"),
                root=root,
                started_at=1700000000.0,
            )
            frame = _frame(1)
            frame2 = _frame(2)
            line = _line()
            view = PageView(width=64, height=48, lines=[line], page_title="测试页面")
            for _ in range(2):
                collector.record_scan(
                    frame,
                    view,
                    lines=[line],
                    diagnostics={"tiles": 2, "width": 64},
                    timings={"total": 0.12, "ocr": 0.05},
                    extra={"track_time": False},
                )
            collector.record_scan(frame2, view)
            collector.record_ui_event("preview", {"jpeg": b"preview"})
            collector.record_ui_event("quiz_answer", {"question": "测试题目", "answer": ["A"]})
            collector.record_image(frame.image, "debug-tag", source="debug", frame=frame)
            collector.attach_run_log(log_file)
            collector.close("test stop")
            collector.close("second close is a no-op")

            events = _events(collector)
            metadata = json.loads(collector.metadata_path.read_text(encoding="utf-8"))
            scans = [event for event in events if event["kind"] == "scan"]
            ui_events = [event for event in events if event["kind"] == "ui_event"]
            images = [event for event in events if event["kind"] == "image"]
            self.assertEqual(len(scans), 3)
            self.assertEqual(len(ui_events), 1)
            self.assertEqual(ui_events[0]["event"], "quiz_answer")
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0]["tag"], "debug-tag")
            self.assertFalse(any(event["kind"] == "ui_event" and event["event"] == "preview" for event in events))
            self.assertEqual(scans[0]["ocr_lines"][0]["text"], "第1题")
            self.assertEqual(scans[0]["view"]["page_title"], "测试页面")
            self.assertEqual(scans[0]["diagnostics"]["tiles"], 2)
            self.assertEqual(scans[0]["timings"]["total"], 0.12)
            self.assertEqual(scans[0]["image"]["encoding"], "jpeg")
            self.assertEqual(scans[0]["image"]["file"], scans[1]["image"]["file"])
            self.assertNotEqual(scans[0]["image"]["file"], scans[2]["image"]["file"])
            image_files = sorted((root / collector.run_id / "images").glob("*.jpg"))
            self.assertEqual(len(image_files), 2)
            self.assertIsNotNone(cv2.imread(str(image_files[0])))
            self.assertEqual(metadata["finished"], True)
            self.assertNotIn("api_key", metadata["settings"])
            self.assertNotIn("TOP-SECRET", json.dumps(metadata, ensure_ascii=False))
            self.assertEqual(metadata["counts"]["scans"], 3)
            self.assertEqual(metadata["counts"]["ui_events"], 1)
            self.assertEqual(metadata["counts"]["image_events"], 1)
            self.assertEqual(metadata["counts"]["image_files"], 2)
            self.assertEqual(metadata["counts"]["skipped_previews"], 1)
            self.assertTrue((root / collector.run_id / "events.jsonl.gz").exists())
            self.assertTrue((root / collector.run_id / "run.log.gz").exists())
            with gzip.open(root / collector.run_id / "run.log.gz", "rt", encoding="utf-8") as stream:
                self.assertIn("run log line", stream.read())

    def test_start_collector_enabled_creates_an_immediate_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = start_collector(Settings(collect_data=True), root=directory)
            self.assertIsNotNone(collector)
            assert collector is not None
            self.assertTrue(collector.metadata_path.exists())
            self.assertTrue(collector.events_path.exists())
            collector.close()
            metadata = json.loads(collector.metadata_path.read_text(encoding="utf-8"))
            self.assertTrue(metadata["finished"])


class WorkerCollectionHookTests(unittest.TestCase):
    def test_emit_and_scan_and_debug_hooks_reach_the_collector(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = RunDataCollector(
                Settings(collect_data=True, preview_enabled=False, save_debug_frames=False),
                root=directory,
                started_at=1700000001.0,
            )
            worker = _worker(Settings(collect_data=True, preview_enabled=False, save_debug_frames=False))
            worker._collector = collector
            worker.ocr = Mock()
            line = _line()
            worker.ocr.full.return_value = [line]
            worker.ocr.line.return_value = ""
            worker.ocr.last_diagnostics = {"tiles": 1, "width": 64}
            view = PageView(width=64, height=48, lines=[line], page_title="只读集成")
            frame = _frame(3)
            with patch("coursebot.automation.analyze_page", return_value=view):
                type(worker)._scan_frame(worker, frame, track_time=False)
            worker._emit("preview", jpeg=b"not-serialized")
            worker._emit("status", state="running", text="正在测试")
            worker._save_debug(frame, view, "integration-debug")
            collector.close()
            events = _events(collector)
            scans = [event for event in events if event["kind"] == "scan"]
            ui_events = [event for event in events if event["kind"] == "ui_event"]
            images = [event for event in events if event["kind"] == "image"]
            self.assertEqual(len(scans), 1)
            self.assertEqual(scans[0]["ocr_lines"][0]["text"], "第1题")
            self.assertEqual(scans[0]["diagnostics"]["tiles"], 1)
            self.assertEqual(scans[0]["view"]["page_title"], "只读集成")
            self.assertTrue(any(event["event"] == "status" for event in ui_events))
            self.assertFalse(any(event["event"] == "preview" for event in ui_events))
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0]["source"], "debug")
            self.assertEqual(images[0]["tag"], "integration-debug")

    def test_worker_run_starts_and_closes_collector_and_archives_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = _worker(Settings(collect_data=True, save_debug_frames=False, preview_enabled=False))
            fake_log = root / "worker_fake.log"
            fake_log.write_text("worker run log line\n", encoding="utf-8")

            def setup_logging():
                worker.log_file = fake_log
                worker._attach_collector_log()

            with (
                patch("coursebot.automation.start_collector", side_effect=lambda settings: start_collector(settings, root=root)),
                patch.object(worker, "_setup_logging", side_effect=setup_logging),
                patch.object(worker, "_log"),
                patch.object(worker, "_preflight"),
                patch.object(worker, "_start"),
                patch.object(worker, "_main_loop", side_effect=StopAutomation()),
                patch.object(worker, "_cleanup"),
            ):
                worker.run()

            run_dirs = [path for path in root.glob("run_*") if path.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            self.assertIsNone(worker._collector)
            metadata = json.loads((run_dirs[0] / "metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["finished"])
            self.assertEqual(metadata["artifacts"]["run_log"], "run.log.gz")
            with gzip.open(run_dirs[0] / "events.jsonl.gz", "rt", encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream if line.strip()]
            self.assertTrue(any(event["kind"] == "run_start" for event in events))
            self.assertTrue(any(event["kind"] == "run_end" for event in events))
            self.assertTrue(any(event["kind"] == "ui_event" and event["event"] == "stopped" for event in events))
            with gzip.open(run_dirs[0] / "run.log.gz", "rt", encoding="utf-8") as stream:
                self.assertIn("worker run log line", stream.read())


if __name__ == "__main__":
    unittest.main()
