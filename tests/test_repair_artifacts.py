import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

from coursebot.repair_artifacts import write_fault_artifacts
from coursebot.repair_event import build_event
from test_repair_event import capture


class RepairArtifactsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.attempt = self.root / "artifacts" / "attempt"
        self.event = build_event(capture(TypeError("PRIVATE_EXCEPTION")))

    def test_original_pixels_and_only_allowlisted_recent_log_bits_are_saved(self):
        screenshot = np.full((35, 64, 3), (23, 42, 17), dtype=np.uint8)
        run_log = self.root / "run.log"
        run_log.write_text(
            "2026-12-22 13:16:37,024 [INFO] 窗口 https://course.example/?token=SECRET_URL\n"
            "2026-12-22 13:16:38,016 [INFO] 性能扫描 total=4.390s ocr=2.950s vision=0.350s native=1.090s tiles=1\n"
            "2026-12-22 13:19:05,353 [WARNING] 测验无进展恢复 2/2，"
            "同一底部缺题位置已微调两次，Authorization: Bearer SECRET_BEARER\n"
            "2026-12-22 13:19:10,350 [ERROR] api-key=SECRET_KEY 课程私有标题\n",
            encoding="utf-8",
        )
        saved = write_fault_artifacts(self.attempt, self.event, screenshot=screenshot, run_log=run_log)
        self.assertEqual(set(saved), {"context", "screenshot", "log"})
        self.assertEqual(saved["context"].name, "context.json")
        self.assertEqual(saved["screenshot"].name, "target.png")
        self.assertEqual(saved["log"].name, "recent.log")
        self.assertTrue(all(path.parent == self.attempt for path in saved.values()))
        self.assertEqual(json.loads(saved["context"].read_text(encoding="utf-8")), self.event)
        with Image.open(saved["screenshot"]) as image:
            np.testing.assert_array_equal(np.array(image), screenshot[:, :, ::-1])
        excerpt = saved["log"].read_text(encoding="utf-8")
        self.assertIn("性能扫描 total=4.390s", excerpt)
        self.assertIn("测验无进展恢复 2/2", excerpt)
        self.assertIn("页底补读未恢复题面", excerpt)
        self.assertIn("其他告警，原文省略", excerpt)
        for private in ("course.example", "SECRET", "Authorization", "api-key", "课程私有标题"):
            self.assertNotIn(private, excerpt)

    def test_encoded_png_preserves_pixels_and_removes_text_metadata(self):
        original = Image.new("RGBA", (48, 72), (201, 10, 71, 128))
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Comment", "private metadata")
        source = io.BytesIO()
        original.save(source, format="PNG", pnginfo=metadata)
        target = write_fault_artifacts(self.attempt, self.event, screenshot=source.getvalue())["screenshot"]
        with Image.open(target) as stored:
            self.assertEqual(stored.size, original.size)
            self.assertEqual(stored.tobytes(), original.tobytes())
            self.assertNotIn("Comment", stored.info)

    def test_log_excerpt_is_bounded_by_tail_bytes_and_record_count(self):
        run_log = self.root / "large.log"
        run_log.write_text(
            "2000-01-01 00:00:00,000 [WARNING] extremely old warning\n"
            + ("omitted private data" * 9000) + "\n"
            + "\n".join(f"2026-12-22 13:20:00,{index:03d} [WARNING] 其他私有数据"
                        for index in range(120)),
            encoding="utf-8",
        )
        artifact = write_fault_artifacts(self.attempt, self.event, run_log=run_log)["log"]
        lines = artifact.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 101)
        self.assertIn(",020 ", lines[1])
        self.assertIn(",119 ", lines[-1])
        self.assertFalse(any("私有" in line or "2000-01-01" in line for line in lines))

    def test_optional_files_and_invalid_data_are_handled_before_writing(self):
        with self.assertRaises(ValueError):
            write_fault_artifacts(self.attempt, dict(self.event, extra="unexpected"))
        with self.assertRaises(ValueError):
            write_fault_artifacts(self.attempt, self.event, screenshot=b"not an image")
        self.assertFalse(self.attempt.exists())
        saved = write_fault_artifacts(self.attempt, self.event, run_log=self.root / "missing.log")
        self.assertEqual(set(saved), {"context"})

    def test_failed_atomic_replace_leaves_no_partial_context_or_temporary_file(self):
        with patch.object(Path, "replace", side_effect=OSError("cannot replace")):
            with self.assertRaises(OSError):
                write_fault_artifacts(self.attempt, self.event)
        self.assertEqual(list(self.attempt.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
