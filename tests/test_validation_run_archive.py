"""后续run不能覆盖前一轮同run原始完成凭证。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from coursebot.vision import PageView
from test_exam_recovery import worker
from test_image_intro_validation import task_snapshot


def validation_worker(run):
    w, _ = worker(PageView(1400, 1000, []))
    w.settings.validation_section_limit = 5
    w.settings.save_debug_frames = True
    w.log_file = Path(run)
    return w


class ValidationRunArchiveTests(unittest.TestCase):
    def test_each_run_retains_original_credential_when_latest_changes(self):
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            first = validation_worker('run_first.log')
            first._observe_validation_section(task_snapshot(1, False))
            first._record_validation_completion(task_snapshot(1, True))
            first_path = Path(folder) / 'continuous_validation_run_first.json'
            original = first_path.read_bytes()
            second = validation_worker('run_second.log')
            second._observe_validation_section(task_snapshot(2, False))
            second._record_validation_completion(task_snapshot(2, True))
            self.assertEqual(first_path.read_bytes(), original)
            self.assertEqual(json.loads(original)['run_log'], 'run_first.log')
            latest = json.loads((Path(folder) / 'continuous_validation.json').read_text('utf-8'))
            self.assertEqual(latest['run_log'], 'run_second.log')
            second_proof = json.loads((Path(folder) / 'continuous_validation_run_second.json').read_text('utf-8'))
            self.assertEqual(latest, second_proof)

    def test_same_run_archive_advances_without_counting_duplicates(self):
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            w = validation_worker('run_current.log')
            for number in (1, 2, 2):
                w._observe_validation_section(task_snapshot(number, False))
                w._record_validation_completion(task_snapshot(number, True))
            proof = json.loads((Path(folder) / 'continuous_validation_run_current.json').read_text('utf-8'))
            self.assertEqual(proof['run_log'], 'run_current.log')
            self.assertEqual([item['page_key'] for item in proof['completed']], ['c:p1', 'c:p2'])
            self.assertEqual(proof, json.loads((Path(folder) / 'continuous_validation.json').read_text('utf-8')))


if __name__ == '__main__': unittest.main()
