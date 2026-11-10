"""The worker supplies live foreground context to the temporal caret reader."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from coursebot.automation import StopAutomation
from coursebot.vision import PageView
from test_exam_recovery import worker


class WorkerCaretCaptureTests(unittest.TestCase):
    def setup_worker(self):
        task, _ = worker(PageView(1400, 1000, []))
        task.capture = SimpleNamespace(window=task.window)
        return task

    def test_live_context_rejects_focus_loss_or_geometry_drift_and_records_no_text(self):
        for case in ('foreground', 'geometry'):
            with self.subTest(case=case):
                task = self.setup_worker()
                current = task.window
                front = {'value': True}

                def sample(bounds, *, context_provider, diagnostic, **kwargs):
                    self.assertEqual(context_provider(), (1, 0, 0, 1400, 1000, 144))
                    if case == 'foreground':
                        front['value'] = False
                    else:
                        current.left = 1
                    self.assertIsNone(context_provider())
                    diagnostic.update(reason='context_changed', samples=1)
                    return None

                with patch('coursebot.automation.get_window_info', return_value=current), \
                        patch('coursebot.automation.window_dpi', return_value=144), \
                        patch('coursebot.automation.is_foreground', side_effect=lambda hwnd: front['value']), \
                        patch('coursebot.automation.read_editor_caret', side_effect=sample):
                    # A separate captured geometry is essential: mutation cannot update both.
                    task.capture.window = SimpleNamespace(left=0, top=0, width=1400, height=1000)
                    self.assertIsNone(task._read_editor_caret((100, 200, 900, 280)))
                self.assertEqual(task._editor_caret_diagnostics[-1]['reason'], 'context_changed')

    def test_stop_during_sampling_propagates_before_any_later_input(self):
        task = self.setup_worker()

        def sample(bounds, *, context_provider, **kwargs):
            task.stop_event.set()
            context_provider()

        with patch('coursebot.automation.read_editor_caret', side_effect=sample):
            with self.assertRaises(StopAutomation):
                task._read_editor_caret((100, 200, 900, 280))


if __name__ == '__main__':
    unittest.main()
