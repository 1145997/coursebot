"""整课运行可关闭小节数上限，正数限制与导航保护保持。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import StopAutomation
from coursebot.course_state import CourseSnapshot
from coursebot.vision import PageView
from test_exam_recovery import worker


def done_snapshot():
    return CourseSnapshot('c:p@1', page_kind='quiz', quiz_completed=True,
        next_token='footer', next_enabled=True)


class CourseRunLimitTests(unittest.TestCase):
    def test_zero_limit_keeps_navigating_after_many_completed_sections(self):
        w, _ = worker(PageView(1400, 1000, []))
        w.settings.max_sections = 0; w.sections_finished = 501
        w._navigate_footer = Mock(return_value=True)
        self.assertTrue(w._open_accessible_pending(done_snapshot()))
        w._navigate_footer.assert_called_once()

    def test_positive_limit_still_stops_before_navigation(self):
        w, _ = worker(PageView(1400, 1000, []))
        w.settings.max_sections = 50; w.sections_finished = 50
        w._navigate_footer = Mock(return_value=True)
        with self.assertRaises(StopAutomation):
            w._open_accessible_pending(done_snapshot())
        w._navigate_footer.assert_not_called()

    def test_unlimited_footer_still_checks_dry_run_before_input(self):
        w, _ = worker(PageView(1400, 1000, []))
        w.settings.max_sections = 0; w.sections_finished = 501; w.settings.dry_run = True
        w._chapter_quiz_done = True
        w._seek_footer = Mock()
        with self.assertRaises(StopAutomation):
            w._navigate_footer(done_snapshot())
        self.assertIn('试运行', w._stop_reason)
        w._seek_footer.assert_not_called()


if __name__ == '__main__': unittest.main()
