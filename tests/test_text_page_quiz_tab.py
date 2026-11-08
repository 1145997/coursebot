"""完整案件正文无播放器时先核验本节测验，禁止据未知正文直接跳节。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from coursebot.automation import ExamProgress, NavigationFailed
from coursebot.course_state import Action, CourseController, CourseSnapshot
from test_multi_video import worker


class TextPageQuizTabTests(unittest.TestCase):
    def snapshot(self, **changes):
        values = dict(page_key='course:case@0', page_kind='unknown', quiz_tab_token='current-quiz',
                      body_token='current-body', next_token='footer')
        values.update(changes)
        return CourseSnapshot(**values)

    def test_full_text_page_opens_its_current_quiz_tab_instead_of_advancing(self):
        d = CourseController().decide(self.snapshot(), 0)
        self.assertIs(d.action, Action.OPEN_QUIZ_TAB)
        self.assertEqual(d.token, 'current-quiz')

    def test_unknown_without_quiz_still_waits_then_stops(self):
        c = CourseController(); s = self.snapshot(quiz_tab_token='')
        self.assertIs(c.decide(s, 0).action, Action.WAIT)
        self.assertIs(c.decide(s, 21).action, Action.STOP)

    def test_incomplete_identity_or_popup_never_triggers_quiz_tab(self):
        for values in [dict(complete=False), dict(page_key=''), dict(popup_quiz=True)]:
            with self.subTest(values=values):
                self.assertIsNot(CourseController().decide(self.snapshot(**values), 0).action, Action.OPEN_QUIZ_TAB)

    def test_action_is_bounded_and_successful_tab_transition_is_reparsed(self):
        c = CourseController(); s = self.snapshot()
        first = c.decide(s, 0); c.acted(first, 0)
        self.assertIs(c.decide(s, 9).action, Action.WAIT)
        second = c.decide(s, 10); self.assertIs(second.action, Action.OPEN_QUIZ_TAB); c.acted(second, 10)
        self.assertIs(c.decide(s, 21).action, Action.STOP)
        self.assertIs(c.decide(self.snapshot(page_key='course:case@1', page_kind='quiz'), 22).action, Action.LEGACY_PAGE)

    def test_video_and_empty_content_keep_existing_handling(self):
        c = CourseController()
        self.assertIs(c.decide(self.snapshot(video_tab_token='video'), 0).action, Action.OPEN_VIDEO_TAB)
        self.assertIs(CourseController().decide(self.snapshot(page_kind='empty'), 0).action, Action.LEGACY_PAGE)


class TextPageQuizTabWorkerTests(unittest.TestCase):
    def setUp(self):
        self.w = worker()
        self.w._browser_reader = Mock()
        self.w.settings.save_debug_frames = False
        self.w._log = Mock(); self.w._status = Mock()
        self.w._activate_accessible = Mock(return_value=True)
        self.w._grab = Mock(return_value=object())
        self.w._scan = Mock(return_value=SimpleNamespace(exam=SimpleNamespace(detected=False)))
        self.w._handle_exam = Mock()
        self.s = CourseSnapshot('course:case@0', page_kind='unknown', quiz_tab_token='current-quiz')
        self.tick(0)

    def tick(self, now):
        with patch('coursebot.automation.time.monotonic', return_value=now):
            return self.w._accessible_video_tick(self.s)

    def test_pending_submission_without_result_preserves_page_and_transaction(self):
        p = self.w._exam_progress = ExamProgress(scope='course:case', submission_pending=True)
        self.tick(4)
        self.w._activate_accessible.assert_not_called()
        self.w._handle_exam.assert_not_called()
        self.assertTrue(p.submission_pending)
        self.w._scan.assert_called_once_with(self.w._grab.return_value, track_time=False)

    def test_pending_submission_routes_fresh_confirmation_to_same_transaction(self):
        p = self.w._exam_progress = ExamProgress(scope='course:case', submission_pending=True)
        self.w._scan.return_value.exam.detected = True
        self.tick(4)
        self.w._activate_accessible.assert_not_called()
        self.w._handle_exam.assert_called_once_with(self.w._scan.return_value,
                                                    self.w._grab.return_value, _progress=p)

    def test_pending_other_chapter_does_not_block_current_quiz_tab(self):
        self.w._exam_progress = ExamProgress(scope='course:other', submission_pending=True)
        self.tick(4)
        self.w._activate_accessible.assert_called_once_with('current-quiz',
            '正文无播放器，先进入本节测验标签核验')
        self.w._scan.assert_not_called()

    def test_uncertain_dispatched_tab_counts_cooldown_and_two_attempt_limit(self):
        self.w._activate_accessible.return_value = False
        self.w._last_accessible_action_attempted = True
        self.tick(4); self.tick(5); self.tick(13)
        self.assertEqual(self.w._activate_accessible.call_count, 1)
        self.tick(14)
        self.assertEqual(self.w._activate_accessible.call_count, 2)
        with self.assertRaisesRegex(NavigationFailed, '两次操作'):
            self.tick(24)
        self.assertEqual(self.w._activate_accessible.call_count, 2)

    def test_preflight_failure_without_input_does_not_consume_tab_attempt(self):
        self.w._activate_accessible.return_value = False
        self.w._last_accessible_action_attempted = False
        self.tick(4); self.tick(5)
        self.assertEqual(self.w._course_controller.tab_attempts, 0)
        self.assertEqual(self.w._activate_accessible.call_count, 2)


if __name__ == '__main__':
    unittest.main()
