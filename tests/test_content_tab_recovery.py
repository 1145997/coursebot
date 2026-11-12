"""真实学习知识入口与测验完成分别核验，不靠标签名推断内容或完成。"""
from dataclasses import asdict, replace
from unittest.mock import Mock, patch
import unittest

from coursebot.accessibility import AccessibilityActionError
from coursebot.automation import ContentTabProgress, ExamProgress, NavigationFailed, StopAutomation
from coursebot.course_state import CourseDocument, CourseSnapshot, CourseVideo, PendingChapter
from coursebot.vision import PageView
from test_exam_recovery import worker


def snapshot(*, key='course:chapter@1', kind='quiz', done=True, token='old:knowledge'):
    return CourseSnapshot(key, page_kind=kind, quiz_completed=done, quiz_tab_token='quiz',
        content_tab_token=token, content_tab_label='学习知识', content_tab_selected=False,
        pending=[PendingChapter('curchapter', '当前节', 'cur'), PendingChapter('curnext', '下一节', 'next')])


def setup(s=None):
    s = s or snapshot()
    w, frame = worker(PageView(1400, 1000, []))
    w._browser_reader = Mock()
    w._browser_reader.read.return_value = s
    w._activate_accessible = Mock(return_value=True)
    w._last_accessible_action_attempted = False
    w._navigate_footer = Mock()
    w._handle_exam = Mock()
    w._chapter_quiz_done = s.quiz_completed is True
    return w, frame


class ContentTabRecoveryTests(unittest.TestCase):
    def test_passed_quiz_with_current_pending_enters_only_real_knowledge_tab(self):
        s = snapshot(); before = asdict(s); w, _ = setup(s)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._open_accessible_pending(s))
        w._activate_accessible.assert_called_once_with('old:knowledge', '当前章节学习知识')
        self.assertEqual(asdict(s), before)
        self.assertTrue(w._chapter_quiz_done)
        self.assertEqual(w.sections_finished, 0)
        w._navigate_footer.assert_not_called(); w._handle_exam.assert_not_called()
        w._submit_exam.assert_not_called(); w.llm.solve.assert_not_called()

    def test_initial_unknown_knowledge_tab_is_not_guessed_as_video_or_completed(self):
        s = snapshot(key='course:chapter@0', kind='unknown', done=None); w, _ = setup(s)
        self.assertTrue(w._recover_accessible_content(s))
        self.assertEqual(s.videos, []); self.assertEqual(s.documents, [])
        self.assertIsNone(s.quiz_completed); self.assertEqual(len(s.pending), 2)
        w._activate_accessible.assert_called_once()
        w._navigate_footer.assert_not_called(); w._handle_exam.assert_not_called()

    def test_unpassed_quiz_or_unknown_without_real_entry_does_not_recover(self):
        for s in (snapshot(done=False), snapshot(done=None),
                  snapshot(kind='unknown', token='')):
            with self.subTest(kind=s.page_kind, done=s.quiz_completed):
                w, _ = setup(s)
                self.assertFalse(w._recover_accessible_content(s))
                w._browser_reader.read.assert_not_called(); w._activate_accessible.assert_not_called()

    def test_fresh_scope_or_card_change_revokes_old_entry(self):
        for key in ('other:chapter@1', 'course:other@1', 'course:chapter@0'):
            with self.subTest(key=key):
                s = snapshot(); w, _ = setup(s)
                w._browser_reader.read.return_value = snapshot(key=key, token='fresh:knowledge')
                self.assertTrue(w._recover_accessible_content(s))
                w._activate_accessible.assert_not_called()
                self.assertEqual(w._content_tab_progress, {})

    def test_fresh_generation_token_is_used_instead_of_old_snapshot_token(self):
        s = snapshot(); w, _ = setup(s)
        w._browser_reader.read.return_value = replace(s, content_tab_token='new:knowledge')
        self.assertTrue(w._recover_accessible_content(s))
        w._activate_accessible.assert_called_once_with('new:knowledge', '当前章节学习知识')

    def test_fresh_quiz_completion_survives_actual_same_chapter_card_change(self):
        s = snapshot(); w, _ = setup(s); w._chapter_quiz_done = False
        w._ensure_foreground = Mock(return_value=True)
        w._probe_accessible_popup = Mock(return_value=False)
        w._body_signature = (s.page_key, s.page_kind, 0, False, True, True)
        w._body_seen_at = w._body_changed_at = 90
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(s))
        self.assertTrue(w._chapter_quiz_done)
        self.assertEqual(w._course_controller.page_key, s.page_key)
        content = replace(s, page_key='course:chapter@0', page_kind='unknown', quiz_completed=None)
        w._body_signature = (content.page_key, content.page_kind, 0, False, True, True)
        with patch('coursebot.automation.time.monotonic', return_value=105):
            self.assertTrue(w._accessible_video_tick(content))
        self.assertTrue(w._chapter_quiz_done)
        self.assertEqual(w._course_controller.page_key, content.page_key)
        w._activate_accessible.assert_called_once()
        w._handle_exam.assert_not_called(); w._submit_exam.assert_not_called()

    def test_old_completed_snapshot_does_not_override_fresh_unpassed_quiz(self):
        s = snapshot(); w, _ = setup(s); w._chapter_quiz_done = False
        w._browser_reader.read.return_value = replace(s, quiz_completed=False)
        self.assertTrue(w._recover_accessible_content(s))
        self.assertFalse(w._chapter_quiz_done)
        w._activate_accessible.assert_not_called()

    def test_pending_submission_cannot_switch_content_or_cancel_transaction(self):
        s = snapshot(); w, _ = setup(s)
        p = ExamProgress(scope='course:chapter', submission_pending=True)
        w._exam_progress = p
        self.assertFalse(w._recover_accessible_content(s))
        self.assertTrue(p.submission_pending)
        w._browser_reader.read.assert_not_called(); w._activate_accessible.assert_not_called()

    def test_unknown_content_after_request_waits_bounded_without_returning_to_quiz(self):
        s = snapshot(); w, _ = setup(s)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._recover_accessible_content(s))
        loading = replace(s, page_key='course:chapter@0', page_kind='unknown',
                          quiz_completed=None, content_tab_selected=False)
        with patch('coursebot.automation.time.monotonic', return_value=129):
            self.assertTrue(w._recover_accessible_content(loading))
        with patch('coursebot.automation.time.monotonic', return_value=131):
            with self.assertRaisesRegex(NavigationFailed, '正文类型或任务仍未确认'):
                w._recover_accessible_content(loading)
        w._activate_accessible.assert_called_once()
        w._navigate_footer.assert_not_called(); w._handle_exam.assert_not_called()
        self.assertEqual(w._save_debug.call_args.args[-1], 'content_tab_unconfirmed')

    def test_action_attempted_then_error_is_preserved_and_never_repeated(self):
        s = snapshot(); w, _ = setup(s)
        def attempted(*args):
            w._last_accessible_action_attempted = True
            raise AccessibilityActionError('结果未知')
        w._activate_accessible.side_effect = attempted
        with patch('coursebot.automation.time.monotonic', return_value=100):
            with self.assertRaises(AccessibilityActionError):
                w._recover_accessible_content(s)
        self.assertTrue(w._content_tab_progress['course:chapter'].attempted)
        with patch('coursebot.automation.time.monotonic', return_value=101):
            self.assertTrue(w._recover_accessible_content(s))
        w._activate_accessible.assert_called_once()

    def test_definitely_unattempted_stale_actions_have_only_two_fresh_tries(self):
        s = snapshot(); w, _ = setup(s)
        w._activate_accessible.return_value = False
        for _ in range(2):
            self.assertTrue(w._recover_accessible_content(s))
        with self.assertRaisesRegex(NavigationFailed, '停止重复定位'):
            w._recover_accessible_content(s)
        self.assertEqual(w._activate_accessible.call_count, 2)

    def test_completed_quiz_after_knowledge_allows_one_bounded_return_to_reinventory(self):
        s = snapshot(key='course:chapter@0', kind='unknown', done=None)
        w, _ = setup(s)
        self.assertTrue(w._recover_accessible_content(s))
        content = replace(s, page_kind='video', videos=[CourseVideo('v', 1, True)])
        self.assertFalse(w._recover_accessible_content(content))
        w._chapter_quiz_done = True
        passed = snapshot(token='fresh:knowledge')
        w._browser_reader.read.return_value = passed
        self.assertTrue(w._recover_accessible_content(passed))
        self.assertEqual(w._activate_accessible.call_count, 2)
        self.assertFalse(w._recover_accessible_content(content))
        with self.assertRaisesRegex(NavigationFailed, '知识已重盘但本节仍有待办'):
            w._recover_accessible_content(passed)
        self.assertEqual(w._activate_accessible.call_count, 2)
        self.assertTrue(w._chapter_quiz_done)
        self.assertTrue(passed.pending)

    def test_main_loop_records_document_ready_before_delegating_document_flow(self):
        s = snapshot(key='course:chapter@0', kind='document', done=None)
        s.documents = [CourseDocument('doc', 1, completed=False)]
        w, _ = setup(s)
        w._content_tab_progress['course:chapter'] = ContentTabProgress('course:chapter@1', 90, 1, True)
        w._body_signature = (s.page_key, s.page_kind, 0, False, True, True)
        w._body_seen_at = w._body_changed_at = 90
        w._ensure_foreground = Mock(return_value=True)
        w._probe_accessible_popup = Mock(return_value=False)
        w._handle_accessible_document = Mock(return_value=True)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(s))
        self.assertTrue(w._content_tab_progress['course:chapter'].ready)
        w._handle_accessible_document.assert_called_once_with(s)
        self.assertFalse(s.documents[0].completed)
        w._activate_accessible.assert_not_called()

    def test_current_real_video_or_document_keeps_its_existing_completion_guard(self):
        for kind in ('video', 'document'):
            with self.subTest(kind=kind):
                s = snapshot(kind=kind)
                if kind == 'video': s.videos = [CourseVideo('v', 1, False)]
                else: s.documents = [CourseDocument('doc', 1, completed=False)]
                w, _ = setup(s)
                self.assertFalse(w._recover_accessible_content(s))
                self.assertTrue(s.navigation_block(True))
                w._activate_accessible.assert_not_called(); w._navigate_footer.assert_not_called()

    def test_dry_run_does_not_switch_content_tab(self):
        s = snapshot(); w, _ = setup(s); w.settings.dry_run = True
        with self.assertRaisesRegex(StopAutomation, ''):
            w._recover_accessible_content(s)
        w._activate_accessible.assert_not_called()


if __name__ == '__main__':
    unittest.main()
