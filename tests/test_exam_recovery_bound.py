"""跨外层恢复保留无进展预算，不能将局部停止重新变成全卷空滚。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import ExamProgress, ExamRecoveryWait, NavigationFailed
from coursebot.llm import LLMError
from test_exam_recovery import page, question, worker


class ExamRecoveryBoundTests(unittest.TestCase):
    def fixture(self):
        q = question('4'); q.complete = False
        view = page([q], total=4)
        w, frame = worker(view)
        w.settings.exam_enumerate_wrong = True
        p = ExamProgress(total=4, answered={'1': {'A'}, '2': {'A', 'B'}, '3': {'B'}})
        return w, frame, view, p

    def test_outer_retry_cannot_restart_same_incomplete_bottom_forever(self):
        w, frame, view, p = self.fixture()
        with self.assertRaisesRegex(ExamRecoveryWait, '微调两次'):
            w._handle_exam(view, frame, _progress=p)
        w._refresh_geometry = Mock()
        w._reset_after_focus_wait()
        with self.assertRaisesRegex(NavigationFailed, '已停止自动滚动'):
            w._handle_exam(view, frame, _progress=p)
        self.assertEqual(p.recovery_attempts, 2)
        self.assertEqual(sum(bool(c.kwargs.get('up')) for c in w._scroll_exam.call_args_list), 2)
        self.assertEqual(w._scroll_exam_to_top.call_count, 2)
        self.assertEqual(p.answered, {'1': {'A'}, '2': {'A', 'B'}, '3': {'B'}})
        w._submit_exam.assert_not_called(); w.llm.solve.assert_not_called()

    def test_new_verified_answer_resets_the_budget_but_identical_error_does_not(self):
        w, frame, view, p = self.fixture()
        p.answered.pop('3')
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        p.answered['3'] = {'B'}
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        self.assertEqual(p.recovery_attempts, 1)
        with self.assertRaises(NavigationFailed): w._handle_exam(view, frame, _progress=p)
        w._submit_exam.assert_not_called()

    def test_new_platform_feedback_allows_recovery_without_spending_an_attempt(self):
        w, frame, view, p = self.fixture()
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        p.review_feedback['1'] = (('A',), 'correct')
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        self.assertEqual(p.recovery_attempts, 1)
        with self.assertRaises(NavigationFailed): w._handle_exam(view, frame, _progress=p)

    def test_unknown_submission_waits_boundedly_without_answer_scan_or_resubmit(self):
        view = page([], total=4)
        w, frame = worker(view); w.settings.exam_enumerate_wrong = True
        p = ExamProgress(total=4, initialized=True, submission_pending=True)
        for _ in range(2):
            with self.assertRaisesRegex(ExamRecoveryWait, '上次提交结果尚未确认'):
                w._handle_exam(view, frame, _progress=p)
        with self.assertRaisesRegex(NavigationFailed, '已保留 pending 并停止恢复'):
            w._handle_exam(view, frame, _progress=p)
        self.assertTrue(p.submission_pending)
        self.assertEqual(p.recovery_attempts, 0)
        self.assertEqual(p.pending_recovery_attempts, 3)
        w._scroll_exam_to_top.assert_not_called(); w._scroll_exam.assert_not_called()
        w._submit_exam.assert_not_called(); w.llm.solve.assert_not_called()

    def test_missing_submit_also_stops_across_outer_recovery(self):
        view = page([], total=4); view.exam.submit = None
        w, frame = worker(view); w.settings.exam_enumerate_wrong = True
        p = ExamProgress(total=4)
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        with self.assertRaisesRegex(NavigationFailed, '已停止自动滚动'):
            w._handle_exam(view, frame, _progress=p)
        w._submit_exam.assert_not_called()

    def test_choice_oscillation_on_already_answered_question_is_not_new_progress(self):
        w, frame, view, p = self.fixture()
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        p.answered['1'] = {'B'}
        with self.assertRaisesRegex(NavigationFailed, '已停止自动滚动'):
            w._handle_exam(view, frame, _progress=p)
        self.assertEqual(p.recovery_attempts, 2)

    def test_new_partial_multiselect_group_resets_budget_once_but_old_group_cannot(self):
        w, frame, view, p = self.fixture()
        p.review_feedback['2'] = (('A', 'B'), 'partial')
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        p.review_feedback['2'] = (('A', 'C'), 'partial')
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=p)
        self.assertEqual(p.recovery_attempts, 1)
        p.review_feedback['2'] = (('A', 'B'), 'partial')
        with self.assertRaisesRegex(NavigationFailed, '已停止自动滚动'):
            w._handle_exam(view, frame, _progress=p)
        w._submit_exam.assert_not_called()

    def test_model_wait_does_not_spend_scan_recovery_budget(self):
        view = page([question('1')], total=1)
        w, frame = worker(view); w.settings.exam_enumerate_wrong = True
        w.llm.solve.side_effect = LLMError('model unavailable')
        p = ExamProgress(total=1)
        for _ in range(4):
            with self.assertRaises(ExamRecoveryWait) as caught:
                w._handle_exam(view, frame, _progress=p)
            self.assertTrue(caught.exception.model_retry)
        self.assertEqual(p.recovery_attempts, 0)
        w._submit_exam.assert_not_called()


if __name__ == '__main__': unittest.main()
