"""确认框恢复属于同一提交事务；未知结果有界等待且不改选/重交。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import AutomationWorker, ExamProgress, ExamRecoveryWait, NavigationFailed
from test_exam_recovery import line, page, question, worker


def pending_fixture(*, pending=False, button=True):
    dialog = page([], total=1)
    dialog.exam.confirm = True
    dialog.exam.confirm_submit = line('提交', 750, 600) if button else None
    dialog.exam.cancel = line('取消', 550, 600)
    w, frame = worker(dialog)
    w.settings.exam_enumerate_wrong = True
    w._click_line = Mock()
    w._select_exam_options = Mock()
    p = ExamProgress(total=1, initialized=True, scope='course:chapter',
                     submission_pending=pending, answered={'1': {'A'}})
    return w, frame, dialog, p


class ExamPendingConfirmationTests(unittest.TestCase):
    def test_initial_modal_inherits_pending_and_same_progress_without_body_submit(self):
        w, frame, dialog, p = pending_fixture()
        slow = page([], total=1)
        w._scan.return_value = slow
        actual_confirm = w._confirm_exam
        w._confirm_exam = Mock(wraps=actual_confirm)
        with self.assertRaisesRegex(ExamRecoveryWait, '上次提交结果尚未确认'):
            w._handle_exam(dialog, frame, _progress=p)
        w._confirm_exam.assert_called_once_with(dialog, progress=p)
        self.assertTrue(p.submission_pending)
        self.assertTrue(p.confirmation_sent)
        self.assertEqual(p.pending_recovery_attempts, 1)
        self.assertEqual(p.answered, {'1': {'A'}})
        w._click_line.assert_called_once()
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        w._scroll_exam_to_top.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_modal_found_after_initial_scan_is_funnelled_into_pending_transaction(self):
        w, frame, dialog, p = pending_fixture()
        ordinary = page([], total=1)
        done = page([], total=1, result=True)
        w._scan.side_effect = [dialog, done]
        actual_confirm = w._confirm_exam
        w._confirm_exam = Mock(wraps=actual_confirm)
        self.assertTrue(w._handle_exam(ordinary, frame, _progress=p))
        w._confirm_exam.assert_called_once_with(dialog, progress=p)
        self.assertTrue(p.confirmation_sent)
        self.assertFalse(p.submission_pending)
        w._click_line.assert_called_once()
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_same_confirm_after_click_is_observed_only_then_stops_preserving_pending(self):
        w, frame, dialog, p = pending_fixture()
        for _ in range(2):
            with self.assertRaises(ExamRecoveryWait):
                w._handle_exam(dialog, frame, _progress=p)
        with self.assertRaisesRegex(NavigationFailed, '已保留 pending 并停止恢复'):
            w._handle_exam(dialog, frame, _progress=p)
        self.assertTrue(p.submission_pending)
        self.assertTrue(p.confirmation_sent)
        self.assertEqual(p.pending_recovery_attempts, 3)
        w._click_line.assert_called_once()
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        self.assertEqual(w._save_debug.call_args.args[-1], 'exam_pending_recovery_stalled')

    def test_missing_confirmation_button_stops_with_pending_without_guessing(self):
        w, frame, dialog, p = pending_fixture(button=False)
        for _ in range(2):
            with self.assertRaisesRegex(ExamRecoveryWait, '确认弹窗中未找到提交按钮'):
                w._handle_exam(dialog, frame, _progress=p)
        with self.assertRaisesRegex(NavigationFailed, '已保留 pending 并停止恢复'):
            w._handle_exam(dialog, frame, _progress=p)
        self.assertTrue(p.submission_pending)
        self.assertFalse(p.confirmation_sent)
        self.assertEqual(p.pending_recovery_attempts, 3)
        self.assertEqual(p.answered, {'1': {'A'}})
        w._click_line.assert_not_called()
        w._submit_exam.assert_not_called()
        w._scroll_exam_to_top.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_confirmation_progress_resets_pending_budget_once(self):
        w, frame, dialog, p = pending_fixture(pending=True, button=False)
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(dialog, frame, _progress=p)
        self.assertEqual(p.pending_recovery_attempts, 1)
        dialog.exam.confirm_submit = line('提交', 750, 600)
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(dialog, frame, _progress=p)
        self.assertEqual(p.pending_recovery_attempts, 1)
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(dialog, frame, _progress=p)
        self.assertEqual(p.pending_recovery_attempts, 2)
        with self.assertRaises(NavigationFailed):
            w._handle_exam(dialog, frame, _progress=p)
        w._click_line.assert_called_once()

    def test_new_feedback_resets_budget_once_but_old_feedback_does_not(self):
        w, frame, _dialog, p = pending_fixture(pending=True)
        ordinary = page([], total=1)
        p.review_feedback['1'] = (('A',), 'wrong')
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(ordinary, frame, _progress=p)
        p.review_feedback['1'] = (('B',), 'wrong')
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(ordinary, frame, _progress=p)
        self.assertEqual(p.pending_recovery_attempts, 1)
        p.review_feedback['1'] = (('A',), 'wrong')
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(ordinary, frame, _progress=p)
        self.assertEqual(p.pending_recovery_attempts, 2)
        with self.assertRaises(NavigationFailed):
            w._handle_exam(ordinary, frame, _progress=p)
        self.assertTrue(p.submission_pending)
        w._click_line.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_changed_error_text_does_not_reset_pending_budget(self):
        w, frame, dialog, p = pending_fixture(pending=True, button=False)
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(dialog, frame, _progress=p)
        ordinary = page([], total=1)
        with self.assertRaisesRegex(ExamRecoveryWait, '上次提交结果尚未确认'):
            w._handle_exam(ordinary, frame, _progress=p)
        self.assertEqual(p.pending_recovery_attempts, 2)
        with self.assertRaises(NavigationFailed):
            w._handle_exam(dialog, frame, _progress=p)
        self.assertTrue(p.submission_pending)
        w._submit_exam.assert_not_called()

    def test_wait_log_is_deduplicated_by_scope_and_pending_phase(self):
        w, _frame, _dialog, p = pending_fixture(pending=True)
        w._exam_progress = p
        w._reset_after_focus_wait = Mock()
        error = ExamRecoveryWait('相同平台等待说明')
        w._wait_exam_recovery(error)
        w._wait_exam_recovery(error)
        self.assertEqual(w._log.call_count, 1)
        p.scope = 'course:next-chapter'
        w._wait_exam_recovery(error)
        self.assertEqual(w._log.call_count, 2)
        p.confirmation_sent = True
        w._wait_exam_recovery(error)
        w._wait_exam_recovery(error)
        self.assertEqual(w._log.call_count, 3)
        self.assertEqual(w._last_exam_wait, ('course:next-chapter', 'confirmation-sent', str(error)))
        w._click_line.assert_not_called()

    def test_direct_submission_cannot_bypass_existing_pending(self):
        w, frame, _dialog, p = pending_fixture(pending=True)
        p.pending_recovery_attempts = 2
        with self.assertRaisesRegex(NavigationFailed, '未重复提交正文'):
            AutomationWorker._submit_exam(w, page([question('1', 'A')], total=1), frame, progress=p)
        self.assertTrue(p.submission_pending)
        self.assertEqual(p.pending_recovery_attempts, 2)
        w._click_line.assert_not_called()

    def test_fresh_authorized_submission_starts_a_new_pending_budget(self):
        w, frame, _dialog, p = pending_fixture()
        p.pending_recovery_attempts = 2
        p.pending_recovery_phase = 'confirmation-sent'
        p.pending_recovery_feedback.add(('1', ('A',), 'wrong'))
        w._scan.return_value = page([], total=1, result=True)
        AutomationWorker._submit_exam(w, page([question('1', 'A')], total=1), frame, progress=p)
        self.assertEqual(p.pending_recovery_attempts, 0)
        self.assertEqual(p.pending_recovery_phase, '')
        self.assertEqual(p.pending_recovery_feedback, set())
        w._click_line.assert_called_once()


if __name__ == '__main__':
    unittest.main()
