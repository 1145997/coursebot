"""模型等待仅在新证据吻合时省略回顶，提交前仍须整卷核验。"""
from copy import deepcopy
import unittest
from unittest.mock import Mock

import numpy as np

from coursebot.automation import (ExamProgress, ExamRecoveryWait, ExamRoundRestart,
                                 StopAutomation)
from coursebot.capture import Frame
from coursebot.choice_strategy import ChoiceQuestion
from coursebot.course_state import CourseSnapshot, CourseVideo
from coursebot.exam_retry import question_identity
from coursebot.llm import LLMError
from test_exam_recovery import page, question, worker


def native_snapshot():
    def group(number, top):
        return dict(key=f'native-{number}', number=str(number), kind='单选题',
            bounds=(100, top, 1000, top + 430),
            stem_bounds=(100, top, 1000, top + 35),
            type_bounds=(100, top, 200, top + 28),
            option_bounds=(100, top + 70, 1000, top + 360),
            review_bounds=(100, top + 370, 1000, top + 430),
            choices=[dict(letter=letter, selected=False, offscreen=top < 0, enabled=True,
                bounds=(100, top + offset, 1000, top + offset + 40),
                control_bounds=(110, top + offset, 145, top + offset + 35))
                for letter, offset in [('A', 100), ('B', 180)]])
    return CourseSnapshot(page_key='course:chapter@quiz', page_kind='quiz',
        quiz_completed=False, quiz_submit_bounds=(700, 850, 830, 910),
        quiz_submit_enabled=True, quiz_submit_offscreen=False,
        quiz_question_controls=[group(1, -450), group(2, 200)])


def resume_fixture():
    q = question('2')
    q.native_key = 'native-2'
    view = page([q], total=2)
    w, frame = worker(view)
    w._refresh_geometry = Mock(return_value=False)
    w._window_dpi = 96
    snapshot = native_snapshot()
    context = w._exam_context_signature(snapshot, frame)
    progress = ExamProgress(total=2, initialized=True, answered={'1': {'A'}},
        model_resume_identity=question_identity(q), model_resume_context=context,
        model_wait_count=1)
    w._exam_progress = progress
    w._exam_scan_context = context
    return w, frame, view, snapshot, progress


class FastResumeEvidenceTests(unittest.TestCase):
    def test_matching_fresh_context_and_current_question_allow_resume(self):
        w, frame, view, snapshot, progress = resume_fixture()
        self.assertIsNotNone(progress.model_resume_context)
        w._exam_scan_context = w._exam_context_signature(deepcopy(snapshot), frame)
        self.assertTrue(w._can_resume_model_question(progress, view))

    def test_chapter_native_selection_and_option_geometry_changes_invalidate_resume(self):
        mutations = [
            ('chapter', lambda s: setattr(s, 'page_key', 'course:other@quiz')),
            ('body_revision', lambda s: setattr(s, 'page_key', 'course:chapter@new')),
            ('offscreen_selection', lambda s: s.quiz_question_controls[0]['choices'][0].update(selected=True)),
            ('current_selection', lambda s: s.quiz_question_controls[1]['choices'][0].update(selected=True)),
            ('question_key', lambda s: s.quiz_question_controls[1].update(key='replacement-question')),
            ('question_bounds', lambda s: s.quiz_question_controls[1].update(bounds=(100, 205, 1000, 635))),
            ('stem_bounds', lambda s: s.quiz_question_controls[1].update(stem_bounds=(100, 205, 1000, 240))),
            ('type_bounds', lambda s: s.quiz_question_controls[1].update(type_bounds=(100, 201, 200, 229))),
            ('option_bounds', lambda s: s.quiz_question_controls[1].update(option_bounds=(100, 280, 1000, 570))),
            ('review_bounds', lambda s: s.quiz_question_controls[1].update(review_bounds=(100, 575, 1000, 635))),
            ('choice_bounds', lambda s: s.quiz_question_controls[1]['choices'][0].update(bounds=(100, 305, 1000, 345))),
            ('control_bounds', lambda s: s.quiz_question_controls[1]['choices'][0].update(control_bounds=(115, 300, 150, 335))),
            ('control_offscreen', lambda s: s.quiz_question_controls[1]['choices'][0].update(offscreen=True)),
            ('control_enabled', lambda s: s.quiz_question_controls[1]['choices'][0].update(enabled=False)),
            ('submit_bounds', lambda s: setattr(s, 'quiz_submit_bounds', (710, 850, 840, 910))),
            ('submit_enabled', lambda s: setattr(s, 'quiz_submit_enabled', False)),
            ('submit_offscreen', lambda s: setattr(s, 'quiz_submit_offscreen', True)),
        ]
        for name, mutate in mutations:
            with self.subTest(change=name):
                w, frame, view, snapshot, progress = resume_fixture()
                mutate(snapshot)
                w._exam_scan_context = w._exam_context_signature(snapshot, frame)
                self.assertFalse(w._can_resume_model_question(progress, view))

    def test_incomplete_popup_completed_or_nonquiz_inventory_cannot_resume(self):
        mutations = [
            ('incomplete', lambda s: setattr(s, 'complete', False)),
            ('popup', lambda s: setattr(s, 'popup_quiz', True)),
            ('completed', lambda s: setattr(s, 'quiz_completed', True)),
            ('nonquiz', lambda s: setattr(s, 'page_kind', 'video')),
            ('video', lambda s: s.videos.append(CourseVideo('v1', 1, False))),
            ('missing_groups', lambda s: s.quiz_question_controls.clear()),
            ('missing_key', lambda s: s.quiz_question_controls[1].update(key='')),
            ('duplicate_key', lambda s: s.quiz_question_controls[1].update(key='native-1')),
            ('invalid_geometry', lambda s: s.quiz_question_controls[1].update(bounds=(0, 0, float('nan'), 600))),
            ('invalid_option_geometry', lambda s: s.quiz_question_controls[1].update(option_bounds=(0, 0, float('inf'), 600))),
        ]
        for name, mutate in mutations:
            with self.subTest(change=name):
                w, frame, view, snapshot, progress = resume_fixture()
                mutate(snapshot)
                w._exam_scan_context = w._exam_context_signature(snapshot, frame)
                self.assertIsNone(w._exam_scan_context)
                self.assertFalse(w._can_resume_model_question(progress, view))

    def test_dpi_foreground_generation_and_frame_geometry_changes_invalidate_resume(self):
        for change in ['dpi', 'focus', 'origin', 'size']:
            with self.subTest(change=change):
                w, frame, view, snapshot, progress = resume_fixture()
                if change == 'dpi':
                    w._window_dpi = 144
                elif change == 'focus':
                    w._focus_generation += 1
                elif change == 'origin':
                    frame = Frame(frame.image, 20, 10, frame.timestamp)
                else:
                    frame = Frame(np.zeros((1000, 1399, 3), np.uint8), 0, 0, frame.timestamp)
                w._exam_scan_context = w._exam_context_signature(snapshot, frame)
                self.assertFalse(w._can_resume_model_question(progress, view))

    def test_pending_failure_dialog_alert_and_incomplete_target_block_resume(self):
        for change in ['pending', 'failure', 'confirm', 'retry_dialog', 'alert',
                       'passed', 'incomplete_question', 'changed_option', 'missing_prior']:
            with self.subTest(change=change):
                w, _frame, view, _snapshot, progress = resume_fixture()
                if change == 'pending':
                    progress.submission_pending = True
                elif change == 'failure':
                    progress.failure_pending = True
                elif change in ['confirm', 'retry_dialog', 'passed']:
                    setattr(view.exam, change, True)
                elif change == 'alert':
                    view.exam.alert = '请完成所有题目'
                elif change == 'incomplete_question':
                    view.exam.questions[0].complete = False
                elif change == 'changed_option':
                    view.exam.questions[0].options[0].text = '不同选项'
                else:
                    progress.answered.clear()
                self.assertFalse(w._can_resume_model_question(progress, view))

    def test_failed_fresh_inventory_read_removes_old_scan_context(self):
        w, frame, view, snapshot, progress = resume_fixture()
        w._browser_reader = Mock()
        snapshot.complete = False
        w._browser_reader.read.return_value = snapshot
        w._restore_native_exam_context(frame, view)
        self.assertIsNone(w._exam_scan_context)
        self.assertFalse(w._can_resume_model_question(progress, view))

    def test_foreground_reset_preserves_answers_but_invalidates_resume_evidence(self):
        w, _frame, view, _snapshot, progress = resume_fixture()
        generation = w._focus_generation
        w._reset_after_focus_wait()
        self.assertEqual(w._focus_generation, generation + 1)
        self.assertEqual(progress.answered, {'1': {'A'}})
        self.assertEqual(progress.model_resume_identity, '')
        self.assertIsNone(progress.model_resume_context)
        self.assertFalse(w._can_resume_model_question(progress, view))


class ModelWaitBackoffTests(unittest.TestCase):
    def test_actual_model_failure_keeps_context_and_marks_only_model_recovery(self):
        w, frame, view, _snapshot, progress = resume_fixture()
        w.settings.exam_enumerate_wrong = True
        w._restore_native_exam_context = Mock(return_value=view)
        w.llm.solve.side_effect = LLMError('模型暂未返回有效答案')
        context = progress.model_resume_context
        with self.assertRaises(ExamRecoveryWait) as caught:
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertTrue(caught.exception.model_retry)
        self.assertEqual(progress.model_resume_context, context)
        self.assertEqual(progress.model_wait_count, 2)
        self.assertFalse(progress.failure_pending)
        self.assertEqual(progress.retry_attempts, 0)
        w._scroll_exam_to_top.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_model_wait_keeps_evidence_and_backs_off_3_6_12_15_seconds(self):
        w, _frame, _view, _snapshot, progress = resume_fixture()
        w._reset_after_focus_wait = Mock()
        saved_context = progress.model_resume_context
        for attempt, delay in [(1, 3), (2, 6), (3, 12), (4, 15), (20, 15)]:
            progress.model_wait_count = attempt
            w._force_full = False
            w._wait_exam_recovery(ExamRecoveryWait('等待模型', model_retry=True))
            self.assertEqual(w._sleep.call_args.args, (delay,))
            self.assertTrue(w._force_full)
        w._reset_after_focus_wait.assert_not_called()
        self.assertEqual(progress.model_resume_context, saved_context)
        self.assertEqual(progress.answered, {'1': {'A'}})

    def test_nonmodel_or_missing_context_wait_uses_full_recovery(self):
        for missing_context, model_retry in [(False, False), (True, True)]:
            with self.subTest(missing_context=missing_context, model_retry=model_retry):
                w, _frame, _view, _snapshot, progress = resume_fixture()
                if missing_context:
                    progress.model_resume_context = None
                w._reset_after_focus_wait = Mock()
                w._wait_exam_recovery(ExamRecoveryWait('等待重读', model_retry=model_retry))
                w._sleep.assert_called_once_with(15)
                w._reset_after_focus_wait.assert_called_once()

    def test_stop_interrupts_model_wait_without_reset_or_input(self):
        w, _frame, _view, _snapshot, _progress = resume_fixture()
        w._reset_after_focus_wait = Mock()
        w._sleep.side_effect = StopAutomation()
        with self.assertRaises(StopAutomation):
            w._wait_exam_recovery(ExamRecoveryWait('等待模型', model_retry=True))
        w._reset_after_focus_wait.assert_not_called()
        w._submit_exam.assert_not_called()


class ResumeSubmissionAuditTests(unittest.TestCase):
    @staticmethod
    def selected(target, letters):
        for option in target.options:
            option.selected = option.letter in letters
        return True

    def test_resume_reaches_bottom_but_cannot_submit_using_cached_answers(self):
        w, frame, view, _snapshot, progress = resume_fixture()
        w._restore_native_exam_context = Mock(return_value=view)
        w._select_exam_options = Mock(side_effect=self.selected)
        with self.assertRaises(ExamRoundRestart) as caught:
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertIs(caught.exception.progress, progress)
        self.assertEqual(progress.answered, {})
        self.assertFalse(progress.resume_full_audit)
        self.assertEqual(progress.model_resume_identity, '')
        self.assertIsNone(progress.model_resume_context)
        w._scroll_exam_to_top.assert_not_called()
        w._submit_exam.assert_not_called()
        w.llm.solve.assert_called_once()

    def test_pending_submission_takes_precedence_over_old_model_resume_context(self):
        w, frame, view, _snapshot, progress = resume_fixture()
        w.settings.exam_enumerate_wrong = True
        progress.submission_pending = True
        with self.assertRaises(ExamRecoveryWait) as caught:
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertFalse(caught.exception.model_retry)
        self.assertTrue(progress.submission_pending)
        self.assertEqual(progress.model_resume_identity, '')
        self.assertIsNone(progress.model_resume_context)
        w.llm.solve.assert_not_called()
        w._submit_exam.assert_not_called()
        w._scroll_exam_to_top.assert_not_called()

    def test_wrapper_rechecks_offscreen_question_before_actual_submission(self):
        w, frame, tail, _snapshot, progress = resume_fixture()
        first = question('1')  # 旧 answered 写着 A，最新全卷画面已没有选中。
        first.native_key = 'native-1'
        whole = page([first, tail.exam.questions[0]], total=2)
        progress.plans['1'] = ['A']
        progress.plan_questions['1'] = ChoiceQuestion.from_exam(first)
        events = []
        audited = [False]
        w._restore_native_exam_context = Mock(return_value=tail)

        def top():
            self.assertEqual(progress.answered, {})
            self.assertFalse(progress.resume_full_audit)
            audited[0] = True
            events.append('audit_top')
            return frame

        def scan(_frame):
            events.append('audit_scan' if audited[0] else 'resume_scan')
            return whole if audited[0] else tail

        def select(target, letters):
            if target.number == '1':
                self.assertTrue(audited[0])
                events.append('recheck_first')
            return self.selected(target, letters)

        def submit(_view, _frame, **_kwargs):
            self.assertTrue(audited[0])
            self.assertEqual(progress.answered, {'1': {'A'}, '2': {'A'}})
            self.assertIn('recheck_first', events)
            events.append('submit')
            return frame, page([], total=2, result=True)

        w._scroll_exam_to_top.side_effect = top
        w._scan.side_effect = scan
        w._select_exam_options = Mock(side_effect=select)
        w._submit_exam.side_effect = submit
        self.assertTrue(w._handle_exam(tail, frame, _progress=progress))
        w._scroll_exam_to_top.assert_called_once()
        w._submit_exam.assert_called_once()
        w.llm.solve.assert_called_once()
        self.assertLess(events.index('audit_top'), events.index('audit_scan'))
        self.assertLess(events.index('recheck_first'), events.index('submit'))


if __name__ == '__main__':
    unittest.main()
