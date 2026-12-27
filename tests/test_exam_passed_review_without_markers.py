"""通过后的只读批改页可能隐藏选项且没有任务点标记；须整页核验或目录完成标记支持。"""
from unittest.mock import Mock
import unittest

import cv2
import numpy as np

from coursebot.automation import AutomationWorker, ExamProgress, NavigationFailed
from coursebot.course_state import CourseSnapshot
from coursebot.vision import ExamFeedback, SectionRow, mark_completed_sections
from test_exam_recovery import line, page, question, worker


def review_question(number, kind='单选题'):
    q = question(number)
    q.kind = kind
    q.options = []
    q.complete = False
    q.native_key = f'question{number}'
    return q


def reviewed_view(entries, total=None, *, sections=None, current_idx=None):
    questions = [review_question(number, kind) for number, kind, _answer, _verdict in entries]
    view = page(questions, total=total, result=True)
    view.exam.review = True
    view.exam.passed = False
    view.exam.submit = None
    view.exam.feedback = [
        ExamFeedback(q, list(answer), verdict, 'green-mark' if verdict == 'correct' else 'actual-mark')
        for q, (_number, _kind, answer, verdict) in zip(questions, entries)
    ]
    if sections is not None:
        view.sections = sections
        view.current_idx = current_idx if current_idx is not None else 0
        view.current_evidence = 'highlight:0.92'
    return view


def current_section(completed=True, pending=0):
    return [SectionRow('1.11.2', '气象灾害', line('1.11.2 气象灾害', 2123, 545), 3,
                       completed=completed, pending_tasks=pending)]


def partial_review_pages():
    section = current_section()
    top = reviewed_view([('1', '单选题', ['C'], 'correct')], total=5,
                        sections=section, current_idx=0)
    middle = reviewed_view([
        ('2', '多选题', ['A', 'B'], 'correct'),
        ('3', '单选题', ['B'], 'correct'),
    ], sections=section, current_idx=0)
    bottom = reviewed_view([
        ('4', '多选题', ['A', 'B'], 'partial'),
        ('5', '判断题', [], 'correct'),
    ], sections=section, current_idx=0)
    return top, middle, bottom


def partial_review_snapshot():
    return review_snapshot(diagnostics=dict(
        exam_compound_detected=False, exam_structure_complete=False,
        quiz_submit_candidates=0,
    ))


def review_snapshot(**changes):
    fields = dict(
        page_key='course:chapter@1', complete=True, page_kind='quiz',
        quiz_completed=None, pending=[], next_token='next', next_label='下一节',
        diagnostics=dict(
            exam_compound_detected=False, exam_structure_complete=True,
            exam_top_level_total=5,
            exam_expected_question_keys=['1', '2', '3', '4', '5'],
            quiz_submit_candidates=0,
        ),
    )
    fields.update(changes)
    return CourseSnapshot(**fields)


def five_review_pages(verdicts=None):
    verdicts = verdicts or {}
    value = lambda number: verdicts.get(number, 'correct')
    top = reviewed_view([('1', '单选题', ['C'], value('1'))], total=5)
    middle = reviewed_view([
        ('2', '多选题', list('ABCDEF'), value('2')),
        ('3', '多选题', list('ABCDEF'), value('3')),
    ], total=None)
    bottom = reviewed_view([
        ('4', '判断题', [], value('4')),
        ('5', '判断题', [], value('5')),
    ], total=None)
    return top, middle, bottom


class PassedReviewWithoutMarkersTests(unittest.TestCase):
    def test_pending_recovery_confirms_all_correct_review_without_task_marker(self):
        top, middle, bottom = five_review_pages()
        w, frame = worker(bottom)
        w._browser_reader = Mock()
        w._browser_reader.read.return_value = review_snapshot()
        w._course_controller.page_key = 'course:chapter@1'
        w._scan.side_effect = [top, middle, bottom] * 4
        w._select_exam_options = Mock()
        progress = ExamProgress(scope='course:chapter', initialized=True, total=5,
                                submission_pending=True, in_retry=True, confirmation_sent=True)
        self.assertTrue(w._handle_exam(bottom, frame, _progress=progress))
        self.assertTrue(w._chapter_quiz_done)
        self.assertFalse(progress.submission_pending)
        self.assertTrue(bottom.exam.passed)
        self.assertEqual(bottom.exam.result_evidence, 'all-graded-questions-correct')
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_incorrect_or_unreadable_review_never_confirms_passed(self):
        for verdict in ('wrong', 'unknown', 'partial'):
            with self.subTest(verdict=verdict):
                top, middle, bottom = five_review_pages({'5': verdict})
                w, frame = worker(bottom)
                w._browser_reader = Mock()
                w._browser_reader.read.return_value = review_snapshot()
                w._course_controller.page_key = 'course:chapter@1'
                w._scan.side_effect = [top, middle, bottom] * 4
                progress = ExamProgress(scope='course:chapter', initialized=True, total=5)
                with self.assertRaisesRegex(NavigationFailed, '批改仍未读齐'):
                    w._collect_exam_review(progress)
                self.assertFalse(progress.review_all_correct)
                self.assertFalse(bottom.exam.passed)

    def test_pending_recovery_with_visible_submit_confirms_without_resubmitting(self):
        top, middle, bottom = five_review_pages()
        for page_view in (top, middle, bottom):
            page_view.exam.submit = line('提交', 700, 900)
        w, frame = worker(bottom)
        w._browser_reader = Mock()
        w._browser_reader.read.return_value = review_snapshot(quiz_submit_token='submit')
        w._course_controller.page_key = 'course:chapter@1'
        w._scan.side_effect = [top, middle, bottom] * 4
        w._select_exam_options = Mock()
        progress = ExamProgress(scope='course:chapter', initialized=True, total=5,
                                submission_pending=True, in_retry=True, confirmation_sent=True)
        self.assertTrue(w._handle_exam(bottom, frame, _progress=progress))
        self.assertTrue(w._chapter_quiz_done)
        self.assertFalse(progress.submission_pending)
        self.assertEqual(progress.pending_recovery_attempts, 0)
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_native_incomplete_or_false_rejects_all_correct_review(self):
        cases = [
            review_snapshot(complete=False),
            review_snapshot(quiz_completed=False),
            review_snapshot(diagnostics=dict(exam_compound_detected=False)),
        ]
        for snapshot in cases:
            with self.subTest(snapshot=snapshot):
                view = reviewed_view([('1', '单选题', ['C'], 'correct')], total=1)
                progress = ExamProgress(scope='course:chapter', initialized=True, total=1,
                                        review_all_correct=True,
                                        review_all_correct_numbers=('1',))
                w, frame = worker(view)
                w._browser_reader = Mock()
                w._browser_reader.read.return_value = snapshot
                w._course_controller.page_key = 'course:chapter@1'
                self.assertFalse(w._confirm_review_all_correct(view, frame, progress, scanned=True))
                self.assertFalse(view.exam.passed)

    def test_retry_submit_accepts_all_correct_review_without_marker(self):
        form = page([question('1', 'A')], total=5)
        form.exam.submit = line('提交', 700, 900)
        result = reviewed_view([
            ('4', '判断题', [], 'correct'),
            ('5', '判断题', [], 'correct'),
        ], total=None)
        w, frame = worker(result)
        w._browser_reader = Mock()
        w._browser_reader.read.return_value = review_snapshot()
        w._course_controller.page_key = 'course:chapter@1'
        w._click_line = Mock()
        w._select_exam_options = Mock()
        progress = ExamProgress(scope='course:chapter', initialized=True, total=5)
        def collect(observer):
            observer.review_all_correct = True
            observer.review_all_correct_numbers = ('1', '2', '3', '4', '5')
            return frame, result, True
        w._collect_exam_review = Mock(side_effect=collect)
        _, observed = AutomationWorker._submit_exam(w, form, frame,
                                     previous_feedback=(('5', ('A',), 'wrong'),),
                                     progress=progress)
        self.assertTrue(observed.exam.passed)
        self.assertEqual(observed.exam.result_evidence, 'all-graded-questions-correct')
        w._click_line.assert_called_once()
        w._collect_exam_review.assert_called_once()
        w.llm.solve.assert_not_called()
        w._select_exam_options.assert_not_called()

    def test_partial_credit_review_with_completed_current_section_confirms(self):
        top, middle, bottom = partial_review_pages()
        w, frame = worker(bottom)
        w._browser_reader = Mock()
        w._browser_reader.read.return_value = partial_review_snapshot()
        w._course_controller.page_key = 'course:chapter@1'
        w._scan.side_effect = [top, middle, bottom] * 4
        w._select_exam_options = Mock()
        progress = ExamProgress(scope='course:chapter', initialized=True, total=5,
                                submission_pending=True, in_retry=True, confirmation_sent=True)
        self.assertTrue(w._handle_exam(bottom, frame, _progress=progress))
        self.assertTrue(w._chapter_quiz_done)
        self.assertFalse(progress.submission_pending)
        self.assertTrue(bottom.exam.passed)
        self.assertEqual(bottom.exam.result_evidence, 'completed-section-full-review')
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_completed_section_with_visible_submit_confirms_without_resubmitting(self):
        top, middle, bottom = partial_review_pages()
        for page_view in (top, middle, bottom):
            page_view.exam.submit = line('提交', 700, 900)
        w, frame = worker(bottom)
        w._browser_reader = Mock()
        w._browser_reader.read.return_value = review_snapshot(
            quiz_submit_token='submit',
            diagnostics=dict(exam_compound_detected=False, exam_structure_complete=False,
                             quiz_submit_candidates=1))
        w._course_controller.page_key = 'course:chapter@1'
        w._scan.side_effect = [top, top, middle, bottom]
        w._select_exam_options = Mock()
        progress = ExamProgress(scope='course:chapter', initialized=True, total=5)
        self.assertTrue(w._handle_exam(bottom, frame, _progress=progress))
        self.assertTrue(w._chapter_quiz_done)
        self.assertTrue(bottom.exam.passed)
        self.assertEqual(bottom.exam.result_evidence, 'completed-section-full-review')
        w._submit_exam.assert_not_called()
        w._select_exam_options.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_completed_section_never_confirms_failed_incomplete_or_unhighlighted_review(self):
        for change in ('retry', 'missing', 'unhighlighted', 'not_completed'):
            with self.subTest(change=change):
                top, middle, bottom = partial_review_pages()
                if change == 'retry':
                    bottom.exam.retry_required = True
                elif change == 'missing':
                    middle = reviewed_view([
                        ('2', '多选题', ['A', 'B'], 'correct'),
                    ], sections=current_section(), current_idx=0)
                elif change == 'unhighlighted':
                    for page_view in (top, middle, bottom):
                        page_view.current_evidence = 'previous:unknown'
                elif change == 'not_completed':
                    for page_view in (top, middle, bottom):
                        page_view.sections = current_section(completed=False, pending=2)
                w, frame = worker(bottom)
                w._browser_reader = Mock()
                w._browser_reader.read.return_value = partial_review_snapshot()
                w._course_controller.page_key = 'course:chapter@1'
                w._scan.side_effect = [top, middle, bottom] * 4
                progress = ExamProgress(scope='course:chapter', initialized=True, total=5)
                with self.assertRaisesRegex(NavigationFailed, '批改仍未读齐'):
                    w._collect_exam_review(progress)
                self.assertFalse(progress.review_section_completed)
                self.assertFalse(bottom.exam.passed)


class SectionCheckVisionTests(unittest.TestCase):
    def test_small_green_check_marks_current_section_completed(self):
        image = np.full((1528, 2560, 3), 255, np.uint8)
        row = SectionRow('1.11.2', '气象灾害', line('1.11.2 气象灾害', 2123, 545), 3)
        green = (49, 221, 179)
        cv2.line(image, (2496, 554), (2503, 559), green, 2)
        cv2.line(image, (2503, 559), (2509, 548), green, 2)
        mark_completed_sections(image, [row])
        self.assertTrue(row.completed)
        self.assertEqual(row.pending_tasks, 0)

    def test_blank_right_edge_remains_incomplete(self):
        image = np.full((1528, 2560, 3), 255, np.uint8)
        row = SectionRow('1.11.2', '气象灾害', line('1.11.2 气象灾害', 2123, 545), 3)
        mark_completed_sections(image, [row])
        self.assertFalse(row.completed)


if __name__ == '__main__':
    unittest.main()
