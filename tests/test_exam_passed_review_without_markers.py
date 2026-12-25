"""通过后的只读批改页可能隐藏选项且没有任务点标记；仅整页逐题判对才可确认。"""
from unittest.mock import Mock
import unittest

from coursebot.automation import AutomationWorker, ExamProgress, NavigationFailed
from coursebot.course_state import CourseSnapshot
from coursebot.vision import ExamFeedback
from test_exam_recovery import line, page, question, worker


def review_question(number, kind='单选题'):
    q = question(number)
    q.kind = kind
    q.options = []
    q.complete = False
    q.native_key = f'question{number}'
    return q


def reviewed_view(entries, total=None):
    questions = [review_question(number, kind) for number, kind, _answer, _verdict in entries]
    view = page(questions, total=total, result=True)
    view.exam.review = True
    view.exam.passed = False
    view.exam.submit = None
    view.exam.feedback = [
        ExamFeedback(q, list(answer), verdict, 'green-mark' if verdict == 'correct' else 'actual-mark')
        for q, (_number, _kind, answer, verdict) in zip(questions, entries)
    ]
    return view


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

    def test_native_incomplete_false_or_submit_page_rejects_all_correct_review(self):
        cases = [
            review_snapshot(complete=False),
            review_snapshot(quiz_completed=False),
            review_snapshot(quiz_submit_token='submit'),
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


if __name__ == '__main__':
    unittest.main()
