"""判断答案文字完成全卷批改，已判对题固定，多选仍独立推进。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from coursebot.automation import AutomationWorker, ExamProgress
from coursebot.vision import ExamFeedback, read_exam_feedback
from test_exam_enumeration import four
from test_exam_recovery import line, page, question, worker


def reviewed_page():
    multi = four(1); multi.kind = '多选题'
    multi.start = line('1【多选题】多选题干', 100, 100)
    for option in multi.options: option.selected = option.letter in 'ABD'
    judged = question('2', 'B'); judged.kind = '判断题'; judged.native_key = 'question2'
    judged.start = line('2【判断题】判断题干', 100, 500)
    judged.options[0].text = '对'; judged.options[1].text = '错'
    view = page([multi, judged], total=2)
    view.exam.review = view.exam.retry_required = True
    view.lines = [line('我的答案：ABD', 180, 380), line('我的答案：错', 180, 820)]
    image = np.full((1000, 1400, 3), 255, np.uint8)
    cv2.circle(image, (900, 393), 8, (0, 165, 255), -1)
    cv2.circle(image, (900, 833), 8, (0, 200, 0), -1)
    view.exam.feedback = read_exam_feedback(image, view.lines, view.exam.questions, view.width)
    return view, multi, judged


class JudgmentReviewWorkerTests(unittest.TestCase):
    def test_label_feedback_completes_full_review_and_keeps_correct_question_fixed(self):
        view, multi, judged = reviewed_page()
        w, frame = worker(view); w.settings.exam_enumerate_wrong = True
        progress = ExamProgress()
        progress.memory.observe(ExamFeedback(multi, ['A', 'D'], 'partial'))

        def select(q, letters):
            for option in q.options: option.selected = option.letter in letters
            return True

        w._select_exam_options = Mock(side_effect=select)
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(progress.review_feedback['2'], (('B',), 'correct'))
        self.assertEqual(progress.memory.confirmed(judged), ['B'])
        self.assertEqual(w._select_exam_options.call_count, 1)
        self.assertEqual(w._select_exam_options.call_args.args[0].number, '1')
        self.assertEqual(w._select_exam_options.call_args.args[1], list('ABCD'))
        w.llm.solve.assert_not_called(); w._submit_exam.assert_called_once()

    def test_diagnostic_eligibility_rejects_missing_answer_despite_complete_question(self):
        q = question('2', 'B'); q.kind = '判断题'
        self.assertFalse(AutomationWorker._exam_feedback_eligible(ExamFeedback(q, [], 'correct')))
        self.assertFalse(AutomationWorker._exam_feedback_eligible(ExamFeedback(q, ['A', 'B'], 'correct')))
        self.assertFalse(AutomationWorker._exam_feedback_eligible(ExamFeedback(q, ['Z'], 'correct')))
        self.assertFalse(AutomationWorker._exam_feedback_eligible(ExamFeedback(q, ['B'], 'unknown')))
        self.assertTrue(AutomationWorker._exam_feedback_eligible(ExamFeedback(q, ['B'], 'correct')))


if __name__ == '__main__': unittest.main()
