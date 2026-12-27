"""整卷核验完成前的批改不得污染可用于改选的历史。"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from coursebot.automation import ExamProgress, NavigationFailed
from coursebot.exam_retry import question_identity
from coursebot.vision import (ExamFeedback, QuizOption, _question_starts,
                              read_exam_feedback)
from test_exam_recovery import line, page, question, worker


def reviewed(q, answer, verdict, total=1):
    view = page([q], total=total)
    view.exam.review = True
    view.exam.feedback = [ExamFeedback(q, list(answer), verdict, 'actual-mark')]
    return view


def judgment_review_fixture(second_header):
    starts = _question_starts([
        line('4【判断题】', 100, 200),
        line(second_header, 100, 500),
    ], 1400, 1000)
    anchor4 = line('我的答案：对', 100, 350, 200, 26)
    anchor5 = line('我的答案：对', 100, 650, 200, 26)
    image = np.full((1000, 1400, 3), 255, np.uint8)
    cv2.line(image, (905, anchor4.cy - 13), (930, anchor4.cy + 12), (0, 0, 255), 5)
    cv2.line(image, (930, anchor4.cy - 13), (905, anchor4.cy + 12), (0, 0, 255), 5)
    cv2.line(image, (900, anchor5.cy), (910, anchor5.cy + 10), (0, 180, 0), 4)
    cv2.line(image, (910, anchor5.cy + 10), (932, anchor5.cy - 14), (0, 180, 0), 4)
    for start in starts:
        start.complete = True
        start.options = [
            QuizOption('A', '对', line('对', 160, 300)),
            QuizOption('B', '错', line('错', 160, 380)),
        ]
    lines = [starts[0].start, anchor4,
             *([starts[1].start] if len(starts) > 1 else [line(second_header, 100, 500)]),
             anchor5]
    return image, lines, starts


class OcrQuestionHeaderFeedbackTests(unittest.TestCase):
    def test_header_missing_opening_bracket_still_binds_its_own_feedback(self):
        image, lines, starts = judgment_review_fixture('5判断题】')
        self.assertEqual([q.number for q in starts], ['4', '5'])
        self.assertEqual([q.kind for q in starts], ['判断题', '判断题'])
        feedback = read_exam_feedback(image, lines, starts, 1400)
        self.assertEqual([(f.question.number, f.answer, f.verdict) for f in feedback],
                         [('4', ['A'], 'wrong'), ('5', ['A'], 'correct')])

    def test_unparsed_following_question_card_is_not_reassigned_to_previous_question(self):
        image, lines, starts = judgment_review_fixture('5判断题')
        self.assertEqual([q.number for q in starts], ['4'])
        feedback = read_exam_feedback(image, lines, starts, 1400)
        self.assertEqual([(f.question.number, f.verdict) for f in feedback],
                         [('4', 'wrong')])


class ExamReviewCommitTests(unittest.TestCase):
    def test_actual_verdict_conflict_does_not_replace_confirmed_history(self):
        q = question('1'); q.native_key = 'question1'
        first = reviewed(q, 'A', 'wrong'); second = reviewed(q, 'A', 'correct')
        w, _ = worker(first); w._scan.side_effect = [first, second]
        p = ExamProgress(scope='course:chapter')
        p.memory.observe(ExamFeedback(q, ['B'], 'correct'))
        before = deepcopy(p.memory)
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(NavigationFailed, '同次盘点'):
                w._collect_exam_review(p)
        self.assertEqual(p.memory, before)
        self.assertEqual(p.review_items, {})

    def test_text_drift_keeps_identity_strict_and_leaves_both_groups_unadopted(self):
        first = question('2'); first.kind = '多选题'; first.native_key = 'question22'
        first.options[1].text = '至六个月拘役'
        second = deepcopy(first); second.options[1].text = '一至六个月拘役'
        self.assertNotEqual(question_identity(first), question_identity(second))
        a = reviewed(first, 'AB', 'wrong', 2); b = reviewed(second, 'AB', 'wrong', 2)
        w, _ = worker(a); w._scan.side_effect = [a, b]
        p = ExamProgress(scope='course:chapter'); w.settings.save_debug_frames = True
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(NavigationFailed, '同次盘点'):
                w._collect_exam_review(p)
            self.assertFalse((Path(folder) / 'exam_retry_history.json').exists())
            diagnostic = json.loads((Path(folder) / 'exam_review_conflict_latest.json').read_text('utf-8'))
        self.assertEqual(diagnostic['changed'], ['题目/选项正文'])
        self.assertEqual(diagnostic['prior']['native_key'], 'question22')
        self.assertEqual(diagnostic['current']['answer'], ['A', 'B'])
        self.assertEqual(p.memory.multi_feedback, {})
        self.assertEqual(p.review_items, {})
        w._submit_exam.assert_not_called(); w.llm.solve.assert_not_called()

    def test_missing_grading_never_writes_partial_exclusion_or_confirmation(self):
        q = question('1'); a = reviewed(q, 'A', 'wrong', 2)
        w, _ = worker(a); p = ExamProgress(scope='course:chapter')
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(NavigationFailed, '仍未读齐'):
                w._collect_exam_review(p)
            self.assertFalse((Path(folder) / 'exam_retry_history.json').exists())
        self.assertEqual(p.memory.records, {})

    def test_historical_conflict_does_not_commit_earlier_question(self):
        first = question('1'); second = question('2')
        first.native_key = 'question1'; second.native_key = 'question2'
        a = page([first, second], total=2); a.exam.review = True
        a.exam.feedback = [ExamFeedback(first, ['A'], 'wrong'), ExamFeedback(second, ['A'], 'wrong')]
        w, _ = worker(a); p = ExamProgress(scope='course:chapter')
        p.memory.observe(ExamFeedback(second, ['A'], 'correct'))
        before = deepcopy(p.memory)
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(NavigationFailed, '正确和错误'):
                w._collect_exam_review(p)
            self.assertFalse((Path(folder) / 'exam_retry_history.json').exists())
        self.assertEqual(p.memory, before)

    def test_complete_consistent_review_commits_once_and_retains_old_history(self):
        first = question('1'); second = question('2')
        first.native_key = 'question1'; second.native_key = 'question2'
        a = page([first, second], total=2); a.exam.review = True
        a.exam.feedback = [ExamFeedback(first, ['A'], 'correct'), ExamFeedback(second, ['B'], 'wrong')]
        w, _ = worker(a); p = ExamProgress(scope='course:chapter')
        old = question('3'); old.native_key = 'other'
        p.memory.observe(ExamFeedback(old, ['B'], 'correct'))
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            w._collect_exam_review(p)
            self.assertTrue((Path(folder) / 'exam_retry_history.json').exists())
        self.assertEqual(p.memory.confirmed(first), ['A'])
        self.assertEqual(p.memory.excluded(second), {'B'})
        self.assertEqual(p.memory.confirmed(old), ['B'])

    def test_multiselect_commit_retains_other_failed_whole_groups_without_member_exclusion(self):
        first = question('1'); first.kind = '多选题'; first.native_key = 'multi1'
        second = question('2'); second.kind = '多选题'; second.native_key = 'multi2'
        view = page([first, second], total=2); view.exam.review = True
        view.exam.feedback = [ExamFeedback(first, ['B'], 'wrong'), ExamFeedback(second, ['A'], 'partial')]
        w, _ = worker(view); p = ExamProgress(scope='course:chapter')
        p.memory.observe(ExamFeedback(first, ['A'], 'partial'))
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            w._collect_exam_review(p)
        self.assertEqual(p.memory.failed_multi_groups(first), [(['A'], 'partial'), (['B'], 'wrong')])
        self.assertEqual(p.memory.failed_multi_groups(second), [(['A'], 'partial')])
        self.assertEqual(p.memory.excluded(first), set())

    def test_second_full_pass_commits_and_preserves_preexisting_records(self):
        first = question('1'); first.native_key = 'single1'
        second = question('2'); second.native_key = 'single2'
        a = reviewed(first, 'A', 'wrong', 2)
        b = page([first, second], total=2); b.exam.review = True
        b.exam.feedback = [ExamFeedback(first, ['A'], 'wrong'), ExamFeedback(second, ['B'], 'correct')]
        w, _ = worker(a); w._scan.side_effect = [a, a, a, b, b, b]
        p = ExamProgress(scope='course:chapter')
        old = question('3'); old.native_key = 'old'
        p.memory.observe(ExamFeedback(old, ['A'], 'correct'))
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            w._collect_exam_review(p)
        self.assertEqual(w._scroll_exam_to_top.call_count, 2)
        self.assertEqual(p.memory.confirmed(old), ['A'])
        self.assertEqual(p.memory.confirmed(second), ['B'])
        self.assertEqual(p.memory.excluded(first), {'A'})

    def test_trailing_punctuation_drift_between_review_scans_is_not_a_conflict(self):
        q = question('1'); q.kind = '多选题'; q.native_key = 'question405801647'
        first = reviewed(q, 'AB', 'correct')
        second = reviewed(deepcopy(q), 'AB', 'correct')
        first.exam.result = second.exam.result = True
        first.exam.questions[0].options[1].text = '选项乙。'
        second.exam.questions[0].options[1].text = '选项乙'
        w, _ = worker(first); w._scan.side_effect = [first, second, second]
        p = ExamProgress(scope='course:chapter')
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            w._collect_exam_review(p)
            self.assertFalse((Path(folder) / 'exam_review_conflict_latest.json').exists())
        self.assertTrue(p.review_all_correct)
        self.assertEqual(p.memory.confirmed(q), ['A', 'B'])

    def test_total_change_cannot_mix_passes_or_commit_a_partial_review(self):
        q = question('1'); a = reviewed(q, 'A', 'correct', 2)
        b = reviewed(q, 'A', 'correct', 1)
        w, _ = worker(a); w._scan.side_effect = [a, b]
        p = ExamProgress(scope='course:chapter')
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(NavigationFailed, '题量发生变化'):
                w._collect_exam_review(p)
            self.assertFalse((Path(folder) / 'exam_retry_history.json').exists())
        self.assertEqual(p.memory.records, {})


if __name__ == '__main__': unittest.main()
