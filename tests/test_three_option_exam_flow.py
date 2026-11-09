"""三项单选应进入正常作答，原已有选择保留；不以漏题状态交卷。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import ExamProgress, ExamRecoveryWait, NavigationFailed
from coursebot.vision import QuizOption
from test_exam_enumeration import four
from test_exam_recovery import line, page, question, worker


def five_questions(first_complete=True):
    first = question('1')
    first.options.append(QuizOption('C', '选项丙', line('丙', 160, 460), False))
    first.complete = first_complete
    qs = [first, four(2), four(3), four(4), question('5', 'A')]
    for q, selected in zip(qs[1:4], ['BC', 'ABD', 'CD']):
        q.kind = '多选题'
        for option in q.options: option.selected = option.letter in selected
    qs[-1].kind = '判断题'
    return qs


class ThreeOptionExamFlowTests(unittest.TestCase):
    def test_three_option_single_is_solved_and_four_existing_answers_are_preserved(self):
        qs = five_questions(); view = page(qs, total=5); w, frame = worker(view)
        w.settings.exam_enumerate_wrong = True
        def select(q, letters):
            for option in q.options: option.selected = option.letter in letters
            return True
        w._select_exam_options = Mock(side_effect=select)
        progress = ExamProgress()
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(w.llm.solve.call_count, 1)
        self.assertEqual(w._select_exam_options.call_count, 1)
        self.assertEqual(w._select_exam_options.call_args.args[0].number, '1')
        self.assertEqual(progress.answered, {'1': {'A'}, '2': {'B', 'C'},
            '3': {'A', 'B', 'D'}, '4': {'C', 'D'}, '5': {'A'}})
        w._submit_exam.assert_called_once()

    def test_genuinely_incomplete_first_question_never_submits_other_four_answers(self):
        view = page(five_questions(first_complete=False), total=5); w, frame = worker(view)
        w.settings.exam_enumerate_wrong = True; progress = ExamProgress()
        with self.assertRaises(ExamRecoveryWait): w._handle_exam(view, frame, _progress=progress)
        with self.assertRaisesRegex(NavigationFailed, '已停止自动滚动'):
            w._handle_exam(view, frame, _progress=progress)
        w.llm.solve.assert_not_called(); w._submit_exam.assert_not_called()
        self.assertEqual(set(progress.answered), {'2', '3', '4', '5'})


if __name__ == '__main__': unittest.main()
