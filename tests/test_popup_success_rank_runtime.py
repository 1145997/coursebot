"""真实长句成功结果贯通提交与继续流程；不触发桌面输入。"""
from unittest.mock import Mock
import unittest

from coursebot.automation import NavigationFailed
from coursebot.vision import PageView, QuizOption, QuizView, detect_quiz
from test_exam_recovery import line, worker


def success_page():
    # 20261112_065915 原始 2560×1528 结果图中的正文与结果脚注位置。
    lines = [line('判断题', 289, 531, 90, 25),
             line('道路交通标志与交通标线实际判断题。', 350, 592, 600),
             line('A.对', 363, 674, 80), line('B.错', 363, 760, 80),
             line('正确答案：A', 341, 1180, 180),
             line('恭喜你，答对了！你的答题水准超过了97%的同学', 937, 1262, 597, 29),
             line('继续学习', 1573, 1253, 141, 51)]
    return PageView(2560, 1528, lines, quiz=detect_quiz(lines, 2560, 1528))


def answerable():
    return QuizView(detected=True, kind='判断题', question='实际判断题。', signature='question',
        options=[QuizOption('A', '对', line('A.对', 363, 674, 80)),
                 QuizOption('B', '错', line('B.错', 363, 760, 80))],
        submit=line('提交', 1573, 1253, 141, 51))


def setup():
    result = success_page()
    w, frame = worker(result)
    w._click_line = Mock()
    w._set_popup_combo = Mock(return_value=(frame, True))
    w._set_popup_radio = Mock(return_value=(frame, True))
    w._read_popup_feedback = Mock(return_value=('', False, False))
    w._popup_submit_present = Mock(return_value=False)
    return w, frame, result


class PopupSuccessRankRuntimeTests(unittest.TestCase):
    def test_already_successful_result_continues_once_without_selection_or_submission(self):
        w, frame, result = setup()
        self.assertTrue(result.quiz.is_result)
        self.assertEqual(result.quiz.result_verdict, 'correct')
        w._scan.side_effect = [result, PageView(2560, 1528, [])]
        w._submit_popup_answer = Mock()
        w._solve_popup_enumeration(result.quiz, frame)
        w._set_popup_combo.assert_not_called()
        w._set_popup_radio.assert_not_called()
        w._submit_popup_answer.assert_not_called()
        w._click_line.assert_called_once()
        self.assertEqual(w._click_line.call_args.args[0].text, '继续学习')
        self.assertEqual(w.quizzes_solved, 0)

    def test_submit_long_success_result_and_continue_each_happen_once(self):
        w, frame, result = setup()
        w._scan.side_effect = [result, result, PageView(2560, 1528, [])]
        w._solve_popup_enumeration(answerable(), frame)
        self.assertEqual([call.args[0].text for call in w._click_line.call_args_list],
                         ['提交', '继续学习'])
        w._set_popup_radio.assert_called_once()
        w._set_popup_combo.assert_not_called()
        w._read_popup_feedback.assert_not_called()
        self.assertEqual(w.quizzes_solved, 1)
        self.assertIsNone(w._popup_pending_submission)

    def test_success_result_unchanged_after_continue_is_bounded_and_not_reclicked(self):
        w, frame, result = setup()
        w._scan.return_value = result
        with self.assertRaisesRegex(NavigationFailed, '继续操作尚未确认'):
            w._solve_popup_enumeration(answerable(), frame)
        self.assertEqual([call.args[0].text for call in w._click_line.call_args_list],
                         ['提交', '继续学习'])
        self.assertEqual(w._scan.call_count, 5)  # 提交后一次，继续核验四次。
        w._set_popup_radio.assert_called_once()
        self.assertEqual(w.quizzes_solved, 0)
        self.assertEqual(w._save_debug.call_args.args[-1], 'popup_result_unconfirmed')

    def test_observed_edge_continue_success_continues_without_missing_submit_stop(self):
        lines = [line('判断题', 245, 438, 66, 25),
                 line('正确答案:A', 282, 1269, 107, 24),
                 line('恭喜你,答对了!你的答题水准超过了99%的同学', 1340, 1331, 448, 23),
                 line('继续学习', 1840, 1331, 66, 21)]
        result = PageView(2560, 1528, lines, quiz=detect_quiz(lines, 2560, 1528))
        self.assertTrue(result.quiz.is_result)
        self.assertEqual(result.quiz.result_verdict, 'correct')
        w, frame = worker(result)
        w._click_line = Mock()
        w._set_popup_combo = Mock(return_value=(frame, True))
        w._set_popup_radio = Mock(return_value=(frame, True))
        w._submit_popup_answer = Mock()
        w._scan.side_effect = [result, PageView(2560, 1528, [])]
        w._solve_popup_enumeration(result.quiz, frame)
        w._set_popup_combo.assert_not_called()
        w._set_popup_radio.assert_not_called()
        w._submit_popup_answer.assert_not_called()
        w._click_line.assert_called_once()
        self.assertEqual(w._click_line.call_args.args[0].text, '继续学习')
        self.assertEqual(w.quizzes_solved, 0)


if __name__ == '__main__':
    unittest.main()
