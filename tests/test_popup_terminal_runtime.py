"""弹题终态优先于裁切选项/题干行序变化，未知提交不重发。"""
from copy import deepcopy
from unittest.mock import Mock
import unittest

from coursebot.automation import NavigationFailed
from coursebot.vision import PageView, QuizView, QuizOption, detect_quiz
from test_exam_recovery import line, worker


def answerable(count=6, text='题干\n本题共6个选项，下拉查看F选项。', signature='old'):
    return QuizView(detected=True, kind='多选题', question=text, signature=signature,
        options=[QuizOption(chr(65+i), '选项'+str(i), line(chr(65+i)+'.选项'+str(i), 260, 260+i*48))
                 for i in range(count)], submit=line('提交', 800, 700, 80))


def terminal_view(*, leftovers=False):
    lines = [line('多选题', 200, 140, 80), line('正确答案：A,B,C,D,F', 230, 640, 250),
             line('真遗憾，再接再厉！', 570, 700, 180), line('继续学习', 800, 700, 90)]
    result = detect_quiz(lines, 1400, 1000)
    if leftovers:
        result.options = deepcopy(answerable(5).options)
        result.question = '本题共6个选项，下拉查看F选项。\n题干'
        result.signature = 'reordered-five-options'
    return PageView(1400, 1000, lines, quiz=result)


def setup():
    view = terminal_view(); w, frame = worker(view)
    w._click_line = Mock(); w._set_popup_combo = Mock(return_value=(frame, True))
    w._set_popup_radio = Mock(return_value=(frame, True))
    w._read_popup_feedback = Mock(return_value=('', False, False))
    w._popup_submit_present = Mock(return_value=False)
    return w, frame


class PopupTerminalRuntimeTests(unittest.TestCase):
    def test_submission_result_wins_over_reordered_question_and_five_remaining_options(self):
        w, frame = setup(); result = terminal_view(leftovers=True)
        self.assertTrue(result.quiz.is_result)
        w._scan.return_value = result
        _, state, found = w._submit_popup_answer(answerable())
        self.assertEqual(state, 'result'); self.assertIs(found, result.quiz)
        self.assertEqual(found.result_verdict, 'wrong')
        w._read_popup_feedback.assert_not_called()
        w._click_line.assert_called_once()
        self.assertIsNone(w._popup_pending_submission)

    def test_observed_bottom_result_bar_is_returned_as_result_not_unknown(self):
        w, frame = setup()
        lines = [
            line('判断题', 244, 575, 68, 28),
            line('A、对', 333, 692, 59, 25),
            line('B、错', 336, 763, 55, 25),
            line('正确答案：B', 282, 1409, 108, 23),
            line('真遗憾，再接再厉！', 1451, 1468, 175, 26),
            line('知识点回看', 1689, 1470, 79, 21),
            line('继续学习', 1840, 1469, 65, 21),
        ]
        result = PageView(2560, 1528, lines, quiz=detect_quiz(lines, 2560, 1528))
        self.assertTrue(result.quiz.is_result)
        w._scan.return_value = result
        _, state, found = w._submit_popup_answer(answerable())
        self.assertEqual(state, 'result')
        self.assertIs(found, result.quiz)
        self.assertEqual(found.result_verdict, 'wrong')
        self.assertIsNone(w._popup_pending_submission)
        w._click_line.assert_called_once()

    def test_terminal_wrong_is_continued_once_without_reenumerating_five_options_or_claiming_correct(self):
        w, frame = setup(); result = terminal_view(leftovers=True)
        w._submit_popup_answer = Mock(return_value=(frame, 'result', result.quiz))
        w._scan.side_effect = [result, PageView(1400, 1000, [])]
        w._solve_popup_enumeration(answerable(), frame)
        w._submit_popup_answer.assert_called_once()
        w._set_popup_combo.assert_called_once()
        w._click_line.assert_called_once()
        self.assertEqual(w._click_line.call_args.args[0].text, '继续学习')
        self.assertEqual(w.quizzes_solved, 1)
        messages = [str(call.args[0]) for call in w._log.call_args_list]
        self.assertTrue(any('平台判为错误' in message for message in messages))
        self.assertFalse(any('回答正确' in message or '下一道弹题' in message for message in messages))

    def test_result_already_open_at_start_never_selects_or_submits(self):
        w, frame = setup(); result = terminal_view()
        w._scan.side_effect = [result, PageView(1400, 1000, [])]
        w._submit_popup_answer = Mock()
        w._solve_popup_enumeration(result.quiz, frame)
        w._set_popup_combo.assert_not_called(); w._set_popup_radio.assert_not_called()
        w._submit_popup_answer.assert_not_called(); w._click_line.assert_called_once()
        self.assertEqual(w.quizzes_solved, 0)

    def test_only_fresh_answerable_new_question_can_be_returned_as_next(self):
        w, frame = setup(); next_quiz = answerable(4, '真实的新题干', 'new')
        w._scan.return_value = PageView(1400, 1000, [], quiz=next_quiz)
        _, state, found = w._submit_popup_answer(answerable())
        self.assertEqual(state, 'next'); self.assertIs(found, next_quiz)
        self.assertIsNone(w._popup_pending_submission)

    def test_changed_text_without_submit_is_unknown_and_repeat_call_cannot_submit(self):
        w, frame = setup(); uncertain = answerable(5, '行序改变的题干', 'changed')
        uncertain.submit = None
        w._scan.return_value = PageView(1400, 1000, [], quiz=uncertain)
        _, state, found = w._submit_popup_answer(answerable())
        self.assertEqual(state, 'unknown'); self.assertIs(found, uncertain)
        self.assertEqual(w._popup_pending_submission['status'], 'unknown')
        with self.assertRaisesRegex(NavigationFailed, '未重复提交'):
            w._submit_popup_answer(answerable())
        w._click_line.assert_called_once()

    def test_red_feedback_without_answerable_submit_is_not_a_new_enumeration_round(self):
        w, frame = setup(); uncertain = answerable(); uncertain.submit = None
        w._scan.return_value = PageView(1400, 1000, [], quiz=uncertain)
        w._read_popup_feedback.return_value = ('回答错误', False, True)
        _, state, _ = w._submit_popup_answer(answerable())
        self.assertEqual(state, 'unknown'); w._click_line.assert_called_once()

    def test_known_wrong_with_current_answerable_submit_still_allows_next_combo(self):
        w, frame = setup(); current = answerable()
        w._scan.return_value = PageView(1400, 1000, [], quiz=current)
        w._popup_submit_present.return_value = True
        w._read_popup_feedback.return_value = ('回答错误', False, True)
        _, state, _ = w._submit_popup_answer(current)
        self.assertEqual(state, 'wrong'); self.assertIsNone(w._popup_pending_submission)

    def test_unknown_result_is_one_submission_no_count_and_no_later_selection(self):
        w, frame = setup(); q = answerable()
        w._submit_popup_answer = Mock(return_value=(frame, 'unknown', q))
        with self.assertRaisesRegex(NavigationFailed, '保留 pending'):
            w._solve_popup_enumeration(q, frame)
        w._submit_popup_answer.assert_called_once(); w._set_popup_combo.assert_called_once()
        self.assertEqual(w.quizzes_solved, 0)
        self.assertEqual(w._popup_pending_submission['answer'], ['A', 'B'])
        with self.assertRaisesRegex(NavigationFailed, '未改选或重复提交'):
            w._solve_popup_enumeration(q, frame)
        w._set_popup_combo.assert_called_once(); w._submit_popup_answer.assert_called_once()

    def test_terminal_continue_that_does_not_close_is_not_clicked_twice_or_counted(self):
        w, frame = setup(); result = terminal_view()
        w._scan.return_value = result
        w._submit_popup_answer = Mock(return_value=(frame, 'result', result.quiz))
        with self.assertRaisesRegex(NavigationFailed, '继续操作尚未确认'):
            w._solve_popup_enumeration(answerable(), frame)
        w._click_line.assert_called_once(); w._set_popup_combo.assert_called_once()
        w._submit_popup_answer.assert_called_once(); self.assertEqual(w.quizzes_solved, 0)

    def test_terminal_without_validated_continue_preserves_page_and_does_not_fake_closed(self):
        w, frame = setup(); result = terminal_view(); result.lines = []
        w._scan.return_value = result
        with self.assertRaisesRegex(NavigationFailed, '继续操作尚未确认'):
            w._popup_after_success(frame, 'old')
        w._click_line.assert_not_called()

    def test_after_success_prioritizes_result_continue_over_changed_signature_options(self):
        w, frame = setup(); result = terminal_view(leftovers=True)
        next_quiz = answerable(2, '后续新题', 'next')
        w._scan.side_effect = [result, PageView(1400, 1000, [], quiz=next_quiz)]
        self.assertIs(w._popup_after_success(frame, 'old'), next_quiz)
        w._click_line.assert_called_once()


if __name__ == '__main__':
    unittest.main()
