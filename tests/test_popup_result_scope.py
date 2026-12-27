"""讲义答案/观看条件不能成为结果弹层；继续操作共用局部结果证据。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import NavigationFailed
from coursebot.vision import (
    PageView, QuizView, detect_quiz, find_popup_result_button,
)
from test_exam_recovery import line, worker


WIDTH, HEIGHT = 1400, 1000


def result_lines(feedback='回答正确', button='下一题'):
    return [line(feedback, 450, 420, 180, 28), line(button, 490, 530, 90, 30)]


class PopupResultScopeTests(unittest.TestCase):
    def test_explicit_local_correct_and_wrong_results_keep_exact_next_button(self):
        for feedback in ('回答正确', '答案正确', '答对了', '回答错误', '答案错误', '答错了'):
            for caption in ('下一题', '继续答题', '继续', '关闭', '完成', '确定'):
                with self.subTest(feedback=feedback, button=caption):
                    lines = result_lines(feedback, caption)
                    self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), lines[1])
                    result = detect_quiz(lines, WIDTH, HEIGHT)
                    self.assertTrue(result.detected)
                    self.assertTrue(result.is_result)
                    self.assertIs(result.next_button, lines[1])

    def test_same_row_local_result_button_is_supported(self):
        lines = [line('回答正确', 450, 500, 160, 28), line('继续', 700, 500, 90, 30)]
        self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), lines[1])

    def test_observed_player_edge_button_requires_local_failure_and_answer_label(self):
        marker = line('多选题', 246, 382, 65, 25)
        answer = line('正确答案：A', 281, 1213, 159, 23)
        feedback = line('α真遗憾，再接再厉！', 1423, 1272, 203, 26)
        button = line('继续学习', 1839, 1273, 68, 24)
        lines = [marker, answer, feedback, button]
        self.assertIs(find_popup_result_button(lines, 2560, 1528), button)
        self.assertEqual(detect_quiz(lines, 2560, 1528).result_verdict, 'wrong')
        for rejected in (
            [marker, feedback, button],
            [answer, feedback, button],
            [marker, answer, line('参考资料：真遗憾，再接再厉！', 1423, 1272, 203, 26), button],
            [marker, answer, feedback, line('继续学习', 1870, 1273, 68, 24)],
            [marker, answer, feedback, line('继续学习', 1839, 1330, 68, 24)],
            lines + [line('提交', 1689, 1275, 70, 22)],
        ):
            self.assertIsNone(find_popup_result_button(rejected, 2560, 1528))

    def test_observed_bottom_result_bar_is_recognized_before_remaining_options(self):
        lines = [
            line('判断题', 244, 575, 68, 28),
            line('A、对', 333, 692, 59, 25),
            line('B、错', 336, 763, 55, 25),
            line('正确答案：B', 282, 1409, 108, 23),
            line('真遗憾，再接再厉！', 1451, 1468, 175, 26),
            line('知识点回看', 1689, 1470, 79, 21),
            line('继续学习', 1840, 1469, 65, 21),
        ]
        button = lines[-1]
        self.assertIs(find_popup_result_button(lines, 2560, 1528), button)
        result = detect_quiz(lines, 2560, 1528)
        self.assertTrue(result.is_result)
        self.assertEqual(result.kind, '结果')
        self.assertEqual(result.result_verdict, 'wrong')
        self.assertEqual(result.options, [])
        self.assertIs(result.next_button, button)

    def test_observed_lecture_answer_and_completion_rule_are_not_a_result(self):
        lines = [line('完成条件', 438, 458, 96, 30),
                 line('观看时长需≥总时长的90%(未完成任务点前,当前视频不可拖拽、观看时不可离开或将页面最小化)',
                      534, 458, 800, 30),
                 line('正确答案:', 780, 1085, 175, 38),
                 line('不超过20秒', 978, 1085, 185, 38)]
        self.assertIsNone(find_popup_result_button(lines, 2560, 1528))
        self.assertFalse(detect_quiz(lines, 2560, 1528).detected)

    def test_answer_reference_or_lecture_congratulation_alone_cannot_anchor_exact_close(self):
        for text in ('正确答案：B', '你的答案：B', '答案解析：应选择B', '恭喜'):
            with self.subTest(reference=text):
                lines = result_lines(text, '关闭')
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).detected)

    def test_long_sentence_containing_button_word_is_not_a_button(self):
        for caption in ('未完成任务点前不可拖拽', '请选择下一题的正确答案', '点击关闭后继续学习', '已经完成本节视频'):
            with self.subTest(caption=caption):
                lines = result_lines(button=caption)
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).detected)

    def test_sidebar_or_distant_exact_button_cannot_pair_with_body_feedback(self):
        for x, y in ((1150, 530), (490, 920), (490, 120), (50, 530)):
            with self.subTest(button=(x, y)):
                lines = [line('回答正确', 750, 420, 180, 28), line('关闭', x, y, 90, 30)]
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).detected)

    def test_feedback_in_sidebar_cannot_anchor_body_button(self):
        lines = [line('回答正确', 1150, 420, 180, 28), line('下一题', 490, 530, 90, 30)]
        self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
        self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).detected)

    def test_existing_question_submit_keeps_question_instead_of_result(self):
        lines = [line('单选题', 200, 200), line('本题实际题干', 260, 260, 300),
                 line('A.选项一', 300, 350), line('B.选项二', 300, 430),
                 line('回答错误', 620, 600), line('提交', 800, 600)]
        result = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(result.detected)
        self.assertFalse(result.is_result)
        self.assertEqual([option.letter for option in result.options], ['A', 'B'])

    def test_worker_does_not_trust_an_unbound_supplied_next_button(self):
        bogus = line('观看时长需≥90%(未完成任务点前不可离开)', 300, 200, 550)
        q = QuizView(detected=True, is_result=True, kind='结果',
                     feedback='正确答案:不超过20秒', next_button=bogus)
        view = PageView(WIDTH, HEIGHT, [bogus, line('正确答案:', 400, 700)], quiz=q)
        w, _ = worker(view); w.view = view; w._click_line = Mock()
        w._click_quiz_continue(q)
        w._click_line.assert_not_called()

    def test_worker_does_not_fall_back_to_global_completion_text_without_next_button(self):
        lines = [line('观看时长需≥90%(未完成任务点前不可离开)', 300, 200, 550),
                 line('正确答案:', 400, 700)]
        q = QuizView(detected=True, is_result=True, kind='结果', feedback='正确答案:')
        view = PageView(WIDTH, HEIGHT, lines, quiz=q)
        w, _ = worker(view); w.view = view; w._click_line = Mock()
        w._click_quiz_continue(q)
        w._click_line.assert_not_called()

    def test_after_success_does_not_fall_back_to_global_completion_text(self):
        lines = [line('观看时长需≥90%(未完成任务点前不可离开)', 300, 200, 550),
                 line('正确答案:', 400, 700)]
        q = QuizView(detected=True, is_result=True, kind='结果', feedback='正确答案:', signature='old')
        view = PageView(WIDTH, HEIGHT, lines, quiz=q)
        w, frame = worker(view); w.view = view; w._click_line = Mock()
        with self.assertRaisesRegex(NavigationFailed, '继续操作尚未确认'):
            w._popup_after_success(frame, 'old')
        w._click_line.assert_not_called()

    def test_worker_clicks_exact_local_result_button(self):
        lines = result_lines()
        q = detect_quiz(lines, WIDTH, HEIGHT)
        view = PageView(WIDTH, HEIGHT, lines, quiz=q)
        w, _ = worker(view); w.view = view; w._click_line = Mock()
        w._click_quiz_continue(q)
        w._click_line.assert_called_once()
        self.assertIs(w._click_line.call_args.args[0], lines[1])

    def test_helper_and_worker_never_continue_while_actual_submit_is_still_present(self):
        lines = result_lines('回答错误', '继续') + [line('提交', 800, 600, 90, 30)]
        self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
        q = QuizView(detected=True, is_result=True, kind='结果', next_button=lines[1])
        view = PageView(WIDTH, HEIGHT, lines, quiz=q)
        w, frame = worker(view); w.view = view; w._click_line = Mock()
        w._click_quiz_continue(q)
        with self.assertRaisesRegex(NavigationFailed, '继续操作尚未确认'):
            w._popup_after_success(frame, 'old')
        w._click_line.assert_not_called()


if __name__ == '__main__':
    unittest.main()
