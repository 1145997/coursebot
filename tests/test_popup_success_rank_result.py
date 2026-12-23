"""平台固定成功排名句仍须绑定真实弹题结果按钮。"""
import unittest

from coursebot.vision import detect_quiz, find_popup_result_button
from test_exam_recovery import line


def success_lines(percent='97'):
    return [line('判断题', 200, 200, 100), line('实际判断题题干。', 260, 260, 350),
            line('A.对', 280, 350, 100), line('B.错', 280, 430, 100),
            line('正确答案：A', 260, 650, 240),
            line(f'恭喜你，答对了！你的答题水准超过了{percent}%的同学', 500, 810, 370),
            line('继续学习', 900, 810, 95)]


class PopupSuccessRankResultTests(unittest.TestCase):
    def test_observed_rank_success_is_a_correct_result_before_remaining_options(self):
        lines = success_lines()
        result = detect_quiz(lines, 1400, 1000)
        self.assertTrue(result.is_result)
        self.assertEqual(result.result_verdict, 'correct')
        self.assertEqual(result.options, [])
        self.assertIsNone(result.submit)
        self.assertIs(result.next_button, lines[-1])

    def test_only_fixed_literal_and_valid_integer_percentage_are_accepted(self):
        for percent in ('0', '1', '60', '97', '99', '100'):
            with self.subTest(percent=percent):
                lines = success_lines(percent)
                self.assertIs(find_popup_result_button(lines, 1400, 1000), lines[-1])
        for percent in ('-1', '101', '999', '097', '97.5', '很多', ''):
            with self.subTest(percent=percent):
                lines = success_lines(percent)
                self.assertIsNone(find_popup_result_button(lines, 1400, 1000))
                self.assertFalse(detect_quiz(lines, 1400, 1000).is_result)
        for value in ('恭喜你学习完成', '你的答题水准超过了97%的同学',
                      '恭喜你，答对了！你的答题水准超过了97%的同学，请继续努力',
                      '讲义说“恭喜你，答对了！你的答题水准超过了97%的同学”是一条反馈'):
            with self.subTest(value=value):
                lines = success_lines(); lines[-2].text = value
                self.assertIsNone(find_popup_result_button(lines, 1400, 1000))

    def test_marker_submit_button_scope_and_uniqueness_guards_still_apply(self):
        for change in ('marker_missing', 'marker_sidebar', 'marker_below', 'submit',
                       'button_sidebar', 'button_above', 'button_sentence', 'two_buttons', 'conflicting_failure'):
            with self.subTest(change=change):
                lines = success_lines()
                if change == 'marker_missing': lines.pop(0)
                elif change == 'marker_sidebar': lines[0] = line('判断题', 1150, 200, 100)
                elif change == 'marker_below': lines[0] = line('判断题', 200, 900, 100)
                elif change == 'submit': lines.append(line('提交', 900, 900, 95))
                elif change == 'button_sidebar': lines[-1] = line('继续学习', 1150, 810, 95)
                elif change == 'button_above': lines[-1] = line('继续学习', 900, 500, 95)
                elif change == 'button_sentence': lines[-1].text = '点击关闭后继续学习'
                elif change == 'two_buttons': lines.append(line('继续', 900, 860, 95))
                else: lines.append(line('真遗憾，再接再厉！', 650, 810, 220))
                self.assertIsNone(find_popup_result_button(lines, 1400, 1000))
                self.assertFalse(detect_quiz(lines, 1400, 1000).is_result)

    def test_reference_answer_or_lecture_progress_does_not_create_a_success_result(self):
        for phrase in ('正确答案：A', '你的答案：A', '答案解析：按教材作答', '已超过97%的观看时长'):
            with self.subTest(phrase=phrase):
                lines = [line(phrase, 500, 810, 370), line('继续学习', 900, 810, 95)]
                self.assertIsNone(find_popup_result_button(lines, 1400, 1000))
                self.assertFalse(detect_quiz(lines, 1400, 1000).detected)

    def test_rank_success_conflicting_with_any_adjacent_explicit_short_error_is_rejected(self):
        for phrase in ('回答错误', '答案错误！', '答错了。', '不正确', '回答错误×'):
            with self.subTest(phrase=phrase):
                lines = success_lines() + [line(phrase, 650, 810, 220)]
                self.assertIsNone(find_popup_result_button(lines, 1400, 1000))
                self.assertFalse(detect_quiz(lines, 1400, 1000).is_result)

    def test_observed_edge_continue_success_is_a_correct_result(self):
        # 实际 2560×1528 截图的 OCR 几何：继续学习按钮右半跨过正文 72% 边界。
        marker = line('判断题', 245, 438, 66, 25)
        answer = line('正确答案:A', 282, 1269, 107, 24)
        feedback = line('恭喜你,答对了!你的答题水准超过了99%的同学', 1340, 1331, 448, 23)
        button = line('继续学习', 1840, 1331, 66, 21)
        lines = [marker, answer, feedback, button]
        self.assertIs(find_popup_result_button(lines, 2560, 1528), button)
        result = detect_quiz(lines, 2560, 1528)
        self.assertTrue(result.is_result)
        self.assertEqual(result.result_verdict, 'correct')
        self.assertEqual(result.options, [])
        self.assertIsNone(result.submit)
        self.assertIs(result.next_button, button)

    def test_edge_continue_success_still_requires_local_evidence_and_guards(self):
        for change in ('marker_missing', 'marker_below', 'answer_missing', 'answer_right',
                       'feedback_sentence', 'button_inside_margin', 'button_above', 'submit'):
            with self.subTest(change=change):
                marker = line('判断题', 245, 438, 66, 25)
                answer = line('正确答案:A', 282, 1269, 107, 24)
                feedback = line('恭喜你,答对了!你的答题水准超过了99%的同学', 1340, 1331, 448, 23)
                button = line('继续学习', 1840, 1331, 66, 21)
                if change == 'marker_missing': marker = None
                elif change == 'marker_below': marker = line('判断题', 245, 1340, 66, 25)
                elif change == 'answer_missing': answer = None
                elif change == 'answer_right': answer = line('正确答案:A', 1900, 1269, 107, 24)
                elif change == 'feedback_sentence': feedback.text = feedback.text + '，请继续努力'
                elif change == 'button_inside_margin': button = line('继续学习', 1870, 1331, 66, 21)
                elif change == 'button_above': button = line('继续学习', 1840, 900, 66, 21)
                else: lines = [marker, answer, feedback, button, line('提交', 1700, 1331, 70, 22)]
                if change != 'submit':
                    lines = [item for item in (marker, answer, feedback, button) if item is not None]
                self.assertIsNone(find_popup_result_button(lines, 2560, 1528))
                self.assertFalse(detect_quiz(lines, 2560, 1528).is_result)


if __name__ == '__main__':
    unittest.main()
