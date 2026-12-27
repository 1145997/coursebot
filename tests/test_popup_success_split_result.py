"""OCR 将成功排名句水平拆成相邻片段时仍须识别为结果并只继续一次。"""
from unittest.mock import Mock
import unittest

from coursebot.vision import PageView, detect_quiz, find_popup_result_button
from test_exam_recovery import line, worker


WIDTH, HEIGHT = 2560, 1528


def observed_split_lines(percent='80'):
    # 故障截图 2560×1528 的实际 OCR 几何：成功反馈被拆成同一基线的两个相邻片段。
    return [
        line('单选题', 310, 775, 90, 32),
        line('培训贷是虚假培训机构同（）合作，冒充招聘公司吸引求职者到公司贷款的骗局。',
             381, 843, 942, 29),
        line('A、正规借贷机构', 442, 947, 204, 26),
        line('B、私人借贷机构', 442, 1050, 203, 25),
        line('C、银行', 441, 1148, 106, 34),
        line('恭喜你,', 784, 1445, 114, 31),
        line(f'答对了!你的答题水准超过了{percent}%的同学', 897, 1444, 540, 32),
        line('继续学习', 1516, 1446, 96, 27),
    ]


class PopupSuccessSplitResultTests(unittest.TestCase):
    def test_observed_split_success_is_recognized_as_correct_result(self):
        lines = observed_split_lines()
        button = lines[-1]
        self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), button)
        result = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(result.detected)
        self.assertTrue(result.is_result)
        self.assertEqual(result.kind, '结果')
        self.assertEqual(result.result_verdict, 'correct')
        self.assertEqual(result.options, [])
        self.assertIsNone(result.submit)
        self.assertIs(result.next_button, button)

    def test_three_adjacent_success_fragments_are_joined_on_same_baseline(self):
        lines = [
            line('单选题', 310, 775, 90, 32),
            line('正确答案：A', 281, 1213, 159, 23),
            line('恭喜你，', 784, 1445, 100, 31),
            line('答对了！', 890, 1444, 140, 32),
            line('你的答题水准超过了97%的同学', 1040, 1445, 300, 31),
            line('继续学习', 1516, 1446, 96, 27),
        ]
        button = lines[-1]
        self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), button)
        result = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(result.is_result)
        self.assertEqual(result.result_verdict, 'correct')

    def test_split_success_still_requires_adjacent_same_row_literals(self):
        for change in ('vertical', 'distant', 'extra_suffix', 'marker_missing'):
            with self.subTest(change=change):
                lines = observed_split_lines()
                if change == 'vertical':
                    lines[-3] = line('答对了!你的答题水准超过了80%的同学', 897, 1500, 540, 32)
                elif change == 'distant':
                    lines[-3] = line('答对了!你的答题水准超过了80%的同学', 1150, 1444, 540, 32)
                elif change == 'extra_suffix':
                    lines[-3] = line('答对了!你的答题水准超过了80%的同学，请继续努力',
                                     897, 1444, 540, 32)
                else:
                    lines.pop(0)
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)

    def test_split_success_continues_once_without_reexamining_options_or_submitting(self):
        lines = observed_split_lines()
        result = PageView(WIDTH, HEIGHT, lines, quiz=detect_quiz(lines, WIDTH, HEIGHT))
        w, frame = worker(result)
        w._click_line = Mock()
        w._submit_popup_answer = Mock()
        w._scan.side_effect = [result, PageView(WIDTH, HEIGHT, [])]
        w._solve_popup_enumeration(result.quiz, frame)
        w._submit_popup_answer.assert_not_called()
        w._click_line.assert_called_once()
        self.assertEqual(w._click_line.call_args.args[0].text, '继续学习')
        self.assertEqual(w.quizzes_solved, 0)


if __name__ == '__main__':
    unittest.main()
