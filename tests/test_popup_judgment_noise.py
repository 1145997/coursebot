"""判断题弹题选项被圆形控件/讲义虚线噪声混入时仍须恢复 A、B 两个规范选项。"""
import unittest
from unittest.mock import Mock

import numpy as np

from coursebot.ocr import OcrLine
from coursebot.vision import analyze_page, detect_quiz


def line(text, x0, y0, x1=None, y1=None):
    return OcrLine(text, .99, x0, y0, x1 or x0 + 80, y1 or y0 + 26)


def popup_lines(a_text="- A、- 对", b_text="B、错"):
    return [line("判断题", 289, 531, 374, 561),
            line("题干正文", 355, 593, 804, 623),
            line(a_text, 429, 741, 517, 769),
            line(b_text, 442, 844, 516, 872),
            line("提交", 1619, 1261, 1669, 1290)]


class PopupJudgmentNoiseTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1528, 2560, 3), np.uint8)

    def test_full_ocr_noisy_judgment_option_keeps_contiguous_letters(self):
        found = detect_quiz(popup_lines(), 2560, 1528)
        self.assertEqual([(o.letter, o.text) for o in found.options],
                         [("A", "对"), ("B", "错")])
        self.assertEqual((found.options[0].line.x0, found.options[0].line.y0),
                         (429, 741))

    def test_body_noise_between_separator_and_label_is_normalized(self):
        found = detect_quiz(popup_lines(a_text="A、- 对"), 2560, 1528)
        self.assertEqual([(o.letter, o.text) for o in found.options],
                         [("A", "对"), ("B", "错")])

    def test_focused_ocr_noise_recovers_missing_a_with_window_coordinates(self):
        reader = Mock(return_value=[
            line("I- A、- 对- - -", 170, 180, 258, 208),
            line("B、错", 183, 283, 257, 311),
        ])
        view = analyze_page(self.image, popup_lines(b_text="B、错")[:2] +
                            [line("B、错", 442, 844, 516, 872),
                             line("提交", 1619, 1261, 1669, 1290)],
                            popup_reader=reader)
        self.assertEqual([(o.letter, o.text) for o in view.quiz.options],
                         [("A", "对"), ("B", "错")])
        self.assertEqual((view.quiz.options[0].line.x0, view.quiz.options[0].line.y0),
                         (429, 741))
        reader.assert_called_once()

    def test_noisy_nonjudgment_or_noncanonical_line_is_not_taken_as_option(self):
        single = popup_lines()
        single[0] = line("单选题", 289, 531, 374, 561)
        found = detect_quiz(single, 2560, 1528)
        self.assertEqual([o.letter for o in found.options], ["B"])
        lecture = popup_lines(a_text="- A、- 对或错的讲义解释")
        found = detect_quiz(lecture, 2560, 1528)
        self.assertEqual([o.letter for o in found.options], ["B"])

    def test_already_contiguous_noisy_options_do_not_trigger_focused_ocr(self):
        reader = Mock(return_value=[])
        analyze_page(self.image, popup_lines(), popup_reader=reader)
        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
