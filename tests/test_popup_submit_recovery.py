"""视频弹题提交按钮漏识别时，只从真实着色按钮区补读并核验文字。"""
import queue
import threading
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.automation import AutomationWorker, NavigationFailed
from coursebot.config import Settings
from coursebot.ocr import OcrLine
from coursebot.vision import QuizOption, QuizView, analyze_page
from coursebot.windows import WindowInfo


WIDTH, HEIGHT = 2560, 1528


def line(text, x, y, width=80, height=26):
    return OcrLine(text, .99, x, y, x + width, y + height)


def popup_lines():
    return [
        line("判断题", 245, 438, 66, 25),
        line("判断题题干。", 299, 487, 900, 22),
        line("A、对", 335, 579, 57, 25),
        line("B、错", 336, 649, 56, 24),
    ]


def blue_button_image():
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    cv2.rectangle(image, (1821, 1322), (1925, 1362), (255, 150, 60), -1)
    return image


def local_submit_ocr(_crop):
    # 相对裁剪区域 (左 1621, 上 887) 的实际文字框几何。
    return [OcrLine("提交", .66, 36, 12, 75, 34)]


class PopupSubmitRecoveryTests(unittest.TestCase):
    def test_verified_colored_button_recovers_submit_with_existing_geometry(self):
        reader = Mock(side_effect=local_submit_ocr)
        view = analyze_page(blue_button_image(), popup_lines(), popup_reader=reader)
        self.assertTrue(view.quiz.detected)
        self.assertEqual(view.quiz.kind, "判断题")
        self.assertEqual([(o.letter, o.text) for o in view.quiz.options],
                         [("A", "对"), ("B", "错")])
        submit = view.quiz.submit
        self.assertIsNotNone(submit)
        self.assertEqual(submit.text, "提交")
        self.assertEqual((submit.x0, submit.y0, submit.x1, submit.y1),
                         (1852, 1329, 1891, 1351))
        self.assertIn(submit, view.lines)
        reader.assert_called_once()

    def test_only_popup_header_and_button_content_matching_submit_are_accepted(self):
        for focused in (
            [],
            [OcrLine("继续学习", .99, 36, 12, 100, 34)],
            [OcrLine("写笔记", .99, 36, 12, 75, 34)],
            [OcrLine("提交", .99, 0, 12, 75, 34)],
            [OcrLine("提交", .99, 60, 12, 130, 34)],
            [OcrLine("提交", .99, 36, 12, 75, 34),
             OcrLine("提交答案", .99, 36, 12, 75, 34)],
        ):
            with self.subTest(focused=focused):
                reader = Mock(return_value=focused)
                view = analyze_page(blue_button_image(), popup_lines(), popup_reader=reader)
                self.assertTrue(view.quiz.detected)
                self.assertIsNone(view.quiz.submit)

    def test_missing_header_or_unrelated_color_shapes_do_not_trigger_a_guess(self):
        reader = Mock(return_value=local_submit_ocr(None))
        no_marker = [item for item in popup_lines() if item.text != "判断题"]
        no_marker[0] = line("第1题 判断题题干。", 299, 487, 900, 22)
        view = analyze_page(blue_button_image(), no_marker, popup_reader=reader)
        self.assertTrue(view.quiz.detected)
        self.assertIsNone(view.quiz.submit)
        reader.assert_not_called()

        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        cv2.circle(image, (369, 591), 12, (255, 150, 60), -1)
        cv2.rectangle(image, (1821, 1322), (1925, 1362), (255, 150, 60), -1)
        for change in ("circle_only", "sidebar_button", "wide_strip"):
            with self.subTest(change=change):
                candidate = image.copy()
                if change == "circle_only":
                    candidate[1320:1364, 1819:1927] = 0
                elif change == "sidebar_button":
                    candidate[1320:1364, 1819:1927] = 0
                    cv2.rectangle(candidate, (2010, 1322), (2114, 1362), (255, 150, 60), -1)
                else:
                    candidate[1300:1380, 300:2000] = (255, 150, 60)
                reader.reset_mock()
                view = analyze_page(candidate, popup_lines(), popup_reader=reader)
                self.assertIsNone(view.quiz.submit)
                reader.assert_not_called()

    def test_without_reader_or_with_existing_submit_no_focused_recovery_is_added(self):
        lines = popup_lines() + [line("提交", 1854, 1330, 38, 21)]
        reader = Mock()
        view = analyze_page(blue_button_image(), lines, popup_reader=reader)
        self.assertIs(view.quiz.submit, lines[-1])
        reader.assert_not_called()
        view = analyze_page(blue_button_image(), popup_lines())
        self.assertIsNone(view.quiz.submit)

    def test_missing_submit_stops_before_changing_option_state(self):
        worker = AutomationWorker(Settings(save_debug_frames=False),
            WindowInfo(1, "test", "test", 0, 0, WIDTH, HEIGHT), queue.Queue(), threading.Event())
        worker._click_screen = Mock()
        worker._sleep = Mock()
        worker._log = Mock()
        worker._save_debug = Mock()
        worker._set_popup_radio = Mock()
        worker._submit_popup_answer = Mock()
        quiz = QuizView(detected=True, kind="判断题", question="题干", signature="q",
            options=[QuizOption("A", "对", line("A、对", 335, 579, 57, 25)),
                     QuizOption("B", "错", line("B、错", 336, 649, 56, 24))],
            submit=None)
        frame = Mock()
        with self.assertRaisesRegex(NavigationFailed, "弹题未找到提交按钮"):
            worker._solve_popup_enumeration(quiz, frame)
        worker._set_popup_radio.assert_not_called()
        worker._submit_popup_answer.assert_not_called()
        worker._click_screen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
