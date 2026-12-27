"""单选题漏掉字母前缀、正文右移时，仍须按同一圆钮列定位并验证选择。"""
import queue
import threading
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.automation import AutomationWorker
from coursebot.capture import Frame
from coursebot.config import Settings
from coursebot.ocr import OcrLine
from coursebot.vision import PageView, detect_quiz
from coursebot.windows import WindowInfo


WIDTH, HEIGHT = 2560, 1528
RADIO_X = 396
OPTION_YS = (816, 918, 1020, 1122)


def line(text, x0, y0, x1, y1):
    return OcrLine(text, .99, x0, y0, x1, y1)


def popup_lines():
    return [
        line("单选题", 309, 631, 400, 663),
        line("遇到“两抢”案件时，下列做法不当的是", 381, 699, 821, 727),
        line("A、舍物保命", 441, 801, 595, 831),
        line("B、记住特征", 441, 905, 594, 932),
        # 全屏 OCR 漏掉“C、”，恢复出的选项正文比同列选项右移约 43px。
        line("立即报警", 484, 1005, 597, 1036),
        line("D、追赶犯罪分子", 442, 1110, 647, 1136),
        line("回答错误", 1254, 1300, 1374, 1331),
        line("提交", 1523, 1300, 1603, 1330),
    ]


def popup_image(selected="B"):
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for letter, cy in zip("ABCD", OPTION_YS):
        color = (255, 150, 60) if letter == selected else (255, 255, 255)
        cv2.circle(pixels, (RADIO_X, cy), 15, color, -1)
    return pixels


class PopupUnlabeledRadioRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.worker = AutomationWorker(
            Settings(save_debug_frames=False),
            WindowInfo(1, "test", "test", 0, 0, WIDTH, HEIGHT),
            queue.Queue(),
            threading.Event(),
        )
        self.worker._sleep = Mock()
        self.worker._log = Mock()
        self.worker._save_debug = Mock()

    def test_shifted_unlabeled_option_resolves_shared_radio_column(self):
        quiz = detect_quiz(popup_lines(), WIDTH, HEIGHT)
        self.assertEqual([o.letter for o in quiz.options], list("ABCD"))
        self.assertEqual(quiz.options[2].line.x0, 484)
        frame = Frame(popup_image("B"), 0, 0, 0)
        controls = self.worker._popup_radio_controls(frame, quiz)
        self.assertEqual(set(controls), set("ABCD"))
        self.assertLessEqual(abs(controls["C"][0][0] - RADIO_X), 3)
        self.assertLessEqual(abs(controls["C"][0][1] - OPTION_YS[2]), 3)
        self.assertEqual(self.worker._popup_selected_letters(frame, quiz), {"B"})

    def test_shifted_option_click_selects_and_verifies_real_control(self):
        quiz = detect_quiz(popup_lines(), WIDTH, HEIGHT)
        state = {"selected": "B"}
        base = popup_image("B")

        def grab():
            return Frame(popup_image(state["selected"]), 0, 0, 0)

        def click(x, y, _label):
            for letter, cy in zip("ABCD", OPTION_YS):
                if abs(x - RADIO_X) <= 3 and abs(y - cy) <= 2:
                    state["selected"] = letter
                    return
            self.fail(f"clicked outside real radio controls: {(x, y)}")

        self.worker._grab = grab
        self.worker._click_screen = click
        self.worker._scan = Mock(return_value=PageView(
            WIDTH, HEIGHT, [], quiz=quiz))
        frame, confirmed = self.worker._set_popup_radio(
            quiz, "C", Frame(base, 0, 0, 0))
        self.assertTrue(confirmed)
        self.assertEqual(state["selected"], "C")
        self.assertEqual(self.worker._popup_selected_letters(frame, quiz), {"C"})


if __name__ == "__main__":
    unittest.main()
