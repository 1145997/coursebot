"""弹题末项漏掉字母前缀且前项换行时，仍按实际正文补回并点击同一控件列。"""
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
from coursebot.vision import analyze_page, detect_quiz
from coursebot.windows import WindowInfo


WIDTH, HEIGHT = 2560, 1528


def line(text, x0, y0, x1, y1):
    return OcrLine(text, .99, x0, y0, x1, y1)


def popup_lines(*, include_c=True, c_text="激发大学生参加学习与安全教育活动的积极性"):
    lines = [
        line("多选题", 310, 579, 401, 611),
        line("绪论学习的重要意义", 384, 650, 617, 674),
        # A 换行到第二行，使 A/B 基线间距大于单行选项的行距。
        line("A、使各位同学了解大学生安全教育目标与任务、内涵与特点，了解大学生安全教育内容的整体",
             445, 751, 1546, 777),
        line("结构", 442, 785, 502, 817),
        line("B、学习安全教育的方法形式安全教育对大学生健康成长有重要意义",
             443, 890, 1228, 916),
    ]
    if include_c:
        # 实际全屏 OCR 漏掉“C、”，只读到正文行。
        lines.append(line(c_text, 487, 992, 1018, 1018))
    lines.extend([
        line("回答错误", 1320, 1249, 1440, 1280),
        line("提交", 1538, 1249, 1591, 1279),
    ])
    return lines


class PopupUnlabeledOptionRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)

    def test_trailing_unlabeled_option_after_wrapped_option_is_recovered(self):
        quiz = detect_quiz(popup_lines(), WIDTH, HEIGHT)
        self.assertEqual([o.letter for o in quiz.options], ["A", "B", "C"])
        c = quiz.options[2]
        self.assertEqual(c.text, "激发大学生参加学习与安全教育活动的积极性")
        self.assertEqual((c.line.x0, c.line.y0, c.line.x1, c.line.y1),
                         (487, 992, 1018, 1018))

    def test_recovery_does_not_borrow_feedback_or_invent_a_missing_trailing_row(self):
        quiz = detect_quiz(popup_lines(include_c=False), WIDTH, HEIGHT)
        self.assertEqual([o.letter for o in quiz.options], ["A", "B"])
        self.assertEqual([o.letter for o in quiz.options if "回答" in o.text], [])

    def test_recovered_option_is_available_without_extra_focused_ocr(self):
        reader = Mock(return_value=[])
        view = analyze_page(self.image, popup_lines(), popup_reader=reader)
        self.assertEqual([o.letter for o in view.quiz.options], ["A", "B", "C"])
        self.assertEqual(view.quiz.kind, "多选题")
        self.assertIsNotNone(view.quiz.submit)
        reader.assert_not_called()

    def test_recovered_option_clicks_and_verifies_the_aligned_checkbox_column(self):
        quiz = detect_quiz(popup_lines(), WIDTH, HEIGHT)
        self.assertEqual([o.letter for o in quiz.options], ["A", "B", "C"])
        worker = AutomationWorker(Settings(save_debug_frames=False),
            WindowInfo(1, "test", "test", 0, 0, WIDTH, HEIGHT),
            queue.Queue(), threading.Event())
        worker._sleep = Mock()
        worker._log = Mock()
        worker._save_debug = Mock()

        checkbox_yes = (994, 1020)
        state = {"checked": False}
        base = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        for y in (751, 890, 992):
            cv2.rectangle(base, (383, y + 2), (409, y + 28), (255, 255, 255), -1)

        def click(x, y, _label):
            if 383 <= x <= 409 and checkbox_yes[0] <= y <= checkbox_yes[1]:
                state["checked"] = True

        def grab():
            pixels = base.copy()
            if state["checked"]:
                cv2.rectangle(pixels, (383, checkbox_yes[0]),
                              (409, checkbox_yes[1]), (255, 150, 60), -1)
            return Frame(pixels, 0, 0, 0)

        worker._click_screen = click
        worker._grab = grab
        frame = Frame(base.copy(), 0, 0, 0)
        frame, ok = worker._set_popup_combo(quiz, ["C"], frame)
        self.assertTrue(ok)
        self.assertTrue(state["checked"])
        self.assertEqual(worker._popup_selected_letters(frame, quiz), {"C"})


if __name__ == "__main__":
    unittest.main()
