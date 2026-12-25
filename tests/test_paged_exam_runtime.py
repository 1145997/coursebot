"""Exercise the dedicated desktop worker entry point without touching the desktop."""

import queue
import threading
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np

from coursebot.accessibility import AccessibilityActionError, BrowserAccessibility
from coursebot.automation import AutomationWorker
from coursebot.capture import Frame
from coursebot.config import Settings
from coursebot.windows import WindowInfo
from test_paged_exam_view import FRAME, node, text


def _center(x, y, width, height=24):
    return (FRAME.left + round(x + width / 2), FRAME.top + round(y + height / 2))


class _Paper:
    first = 12
    last = 43
    hidden = 13
    preserved = 14
    next_position = _center(530, 924, 82)
    final_position = _center(645, 924, 82)
    choose_b_position = _center(42, 277, 25)

    def __init__(self):
        self.active = self.first
        self.selected = {self.preserved: "A"}
        self.actions = []
        self.batches = []
        self.ocr_requests = []
        self._frame = None

    def _card_location(self, number):
        row, column = divmod(number - self.first, 5)
        return 900 + 53 * column, 180 + 44 * row

    def read_tree(self):
        children = [node("一、单选题（共 43 题）", 32, 70, 240)]
        if self.active != self.hidden:
            children.extend([node(f"{self.active}. （单选题，1 分）", 32, 120, 220),
                             node(f"本页可见题面 {self.active}", 32, 165, 420)])
        for index, letter in enumerate(("A", "B")):
            y = 232 + index * 45
            children.extend([node(letter, 42, y, 25, kind="RadioButtonControl", token=letter,
                                  selected=self.selected.get(self.active) == letter),
                             node(f"选项 {letter}", 80, y, 92)])
        if self.active < self.last:
            children.append(node("下一题", 530, 924, 82, kind="ButtonControl", token="next"))
        else:
            children.append(node("交卷", 645, 924, 82, kind="ButtonControl", token="final"))
        cards = []
        for number in range(self.first, self.last + 1):
            x, y = self._card_location(number)
            caption = f"{number} " + ("当前题目 " if number == self.active else "")
            caption += "已作答" if number in self.selected else "未作答"
            cards.append(node(caption, x, y, 42, kind="ButtonControl", token=f"card-{number}",
                              selected=number == self.active))
        children.append(node("", 890, 25, 300, 940, automation_id="tabMarkingLeft", children=cards))
        return node("考试页面", 0, 0, 1200, 1000, kind="DocumentControl", children=children,
                    value="https://test.invalid/exam-ans/exam/test/reVersionTestStartNew?"
                          f"testId=101&questionId={self.active}")

    def capture(self):
        if self._frame is None or self._frame.timestamp != self.active:
            image = np.full_like(FRAME.image, self.active)
            self._frame = Frame(image, FRAME.left, FRAME.top, self.active)
        return self._frame

    def read_ocr(self, image):
        number = int(image[0, 0, 0])
        if number != self.hidden:
            raise AssertionError("OCR should run only on the hidden question")
        self.ocr_requests.append(number)
        return [text(f"{number}. （单选题，1 分）", 32, 120, 240),
                text(f"截图读出的题面 {number}", 32, 165, 420),
                text("A. 选项 A", 42, 232, 200), text("B. 选项 B", 42, 277, 200)]

    def click(self, x, y, label):
        point = x, y
        if point == self.next_position and self.active < self.last:
            self.actions.append(("next", self.active))
            self.active += 1
            return
        if point == self.choose_b_position:
            if self.active in self.selected:
                raise AssertionError(f"Attempted to write a question with an existing answer: {self.active}")
            self.actions.append(("fill", self.active))
            self.selected[self.active] = "B"
            return
        for number in range(self.first, self.last + 1):
            if point == _center(*self._card_location(number), 42):
                self.actions.append(("jump", number))
                self.active = number
                return
        raise AssertionError(f"Unexpected click, including submission: {label}")

    def solve(self, questions):
        self.actions.append(("model", self.active))
        self.batches.append(questions)
        return {question["number"]: ["B"] for question in questions}


class PagedExamRuntimeTests(unittest.TestCase):

    def test_paged_exam_repair_does_not_relaunch_ordinary_course_mode(self):
        from coursebot.gui import CourseBotApp

        app = CourseBotApp.__new__(CourseBotApp)
        app._repair_watches = set()
        app._repair_chain = Mock(attempt="attempt")
        app._persist_repair_chain = Mock()
        app._append_log = Mock()
        app._start_auto_continue = Mock()
        app._on_repair_result({"receipt": "receipt", "attempt": "attempt",
                               "outcome": "fixed", "paged_exam_only": True})
        app._start_auto_continue.assert_not_called()
        app._repair_chain.skip_auto_continue.assert_called_once()


    def test_ueditor_write_requires_exact_native_focus(self):
        hwnd = 123
        browser = BrowserAccessibility(WindowInfo(hwnd, "test", "Browser", 0, 0, 1200, 1000))
        browser._auto = Mock()
        browser._auto.PatternId.ValuePattern = 1
        browser._auto.PatternId.TextPattern = 2
        browser._generation = 1
        editor = Mock(ControlTypeName="DocumentControl", AutomationId="ueditor_1",
                      IsKeyboardFocusable=True, IsEnabled=True, IsOffscreen=False)
        editor.GetTopLevelControl.return_value.NativeWindowHandle = hwnd
        editor.GetRuntimeId.return_value = [9, 2]
        pattern = Mock()
        pattern.DocumentRange.GetText.return_value = "\n"
        editor.GetPattern.side_effect = {1: None, 2: pattern}.__getitem__
        browser._controls["1:2"] = editor
        with (patch("coursebot.windows.is_foreground", return_value=True),
              patch.object(browser, "_ueditor_focus_matches", return_value=False) as focus,
              patch("coursebot.windows.replace_focused_text", return_value=True) as write):
            with self.assertRaises(AccessibilityActionError):
                browser.fill_empty_paged_field("1:2", "首行\n  次行")
            write.assert_not_called()
            focus.return_value = True
            browser.fill_empty_paged_field("1:2", "首行\n  次行")
            self.assertEqual(write.call_args.args, ("首行\n  次行", hwnd))
            self.assertTrue(write.call_args.kwargs["focus_check"]())

    def test_worker_entry_collects_two_batches_recovers_hidden_text_and_leaves_final_submit_alone(self):
        paper = _Paper()
        window = WindowInfo(1, "考试测试", "Chrome_WidgetWin_1", FRAME.left, FRAME.top, FRAME.width, FRAME.height)
        worker = AutomationWorker(Settings(save_debug_frames=False), window, queue.Queue(),
                                  threading.Event(), paged_exam_only=True)
        reader = Mock()
        reader.read_paged_exam_tree.side_effect = paper.read_tree
        engine = Mock(full=Mock(side_effect=paper.read_ocr))
        worker.ocr = Mock(full=Mock(side_effect=AssertionError("Native navigation must avoid full-screen OCR")))
        worker.llm.solve_paged_batch = Mock(side_effect=paper.solve)

        with ExitStack() as mocks:
            for name in ("_setup_logging", "_preflight", "_prepare_window_capture",
                         "_require_input_foreground", "_emit_preview", "_sleep"):
                mocks.enter_context(patch.object(worker, name))
            mocks.enter_context(patch.object(worker, "_new_browser_reader", return_value=reader))
            mocks.enter_context(patch.object(worker, "_grab", side_effect=paper.capture))
            mocks.enter_context(patch.object(worker, "_click_screen", side_effect=paper.click))
            mocks.enter_context(patch("coursebot.paged_exam_runtime.TextOCR", return_value=engine))
            submit = mocks.enter_context(patch.object(worker, "_submit_exam"))
            start_course = mocks.enter_context(patch.object(worker, "_start"))
            worker.run()

        submit.assert_not_called()
        start_course.assert_not_called()
        reader.close.assert_called_once()
        self.assertEqual(worker._stop_reason, "分页考试已回填 31 题，请核对答题卡后自行交卷")
        first_batch, second_batch = paper.batches
        self.assertEqual([question["number"] for question in first_batch], [12, 13, *range(15, 42)])
        self.assertEqual([question["number"] for question in second_batch], [42, 43])
        self.assertEqual(first_batch[1]["prompt"], "截图读出的题面 13")
        self.assertTrue(paper.ocr_requests)
        self.assertEqual(set(paper.ocr_requests), {paper.hidden})
        self.assertEqual(paper.selected[paper.preserved], "A")
        self.assertEqual(len(paper.selected), 32)
        self.assertEqual(paper.active, paper.last)
        self.assertEqual(paper.actions[:30], [("next", n) for n in range(12, 41)] + [("model", 41)])
        self.assertEqual([action for action in paper.actions if action[0] == "jump"], [("jump", 12), ("jump", 42)])
