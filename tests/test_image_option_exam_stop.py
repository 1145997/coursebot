"""图片选项题：可读文字不得误判；真实图片题本地 VLM 一次后枚举，不能无声开环。"""
import base64
import json
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from coursebot.automation import ExamProgress, NavigationFailed
from coursebot.config import Settings
from coursebot.exam_retry import question_identity
from coursebot.llm import LLMAnswer, LLMClient, LLMError
from coursebot.vision import (ExamQuestion, QuizOption, _build_exam_questions,
                             apply_native_exam_controls)
from test_exam_recovery import line, page, question, worker
from test_variable_radio_recovery import radio_case


def image_question(kind="单选题", complete=True, options=None):
    letters = "ABCD" if kind == "多选题" else "AB"
    if options is None:
        options = [
            QuizOption(letter, f"图片选项{letter}", line(f"图片选项{letter}", 160, 290 + index * 80),
                       False, (127, 303 + index * 80))
            for index, letter in enumerate(letters)
        ]
    return ExamQuestion("1", kind, "看图选择", line(f"1【{kind}】看图选择", 100, 200),
                        options, complete=complete, image_options=True)


def log_text(worker_like):
    return "\n".join(str(call.args[0]) for call in worker_like._log.call_args_list if call.args)


class ImageOptionVisionTests(unittest.TestCase):
    def test_wide_spacing_unlabeled_controls_are_flagged_and_placeholder_completed(self):
        q = question("1")
        q.text = "激光警示标识为()"
        q.complete = False
        view = page([q], total=1)
        image = np.full((1000, 1400, 3), 255, np.uint8)
        for index in range(4):
            cy = 320 + index * 180
            cv2.circle(image, (120, cy), 25, (220, 220, 220), 2)
        target = dict(number="1", key="image-question-1", kind="单选题",
                      bounds=(100, 100, 900, 900), stem_bounds=(100, 100, 900, 230),
                      type_bounds=(100, 100, 210, 120), option_bounds=None, choices=[])
        # 同页同型控件校准列，但选项区域没有任何可读文字，间距也远大于文字选项。
        sample = dict(number="9", key="calibration-question", kind="单选题",
                      bounds=(100, -500, 900, -100),
                      choices=[dict(letter="A", control_bounds=(100, -420, 140, -380)),
                               dict(letter="B", control_bounds=(100, -340, 140, -300))])
        apply_native_exam_controls(image, view, [target, sample])
        self.assertTrue(q.image_options)
        self.assertTrue(q.complete)
        self.assertEqual([option.text for option in q.options],
                         ["图片选项A", "图片选项B", "图片选项C", "图片选项D"])

    def test_text_options_are_not_flagged_as_image_options(self):
        q, view, image, groups = radio_case(count=2)
        apply_native_exam_controls(image, view, groups)
        self.assertFalse(q.image_options)
        self.assertTrue(q.complete)

    def test_native_text_recovered_by_short_reader_is_not_an_image_question(self):
        q, view, image, groups = radio_case(count=4)
        view.lines.clear()
        texts = iter(["2", "3", "4", "5"])
        apply_native_exam_controls(image, view, groups, line_reader=lambda crop: "",
                                    short_option_reader=lambda crop: next(texts, ""))
        self.assertFalse(q.image_options)
        self.assertTrue(q.complete)
        self.assertEqual([option.text for option in q.options], ["2", "3", "4", "5"])

    def test_pure_ocr_parser_flags_multiple_control_rows_without_option_text(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line("1【单选题】激光警示标识为()", 100, 200)]
        rows = [(300, 340, 127, 320, 20), (480, 520, 127, 500, 20)]
        with patch("coursebot.vision._exam_control_rows", return_value=rows):
            q = _build_exam_questions(image, lines, 1400, 1000, None)[0]
        self.assertTrue(q.image_options)
        self.assertTrue(q.complete)
        self.assertEqual([option.text for option in q.options], ["图片选项A", "图片选项B"])


class ImageOptionAutomationTests(unittest.TestCase):
    def fixture(self, first):
        view = page([first], total=1)
        w, frame = worker(view)
        selections = []

        def select(target, letters):
            selections.append((target.number, list(letters)))
            for option in target.options:
                option.selected = option.letter in letters
            return True

        w._select_exam_options = Mock(side_effect=select)
        return w, frame, view, selections

    def test_image_option_uses_local_vlm_once_without_text_model(self):
        first = image_question()
        w, frame, view, selections = self.fixture(first)
        w.llm.solve_image.return_value = LLMAnswer(
            ["B"], "", 0.9, "截图显示 B", "", 0.2)
        progress = ExamProgress()
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(w.llm.solve_image.call_count, 1)
        call = w.llm.solve_image.call_args
        self.assertEqual(call.args[0], first.text)
        self.assertEqual(call.args[1], ["A", "B"])
        self.assertIsInstance(call.args[2], bytes)
        self.assertGreater(len(call.args[2]), 100)
        self.assertEqual(call.args[3], "单选题")
        w.llm.solve.assert_not_called()
        self.assertEqual(progress.answered[first.key], {"B"})
        self.assertEqual(selections, [("1", ["B"])])
        self.assertIn(question_identity(first), progress.image_vlm_attempted)
        w._submit_exam.assert_called_once()
        self.assertIn("本地视觉模型", log_text(w))

    def test_image_option_falls_back_to_enumeration_when_vlm_fails(self):
        first = image_question()
        w, frame, view, selections = self.fixture(first)
        w.llm.solve_image.side_effect = LLMError("视觉模型不可用")
        progress = ExamProgress()
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(w.llm.solve_image.call_count, 1)
        w.llm.solve.assert_not_called()
        self.assertEqual(progress.answered[first.key], {"A"})
        self.assertEqual(selections, [("1", ["A"])])
        self.assertEqual(w._submit_exam.call_count, 1)
        logs = log_text(w)
        self.assertIn("图片选项枚举尝试 A", logs)
        self.assertIn("本地视觉模型未采用", logs)

    def test_image_multi_enumeration_uses_all_unfailed_letters(self):
        first = image_question("多选题")
        w, frame, view, selections = self.fixture(first)
        w.llm.solve_image.side_effect = LLMError("视觉模型不可用")
        progress = ExamProgress()
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(w.llm.solve_image.call_count, 1)
        w.llm.solve.assert_not_called()
        self.assertEqual(progress.answered[first.key], {"A", "B", "C", "D"})
        self.assertEqual(selections, [("1", ["A", "B", "C", "D"])])
        self.assertEqual(w._submit_exam.call_count, 1)

    def test_image_vlm_is_not_retried_after_first_attempt(self):
        first = image_question()
        w, frame, view, selections = self.fixture(first)
        progress = ExamProgress()
        progress.image_vlm_attempted.add(question_identity(first))
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        w.llm.solve_image.assert_not_called()
        w.llm.solve.assert_not_called()
        self.assertEqual(progress.answered[first.key], {"A"})
        self.assertEqual(selections, [("1", ["A"])])

    def test_readable_text_question_uses_text_model_not_vision(self):
        first = question("1")
        w, frame, view, selections = self.fixture(first)
        self.assertTrue(w._handle_exam(view, frame, _progress=ExamProgress()))
        w.llm.solve.assert_called_once()
        w.llm.solve_image.assert_not_called()
        self.assertEqual(selections, [("1", ["A"])])
        self.assertEqual(w._submit_exam.call_count, 1)

    def test_complete_image_structure_failure_raises_navigation_failed(self):
        cases = [
            image_question(options=[QuizOption("A", "", line("", 160, 300), False)]),
            image_question(),
        ]
        cases[1].image_options = False
        cases[1].options = [
            QuizOption("A", "", line("", 160, 300), False),
            QuizOption("B", "", line("", 160, 380), False),
        ]
        for first in cases:
            with self.subTest(image_options=first.image_options):
                w, frame, view, _selections = self.fixture(first)
                progress = ExamProgress()
                with self.assertRaises(NavigationFailed) as caught:
                    w._handle_exam(view, frame, _progress=progress)
                self.assertIn("图片选项未形成可作答结构", str(caught.exception))
                self.assertEqual(progress.answered, {})
                w.llm.solve_image.assert_not_called()
                w.llm.solve.assert_not_called()
                w._select_exam_options.assert_not_called()
                w._submit_exam.assert_not_called()
                self.assertFalse(w._stop_reason is None)

    def test_incomplete_image_question_does_not_stop_immediately(self):
        first = image_question(complete=False)
        w, frame, view, _selections = self.fixture(first)
        progress = ExamProgress()
        with self.assertRaises(NavigationFailed):
            w._handle_exam(view, frame, _progress=progress)
        self.assertEqual(progress.answered, {})
        w.llm.solve_image.assert_not_called()
        w.llm.solve.assert_not_called()
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()


class LocalVisionTransportTests(unittest.TestCase):
    def client(self, url="http://127.0.0.1:11434/api/chat", vlm_model="qwen2.5vl:3b"):
        client = LLMClient(Settings(
            llm_mode="local", local_api_url=url, local_model="qwen3:4b",
            local_vlm_model=vlm_model, save_debug_frames=False,
        ))
        client.session = Mock()
        return client

    def test_native_vlm_payload_uses_one_vision_request(self):
        client = self.client()
        response = Mock(status_code=200, text="")
        response.json.return_value = {
            "message": {"content": json.dumps({"answer": ["B"], "reason": "图中 B"})}
        }
        client.session.post.return_value = response
        image = b"fake-jpeg-bytes"
        answer = client.solve_image("看图", ["A", "B"], image)
        self.assertEqual(answer.letters, ["B"])
        self.assertEqual(client.session.post.call_count, 1)
        payload = client.session.post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5vl:3b")
        self.assertEqual(payload["messages"][1]["images"],
                         [base64.b64encode(image).decode("ascii")])
        self.assertNotIn("think", payload)
        self.assertNotIn("format", payload)

    def test_openai_compatible_vlm_payload_sends_image_url(self):
        client = self.client(url="http://127.0.0.1:1234/v1/chat/completions")
        response = Mock(status_code=200, text="")
        response.json.return_value = {
            "choices": [{"message": {"content": json.dumps({"answer": ["A"]})}}]
        }
        client.session.post.return_value = response
        image = b"fake-jpeg-bytes"
        answer = client.solve_image("看图", ["A", "B"], image)
        self.assertEqual(answer.letters, ["A"])
        payload = client.session.post.call_args.kwargs["json"]
        content = payload["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith(
            f"data:image/jpeg;base64,{base64.b64encode(image).decode('ascii')}"))

    def test_vision_request_is_not_retried_after_http_failure(self):
        client = self.client()
        client.session.post.return_value = Mock(status_code=503, text="busy")
        with self.assertRaises(LLMError):
            client.solve_image("看图", ["A", "B"], b"fake-jpeg-bytes")
        self.assertEqual(client.session.post.call_count, 1)

    def test_missing_local_vision_model_never_sends_request(self):
        client = self.client(vlm_model="")
        with self.assertRaises(LLMError):
            client.solve_image("看图", ["A", "B"], b"fake-jpeg-bytes")
        client.session.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
