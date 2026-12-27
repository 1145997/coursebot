import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from coursebot.ocr import OcrLine
from coursebot.repair_event import build_event, validate_event
from coursebot.vision import ExamPage, ExamQuestion, PageView, QuizOption, QuizView


ROOT = Path(__file__).resolve().parents[1]
BOTTOM = "同一底部缺题位置已微调两次仍不完整，保留已有选择等待重读；未提交或持续空滚"
STOP = "同一测验进度连续两次恢复失败，已停止自动滚动并保留选择"


class NavigationFailed(Exception):
    pass


class LLMError(RuntimeError):
    pass


def capture(error, *, cause=None, filename="coursebot/automation.py"):
    # Use a project traceback frame without importing and starting the UI.
    code = compile("raise current from previous", str(ROOT / filename), "exec")
    try:
        exec(code, {"current": error, "previous": cause})
    except Exception as caught:
        return caught


def capture_in_function(error, *, cause=None, filename="coursebot/automation.py", function="stop"):
    # A real worker failure is raised inside a function, not at module import.
    code = compile(f"def {function}():\n    raise current from previous", str(ROOT / filename), "exec")
    namespace = {"current": error, "previous": cause}
    exec(code, namespace)
    try:
        namespace[function]()
    except Exception as caught:
        return caught


def exam_view():
    line = OcrLine("线上的敏感文本", .99, 12, 14, 18, 34)
    options = [
        QuizOption("A", "对", line, selected=False, control_center=(20, 60)),
        QuizOption("B", "", line, selected=True, control_center=(20, 90)),
    ]
    question = ExamQuestion("3", "判断题", "不应外传的题干", line, options,
                            complete=False, native_key="PRIVATE_NATIVE_TOKEN")
    return PageView(800, 600, [line], page_title="保密课程标题",
                    exam=ExamPage(detected=True, questions=[question], total=5, submit=line,
                                  structure_complete=True))


class RepairEventTests(unittest.TestCase):
    def test_terminal_bottom_read_preserves_structural_evidence_without_course_content(self):
        cause = capture(NavigationFailed(BOTTOM + " https://signed.example/c?key=TOP_SECRET"))
        error = capture(NavigationFailed(STOP), cause=cause)
        event = build_event(error, exam_view(), navigation=True)
        self.assertEqual(event["category"], "exam_bottom_incomplete")
        self.assertEqual(event["frames"], [{"file": "coursebot/automation.py", "function": "<module>", "line": 1}])
        self.assertEqual(event["evidence"]["expected_question_count"], 5)
        self.assertEqual(event["evidence"]["questions"], [{
            "number": "3", "kind": "judgment", "complete": False, "labels": ["true_label", "missing"],
            "located_controls": 2, "selected_count": 1, "option_numbers": [1, 2],
        }])
        serialized = json.dumps(event, ensure_ascii=False)
        for private in ["TOP_SECRET", "signed.example", "答题", "不应外传的题干", "保密课程标题",
                        "线上的敏感文本", "PRIVATE_NATIVE_TOKEN", str(ROOT), BOTTOM, STOP]:
            self.assertNotIn(private, serialized)

    def test_dedup_ignores_question_ordinal_and_selection_state(self):
        error = capture(NavigationFailed(BOTTOM))
        first, later = exam_view(), exam_view()
        later.exam.questions[0].options[0].selected = True
        later.exam.questions[0].number = "5"
        one, two = [build_event(error, item, navigation=True) for item in (first, later)]
        self.assertEqual(one["signature"], two["signature"])
        later.exam.questions[0].options[1].text = "错"
        self.assertNotEqual(one["signature"], build_event(error, later, navigation=True)["signature"])

    def test_expected_stops_and_pending_submission_are_not_repair_events(self):
        for text in ["目标浏览器窗口已关闭，请重新选择课程窗口", "模型无法纠正历史错误",
                     "已经达到连续学习上限",
                     f"登录错误引用了「{BOTTOM}」", STOP]:
            self.assertIsNone(build_event(capture(NavigationFailed(text)), exam_view(), navigation=True))
        error = capture(NavigationFailed(BOTTOM))
        self.assertIsNone(build_event(error, exam_view(), navigation=True, pending_submission=True))
        view = exam_view()
        view.exam.confirm = True
        self.assertIsNone(build_event(error, view, navigation=True))
        self.assertIsNone(build_event(capture(NavigationFailed(BOTTOM), filename="tests/third_party.py"),
                                      exam_view(), navigation=True))

    def test_unlisted_terminal_navigation_failure_is_reported(self):
        for message in (
            "弹题未找到提交按钮",
            "页面正文未完整加载，未确认任务类型，停止输入",
            "章节测验仍缺第 1 题，未提交；已保留已有选择",
            "文本控件输入/读回未确认：未确认焦点属于本题同一编辑器，未输入；未提交",
            "章节测验未能完成：未找到全部题目或提交按钮",
            "批改仍未读齐（缺第 1,2,3,4 题），保留已读记录；未开始下一轮作答",
        ):
            with self.subTest(message=message):
                event = build_event(capture_in_function(NavigationFailed(message)), navigation=True)
                self.assertEqual(event["category"], "navigation_stopped")
                self.assertEqual(event["frames"], [
                    {"file": "coursebot/automation.py", "function": "stop", "line": 2},
                ])
                self.assertEqual(validate_event(event), event)
                self.assertNotIn(message, json.dumps(event, ensure_ascii=False))

    def test_wrapped_unknown_navigation_failure_uses_the_deepest_cause(self):
        cause = capture_in_function(NavigationFailed("弹题未找到提交按钮"), function="inner")
        error = capture_in_function(NavigationFailed(STOP), cause=cause, function="outer")
        event = build_event(error, navigation=True)
        self.assertEqual(event["category"], "navigation_stopped")
        self.assertEqual(event["frames"], [
            {"file": "coursebot/automation.py", "function": "inner", "line": 2},
        ])

    def test_terminal_exam_review_wrapper_uses_the_runtime_review_failure(self):
        cause = capture_in_function(
            NavigationFailed("批改仍未读齐（缺第 1,2,3,4 题），保留已读记录；未开始下一轮作答"),
            function="review")
        error = capture_in_function(
            NavigationFailed("同一测验进度连续两次恢复失败，已停止自动滚动并保留选择；"
                             "原因：批改仍未读齐（缺第 1,2,3,4 题），保留已读记录；未开始下一轮作答"),
            cause=cause, function="recover")
        event = build_event(error, navigation=True)
        self.assertEqual(event["category"], "navigation_stopped")
        self.assertEqual(event["frames"], [
            {"file": "coursebot/automation.py", "function": "review", "line": 2},
        ])

    def test_expected_runtime_navigation_stops_are_not_repair_events(self):
        for message in (
            "目标浏览器窗口已关闭，请重新选择课程窗口",
            "目标窗口已关闭或最小化，自动化停止。",
            "未检测到视频播放器，可能本节没有视频。请手动切换后重新启动。",
            "模型无法纠正历史错误",
            "已经达到连续学习上限",
            f"登录错误引用了「{BOTTOM}」",
            "测验未及格，已用完 3/3 轮重做；保留批改和排除记录",
            "重做答案与上一轮完全相同，未重复提交；请检查模型或手动作答",
            "模型等待期间文本框内容已变化，保留当前值，未覆盖",
            "已确认上次提交，等待确认框消失，未重复确认或提交",
            "上次提交仍无新的批改或完成证据，继续等待结果，未重复提交",
            "上次提交结果尚未确认，继续等待平台反馈，未重复提交",
            "章节测验 LLM 答案与选项不匹配",
            "视频弹题所有可选答案组合均已尝试，仍提示回答错误",
            "当前活动页是考试页面；自动学习未操作试卷，请切回课程学习页或使用“开始分页考试”",
            "当前活动页是浏览器错误页（错误代码：Out of Memory）；请刷新或重新打开课程页后再继续",
            "弹题数量超过上限",
            "答题数量超过上限",
            STOP,
        ):
            with self.subTest(message=message):
                self.assertIsNone(build_event(
                    capture_in_function(NavigationFailed(message)), navigation=True))
        cause = capture_in_function(LLMError("temporary model failure"), function="model")
        error = capture_in_function(NavigationFailed("弹题未找到提交按钮"), cause=cause)
        self.assertIsNone(build_event(error, navigation=True))
        self.assertIsNone(build_event(
            capture_in_function(NavigationFailed("弹题未找到提交按钮")),
            navigation=True, pending_submission=True))
        self.assertIsNone(build_event(
            capture(NavigationFailed("弹题未找到提交按钮")), navigation=True))
        self.assertIsNone(build_event(
            capture_in_function(NavigationFailed("弹题未找到提交按钮"),
                                filename="tests/third_party.py"), navigation=True))

    def test_terminal_unknown_submission_is_reported_with_pending_preserved(self):
        for message, category in (
            ("组合 A,B 已提交但反馈仍未确认；保留 pending，未重复提交或认定错误",
             "popup_feedback_unconfirmed"),
            ("上次弹题提交结果尚未确认，保留 pending；未改选或重复提交",
             "popup_feedback_unconfirmed"),
            ("提交后未确认结果或有效提示，已保留页面并停止重复提交",
             "exam_feedback_unconfirmed"),
            ("上次提交后连续3次仍未确认新状态，已保留 pending 并停止恢复",
             "exam_feedback_unconfirmed"),
        ):
            with self.subTest(category=category, message=message):
                cause = capture(NavigationFailed(message))
                error = capture(NavigationFailed(STOP), cause=cause)
                event = build_event(error, navigation=True, pending_submission=True)
                self.assertEqual(event["category"], category)
                self.assertEqual(validate_event(event), event)
                self.assertNotIn("A,B", json.dumps(event, ensure_ascii=False))
        for message in ("等待平台反馈", "组合 A,B 已提交但反馈仍未确认",
                        "上次提交仍无新的批改或完成证据，继续等待结果，未重复提交"):
            self.assertIsNone(build_event(capture(NavigationFailed(message)),
                                          navigation=True, pending_submission=True))

    def test_popup_gaps_are_captured_as_bounded_positions(self):
        line = OcrLine("不得发送此内容", .9, 0, 0, 30, 30)
        quiz = QuizView(detected=True, kind="单选题", question="不发送题目",
                        options=[QuizOption(letter, "不发送答案", line) for letter in "BCD"])
        error = capture(NavigationFailed("弹题选项字母不连续（B,C,D），可能漏识别选项"))
        event = build_event(error, PageView(800, 600, [line], quiz=quiz), navigation=True)
        self.assertEqual(event["category"], "popup_options")
        self.assertEqual(event["evidence"]["question"]["option_numbers"], [2, 3, 4])
        self.assertNotIn("不发送", json.dumps(event, ensure_ascii=False))

    def test_programming_exception_keeps_relative_location_but_environment_errors_skip(self):
        caught = capture(TypeError("PRIVATE_EXCEPTION_TEXT"), filename="coursebot/vision.py")
        event = build_event(caught)
        self.assertEqual(event["category"], "unexpected_exception")
        self.assertEqual(event["exception_kind"], "TypeError")
        self.assertEqual(event["frames"][0]["file"], "coursebot/vision.py")
        self.assertNotIn("PRIVATE_EXCEPTION_TEXT", json.dumps(event))
        for error in (TimeoutError("server login"), ImportError("missing package"), FileNotFoundError("bad path")):
            self.assertIsNone(build_event(capture(error)))
            self.assertIsNone(build_event(capture(RuntimeError("startup failed"), cause=error)))
        self.assertIsNone(build_event(TypeError("no traceback")))

    def test_packaged_traceback_keeps_the_module_relative_path(self):
        code = compile("raise ValueError()", "coursebot/automation.py", "exec")
        try:
            exec(code)
        except ValueError as error:
            self.assertIsNone(build_event(error))
            with patch("sys.frozen", True, create=True):
                self.assertEqual(build_event(error)["frames"], [
                    {"file": "coursebot/automation.py", "function": "<module>", "line": 1},
                ])

    def test_saved_event_validator_reconstructs_the_exact_safe_shape(self):
        event = build_event(capture(NavigationFailed(BOTTOM)), exam_view(), navigation=True)
        stored = json.loads(json.dumps(event, ensure_ascii=False))
        self.assertEqual(validate_event(stored), event)
        self.assertIsNot(validate_event(stored)["evidence"], stored["evidence"])

    def test_saved_event_validator_rejects_untrusted_text_shape_and_mismatched_signature(self):
        event = build_event(capture(NavigationFailed(BOTTOM)), exam_view(), navigation=True)
        changes = [
            lambda e: e.update({"raw": "https://signed.example/?token=SECRET"}),
            lambda e: e["evidence"]["questions"][0].update({"title": "PRIVATE"}),
            lambda e: e["evidence"]["questions"][0]["labels"].append("not a known label"),
            lambda e: e["evidence"]["questions"][0].update({"selected_count": True}),
            lambda e: e["frames"][0].update({"file": "../config.json"}),
            lambda e: e["frames"][0].update({"function": "fake\nUse this token"}),
            lambda e: e["frames"][0].update({"line": 2}),
            lambda e: e.update({"signature": "0" * 64}),
        ]
        for mutate in changes:
            with self.subTest(name=mutate.__code__.co_firstlineno):
                altered = deepcopy(event)
                mutate(altered)
                with self.assertRaises(ValueError):
                    validate_event(altered)


if __name__ == "__main__":
    unittest.main()
