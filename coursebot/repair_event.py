"""Build a repair request without passing course content or machine credentials."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .vision import PageView


_SOURCE_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_FILE = re.compile(r"(?:main\.py|coursebot/[a-zA-Z_][a-zA-Z_0-9]*\.py)\Z")
_FUNCTION = re.compile(r"(?:[a-zA-Z_][a-zA-Z_0-9]*|<module>|<lambda>|<listcomp>|<genexpr>)\Z")
_QUESTION_NUMBER = re.compile(r"[1-9][0-9]{0,2}(?:\.[1-9][0-9]{0,2})?\Z")
_OPTION_LETTER = re.compile(r"[A-P]\Z")

_KINDS = {
    "单选题": "single", "多选题": "multiple", "不定项选择题": "multiple",
    "判断题": "judgment", "填空题": "blank", "简答题": "short_answer",
    "名词解释": "definition", "论述题": "essay", "计算题": "calculation",
}
_TRUE_LABELS = frozenset(("对", "正确", "是", "真", "√", "✓", "true"))
_FALSE_LABELS = frozenset(("错", "错误", "否", "假", "×", "✕", "false"))

# Only terminal recovery failures are routed to repair. Ordinary waits remain local.
_POPUP_PENDING_STOP = re.compile(
    r"组合 [A-P](?:,[A-P]){0,15} 已提交但反馈仍未确认；保留 pending，未重复提交或认定错误\Z"
)
_PENDING_STOP_CATEGORIES = frozenset({"popup_feedback_unconfirmed", "exam_feedback_unconfirmed"})
_NAVIGATION_MARKERS = (
    ("paged_exam_stopped", "分页考试处理停止："),
    ("exam_bottom_incomplete", "同一底部缺题位置已微调两次仍不完整"),
    ("exam_submit_missing", "测验底部提交入口仍未确认"),
    ("exam_case_structure", "共用案例题父子结构或题量未完整核验"),
    ("exam_case_structure", "共用案例题子题序号不完整或父叶冲突"),
    ("exam_text_readback", "文本题当前值读取未确认，已只读重查3次"),
    ("exam_text_readback", "文本填写后读回不一致，未计为已答"),
    ("popup_options", "播放器弹题尚未识别完整，已停止播放输入"),
    ("popup_options", "弹题选项识别失败，需人工处理"),
    ("popup_options", "题目选项识别失败，需人工处理"),
    ("popup_options", "弹题选项字母不连续（"),
    ("popup_feedback_unconfirmed", "上次弹题提交结果尚未确认，保留 pending；未重复提交"),
    ("popup_feedback_unconfirmed", "上次弹题提交结果尚未确认，保留 pending；未改选或重复提交"),
    ("popup_continue_unconfirmed", "弹题结果继续操作尚未确认，已保留页面"),
    ("exam_feedback_unconfirmed", "提交后未确认结果或有效提示，已保留页面并停止重复提交"),
    ("exam_feedback_unconfirmed", "重做提交后未确认新的批改或未及格提示，保留页面；未重复提交"),
    ("exam_feedback_unconfirmed", "上次提交后连续3次仍未确认新状态，已保留 pending 并停止恢复"),
    ("chapter_footer_missing", "正文连续滚动无变化，但未确认下一节按钮"),
    ("chapter_footer_missing", "长正文查找达到上限，尚未确认页尾导航"),
)
# These terminal stops are normal outcomes, environment/user conditions, or
# model/configuration limits. Do not start a code-repair task for them.
_EXPECTED_NAVIGATION_STOPS = (
    "目标浏览器窗口已关闭",
    "目标窗口已关闭或最小化",
    "未检测到视频播放器",
    "用户停止",
    "模型无法纠正历史错误",
    "已经达到连续学习上限",
    "登录错误引用了",
    "测验未达到及格线",
    "测验未及格，已用完",
    "重做答案与上一轮完全相同",
    "模型等待期间文本框内容已变化",
    "已确认上次提交，等待确认框消失",
    "上次提交仍无新的批改或完成证据",
    "上次提交结果尚未确认",
    "等待平台反馈",
    "组合 ",
    "当前有遮罩弹窗",
    "当前测验身份或完整清单未确认",
    "当前活动页是考试页面",
    "当前活动页是浏览器错误页",
    "当前须完整显示唯一待检查的填空编辑器",
    "当前未识别到章节测验",
    "当前页未识别到章节测验",
    "章节测验 LLM 答题失败",
    "LLM 答题失败",
    "LLM 答案与页面选项不匹配",
    "章节测验 LLM 答案与选项不匹配",
    "视频弹题所有可选答案组合均已尝试",
    "弹题数量超过上限",
    "答题数量超过上限",
    "同一测验进度连续两次恢复失败",
)
_OPERATIONAL_EXCEPTIONS = frozenset((
    "StopAutomation", "NavigationFailed", "ForegroundRecheck", "ExamRecoveryWait", "ExamModelResponseWait",
    "LLMError", "LLMStalledError", "RepeatedRejectedAnswer", "OcrError",
))
_EXCEPTION_KINDS = frozenset((
    "AssertionError", "AttributeError", "IndexError", "KeyError", "NameError",
    "NotImplementedError", "RuntimeError", "TypeError", "UnboundLocalError",
    "ValueError", "ZeroDivisionError",
))
_CATEGORIES = (frozenset(category for category, _ in _NAVIGATION_MARKERS)
               | _PENDING_STOP_CATEGORIES | {"unexpected_exception", "navigation_stopped"})
_EVIDENCE_KINDS = frozenset(_KINDS.values()) | {"unknown"}
_LABEL_STATES = frozenset(("true_label", "false_label", "present", "missing"))
_SPECIAL_FUNCTIONS = frozenset(("<module>", "<lambda>", "<listcomp>", "<genexpr>"))


def _frames(error: BaseException) -> list[dict[str, Any]]:
    """Read only the traceback's source locations. Do not read source lines."""
    frames = []
    trace = error.__traceback__
    while trace is not None:
        code = trace.tb_frame.f_code
        pathname = Path(code.co_filename)
        path = ""
        if pathname.is_absolute():
            try:
                path = pathname.resolve().relative_to(_SOURCE_ROOT).as_posix()
            except (OSError, ValueError):
                pass
        elif getattr(sys, "frozen", False):
            # PyInstaller stores module-relative filenames in bundled code objects.
            path = pathname.as_posix()
        if _SOURCE_FILE.fullmatch(path) and _FUNCTION.fullmatch(code.co_name) and trace.tb_lineno > 0:
            frames.append({"file": path, "function": code.co_name, "line": trace.tb_lineno})
        trace = trace.tb_next
    return frames[-8:]


def _message(error: BaseException) -> str:
    return error.args[0] if error.args and type(error.args[0]) is str else ""


def _navigation_failure(error: BaseException) -> tuple[str, list[dict[str, Any]]] | None:
    # The worker wraps terminal stops with explicit causes. Match the underlying
    # constant at a CourseBot raise site, never a substring of a page or server response.
    chain: list[BaseException] = []
    current = error
    for _ in range(8):
        chain.append(current)
        if current.__cause__ is None:
            break
        current = current.__cause__
    for item in chain:
        message = _message(item)
        matched = next((category for category, prefix in _NAVIGATION_MARKERS
                        if message.startswith(prefix)), None)
        if matched is None and _POPUP_PENDING_STOP.fullmatch(message):
            matched = "popup_feedback_unconfirmed"
        if matched:
            frames = _frames(item)
            if frames and frames[-1]["file"] == "coursebot/automation.py":
                return matched, frames
    for item in chain:
        if any(name in _OPERATIONAL_EXCEPTIONS and name != "NavigationFailed"
               for name in (kind.__name__ for kind in type(item).__mro__)):
            return None
    # Any other runtime NavigationFailed is a terminal recognition/automation
    # failure. Only real worker functions qualify; test and module-level stops
    # stay filtered by their exact expected messages.
    for item in reversed(chain):
        if not any(kind.__name__ == "NavigationFailed" for kind in type(item).__mro__):
            continue
        if _message(item).startswith(_EXPECTED_NAVIGATION_STOPS):
            return None
        frames = _frames(item)
        if (frames and frames[-1]["file"] == "coursebot/automation.py"
                and frames[-1]["function"] not in _SPECIAL_FUNCTIONS):
            return "navigation_stopped", frames
    return None


def _is_operational_failure(error: BaseException) -> bool:
    for _ in range(8):
        if (not isinstance(error, Exception) or isinstance(error, (OSError, ImportError))
                or any(kind.__name__ in _OPERATIONAL_EXCEPTIONS for kind in type(error).__mro__)):
            return True
        if error.__cause__ is None:
            break
        error = error.__cause__
    return False


def _label_state(text: object, kind: str) -> str:
    clean = text.strip().casefold() if type(text) is str else ""
    if not clean:
        return "missing"
    if kind == "judgment":
        if clean in _TRUE_LABELS:
            return "true_label"
        if clean in _FALSE_LABELS:
            return "false_label"
    return "present"


def _row(item: Any) -> dict[str, Any]:
    kind = _KINDS.get(item.kind, "unknown")
    options = item.options[:16]
    return {
        "kind": kind,
        "labels": [_label_state(option.text, kind) for option in options],
        "option_numbers": [ord(option.letter) - 64 if type(option.letter) is str
                           and _OPTION_LETTER.fullmatch(option.letter) else None for option in options],
        "located_controls": sum(option.control_center is not None for option in options),
        "selected_count": sum(option.selected is True for option in options),
    }


def _page_evidence(view: PageView | None) -> dict[str, Any]:
    if view is None:
        return {"page": "unknown"}
    if view.exam.detected:
        rows = []
        # Group the unresolved questions first so truncation still preserves
        # evidence about gaps at the end of a long paper.
        for question in sorted(view.exam.questions, key=lambda item: item.complete is True)[:24]:
            row = _row(question)
            number = question.number
            if type(number) is str and _QUESTION_NUMBER.fullmatch(number):
                row["number"] = number
            row["complete"] = question.complete is True
            rows.append(row)
        evidence = {
            "page": "exam",
            "questions": rows,
            "visible_question_count": len(view.exam.questions),
            "submit_visible": view.exam.submit is not None,
            "compound": view.exam.compound is True,
            "native_structure_complete": view.exam.structure_complete is True,
        }
        if type(view.exam.total) is int and 0 < view.exam.total <= 999:
            evidence["expected_question_count"] = view.exam.total
        return evidence
    if view.quiz.detected:
        return {"page": "video_popup", "question": _row(view.quiz), "submit_visible": view.quiz.submit is not None}
    return {
        "page": "course",
        "visible_videos": len(view.videos),
        "visible_sections": len(view.sections),
        "next_visible": view.next_button is not None,
    }


def build_event(
    error: BaseException,
    view: PageView | None = None,
    *,
    navigation: bool = False,
    pending_submission: bool = False,
) -> dict[str, Any] | None:
    """Describe a terminal, code-relevant fault for a separate repair worker."""
    if navigation:
        match = _navigation_failure(error)
        if not match:
            return None
        category, frames = match
    else:
        if _is_operational_failure(error):
            return None
        frames = _frames(error)
        if not frames:
            return None
        category = "unexpected_exception"

    if ((pending_submission or (view is not None and view.exam.confirm))
            and category not in _PENDING_STOP_CATEGORIES):
        return None
    evidence = _page_evidence(view)
    event = {"schema": 1, "category": category, "frames": frames, "evidence": evidence}
    if not navigation:
        kind = type(error).__name__
        event["exception_kind"] = kind if kind in _EXCEPTION_KINDS else "other"
    event["signature"] = _event_signature(event)
    return event


def _event_signature(event: dict[str, Any]) -> str:
    evidence = event["evidence"]
    questions = evidence.get("questions", [])
    fault_shape = [(item["kind"], item["option_numbers"], item["labels"], item["located_controls"])
                   for item in questions if not item["complete"]]
    popup = evidence.get("question")
    if popup:
        fault_shape.append((popup["kind"], popup["option_numbers"], popup["labels"], popup["located_controls"]))
    # Include the original raise site and shape of the failure, but exclude window
    # state, selection counts, timestamps, and ordinal question positions.
    identity = [event["category"], event["frames"][-1], event.get("exception_kind"), evidence["page"], fault_shape]
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("ascii")).hexdigest()


def _fields(value: object, required: set[str], optional: tuple[str, ...] = ()) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError("Invalid repair event fields")
    keys = set(value)
    if not required <= keys <= required.union(optional):
        raise ValueError("Unexpected repair event fields")
    return value


def _enum(value: object, allowed: frozenset[str]) -> str:
    if type(value) is not str or value not in allowed:
        raise ValueError("Invalid repair event category or state")
    return value


def _integer(value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid repair event count")
    return value


def _boolean(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("Invalid repair event flag")
    return value


def _sequence(value: object, minimum: int, maximum: int) -> list[Any]:
    if type(value) is not list or not minimum <= len(value) <= maximum:
        raise ValueError("Invalid repair event list")
    return value


def _pattern(value: object, pattern: re.Pattern[str], maximum: int) -> str:
    if type(value) is not str or len(value) > maximum or not pattern.fullmatch(value):
        raise ValueError("Invalid repair event source location")
    return value


def _read_row(value: object, *, exam: bool = False) -> dict[str, Any]:
    fields = {"kind", "labels", "option_numbers", "located_controls", "selected_count"}
    if exam:
        fields.add("complete")
    row = _fields(value, fields, ("number",) if exam else ())
    labels = [_enum(label, _LABEL_STATES) for label in _sequence(row["labels"], 0, 16)]
    numbers = [None if number is None else _integer(number, 1, 16)
               for number in _sequence(row["option_numbers"], len(labels), len(labels))]
    result = {
        "kind": _enum(row["kind"], _EVIDENCE_KINDS),
        "labels": labels,
        "option_numbers": numbers,
        "located_controls": _integer(row["located_controls"], 0, len(labels)),
        "selected_count": _integer(row["selected_count"], 0, len(labels)),
    }
    if exam:
        result["complete"] = _boolean(row["complete"])
        if "number" in row:
            result["number"] = _pattern(row["number"], _QUESTION_NUMBER, 7)
    return result


def _read_evidence(value: object) -> dict[str, Any]:
    page = value.get("page") if type(value) is dict else None
    if type(page) is not str:
        raise ValueError("Invalid repair event page")
    if page == "exam":
        observed = _fields(value, {"page", "questions", "visible_question_count", "submit_visible",
                                   "compound", "native_structure_complete"}, ("expected_question_count",))
        questions = [_read_row(item, exam=True) for item in _sequence(observed["questions"], 0, 24)]
        evidence = {
            "page": "exam", "questions": questions,
            "visible_question_count": _integer(observed["visible_question_count"], len(questions), 99999),
            "submit_visible": _boolean(observed["submit_visible"]),
            "compound": _boolean(observed["compound"]),
            "native_structure_complete": _boolean(observed["native_structure_complete"]),
        }
        if "expected_question_count" in observed:
            evidence["expected_question_count"] = _integer(observed["expected_question_count"], 1, 999)
        return evidence
    if page == "video_popup":
        observed = _fields(value, {"page", "question", "submit_visible"})
        return {"page": "video_popup", "question": _read_row(observed["question"]),
                "submit_visible": _boolean(observed["submit_visible"])}
    if page == "course":
        observed = _fields(value, {"page", "visible_videos", "visible_sections", "next_visible"})
        return {"page": "course", "visible_videos": _integer(observed["visible_videos"], 0, 99999),
                "visible_sections": _integer(observed["visible_sections"], 0, 99999),
                "next_visible": _boolean(observed["next_visible"])}
    if page == "unknown":
        _fields(value, {"page"})
        return {"page": "unknown"}
    raise ValueError("Invalid repair event page")


def validate_event(value: object) -> dict[str, Any]:
    """Rebuild the permitted data shape before passing a saved event to Codex."""
    saved = _fields(value, {"schema", "category", "signature", "frames", "evidence"}, ("exception_kind",))
    category = _enum(saved["category"], _CATEGORIES)
    frames = []
    for item in _sequence(saved["frames"], 1, 8):
        frame = _fields(item, {"file", "function", "line"})
        frames.append({
            "file": _pattern(frame["file"], _SOURCE_FILE, 128),
            "function": _pattern(frame["function"], _FUNCTION, 128),
            "line": _integer(frame["line"], 1, 999999),
        })
    event = {
        "schema": _integer(saved["schema"], 1, 1),
        "category": category,
        "frames": frames,
        "evidence": _read_evidence(saved["evidence"]),
    }
    if category == "unexpected_exception":
        event["exception_kind"] = _enum(saved.get("exception_kind"), _EXCEPTION_KINDS | {"other"})
    elif "exception_kind" in saved or frames[-1]["file"] != "coursebot/automation.py":
        raise ValueError("Invalid CourseBot stop location")
    signature = _event_signature(event)
    if type(saved["signature"]) is not str or saved["signature"] != signature:
        raise ValueError("Invalid repair event signature")
    event["signature"] = signature
    return event
