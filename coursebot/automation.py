from __future__ import annotations

import logging
import math
import json
import queue
import re
import threading
import time
import traceback
import uuid
from copy import deepcopy
from datetime import datetime
from dataclasses import asdict, dataclass, field, replace
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import Frame, ScreenCapture
from .editor_capture import read_editor_frame_value
from .editor_caret import read_editor_caret
from .accessibility import AccessibilityActionError, BrowserAccessibility
from .course_state import Action, CourseController, CourseSnapshot
from .config import BASE_DIR, LOG_DIR, Settings, masked_key
from .collector import RunDataCollector, start_collector
from .choice_strategy import ChoiceDecision, ChoiceQuestion, LocalAnswerBank, choose_before_model
from .llm import LLMAnswer, LLMClient, LLMError, LLMStalledError
from .exam_retry import ExamRetryMemory, MultiAnswersExhausted, SINGLE_KINDS, question_identity, text_identity
from .ocr import OcrError, OcrLine, TextOCR
from .repair_dispatch import report_failure
from .vision import (
    ExamQuestion,
    PageView,
    QuizView,
    TimeReading,
    VideoTask,
    analyze_page,
    annotate_frame,
    compact_text,
    find_button,
    find_next_button,
    find_popup_result_button,
    find_quiz_tab,
    ocr_debug_text,
    parse_time_text,
    pick_next_section,
    preview_jpeg,
    selected_exam_options,
    apply_native_exam_controls,
    read_exam_feedback,
)
from .windows import (
    Clicker,
    MouseInputError,
    WindowInfo,
    cursor_position,
    focus_window,
    foreground_description,
    get_window_info,
    is_foreground,
    maximize_window,
    virtual_screen,
    window_exists,
    window_dpi,
)


class StopAutomation(Exception):
    pass


class NavigationFailed(Exception):
    pass


class ExamModelResponseWait(NavigationFailed):
    """模型尚未给出有效修正，不把它当作一次新的平台批改失败。"""


class ForegroundRecheck(BaseException):
    """前台、显示或输入状态改变后撤销旧动作；不得被普通失败重试吞掉。"""


class ExamRecoveryWait(BaseException):
    """测验暂时无法继续时保留进程，等待新画面；不会重复提交。"""

    def __init__(self, message, *, model_retry=False):
        super().__init__(message)
        self.model_retry = model_retry


class ExamRoundRestart(BaseException):
    def __init__(self, view, frame, progress, depth=0):
        self.view, self.frame, self.progress, self.depth = view, frame, progress, depth


@dataclass
class ExamProgress:
    total: int | None = None
    answered: dict[str, set[str]] = field(default_factory=dict)
    plans: dict[str, list[str]] = field(default_factory=dict)
    plan_questions: dict[str, ChoiceQuestion] = field(default_factory=dict)
    counted: set[str] = field(default_factory=set)
    seen: set[str] = field(default_factory=set)
    selection_failures: dict[str, int] = field(default_factory=dict)
    incomplete_bottom_adjustments: dict[str, int] = field(default_factory=dict)
    text_plans: dict[str, tuple[str, ...]] = field(default_factory=dict)
    text_pending: dict[str, dict[int, str]] = field(default_factory=dict)
    text_templates: dict[str, object] = field(default_factory=dict)
    memory: ExamRetryMemory = field(default_factory=ExamRetryMemory)
    retry_attempts: int = 0
    in_retry: bool = False
    scope: str = ""
    initialized: bool = False
    failure_pending: bool = False
    review_feedback: dict[str, tuple] = field(default_factory=dict)
    review_items: dict[str, object] = field(default_factory=dict)
    enumeration_plan: dict[str, tuple[str, ...]] = field(default_factory=dict)
    enumeration_targets: dict[str, str] = field(default_factory=dict)
    force_multi_enumeration: set[str] = field(default_factory=set)
    image_vlm_attempted: set[str] = field(default_factory=set)
    submission_pending: bool = False
    submission_baseline: tuple = ()
    confirmation_sent: bool = False
    model_resume_identity: str = ''
    model_resume_context: tuple | None = None
    model_wait_count: int = 0
    resume_full_audit: bool = False
    recovery_answered: set[str] = field(default_factory=set)
    recovery_feedback: set[tuple] = field(default_factory=set)
    recovery_attempts: int = 0
    pending_recovery_attempts: int = 0
    pending_recovery_phase: str = ''
    pending_recovery_feedback: set[tuple] = field(default_factory=set)
    review_all_correct: bool = False
    review_all_correct_numbers: tuple[str, ...] = ()
    review_section_completed: bool = False
    expected_keys: tuple[str, ...] = ()
    compound: bool = False

    def bind_structure(self, exam) -> int | None:
        """平台题量计算父题；完整原生拓扑单独列出必须作答的叶子。"""
        if getattr(exam, 'compound', False) or self.compound:
            self.compound = True
            keys = getattr(exam, 'expected_question_keys', ())
            parent_total = getattr(exam, 'parent_total', None)
            if (not getattr(exam, 'compound', False)
                    or not getattr(exam, 'structure_complete', False)
                    or not isinstance(keys, (tuple, list)) or not keys
                    or any(not isinstance(key, str) or not re.fullmatch(r'[1-9]\d*(?:\.[1-9]\d*)?', key)
                           for key in keys)
                    or len(set(keys)) != len(keys)
                    or tuple(keys) != tuple(sorted(keys, key=lambda key: tuple(map(int, key.split('.')))))
                    or type(parent_total) is not int or parent_total <= 0
                    or {int(key.split('.')[0]) for key in keys} != set(range(1, parent_total + 1))
                    or (exam.total is not None and exam.total != parent_total)):
                raise NavigationFailed('共用案例题父子结构或题量未完整核验，未改选或提交')
            for parent in range(1, parent_total + 1):
                children = [key for key in keys if key.startswith(f'{parent}.')]
                if children and (str(parent) in keys or
                        [int(key.split('.')[1]) for key in children] != list(range(1, len(children) + 1))):
                    raise NavigationFailed('共用案例题子题序号不完整或父叶冲突，未改选或提交')
            if (self.expected_keys and self.expected_keys != tuple(keys)) or (self.total and self.total != parent_total):
                raise NavigationFailed('同次测验父子题目清单发生变化，保留记录等待重新核验')
            self.expected_keys = tuple(keys)
            self.total = parent_total
            return len(keys)
        self.total = exam.total or self.total
        return self.total

    def expected_numbers(self, seen=None) -> list[str]:
        if self.expected_keys:
            return list(self.expected_keys)
        last = self.total or max((int(n) for n in (self.seen if seen is None else seen) if n.isdigit()), default=0)
        return [str(n) for n in range(1, last + 1)]

    def missing(self) -> list[str]:
        return [number for number in self.expected_numbers() if number not in self.answered]


@dataclass
class DocumentProgress:
    first_seen: float
    scroll_attempts: int = 0
    reveal_attempts: int = 0
    unchanged: int = 0
    last_position: tuple | None = None
    page_signature: tuple | None = None
    end_reached: bool = False


@dataclass
class ContentTabProgress:
    origin_key: str
    started_at: float
    attempts: int = 0
    attempted: bool = False
    ready: bool = False


@dataclass
class VideoTabProgress:
    active_key: str = ""
    visited: set[str] = field(default_factory=set)
    last_click_key: str = ""
    last_click_page: str = ""
    last_click_at: float = 0.0


class AutomationWorker(threading.Thread):
    def __init__(
        self,
        settings: Settings,
        window: WindowInfo,
        out_queue: queue.Queue,
        stop_event: threading.Event,
        *, verify_exam_only: bool = False, inspect_footer_only: bool = False, inspect_review_only: bool = False,
        inspect_text_focus_only: bool = False, paged_exam_only: bool = False,
    ):
        super().__init__(daemon=True, name="coursebot-automation")
        self.settings = settings
        self.verify_exam_only = verify_exam_only
        self.inspect_footer_only = inspect_footer_only
        self.inspect_review_only = inspect_review_only
        self.inspect_text_focus_only = inspect_text_focus_only
        self.paged_exam_only = paged_exam_only
        self.window = window
        self.queue = out_queue
        self.stop_event = stop_event
        self.capture: ScreenCapture | None = None
        self.ocr: TextOCR | None = None
        self.llm = LLMClient(settings)
        self._answer_bank: LocalAnswerBank | None = None
        self._answer_bank_loaded = False
        self.clicker = Clicker(dry_run=settings.dry_run)
        self.logger = logging.getLogger(f"coursebot.{uuid.uuid4().hex[:8]}")
        self.log_file: Path | None = None
        self._handler: logging.Handler | None = None
        self._collector: RunDataCollector | None = None
        self.view: PageView | None = None
        self._repair_frame: Frame | None = None
        self.sections = []
        self.current_idx: int | None = None
        self.current_key: str | None = None
        self.time_box: OcrLine | None = None
        self.time_reading: TimeReading | None = None
        self.duration = 0.0
        self.last_current: float | None = None
        self.last_progress_wall = time.time()
        self.last_stall_attempt = 0.0
        self.resume_attempts = 0
        self.end_streak = 0
        self.fast_fail = 0
        self.last_full_scan = 0.0
        self.last_relocate = 0.0
        self.last_preview = 0.0
        self.last_status = 0.0
        self.last_logged_bucket = -1
        self.completion_handled = False
        self.navigating = False
        self.quiz_active = False
        self._popup_pending_submission: dict | None = None
        self.exam_active = False
        self._exam_progress: ExamProgress | None = None
        self._multiline_exam_text_scope = ''
        self._multiline_exam_text_cache: dict[tuple[str, str, str], str] = {}
        self._confirmed_text_focus_attempted: set[str] = set()
        self._document_progress: dict[str, DocumentProgress] = {}
        self._document_writeback_at: dict[str, float] = {}
        self._chapter_quiz_done = False
        self._validation_started: set[str] = set()
        self._validation_completed: list[dict] = []
        self._backfill_done = False
        self._backfill_active = False
        self.video_playing_unknown_time = False
        self._last_unknown_scan = 0.0
        self._unknown_since = 0.0
        self._last_icon_resume = 0.0
        self._last_video_retry = 0.0
        self._video_retry_count = 0
        self._last_outline_audit = 0.0
        self._last_video_tab_click = 0.0
        self.last_time_read_at = 0.0
        self._same_time_value: float | None = None
        self._same_time_since = 0.0
        self._page_video_key: str | None = None
        self._page_video_index = 0
        self._page_video_total = 0
        self._page_scan_complete = False
        self.sections_finished = 0
        self.quizzes_solved = 0
        self._force_full = True
        self._debug_files: list[Path] = []
        self._stop_reason = "用户停止"
        self._browser_reader = None
        self._course_controller = CourseController()
        self._last_inventory_text = ""
        self._accessible_navigation_at = 0.0
        self._incomplete_snapshot_since = None
        self._last_live_inventory_save = 0.0
        self._last_accessible_progress_log = 0.0
        self._action_failures = {}
        self._body_signature = None
        self._body_seen_at = 0.0
        self._body_changed_at = 0.0
        self._pending_writeback_at = None
        self._content_tab_progress: dict[str, ContentTabProgress] = {}
        self._video_tab_progress: dict[str, VideoTabProgress] = {}
        self._last_popup_probe_at = 0.0
        self._popup_unreadable_since = None
        self._focus_generation = 0
        self._exam_scan_context = None
        self._visual_task_evidence: tuple[str, bool] | None = None
        self._video_reveal_attempts: dict[str, int] = {}
        self._video_reveal_page = ""
        self._last_video_reveal_at = 0.0

    # ------------------------------------------------------------------ 基础
    def _setup_logging(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_file = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
        self._handler = logging.FileHandler(self.log_file, encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        self.logger.addHandler(self._handler)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self._attach_collector_log()

    def _log(self, text: str, level: str = "info") -> None:
        getattr(self.logger, level if level in {"debug", "info", "warning", "error"} else "info")(text)
        self.queue.put({"type": "log", "level": level, "text": text})

    def _attach_collector_log(self) -> None:
        collector = getattr(self, "_collector", None)
        if collector is not None and self.log_file is not None:
            try:
                collector.attach_run_log(self.log_file)
            except Exception:
                pass

    def _emit(self, kind: str | None = None, **payload: Any) -> None:
        if kind:
            payload["type"] = kind
        self.queue.put(payload)
        collector = getattr(self, "_collector", None)
        if collector is not None:
            try:
                collector.record_ui_event(kind or str(payload.get("type") or ""), payload)
            except Exception:
                pass

    def _status(
        self,
        state: str,
        text: str,
        current: float | None = None,
        duration: float | None = None,
    ) -> None:
        cur = self.time_reading.current if self.time_reading else current
        dur = self.duration if duration is None else duration
        percent = 0.0
        if cur is not None and dur and dur > 0:
            percent = max(0.0, min(100.0, cur / dur * 100.0))
        self._emit(
            "status",
            state=state,
            text=text,
            current=cur,
            duration=dur,
            percent=percent,
        )

    def _sleep(self, seconds: float) -> None:
        end = time.time() + max(0.0, seconds)
        while time.time() < end:
            if self.stop_event.is_set():
                raise StopAutomation()
            time.sleep(min(0.15, max(0.02, end - time.time())))

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise StopAutomation()

    def _grab(self) -> Frame:
        if not self.capture:
            raise StopAutomation()
        last: Exception | None = None
        for _ in range(3):
            try:
                repair_capture = self.settings.auto_repair and is_foreground(self.window.hwnd)
                frame = self.capture.grab()
                if repair_capture and is_foreground(self.window.hwnd):
                    self._repair_frame = frame
                return frame
            except Exception as exc:
                last = exc
                self._sleep(0.3)
        raise RuntimeError(f"无法截取目标窗口：{last}") from last

    def _new_browser_reader(self):
        reader = BrowserAccessibility(self.window)
        reader.set_text_value_reader(self._read_editor_pixels)
        reader.set_text_caret_reader(self._read_editor_caret)
        return reader

    def _read_editor_caret(self, bounds):
        self._check_stop()
        if self.capture is None:
            return None

        def context():
            self._check_stop()
            current = get_window_info(self.window.hwnd)
            if current is None or not is_foreground(self.window.hwnd):
                return None
            geometry = (current.left, current.top, current.width, current.height)
            captured = self.capture.window
            if geometry != (captured.left, captured.top, captured.width, captured.height):
                return None
            return (current.hwnd, *geometry, window_dpi(current.hwnd))

        report = dict(bounds=list(bounds))
        result = read_editor_caret(bounds, frame_provider=self._grab,
            context_provider=context, sleep=self._sleep, diagnostic=report)
        self._editor_caret_diagnostics = getattr(self, '_editor_caret_diagnostics', [])[-7:]+[report]
        return result

    def _read_editor_pixels(self, bounds):
        self._check_stop()
        if self.capture is None or self.ocr is None:
            return None

        contexts = []
        def context():
            self._check_stop()
            current = get_window_info(self.window.hwnd)
            foreground = is_foreground(self.window.hwnd)
            if self.inspect_text_focus_only:
                contexts.append(dict(window_exists=current is not None,foreground=foreground))
            if current is None or not foreground:
                return None
            geometry = (current.left, current.top, current.width, current.height)
            captured = self.capture.window
            if geometry != (captured.left, captured.top, captured.width, captured.height):
                return None
            return (current.hwnd, *geometry, window_dpi(current.hwnd))

        try:
            value = read_editor_frame_value(bounds, frame_provider=self._grab,
                context_provider=context, value_reader=self.ocr.editor_value)
            if self.inspect_text_focus_only:
                report=dict(bounds=list(bounds),contexts=contexts,value_known=isinstance(value,str))
                self._editor_read_diagnostics=getattr(self,'_editor_read_diagnostics',[])[-4:]+[report]
            return value
        except Exception as exc:
            if self.inspect_text_focus_only:
                self._editor_read_diagnostics=getattr(self,'_editor_read_diagnostics',[])[-4:]+[
                    dict(bounds=list(bounds),contexts=contexts,error_type=type(exc).__name__)]
            raise

    def _emit_preview(self, frame: Frame, force: bool = False) -> None:
        if not self.settings.preview_enabled:
            return
        now = time.time()
        if not force and now - self.last_preview < 1.0:
            return
        self.last_preview = now
        status = "OCR READY"
        if self.view:
            t = self.view.time
            if t:
                status = f"PLAY {t.current_text()} / {t.duration_text()}"
            if self.view.quiz.detected:
                status = "QUIZ DETECTED"
            elif self.settings.dry_run:
                status += "  [DRY RUN]"
        annotated = annotate_frame(frame.image, self.view, status, self.current_key)
        data = preview_jpeg(annotated, 1000, 82)
        if data:
            self._emit("preview", jpeg=data)

    def _save_debug(self, frame: Frame, view: PageView | None, tag: str) -> None:
        collector = getattr(self, "_collector", None)
        if collector is not None:
            try:
                collector.record_image(frame.image, tag, source="debug", frame=frame)
            except Exception:
                pass
        if not self.settings.save_debug_frames:
            return
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%H%M%S")
            base = LOG_DIR / f"{datetime.now():%Y%m%d}_{stamp}_{tag}"
            cv2.imwrite(str(base.with_suffix(".png")), frame.image)
            if view:
                base.with_suffix(".txt").write_text(ocr_debug_text(view), encoding="utf-8")
            self._debug_files.append(base.with_suffix(".png"))
            while len(self._debug_files) > 24:
                old = self._debug_files.pop(0)
                try:
                    old.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            pass

    # ------------------------------------------------------------------ 启动
    def run(self) -> None:
        collector = start_collector(self.settings)
        self._collector = collector
        try:
            self._run_inner()
        finally:
            if collector is not None:
                try:
                    collector.close(reason=self._stop_reason)
                except Exception:
                    pass
            self._collector = None

    def _run_inner(self) -> None:
        failure = None
        navigation_failure = False
        try:
            self._setup_logging()
            self._log(f"自动化启动；窗口：{self.window.label()}")
            if getattr(self.settings, "llm_mode", "cloud") == "local":
                self._log(
                    f"LLM：本地模式 {self.settings.local_model} @ {self.settings.local_api_url}"
                )
            else:
                self._log(
                    f"LLM：{self.settings.model} / Key {masked_key(self.settings.api_key)}"
                )
            collector = getattr(self, "_collector", None)
            if collector is not None:
                self._log(f"运行数据采集：仅本机压缩保存到 {collector.run_dir}")
            if self.settings.dry_run:
                self._log("试运行模式：只识别、不点击", "warning")
            self._preflight()
            if self.inspect_text_focus_only:
                self._inspect_text_focus()
                return
            if self.inspect_review_only:
                self._inspect_exam_review()
                return
            if self.inspect_footer_only:
                self._inspect_footer()
                return
            if self.verify_exam_only:
                self._verify_answered_exam()
                return
            if self.paged_exam_only:
                from .paged_exam import PagedExamError
                from .paged_exam_runtime import run_paged_exam_worker

                try:
                    self._stop_reason = run_paged_exam_worker(self)
                except PagedExamError as exc:
                    raise NavigationFailed(f"分页考试处理停止：{exc}") from exc
                return
            try:
                self._start()
            except ExamRecoveryWait as exc:
                self._wait_exam_recovery(exc)
            except ForegroundRecheck:
                self._log("页面或输入状态变化，撤销旧动作并重新识别页面", "warning")
            self._main_loop()
        except StopAutomation:
            self._log("自动化已停止")
        except NavigationFailed as exc:
            failure, navigation_failure = exc, True
            self._stop_reason = str(exc)
            self._log(str(exc), "error")
        except Exception as exc:
            failure = exc
            self._stop_reason = f"运行出错：{exc}"
            self._log(f"运行出错：{exc}", "error")
            self.logger.error(traceback.format_exc())
        finally:
            self._cleanup()
            self._emit("stopped", reason=self._stop_reason)
        if failure is not None and not self.stop_event.is_set() and not self.settings.dry_run and not (
            self.inspect_footer_only or self.inspect_review_only or self.inspect_text_focus_only or self.verify_exam_only
        ):
            pending = bool(self._popup_pending_submission is not None or
                           self._exam_progress and self._exam_progress.submission_pending)
            screenshot = self._repair_frame.image if self._repair_frame is not None else None
            collector = getattr(self, "_collector", None)
            if collector is not None and self._repair_frame is not None:
                try:
                    collector.record_image(
                        self._repair_frame.image,
                        "failure",
                        source="failure",
                        frame=self._repair_frame,
                        extra={
                            "reason": self._stop_reason,
                            "navigation": bool(navigation_failure),
                            "pending_submission": pending,
                        },
                    )
                except Exception:
                    pass
            delivery = report_failure(self.settings, LOG_DIR, failure, view=self.view, navigation=navigation_failure,
                                      pending_submission=pending, screenshot=screenshot, run_log=self.log_file,
                                      notify=lambda message, level: self._emit("log", text=message, level=level))
            if delivery is not None:
                self._emit("repair", state=delivery.state,
                           receipt=str(delivery.receipt or ""),
                           evidence_dir=str(delivery.evidence_dir or ""),
                           attempt=delivery.attempt or "",
                           provider=self.settings.repair_provider,
                           reason=self._stop_reason, paged_exam_only=self.paged_exam_only)
            else:
                self._emit("repair_skipped", reason=self._stop_reason,
                           provider=self.settings.repair_provider,
                           enabled=bool(self.settings.auto_repair))
        self._repair_frame = None

    def _save_text_diagnostic(self, diagnostic, *, page_key='', question_key='', number='', name='text_input_diagnostic'):
        if not isinstance(diagnostic, dict) or not diagnostic:
            return
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        diagnostic = dict(diagnostic)
        if getattr(self, '_editor_caret_diagnostics', None):
            diagnostic['visual_caret_samples'] = self._editor_caret_diagnostics
        payload = dict(run_log=self.log_file.name if self.log_file else None, page_key=page_key,
            question_key=question_key, number=number, diagnostic=diagnostic,
            recorded_at=datetime.now().isoformat(timespec='seconds'))
        (LOG_DIR/f'{name}.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        if self.log_file:
            safe_number = str(number) if re.fullmatch(r'\d{1,3}',str(number)) else 'unknown'
            (LOG_DIR/f'{self.log_file.stem}_{name}_q{safe_number}.json').write_text(
                json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')

    def _inspect_text_focus(self) -> None:
        """Only inspect/focus one already-visible editor; never solve, fill, submit or navigate."""
        self._prepare_window_capture()
        self._browser_reader = self._new_browser_reader()
        snapshot = self._browser_reader.read()
        if not snapshot.complete or not snapshot.page_key or snapshot.page_kind != 'quiz':
            raise NavigationFailed('当前测验身份或完整清单未确认，未检查填空焦点')
        candidates = [(question,field) for question in snapshot.quiz_question_controls
            if question.get('fields_structure_complete',question.get('fields_complete')) and question.get('identity')
            for field in question.get('fields',[]) if field.get('mode') in {'ueditor','ueditor_visual'}
            and field.get('offscreen') is False]
        if len(candidates) != 1:
            raise NavigationFailed('当前须完整显示唯一待检查的填空编辑器；未滚动、填写或提交')
        question,field = candidates[0]
        if self.settings.dry_run:
            self._stop_reason = '试运行不移动编辑焦点，未填写或提交'
            return
        self._require_input_foreground()
        diagnostic = self._browser_reader.inspect_exam_text_focus(field['token'],page_key=snapshot.page_key,
            question_key=question['key'],question_number=question['number'],identity=question['identity'])
        diagnostic['read_state']=dict(fields_complete=bool(question.get('fields_complete')),
            value_known=bool(field.get('value_known')),mode=field.get('mode'))
        diagnostic['pixel_reads']=getattr(self,'_editor_read_diagnostics',[])
        self._save_text_diagnostic(diagnostic,page_key=snapshot.page_key,question_key=question['key'],
            number=question['number'],name='text_focus_probe')
        self._stop_reason = '填空焦点检查完成；未调用模型、输入正文、提交或切换章节'
        if diagnostic.get('error'):
            self._log('填空焦点诊断已保存：'+str(diagnostic['error']),'warning')
        else:
            self._log('填空焦点诊断已保存；未填写正文或提交')

    def _inspect_exam_review(self) -> None:
        """只读盘点当前测验批改；不改选项、不提交、不调用模型或切章。"""
        while not self.stop_event.is_set():
            try:
                if self.capture is None:
                    self._prepare_window_capture()
                if self._browser_reader is None:
                    self._browser_reader = self._new_browser_reader()
                snapshot = self._browser_reader.read()
                if not snapshot.complete or not snapshot.page_key:
                    raise NavigationFailed('无法确认当前课程，未盘点批改')
                frame = self._grab()
                view = self._scan(frame)
                if view.exam.retry_dialog:
                    raise NavigationFailed('当前有遮罩弹窗，请先手动关闭；只读盘点未点击弹窗')
                if not view.exam.detected:
                    raise NavigationFailed('当前未识别到章节测验，未盘点批改')
                if self._confirm_exam_result(view, snapshot.page_key):
                    self._status('completed', '当前测验任务点已完成')
                    self._stop_reason = '只读确认当前测验已通过，未作答、提交或切换章节'
                    return
                if self.settings.dry_run:
                    self._stop_reason = '试运行不滚动，未执行整页批改盘点'
                    return
                progress = ExamProgress(scope=snapshot.page_key.split('@')[0], initialized=True)
                progress.memory.load(LOG_DIR / 'exam_retry_history.json', progress.scope)
                frame, view, _ = self._collect_exam_review(progress)
                if self._confirm_review_all_correct(view, frame, progress, snapshot.page_key, scanned=True):
                    self._status('completed', '当前测验任务点已完成')
                    self._stop_reason = '只读确认当前测验已通过，未作答、提交或切换章节'
                    return
                self._stop_reason = '整页批改盘点完成，未改选项、调用模型、提交或切换章节'
                return
            except ForegroundRecheck:
                self._log('页面或输入状态变化，重新盘点批改', 'warning')
        raise StopAutomation()

    def _inspect_footer(self) -> None:
        """实验入口只滚动及诊断，绝不调用作答或下一节操作。"""
        while not self.stop_event.is_set():
            try:
                self._inspect_footer_once()
                return
            except ForegroundRecheck:
                self._log('输入或页面状态变化，重新检查页尾','warning')
        raise StopAutomation()

    def _inspect_footer_once(self) -> None:
        if self.capture is None:
            self._prepare_window_capture()
        if self._browser_reader is None:
            self._browser_reader = self._new_browser_reader()
        snapshot = self._browser_reader.read()
        if not snapshot.complete:
            raise NavigationFailed(snapshot.problem or '无法读取完整课程正文')
        if self.settings.dry_run:
            self._log(f'试运行只读取页尾信息：{snapshot.next_label or "未读取到控件"}；不滚动或切换')
            self._stop_reason = '试运行页尾检查完成，未滚动或切换'
            return
        origin=snapshot.page_key
        self._require_input_foreground()
        try:
            moved=bool(snapshot.body_token and self._browser_reader.scroll_body_to_start(snapshot.body_token))
        except AccessibilityActionError:
            moved=False
        if moved:
            self._sleep(.4)
        else:
            self._scroll_exam_to_top(max_rounds=40)
        snapshot=self._browser_reader.read()
        if not snapshot.complete or snapshot.page_key != origin:
            raise NavigationFailed('回到顶部时章节或正文已变化，已撤销检查')
        self._log('已回到正文顶部，开始检查长页页尾')
        frame,view,snapshot = self._seek_footer(snapshot)
        self._save_debug(frame,view,'footer_inspection')
        if self.settings.save_debug_frames:
            (LOG_DIR/'footer_uia.json').write_text(json.dumps(self._browser_reader.diagnostic_tree(),ensure_ascii=False,indent=2),encoding='utf-8')
        block = snapshot.navigation_block(self._chapter_quiz_done) if snapshot else '未确认任务完成'
        self._log(f"已定位页尾：{snapshot.next_label if snapshot and snapshot.next_token else view.next_button.text}；仅检查，未切换章节",'success')
        if block:
            self._log(f'当前仍不可自动离开：{block}','warning')
        self._stop_reason = '页尾检查完成，未作答或切换章节'

    def _verify_answered_exam(self) -> None:
        """用户已作答测验的独立核验入口；不调用 LLM，也不改动选项。"""
        while not self.stop_event.is_set():
            try:
                if self.capture is None:
                    self._prepare_window_capture()
                self._status("exam", "核验已有选择，完整后提交本节测验")
                frame = self._scroll_exam_to_top()
                view = self._scan(frame)
                if not view.exam.detected:
                    raise NavigationFailed("当前页未识别到章节测验，未提交")
                self._handle_exam(view, frame)
                if not self._chapter_quiz_done:
                    raise NavigationFailed("尚未确认测验提交成功")
                self._stop_reason = "本节测验已核验完成，保留原有选择；未进入下一节"
                return
            except ForegroundRecheck:
                self._log("页面或输入状态变化，重新核验已有选择", "warning")
        raise StopAutomation()

    def _cleanup(self) -> None:
        if self._browser_reader:
            self._browser_reader.close()
        if self.capture:
            self.capture.close()
            self.capture = None
        if self._handler:
            try:
                self._handler.close()
            except Exception:
                pass
            self._handler = None

    def _preflight(self) -> None:
        self._status("starting", "正在加载 OCR 模型…")
        self._log("正在加载 OCR 模型（首次启动约需 2~5 秒）…")
        try:
            self.ocr = TextOCR(self.settings.ocr_max_width, check_stop=self._check_stop)
            self.ocr.warmup()
        except Exception as exc:
            raise RuntimeError(f"OCR 初始化失败：{exc}") from exc
        if not self.settings.auto_quiz:
            self._log("自动答题已关闭", "warning")
        self._log(f"识别引擎就绪，日志：{self.log_file}")

    def _prepare_window_capture(self) -> None:
        self._repair_frame = None
        countdown = max(0, int(self.settings.start_countdown))
        if countdown:
            for n in range(countdown, 0, -1):
                self._status("starting", f"{n} 秒后开始…")
                self._sleep(1.0)
        if not focus_window(self.window.hwnd):
            self._log("无法将目标窗口切到前台，请手动切换后重试", "warning")
            self._sleep(1.0)
        if not self._ensure_foreground():
            raise StopAutomation()
        # 浏览器窗口太小/被还原时，视频控制栏会跑出可视区，导致读不到时间和暂停按钮。
        maximize_window(self.window.hwnd)
        refreshed = get_window_info(self.window.hwnd)
        if refreshed is not None:
            self.window = refreshed
        self.capture = ScreenCapture(self.window)
        self._window_dpi = window_dpi(self.window.hwnd)
        x, y, w, h = virtual_screen()
        if (
            self.window.left < x
            or self.window.top < y
            or self.window.right > x + w
            or self.window.bottom > y + h
        ):
            self._log("目标窗口未完全显示在屏幕内，部分识别/点击可能失败", "warning")
        self._log(f"窗口客户区：{self.window.width}×{self.window.height} @ ({self.window.left},{self.window.top})")
        self._log(f"显示适配：目标 DPI={self._window_dpi}；虚拟桌面={virtual_screen()}；截图/输入使用物理坐标")

    def _start(self) -> None:
        self._prepare_window_capture()
        self._status("scanning", "正在扫描页面…")
        if self.settings.video_engine == "accessibility":
            self._browser_reader = self._new_browser_reader()
            if self._accessible_video_tick():
                return
        # 上次可能停在页面中部；先回到顶部，避免漏掉上面的视频任务点。
        self._scroll_content_top()
        self._wake_controls()
        self._sleep(0.15)
        frame = self._grab()
        view = self._scan(frame)
        # 先处理当前页的视频/测验；不要一启动就去批量补测，把学习目标页当成测验页。
        self._backfill_done = True
        if self.settings.auto_quiz and self.settings.dry_run:
            pending = [r for r in view.sections if r.pending_tasks == 1 and not r.completed]
            if pending:
                self._log(
                    f"[试运行] 发现 {len(pending)} 个“视频已看、测验未做”的小节，"
                    "真实运行时会先补做测验",
                    "dry",
                )
        self._apply_initial(frame, view)

    @staticmethod
    def _find_next_section_line(view: PageView) -> OcrLine | None:
        """找“下一节”，兼容 OCR 把“上一节 下一节”合成一行的情况。"""
        merged: OcrLine | None = None
        for line in view.lines:
            text = line.text.replace(" ", "").replace("\u3000", "")
            if "下一节" not in text:
                continue
            if "上一节" not in text:
                return line
            merged = line
        if merged is not None:
            # “上一节 下一节”合成一行：只点右半部分的“下一节”。
            x0 = merged.x0 + int(merged.width * 0.55)
            return OcrLine(
                "下一节",
                merged.score,
                x0,
                merged.y0,
                merged.x1,
                merged.y1,
                merged.poly,
            )
        return None

    def _looks_like_intro_page(self, view: PageView) -> bool:
        """识别“学习目标/本章导读”这类没有播放器的中间页。"""
        if view.time or view.quiz.detected or view.exam.detected:
            return False
        text = " ".join(line.text.strip() for line in view.lines)
        strong_cues = ("本章学习目标", "通过本章学习", "你需要掌握")
        if not any(cue in text for cue in strong_cues):
            return False
        return bool(self._find_next_section_line(view))

    def _retry_video_error(self, view: PageView) -> bool:
        """识别“网络错误/下载中途失败/尝试其他线路”，点线路重新加载。"""
        now = time.time()
        if now - self._last_video_retry < 2.5:
            return False
        text = " ".join(line.text for line in view.lines)
        if not any(
            key in text
            for key in ("下载中途失败", "尝试其他线路", "视频加载失败")
        ):
            return False
        self._video_retry_count += 1
        order = (
            ("公网1", "公网 1", "公网2", "公网 2", "重新加载")
            if self._video_retry_count % 2
            else ("公网2", "公网 2", "公网1", "公网 1", "重新加载")
        )
        for name in order:
            line = find_button(view.lines, [name], exact=False)
            if not line:
                continue
            self._last_video_retry = now
            self._log(f"视频加载失败，点击“{line.text}”重试", "warning")
            self._status("playing", "视频加载失败，正在重试…")
            self._click_line(line, f"视频错误重试-{line.text}")
            self._sleep(1.2)
            return True
        # 没有线路文字时，点视频中央尝试重新加载
        self._last_video_retry = now
        self._log("视频加载失败，点击视频区域重试", "warning")
        self._click_video_center()
        self._sleep(1.2)
        return True

    def _click_intro_next(self, view: PageView) -> bool:
        button = self._find_next_section_line(view)
        if not button:
            return False
        self._log("检测到学习目标/导读页，点击“下一节”继续", "warning")
        self._status("navigating", "学习目标页：进入下一节")
        self._click_line(button, "学习目标页-下一节")
        self._no_time_since = None
        self._force_full = True
        self._sleep(2.5)
        return True

    def _video_needs_play(self, view: PageView) -> bool:
        return view.task_completed is False or any(video.completed is False for video in view.videos)

    def _looks_static(self) -> bool:
        """比较视频区域两帧，判断画面是否完全静止（多半是暂停/待播放）。"""
        first = self._grab()
        self._sleep(0.8)
        second = self._grab()
        h, w = first.image.shape[:2]
        x0, x1 = int(w * 0.06), int(w * 0.68)
        y0, y1 = int(h * 0.12), int(h * 0.62)
        if self.view and self.view.active_video:
            x0, y0, x1, y1 = self.view.active_video.bounds
            y1 = max(y0 + 1, y1 - 35)
        if x1 <= x0 or y1 <= y0:
            return False
        a = cv2.cvtColor(first.image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(second.image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        a = cv2.resize(a, (240, 140), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (240, 140), interpolation=cv2.INTER_AREA)
        diff = float(np.mean(cv2.absdiff(a, b)))
        self._log(f"视频区域两帧差异：{diff:.2f}")
        return diff < 0.8

    def _mark_unknown_playing(self, reason: str = "") -> None:
        if not self.video_playing_unknown_time:
            self.video_playing_unknown_time = True
            self._unknown_since = time.time()
            self._last_unknown_scan = 0.0
            self._log(
                "视频画面在变化，判定为播放中，但控制栏/时间暂时不可见"
                + (f"（{reason}）" if reason else "")
                + "；继续监控并定期尝试同步时间",
                "warning",
            )
        self.last_progress_wall = time.time()
        self._status("playing", "播放中（等待控制栏/时间出现）")

    def _find_quiz_tab_zoomed(self, frame: Frame) -> OcrLine | None:
        """顶部标签很小、整页 OCR 漏掉时，放大页面顶部再找“章节测验”。"""
        if not self.ocr:
            return None
        try:
            h, w = frame.image.shape[:2]
            ox, oy = int(w * 0.02), int(h * 0.06)
            crop = frame.image[oy : int(h * 0.30), ox : int(w * 0.36)]
            if crop.size == 0:
                return None
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            lines = self.ocr.full(crop)
            for line in lines:
                if not any(label in line.text for label in ("章节测验","学习测验")):
                    continue
                return OcrLine(
                    line.text,
                    line.score,
                    ox + line.x0 // 2,
                    oy + line.y0 // 2,
                    ox + line.x1 // 2,
                    oy + line.y1 // 2,
                )
        except Exception:
            return None
        return None

    def _click_video_tab(self, view: PageView, frame: Frame | None = None) -> bool:
        """页面有“视频”标签但当前停在学习目标/练习页时，先切到视频。"""
        if view.time:
            return False
        if time.time() - self._last_video_tab_click < 2.5:
            return False
        best = None
        for line in view.lines:
            text = compact_text(line.text)
            # 只接受“视频 / 1视频 / 2视频”这种标签，绝不能把
            # “观看时长需≥总时长90%…当前视频…”这种说明文字当标签。
            if not re.fullmatch(r"\d{0,2}视频", text):
                continue
            if line.y0 > view.height * 0.30:
                continue
            if line.x0 > view.width * 0.72:
                continue
            if best is None or line.y0 < best.y0:
                best = line
        if not best:
            return False
        if frame is not None:
            try:
                x0 = max(0, best.x0 - 12)
                y0 = max(0, best.y0 - 10)
                x1 = min(frame.image.shape[1], best.x1 + 12)
                y1 = min(frame.image.shape[0], best.y1 + 10)
                crop = frame.image[y0:y1, x0:x1]
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                blue = cv2.inRange(hsv, (90, 70, 80), (135, 255, 255))
                if float((blue > 0).mean()) > 0.18:
                    # 标签已经是蓝色选中态，再点也不会切页；交给播放按钮处理。
                    return False
            except Exception:
                pass
        self._last_video_tab_click = time.time()
        self._log(f"优先切换到视频标签：{best.text}", "warning")
        self._status("playing", "切换到视频…")
        self._click_line(best, "视频标签")
        self._sleep(1.2)
        return True

    @staticmethod
    def _is_empty_content_page(view: PageView) -> bool:
        text = "".join(compact_text(line.text) for line in view.lines)
        return any(
            key in text
            for key in ("暂无内容", "暂无课程内容", "暂无学习内容", "暂无资源")
        )

    def _handle_unfinished_confirm(self, view: PageView) -> bool:
        """点下一节后出现“当前章节还有任务点未完成”，必须点“去学习”。"""
        text = "".join(compact_text(line.text) for line in view.lines)
        if "还有任务点未完成" not in text and "是否去完成" not in text:
            return False
        go = find_button(view.lines, ["去学习", "继续学习"], exact=False)
        if not go:
            return False
        self._log("提示还有任务点未完成，点击“去学习”而不是下一节", "warning")
        self._status("playing", "还有任务点，返回继续学习")
        self._click_line(go, "未完成任务点-去学习")
        self._sleep(1.8)
        return True

    def _click_empty_next(self, view: PageView) -> bool:
        """“暂无内容”页单帧判断，直接点下一节。"""
        if not self._is_empty_content_page(view):
            return False
        button = view.next_button or find_next_button(view.lines)
        if not button:
            self._log("页面显示暂无内容，但没找到“下一节”按钮", "warning")
            return False
        self._log("页面显示“暂无内容”，直接进入下一节", "warning")
        self._status("navigating", "暂无内容，进入下一节")
        self._click_line(button, "暂无内容-下一节")
        self._sleep(1.2)
        return True

    def _maybe_enter_chapter_quiz(self, view: PageView, frame: Frame | None = None) -> bool:
        """任务点已完成但章节测验未做（橙色1）时，优先点“章节测验”标签。"""
        if any(video.completed is not True and
               (video.time is None or not self._is_near_end(video.time))
               for video in view.videos):
            return False
        tab = view.exam.quiz_tab or find_quiz_tab(view.lines, view.width, view.height)
        if not tab and frame is not None:
            tab = self._find_quiz_tab_zoomed(frame)
        if not tab:
            return False
        view.exam.quiz_tab = tab
        row = None
        if view.current_idx is not None and view.sections:
            row = view.sections[view.current_idx]
        elif self.current_key:
            for item in view.sections:
                if item.key == self.current_key:
                    row = item
                    break
        if row is not None and row.completed:
            return False
        # 橙色 1 也可能是单个未完成视频，必须先确认整页视频扫描结束。
        ready = self._page_scan_complete and view.task_completed is True
        if not ready:
            return False
        self._log(
            "任务点已完成、章节测验未做，点击“章节测验”标签",
            "warning",
        )
        self._enter_chapter_quiz(view)
        self._chapter_quiz_done = True
        return True

    def _try_start_pending_video(self) -> bool:
        """黄色任务点/未完成章节：必要时点击视频中央开始播放。"""
        try:
            if not self._looks_static():
                # 已经在播放，只是控制栏/时间还没出现
                self._mark_unknown_playing("画面有变化")
                return True
            self._wake_controls()
            self._sleep(0.2)
            frame = self._grab()
            if self.time_box:
                self._log(
                    "任务点未完成且已有时间，等待统一恢复逻辑判断",
                    "warning",
                )
                self._mark_unknown_playing("任务点未完成，等待播放按钮确认")
                return True
            else:
                x, y, found = self._find_center_play_button(frame)
                if not found:
                    self._log(
                        "未确认到中央播放按钮，先不点击，避免把正在播放的视频点暂停",
                        "warning",
                    )
                    self._mark_unknown_playing("静态画面但未确认暂停")
                    return True
                self._log("确认中央暂停按钮，点击开始播放", "warning")
                self._status("playing", "任务点未完成，正在开始播放…")
                self._click_screen(x, y, "视频中央播放按钮")
            self._sleep(2.4)
            self._wake_controls()
            self._sleep(0.3)
            frame = self._grab()
            view = self._scan(frame)
            if view.time:
                self._adopt_time(view.time)
                self.last_progress_wall = time.time()
                self.last_current = view.time.current
                if self._is_near_end(view.time):
                    self._advance("视频已结束")
                else:
                    self._ensure_playing()
                return True
            if view.exam.detected:
                self._handle_exam(view, frame)
                return True
            if view.quiz.detected:
                self._handle_quiz(view, frame)
                return True
            if not self._looks_static():
                self._mark_unknown_playing("点击后画面已变化")
                return True
            self._log("点击视频中央后仍未识别到播放器时间，继续观察", "warning")
            return False
        except StopAutomation:
            raise
        except Exception as exc:
            self._log(f"尝试开始播放失败：{exc}", "warning")
            return False

    def _apply_initial(self, frame: Frame, view: PageView) -> None:
        self._note_page_videos(view)
        if self._handle_unfinished_confirm(view):
            return
        if view.exam.detected:
            self._handle_exam(view, frame)
            frame = self._grab()
            view = self._scan(frame)
            if view.exam.result:
                self._advance("启动时完成章节测验")
            return
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            frame = self._grab()
            view = self._scan(frame)
        if self._click_video_tab(view, frame):
            return
        if self._click_empty_next(view):
            return
        if self._maybe_enter_chapter_quiz(view, frame):
            return
        if view.time:
            if self._is_near_end(view.time):
                self._status("completed", "视频已结束，准备进入下一节")
                self._advance("开始检测到视频已结束")
                return
            self.last_progress_wall = time.time()
            self.last_current = view.time.current
            if view.task_completed is False:
                self._log(
                    f"任务点未完成（黄色），视频停在 {view.time.current_text()}，自动继续播放",
                    "warning",
                )
            self._status("playing", "已开始监控播放")
            self._ensure_playing()
            return
        if view.quiz_entry:
            self._click_line(view.quiz_entry, "开始答题")
            self._sleep(2.5)
            frame = self._grab()
            view = self._scan(frame)
            if view.quiz.detected:
                self._handle_quiz(view, frame)
                return
        # 控制栏可能自动隐藏。先移动鼠标唤出控制栏，再重新识别，不能贸然点“下一节”。
        self._log("未检测到播放时间，尝试移动鼠标唤出播放器控制栏…", "warning")
        self._wake_controls()
        self._sleep(0.25)
        frame = self._grab()
        view = self._scan(frame)
        if view.time:
            self.last_progress_wall = time.time()
            self.last_current = view.time.current
            if self._is_near_end(view.time):
                self._advance("视频已结束")
            else:
                self._ensure_playing()
            return
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            return
        if view.start_button:
            self._click_line(view.start_button, "开始/继续学习")
            self._sleep(2.0)
            return
        if self._retry_video_error(view):
            return
        if self._looks_like_intro_page(view) and self._click_intro_next(view):
            return
        if self._video_needs_play(view):
            if self._try_start_pending_video():
                return
        # 给 SPA 一点加载时间
        self._log("仍未检测到播放器，等待页面加载…", "warning")
        self._sleep(4.0)
        self._wake_controls()
        self._sleep(0.2)
        frame = self._grab()
        view = self._scan(frame)
        if view.time:
            self.last_progress_wall = time.time()
            self.last_current = view.time.current
            if self._is_near_end(view.time):
                self._advance("视频已结束")
            else:
                self._ensure_playing()
            return
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            return
        if view.quiz_entry:
            self._click_line(view.quiz_entry, "开始答题")
            self._sleep(2.0)
            return
        if self._retry_video_error(view):
            return
        if self._looks_like_intro_page(view) and self._click_intro_next(view):
            return
        if view.task_completed is False and not self._looks_static():
            self._mark_unknown_playing("页面无时间但画面在变化")
            return
        # 启动/首次扫描没有播放时间：先上下大幅翻目录，再前进，不要直接停。
        if self._audit_outline_large(frame, view):
            return
        if view.task_completed is True or self._should_audit_outline(view):
            if self._advance("任务点已完成，页面无视频"):
                return
        self._stop_reason = "未检测到视频播放器。可能是非视频章节，请手动进入视频小节后重新启动。"
        raise NavigationFailed(self._stop_reason)

    def _handle_unknown_playing(self, frame: Frame) -> None:
        """视频在播放但控制栏/时间一直不出现时的兜底监控。"""
        self._keep_controls_awake(force=True)
        self._sleep(0.25)
        now = time.time()
        if now - self._last_unknown_scan >= 6:
            self._last_unknown_scan = now
            frame = self._grab()
            view = self._scan(frame)
            if self._handle_scan_interrupts(view, frame):
                self.video_playing_unknown_time = False
                return
            if view.time:
                self.video_playing_unknown_time = False
                self._status("playing", f"时间已同步 {view.time.current_text()} / {view.time.duration_text()}")
                self._log("控制栏时间已恢复，继续监控播放进度", "success")
                return
            if self._looks_like_intro_page(view) and self._click_intro_next(view):
                self.video_playing_unknown_time = False
                return
            if self._retry_video_error(view):
                self.video_playing_unknown_time = False
                return
            if self._looks_static():
                self._log(
                    "控制栏时间不可见且画面静止，无法确认是否暂停；不自动点击",
                    "warning",
                )
                return
            else:
                if now - self._unknown_since > 20:
                    self._log("视频仍在播放，但控制栏/时间尚未出现；继续监控", "warning")
                    self._unknown_since = now
        self._status("playing", "播放中（控制栏隐藏，等待同步时间）")
        self._emit_preview(frame)
        self._sleep(max(0.1, self.settings.poll_interval))

    # ------------------------------------------------------------------ 主循环
    def _main_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._main_loop_run()
                return
            except ExamRecoveryWait as exc:
                self._wait_exam_recovery(exc)
            except ForegroundRecheck:
                self._log("页面或输入状态变化，撤销旧动作并重新识别页面", "warning")

    def _wait_exam_recovery(self, error: ExamRecoveryWait) -> None:
        message = str(error)
        progress = getattr(self, '_exam_progress', None)
        phase = ('confirmation-sent' if progress.confirmation_sent else 'submission-sent') if (
            progress and progress.submission_pending) else 'answering'
        scope = progress.scope if progress else self._course_controller.page_key.split('@')[0]
        wait_key = (scope, phase, message)
        if wait_key != getattr(self, '_last_exam_wait', None):
            self._last_exam_wait = wait_key
            self._log(f'测验等待恢复：{message}；保留选择和批改，稍后重新核验', 'warning')
        self._stop_reason = '用户停止'
        self._status('waiting_exam', '测验等待恢复，保留当前进度；F8 可停止')
        if error.model_retry and progress and progress.model_resume_identity and progress.model_resume_context:
            # 只重试模型；没有输入、没有待确认提交。变化由下一张图与完整清单核验。
            self._sleep(min(15, 3 * 2 ** min(3, max(0, progress.model_wait_count - 1))))
            self._force_full = True
            return
        self._sleep(15)
        self._reset_after_focus_wait()

    def _main_loop_run(self) -> None:
        while not self.stop_event.is_set():
            self._check_stop()
            if not self._ensure_foreground():
                raise StopAutomation()
            if self._browser_reader and self._accessible_video_tick():
                if self.settings.preview_enabled and time.time() - self.last_preview >= 2:
                    # 此模式不运行旧 OCR 播放循环；仍更新真实画面，避免显示上一页的旧预览。
                    self.last_preview = time.time()
                    data = preview_jpeg(self._grab().image, 1000, 82)
                    if data:
                        self._emit("preview", jpeg=data)
                self._sleep(1.0)
                continue
            now = time.time()
            if self._refresh_geometry():
                self._force_full = True
            if self.time_box and not self.quiz_active and not self.navigating:
                self._keep_controls_awake(force=True)
            frame = self._grab()
            now = time.time()

            if self.video_playing_unknown_time and self.time_box is None:
                self._handle_unknown_playing(frame)
                continue

            if self.time_box is None or self._force_full:
                self._force_full = False
                view = self._scan(frame)
                if self._handle_scan_interrupts(view, frame):
                    continue
                if view.time is None:
                    self._handle_no_time(frame, view)
                    continue
            else:
                reading = self._read_time_fast(frame)
                if reading:
                    self.fast_fail = 0
                    self._on_reading(reading)
                else:
                    self.fast_fail += 1
                    if self.fast_fail == 2 and now - getattr(self, "_last_wake", 0) >= 6:
                        self._last_wake = now
                        self._log("播放时间识别丢失，移动鼠标唤出控制栏后重试")
                        self._wake_controls()
                        self._sleep(0.35)
                        frame = self._grab()
                        reading = self._read_time_fast(frame)
                        if reading:
                            self.fast_fail = 0
                            self._on_reading(reading)
                            self._emit_preview(frame)
                            self._sleep(max(0.1, self.settings.poll_interval))
                            continue
                    if self.fast_fail >= 3 and now - self.last_relocate >= 8:
                        self._log("播放时间识别丢失，重新定位…", "warning")
                        self.last_relocate = now
                        view = self._scan(frame)
                        if self._handle_scan_interrupts(view, frame):
                            continue
                        if view.time is None:
                            self._handle_no_time(frame, view)
                            continue
                        self.fast_fail = 0

            now = time.time()
            self._check_stop()
            if self._maybe_resume_paused(frame):
                continue
            if self.time_reading and self.duration > 0:
                if self._is_near_end(self.time_reading):
                    self.end_streak += 1
                    pct = self.time_reading.percent
                    self._status("completed", f"视频接近结束（{pct:.0%}）")
                    if self.end_streak >= max(1, self.settings.completion_confirmations):
                        if self.completion_handled:
                            self._sleep(3.0)
                            continue
                        self.completion_handled = True
                        if self._try_next_video_on_page(frame):
                            continue
                        self._status("navigating", "视频已看完，准备进入下一节")
                        if not self._advance("视频播放完毕"):
                            return
                        continue
                else:
                    self.end_streak = 0
                    stalled = now - self.last_progress_wall
                    if stalled >= self.settings.stall_seconds:
                        if now - self.last_stall_attempt >= max(3.0, self.settings.resume_cooldown):
                            self._handle_stall(frame)
                            continue
                    elif stalled >= 3:
                        self._status("playing", f"播放中 {self._time_status_text()}")
            else:
                if now - self.last_full_scan >= 8:
                    view = self._scan(frame)
                    if self._handle_scan_interrupts(view, frame):
                        continue
                    if view.time is None:
                        self._handle_no_time(frame, view)
                        continue

            if now - self.last_full_scan >= self.settings.full_scan_interval and not self.quiz_active:
                view = self._scan(frame)
                if self._handle_scan_interrupts(view, frame):
                    continue

            self._emit_preview(frame)
            elapsed = time.time() - now
            self._sleep(max(0.1, self.settings.poll_interval - elapsed))

    def _accessible_video_tick(self, snapshot: CourseSnapshot | None = None) -> bool:
        """整页清单模式与旧截图播放路径互斥，非视频页仍使用现有测验流程。"""
        if not self._browser_reader:
            return False
        self._check_stop()
        generation = self._focus_generation
        if not self._ensure_foreground():
            raise StopAutomation()
        if generation != self._focus_generation:
            snapshot = None
        snapshot = snapshot or self._browser_reader.read()
        if not snapshot.complete or not snapshot.page_key:
            now = time.monotonic()
            if self._incomplete_snapshot_since is None:
                self._incomplete_snapshot_since = now
            if now - self._incomplete_snapshot_since < 10:
                problem = snapshot.problem if isinstance(snapshot.problem, str) else ""
                self._status("scanning", problem if problem.startswith(
                                 ("当前活动页是考试页面", "当前活动页是浏览器错误页"))
                             else "等待整页任务清单完整，不执行输入")
                return True
            raise NavigationFailed(snapshot.problem or "无法确认完整章节身份和视频清单")
        self._incomplete_snapshot_since = None
        now = time.monotonic()
        if self.settings.save_debug_frames and now - self._last_live_inventory_save >= 5:
            self._last_live_inventory_save = now
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            temporary = LOG_DIR / "live_inventory.tmp"
            temporary.write_text(json.dumps(asdict(snapshot), ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(LOG_DIR / "live_inventory.json")
        signature = (snapshot.page_key, snapshot.page_kind, len(snapshot.videos),
                     bool(snapshot.video_tab_token), bool(snapshot.quiz_tab_token), bool(snapshot.content_tab_token))
        if signature != self._body_signature:
            if self._body_signature is None or signature[0] != self._body_signature[0]:
                self._body_seen_at = now
                self._pending_writeback_at = None
                self._action_failures.clear()
            self._body_signature = signature
            self._body_changed_at = now
        if now - self._body_seen_at < 3 or now - self._body_changed_at < 1:
            self.time_reading = None
            self._status("scanning", "复核章节正文和整页播放器清单", duration=0)
            return True
        previous_probe = self._last_popup_probe_at
        if self._probe_accessible_popup(snapshot, now):
            return True
        if self._last_popup_probe_at != previous_probe:
            # OCR 期间播放器可能已自行恢复、弹出题目或切换正文；输入前刷新 UIA。
            snapshot = self._browser_reader.read()
            if (not snapshot.complete or snapshot.page_key != signature[0] or snapshot.popup_quiz
                    or len(snapshot.videos) != signature[2]):
                return True
            now = time.monotonic()
        snapshot = self._apply_visual_task_evidence(snapshot)
        if snapshot.page_key != self._course_controller.page_key:
            if snapshot.page_key.split('@')[0] != self._course_controller.page_key.split('@')[0]:
                self._chapter_quiz_done = False
                self._video_tab_progress.clear()
            self._reset_video_tracking()
            self._video_retry_count = 0
            self._last_video_retry = 0
        self._observe_validation_section(snapshot)
        # 先登记本次观察的卡片身份；知识标签恢复可能提前返回，下一轮仍须
        # 能区分同章 @1→@0 与真正换章，避免清掉刚确认的测验完成状态。
        decision = self._course_controller.decide(snapshot, time.monotonic(), self.settings.auto_resume)
        if self._recover_accessible_content(snapshot):
            return True
        if (snapshot.documents and not snapshot.popup_quiz
                and all(video.finished for video in snapshot.videos)):
            return self._handle_accessible_document(snapshot)
        progress = self._exam_progress
        if (snapshot.page_kind == 'unknown' and not snapshot.videos and snapshot.quiz_tab_token
                and progress and progress.submission_pending
                and (not progress.scope or progress.scope == snapshot.page_key.split('@')[0])):
            # 提交后短暂缺失正文不能触发切标签；先查迟到确认/结果，保留原事务。
            frame = self._grab()
            view = self._scan(frame, track_time=False)
            if view.exam.detected:
                self._handle_exam(view, frame, _progress=progress)
            else:
                self._status('waiting_exam', '上次提交结果尚未确认，保留页面等待新结果')
                self._sleep(0.5)
            return True
        inventory = f"{snapshot.page_key} {snapshot.inventory_text()}"
        if snapshot.videos and inventory != self._last_inventory_text:
            self._last_inventory_text = inventory
            self._log(snapshot.inventory_text())
        pending_exam = self._exam_progress
        if (self._confirmed_knowledge_text(snapshot)
                and (self._chapter_quiz_done or snapshot.quiz_completed is True)
                and not (pending_exam and pending_exam.submission_pending
                    and (not pending_exam.scope or pending_exam.scope == snapshot.page_key.split('@')[0]))):
            # 已通过测验且当前知识正文已确认加载：不再重复切回已选中的学习知识标签，
            # 交给现有待办/页尾门槛决定是否离开；当前节仍有待办时仍保持等待与拦截。
            return self._open_accessible_pending(snapshot)
        if (decision.action in {Action.WAIT, Action.STOP}
                and self._reveal_accessible_unloaded_video(
                    snapshot, decision.video_key, time.monotonic())):
            return True
        if decision.action is Action.STOP:
            raise NavigationFailed(decision.reason)
        if decision.action is Action.LEGACY_PAGE:
            # 只将已确认的非视频内容交给原测验/导读处理；绝不进入旧播放路径。
            return self._handle_accessible_nonvideo(snapshot)
        if decision.action is Action.WAIT:
            active = next((video for video in snapshot.videos if video.key == decision.video_key), None)
            self.time_reading = None
            self.time_box = None
            self._status("playing" if active and active.paused is False else "scanning", decision.reason,
                         current=active.current if active else None,
                         duration=active.duration if active else None)
            if active and now - self._last_accessible_progress_log >= 10:
                self._last_accessible_progress_log = now
                self._log(f"监控第 {active.order} 个视频：时间 {active.current}/{active.duration}；暂停={active.paused}")
            return True
        if self.settings.dry_run:
            self._log(f"[试运行] {snapshot.inventory_text()}；将执行：{decision.reason}", "dry")
            self._stop_reason = "整页盘点试运行完成（未执行输入）"
            raise StopAutomation()
        if decision.action in {Action.PLAY, Action.OPEN_VIDEO_TAB, Action.OPEN_QUIZ_TAB, Action.PAUSE_COMPLETED}:
            success = self._activate_accessible(decision.token, decision.video_key or decision.reason)
            if (decision.action is Action.OPEN_QUIZ_TAB
                    and (success or self._last_accessible_action_attempted)):
                self._course_controller.acted(decision, time.monotonic())
            if not success:
                return True
            if decision.action is not Action.OPEN_QUIZ_TAB:
                self._course_controller.acted(decision, time.monotonic())
            self._log(decision.reason)
            return True
        if decision.action is Action.LOAD_ERROR:
            if self._video_retry_count >= 4:
                raise NavigationFailed("视频加载连续重试失败，停止重复输入")
            if time.time() - self._last_video_retry < 2.5:
                return True
            frame = self._grab()
            view = self._scan(frame, track_time=False)
            if self._retry_video_error(view):
                return True
            raise NavigationFailed("已确认播放器加载错误，但未找到可操作的重试入口")
        if decision.action is Action.PAGE_DONE:
            self._reset_video_tracking()
            if not self.settings.auto_next:
                self._stop_reason = "整页视频已完成（自动切换已关闭）"
                raise StopAutomation()
            chapter_id = snapshot.page_key.split(":")[-1].split("@")[0]
            current_pending = any(row.key == f"cur{chapter_id}" for row in snapshot.pending)
            if snapshot.quiz_tab_token and current_pending and not self._chapter_quiz_done:
                if not self._activate_accessible(snapshot.quiz_tab_token, "当前章节测验"):
                    return True
                self._log("整页视频已完成，进入本节章节测验")
                self._sleep(1)
                return True
            if current_pending and not self._chapter_quiz_done:
                if self._advance_accessible_video_tab(snapshot, now):
                    return True
                if self._pending_writeback_at is None:
                    self._pending_writeback_at = now
                if now - self._pending_writeback_at > 30:
                    raise NavigationFailed("视频任务点已完成，但本节目录仍有待办，尚未确认其他任务入口")
                self.time_reading = None
                self._status("scanning", "等待本节目录完成状态同步，暂不跳节", duration=0)
                return True
            self._pending_writeback_at = None
            return self._open_accessible_pending(snapshot)
        return False

    def _advance_accessible_video_tab(self, snapshot: CourseSnapshot, now: float) -> bool:
        """同一节有多个视频卡片标签时，逐个切换未访问卡片，不把未加载卡片当作已完成。"""
        if self.settings.dry_run or snapshot.popup_quiz or not snapshot.complete:
            return False
        tabs = [tab for tab in snapshot.video_tabs
                if tab.token and tab.enabled is not False]
        if len(tabs) < 2:
            return False
        scope = snapshot.page_key.split("@")[0]
        chapter = scope.split(":")[-1]
        if not any(row.key == f"cur{chapter}" for row in snapshot.pending):
            return False
        progress = self._video_tab_progress.setdefault(scope, VideoTabProgress())
        by_key = {tab.key: tab for tab in tabs}
        if progress.last_click_at and snapshot.page_key != progress.last_click_page:
            progress.last_click_at = 0.0
            progress.last_click_key = ""
            progress.last_click_page = ""
        if progress.last_click_at and now - progress.last_click_at < 4:
            self._status("scanning", "等待视频标签切换后重新盘点正文", duration=0)
            return True
        selected = [tab for tab in tabs if tab.selected is True]
        current = selected[0] if len(selected) == 1 else None
        if current is None:
            suffix = snapshot.page_key.rsplit("@", 1)[1] if "@" in snapshot.page_key else ""
            if suffix.isdigit():
                # 卡片 iframe 的 num 从 0 开始；标签栏按 DOM 顺序从 1 编号。
                card_ordinal = int(suffix) + 1
                current = next((tab for tab in tabs if tab.ordinal == card_ordinal), None)
        if current is None and progress.active_key in by_key:
            current = by_key[progress.active_key]
        if current is not None:
            progress.visited.add(current.key)
            progress.active_key = current.key
        candidates = [tab for tab in tabs if tab.key not in progress.visited]
        if not candidates:
            return False
        target = candidates[0]
        success = self._activate_accessible(target.token, f"当前章节视频标签:{target.key}")
        attempted = success or getattr(self, "_last_accessible_action_attempted", False)
        if not attempted:
            return True
        progress.visited.add(target.key)
        progress.active_key = target.key
        progress.last_click_key = target.key
        progress.last_click_page = snapshot.page_key
        progress.last_click_at = now
        self._pending_writeback_at = None
        if success:
            self._reset_video_tracking()
            self._log(f"本节仍有目录待办，已切换到未访问的视频标签：{target.label}")
            self._status("scanning", f"切换到本节视频标签：{target.label}", duration=0)
        return True

    def _probe_accessible_popup(self, snapshot: CourseSnapshot, now: float) -> bool:
        """视频弹层未必暴露到 UIA；定期独立 OCR 检查，不依赖 popup_quiz 标记。"""
        if not snapshot.videos and not snapshot.popup_quiz:
            return False
        if not snapshot.popup_quiz and now - self._last_popup_probe_at < 5:
            return False
        self._last_popup_probe_at = now
        frame = self._grab()
        view = self._scan(frame, track_time=False)
        if (len(snapshot.videos) == 1 and snapshot.videos[0].task_required is False
            and len(view.videos) == 1 and view.task_completed is not None):
            # 单播放器时才可无歧义地补充 OCR 任务点；多播放器不借用全局任务状态。
            self._visual_task_evidence = (snapshot.page_key, view.task_completed)
        self._last_popup_probe_at = time.monotonic()
        if view.quiz.detected:
            self._popup_unreadable_since = None
            source = "整页提示 + OCR" if snapshot.popup_quiz else "独立 OCR 巡检"
            self._log(f"视频弹题已识别（{source}）：{view.quiz.kind}；{len(view.quiz.options)} 个选项")
            self._handle_quiz(view, frame)
            return True
        if snapshot.popup_quiz:
            if self._popup_unreadable_since is None:
                self._popup_unreadable_since = now
            if now - self._popup_unreadable_since > 20:
                raise NavigationFailed("播放器弹题尚未识别完整，已停止播放输入")
            self.time_reading = None
            self._status("quiz", "等待视频弹题题面完整，暂不点击播放", duration=0)
            return True
        self._popup_unreadable_since = None
        return False

    def _apply_visual_task_evidence(self, snapshot: CourseSnapshot) -> CourseSnapshot:
        evidence = self._visual_task_evidence
        if (evidence and evidence[0] == snapshot.page_key and len(snapshot.videos) == 1
            and snapshot.videos[0].completed is None and snapshot.videos[0].task_required is False):
            return replace(snapshot, videos=[replace(snapshot.videos[0], completed=evidence[1], task_required=True)],
                           diagnostics={**snapshot.diagnostics, 'visual_task_status': evidence[1]})
        return snapshot

    def _accessible_video_needs_reveal(self, video) -> bool:
        if video.player_offscreen is True:
            return True
        if not video.player_bounds:
            return False
        left, top, right, bottom = video.player_bounds
        visible_width = min(right, self.window.right) - max(left, self.window.left)
        visible_height = min(bottom, self.window.bottom) - max(top, self.window.top)
        return visible_width < 100 or visible_height < 80

    def _reveal_accessible_unloaded_video(self, snapshot: CourseSnapshot,
                                          preferred_key: str, now: float) -> bool:
        """待播视频在屏幕外时控件可能尚未加载；只滚动正文显露，不点击旧按钮。"""
        if self.settings.dry_run or snapshot.popup_quiz:
            return False
        pending_exam = self._exam_progress
        if (pending_exam and pending_exam.submission_pending
                and (not pending_exam.scope or pending_exam.scope == snapshot.page_key.split('@')[0])):
            return False
        if snapshot.page_key != self._video_reveal_page:
            self._video_reveal_page = snapshot.page_key
            self._video_reveal_attempts.clear()
        for video in snapshot.videos:
            if video.finished or video.play_token or video.paused is True:
                self._video_reveal_attempts.pop(video.key, None)
        pending = [video for video in snapshot.videos
            if not video.finished and not video.play_token and video.paused is not True
            and video.player_token and self._accessible_video_needs_reveal(video)
            and (not preferred_key or video.key == preferred_key)]
        if not pending:
            return False
        video = pending[0]
        attempts = self._video_reveal_attempts.get(video.key, 0)
        if attempts >= 3 or now - self._last_video_reveal_at < 0.8:
            return False
        self._video_reveal_attempts[video.key] = attempts + 1
        self._last_video_reveal_at = now
        revealed = False
        try:
            revealed = self._browser_reader.reveal(video.player_token)
        except AccessibilityActionError as exc:
            self._log(f'显露待播视频控件失败，作废旧位置后重读：{exc}', 'warning')
        if not revealed:
            x = self.window.left + int(self.window.width * 0.42)
            y = self.window.top + int(self.window.height * 0.58)
            try:
                self._scroll_screen(x, y, -3)
            except Exception as exc:
                self._log(f'滚动正文显露待播视频失败：{exc}', 'warning')
        self._log(f'第 {video.order} 个待播视频尚未显露播放控件，滚动正文显露后重新盘点'
                  f'（{attempts + 1}/3）')
        self._status('scanning', f'滚动正文显露第 {video.order} 个视频')
        self._sleep(.5)
        return True

    def _activate_accessible(self, token: str, identity: str) -> bool:
        """失败后只重新观察，不在旧控件上重复切换播放或重复导航。"""
        self._last_accessible_action_attempted = False
        self._require_input_foreground()
        try:
            self._browser_reader.activate(token, self._click_screen)
        except AccessibilityActionError as exc:
            attempted = getattr(self._browser_reader, 'last_action_attempted', None)
            self._last_accessible_action_attempted = attempted if isinstance(attempted, bool) else True
            count = self._action_failures.get(identity, 0) + 1
            self._action_failures[identity] = count
            if count >= 3:
                raise NavigationFailed(f"重新定位 3 次仍无法操作：{exc}") from exc
            self._log(f"控件变化，重新读取后复核（{count}/3）：{exc}", "warning")
            self._status("scanning", "重新定位浏览器控件，等待下一次整页复核", duration=0)
            self._sleep(0.5)
            return False
        self._last_accessible_action_attempted = True
        self._action_failures.pop(identity, None)
        self._log(f"控件操作：{self._browser_reader.last_action}")
        return True

    @staticmethod
    def _confirmed_knowledge_text(snapshot: CourseSnapshot) -> bool:
        """已加载的纯文字学习知识正文：没有媒体/文档任务，但正文确已出现。"""
        if (snapshot.page_kind != 'unknown' or not snapshot.complete
                or snapshot.videos or snapshot.documents or snapshot.popup_quiz
                or not snapshot.content_tab_token):
            return False
        diagnostics = snapshot.diagnostics or {}
        if diagnostics.get('knowledge_content'):
            return True
        # 兼容本修复前保存的完整清单：仍须有正文标题、唯一学习知识标签且无任务标记。
        tasks = diagnostics.get('video_tasks') or {}
        tabs = diagnostics.get('task_tabs') or []
        return bool(diagnostics.get('page_title') and tasks.get('markers', 0) == 0
                    and any(isinstance(tab, dict)
                        and re.fullmatch(r'\d*\s*学习知识', str(tab.get('label', '')).strip())
                        for tab in tabs))

    def _recover_accessible_content(self, snapshot: CourseSnapshot) -> bool:
        """只进入真实学习知识标签后重盘；测验通过不代表其它同节任务完成。"""
        scope = snapshot.page_key.split('@')[0]
        pending_exam = self._exam_progress
        if (not snapshot.complete or not scope or snapshot.popup_quiz
                or (pending_exam and pending_exam.submission_pending
                    and (not pending_exam.scope or pending_exam.scope == scope))):
            return False
        now = time.monotonic()
        state = self._content_tab_progress.get(scope)
        chapter = scope.split(':')[-1]
        current_pending = any(row.key == f'cur{chapter}' for row in snapshot.pending)
        quiz_done = self._chapter_quiz_done or snapshot.quiz_completed is True
        if (snapshot.videos or snapshot.documents or snapshot.page_kind in {'intro', 'empty', 'other'}
                or self._confirmed_knowledge_text(snapshot)):
            if state is not None:
                state.ready = True
            return False
        if state is not None and state.ready:
            if not (snapshot.page_kind == 'quiz' and quiz_done and current_pending
                    and snapshot.content_tab_token):
                return False
            if state.attempts >= 2:
                self._save_debug(self._grab(), None, 'content_tab_unconfirmed')
                raise NavigationFailed('学习知识已重盘但本节仍有待办，已停止重复切换；未重答测验或离开当前章节')
            state.ready = state.attempted = False
        if state is not None and state.attempted:
            # Chrome 有时两个标签 selected 都为 False，不能据此反复点击。
            # 也不能在切到 @0 的加载空档又跳回测验。
            if now - state.started_at > 30:
                self._save_debug(self._grab(), None, 'content_tab_unconfirmed')
                raise NavigationFailed('已请求学习知识标签，但正文类型或任务仍未确认；未重答测验或切换章节')
            self._status('scanning', '等待学习知识正文加载，重新盘点同节任务；不重答测验')
            return True
        eligible = (snapshot.page_kind == 'unknown' or
                    (snapshot.page_kind == 'quiz' and quiz_done and current_pending))
        if not eligible or not snapshot.content_tab_token:
            return False
        if self.settings.dry_run:
            self._stop_reason = '试运行不切换学习知识标签；未作答、提交或切节'
            raise StopAutomation()
        # 重新读取同一课程卡片的真实入口，撤销旧清单的 token。
        fresh = self._browser_reader.read()
        if (not fresh.complete or fresh.page_key != snapshot.page_key
                or fresh.popup_quiz or not fresh.content_tab_token):
            self._status('scanning', '知识入口或章节已变化，撤销旧动作后重新盘点')
            return True
        if fresh.page_kind == 'quiz' and fresh.quiz_completed is True:
            self._chapter_quiz_done = True
        fresh_pending = any(row.key == f'cur{chapter}' for row in fresh.pending)
        if (fresh.videos or fresh.documents or fresh.page_kind not in {'quiz', 'unknown'}
                or (fresh.page_kind == 'quiz' and not (
                    (self._chapter_quiz_done or fresh.quiz_completed is True) and fresh_pending))):
            return True
        state = self._content_tab_progress.setdefault(scope, ContentTabProgress(fresh.page_key, now))
        if state.attempts >= 2:
            self._save_debug(self._grab(), None, 'content_tab_unconfirmed')
            raise NavigationFailed('学习知识入口连续未确认可操作，已停止重复定位；未切换其它章节')
        state.attempts += 1
        state.origin_key = fresh.page_key
        success = False
        try:
            success = self._activate_accessible(fresh.content_tab_token, '当前章节学习知识')
        finally:
            state.attempted = success or self._last_accessible_action_attempted
            if state.attempted:
                state.started_at = time.monotonic()
                self._pending_writeback_at = None
                self._log('已请求进入本节学习知识，重新核验真实正文；保留已通过测验，不跳过本节待办')
        return True

    def _handle_accessible_nonvideo(self, snapshot: CourseSnapshot) -> bool:
        if snapshot.documents:
            return self._handle_accessible_document(snapshot)
        frame = self._grab()
        view = self._scan(frame, track_time=False)
        view = self._restore_native_exam_context(frame, view, snapshot)
        if view.exam.detected:
            self._handle_exam(view, frame)
            if self._chapter_quiz_done:
                self._open_accessible_pending(self._browser_reader.read())
            return True
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            return True
        if view.quiz_entry:
            self._click_line(view.quiz_entry, "进入章节测验")
            self._sleep(1)
            return True
        if self.settings.experimental_navigation and snapshot.page_kind in {'intro','empty'}:
            return self._navigate_footer(snapshot)
        if snapshot.page_kind == "empty" and self._click_empty_next(view):
            return True
        if snapshot.page_kind == "intro" and self._click_intro_next(view):
            return True
        raise NavigationFailed("已确认非视频页面，但未识别到相应操作入口；未执行播放点击")

    @staticmethod
    def _document_at_end(document) -> bool:
        if not document.viewport_bounds or not document.pages:
            return False
        viewport = document.viewport_bounds
        last = document.pages[-1].bounds
        return (last[3] > viewport[1] and last[3] <= viewport[3] + 4
            and last[2] > viewport[0] and last[0] < viewport[2])

    @staticmethod
    def _document_page_signature(document) -> tuple:
        return tuple((page.number, round(page.bounds[2]-page.bounds[0], 1),
                      round(page.bounds[3]-page.bounds[1], 1)) for page in document.pages)

    def _verified_document_snapshot(self, snapshot: CourseSnapshot) -> CourseSnapshot:
        if not snapshot.complete or not snapshot.documents:
            return snapshot
        chapter = snapshot.page_key.split('@')[0].split(':')[-1]
        if any(row.key == f'cur{chapter}' for row in snapshot.pending):
            return snapshot
        for doc in snapshot.documents:
            if doc.completed is True:
                continue
            progress = self._document_progress.get(doc.key)
            if (doc.completed is False or doc.problem or not doc.pages or not doc.viewport_bounds
                    or not progress or not progress.end_reached or not self._document_at_end(doc)
                    or progress.page_signature != self._document_page_signature(doc)):
                return snapshot
        evidence = ('native-document-completed' if all(doc.completed is True for doc in snapshot.documents)
                    else 'inner-document-end-and-no-current-pending')
        return replace(snapshot, documents=[replace(doc, completed=True) for doc in snapshot.documents],
            diagnostics={**snapshot.diagnostics, 'document_completion_evidence': evidence})

    def _handle_accessible_document(self, snapshot: CourseSnapshot) -> bool:
        """只滚真实文档内部；到末页后仍须任务/目录完成证据才可离开。"""
        if not snapshot.complete or not snapshot.page_key or not snapshot.documents:
            return True
        if self.settings.dry_run:
            self._stop_reason = '文档盘点试运行完成，未滚动或切节'
            raise StopAutomation()
        scope = snapshot.page_key.split('@')[0]
        pending_exam = self._exam_progress
        if pending_exam and pending_exam.submission_pending and (not pending_exam.scope or pending_exam.scope == scope):
            self._status('waiting_exam', '上次提交尚未确认，保留文档页面等待测验结果')
            return True
        now = time.monotonic()
        for document in snapshot.documents:
            if document.completed is True:
                continue
            progress = self._document_progress.setdefault(document.key, DocumentProgress(now))
            if document.problem or not document.pages or not document.viewport_bounds:
                if now - progress.first_seen > 20:
                    raise NavigationFailed(document.problem or '文档页码或滚动区域仍未完整，未猜测输入')
                self._status('scanning', '等待本节内嵌文档和页码加载完整')
                return True
            signature = self._document_page_signature(document)
            if progress.page_signature != signature:
                progress.page_signature = signature
                progress.end_reached = False
                progress.last_position = None
                progress.unchanged = 0
            if self._document_at_end(document):
                if not progress.end_reached:
                    progress.end_reached = True
                    self._log(f'第 {document.order} 个文档已到实际末页，核验任务状态和本节待办')
                continue
            x0, y0, x1, y1 = document.viewport_bounds
            left, top = max(x0, self.window.left), max(y0, self.window.top)
            right = min(x1, self.window.left + self.window.width)
            bottom = min(y1, self.window.top + self.window.height)
            if document.viewport_offscreen is True or right-left < 100 or bottom-top < 100:
                if progress.reveal_attempts >= 2:
                    raise NavigationFailed('内嵌文档滚动区域两次仍未显露，未操作外层正文或目录')
                self._require_input_foreground()
                progress.reveal_attempts += 1
                self._browser_reader.reveal(document.viewport_token)
                return True
            progress.reveal_attempts = 0
            position = tuple(round(page.bounds[1]-y0, 1) for page in document.pages)
            if progress.last_position is not None:
                progress.unchanged = progress.unchanged + 1 if position == progress.last_position else 0
            if progress.unchanged >= 2 or progress.scroll_attempts >= 64:
                self._save_debug(self._grab(), None, 'document_scroll_stalled')
                raise NavigationFailed('内嵌文档滚动没有推进或达到上限，已停止输入并保留现场')
            self._require_input_foreground()
            progress.last_position = position
            progress.scroll_attempts += 1
            try:
                native = self._browser_reader.scroll_document_to_end(document.viewport_token)
            except AccessibilityActionError:
                self._status('scanning', '文档滚动结果未确认，先重读位置，不重复旧输入')
                return True
            if not native:
                self._scroll_screen(int((left+right)/2), int((top+bottom)/2), -120)
            self._log(f'已请求第 {document.order} 个内嵌文档滚到最底部，重新读取末页与任务状态')
            self._sleep(.8)
            return True
        if snapshot.quiz_tab_token and not self._chapter_quiz_done:
            if not self.settings.dry_run and self._activate_accessible(snapshot.quiz_tab_token, '文档后的本节测验'):
                self._log('文档已到末页，进入同节测验核验；不跳过当前待办')
            return True
        verified = self._verified_document_snapshot(snapshot)
        chapter = scope.split(':')[-1]
        if (any(row.key == f'cur{chapter}' for row in verified.pending)
                or any(doc.completed is not True for doc in verified.documents)):
            since = self._document_writeback_at.setdefault(scope, now)
            if now - since > 30:
                self._save_debug(self._grab(), None, 'document_completion_pending')
                raise NavigationFailed('文档已到末页，但未确认任务完成或目录同步，未点击下一节')
            self._status('scanning', '文档已到末页，等待真实任务完成状态和目录同步')
            return True
        self._document_writeback_at.pop(scope, None)
        return self._open_accessible_pending(verified)

    def _observe_validation_section(self, snapshot: CourseSnapshot) -> None:
        if self.settings.validation_section_limit <= 0 or not snapshot.complete or not snapshot.page_key:
            return
        if (snapshot.documents and all(doc.completed is True for doc in snapshot.documents)
                and not snapshot.videos and not snapshot.quiz_tab_token and snapshot.page_kind != 'quiz'):
            # 首见已经完成的文档不能因为目录短暂仍挂待办，冒充本run的新任务。
            return
        key = snapshot.page_key.split('@')[0]
        task_page = bool(snapshot.videos or snapshot.documents or snapshot.page_kind == 'quiz' or snapshot.quiz_tab_token)
        chapter = key.split(':')[-1]
        unfinished = (any(video.completed is False and video.task_required is not False for video in snapshot.videos)
            or any(document.completed is False for document in snapshot.documents)
            or snapshot.quiz_completed is False
            or any(row.key == f'cur{chapter}' for row in snapshot.pending))
        if task_page and unfinished:
            self._validation_started.add(key)

    def _record_validation_completion(self, snapshot: CourseSnapshot) -> None:
        limit = self.settings.validation_section_limit
        if limit <= 0 or self.verify_exam_only or self.inspect_review_only or self.inspect_footer_only:
            return
        key = snapshot.page_key.split('@')[0]
        positive_completion = (bool(snapshot.videos) and all(v.finished for v in snapshot.videos)
            or bool(snapshot.documents) and all(doc.completed is True for doc in snapshot.documents)
            or snapshot.quiz_completed is True or self._chapter_quiz_done)
        if (key not in self._validation_started or not snapshot.complete
                or not positive_completion or snapshot.navigation_block(self._chapter_quiz_done)):
            return
        if not any(item['page_key'] == key for item in self._validation_completed):
            evidence = dict(page_key=key,title=snapshot.diagnostics.get('page_title',''),
                completed_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                quiz_completed=snapshot.quiz_completed is True or self._chapter_quiz_done,
                videos=[dict(order=v.order,task_completed=v.completed,playback_finished=v.playback_finished)
                        for v in snapshot.videos],
                documents=[dict(order=doc.order,task_completed=doc.completed)
                           for doc in snapshot.documents])
            self._validation_completed.append(evidence)
            count = len(self._validation_completed)
            self._log(f'连续验证完成 {count}/{limit} 个任务小节：{key} {evidence["title"]}', 'success')
            if self.settings.save_debug_frames:
                try:
                    LOG_DIR.mkdir(parents=True,exist_ok=True)
                    data=dict(target=limit,completed=self._validation_completed,
                        unfinished_observed=sorted(self._validation_started),
                        run_log=self.log_file.name if self.log_file else None)
                    # 先保留本run原始凭证，后续run更新latest不得覆盖这轮结果。
                    if self.log_file:
                        archive = LOG_DIR / f'continuous_validation_{self.log_file.stem}.json'
                        archived_temporary = archive.with_suffix('.tmp')
                        archived_temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
                        archived_temporary.replace(archive)
                    temporary=LOG_DIR/'continuous_validation.tmp'
                    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
                    temporary.replace(LOG_DIR/'continuous_validation.json')
                except OSError as exc:
                    self._log(f'连续验证凭证写入失败，完成证据仍保留日志：{type(exc).__name__}', 'warning')
        if len(self._validation_completed) >= limit:
            self._stop_reason = f'连续验证已完成 {limit} 个任务小节，未进入下一节'
            raise StopAutomation()

    def _open_accessible_pending(self, snapshot: CourseSnapshot) -> bool:
        if not snapshot.complete or not snapshot.page_key:
            self._status("scanning", "等待完整目录后再选择待办", duration=0)
            return True
        snapshot = self._verified_document_snapshot(snapshot)
        self._record_validation_completion(snapshot)
        if not self.settings.auto_next:
            self._stop_reason = "本节任务已完成（自动切换已关闭）"
            raise StopAutomation()
        if self.settings.dry_run:
            self._stop_reason = "试运行不切换橙色目录"
            raise StopAutomation()
        if self.settings.max_sections > 0 and self.sections_finished >= self.settings.max_sections:
            self._stop_reason = "已达到最多连续学习章节数"
            raise StopAutomation()
        chapter_id = snapshot.page_key.split(":")[-1].split("@")[0]
        if any(row.key == f'cur{chapter_id}' for row in snapshot.pending):
            if self._recover_accessible_content(snapshot):
                return True
            now = time.monotonic()
            if self._advance_accessible_video_tab(snapshot, now):
                return True
            if self._pending_writeback_at is None:
                self._pending_writeback_at = now
            if now-self._pending_writeback_at > 30:
                raise NavigationFailed('本节目录仍有待办，尚未确认全部任务完成；未切换其它章节')
            self._status('scanning', '测验结果已读取，等待本节目录完成同步；暂不切章')
            return True
        self._pending_writeback_at = None
        if self.settings.experimental_navigation and snapshot.next_token:
            # 页尾是平台给出的顺序入口。远处的橙色任务不能使尚未开始的
            # 灰旗小节被跳过；仍先核验本节测验，再由导航门槛复核完成状态。
            if snapshot.quiz_tab_token and not self._chapter_quiz_done:
                if self._activate_accessible(snapshot.quiz_tab_token, '核验本节测验后顺序切节'):
                    self._sleep(1)
                return True
            self._log('已确认顺序页尾入口，优先进入下一节，不跳至远处橙色待办')
            return self._navigate_footer(snapshot)
        pending = [row for row in snapshot.pending if row.key != f"cur{chapter_id}"]
        if not pending:
            if snapshot.pending:
                raise NavigationFailed("本节视频已完成，但仍有其他类型任务，未找到可处理入口")
            if self.settings.experimental_navigation:
                if snapshot.quiz_tab_token and not self._chapter_quiz_done:
                    if self._activate_accessible(snapshot.quiz_tab_token,'核验本节测验后再离开'):
                        self._sleep(1)
                    return True
                return self._navigate_footer(snapshot)
            self._stop_reason = "整页目录未发现橙色待办"
            raise StopAutomation()
        target = pending[0]
        if not self._activate_accessible(target.token, target.key):
            return True
        self._chapter_quiz_done = False
        self._reset_video_tracking()
        self._log(f"已选择橙色待办，等待正文：{target.title}")
        for _ in range(15):
            self._sleep(0.8)
            check = self._browser_reader.read()
            if (check.complete and check.page_key and
                    check.page_key.split(":")[-1].split("@")[0] == target.key.removeprefix("cur")):
                self.sections_finished += 1
                self._emit("stats", sections=self.sections_finished, quizzes=self.quizzes_solved)
                self._log(f"进入橙色待办：{target.title}；重新盘点正文")
                return True
        raise NavigationFailed("已操作橙色目录，但未确认章节切换，停止重复点击")

    @staticmethod
    def _chapter_scope(page_key: str) -> str:
        return page_key.split('@', 1)[0]

    @staticmethod
    def _same_chapter(left: str, right: str) -> bool:
        return bool(left and right and
                    AutomationWorker._chapter_scope(left) == AutomationWorker._chapter_scope(right))

    @staticmethod
    def _document_identity_suffix(document) -> str:
        marker = ':document:'
        return document.key.split(marker, 1)[1] if marker in document.key else document.key

    def _carry_verified_documents(self, fresh: CourseSnapshot, verified: CourseSnapshot) -> CourseSnapshot:
        """同章卡片后缀变化时，仅沿用结构和页几何都一致且已被核验的文档完成证据。"""
        if fresh.page_key == verified.page_key or not verified.documents:
            return fresh
        known = {}
        for document in verified.documents:
            if document.completed is True and not document.problem:
                known[self._document_identity_suffix(document)] = (
                    self._document_page_signature(document))
        if not known:
            return fresh
        documents = []
        carried = False
        for document in fresh.documents:
            match = known.get(self._document_identity_suffix(document))
            if (document.completed is None and not document.problem and match is not None
                    and self._document_page_signature(document) == match):
                documents.append(replace(document, completed=True))
                carried = True
            else:
                documents.append(document)
        if not carried:
            return fresh
        return replace(fresh, documents=documents,
            diagnostics={**fresh.diagnostics, 'document_completion_evidence': 'same-chapter-card-change'})

    def _reuse_same_chapter_verification(self, fresh: CourseSnapshot,
                                         verified: CourseSnapshot) -> CourseSnapshot:
        """卡片索引抖动不是换章；只在无相反任务证据时沿用刚核验的整节清单。"""
        fresh = self._verified_document_snapshot(fresh)
        if fresh.page_key == verified.page_key or not self._same_chapter(fresh.page_key, verified.page_key):
            return fresh
        fresh = self._carry_verified_documents(fresh, verified)
        if (fresh.popup_quiz or fresh.videos or fresh.documents
                or fresh.quiz_completed is False
                or fresh.page_kind in {'video', 'document', 'quiz'}):
            return fresh
        if (verified.videos or verified.documents or verified.quiz_completed is True
                or verified.page_kind in {'document', 'video', 'quiz', 'intro', 'empty'}):
            # 长正文显露页尾后，离屏内容 iframe 可能暂不进入可访问性树；
            # 章节身份未变且没有相反任务证据，才沿用显露前已核验的清单。
            return replace(fresh, videos=verified.videos, documents=verified.documents,
                page_kind=verified.page_kind, quiz_completed=verified.quiz_completed,
                diagnostics={**fresh.diagnostics, 'same_chapter_reused_inventory': True})
        return fresh

    def _seek_footer(self, snapshot: CourseSnapshot | None = None):
        """UIA 先显露页尾；否则仅在正文滚动。静止画面不能证明到达末节。"""
        origin = self._chapter_scope(snapshot.page_key) if snapshot else None
        reveals = 0
        native_end_tried = False
        previous = None
        stalls = 0
        view = None
        for step in range(64):
            self._check_stop()
            self._require_input_foreground()
            if self._browser_reader:
                snapshot = self._browser_reader.read()
                if not snapshot.complete or not snapshot.page_key:
                    raise NavigationFailed(snapshot.problem or '寻找页尾时清单不完整，未切换')
                if origin is None:
                    origin = self._chapter_scope(snapshot.page_key)
                if self._chapter_scope(snapshot.page_key) != origin:
                    raise NavigationFailed('寻找页尾期间章节已变化，已撤销本次导航')
                bounds = snapshot.next_bounds
                visible = bounds and self.window.contains(int((bounds[0]+bounds[2])/2),int((bounds[1]+bounds[3])/2))
                if snapshot.next_token and snapshot.next_offscreen is not True and visible:
                    frame = self._grab()
                    return frame,self._scan(frame,track_time=False),snapshot
                if snapshot.next_token and reveals < 2:
                    reveals += 1
                    try:
                        self._require_input_foreground()
                        if self._browser_reader.reveal(snapshot.next_token):
                            self._log('已请求显露正文页尾，重新读取位置后复核')
                        else:
                            reveals=2
                            self._log('页尾控件不能直接显露，改用正文容器滚动')
                    except AccessibilityActionError as exc:
                        self._log(str(exc),'warning')
                    self._sleep(.35)
                    continue
                if snapshot.body_token and not native_end_tried:
                    native_end_tried = True
                    try:
                        self._require_input_foreground()
                        if self._browser_reader.scroll_body_to_end(snapshot.body_token):
                            self._log('已滚动正文容器到页尾，等待内容和按钮加载')
                            self._sleep(.5)
                            continue
                    except AccessibilityActionError as exc:
                        self._log(str(exc),'warning')
                        continue
            frame = self._grab()
            signature = self._content_signature(frame)
            changed = previous is None or float(np.mean(cv2.absdiff(previous,signature))) > .7
            stalls = 0 if changed else stalls+1
            previous = signature
            # UIA 不暴露按钮时才用 OCR；长文滚动期间无需每次重复整页 OCR。
            if step % 4 == 0 or stalls:
                view = self._scan(frame,track_time=False)
                if self._visible_footer_line(frame,view):
                    return frame,view,snapshot
            if stalls >= 5:
                self._save_debug(frame,view,'footer_not_confirmed')
                raise NavigationFailed('正文连续滚动无变化，但未确认下一节按钮；没有当作末节或继续点击')
            self._status('navigating',f'查找正文页尾（{step+1}/64），不滚动目录')
            anchor=.58 if stalls >= 2 else .35
            self._scroll_screen(self.window.left+int(self.window.width*anchor),self.window.top+int(self.window.height*.72),-max(4,min(10,self.window.height//180)))
            self._sleep(.35)
        raise NavigationFailed('长正文查找达到上限，尚未确认页尾导航；未切换章节')

    @staticmethod
    def _visible_footer_line(frame: Frame, view: PageView) -> OcrLine | None:
        line=view.next_button
        if not line or line.x1>=frame.width*.76 or line.cy<=frame.height*.45:
            return None
        paired=any(compact_text(l.text) in {'上一节','上一页'} and abs(l.cy-line.cy)<max(25,line.height*2) for l in view.lines)
        crop=frame.image[max(0,line.y0-12):min(frame.height,line.y1+12),max(0,line.x0-20):min(frame.width,line.x1+20)]
        blue=0
        if crop.size:
            hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
            blue=float(((hsv[:,:,0]>85)&(hsv[:,:,0]<140)&(hsv[:,:,1]>75)).mean())
        return line if paired or blue>.2 else None

    def _navigate_footer(self, snapshot: CourseSnapshot) -> bool:
        snapshot = self._verified_document_snapshot(snapshot)
        origin_key = snapshot.page_key
        self._record_validation_completion(snapshot)
        if not self.settings.auto_next or (self.settings.max_sections > 0 and
                self.sections_finished >= self.settings.max_sections):
            self._stop_reason = '自动下一节已关闭或已达到连续学习上限'
            raise StopAutomation()
        block = snapshot.navigation_block(self._chapter_quiz_done)
        if block:
            raise NavigationFailed(block+'；未点击页尾下一节')
        if self.settings.dry_run:
            self._stop_reason = '试运行不滚动或切换页尾'
            raise StopAutomation()
        frame,view,located = self._seek_footer(snapshot)
        fresh = self._browser_reader.read()
        if not fresh.complete or not fresh.page_key or not self._same_chapter(fresh.page_key, snapshot.page_key):
            raise NavigationFailed('定位页尾后章节或清单改变，未点击旧按钮')
        fresh = self._reuse_same_chapter_verification(fresh, snapshot)
        block = fresh.navigation_block(self._chapter_quiz_done)
        if block or fresh.next_enabled is False:
            raise NavigationFailed((block or '下一节按钮不可用')+'；未切换')
        if len(fresh.diagnostics.get('footer_candidates',[]))>1:
            raise NavigationFailed('正文存在多个不同的页尾候选，尚未确认目标；未猜测点击')
        if fresh.next_token:
            if not self._activate_accessible(fresh.next_token,'正文页尾下一节'):
                return True
        elif view.next_button:
            # 刷新期间原坐标可能已滚动；用最新截图重新定位，不复用 seek 返回的框。
            current_frame=self._grab()
            current_view=self._scan(current_frame,track_time=False)
            current_line=self._visible_footer_line(current_frame,current_view)
            if not current_line or (current_view.exam.detected and not current_view.exam.result) or current_view.quiz.detected:
                raise NavigationFailed('页尾按钮已变化，未复用旧坐标')
            self._click_line(current_line,'正文页尾下一节')
        else:
            raise NavigationFailed('页尾控件未确认，未执行导航')
        self._log('已操作正文页尾，等待确认章节身份；不重复点击')
        for _ in range(15):
            self._sleep(.8)
            check=self._browser_reader.read()
            if check.complete and check.page_key and not self._same_chapter(check.page_key, fresh.page_key):
                self.sections_finished += 1
                self._chapter_quiz_done = False
                self._reset_video_tracking()
                self._emit('stats',sections=self.sections_finished,quizzes=self.quizzes_solved)
                self._log('已确认页尾导航进入新章节，重新盘点正文','success')
                return True
            if (check.complete and check.page_key and check.page_key != fresh.page_key
                    and (fresh.page_key == origin_key or check.page_key != origin_key)):
                # 页尾顺序入口先推进到同章下一张卡片（例如知识→测验）时，页面身份只变
                # @card 后缀；这是真实页面变化，不能当作未导航而停止。重新盘点再由下一张
                # 卡片离开本章，不计入新章节完成数，也不重复点击。
                self._pending_writeback_at = None
                self._reset_video_tracking()
                self._log('已确认页尾进入同章下一卡片，重新盘点正文（未计新章节）')
                return True
        raise NavigationFailed('已操作页尾，但未确认章节改变；停止重复点击')

    def _refresh_geometry(self, force: bool = False) -> bool:
        now = time.time()
        if not force and now - getattr(self, "_last_geom_check", 0) < 4:
            return False
        self._last_geom_check = now
        info = get_window_info(self.window.hwnd)
        if not info:
            self._stop_reason = "目标窗口已关闭或最小化，自动化停止。"
            raise NavigationFailed(self._stop_reason)
        dpi = window_dpi(self.window.hwnd)
        dpi_changed = dpi != getattr(self, '_window_dpi', dpi)
        self._window_dpi = dpi
        if dpi_changed or (info.width, info.height) != (self.window.width, self.window.height) or (
            info.left,
            info.top,
        ) != (self.window.left, self.window.top):
            self._log(
                f"窗口位置/尺寸变化：{self.window.width}×{self.window.height} → {info.width}×{info.height}，重新定位",
                "warning",
            )
            self.window = info
            if self.capture:
                self.capture.window = info
            self.time_box = None
            self.time_reading = None
            self.duration = 0.0
            return True
        return False

    def _handle_scan_interrupts(self, view: PageView, frame: Frame) -> bool:
        self._note_page_videos(view)
        if self._handle_unfinished_confirm(view):
            return True
        if view.exam.detected:
            if view.exam.result and self._chapter_quiz_done:
                self._advance("章节测验已完成")
                return True
            self._handle_exam(view, frame)
            if view.exam.result and self._chapter_quiz_done:
                self._advance("章节测验已完成")
            return True
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            return True
        if self._click_video_tab(view, frame):
            return True
        if self._click_empty_next(view):
            return True
        if view.quiz_entry:
            self._log("检测到测验入口，点击进入")
            self._click_line(view.quiz_entry, "开始答题")
            self._sleep(2.5)
            self._force_full = True
            return True
        return False

    def _handle_no_time(self, frame: Frame, view: PageView) -> None:
        if self._handle_unfinished_confirm(view):
            return
        if view.exam.detected:
            self._handle_exam(view, frame)
            return
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            return
        if self._click_video_tab(view, frame):
            return
        if self._click_empty_next(view):
            return
        if view.quiz_entry:
            self._click_line(view.quiz_entry, "开始答题")
            self._sleep(2.5)
            return
        if view.resume_button:
            self._click_line(view.resume_button, "继续学习")
            self._sleep(2.0)
            return
        if view.start_button:
            self._click_line(view.start_button, "开始播放")
            self._sleep(2.0)
            return
        if self._retry_video_error(view):
            return
        if self._maybe_enter_chapter_quiz(view, frame):
            return
        if self._looks_like_intro_page(view) and self._click_intro_next(view):
            return
        if view.task_completed is True and not view.quiz.detected and not view.exam.detected:
            self._log(
                "任务点已完成、页面没有播放时间；先大幅滚动目录查漏，再进入下一节",
                "warning",
            )
            if self._audit_outline_large(frame, view):
                return
            if self._advance("任务点已完成，页面无视频"):
                return
        if self._video_needs_play(view):
            if self._try_start_pending_video():
                return
        # 连续多次没时间，先唤出控制栏复检，再停止；不要因为页脚有“下一节”就跳章
        now = time.time()
        if not hasattr(self, "_no_time_since") or self._no_time_since is None:
            self._no_time_since = now
            self._log("没有识别到播放时间，移动鼠标唤出控制栏后复检…", "warning")
            self._wake_controls()
            self._sleep(0.25)
            new_frame = self._grab()
            new_view = self._scan(new_frame)
            if new_view.time:
                self._adopt_time(new_view.time)
                self.last_progress_wall = time.time()
                self.last_current = new_view.time.current
                return
            if new_view.quiz.detected:
                self._handle_quiz(new_view, new_frame)
                return
            if self._video_needs_play(new_view) and not self._looks_static():
                self._mark_unknown_playing("无时间但画面在变化")
                return
            return
        if now - self._no_time_since > 25:
            if self._video_needs_play(view) and not self._looks_static():
                self._mark_unknown_playing("长时间无时间但画面在变化")
                self._no_time_since = None
                return
            if self._should_audit_outline(view):
                if self._audit_outline_large(frame, view):
                    return
            if view.task_completed is True:
                if self._advance("任务点已完成，页面无视频"):
                    return
            self._stop_reason = "未检测到视频播放器，可能本节没有视频。请手动切换后重新启动。"
            raise NavigationFailed(self._stop_reason)
        if self._video_needs_play(view) and not self._looks_static():
            self._mark_unknown_playing("无时间但画面在变化")
            return
        self._sleep(2.0)
        self._force_full = True

    def _is_near_end(self, reading: TimeReading) -> bool:
        if reading.duration <= 0:
            return False
        margin = max(0.5, float(self.settings.completion_margin))
        return reading.current >= reading.duration - margin

    def _reset_video_tracking(self, reading: TimeReading | None = None) -> None:
        """切换播放器时清除旧视频的进度、结束确认和恢复冷却。"""
        self.time_box = None
        self.time_reading = None
        self.duration = 0.0
        self.last_current = None
        self._same_time_value = None
        self._same_time_since = 0.0
        self.last_time_read_at = 0.0
        self.end_streak = 0
        self.completion_handled = False
        self.fast_fail = 0
        self.resume_attempts = 0
        self.last_stall_attempt = 0.0
        self._last_icon_resume = 0.0
        self.last_logged_bucket = -1
        self.video_playing_unknown_time = False
        self._no_time_since = None
        self.last_progress_wall = time.time()
        self._force_full = True
        self._page_scan_complete = False
        if reading:
            self._adopt_time(reading)

    def _time_status_text(self) -> str:
        if not self.time_reading:
            return ""
        return f"{self.time_reading.current_text()} / {self.time_reading.duration_text()}（{self.time_reading.percent:.0%}）"

    def _adopt_time(self, reading: TimeReading) -> None:
        self.last_time_read_at = time.time()
        old_duration = self.duration
        if abs(reading.duration - old_duration) > max(5.0, old_duration * 0.08):
            self._log(f"视频时长：{reading.duration_text()}", "info")
        self.duration = reading.duration
        self.time_reading = reading
        self.time_box = reading.line
        self._no_time_since = None
        if self.last_current is None:
            self.last_current = reading.current
            self.last_progress_wall = time.time()
            self._same_time_value = reading.current
            self._same_time_since = time.time()
        elif reading.current > self.last_current + 0.5:
            self.last_progress_wall = time.time()
            self.last_current = reading.current
            self._same_time_value = reading.current
            self._same_time_since = time.time()

    def _on_reading(self, reading: TimeReading) -> None:
        now = time.time()
        self.last_time_read_at = now
        if self.last_current is None:
            self.last_current = reading.current
            self.last_progress_wall = now
            self._same_time_value = reading.current
            self._same_time_since = now
        else:
            delta = reading.current - self.last_current
            if delta > 45:
                # 明显的 OCR 误读，忽略这一帧
                self.fast_fail += 1
                return
            if delta < -5:
                # 同一页面内时间不应明显倒退，按 OCR 误读处理
                self.fast_fail += 1
                return
            if delta > 0.2:
                self.last_current = reading.current
                self.last_progress_wall = now
                self.resume_attempts = 0
                if (
                    self._same_time_value is None
                    or abs(reading.current - self._same_time_value) > 0.2
                ):
                    self._same_time_value = reading.current
                    self._same_time_since = now
        self.time_reading = reading
        self.duration = reading.duration
        bucket = int(reading.percent * 10)
        if bucket != self.last_logged_bucket and bucket >= 0:
            if self.last_logged_bucket < 0 or bucket > self.last_logged_bucket:
                self.last_logged_bucket = bucket
                self._log(f"播放进度 {reading.percent:.0%}（{self._time_status_text()}）")
        if now - self.last_status > 1.0:
            self.last_status = now
            if self._is_near_end(reading):
                self._status("completed", f"视频接近结束 {self._time_status_text()}")
            elif now - self.last_progress_wall >= self.settings.stall_seconds:
                self._status("paused", f"视频暂停或卡住 {self._time_status_text()}")
            else:
                self._status("playing", f"播放中 {self._time_status_text()}")
            self._emit_preview_now()

    def _emit_preview_now(self) -> None:
        # 主循环每轮会截一张图；这里不额外截图，避免开销
        pass

    def _read_time_fast(self, frame: Frame) -> TimeReading | None:
        if not self.ocr or not self.time_box or not self.duration:
            return None
        h, w = frame.image.shape[:2]
        pad = max(8, int(self.time_box.height * 0.55))
        x0 = max(0, self.time_box.x0 - pad)
        y0 = max(0, self.time_box.y0 - pad)
        x1 = min(w, self.time_box.x1 + pad)
        y1 = min(h, self.time_box.y1 + pad)
        if x1 - x0 < 20 or y1 - y0 < 10:
            return None
        crop = frame.image[y0:y1, x0:x1]
        text = self.ocr.line(crop)
        parsed = parse_time_text(text)
        if not parsed:
            return None
        current, duration = parsed
        if current > self.duration + 3:
            return None
        if self.last_current is not None and current < self.last_current - 5:
            return None
        # 用首次扫描到的时长作为基准，避免最后一位 OCR 抖动
        if abs(duration - self.duration) > max(5.0, self.duration * 0.08):
            duration = self.duration
        line = OcrLine(
            text=text,
            score=1.0,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        )
        return TimeReading(current, duration, line, text)

    # ------------------------------------------------------------------ 扫描 / 暂停
    def _exam_context_signature(self, snapshot: CourseSnapshot, frame: Frame) -> tuple | None:
        if (not snapshot.complete or not snapshot.page_key or snapshot.page_kind != 'quiz'
                or snapshot.videos or snapshot.popup_quiz or snapshot.quiz_completed is True
                or not snapshot.quiz_question_controls):
            return None
        def geometry(value):
            if value is None:
                return None
            if (not isinstance(value, (tuple, list)) or len(value) != 4
                    or any(not isinstance(n, (int, float)) or not math.isfinite(n) for n in value)):
                raise ValueError('invalid native geometry')
            return tuple(value)
        groups = []
        try:
            for group in snapshot.quiz_question_controls:
                key, bounds = group.get('key'), geometry(group.get('bounds'))
                if not key or not bounds:
                    return None
                choices = tuple(sorted((str(c.get('letter')), c.get('selected'),
                    geometry(c.get('bounds')), geometry(c.get('control_bounds')),
                    c.get('offscreen'), c.get('enabled')) for c in group.get('choices', [])))
                groups.append((str(key), str(group.get('number')), str(group.get('kind')), bounds,
                    tuple(geometry(group.get(k)) for k in
                          ('stem_bounds', 'type_bounds', 'option_bounds', 'review_bounds')), choices))
            submit_bounds = geometry(snapshot.quiz_submit_bounds)
        except (TypeError, ValueError):
            return None
        if len({group[0] for group in groups}) != len(groups):
            return None
        return (snapshot.page_key, self._focus_generation, getattr(self, '_window_dpi', None),
                frame.left, frame.top, frame.width, frame.height, snapshot.quiz_completed,
                submit_bounds, snapshot.quiz_submit_offscreen, snapshot.quiz_submit_enabled,
                tuple(sorted(groups)))

    def _can_resume_model_question(self, progress: ExamProgress, view: PageView) -> bool:
        if (not progress.model_resume_identity or not progress.model_resume_context
                or progress.model_resume_context != self._exam_scan_context
                or progress.submission_pending or progress.failure_pending
                or view.exam.confirm or view.exam.retry_dialog or view.exam.alert or view.exam.passed):
            return False
        for q in view.exam.questions:
            if q.complete and question_identity(q) == progress.model_resume_identity and q.number.isdigit():
                return all(str(n) in progress.answered for n in range(1, int(q.number)))
        return False

    def _restore_native_exam_context(self, frame: Frame, view: PageView,
                                     expected: CourseSnapshot | None = None) -> PageView:
        """整页已确认测验时，视口不必同时显示题量、标签或提交文字。"""
        self._exam_scan_context = None
        if self._browser_reader is None:
            return view
        snapshot = self._browser_reader.read()
        if (not isinstance(snapshot, CourseSnapshot) or not snapshot.complete or not snapshot.page_key
                or snapshot.page_kind != 'quiz' or snapshot.videos):
            return view
        origin = expected.page_key if expected is not None else self._course_controller.page_key
        if origin and snapshot.page_key.split('@')[0] != origin.split('@')[0]:
            raise NavigationFailed('恢复测验识别时章节已变化，未接受旧题面或按钮')
        if snapshot.page_key != self._multiline_exam_text_scope:
            self._multiline_exam_text_scope = snapshot.page_key
            self._multiline_exam_text_cache.clear()
        self._exam_scan_context = self._exam_context_signature(snapshot, frame)
        restored = not view.exam.detected
        view.exam.detected = True
        view.quiz.detected = False
        diagnostics = snapshot.diagnostics if isinstance(snapshot.diagnostics, dict) else {}
        if diagnostics.get('exam_compound_detected') is True:
            view.exam.compound = True
            view.exam.structure_complete = diagnostics.get('exam_structure_complete') is True
            keys = diagnostics.get('exam_expected_question_keys', ())
            view.exam.expected_question_keys = tuple(keys) if isinstance(keys, (list, tuple)) else ()
            view.exam.parent_total = diagnostics.get('exam_top_level_total')
        if view.exam.confirm or view.exam.retry_dialog:
            view.exam.submit = None
            return view
        if snapshot.quiz_question_controls:
            recovered = apply_native_exam_controls(frame.image, view, snapshot.quiz_question_controls,
                                       frame.left, frame.top, self.ocr.line if self.ocr else None,
                                       short_label_reader=getattr(self.ocr, 'short_label', None),
                                       short_option_reader=getattr(self.ocr, 'short_option', None),
                                       multiline_text_cache=self._multiline_exam_text_cache)
            recovery_key = (snapshot.page_key.split('@')[0],tuple(recovered))
            if recovered and recovery_key != getattr(self,'_last_exam_cv_recovery',None):
                self._last_exam_cv_recovery = recovery_key
                self._log('原生选项子树缺失，已在题干边界后按实际圆钮补读：第 '+','.join(recovered)+' 题')
            progress = self._exam_progress
            if view.exam.review and progress:
                for q in view.exam.questions:
                    template = progress.text_templates.get(q.native_key)
                    if (q.kind in {'填空题', '简答题'} and not q.complete and template
                            and q.kind == template.kind and q.number == template.number
                            and q.native_stem and q.native_stem == template.native_stem and not q.text_fields):
                        # 批改页可能移除编辑框；只恢复本run已核验的空位结构，
                        # 答案仍须读本题实际“我的答案”，旧token绝不用于输入。
                        q.text_fields = [dict(index=field['index'],label=field.get('label',''))
                            for field in template.text_fields]
                        q.text_identity = template.text_identity
                        q.text = template.text
                        q.complete = True
            view.exam.feedback = read_exam_feedback(frame.image, view.lines, view.exam.questions, view.width)
        bounds = snapshot.quiz_submit_bounds
        if (not view.exam.confirm and not view.exam.retry_dialog and snapshot.quiz_submit_token and bounds
                and snapshot.quiz_submit_offscreen is not True and snapshot.quiz_submit_enabled is not False):
            x0,y0,x1,y1 = [int(value) for value in bounds]
            if (x1>x0 and y1>y0 and frame.left<=x0<x1<=frame.left+frame.width
                    and frame.top<=y0<y1<=frame.top+frame.height):
                missing = view.exam.submit is None
                view.exam.submit = OcrLine('提交', 1.0, x0-frame.left, y0-frame.top,
                                          x1-frame.left, y1-frame.top)
                signature = (snapshot.page_key.split('@')[0], restored, missing)
                if (restored or missing) and signature != getattr(self, '_last_exam_context_log', None):
                    self._last_exam_context_log = signature
                    self._log('整页原生测验上下文已恢复；提交入口由当前正文按钮确认，不依赖全屏 OCR 漏字')
        elif restored:
            self._log('整页确认当前为测验，回到顶部恢复题量与题面，不按视频弹题处理')
        return view

    def _scan(self, frame: Frame, *, track_time: bool = True) -> PageView:
        scope = self.ocr.line_cache_scope() if isinstance(self.ocr, TextOCR) else nullcontext()
        with scope:
            return self._scan_frame(frame, track_time=track_time)

    def _scan_frame(self, frame: Frame, *, track_time: bool = True) -> PageView:
        if not self.ocr:
            raise RuntimeError("OCR 未初始化")
        started = time.perf_counter()
        try:
            lines = self.ocr.full(frame.image)
        except OcrError as exc:
            raise RuntimeError(str(exc)) from exc
        raw_diag = getattr(self.ocr, 'last_diagnostics', {})
        diag = dict(raw_diag) if isinstance(raw_diag, dict) else {}
        ocr_done = time.perf_counter()
        view = analyze_page(
            frame.image, lines, self.current_key, line_reader=self.ocr.line,
            preferred_time=self.time_box if track_time else None,
            popup_reader=self.ocr.full,
        )
        analyzed = time.perf_counter()
        if self.exam_active:
            view = self._restore_native_exam_context(frame, view)
        native_done = time.perf_counter()
        self.logger.info('性能扫描 total=%.3fs ocr=%.3fs vision=%.3fs native=%.3fs tiles=%s',
            native_done-started, ocr_done-started, analyzed-ocr_done, native_done-analyzed, diag.get('tiles','?'))
        self.view = view
        collector = getattr(self, "_collector", None)
        if collector is not None:
            try:
                collector.record_scan(
                    frame,
                    view,
                    lines=lines,
                    diagnostics=raw_diag,
                    timings={
                        "total": native_done - started,
                        "ocr": ocr_done - started,
                        "vision": analyzed - ocr_done,
                        "native": native_done - analyzed,
                    },
                    extra={"track_time": bool(track_time)},
                )
            except Exception:
                pass
        if diag:
            profile = (diag.get('width'), diag.get('height'), diag.get('tiles'))
            if profile != getattr(self, '_ocr_profile', None):
                self._ocr_profile = profile
                self._log(f"OCR 适配：原图 {profile[0]}×{profile[1]}，原像素分块 {profile[2]}；增强补读 {diag.get('enhanced_tiles', 0)} 块")
        self.last_full_scan = time.time()
        if view.sections:
            self.sections = view.sections
            if view.current_idx is not None:
                self.current_idx = view.current_idx
                self.current_key = view.sections[view.current_idx].key
        if view.time and track_time:
            self._adopt_time(view.time)
        if view.quiz.detected:
            self._log(
                f"检测到题目：{view.quiz.kind}，{len(view.quiz.options)} 个选项",
                "warning",
            )
        self._emit_preview(frame, force=True)
        return view

    def _handle_stall(self, frame: Frame) -> None:
        self.last_stall_attempt = time.time()
        before = self.time_reading.current if self.time_reading else None
        if self.time_reading and self._is_near_end(self.time_reading):
            # 结尾处播放按钮会变成“重播”，此时点播放会把视频重头播放，必须先切下一节。
            self._log("画面停在结尾附近，优先尝试进入下一节，避免误点重播", "warning")
            self.completion_handled = True
            if self._try_next_video_on_page(frame):
                return
            if not self._advance("结尾处画面停滞"):
                raise NavigationFailed(self._stop_reason)
            return
        self._log("播放时间长时间未变化，检查是否暂停/出现弹窗…", "warning")
        self._status("paused", "检测到暂停或弹窗")
        view = self._scan(frame)
        if self._retry_video_error(view):
            return
        if view.quiz.detected:
            self._handle_quiz(view, frame)
            return
        if view.quiz_entry:
            self._click_line(view.quiz_entry, "开始答题")
            self._sleep(2.0)
            return
        if view.time and before is not None and view.time.current > before + 0.8:
            self._log("画面已自行恢复播放")
            self.last_progress_wall = time.time()
            return
        # 整页 OCR 需要数秒，期间视频可能已经恢复；点击前用最新画面复核一次
        if before is not None:
            fresh = self._read_time_fast(self._grab_with_controls())
            if fresh and fresh.current > before + 0.8:
                self._log("复核发现视频已在播放，不执行恢复点击")
                self._on_reading(fresh)
                self.last_progress_wall = time.time()
                return
        if view.resume_button:
            self._click_line(view.resume_button, f"继续学习（{view.resume_button.text}）")
            self._sleep(2.0)
            self.last_progress_wall = time.time()
            return
        if not self.settings.auto_resume:
            self._status("paused", "视频暂停；自动恢复已关闭")
            return
        if self.resume_attempts >= self.settings.max_resume_attempts:
            self._status("paused", "多次尝试恢复播放失败")
            self._log("多次尝试恢复播放失败，等待人工处理", "warning")
            self._sleep(5.0)
            return

        # 时间 OCR 可能只是丢失，画面其实在动。必须静态才允许点播放。
        if not self._looks_static():
            self._log(
                "视频画面仍在变化，判定为播放中；不点击播放，避免误暂停",
                "warning",
            )
            self.last_progress_wall = time.time()
            self.resume_attempts = 0
            return

        if time.time() - self.last_time_read_at > 2.5:
            self._log(
                "播放时间已丢失，无法确认是否暂停；先不点击，等待时间恢复",
                "warning",
            )
            self.last_progress_wall = time.time()
            self.resume_attempts = 0
            return
        self._log(
            "时间已停滞，交由统一恢复逻辑确认左下角播放按钮",
            "warning",
        )
        self.last_progress_wall = time.time()

    @staticmethod
    def _has_center_triangle(patch: np.ndarray) -> bool:
        """播放圆钮中心必须有一个明显的三角形，排除舰船照片里的圆形误检。"""
        h, w = patch.shape[:2]
        if h < 16 or w < 16:
            return False
        total = float(h * w)
        for invert, threshold in ((False, 185), (False, 150), (True, 110), (True, 150)):
            mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            _, thresh = cv2.threshold(patch, threshold, 255, mode)
            contours, _ = cv2.findContours(
                thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < total * 0.035 or area > total * 0.55:
                    continue
                perimeter = cv2.arcLength(contour, True)
                if perimeter <= 0:
                    continue
                approx = cv2.approxPolyDP(contour, 0.05 * perimeter, True)
                if len(approx) != 3:
                    continue
                m = cv2.moments(contour)
                if m["m00"] <= 0:
                    continue
                cx = m["m10"] / m["m00"]
                cy = m["m01"] / m["m00"]
                if abs(cx - w / 2) <= w * 0.22 and abs(cy - h / 2) <= h * 0.22:
                    return True
        return False

    def _find_center_play_button(
        self, frame: Frame, bounds: tuple[int, int, int, int] | None = None
    ) -> tuple[int, int, bool]:
        """OpenCV 找黑色视频区域中央的播放圆钮，找不到再用视频区域估算中心。"""
        img = frame.image
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 左侧内容区域，排除右侧目录
        sx0, sx1 = int(w * 0.04), int(w * 0.70)
        sy0, sy1 = int(h * 0.14), int(h * 0.90)
        video_rect: tuple[int, int, int, int] | None = None
        if bounds is None and self.view and self.view.active_video:
            bounds = self.view.active_video.bounds
        if bounds is not None:
            sx0, sy0, sx1, sy1 = bounds
            video_rect = (sx0, sy0, sx1 - sx0, sy1 - sy0)
        crop_mask = (gray[sy0:sy1, sx0:sx1] < 40).astype(np.uint8) * 255
        contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours and video_rect is None:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > (w * h) * 0.08:
                vx, vy, vw, vh = cv2.boundingRect(largest)
                if vw > w * 0.35 and vh > h * 0.25:
                    video_rect = (sx0 + vx, sy0 + vy, vw, vh)
        if video_rect is None:
            video_rect = (
                int(w * 0.06),
                int(h * 0.20),
                int(w * 0.62),
                int(h * 0.68),
            )
        vx, vy, vw, vh = video_rect
        goal_x = vx + vw / 2
        goal_y = vy + vh / 2
        best: tuple[float, int, int] | None = None
        roi = gray[max(0, vy):min(h, vy + vh), max(0, vx):min(w, vx + vw)]
        if roi.size:
            circles = cv2.HoughCircles(
                roi,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(60, min(roi.shape[:2]) // 4),
                param1=80,
                param2=30,
                minRadius=18,
                maxRadius=max(24, min(100, min(roi.shape[:2]) // 5)),
            )
            if circles is not None:
                for cx, cy, radius in circles[0]:
                    ax, ay = vx + float(cx), vy + float(cy)
                    if not (vx + radius * 0.5 < ax < vx + vw - radius * 0.5):
                        continue
                    if not (vy + radius * 0.5 < ay < vy + vh - radius * 0.5):
                        continue
                    r = int(radius)
                    patch = gray[
                        max(0, int(ay) - r) : min(h, int(ay) + r),
                        max(0, int(ax) - r) : min(w, int(ax) + r),
                    ]
                    if patch.size == 0 or float(patch.mean()) < 55:
                        continue
                    if not self._has_center_triangle(patch):
                        continue
                    dist = ((ax - goal_x) ** 2 + (ay - goal_y) ** 2) ** 0.5
                    if best is None or dist < best[0]:
                        best = (dist, int(ax), int(ay))
        if best is not None and best[0] <= min(vw, vh) * 0.25:
            return self.window.left + best[1], self.window.top + best[2], True
        return self.window.left + int(goal_x), self.window.top + int(goal_y), False

    def _click_bottom_play_control(self) -> None:
        """点播放器左下角的播放/暂停按钮（时间文字左侧固定位置）。"""
        if not self.time_box:
            self._click_video_center()
            return
        self._wake_controls()
        self._sleep(0.05)
        offset = max(45, int(self.time_box.height * 3.2))
        x = self.window.left + max(12, self.time_box.x0 - offset)
        y = self.window.top + self.time_box.cy
        self._click_screen(x, y, "左下角播放按钮")

    def _maybe_resume_paused(self, frame: Frame) -> bool:
        """唯一的自动恢复入口：8 秒同一时间 + 确认播放三角 + 15 秒冷却。"""
        if not self.settings.auto_resume or not self.time_box or not self.time_reading:
            return False
        now = time.time()
        if now - self.last_time_read_at > 2.0:
            return False
        if self._is_near_end(self.time_reading):
            return False
        since = self._same_time_since or self.last_progress_wall
        if now - since < 8.0:
            return False
        if now - self._last_icon_resume < 15.0:
            return False
        if self.resume_attempts >= 2:
            return False
        # 这个播放器的左下角始终画播放三角形（播放中也不变），
        # 不能再拿它当暂停依据；只认“同一时间 8 秒”+“画面静止”。
        if not self._looks_static():
            return False
        old_current = self.time_reading.current
        self.resume_attempts += 1
        self._last_icon_resume = now
        self._log(
            f"时间停在 {self.time_reading.current_text()} 已 8 秒，确认播放按钮后恢复",
            "warning",
        )
        self._status("paused", "确认暂停，恢复播放")
        self._click_bottom_play_control()
        self._sleep(3.0)
        check = self._grab()
        reading = self._read_time_fast(check)
        if reading and reading.current > old_current + 0.2:
            self._on_reading(reading)
            self._log("已恢复播放", "success")
            self.resume_attempts = 0
        else:
            self._log("恢复后 3 秒仍未确认进度，等待 15 秒后再试", "warning")
        return True

    def _click_video_center(self) -> None:
        try:
            frame = self._grab()
            x, y, detected = self._find_center_play_button(frame)
        except Exception:
            x = self.window.left + int(self.window.width * 0.37)
            y = self.window.top + int(self.window.height * 0.55)
            detected = False
        desc = "视频中央播放按钮（OpenCV定位）" if detected else "视频区域中央"
        self._click_screen(x, y, desc)

    def _ensure_playing(self) -> None:
        if not self.time_reading:
            return
        start = self.time_reading.current
        if self.duration and start >= self.duration - self.settings.completion_margin:
            return
        self._sleep(2.5)
        frame = self._grab_with_controls()
        reading = self._read_time_fast(frame)
        if reading is None:
            # 播放器控制栏可能自动隐藏，或时间框已失效；整页确认一次，避免误点。
            view = self._scan(frame)
            if view.quiz.detected:
                self._handle_quiz(view, frame)
                return
            reading = view.time
        if reading and reading.current > start + 0.5:
            self._on_reading(reading)
            return
        if reading is None:
            self._log("暂时无法确认视频状态，先不点击播放，交由卡顿检测处理", "warning")
            self.last_progress_wall = time.time()
            return
        # 再观察 1.2 秒，排除 OCR 抖动/短暂缓冲
        self._sleep(1.2)
        frame = self._grab_with_controls()
        reading = self._read_time_fast(frame)
        if reading and reading.current > start + 0.4:
            self._on_reading(reading)
            return

        # 关键：时间识别失败≠视频暂停。先看视频画面是否还在变化，
        # 避免把正在播放的视频误点暂停。
        if not self._looks_static():
            self._log("两帧仍在变化，判定视频正在播放，取消暂停判断", "warning")
            self.last_progress_wall = time.time()
            return

        self._log(
            "启动时时间停滞，等待统一恢复逻辑确认播放按钮",
            "warning",
        )
        self.last_progress_wall = time.time()
        return

    def _scroll_content_top(self, amount: int = 24) -> None:
        """把页面正文（不是右侧目录）滚回顶部。"""
        if not is_foreground(self.window.hwnd):
            return
        x = self.window.left + int(self.window.width * 0.42)
        y = self.window.top + int(self.window.height * 0.55)
        try:
            self._scroll_screen(x, y, amount)
            self._sleep(0.6)
        except Exception:
            pass

    def _wake_controls(self) -> None:
        """在视频区域内做几次明显的鼠标移动，让自动隐藏的控制栏出现。"""
        if not is_foreground(self.window.hwnd):
            return
        w, h = self.window.width, self.window.height
        points = [
            (self.window.left + int(w * 0.34), self.window.top + int(h * 0.64)),
            (self.window.left + int(w * 0.56), self.window.top + int(h * 0.80)),
            (self.window.left + int(w * 0.43), self.window.top + int(h * 0.72)),
        ]
        if self.view and self.view.active_video:
            x0, y0, x1, y1 = self.view.active_video.bounds
            points = [
                (self.window.left + int(x0 + (x1 - x0) * ratio),
                 self.window.top + max(y0, y1 - 40))
                for ratio in (0.35, 0.65, 0.5)
            ]
        try:
            import ctypes

            for x, y in points:
                ctypes.windll.user32.SetCursorPos(int(x), int(y))
                time.sleep(0.12)
        except Exception:
            pass

    def _grab_with_controls(self) -> Frame:
        self._keep_controls_awake(force=True)
        self._sleep(0.25)
        return self._grab()

    def _keep_controls_awake(self, force: bool = False) -> None:
        """在视频区域内左右移动鼠标，防止播放器控制栏（含时间）自动隐藏。"""
        now = time.time()
        if not force and now - getattr(self, "_last_jiggle", 0) < 1.8:
            return
        self._last_jiggle = now
        if not is_foreground(self.window.hwnd):
            return
        self._jiggle_toggle = 1 - getattr(self, "_jiggle_toggle", 0)
        w, h = self.window.width, self.window.height
        x1 = self.window.left + int(w * (0.38 if self._jiggle_toggle else 0.52))
        x2 = self.window.left + int(w * (0.52 if self._jiggle_toggle else 0.38))
        y = self.window.top + int(h * 0.76)
        if self.time_box:
            # 控制栏属于当前播放器，不能用全窗口固定的 76% 高度。
            x1 = self.window.left + self.time_box.cx + 50
            x2 = self.window.left + self.time_box.cx + 80
            y = self.window.top + max(0, self.time_box.y0 - 25)
            x1 = min(self.window.right - 2, x1)
            x2 = min(self.window.right - 2, x2)
        try:
            import ctypes

            ctypes.windll.user32.SetCursorPos(int(x1), int(y))
            time.sleep(0.08)
            ctypes.windll.user32.SetCursorPos(int(x2), int(y))
        except Exception:
            pass

    # ------------------------------------------------------------------ 章节测验
    def _scroll_exam(self, up: bool, amount: int = 5, quiet: bool = False) -> None:
        direction = "上" if up else "下"
        if not quiet:
            self._log(f"滚动页面（{direction}）")
        if self.settings.dry_run:
            if not quiet:
                self._log(f"[试运行] 将滚动章节测验（{direction}）", "dry")
            return
        self._require_input_foreground()
        x = self.window.left + int(self.window.width * 0.35)
        y = self.window.top + int(self.window.height * 0.58)
        self._scroll_screen(x, y, amount if up else -amount)

    def _content_diff(self, first: Frame, second: Frame) -> float:
        """比较左侧题目内容两帧差异，用于判断是否已滚到顶部/底部。"""
        try:
            h, w = first.image.shape[:2]
            x1 = int(w * 0.70)
            y0, y1 = int(h * 0.06), int(h * 0.94)
            a = cv2.cvtColor(first.image[y0:y1, :x1], cv2.COLOR_BGR2GRAY)
            b = cv2.cvtColor(second.image[y0:y1, :x1], cv2.COLOR_BGR2GRAY)
            a = cv2.resize(a, (360, 220), interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, (360, 220), interpolation=cv2.INTER_AREA)
            return float(np.mean(cv2.absdiff(a, b)))
        except Exception:
            return 999.0

    def _exam_layout_signature(self, view: PageView) -> tuple:
        items = []
        for q in view.exam.questions:
            items.append(
                (
                    q.number,
                    int(q.start.y0 // 8),
                    len(q.options),
                    bool(q.complete),
                )
            )
        submit_y = int(view.exam.submit.cy // 8) if view.exam.submit else None
        return tuple(items), submit_y

    def _scroll_exam_to_top(self, max_rounds: int = 20) -> Frame:
        """反复向上滚动，直到连续两次画面不再变化，避免测验很长时遗漏上半部分。"""
        previous: Frame | None = None
        stable = 0
        for _ in range(max_rounds):
            self._scroll_exam(up=True, amount=8, quiet=True)
            self._sleep(0.25)
            frame = self._grab()
            if previous is not None:
                diff = self._content_diff(previous, frame)
                if diff < 0.7:
                    stable += 1
                else:
                    stable = 0
                if stable >= 2:
                    self._log("章节测验已滚动到顶部")
                    return frame
            previous = frame
        self._log("多次向上滚动后仍未确认顶部，从当前可见题目开始", "warning")
        return previous if previous is not None else self._grab()

    def _exam_score(self, view: PageView) -> str:
        parts = []
        for line in view.lines:
            text = line.text.strip()
            if "分" in text and len(text) <= 20:
                parts.append(text)
            if len(parts) >= 6:
                break
        return "；".join(parts)

    @staticmethod
    def _should_audit_outline(view: PageView) -> bool:
        rows = [row for row in view.sections if row.level >= 2]
        return bool(rows) and all(row.completed for row in rows)

    def _audit_outline_large(
        self, frame: Frame, view: PageView, wanted: tuple[int, ...] = (1, 2)
    ) -> bool:
        """右侧目录大幅上下滚动，寻找屏幕外漏掉的橙色 1/2 小节。"""
        now = time.time()
        if now - self._last_outline_audit < 8.0:
            return False
        if not self.settings.auto_next or not view.sections:
            return False
        self._last_outline_audit = now
        current_key = None
        if view.current_idx is not None and view.sections:
            current_key = view.sections[view.current_idx].key
        x = self.window.left + int(self.window.width * 0.88)
        y = self.window.top + int(self.window.height * 0.58)
        for direction in (-9, 9):  # 先大幅向下，再大幅向上
            last_sig = None
            stable = 0
            for _ in range(12):
                try:
                    self._scroll_screen(x, y, direction)
                except Exception:
                    break
                self._sleep(0.35)
                frame = self._grab()
                view = self._scan(frame)
                rows = view.sections
                if not rows:
                    break
                candidates = [
                    row
                    for row in rows
                    if row.level >= 2
                    and not row.completed
                    and row.pending_tasks in wanted
                    and row.key != current_key
                ]
                if candidates:
                    row = candidates[0]
                    self._log(
                        f"右侧目录大幅滚动发现漏掉的小节：{row.display}"
                        f"（橙色 {row.pending_tasks}），点击进入",
                        "warning",
                    )
                    self._click_line(row.line, f"目录漏项-{row.display}")
                    self._sleep(1.5)
                    return True
                sig = tuple((r.key, r.pending_tasks, r.completed) for r in rows)
                if sig == last_sig:
                    stable += 1
                else:
                    stable = 0
                    last_sig = sig
                if stable >= 2:
                    break
        return False

    def _find_section_row(self, view: PageView, key: str):
        for row in view.sections:
            if row.key == key:
                return row
        return None

    def _backfill_pending_quizzes(
        self, frame: Frame, view: PageView
    ) -> tuple[Frame, PageView]:
        """优先补做“视频已看、章节测验未做”的小节（右侧目录橙色数字 1）。"""
        if self._backfill_done or not self.settings.auto_quiz:
            return frame, view
        self._backfill_done = True
        targets = [
            row for row in view.sections if row.pending_tasks == 1 and not row.completed
        ]
        if not targets:
            return frame, view
        self._backfill_active = True
        try:
            current_row = None
            if view.current_idx is not None and view.sections:
                current_row = view.sections[view.current_idx]
            resume_key: str | None = None
            if current_row is not None:
                if current_row.pending_tasks == 2 and not current_row.completed:
                    resume_key = current_row.key
                else:
                    start_idx = view.current_idx + 1 if view.current_idx is not None else 0
                    for row in view.sections[start_idx:]:
                        if row.pending_tasks == 2 and not row.completed and row.level >= 2:
                            resume_key = row.key
                            break
            if resume_key is None:
                for row in view.sections:
                    if row.pending_tasks == 2 and not row.completed and row.level >= 2:
                        resume_key = row.key
                        break

            target_keys = [row.key for row in targets]
            resume_display = resume_key or "（未找到，补测后停留）"
            self._log(
                f"优先补做章节测验：发现 {len(targets)} 个待补小节"
                f"（{', '.join(target_keys[:8])}{'…' if len(target_keys) > 8 else ''}）；"
                f"补完后返回 {resume_display}",
                "warning",
            )
            processed = 0
            for key in target_keys:
                self._check_stop()
                initial_target = next((r for r in targets if r.key == key), None)
                if initial_target is None:
                    continue
                self._status("exam", f"优先补测验：{initial_target.display}")
                frame = self._grab()
                view = self._scan(frame)
                row = self._find_section_row(view, key)
                if row is None:
                    self._log(f"目录中暂时看不到 {key}，跳过该小节", "warning")
                    continue
                already_here = (
                    view.current_idx is not None
                    and view.sections
                    and view.sections[view.current_idx].key == key
                    and (view.exam.quiz_tab is not None or view.exam.detected)
                )
                if not already_here:
                    self._log(f"切换到待补小节：{row.display}")
                    self._click_line(row.line, f"补测验-{row.display}")
                    self._sleep(3.2)
                    frame = self._grab()
                    view = self._scan(frame)
                    if not (view.exam.quiz_tab or view.exam.detected):
                        retry = self._find_section_row(view, key)
                        if retry is not None:
                            self._click_line(retry.line, f"重试切换-{retry.display}")
                            self._sleep(2.5)
                            frame = self._grab()
                            view = self._scan(frame)
                if not view.exam.quiz_tab and not view.exam.detected:
                    # 从测验结果页跳到目录小节时，页面可能保留在底部，先回到顶部找“章节测验”
                    self._scroll_exam(up=True, amount=24)
                    self._sleep(1.2)
                    frame = self._grab()
                    view = self._scan(frame)
                try:
                    if view.exam.detected:
                        self._handle_exam(view, frame)
                    elif view.exam.quiz_tab:
                        self._enter_chapter_quiz(view)
                    else:
                        self._log(f"小节 {key} 未找到章节测验入口，跳过", "warning")
                        continue
                    processed += 1
                    self._chapter_quiz_done = True
                    self._emit(
                        "stats", sections=self.sections_finished, quizzes=self.quizzes_solved
                    )
                except NavigationFailed:
                    raise

            # 返回进入补测前的“2”小节，继续看视频
            frame = self._grab()
            view = self._scan(frame)
            if resume_key:
                resume_row = self._find_section_row(view, resume_key)
                if resume_row is not None:
                    self._log(f"补测完成（{processed} 个），返回原小节：{resume_row.display}")
                    self._click_line(resume_row.line, f"返回原小节-{resume_row.display}")
                    self._sleep(3.2)
                    self._scroll_exam(up=True, amount=24)
                    self._sleep(1.2)
                    frame = self._grab()
                    view = self._scan(frame)
                    self._chapter_quiz_done = False
                else:
                    self._log(
                        f"补测完成，但目录中找不到原小节 {resume_key}，请手动切回",
                        "warning",
                    )
            self._status("scanning", f"补测完成（{processed} 个），返回视频")
            self._force_full = True
            return frame, view
        finally:
            self._backfill_active = False

    def _enter_chapter_quiz(self, view: PageView) -> None:
        """从视频页点击顶部“章节测验”，等待题目加载后完成测验。"""
        tab = view.exam.quiz_tab
        if not tab:
            return
        self._log(f"视频已完成，进入章节测验：{tab.text}", "warning")
        self._click_line(tab, "章节测验")
        self._sleep(3.0)
        frame = self._grab()
        view = self._scan(frame)
        if view.quiz_entry:
            self._click_line(view.quiz_entry, "开始答题")
            self._sleep(2.0)
            frame = self._grab()
            view = self._scan(frame)
        if not view.exam.detected:
            # 页面可能加载较慢，再等一次
            self._sleep(2.5)
            frame = self._grab()
            view = self._scan(frame)
        if not view.exam.detected:
            self._save_debug(frame, view, "exam_entry_failed")
            self._stop_reason = "点击章节测验后未识别到题目，请检查页面是否加载或手动完成"
            raise NavigationFailed(self._stop_reason)
        self._handle_exam(view, frame)
        self._chapter_quiz_done = True

    def _restart_exam_after_incomplete(
        self, view: PageView, frame: Frame, depth: int, progress: ExamProgress | None = None
    ) -> bool:
        self._exam_incomplete_rescan = False
        if depth >= 2:
            self._stop_reason = (
                "确认框连续提示还有未做题，重新扫描两次仍未补齐；请人工检查"
            )
            self._log(self._stop_reason, "error")
            raise NavigationFailed(self._stop_reason)
        self._log(
            f"重新扫描章节测验（第 {depth + 1} 次）：从顶部重新识别并补齐未做题",
            "warning",
        )
        raise ExamRoundRestart(view, frame, progress, depth + 1)

    @staticmethod
    def _exam_feedback_signature(view: PageView) -> tuple:
        return tuple(sorted((f.question.number, tuple(f.answer), f.verdict)
                            for f in view.exam.feedback))

    def _confirm_exam_result(self, view: PageView, origin: str = '') -> bool:
        """成功依赖同章节的当前完成证据，不要求已答对的末题再次变化。"""
        if not view.exam.review or view.exam.confirm or view.exam.retry_required:
            return False
        origin = origin or self._course_controller.page_key
        evidence = view.exam.result_evidence if view.exam.passed else ''
        if self._browser_reader is not None:
            snapshot = self._browser_reader.read()
            if not snapshot.complete or not snapshot.page_key:
                return False
            if snapshot.complete and snapshot.page_key:
                if origin and snapshot.page_key.split('@')[0] != origin.split('@')[0]:
                    raise NavigationFailed('确认测验结果时课程章节已变化，未接受旧页面结果')
                if snapshot.quiz_completed is False:
                    return False
                if snapshot.quiz_completed is True:
                    evidence = 'current-chapter-task-completed'
        if not evidence:
            return False
        view.exam.passed = view.exam.result = True
        view.exam.result_evidence = evidence
        self._log(f'已确认当前章节测验通过：{evidence}', 'success')
        return True

    @staticmethod
    def _current_section_completed(view: PageView) -> bool:
        if view.current_idx is None or not 0 <= view.current_idx < len(view.sections):
            return False
        if not str(view.current_evidence or '').startswith('highlight:'):
            return False
        row = view.sections[view.current_idx]
        return row.completed is True and row.pending_tasks in (None, 0)

    def _confirm_review_all_correct(
        self, view: PageView, frame: Frame, progress: ExamProgress | None,
        origin: str = '', *, scanned: bool = False,
    ) -> bool:
        """通过后的只读批改页可能隐藏选项且无任务点标记；须有整页核验证据。"""
        if (progress is None or not view.exam.review or view.exam.confirm
                or view.exam.retry_required or self._browser_reader is None):
            return False
        origin = origin or self._course_controller.page_key
        snapshot = self._browser_reader.read()
        if (not isinstance(snapshot, CourseSnapshot) or not snapshot.complete
                or not snapshot.page_key or snapshot.page_kind != 'quiz'
                or snapshot.videos or snapshot.popup_quiz):
            return False
        if origin and snapshot.page_key.split('@')[0] != origin.split('@')[0]:
            raise NavigationFailed('确认测验结果时课程章节已变化，未接受旧页面结果')
        if snapshot.quiz_completed is False:
            return False
        caller_view = view
        if snapshot.quiz_completed is True:
            evidence = 'current-chapter-task-completed'
        else:
            if not scanned:
                try:
                    frame, view, _ = self._collect_exam_review(progress)
                except NavigationFailed:
                    return False
            if (not view.exam.review or view.exam.confirm or view.exam.retry_required):
                return False
            diagnostics = snapshot.diagnostics if isinstance(snapshot.diagnostics, dict) else {}
            keys = diagnostics.get('exam_expected_question_keys')
            total = diagnostics.get('exam_top_level_total')
            evidence = ''
            if (diagnostics.get('exam_structure_complete') is True
                    and isinstance(keys, (list, tuple)) and keys
                    and all(isinstance(key, str) and key for key in keys)
                    and len(set(keys)) == len(keys)
                    and type(total) is int and total > 0
                    and (view.exam.total is None or view.exam.total == total)
                    and progress.review_all_correct
                    and progress.review_all_correct_numbers
                    and set(keys) == set(progress.review_all_correct_numbers)):
                evidence = 'all-graded-questions-correct'
            elif progress.review_section_completed:
                evidence = 'completed-section-full-review'
            if not evidence:
                return False
        for target in (caller_view, view):
            target.exam.passed = target.exam.result = True
            target.exam.result_evidence = evidence
        self._log(f'已确认当前章节测验通过：{evidence}', 'success')
        return True

    def _exam_result_ready(self, view: PageView) -> bool:
        if not view.exam.result or view.exam.retry_required or view.exam.confirm:
            return False
        if self._browser_reader is not None and view.exam.review:
            return self._confirm_exam_result(view)
        return True

    @staticmethod
    def _exam_needs_retry(view: PageView, progress: ExamProgress) -> bool:
        # 重做期间状态条会一直留在顶部；它不代表又有一轮提交失败。
        return (view.exam.retry_dialog or progress.failure_pending or
                (view.exam.retry_required and not progress.in_retry))

    def _retry_failed_exam(self, view: PageView, frame: Frame, progress: ExamProgress) -> bool:
        """先保留并盘点批改，再开始有上限的下一轮；整卷失败不是逐题判错。"""
        self._chapter_quiz_done = False
        progress.model_resume_identity = ''
        progress.model_resume_context = None
        progress.resume_full_audit = False
        progress.model_wait_count = 0
        progress.failure_pending = True
        if self.verify_exam_only:
            raise NavigationFailed("测验未达到及格线；核验模式保留原选择，不自动重做")
        self._log("测验未达到及格线：先读取逐题批改；多选不排除选项", "warning")
        if view.exam.retry_dialog and view.exam.retry_cancel:
            self._click_line(view.exam.retry_cancel, "关闭未及格提示并保留批改")
            self._sleep(.6)
            frame = self._grab()
            view = self._scan(frame)
        elif view.exam.retry_dialog:
            # 确定可能立即清空批改，不能在读取证据前点击。
            raise NavigationFailed("未及格提示未找到取消按钮，保留批改等待人工处理")
        if view.exam.retry_dialog:
            raise NavigationFailed("未及格提示仍遮挡批改，未开始重做")
        if view.exam.retry_required:
            self._log("未及格为页内状态条，题面可继续识别和改选，无需关闭弹窗")

        frame, view, saw_review = self._collect_exam_review(progress)
        progress.enumeration_plan.clear()
        progress.enumeration_targets.clear()
        if self.settings.exam_enumerate_wrong:
            for review_item in progress.review_items.values():
                image_question = getattr(review_item, 'question', None)
                if (getattr(image_question, 'image_options', False)
                        and getattr(image_question, 'kind', '') == '多选题'):
                    image_identity = question_identity(image_question)
                    if image_identity:
                        progress.force_multi_enumeration.add(image_identity)
            try:
                plan = progress.memory.wrong_answer_plan(progress.review_items.values(),
                    enable_multi=True, multi_after=2, force_multi=progress.force_multi_enumeration)
            except MultiAnswersExhausted as exc:
                if any(getattr(getattr(item, 'question', None), 'image_options', False)
                        for item in progress.review_items.values()):
                    raise NavigationFailed(f'{exc}；未改选或提交') from exc
                self._stop_reason = str(exc)
                self._log(self._stop_reason, 'warning')
                raise StopAutomation() from exc
            except ValueError as exc:
                raise NavigationFailed(str(exc)) from exc
            if plan:
                progress.enumeration_plan = plan.answers
                progress.enumeration_targets = plan.targets
                self._log(f"错题盘点：第 {','.join(plan.targets.values())} 题；本轮各自尝试下一候选，正确题保持；多选只跳过已失败整组", 'warning')
        limit = max(0, min(5, int(self.settings.exam_retry)))
        if not progress.enumeration_targets and progress.retry_attempts >= limit:
            raise NavigationFailed(f"测验未及格，已用完 {progress.retry_attempts}/{limit} 轮重做；保留批改和排除记录")
        if not saw_review:
            raise NavigationFailed("未读到逐题批改，未开始重做；保留当前页面")
        # 页面有显式重做入口时先进入；否则仅允许在现有可提交题面重新选择。
        if view.exam.retry_button:
            self._click_line(view.exam.retry_button, "重新作答章节测验")
            self._sleep(1.2)
        elif not view.exam.submit:
            frame = self._scroll_exam_to_top()
            view = self._scan(frame)
            if not view.exam.retry_button:
                raise NavigationFailed("已记录批改，但未找到重做入口或可提交题面")
            self._click_line(view.exam.retry_button, "重新作答章节测验")
            self._sleep(1.2)
        progress.retry_attempts += 1
        progress.in_retry = True
        progress.failure_pending = False
        progress.answered.clear()
        progress.plans.clear()
        progress.plan_questions.clear()
        progress.selection_failures.clear()
        self._log(f"章节测验第 {progress.retry_attempts} 次重做：正确题固定；单选/判断独立排除，多选正常两轮后独立枚举整组")
        frame = self._grab()
        raise ExamRoundRestart(self._scan(frame), frame, progress)

    def _collect_exam_review(self, progress: ExamProgress, _pass: int = 0) -> tuple[Frame, PageView, bool]:
        if _pass == 0:
            progress.review_items.clear()
            progress.review_feedback.clear()
        progress.review_all_correct = False
        progress.review_all_correct_numbers = ()
        progress.review_section_completed = False
        frame = self._scroll_exam_to_top()
        view = self._scan(frame)
        previous = None
        stable = 0
        observed = set()
        feedback_verdicts: dict[str, set[str]] = {}
        saw_review = False
        saw_result = False
        saw_retry_required = False
        saw_confirm = False
        saw_section_completed = False
        diagnostics = []
        graded = set()
        seen_numbers = set()
        for step in range(90):
            self._check_stop()
            saw_review |= view.exam.review
            saw_result |= view.exam.result
            saw_retry_required |= view.exam.retry_required or view.exam.retry_dialog
            saw_confirm |= view.exam.confirm
            saw_section_completed |= self._current_section_completed(view)
            if view.exam.total and progress.total and view.exam.total != progress.total:
                raise NavigationFailed('同次批改盘点题量发生变化，保留旧记忆等待核验')
            progress.bind_structure(view.exam)
            seen_numbers.update(q.number for q in view.exam.questions)
            diagnostic = dict(step=step, questions=[dict(number=q.number, kind=q.kind, complete=q.complete,
                native_key=q.native_key, identity=question_identity(q),
                text=q.text, options=[(o.letter, o.text) for o in q.options]) for q in view.exam.questions],
                feedback=[dict(number=f.question.number, answer=f.answer, verdict=f.verdict,
                    eligible=self._exam_feedback_eligible(f), evidence=f.evidence) for f in view.exam.feedback])
            diagnostics.append(diagnostic)
            self._save_debug(frame, view, f'exam_review_{progress.retry_attempts}_{step:02}')
            for feedback in view.exam.feedback:
                feedback_verdicts.setdefault(feedback.question.number, set()).add(feedback.verdict)
                signature = (feedback.question.number, question_identity(feedback.question), tuple(feedback.answer), feedback.verdict)
                if signature in observed:
                    continue
                observed.add(signature)
                self._log(f"批改第 {feedback.question.number} 题：提交 {','.join(feedback.answer) or '?'}；"
                    f"{feedback.verdict}；题面{'完整' if question_identity(feedback.question) else '不完整，暂不记忆'}")
                eligible = self._exam_feedback_eligible(feedback)
                if eligible:
                    prior_feedback = progress.review_items.get(feedback.question.number)
                    if prior_feedback and (question_identity(prior_feedback.question) != question_identity(feedback.question)
                        or tuple(prior_feedback.answer) != tuple(feedback.answer) or prior_feedback.verdict != feedback.verdict):
                        # 不把先读到的一侧当成事实；整卷盘点提交记忆之前保留两侧诊断。
                        self._save_exam_review_conflict(progress, prior_feedback, feedback, diagnostics)
                        progress.review_items.pop(feedback.question.number, None)
                        progress.review_feedback.pop(feedback.question.number, None)
                        raise NavigationFailed(f'第 {feedback.question.number} 题同次盘点的批改发生变化，等待稳定后重新核验')
                if eligible:
                    graded.add(feedback.question.number)
                    progress.review_items[feedback.question.number] = feedback
                    progress.review_feedback[feedback.question.number] = (tuple(feedback.answer), feedback.verdict)
            if previous is not None and self._content_diff(previous, frame) < .7:
                stable += 1
            else:
                stable = 0
            if stable >= 2:
                break
            previous = frame
            self._scroll_exam(up=False, amount=3)
            self._sleep(.55)
            frame = self._grab()
            view = self._scan(frame)
        else:
            raise NavigationFailed("未及格批改未完成整页盘点，未开始下一次提交")

        if self.settings.save_debug_frames:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            (LOG_DIR / 'exam_review_latest.json').write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        expected_numbers = progress.expected_numbers(seen_numbers)
        last = len(expected_numbers)
        missing = [number for number in expected_numbers if number not in graded]
        expected = set(expected_numbers)
        all_correct = bool(
            expected_numbers and saw_review and not saw_retry_required
            and set(feedback_verdicts) == expected
            and all('correct' in feedback_verdicts[number]
                and not (feedback_verdicts[number] & {'wrong', 'partial'})
                for number in expected_numbers))
        if all_correct:
            progress.review_all_correct = True
            progress.review_all_correct_numbers = tuple(expected_numbers)
        section_completed = bool(
            expected_numbers and saw_review and saw_section_completed
            and not saw_retry_required and not saw_confirm
            and expected <= seen_numbers
            and set(feedback_verdicts) == expected
            and all(feedback_verdicts[number] & {'correct', 'wrong', 'partial'}
                for number in expected_numbers))
        progress.review_section_completed = section_completed
        if graded - expected:
            raise NavigationFailed('批改题号超出当前题量，保留旧记忆等待核验')
        if section_completed and not all_correct:
            self._log(f"整页批改 {len(feedback_verdicts)}/{last} 题与目录完成标记一致；确认当前测验已通过", 'success')
            return frame, view, saw_review
        if missing or not graded:
            if all_correct:
                self._log(f"整页批改核验 {len(expected_numbers)}/{last} 题均为判对；确认当前测验已通过", 'success')
                return frame, view, saw_review
            if _pass == 0:
                self._log(f"批改未读齐（缺第 {','.join(missing) or '?'} 题），回顶重扫一次；未开始下一轮作答", 'warning')
                return self._collect_exam_review(progress, _pass=1)
            raise NavigationFailed(f"批改仍未读齐（缺第 {','.join(missing) or '?'} 题），保留已读记录；未开始下一轮作答")
        # 完整且无同次冲突后一次提交记忆。任何历史冲突都不得留下前半卷的写入。
        staged_memory = deepcopy(progress.memory)
        try:
            for number in expected_numbers:
                staged_memory.observe(progress.review_items[number])
        except ValueError as exc:
            raise NavigationFailed(str(exc)) from exc
        staged_memory.save(LOG_DIR / "exam_retry_history.json", progress.scope)
        progress.memory = staged_memory
        for feedback in progress.review_items.values():
            if feedback.question.kind in SINGLE_KINDS and feedback.verdict == 'wrong':
                self._log(f"第 {feedback.question.number} 题平台明确判错 {','.join(feedback.answer)}，本题重试排除", "warning")
            elif feedback.question.kind == '多选题' and feedback.verdict in {'wrong', 'partial'}:
                self._log(f"第 {feedback.question.number} 题多选批改为 {feedback.verdict}，不排除任何选项")
        self._log(f"整页批改已核验 {len(graded)}/{last} 题，已保存本轮排除与正确选择")
        return frame, view, saw_review

    def _save_exam_review_conflict(self, progress, prior, current, diagnostics) -> None:
        def record(item):
            q = item.question
            return dict(number=q.number, native_key=q.native_key, identity=question_identity(q),
                kind=q.kind, text=q.text, options=[(o.letter, o.text) for o in q.options],
                answer=list(item.answer), verdict=item.verdict, evidence=item.evidence)
        changed = []
        if question_identity(prior.question) != question_identity(current.question):
            changed.append('题目/选项正文')
        if tuple(prior.answer) != tuple(current.answer):
            changed.append('提交答案')
        if prior.verdict != current.verdict:
            changed.append('批改结论')
        self._log(f"第 {current.question.number} 题盘点冲突字段：{'、'.join(changed)}；未写入本次批改记忆", 'warning')
        if self.settings.save_debug_frames:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            payload = dict(run_log=self.log_file.name if self.log_file else None, scope=progress.scope,
                changed=changed, prior=record(prior), current=record(current), scans=diagnostics)
            (LOG_DIR / 'exam_review_conflict_latest.json').write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    @staticmethod
    def _exam_feedback_eligible(feedback) -> bool:
        if feedback.question.kind in {'填空题', '简答题'}:
            return bool(question_identity(feedback.question) and isinstance(feedback.answer, (list,tuple)) and
                len(feedback.answer) == len(feedback.question.text_fields) and
                all(isinstance(value, str) and value.strip() for value in feedback.answer) and
                feedback.verdict in {'correct', 'wrong', 'partial'})
        return bool(question_identity(feedback.question) and feedback.answer and
            set(feedback.answer).issubset({o.letter for o in feedback.question.options}) and
            (feedback.question.kind not in SINGLE_KINDS or len(feedback.answer) == 1) and
            feedback.verdict in {'correct', 'wrong', 'partial'})

    def _focus_confirmed_text_for_readback(self, q, progress):
        """已明确判对的单空仅聚焦一次；是否已答仍由后续全新读回决定。"""
        if (q.complete or not q.text_review_structure_complete or q.kind != '填空题'
                or not progress.in_retry or progress.submission_pending
                or self.settings.dry_run or self.verify_exam_only or self.inspect_review_only
                or self._browser_reader is None or len(q.text_fields) != 1):
            return None
        candidate = replace(q, complete=True, text_fields=[
            dict(index=field.get('index'), label=field.get('label', '')) for field in q.text_fields])
        identity = question_identity(candidate)
        confirmed = progress.memory.confirmed_text(candidate)
        if (not identity or len(confirmed) != 1
                or identity in self._confirmed_text_focus_attempted):
            return None
        diagnostic = dict(schema=1, phase='confirmed_text_readonly_focus', identity_hash=identity,
            question_key=q.native_key if re.fullmatch(r'question\d+', str(q.native_key)) else 'unknown',
            number=q.number if re.fullmatch(r'\d{1,3}', str(q.number)) else 'unknown',
            focus_attempted=False, keyboard_attempted=False, keyboard_sent=False, status='validating')
        page_key = ''
        def save(status):
            diagnostic['status'] = status
            self._save_text_diagnostic(deepcopy(diagnostic), page_key=page_key,
                question_key=diagnostic['question_key'], number=diagnostic['number'],
                name='text_confirmed_focus_recovery')
        try:
            self._check_stop()
            self._require_input_foreground()
            snapshot = self._browser_reader.read()
            if (not isinstance(snapshot, CourseSnapshot) or snapshot.complete is not True
                    or snapshot.page_kind != 'quiz' or snapshot.videos
                    or not re.fullmatch(r'[A-Za-z0-9_-]+:[A-Za-z0-9_-]+(?:@\d+)?', str(snapshot.page_key))
                    or snapshot.page_key.split('@')[0] != progress.scope):
                save('snapshot_rejected')
                return None
            page_key = snapshot.page_key
            related = [group for group in snapshot.quiz_question_controls if isinstance(group, dict)
                and (group.get('key') == q.native_key or group.get('number') == q.number)]
            group = related[0] if len(related) == 1 else None
            fields = group.get('fields') if group else None
            if (group is None or group.get('key') != q.native_key or group.get('number') != q.number
                    or group.get('kind') != q.kind or group.get('identity') != identity
                    or group.get('fields_structure_complete') is not True
                    or not isinstance(fields, (list, tuple)) or len(fields) != 1
                    or not isinstance(fields[0], dict)):
                save('structure_rejected')
                return None
            field = fields[0]; bounds = field.get('bounds')
            if (type(field.get('index')) is not int or field['index'] != 1
                    or field.get('mode') not in {'ueditor', 'ueditor_visual'}
                    or field.get('offscreen') is not False or field.get('enabled') is False
                    or field.get('read_only') is True or not isinstance(field.get('token'), str)
                    or not field['token'] or not isinstance(bounds, (list, tuple)) or len(bounds) != 4
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in bounds)
                    or not (self.window.left <= bounds[0] < bounds[2] <= self.window.left+self.window.width
                        and self.window.top <= bounds[1] < bounds[3] <= self.window.top+self.window.height)):
                save('editor_rejected')
                return None
            self._check_stop()
            self._require_input_foreground()
            self._confirmed_text_focus_attempted.add(identity)
            diagnostic['focus_attempted'] = True
            probe = self._browser_reader.inspect_exam_text_focus(field['token'], page_key=page_key,
                question_key=q.native_key, question_number=q.number, identity=identity)
            diagnostic['probe'] = deepcopy(probe) if isinstance(probe, dict) else dict(result_type=type(probe).__name__)
            self._check_stop()
            self._require_input_foreground()
            success = (isinstance(probe, dict) and probe.get('success') is True
                and probe.get('inspection_only') is True and not probe.get('error')
                and probe.get('keyboard_attempted') is False and probe.get('keyboard_sent') is False)
            diagnostic['focus_verified'] = success
            save('focus_verified_fresh_read_required' if success else 'focus_unconfirmed')
            if success:
                self._log(f'第 {q.number} 题已判对文本只读聚焦完成；重新读取当前值后才可计入已答')
                return candidate  # inspect 已废弃旧令牌；_answer_exam_text 必须重新 reader.read()。
            return None
        except AccessibilityActionError:
            self._check_stop()
            save('focus_or_snapshot_unconfirmed')
            return None
        except (StopAutomation, ForegroundRecheck):
            save('stopped_or_foreground_changed')
            raise

    def _fresh_exam_text(self, q, progress):
        if self._browser_reader is None:
            raise NavigationFailed('文本题缺少原生控件清单，未输入')
        safe_scope = progress.scope if re.fullmatch(r'[A-Za-z0-9_-]+:[A-Za-z0-9_-]+',str(progress.scope)) else 'unknown'
        diagnostic = dict(schema=1, phase='fresh_text_read', scope=safe_scope,
            question_key=q.native_key if re.fullmatch(r'question\d+',str(q.native_key)) else 'unknown',
            number=q.number if re.fullmatch(r'\d{1,3}',str(q.number)) else 'unknown',
            kind=q.kind if q.kind in {'填空题','简答题'} else 'unknown',
            identity_hash=q.text_identity if re.fullmatch(r'[0-9a-f]{64}',str(q.text_identity)) else 'unknown',
            field_count=len(q.text_fields), attempts=[])
        page_key = ''
        def save(status):
            diagnostic['status'] = status
            self._save_text_diagnostic(deepcopy(diagnostic),page_key=page_key,
                question_key=diagnostic['question_key'],number=diagnostic['number'],name='text_fresh_read_diagnostic')
        def known(value):
            return value if type(value) is bool else None
        last_error = None
        for attempt in range(1,4):
            self._check_stop()
            self._require_input_foreground()
            record = dict(attempt=attempt, groups=[], values_read=0)
            diagnostic['attempts'].append(record)
            try:
                snapshot = self._browser_reader.read()
            except AccessibilityActionError as exc:
                self._check_stop()
                last_error = exc
                record.update(result='snapshot_read_exception',error_type=type(exc).__name__)
            else:
                valid = isinstance(snapshot,CourseSnapshot)
                scope_matches = bool(valid and isinstance(snapshot.page_key,str)
                    and snapshot.page_key.split('@')[0] == progress.scope)
                page_key_valid = bool(valid and re.fullmatch(r'[A-Za-z0-9_-]+:[A-Za-z0-9_-]+(?:@\d+)?',str(snapshot.page_key)))
                same_page = bool(valid and (not page_key or snapshot.page_key == page_key))
                record.update(snapshot_valid=valid, snapshot_complete=known(snapshot.complete) if valid else None,
                    page_kind_matches=bool(valid and snapshot.page_kind=='quiz'),
                    scope_matches=scope_matches, page_key_valid=page_key_valid, same_page=same_page)
                if (not valid or snapshot.complete is not True or snapshot.page_kind!='quiz'
                        or not scope_matches or not page_key_valid or not same_page):
                    record['result'] = 'snapshot_scope_or_completeness_unconfirmed'
                    save('scope_or_snapshot_rejected')
                    raise NavigationFailed('文本题当前章节或完整清单未确认，未输入')
                page_key = snapshot.page_key
                matches = []
                for group in snapshot.quiz_question_controls:
                    if not isinstance(group,dict):
                        continue
                    fields = group.get('fields')
                    group_record = dict(key_matches=group.get('key')==q.native_key,
                        number_matches=group.get('number')==q.number,kind_matches=group.get('kind')==q.kind,
                        identity_matches=group.get('identity')==q.text_identity,
                        fields_structure_complete=known(group.get('fields_structure_complete')),
                        fields_complete=known(group.get('fields_complete')),
                        field_count=len(fields) if isinstance(fields,(list,tuple)) else None,
                        value_known=[known(field.get('value_known')) if isinstance(field,dict) else None
                            for field in fields] if isinstance(fields,(list,tuple)) else [])
                    record['groups'].append(group_record)
                    if all(group_record[key] for key in ('key_matches','number_matches','kind_matches','identity_matches')):
                        matches.append(group)
                record['matched_count'] = len(matches)
                group = matches[0] if len(matches)==1 else None
                fields = group.get('fields') if group else None
                if (group is None or group.get('fields_structure_complete') is not True
                        or not isinstance(fields,(list,tuple)) or not fields or len(fields)!=len(q.text_fields)
                        or any(not isinstance(field,dict) for field in fields)):
                    record['result'] = 'question_structure_or_identity_changed'
                    save('structure_rejected')
                    raise NavigationFailed('文本题题干或空位结构身份发生变化，未输入')
                kwargs = dict(page_key=snapshot.page_key,question_key=q.native_key,
                    question_number=q.number,identity=q.text_identity)
                if group.get('fields_complete') is not True or any(field.get('value_known') is not True for field in fields):
                    record['result'] = 'current_values_unknown'
                else:
                    try:
                        values = []
                        for field in fields:
                            value = self._browser_reader.read_exam_text(field['token'],**kwargs)
                            if not isinstance(value,str):
                                raise AccessibilityActionError('文本控件当前值读取未确认')
                            values.append(value)
                            record['values_read'] += 1
                    except AccessibilityActionError as exc:
                        self._check_stop()
                        last_error = exc
                        record.update(result='current_value_read_exception',error_type=type(exc).__name__)
                    else:
                        record['result'] = 'current_values_confirmed'
                        if attempt > 1:
                            save('recovered')
                        return group,kwargs,tuple(values)
            save('retrying' if attempt < 3 else 'values_unconfirmed')
            if attempt < 3:
                self._sleep(.15)
        raise NavigationFailed('文本题当前值读取未确认，已只读重查3次，未输入或提交') from last_error

    def _answer_exam_text(self, q, progress) -> bool:
        identity = question_identity(q)
        if not identity:
            return False
        try:
            group, kwargs, current = self._fresh_exam_text(q, progress)
            pending = progress.text_pending.setdefault(identity, {})
            recovered_input = bool(pending)
            for index, expected in list(pending.items()):
                if current[index-1] != expected:
                    raise NavigationFailed(f'第 {q.number} 题第 {index} 空上次输入结果未确认，未重复输入或提交')
                pending.pop(index)
            confirmed = tuple(progress.memory.confirmed_text(q))
            rejected = progress.memory.failed_text_groups(q)
            needs_retry = progress.in_retry and q.key not in progress.answered and not confirmed
            target = confirmed or progress.text_plans.get(identity)
            if not confirmed and target and any(tuple(values) == tuple(target) for values, _ in rejected):
                progress.text_plans.pop(identity, None)
                target = None
            if (not target and all(value.strip() for value in current) and not needs_retry
                    and not any(tuple(values) == current for values, _ in rejected)):
                target = current
            if not target:
                if self.verify_exam_only:
                    return False
                if self.settings.dry_run:
                    self._stop_reason = '试运行不填写文本题'
                    raise StopAutomation()
                self._log(f'章节测验第 {q.number} 题【{q.kind}】：{q.text[:300]}；实际空数 {len(current)}')
                feedback = '；'.join(f'{values!r}: {verdict}' for values, verdict in rejected)
                missing_indices = [index for index, value in enumerate(current) if not value.strip()]
                solve_indices = list(range(len(current))) if needs_retry or not missing_indices else missing_indices
                prompt = q.text
                if len(solve_indices) != len(current):
                    prompt += '\n仅补全以下原始空号：'+','.join(str(index+1) for index in solve_indices)
                    prompt += '\n已有内容保持：'+repr({index+1:value for index,value in enumerate(current) if index not in solve_indices})
                answer = self.llm.solve_text(prompt, len(solve_indices), kind=q.kind,
                    feedback=feedback, rejected_answers=[values for values, _ in rejected]
                    if len(solve_indices) == len(current) else [], retry_scope=identity)
                generated = tuple(answer.values)
                if (len(generated) != len(solve_indices) or any(not isinstance(value, str) or not value.strip()
                        or len(value) > 20000 for value in generated)):
                    raise LLMError('文本答案与实际空数不一致，未输入')
                target_list = list(current)
                for index, value in zip(solve_indices, generated):
                    target_list[index] = value
                target = tuple(target_list)
                progress.text_plans[identity] = target
            if any(tuple(values) == tuple(target) for values, _ in rejected):
                raise LLMStalledError('文本模型仍返回本题已实际未通过答案，未填写或提交')
            if self.verify_exam_only and current != tuple(target):
                return False
            changed = recovered_input
            baseline = current
            for index, value in enumerate(target, 1):
                self._require_input_foreground()
                group, kwargs, current = self._fresh_exam_text(q, progress)
                if current[index-1] == value:
                    continue
                if self.settings.dry_run:
                    self._stop_reason = '试运行不填写文本题'
                    raise StopAutomation()
                if current[index-1] != baseline[index-1]:
                    raise NavigationFailed('模型等待期间文本框内容已变化，保留当前值，未覆盖')
                field = group['fields'][index-1]
                pending[index] = value
                try:
                    observed = self._browser_reader.set_exam_text(field['token'], value,
                        expected_value=current[index-1], **kwargs)
                except AccessibilityActionError:
                    if getattr(self._browser_reader,'last_action_attempted',None) is False:
                        pending.pop(index, None)
                    raise
                if observed != value:
                    raise NavigationFailed('文本填写后读回不一致，未计为已答')
                self._save_text_diagnostic(getattr(self._browser_reader,'last_text_diagnostic',None),
                    page_key=kwargs['page_key'],question_key=q.native_key,number=q.number,
                    name='text_input_success')
                pending.pop(index)
                changed = True
                self._log(f'第 {q.number} 题第 {index} 空原生填写并读回一致')
            _, _, observed = self._fresh_exam_text(q, progress)
            if observed != tuple(target):
                raise NavigationFailed('文本题最终逐空核验未通过，未计为已答')
            new = q.key not in progress.answered
            progress.answered[q.key] = set(observed)
            progress.text_templates[q.native_key] = deepcopy(q)
            if changed and q.key not in progress.counted:
                self.quizzes_solved += 1
                self._emit('stats', sections=self.sections_finished, quizzes=self.quizzes_solved)
            progress.counted.add(q.key)
            self._log(f'第 {q.number} 题文本答案已逐空核验，计入已答（{len(observed)} 空）')
            return changed or new
        except AccessibilityActionError as exc:
            self._check_stop()
            self._save_text_diagnostic(getattr(self._browser_reader,'last_text_diagnostic',None),
                page_key=kwargs.get('page_key','') if 'kwargs' in locals() else '',
                question_key=q.native_key,number=q.number)
            raise NavigationFailed(f'文本控件输入/读回未确认：{exc}；未提交') from exc
        except LLMStalledError as exc:
            self._stop_reason = str(exc)
            raise StopAutomation() from exc
        except LLMError as exc:
            raise ExamModelResponseWait(f'文本题模型答案未确认：{exc}；未输入或提交') from exc

    def _handle_exam(
        self, view: PageView, frame: Frame, _rescan_depth: int = 0,
        _progress: ExamProgress | None = None,
    ) -> bool:
        while True:
            try:
                return self._handle_exam_round(view, frame, _rescan_depth, _progress)
            except ExamRoundRestart as restart:
                view, frame = restart.view, restart.frame
                _progress, _rescan_depth = restart.progress, restart.depth

    def _handle_exam_round(
        self, view: PageView, frame: Frame, _rescan_depth: int = 0,
        _progress: ExamProgress | None = None,
    ) -> bool:
        if self.exam_active:
            return True
        if self._confirm_exam_result(view):
            self._chapter_quiz_done = True
            self._status('exam', '章节测验已通过，准备后续待办' if not self.verify_exam_only else '章节测验已通过')
            return True
        if not self.settings.auto_quiz and not self.verify_exam_only:
            self._log("检测到章节测验，但自动答题已关闭；为避免跳过测验，自动化停止", "warning")
            self._stop_reason = "章节测验需要人工完成（自动答题已关闭）"
            raise StopAutomation()
        self.exam_active = True
        scope = self._course_controller.page_key.split('@')[0]
        cached = self._exam_progress
        progress = _progress or (cached if cached and cached.scope == scope else ExamProgress())
        self._exam_progress = progress
        if not progress.initialized:
            progress.scope = self._course_controller.page_key.split('@')[0]
            if not self.verify_exam_only:
                progress.memory.load(LOG_DIR / "exam_retry_history.json", progress.scope)
            progress.initialized = True
        # 已打开的确认框属于正在进行的提交事务，包括新进程从该弹窗恢复。
        # 后续只允许确认一次和读取结果，不能落回普通作答/正文提交路径。
        if view.exam.confirm:
            progress.submission_pending = True
        try:
            if progress.submission_pending:
                # 上次提交结果未知时只能查结果，不能再进入改选或交卷流程。
                if view.exam.confirm:
                    if progress.confirmation_sent and not self._exam_confirmation_incomplete(view):
                        raise NavigationFailed('已确认上次提交，等待确认框消失，未重复确认或提交')
                    self._exam_incomplete_rescan = False
                    view = self._confirm_exam(view, progress=progress)
                    frame = self._grab()
                    if self._exam_incomplete_rescan:
                        return self._restart_exam_after_incomplete(view, frame, _rescan_depth, progress)
                if self._exam_result_ready(view) or self._confirm_exam_result(view):
                    progress.submission_pending = False
                    self._chapter_quiz_done = True
                    return True
                if view.exam.retry_dialog:
                    progress.submission_pending = False
                elif view.exam.review and not view.exam.confirm:
                    frame, view, _ = self._collect_exam_review(progress)
                    if self._confirm_review_all_correct(view, frame, progress, scanned=True):
                        progress.submission_pending = False
                        self._chapter_quiz_done = True
                        self._status("exam", "章节测验已完成" if self.verify_exam_only else "章节测验已完成，准备下一节")
                        return True
                    current = tuple((n, *value) for n, value in progress.review_feedback.items())
                    before = {str(n): (tuple(answer), verdict) for n, answer, verdict in progress.submission_baseline}
                    fresh = any(str(n) not in before or before[str(n)] != (tuple(answer), verdict)
                        for n, answer, verdict in current)
                    if not fresh:
                        raise NavigationFailed('上次提交仍无新的批改或完成证据，继续等待结果，未重复提交')
                    progress.submission_pending = False
                    if not view.exam.retry_required:
                        frame = self._scroll_exam_to_top()
                        view = self._scan(frame)
                else:
                    raise NavigationFailed('上次提交结果尚未确认，继续等待平台反馈，未重复提交')
            if self._exam_needs_retry(view, progress):
                return self._retry_failed_exam(view, frame, progress)
            if (view.exam.review and not view.exam.confirm and not view.exam.retry_required
                    and self._browser_reader is not None
                    and (progress.in_retry or not view.exam.result)
                    and self._confirm_review_all_correct(view, frame, progress)):
                # 通过后的批改页可能没有“已完成/得分”横幅（例如整页只有我的答案、
                # 目录完成勾和逐题判对）。必须在处理题目/旧枚举计划前确认完成，
                # 否则重做后的通过页会被当成待作答页面并触发旧身份不匹配。
                progress.submission_pending = False
                self._chapter_quiz_done = True
                self._status("exam", "章节测验已完成" if self.verify_exam_only else "章节测验已完成，准备下一节")
                return True
            if view.exam.result and view.exam.review and not progress.in_retry and self._browser_reader is not None:
                frame = self._scroll_exam_to_top()
                view = self._scan(frame)
                if self._exam_needs_retry(view, progress):
                    return self._retry_failed_exam(view, frame, progress)
                if not self._confirm_exam_result(view):
                    if not self._confirm_review_all_correct(view, frame, progress):
                        raise NavigationFailed('结果页已出现，但尚未确认当前测验通过状态；未重复作答或提交')
            if self._exam_result_ready(view) and not progress.in_retry:
                score = self._exam_score(view)
                if not self._chapter_quiz_done:
                    self._log(f"章节测验已提交完成{('：' + score) if score else ''}", "success")
                self._chapter_quiz_done = True
                self._status("exam", "章节测验已完成" if self.verify_exam_only else "章节测验已完成，准备下一节")
                return True
            self._status("exam", "准备章节测验…")
            resume_current = False
            if progress.model_resume_identity:
                view = self._restore_native_exam_context(frame, view)
                resume_current = self._can_resume_model_question(progress, view)
                if not resume_current:
                    progress.model_resume_identity = ''
                    progress.model_resume_context = None
            self._save_debug(frame, view, "exam_start")
            self._exam_incomplete_rescan = False
            if view.exam.confirm:
                progress.submission_pending = True
                raise ExamRoundRestart(view, frame, progress)

            # 回到测验顶部，拿到题量/标题，并确保从第 1 题开始顺序作答。
            # 不能只固定上滚 24 格：很长的测验可能滚不到顶，会漏掉上半部分题目。
            if resume_current:
                progress.resume_full_audit = True
                self._log('测验提速：当前题断点恢复，提交前仍将整卷复核')
            else:
                frame = self._scroll_exam_to_top()
                view = self._scan(frame)
            total = progress.bind_structure(view.exam)
            answered = progress.answered
            self._log(
                f"章节测验开始：识别到题量 {total if total is not None else '未知'}"
            )
            previous_sig: tuple | None = None
            previous_frame: Frame | None = None
            stable_scrolls = 0

            for step in range(90):
                self._check_stop()
                if self._exam_needs_retry(view, progress):
                    return self._retry_failed_exam(view, frame, progress)
                if view.exam.confirm:
                    progress.submission_pending = True
                    raise ExamRoundRestart(view, frame, progress)
                if view.exam.result and not progress.in_retry:
                    if self._exam_result_ready(view):
                        score = self._exam_score(view)
                        if not self._chapter_quiz_done:
                            self._log(f"章节测验提交成功{('：' + score) if score else ''}", "success")
                        self._chapter_quiz_done = True
                        self._status("exam", "章节测验已完成")
                        return True
                    if (view.exam.review and self._browser_reader is not None
                            and not view.exam.confirm and not view.exam.retry_required):
                        if self._confirm_review_all_correct(view, frame, progress):
                            score = self._exam_score(view)
                            if not self._chapter_quiz_done:
                                self._log(f"章节测验提交成功{('：' + score) if score else ''}", "success")
                            self._chapter_quiz_done = True
                            self._status("exam", "章节测验已完成")
                            return True
                        raise NavigationFailed('结果页已出现，但尚未确认当前测验通过状态；未重复作答或提交')
                if view.exam.alert:
                    self._log(f"提交提示：{view.exam.alert}", "warning")
                    ok = find_button(view.lines, ["确定", "确认"], exact=True)
                    if ok:
                        self._click_line(ok, "关闭提交提示")
                        self._sleep(1.2)
                        frame = self._grab()
                        view = self._scan(frame)
                    continue
                notice_text = " ".join(
                    l.text
                    for l in view.lines
                    if any(k in l.text for k in ("提交成功", "操作成功", "已提交"))
                )
                if notice_text:
                    ok = find_button(view.lines, ["确定", "关闭", "知道了"], exact=True)
                    if ok:
                        self._log(f"提交提示：{notice_text[:100]}，点击关闭")
                        self._click_line(ok, "关闭提交成功提示")
                        self._sleep(1.5)
                        frame = self._grab()
                        view = self._scan(frame)
                        continue
                total = progress.bind_structure(view.exam)
                visible = view.exam.questions
                solved_here = 0
                selection_retry = False
                for q in visible:
                    if progress.compound and q.number not in progress.expected_keys:
                        raise NavigationFailed('题目不属于已核验的案例叶子清单，未改选或提交')
                    progress.seen.add(q.key)
                    if q.kind in ('填空题', '简答题'):
                        text_question = q if q.complete else self._focus_confirmed_text_for_readback(q, progress)
                        if text_question is not None:
                            solved_here += int(self._answer_exam_text(text_question, progress))
                        continue
                    question = ChoiceQuestion.from_exam(q)
                    if question is None:
                        if (getattr(q, 'image_options', False)
                                or (q.kind in ('单选题', '多选题', '判断题')
                                    and len(q.options) >= 2
                                    and all(not compact_text(option.text) for option in q.options))):
                            if not q.complete:
                                # 图片题可能只是还在屏幕外；先走正常滚动补全，
                                # 不把暂时未完整显示当成无法作答的终局。
                                continue
                            reason = (
                                f"章节测验第 {q.number} 题图片选项未形成可作答结构，"
                                "无法继续尝试或枚举；未改选或提交"
                            )
                            self._stop_reason = reason
                            self._log(reason, 'warning')
                            self._status("exam", "测验图片题结构异常，交给自动排障")
                            self._save_debug(frame, view, f"exam_unsupported_options_{q.number}")
                            raise NavigationFailed(reason)
                        continue
                    options = {option.letter: option.text for option in q.options}
                    existing = {opt.letter for opt in q.options if opt.selected}
                    identity = question_identity(q)
                    planned_texts = progress.enumeration_plan.get(identity)
                    planned_letters = [o.letter for o in q.options if text_identity(o.text) in (planned_texts or ())]
                    fixed_plan = planned_texts is not None and len(planned_letters) == len(planned_texts)
                    prior_item = progress.review_items.get(q.number)
                    prior_identity = question_identity(prior_item.question) if prior_item else ''
                    if (prior_identity in progress.enumeration_plan and identity != prior_identity):
                        raise NavigationFailed(f'第 {q.number} 题与已盘点枚举题身份不匹配，未采用旧组合')
                    if progress.enumeration_plan and q.kind in SINGLE_KINDS and not fixed_plan:
                        raise NavigationFailed(f'第 {q.number} 题与已盘点题目不匹配，等待重新核验，未改选')
                    excluded = progress.memory.excluded(q) if not self.verify_exam_only else set()
                    allowed = set(options) - excluded
                    confirmed = progress.memory.confirmed(q) if not self.verify_exam_only else []
                    history = progress.memory.failed_multi_groups(q) if not self.verify_exam_only else []
                    if (q.kind == '多选题' and prior_item and prior_item.verdict in {'wrong', 'partial'}
                            and not self.verify_exam_only and identity and prior_identity == identity):
                        previous_options = {option.letter: text_identity(option.text)
                                            for option in prior_item.question.options}
                        previous_answer = {previous_options.get(letter) for letter in prior_item.answer}
                        remapped = [option.letter for option in q.options if text_identity(option.text) in previous_answer]
                        if (remapped and len(remapped) == len(prior_item.answer)
                                and not any(set(group) == set(remapped) for group, _ in history)):
                            history.append((remapped, prior_item.verdict))
                    rejected = {frozenset(group) for group, _ in history}
                    # 长时间等待后当前选择可能变化；旧 answered 不能覆盖本题已判对答案。
                    needs_retry = ((bool(confirmed) and existing != set(confirmed)) or
                                   (progress.in_retry and q.key not in answered and not confirmed))
                    if (question.accepts(existing, allowed, rejected)
                            and (existing == set(confirmed or planned_letters) if fixed_plan else not needs_retry)):
                        if answered.get(q.key) != existing:
                            self._log(f"第 {q.number} 题已有选择 {','.join(sorted(existing))}，保留并核验，不重复作答")
                        answered[q.key] = existing
                        progress.plans[q.key] = sorted(existing)
                        progress.plan_questions[q.key] = question
                        progress.counted.add(q.key)
                        continue
                    answered.pop(q.key, None)
                    if self.verify_exam_only:
                        continue
                    self._status(
                        "exam",
                        f"章节测验：第 {q.number} 题（已答 {len(answered)}/{total or '?'}）",
                    )
                    self._log(
                        f"章节测验第 {q.number} 题【{q.kind}】：{q.text[:160]}"
                    )
                    self._log("选项：" + " | ".join(f"{k}.{v[:45]}" for k, v in options.items()))
                    answer = None
                    try:
                        if not allowed:
                            if q.image_options:
                                raise NavigationFailed(
                                    f"第 {q.number} 题图片选项已被全部判错，无法继续枚举；未改选或提交"
                                )
                            raise LLMError("平台判错记录覆盖了本题全部选项，需检查批改识别")
                        try:
                            decision = choose_before_model(
                                question, allowed=allowed, rejected=rejected,
                                planned=planned_letters if fixed_plan else None, confirmed=confirmed,
                                cached=progress.plans.get(q.key, ()) if progress.plan_questions.get(q.key) == question else (),
                                bank=self._local_answer_bank(),
                            )
                        except ValueError as exc:
                            raise NavigationFailed(f"第 {q.number} 题{exc}，未改选或提交") from exc
                        if decision and decision.source == "retry_plan":
                            mode = ('多选独立枚举下一未失败整组' if q.kind == '多选题' else '独立尝试下一候选')
                            self._log(f"第 {q.number} 题{mode if identity in progress.enumeration_targets else '保留正确答案'}：{','.join(decision.letters)}")
                        if decision is None:
                            if q.image_options:
                                if excluded:
                                    self._log(f"第 {q.number} 题排除已判错选项：{','.join(sorted(excluded))}")
                                attempt_key = identity or q.key
                                if attempt_key not in progress.image_vlm_attempted:
                                    progress.image_vlm_attempted.add(attempt_key)
                                    try:
                                        answer = self._solve_image_exam_question(q, frame, allowed)
                                        if not question.accepts(answer.letters, allowed, rejected):
                                            raise LLMError("本地视觉模型答案不符合当前题型或选项约束")
                                        decision = ChoiceDecision(tuple(answer.letters), "image_vlm")
                                    except Exception as exc:
                                        self._log(
                                            f"第 {q.number} 题本地视觉模型未采用：{exc}；改为图片选项枚举",
                                            "warning",
                                        )
                                        answer = None
                                        decision = None
                                if decision is None:
                                    fallback_letters = self._image_exam_fallback_letters(
                                        q, question, progress, allowed, rejected
                                    )
                                    answer = LLMAnswer(
                                        list(fallback_letters), "", 0.0,
                                        "本地视觉模型未给出可用答案，按未失败候选枚举", "", 0.0,
                                    )
                                    decision = ChoiceDecision(
                                        tuple(fallback_letters), "image_enumeration"
                                    )
                                    self._log(
                                        f"第 {q.number} 题图片选项枚举尝试 {','.join(fallback_letters)}",
                                        "warning",
                                    )
                            else:
                                if excluded:
                                    self._log(f"第 {q.number} 题排除已判错选项：{','.join(sorted(excluded))}")
                                    answer = self.llm.solve(q.text, options, kind=q.kind, excluded_letters=excluded,
                                        feedback="只排除平台逐题明确判错的单选/判断选项；没有显示正确答案。")
                                else:
                                    if history:
                                        summary = '；'.join(f'{",".join(answer)}：{"部分正确" if verdict=="partial" else "错误"}'
                                            for answer,verdict in history)
                                        feedback = (f'平台对本题历次整组答案的批改为：{summary}。'
                                            '这只表示整组未答全对，不能据此排除任何单个选项。'
                                            '请重新判断全部选项，结合该反馈修正答案；不要原样重复已未通过的整组答案。')
                                        self._log(f'第 {q.number} 题匹配本题历次 {len(history)} 组未通过反馈，交原模型复核；不排除单个选项')
                                        answer = self.llm.solve(q.text,options,kind=q.kind,feedback=feedback,
                                            rejected_answers=[answer for answer,_ in history],
                                            retry_scope=f'{self._course_controller.page_key.split("@")[0]}:{identity}')
                                    else:
                                        answer = self.llm.solve(q.text, options, kind=q.kind)
                                decision = ChoiceDecision(tuple(answer.letters), "model")
                        letters = list(decision.letters)
                        if letters and not question.accepts(letters, allowed, rejected):
                            raise LLMError("答案与题型或平台批改约束冲突，未点击")
                    except LLMStalledError as exc:
                        if self.settings.exam_enumerate_wrong and q.kind == '多选题' and identity:
                            # 两轮有效模型复核仍重复旧组，切换策略；不伪造一轮平台批改。
                            try:
                                if (not progress.expected_numbers() or set(progress.review_items) !=
                                        set(progress.expected_numbers())):
                                    raise ValueError('整卷批改不完整，不能切换多选枚举')
                                plan = progress.memory.wrong_answer_plan(progress.review_items.values(),
                                    enable_multi=True, force_multi=progress.force_multi_enumeration | {identity})
                                if not plan or identity not in plan.targets:
                                    raise ValueError('当前题未匹配完整失败批改，不能切换多选枚举')
                            except ValueError as problem:
                                self._stop_reason = str(problem)
                                self._log(self._stop_reason, 'warning')
                                raise StopAutomation() from problem
                            progress.force_multi_enumeration.add(identity)
                            progress.enumeration_plan = plan.answers
                            progress.enumeration_targets = plan.targets
                            progress.answered.clear()
                            progress.plans.pop(q.key, None)
                            progress.plan_questions.pop(q.key, None)
                            progress.model_resume_identity = ''
                            progress.model_resume_context = None
                            progress.resume_full_audit = False
                            self._log(f'第 {q.number} 题正常模型复核两轮未修正，切换独立多选整组枚举；回顶核验全卷，未新增平台重做', 'warning')
                            raise ExamRoundRestart(view, frame, progress) from exc
                        self._stop_reason = f'第 {q.number} 题模型无法修正：{exc}；自动作答已停止，未提交'
                        self._log(self._stop_reason, 'warning')
                        self._save_debug(frame, view, f'exam_model_stalled_{q.number}')
                        raise StopAutomation() from exc
                    except LLMError as exc:
                        self._log(f"LLM 答题失败：{exc}", "error")
                        self._save_debug(frame, view, f"exam_llm_error_{q.number}")
                        self._stop_reason = f"章节测验 LLM 答题失败：{exc}"
                        if progress.model_resume_identity != identity:
                            progress.model_wait_count = 0
                        progress.model_wait_count += 1
                        progress.model_resume_identity = identity
                        progress.model_resume_context = self._exam_scan_context
                        raise ExamModelResponseWait(self._stop_reason) from exc
                    if not letters:
                        self._log(f"答案不在选项 {list(options)} 中", "error")
                        self._stop_reason = "章节测验 LLM 答案与选项不匹配"
                        raise NavigationFailed(self._stop_reason)
                    progress.plans[q.key] = list(letters)
                    progress.plan_questions[q.key] = question
                    if identity == progress.model_resume_identity:
                        progress.model_resume_identity = ''
                        progress.model_resume_context = None
                        progress.model_wait_count = 0
                    fresh = self._grab()
                    still_bound = self._same_exam_choice_view(q, frame, fresh)
                    if not still_bound or not self._select_exam_options(q, letters):
                        failures = progress.selection_failures.get(q.key, 0) + 1
                        progress.selection_failures[q.key] = failures
                        cause = "未确认选中" if still_bound else "执行前题面变化"
                        self._log(f"第 {q.number} 题{cause}，重新读取（{failures}/3），不计作已答", "warning")
                        if failures >= 3:
                            self._save_debug(fresh, view, f"exam_selection_unconfirmed_{q.number}")
                            raise NavigationFailed(f"第 {q.number} 题连续三次{cause}，未提交")
                        frame = self._grab() if still_bound else fresh
                        view = self._scan(frame)
                        selection_retry = True
                        break
                    answered[q.key] = set(letters)
                    if q.key not in progress.counted:
                        self.quizzes_solved += 1
                        progress.counted.add(q.key)
                        self._emit("stats", sections=self.sections_finished, quizzes=self.quizzes_solved)
                    solved_here += 1
                    sources = {"confirmed": "平台判对记录", "retry_plan": "错题重做计划",
                               "current_run": "本次同题计划", "single_remaining": "批改后唯一剩余选项",
                               "local_bank": "本地题库精确匹配", "model": "已配置的模型",
                               "image_vlm": "本地视觉模型", "image_enumeration": "图片选项枚举"}
                    source = sources[decision.source]
                    model_reason = getattr(answer, "reason", "")
                    explanation = model_reason or source
                    reason = f"；{model_reason}" if model_reason else ""
                    self._log(
                        f"第 {q.number} 题选择 {','.join(letters)}（{source}，{getattr(answer, 'latency', 0):.1f}s）{reason}",
                        "success",
                    )
                    self._emit(
                        "quiz_answer",
                        question=f"{q.number}【{q.kind}】{q.text}"[:500],
                        options=options,
                        answer=letters,
                        reason=explanation,
                        confidence=getattr(answer, "confidence", None),
                    )
                    self._sleep(0.08)

                if selection_retry:
                    previous_sig = previous_frame = None
                    stable_scrolls = 0
                    continue
                if solved_here:
                    progress.incomplete_bottom_adjustments.clear()
                    # 选项选中会改变画面；重新取一帧作为“滚动前基准”，
                    # 避免把选中状态误判成页面仍在滚动。
                    frame = self._grab()

                # 判断是否真正到达页面底部：题目布局不再变化，且左侧内容两帧基本相同。
                # 不能因为“提交”按钮固定在底部可见就提前提交，否则长测验会漏题。
                sig = self._exam_layout_signature(view)
                page_diff = (
                    self._content_diff(previous_frame, frame)
                    if previous_frame is not None
                    else 999.0
                )
                if (
                    previous_sig is not None
                    and sig == previous_sig
                    and page_diff < 1.5
                    and solved_here == 0
                ):
                    stable_scrolls += 1
                    self._log(
                        f"页面滚动后内容未变化（{stable_scrolls}/2，差异 {page_diff:.2f}），接近底部"
                    )
                else:
                    stable_scrolls = 0

                incomplete_visible = [
                    q
                    for q in visible
                    if q.key not in answered
                    and (not q.complete or (q.kind not in ("填空题", "简答题") and len(q.options) < 2))
                ]
                if stable_scrolls >= 2 and not view.exam.submit:
                    self._save_debug(frame, view, 'exam_submit_missing')
                    if _rescan_depth < 1:
                        self._log('测验正文连续两次不变但提交入口未确认；保留选择，回顶补扫一次', 'warning')
                        return self._restart_exam_after_incomplete(view, frame, _rescan_depth, progress)
                    raise NavigationFailed('测验底部提交入口仍未确认，回顶补扫后停止空滚；已保留已有选择')
                if incomplete_visible and stable_scrolls >= 2:
                    incomplete_key = ','.join(sorted(q.number for q in incomplete_visible))
                    adjustments = progress.incomplete_bottom_adjustments.get(incomplete_key,0)
                    if adjustments >= 2:
                        self._save_debug(frame,view,'exam_bottom_incomplete')
                        raise NavigationFailed('同一底部缺题位置已微调两次仍不完整，保留已有选择等待重读；未提交或持续空滚')
                    progress.incomplete_bottom_adjustments[incomplete_key] = adjustments+1
                    self._log(
                        "页面底部仍有题目未完整显示，向上微调后继续识别："
                        + ", ".join(q.number for q in incomplete_visible[:6]),
                        "warning",
                    )
                    self._scroll_exam(up=True, amount=3)
                    self._sleep(1.0)
                    frame = self._grab()
                    view = self._scan(frame)
                    previous_sig = None
                    previous_frame = None
                    stable_scrolls = 0
                    continue

                submit = view.exam.submit
                if submit and stable_scrolls >= 2:
                    if progress.resume_full_audit:
                        # 快速等待期间不回扫已答题；真正交卷前完整复核，不能假定屏幕外选择没变。
                        progress.resume_full_audit = False
                        progress.model_resume_identity = ''
                        progress.model_resume_context = None
                        progress.answered.clear()
                        self._log('测验提速：模型已给出修正，提交前整卷复核已有计划和正确答案')
                        raise ExamRoundRestart(view, frame, progress)
                    missing_numbers = progress.missing()
                    if missing_numbers:
                        self._log(
                            f"自检发现只答了 {len(answered)}/{total} 题，"
                            f"缺第 {', '.join(missing_numbers[:8])} 题",
                            "warning",
                        )
                        if _rescan_depth < 2:
                            self._log(
                                "提交前先从顶部重新扫描，尝试补齐漏题",
                                "warning",
                            )
                            return self._restart_exam_after_incomplete(
                                view, frame, _rescan_depth, progress
                            )
                        raise NavigationFailed(f"章节测验仍缺第 {', '.join(missing_numbers)} 题，未提交；已保留已有选择")
                    else:
                        if not answered:
                            raise NavigationFailed("未确认任何题目的选中状态，未提交")
                        if (progress.in_retry and len(progress.review_feedback) == len(answered)
                            and all(set(letters) == answered.get(number) for number, (letters, _verdict)
                                    in progress.review_feedback.items())):
                            raise NavigationFailed("重做答案与上一轮完全相同，未重复提交；请检查模型或手动作答")
                        self._log(
                            f"已到页面底部，共答 {len(answered)} 题，点击提交"
                        )
                    self._status("exam", "正在提交章节测验…")
                    progress.submission_baseline = tuple((number, *value) for number, value in progress.review_feedback.items())
                    progress.confirmation_sent = False
                    frame, view = self._submit_exam(view, frame,
                        previous_feedback=progress.submission_baseline if progress.in_retry else None,
                        progress=progress)
                    progress.submission_pending = False
                    if self._exam_incomplete_rescan:
                        return self._restart_exam_after_incomplete(
                            view, frame, _rescan_depth, progress
                        )
                    if view.exam.retry_required:
                        return self._retry_failed_exam(view, frame, progress)
                    if self._exam_result_ready(view):
                        score = self._exam_score(view)
                        self._log(f"章节测验提交成功{('：' + score) if score else ''}", "success")
                        self._chapter_quiz_done = True
                        self._status("exam", "章节测验已完成")
                        return True
                    if view.exam.confirm:
                        continue
                    if view.exam.alert:
                        self._log(f"提交提示：{view.exam.alert}", "warning")
                        ok = find_button(view.lines, ["确定", "确认"], exact=True)
                        if ok:
                            self._click_line(ok, "关闭提交提示")
                            self._sleep(1.5)
                            frame = self._grab()
                            view = self._scan(frame)
                        continue

                previous_sig = sig
                previous_frame = frame
                if step >= 89:
                    break
                # 滚动步长不能太大，否则长题目会被整屏跳过；3 格保证有重叠。
                self._scroll_exam(up=False, amount=3)
                self._sleep(0.55)
                frame = self._grab()
                view = self._scan(frame)

            self._save_debug(frame, view, "exam_failed")
            self._stop_reason = "章节测验未能完成：未找到全部题目或提交按钮"
            raise NavigationFailed(self._stop_reason)
        except NavigationFailed as exc:
            if self.settings.exam_enumerate_wrong and not self.verify_exam_only and not self.inspect_review_only:
                if (progress.in_retry and progress.review_items and not progress.submission_pending
                        and not isinstance(exc, ExamModelResponseWait)):
                    progress.failure_pending = True
                model_retry = isinstance(exc, ExamModelResponseWait)
                if not model_retry:
                    progress.model_resume_identity = ''
                    progress.model_resume_context = None
                    if not progress.submission_pending:
                        # 外层恢复会重新进入本函数，局部补扫深度不是跨调用的退出条件。
                        # 只有新增已答/真实批改才算推进；换警告文字、前台重置或滚屏不续命。
                        answered_evidence = set(progress.answered)
                        feedback_evidence = {(n, tuple(sorted(a)), verdict)
                            for n, (a, verdict) in progress.review_feedback.items()}
                        if (answered_evidence - progress.recovery_answered
                                or feedback_evidence - progress.recovery_feedback):
                            progress.recovery_attempts = 0
                        progress.recovery_answered.update(answered_evidence)
                        progress.recovery_feedback.update(feedback_evidence)
                        progress.recovery_attempts += 1
                        self._log(f'测验无进展恢复 {progress.recovery_attempts}/2：{exc}', 'warning')
                        if progress.recovery_attempts >= 2:
                            self._save_debug(frame, view, 'exam_recovery_stalled')
                            self._stop_reason = ('同一测验进度连续两次恢复失败，'
                                f'已停止自动滚动并保留选择；原因：{exc}')
                            raise NavigationFailed(self._stop_reason) from exc
                    else:
                        phase = 'confirmation-sent' if progress.confirmation_sent else 'submission-sent'
                        feedback_evidence = {(n, tuple(sorted(answer)), verdict)
                            for n, (answer, verdict) in progress.review_feedback.items()}
                        if (phase != progress.pending_recovery_phase
                                or feedback_evidence - progress.pending_recovery_feedback):
                            progress.pending_recovery_attempts = 0
                        progress.pending_recovery_phase = phase
                        progress.pending_recovery_feedback.update(feedback_evidence)
                        progress.pending_recovery_attempts += 1
                        self._log(f'提交状态恢复 {progress.pending_recovery_attempts}/3（{phase}）：{exc}', 'warning')
                        if progress.pending_recovery_attempts >= 3:
                            self._save_debug(frame, view, 'exam_pending_recovery_stalled')
                            self._stop_reason = ('上次提交后连续3次仍未确认新状态，已保留 pending 并停止恢复；'
                                f'原因：{exc}；未改选、重复提交或重复确认')
                            raise NavigationFailed(self._stop_reason) from exc
                raise ExamRecoveryWait(str(exc), model_retry=model_retry) from exc
            raise
        finally:
            self.exam_active = False
            if self._chapter_quiz_done:
                self._exam_progress = None
            self.time_box = None
            self.time_reading = None
            self.duration = 0.0
            self.last_current = None
            self.last_progress_wall = time.time()
            self.end_streak = 0
            self.resume_attempts = 0
            self.completion_handled = False
            self._force_full = True
            self._no_time_since = None
            self._emit("stats", sections=self.sections_finished, quizzes=self.quizzes_solved)

    def _local_answer_bank(self) -> LocalAnswerBank | None:
        if not self._answer_bank_loaded:
            self._answer_bank_loaded = True
            location = self.settings.answer_bank_path.strip()
            if location:
                try:
                    self._answer_bank = LocalAnswerBank.load(BASE_DIR / Path(location).expanduser())
                except (OSError, ValueError):
                    self._log("本地题库无法读取或格式无效，继续使用已配置的答题策略", "warning")
        return self._answer_bank

    @staticmethod
    def _same_exam_choice_view(question: ExamQuestion, before: Frame, fresh: Frame) -> bool:
        if (before.left, before.top, before.image.shape) != (fresh.left, fresh.top, fresh.image.shape):
            return False
        lines = [question.start, *(option.line for option in question.options)]
        boxes = [(line.x0, line.y0, line.x1, line.y1) for line in lines]
        for option in question.options:
            x, y = AutomationWorker._exam_option_point(question, option)
            boxes.append((x-6, y-6, x+7, y+7))
        for left, top, right, bottom in boxes:
            if not (0 <= left < right <= fresh.width and 0 <= top < bottom <= fresh.height):
                return False
            region = np.s_[top:bottom, left:right]
            if not np.array_equal(before.image[region], fresh.image[region]):
                return False
        return True

    @staticmethod
    def _image_exam_jpeg(q: ExamQuestion, frame: Frame) -> bytes:
        """从当前帧裁出图片题区域，交给本地视觉模型。"""
        xs = [q.start.x0, q.start.x1]
        ys = [q.start.y0, q.start.y1]
        for option in q.options:
            xs.extend((option.line.x0, option.line.x1))
            ys.extend((option.line.y0, option.line.y1))
            if option.control_center is not None:
                cx, cy = option.control_center
                radius = option.control_radius or 0
                xs.extend((cx - radius, cx + radius))
                ys.extend((cy - radius, cy + radius))
        left = max(0, min(xs) - 16)
        top = max(0, min(ys) - 16)
        # 选项文字与图片可能超出 OCR 行框；给足正文宽度，但不带入右侧栏。
        right = min(frame.width, max(max(xs) + 24, int(frame.width * .72)))
        bottom = min(frame.height, max(ys) + 16)
        if right - left < 24 or bottom - top < 24:
            raise LLMError(f"第 {q.number} 题图片选项区域过小，无法识别")
        crop = frame.image[top:bottom, left:right]
        ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            raise LLMError(f"第 {q.number} 题截图编码失败，图片题改用枚举")
        return encoded.tobytes()

    def _solve_image_exam_question(self, q: ExamQuestion, frame: Frame, allowed: set[str]) -> LLMAnswer:
        image = self._image_exam_jpeg(q, frame)
        return self.llm.solve_image(q.text, sorted(allowed), image, q.kind)

    @staticmethod
    def _image_exam_fallback_letters(
        q: ExamQuestion,
        question: ChoiceQuestion,
        progress: ExamProgress,
        allowed: set[str],
        rejected: set[frozenset[str]],
    ) -> list[str]:
        if question.kind == "多选题":
            try:
                letters = progress.memory.next_multi_answer(q, force=True)
            except MultiAnswersExhausted as exc:
                raise NavigationFailed(f"{exc}；未改选或提交") from exc
            if not letters:
                raise NavigationFailed(f"第 {q.number} 题图片选项没有可用的下一组候选；未改选或提交")
            if not question.accepts(letters, allowed, rejected):
                raise NavigationFailed(f"第 {q.number} 题图片选项的下一组候选与当前题面冲突；未改选或提交")
            return list(letters)
        for letter in sorted(allowed):
            if question.accepts([letter], allowed, rejected):
                return [letter]
        raise NavigationFailed(f"第 {q.number} 题图片选项已无可用未判错候选；未改选或提交")

    def _select_exam_options(self, q: ExamQuestion, letters: list[str]) -> bool:
        desired = set(letters)
        option_map = {o.letter: o for o in q.options}
        for _attempt in range(2):
            if q.kind == "多选题":
                for opt in q.options:
                    if (opt.letter in desired) != opt.selected:
                        self._click_exam_option(q, opt)
                        self._sleep(0.05)
            else:
                for letter in letters:
                    opt = option_map.get(letter)
                    if opt and not opt.selected:
                        self._click_exam_option(q, opt)
                        break
            self._sleep(.2)
            observed = selected_exam_options(self._grab().image, q)
            for opt in q.options:
                opt.selected = opt.letter in observed
            if observed == desired:
                return True
        return False

    @staticmethod
    def _exam_option_point(question: ExamQuestion, option) -> tuple[int, int]:
        if option.control_center is not None:
            return option.control_center
        scale = max(0.8, min(1.4, question.start.height / 28.0))
        return question.start.x0 + int(27 * scale), option.line.cy

    def _click_exam_option(self, q: ExamQuestion, opt) -> None:
        x, y = self._exam_option_point(q, opt)
        self._click_screen(self.window.left + x, self.window.top + y,
                           f"章节测验第 {q.number} 题选项 {opt.letter}")

    @staticmethod
    def _exam_confirmation_incomplete(view: PageView) -> bool:
        dialog_text = " ".join(line.text for line in view.lines)
        return any(
            key in dialog_text
            for key in ("未做完", "未作答", "还有题目", "还有未", "请完成所有题目")
        )

    def _click_exam_submission(self, line, description, progress=None, *, confirmation=False):
        try:
            self._click_line(line, description)
        finally:
            if progress is not None:
                attempted = getattr(self, '_last_click_attempted', True)
                if confirmation:
                    progress.confirmation_sent |= attempted
                else:
                    progress.submission_pending = attempted

    def _confirm_exam(self, view: PageView, *, progress: ExamProgress | None = None) -> PageView:
        if self._exam_confirmation_incomplete(view):
            cancel = view.exam.cancel or find_button(
                view.lines, ["取消"], exact=True
            )
            if not cancel:
                self._stop_reason = "确认框提示还有未做题，但未找到取消按钮"
                raise NavigationFailed(self._stop_reason)
            self._log(
                "确认框提示还有未做完的题目，取消提交并重新扫描整页",
                "warning",
            )
            self._click_line(cancel, "取消提交-还有未做题")
            if progress is not None:
                progress.submission_pending = progress.confirmation_sent = False
            self._exam_incomplete_rescan = True
            self._status("exam", "发现漏题：取消提交，重新扫描")
            self._sleep(0.6)
            frame = self._grab()
            return self._scan(frame)

        submit = view.exam.confirm_submit
        if not submit:
            self._stop_reason = "章节测验确认弹窗中未找到提交按钮"
            raise NavigationFailed(self._stop_reason)
        self._click_exam_submission(submit, "确认提交章节测验", progress, confirmation=True)
        self._status("exam", "已确认提交，等待结果…")
        self._sleep(1.2)
        frame = self._grab()
        return self._scan(frame)

    def _submit_exam(self, view: PageView, frame: Frame, *, previous_feedback: tuple | None = None,
                     progress: ExamProgress | None = None) -> tuple[Frame, PageView]:
        submit = view.exam.submit
        if not submit:
            return frame, view
        if progress is not None:
            if progress.submission_pending:
                raise NavigationFailed('上次提交结果尚未确认，保留 pending；未重复提交正文')
            progress.pending_recovery_attempts = 0
            progress.pending_recovery_phase = ''
            progress.pending_recovery_feedback.clear()
        origin = self._course_controller.page_key
        if not origin and self._browser_reader is not None:
            before = self._browser_reader.read()
            if not before.complete or not before.page_key:
                raise NavigationFailed('无法确认当前测验身份，未提交')
            origin = before.page_key
        if self._confirm_exam_result(view, origin):
            return frame, view
        native = self._browser_reader.read() if self._browser_reader is not None else None
        if isinstance(native, CourseSnapshot):
            if (not native.complete or not native.page_key or native.page_kind != 'quiz'
                    or (origin and native.page_key.split('@')[0] != origin.split('@')[0])):
                raise NavigationFailed('提交前测验身份或完整性改变，未点击旧按钮')
            if native.quiz_completed is True and view.exam.review and not view.exam.retry_required:
                view.exam.passed = view.exam.result = True
                view.exam.result_evidence = 'current-chapter-task-completed'
                self._log('提交前复核发现当前测验已完成，保留结果，不重复提交', 'success')
                return frame, view
            diagnostics = native.diagnostics if isinstance(native.diagnostics, dict) else {}
            if (view.exam.compound or (progress is not None and progress.compound)
                    or diagnostics.get('exam_compound_detected') is True):
                guard = deepcopy(progress) if progress is not None else ExamProgress()
                guard.bind_structure(view.exam)
                fresh = replace(view.exam,
                    compound=diagnostics.get('exam_compound_detected') is True,
                    structure_complete=diagnostics.get('exam_structure_complete') is True,
                    expected_question_keys=diagnostics.get('exam_expected_question_keys', ()),
                    parent_total=diagnostics.get('exam_top_level_total'))
                guard.bind_structure(fresh)
            if native.quiz_submit_token:
                if native.quiz_submit_enabled is False:
                    raise NavigationFailed('当前测验提交按钮不可用，未提交')
                try:
                    activated = self._activate_accessible(native.quiz_submit_token, '提交当前章节测验')
                finally:
                    if progress is not None:
                        progress.submission_pending = getattr(self, '_last_accessible_action_attempted', True)
                if not activated:
                    raise NavigationFailed('提交控件未确认操作，重新核验当前状态；未重复提交')
                self._log('已触发当前正文原生提交入口，等待平台确认')
            elif native.diagnostics.get('quiz_submit_candidates', 0) > 1:
                raise NavigationFailed('测验正文存在多个提交按钮，未猜测提交目标')
            else:
                self._click_exam_submission(submit, "提交章节测验", progress)
        else:
            if view.exam.compound or (progress is not None and progress.compound):
                raise NavigationFailed('共用案例题提交前缺少新鲜原生结构，未提交')
            self._click_exam_submission(submit, "提交章节测验", progress)
        self._sleep(0.8)
        frame = self._grab()
        view = self._scan(frame)
        confirmed_once = False
        if view.exam.retry_dialog or (view.exam.retry_required and previous_feedback is None):
            return frame, view
        if view.exam.confirm:
            view = self._confirm_exam(view, progress=progress)
            confirmed_once = True
            frame = self._grab()
            if self._exam_incomplete_rescan or view.exam.retry_dialog or (view.exam.retry_required and previous_feedback is None):
                return frame, view
        elif not view.exam.result:
            self._sleep(0.8)
            frame = self._grab()
            view = self._scan(frame)
        if previous_feedback is not None:
            previous = {number: (letters, verdict) for number, letters, verdict in previous_feedback}
            for _ in range(4):
                if view.exam.retry_dialog or view.exam.alert:
                    return frame, view
                if self._confirm_exam_result(view, origin):
                    return frame, view
                # 比较同一题，屏幕滚动导致可见题目子集改变不能算新批改。
                updated = any(number in previous and previous[number] != (letters, verdict)
                              and verdict in {"correct", "wrong", "partial"}
                              for number, letters, verdict in self._exam_feedback_signature(view))
                if updated and (view.exam.retry_required or (view.exam.result and self._browser_reader is None)):
                    return frame, view
                self._sleep(.8)
                frame = self._grab()
                view = self._scan(frame)
            self._log('末屏批改未变化，回到页头复核已通过状态；不重复提交', 'warning')
            frame = self._scroll_exam_to_top()
            view = self._scan(frame)
            if self._confirm_exam_result(view, origin):
                return frame, view
            if self._confirm_review_all_correct(view, frame, progress, origin):
                return frame, view
            updated = any(number in previous and previous[number] != (letters, verdict)
                          and verdict in {'correct','wrong','partial'}
                          for number, letters, verdict in self._exam_feedback_signature(view))
            if view.exam.retry_dialog or (view.exam.retry_required and updated):
                return frame, view
            self._save_debug(frame, view, 'exam_result_unconfirmed')
            # 旧的“我的答案”可能一直留在题面，不能用它证明新一轮已提交。
            raise NavigationFailed("重做提交后未确认新的批改或未及格提示，保留页面；未重复提交")
        for _ in range(3):
            if view.exam.confirm:
                if not confirmed_once:
                    view = self._confirm_exam(view, progress=progress)
                    confirmed_once = True
                    frame = self._grab()
                    if getattr(self, '_exam_incomplete_rescan', False):
                        return frame, view
                    if view.exam.retry_dialog or view.exam.retry_required or self._exam_result_ready(view):
                        return frame, view
                # 同一确认框尚未消失时只观察，不重复确认或穿过遮罩提交。
            elif view.exam.retry_dialog or view.exam.retry_required or view.exam.alert:
                return frame, view
            elif self._exam_result_ready(view) or self._confirm_exam_result(view, origin):
                return frame, view
            self._sleep(.8)
            frame = self._grab()
            view = self._scan(frame)
        if self._exam_result_ready(view) or self._confirm_exam_result(view, origin):
            return frame, view
        if self._confirm_review_all_correct(view, frame, progress, origin):
            return frame, view
        self._save_debug(frame, view, 'exam_submission_pending')
        raise NavigationFailed('提交后未确认结果或有效提示，已保留页面并停止重复提交')

    # ------------------------------------------------------------------ 弹窗答题
    def _handle_quiz(self, view: QuizView | PageView, frame: Frame) -> None:
        if self.quiz_active:
            return
        quiz: QuizView = view.quiz if isinstance(view, PageView) else view
        if not self.settings.auto_quiz:
            self._log("检测到题目，但自动答题已关闭；请手动完成后重新启动", "warning")
            self._status("quiz", "检测到题目，等待人工处理")
            self._stop_reason = "检测到题目且自动答题已关闭"
            raise StopAutomation()
        self.quiz_active = True
        self._status("quiz", "检测到视频弹题，直接枚举答案…")
        self._save_debug(frame, self.view, "quiz")
        try:
            self._solve_popup_enumeration(quiz, frame)
        finally:
            self.quiz_active = False
            self.time_box = None
            self.time_reading = None
            self.duration = 0.0
            self.last_current = None
            self.last_progress_wall = time.time()
            self.end_streak = 0
            self.resume_attempts = 0
            self.completion_handled = False
            self._force_full = True
            self._no_time_since = None
            self._log(f"答题流程结束，已答 {self.quizzes_solved} 题")
            self._emit("stats", sections=self.sections_finished, quizzes=self.quizzes_solved)

    @staticmethod
    def _popup_enumeration_plan(quiz: QuizView) -> list[list[str]]:
        """生成完整的弹题枚举顺序；不调用 LLM。"""
        from itertools import combinations

        letters = sorted({o.letter for o in quiz.options})
        n = len(letters)
        if n == 0 or n > 10:
            return []
        kind = quiz.kind
        if kind in ("单选题", "判断题"):
            sizes = [1]
        elif kind in ("多选题", "不定项选择题"):
            # 先试与题干空格数一致的组合，减少尝试次数；但仍会遍历 1..N 全部大小。
            blanks = quiz.question.count("()") + quiz.question.count("（）")
            blanks += quiz.question.count("( )") + quiz.question.count("（ ）")
            preferred = blanks if 2 <= blanks <= n else 2
            sizes = [preferred] + [size for size in range(1, n + 1) if size != preferred]
        else:
            # 题型未知：按大小从 1 到 N 全部遍历。
            sizes = list(range(1, n + 1))
        plan: list[list[str]] = []
        for size in sizes:
            for combo in combinations(letters, size):
                plan.append(list(combo))
        return plan

    def _quick_popup_feedback(
        self, frame: Frame, allow_ocr: bool = True
    ) -> tuple[str, bool, bool]:
        """先按红/绿颜色判断对错（毫秒级），读不到再 OCR 反馈区。"""
        try:
            h, w = frame.image.shape[:2]
            hsv = cv2.cvtColor(
                frame.image[int(h * 0.75) : int(h * 0.92), int(w * 0.45) : int(w * 0.75)],
                cv2.COLOR_BGR2HSV,
            )
            red = cv2.inRange(hsv, (0, 120, 110), (8, 255, 255)) | cv2.inRange(
                hsv, (170, 120, 110), (180, 255, 255)
            )
            green = cv2.inRange(hsv, (40, 80, 80), (90, 255, 255))
            red_n = int((red > 0).sum())
            green_n = int((green > 0).sum())
            if red_n > 100 and red_n > green_n * 1.5:
                return "回答错误", False, True
            if green_n > 100 and green_n > red_n * 1.5:
                return "回答正确", True, False
        except Exception:
            pass
        if not allow_ocr or not self.ocr:
            return "", False, False
        try:
            h, w = frame.image.shape[:2]
            crop = frame.image[int(h * 0.50) : int(h * 0.97), : int(w * 0.72)]
            lines = self.ocr.full(crop)
        except Exception:
            return "", False, False
        text = " ".join(line.text for line in lines)
        positive = any(k in text for k in ("回答正确", "答案正确", "答对了", "恭喜"))
        negative = any(k in text for k in ("回答错误", "答案错误", "答错了", "不正确"))
        return text, positive, negative

    def _popup_submit_present(self, frame: Frame, quiz: QuizView) -> bool:
        """判断弹窗的“提交”按钮是否还在；按钮消失通常说明弹窗已关闭/答对。"""
        if not quiz.submit or not self.ocr:
            return True
        try:
            line = quiz.submit
            x0 = max(0, line.x0 - 18)
            x1 = min(frame.image.shape[1], line.x1 + 18)
            y0 = max(0, line.y0 - 10)
            y1 = min(frame.image.shape[0], line.y1 + 10)
            if x1 <= x0 or y1 <= y0:
                return True
            text = self.ocr.line(frame.image[y0:y1, x0:x1]) or ""
            return "提交" in text or "交卷" in text
        except Exception:
            return True

    def _read_popup_feedback(self, frame: Frame, quiz: QuizView | None = None) -> tuple[str, bool, bool]:
        """只识别弹窗底部一小块反馈区，避免视频画面颜色造成误判。"""
        if not self.ocr:
            return "", False, False
        try:
            h, w = frame.image.shape[:2]
            if quiz and quiz.submit:
                button = quiz.submit
                crop = frame.image[max(0, button.y0 - 8):min(h, button.y1 + 8),
                                   max(0, button.x0 - int(w * .20)):max(0, button.x0 - 8)]
            else:
                crop = frame.image[int(h * .805):int(h * .865), int(w * .54):int(w * .61)]
            text = self.ocr.line(crop) or ""
            if not text and not quiz:
                wide = frame.image[
                    int(h * 0.79) : int(h * 0.88), int(w * 0.50) : int(w * 0.70)
                ]
                text = self.ocr.line(wide) or ""
        except Exception:
            return "", False, False
        positive = any(k in text for k in ("回答正确", "答案正确", "答对了", "恭喜"))
        negative = any(k in text for k in ("回答错误", "答案错误", "答错了", "不正确"))
        if quiz and not positive and not negative and crop.size:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            red = cv2.inRange(hsv, (0, 120, 100), (8, 255, 255)) | cv2.inRange(hsv, (170, 120, 100), (180, 255, 255))
            green = cv2.inRange(hsv, (40, 100, 80), (90, 255, 255))
            red_n, green_n = int(np.count_nonzero(red)), int(np.count_nonzero(green))
            negative = red_n > 80 and red_n > green_n * 2
            positive = green_n > 80 and green_n > red_n * 2
        return text, positive, negative

    def _popup_after_success(self, frame: Frame, old_signature: str) -> QuizView | None:
        """结果继续优先于题干/选项变化；点击一次后只查新的关闭或可作答题面。"""
        continued = False
        for _ in range(4):
            view = self._scan(frame)
            quiz = view.quiz
            if not quiz.detected:
                self._popup_pending_submission = None
                return None
            button = find_popup_result_button(view.lines, view.width, view.height)
            if button:
                self._popup_pending_submission = None  # 当前明确批改已解除提交未知。
                if not continued:
                    self._click_line(button, f"弹题继续（{button.text}）")
                    continued = True
                    self._sleep(1.2)
                else:
                    self._sleep(.3)
                frame = self._grab()
                continue
            # 批改页选项会裁切，OCR行序也可能变化；没有新的提交入口不能
            # 由 signature 变化推断“下一题”，更不能把它当作弹题关闭。
            if (not quiz.is_result and quiz.options and quiz.submit
                    and (continued or quiz.signature != old_signature)):
                return quiz
            self._sleep(.3)
            frame = self._grab()
        self._save_debug(frame, self.view, "popup_result_unconfirmed")
        raise NavigationFailed('弹题结果继续操作尚未确认，已保留页面；未重复点击、改选或提交')

    def _popup_radio_controls(self, frame: Frame, quiz: QuizView) -> dict:
        """先确认圆形控件，再读圆内颜色，避免蓝色讲义背景被当作选中。"""
        controls = {}
        h, w = frame.image.shape[:2]
        heights = [opt.line.height for opt in quiz.options]
        if quiz.submit:
            heights.append(quiz.submit.height)
        # OCR 可能把小号选项与大号讲义合框，控件尺寸不能随异常行高一起放大。
        reference = max(12, min(96, min(heights, default=28)))
        ordered = sorted(quiz.options, key=lambda option: option.line.cy)
        # 漏掉“C、”等字母前缀的无标签恢复项正文会右移；圆钮仍与其余选项同列。
        column_x = min((opt.line.x0 for opt in quiz.options), default=0)
        for index, opt in enumerate(ordered):
            line = opt.line
            margin = max(12, reference)
            x0 = max(0, column_x - max(100, reference * 4))
            x1 = min(w, line.x0 + reference // 2)
            y0, y1 = max(0, line.y0 - margin), min(h, line.y1 + margin)
            # 不能借用相邻选项的圆钮，尤其不能把 B 的按钮配给大框中的 A。
            if index:
                y0 = max(y0, (ordered[index - 1].line.cy + line.cy) // 2)
            if index + 1 < len(ordered):
                y1 = min(y1, (line.cy + ordered[index + 1].line.cy) // 2)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = frame.image[y0:y1, x0:x1]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 15, param1=80, param2=10,
                                      minRadius=max(3, int(reference * .2)),
                                      maxRadius=min(48, max(12, int(reference * .8))))
            if circles is None:
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
            expected_x = column_x - 42 * max(.45, reference / 28)
            candidates = []
            for x, y, radius in circles[0]:
                dx = abs(x + x0 - expected_x)
                dy = max(line.y0 - (y + y0), (y + y0) - line.y1, 0)
                distance = (dx ** 2 + dy ** 2) ** .5
                if distance > max(14, reference):
                    continue
                disk = (xx - x) ** 2 + (yy - y) ** 2 <= (radius * .95) ** 2
                if not np.any(disk) or float((hsv[:, :, 2][disk] >= 150).mean()) < .55:
                    continue
                blue = ((hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 175) &
                        (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 125))
                selected = float(blue[disk].mean()) > .18
                score = distance + abs(y + y0 - line.cy) * .3
                candidates.append((score, (int(round(x + x0)), int(round(y + y0))), selected))
            if candidates:
                _, center, selected = min(candidates, key=lambda item: item[0])
                controls[opt.letter] = (center, selected)
        return controls

    def _popup_selected_letters(self, frame: Frame, quiz: QuizView) -> set[str]:
        """通过选项左侧复选框的紫色字母判断当前已选中的项。"""
        if quiz.kind in {"判断题", "单选题"}:
            return {letter for letter, (_, selected) in self._popup_radio_controls(frame, quiz).items() if selected}
        selected: set[str] = set()
        try:
            hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)
            h, w = hsv.shape[:2]
            # 复选框按整列左对齐；漏掉字母前缀的恢复项正文会右移，不能据此偏移控件列。
            column_x = min(opt.line.x0 for opt in quiz.options)
            for opt in quiz.options:
                y = int(opt.line.cy)
                x1 = max(0, int(column_x) - 20)
                x0 = max(0, int(column_x) - 95)
                y0, y1 = max(0, y - 22), min(h, y + 22)
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = hsv[y0:y1, x0:x1]
                mask = cv2.inRange(crop, (90, 60, 60), (175, 255, 255))
                if int((mask > 0).sum()) >= 15:
                    selected.add(opt.letter)
                    continue
                # 有些播放器不是给复选框字母上色，而是把整个选项条染成紫色。
                # 再看选项文字区域的紫色填充比例。
                rx0 = max(0, int(opt.line.x0) - 25)
                rx1 = min(w, int(opt.line.x1) + 20)
                ry0, ry1 = max(0, y - max(16, opt.line.height // 2 + 6)), min(
                    h, y + max(16, opt.line.height // 2 + 6)
                )
                if rx1 > rx0 and ry1 > ry0:
                    row = hsv[ry0:ry1, rx0:rx1]
                    row_mask = cv2.inRange(row, (90, 55, 45), (175, 255, 255))
                    if float((row_mask > 0).mean()) > 0.12:
                        selected.add(opt.letter)
        except Exception:
            return set()
        return selected

    def _click_popup_option(self, opt, column_x: int | None = None) -> None:
        """点复选框本身，而不是文字中心；不同播放器只有方框可勾选。"""
        scale = max(0.9, opt.line.height / 28.0)
        anchor = opt.line.x0 if column_x is None else column_x
        x = self.window.left + max(8, int(anchor) - int(42 * scale))
        y = self.window.top + opt.line.cy
        self._click_screen(x, y, f"弹题选项 {opt.letter}")

    def _set_popup_radio(self, quiz: QuizView, letter: str, frame: Frame) -> tuple[Frame, bool]:
        opt = quiz.option_map().get(letter)
        if opt is None:
            return frame, False
        for attempt in range(3):
            controls = self._popup_radio_controls(frame, quiz)
            if letter in controls:
                selected = {key for key, (_, checked) in controls.items() if checked}
                if selected == {letter}:
                    self._log(f"已确认选中弹题选项 {letter}")
                    return frame, True
                if attempt == 2:
                    break
                x, y = controls[letter][0]
                self._click_screen(self.window.left + x, self.window.top + y, f"弹题单选圆圈 {letter}")
            else:
                self._log(f"暂未定位到选项 {letter} 的真实圆钮，复核 {attempt + 1}/3；不猜文字框坐标", "warning")
                if attempt == 2:
                    break
            self._sleep(.3)
            frame = self._grab()
            if letter not in controls:
                refreshed = self._scan(frame, track_time=False).quiz
                if (not refreshed.detected or refreshed.kind != quiz.kind or
                        compact_text(refreshed.question) != compact_text(quiz.question) or
                        set(refreshed.option_map()) != set(quiz.option_map())):
                    self._save_debug(frame, self.view, "popup_radio_context_changed")
                    return frame, False
                quiz.options = refreshed.options
                quiz.submit = refreshed.submit
        confirmed = self._popup_selected_letters(frame, quiz) == {letter}
        if confirmed:
            self._log(f"已确认选中弹题选项 {letter}")
        else:
            self._save_debug(frame, self.view, "popup_radio_unconfirmed")
        return frame, confirmed

    def _submit_popup_answer(self, quiz: QuizView) -> tuple[Frame, str, QuizView | None]:
        """只提交一次；明确结果先于题干变化，未知结果保持 pending。"""
        if self._popup_pending_submission is not None:
            raise NavigationFailed('上次弹题提交结果尚未确认，保留 pending；未重复提交')
        self._popup_pending_submission = dict(signature=quiz.signature, status='pending')

        def finish(frame, result, found=None):
            if result != 'unknown':
                self._popup_pending_submission = None
            else:
                self._popup_pending_submission['status'] = 'unknown'
            return frame, result, found

        def classify(found):
            if not found.detected:
                return 'closed'
            if found.is_result:
                return 'result'
            if (found.submit and found.options
                    and compact_text(found.question) != compact_text(quiz.question)):
                return 'next'
            return None

        self._click_line(quiz.submit, "提交弹题答案")
        self._sleep(.6)
        for attempt in range(7):
            frame = self._grab()
            found = None
            if not self._popup_submit_present(frame, quiz):
                found = self._scan(frame, track_time=False).quiz
                result = classify(found)
                if result is not None:
                    return finish(frame, result, found if result in {'result', 'next'} else None)
            feedback, positive, negative = self._read_popup_feedback(frame, quiz)
            if positive:
                return finish(frame, 'correct')
            # 旧错误提示可能短暂保留。新错误只有在仍可作答的同题面上才
            # 允许枚举下一组；终态结果由上面的独立结果分支处理。
            if negative and attempt >= 3:
                found = found or self._scan(frame, track_time=False).quiz
                result = classify(found)
                if result is not None:
                    return finish(frame, result, found if result in {'result', 'next'} else None)
                if found.submit and found.options and not found.is_result:
                    return finish(frame, 'wrong')
            self._sleep(.2)
        found = self._scan(frame, track_time=False).quiz
        result = classify(found)
        return finish(frame, result or 'unknown',
            found if result in {'result', 'next', None} else None)

    def _set_popup_combo(
        self, quiz: QuizView, combo: list[str], frame: Frame
    ) -> tuple[Frame, bool]:
        """把复选框精确设置成 combo，并复查；返回 (新画面, 是否确认成功)。"""
        desired = set(combo)
        for attempt in range(3):
            selected = self._popup_selected_letters(frame, quiz)
            if selected == desired:
                return frame, True
            if attempt > 0 and not selected and desired:
                self._log(
                    "无法从复选框颜色确认当前已选项，停止枚举，避免提交错组合",
                    "error",
                )
                return frame, False
            column_x = min(opt.line.x0 for opt in quiz.options) if quiz.options else None
            for opt in quiz.options:
                want = opt.letter in desired
                if want != (opt.letter in selected):
                    self._click_popup_option(opt, column_x)
                    self._sleep(0.025)
            self._sleep(0.08)
            frame = self._grab()
        selected = self._popup_selected_letters(frame, quiz)
        if selected != desired:
            self._log(
                f"选项状态校正失败：想要 {sorted(desired)}，实际 {sorted(selected)}",
                "error",
            )
            return frame, False
        return frame, True

    def _solve_popup_enumeration(self, quiz: QuizView, frame: Frame) -> None:
        """视频弹题不调用 LLM，直接按组合枚举，速度优先且不漏组合。"""
        current = quiz
        solved_questions = 0
        while (
            not self.stop_event.is_set()
            and solved_questions < max(1, self.settings.max_quiz_questions)
        ):
            self._check_stop()
            if current.is_result:
                self._log(f"题目结果：{current.feedback}")
                next_quiz = self._popup_after_success(frame, current.signature)
                if next_quiz is None:
                    return
                current = next_quiz
                continue
            if self._popup_pending_submission is not None:
                raise NavigationFailed('上次弹题提交结果尚未确认，保留 pending；未改选或重复提交')
            if not current.options:
                self._log("弹题没有识别到可点击选项，停止自动作答", "error")
                self._stop_reason = "弹题选项识别失败，需人工处理"
                raise NavigationFailed(self._stop_reason)

            option_letters = sorted({opt.letter for opt in current.options})
            expected_letters = [chr(ord("A") + i) for i in range(len(option_letters))]
            if option_letters != expected_letters:
                self._stop_reason = (
                    "弹题选项字母不连续（"
                    + ",".join(option_letters)
                    + "），可能漏识别选项；为避免假遍历，停止自动作答"
                )
                self._log(self._stop_reason, "error")
                raise NavigationFailed(self._stop_reason)
            plan = self._popup_enumeration_plan(current)
            if not plan:
                self._stop_reason = "弹题没有可枚举的答案组合"
                raise NavigationFailed(self._stop_reason)
            if current.kind in ("多选题", "不定项选择题", "选择题"):
                expected_count = (1 << len(option_letters)) - 1
                if len(plan) != expected_count:
                    self._stop_reason = (
                        f"枚举计划不完整：{len(plan)}/{expected_count}，停止以免漏组合"
                    )
                    self._log(self._stop_reason, "error")
                    raise NavigationFailed(self._stop_reason)
            self._log(
                f"视频弹题：完全遍历 {len(option_letters)} 个选项的全部 "
                f"{len(plan)} 种非空组合（{current.kind}）",
                "warning",
            )
            self._log(
                f"题目：{(current.question or '（题干未识别）')[:160].replace(chr(10), ' ')}"
            )
            if not current.submit:
                self._stop_reason = "弹题未找到提交按钮"
                raise NavigationFailed(self._stop_reason)

            solved = False
            next_quiz: QuizView | None = None
            old_signature = current.signature
            for index, combo in enumerate(plan, 1):
                self._check_stop()
                self._status(
                    "quiz",
                    f"直接枚举 {index}/{len(plan)}：{','.join(combo)}",
                )
                self._log(
                    f"枚举第 {index}/{len(plan)} 组：{','.join(combo)}",
                    "info",
                )
                if current.kind in ("单选题", "判断题"):
                    frame, state_ok = self._set_popup_radio(current, combo[0], frame)
                    if not state_ok:
                        raise NavigationFailed(f"未确认选中弹题选项 {combo[0]}，未提交，也未记为回答错误")
                else:
                    frame, state_ok = self._set_popup_combo(current, combo, frame)
                    if not state_ok:
                        self._stop_reason = (
                            f"无法精确设置选项组合 {','.join(combo)}，停止枚举"
                        )
                        self._log(self._stop_reason, "error")
                        raise NavigationFailed(self._stop_reason)
                frame, result, found = self._submit_popup_answer(current)
                if result == "unknown":
                    if self._popup_pending_submission is None:
                        self._popup_pending_submission = dict(signature=current.signature, status='unknown')
                    self._popup_pending_submission['answer'] = list(combo)
                    self._save_debug(frame, self.view, "popup_submission_pending")
                    raise NavigationFailed(f"组合 {','.join(combo)} 已提交但反馈仍未确认；保留 pending，未重复提交或认定错误")
                if result == 'result':
                    verdict = getattr(found, 'result_verdict', '') if found else ''
                    if verdict == 'wrong':
                        self._log(f"组合 {','.join(combo)} 平台判为错误，结果页提供继续入口；未当作答对或下一道题", 'warning')
                    else:
                        self._log('平台已显示弹题结果，核验继续入口后处理后续播放')
                    solved = True
                    break
                if result == "correct":
                    self._log(f"组合 {','.join(combo)} 回答正确", "success")
                    solved = True
                    break
                if result == "wrong":
                    self._log(f"组合 {','.join(combo)} 回答错误，继续下一个", "warning")
                    continue
                if result == "closed":
                    self._log(f"组合 {','.join(combo)} 提交后弹窗关闭，视为完成")
                    solved = True
                    break

                if result == "next":
                    self._log("提交后出现下一道弹题")
                    next_quiz = found
                    solved = True
                    break

            if not solved:
                self._save_debug(frame, self.view, "quiz_enum_exhausted")
                self._stop_reason = (
                    f"弹题 {len(plan)} 种组合全部尝试完，仍没有答对；需人工处理"
                )
                self._log(self._stop_reason, "error")
                raise NavigationFailed(self._stop_reason)

            if next_quiz is None:
                next_quiz = self._popup_after_success(frame, old_signature)
            self.quizzes_solved += 1
            solved_questions += 1
            if next_quiz is None:
                self._log("弹题已全部完成", "success")
                return
            current = next_quiz

        if solved_questions >= max(1, self.settings.max_quiz_questions):
            self._stop_reason = "弹题数量超过上限"
            raise NavigationFailed(self._stop_reason)

    def _solve_quiz_loop(self, quiz: QuizView, frame: Frame) -> None:
        current_quiz = quiz
        answers_by_signature: dict[str, list[str]] = {}
        tried_answers: dict[str, set[tuple[str, ...]]] = {}
        forced_answers: dict[str, list[str]] = {}
        retry_left = max(0, int(self.settings.quiz_retry))
        question_count = 0
        while not self.stop_event.is_set() and question_count < max(1, self.settings.max_quiz_questions):
            self._check_stop()
            if current_quiz.is_result:
                self._log(f"题目结果：{current_quiz.feedback}")
                self._click_quiz_continue(current_quiz)
                frame = self._grab()
                current_quiz = self._scan(frame).quiz
                if not current_quiz.detected:
                    return
                continue
            if not current_quiz.options:
                self._log("题目没有识别到可点击选项（可能是填空题），已停止并保留截图", "error")
                self._stop_reason = "题目选项识别失败，需人工处理"
                raise NavigationFailed(self._stop_reason)

            if current_quiz.kind != "多选题":
                page_text = " ".join(
                    line.text.replace(" ", "")
                    for line in (self.view.lines if self.view else [])
                )
                if "多选题" in page_text or "不定项" in page_text:
                    current_quiz.kind = "多选题"
                    self._log("页面有“多选题”标记，按多选题处理", "info")

            question = current_quiz.question or "（题干未能完整识别，请仅根据选项判断）"
            options = {o.letter: o.text for o in current_quiz.options}
            feedback = self._feedback_text(self.view.lines if self.view else [])
            forced = forced_answers.pop(current_quiz.signature, None)
            if forced:
                letters = [x for x in forced if x in options]
                answer_reason = "上一轮回答错误，改为枚举提交"
                answer_confidence = 0.0
                answer_latency = 0.0
                self._log(
                    f"LLM 答案已判定错误，枚举尝试：{','.join(letters)}，重新提交",
                    "warning",
                )
            else:
                self._log(f"题目：{question[:160].replace(chr(10), ' ')}")
                self._log("选项：" + " | ".join(f"{k}.{v[:50]}" for k, v in options.items()))
                self._status("quiz", "正在请求 LLM 计算答案…")
                try:
                    answer = self.llm.solve(
                        question,
                        options,
                        kind=current_quiz.kind,
                        feedback=feedback if feedback else "",
                        previous_letters=answers_by_signature.get(current_quiz.signature),
                    )
                except LLMError as exc:
                    self._log(f"LLM 答题失败：{exc}", "error")
                    self._stop_reason = f"LLM 答题失败：{exc}"
                    raise NavigationFailed(self._stop_reason) from exc
                letters = [x for x in answer.letters if x in options]
                answer_reason = answer.reason
                answer_confidence = answer.confidence
                answer_latency = answer.latency
                if not letters:
                    self._log(f"LLM 返回的答案 {answer.letters} 不在识别到的选项中", "error")
                    self._stop_reason = "LLM 答案与页面选项不匹配"
                    raise NavigationFailed(self._stop_reason)
                if current_quiz.kind == "多选题" and len(letters) == 1:
                    self._log("警告：多选题只返回了一个选项", "warning")
                reason = f"；理由：{answer.reason}" if answer.reason else ""
                self._log(
                    f"LLM 选择：{','.join(letters)}（置信度 {answer.confidence:.2f}，{answer.latency:.1f}s）{reason}",
                    "success",
                )
            tried_answers.setdefault(current_quiz.signature, set()).add(tuple(sorted(letters)))
            self._emit(
                "quiz_answer",
                question=question[:500],
                options=options,
                answer=letters,
                reason=answer_reason,
                confidence=answer_confidence,
            )
            answers_by_signature[current_quiz.signature] = list(letters)
            self._status("quiz", f"选择 {','.join(letters)} 并提交")

            for letter in letters:
                opt = current_quiz.option_map().get(letter)
                if opt:
                    self._click_line(opt.line, f"选项 {letter}")
                    self._sleep(0.35)
            submit = current_quiz.submit
            if submit:
                self._click_line(submit, f"提交答案（{submit.text}）")
            else:
                self._log("未识别到提交按钮，可能点击选项后自动提交")

            self._sleep(2.4)
            frame = self._grab()
            new_view = self._scan(frame)
            new_quiz = new_view.quiz
            new_feedback = self._feedback_text(new_view.lines)
            positive, negative = self._feedback_polarity(new_feedback)

            # 二次确认弹窗
            if new_quiz.detected and new_quiz.options and not new_feedback:
                confirm = find_button(
                    new_view.lines, ["确认提交", "确认", "确定"], exact=True
                )
                if confirm and new_quiz.signature == current_quiz.signature:
                    self._click_line(confirm, "确认提交")
                    self._sleep(2.0)
                    frame = self._grab()
                    new_view = self._scan(frame)
                    new_quiz = new_view.quiz
                    new_feedback = self._feedback_text(new_view.lines)
                    positive, negative = self._feedback_polarity(new_feedback)

            if positive:
                self._log("答案正确", "success")
                self.quizzes_solved += 1
                question_count += 1
                if new_quiz.detected and new_quiz.options and new_quiz.signature != current_quiz.signature:
                    # 平台已自动切到下一题，不要再去点“下一题”
                    current_quiz = new_quiz
                    continue
                self._click_quiz_continue(new_quiz if new_quiz.detected else None)
                self._sleep(1.5)
                frame = self._grab()
                new_view = self._scan(frame)
                new_quiz = new_view.quiz
                if not new_quiz.detected:
                    return
                if new_quiz.signature == current_quiz.signature:
                    self._click_quiz_continue(new_quiz)
                    self._sleep(1.2)
                    frame = self._grab()
                    new_quiz = self._scan(frame).quiz
                    if not new_quiz.detected:
                        return
                current_quiz = new_quiz
                continue

            if negative:
                self._log("LLM 答案错误", "error")
                if new_feedback:
                    self._log(f"页面反馈：{new_feedback[:300]}", "warning")
                retry_btn = find_button(new_view.lines, ["重新答题", "再试一次", "重做"], exact=False)
                if retry_btn and retry_left > 0:
                    retry_left -= 1
                    self._log("点击重新答题，再次请求 LLM", "warning")
                    self._click_line(retry_btn, "重新答题")
                    self._sleep(2.0)
                    frame = self._grab()
                    new_view = self._scan(frame)
                    current_quiz = new_view.quiz
                    if not current_quiz.detected or not current_quiz.options:
                        return
                    continue
                if new_quiz.detected and new_quiz.options and new_quiz.signature != current_quiz.signature:
                    current_quiz = new_quiz
                    continue
                # 视频弹题答错后仍保留选项和“提交”：枚举其他答案重新提交，
                # 直到答对/弹窗关闭/所有组合枚举完。整页章节测验不会走这里。
                if new_quiz.detected and new_quiz.options and new_quiz.submit:
                    tried = tried_answers.setdefault(current_quiz.signature, set())
                    candidates = self._popup_candidate_answers(current_quiz, tried)
                    if candidates:
                        nxt = candidates[0]
                        forced_answers[current_quiz.signature] = list(nxt)
                        self._log(
                            f"页面提示回答错误，自动枚举下一组答案：{','.join(nxt)}",
                            "warning",
                        )
                        current_quiz = new_quiz
                        continue
                    self._save_debug(frame, new_view, "quiz_enum_exhausted")
                    self._stop_reason = "视频弹题所有可选答案组合均已尝试，仍提示回答错误"
                    self._log(self._stop_reason, "error")
                    raise NavigationFailed(self._stop_reason)
                self._click_quiz_continue(new_quiz if new_quiz.detected else None)
                self._sleep(2.0)
                frame = self._grab()
                new_view = self._scan(frame)
                new_quiz = new_view.quiz
                if not new_quiz.detected:
                    return
                current_quiz = new_quiz
                continue

            # 没有明确对错提示
            if not new_quiz.detected:
                self._log("题目弹窗已消失，视为提交完成", "success")
                self.quizzes_solved += 1
                return
            if new_quiz.signature != current_quiz.signature:
                self._log("出现下一题")
                self.quizzes_solved += 1
                question_count += 1
                current_quiz = new_quiz
                continue
            self._log("提交后题目仍在，未检测到对错提示；避免重复提交，停止自动答题", "error")
            self._save_debug(frame, new_view, "quiz_stuck")
            self._stop_reason = "答题提交后页面无变化，需人工检查"
            raise NavigationFailed(self._stop_reason)
        if question_count >= max(1, self.settings.max_quiz_questions):
            self._stop_reason = "答题数量超过上限"
            raise NavigationFailed(self._stop_reason)

    @staticmethod
    def _popup_candidate_answers(
        quiz: QuizView, tried: set[tuple[str, ...]]
    ) -> list[list[str]]:
        """枚举弹题还没提交过的答案组合。"""
        letters = [o.letter for o in quiz.options]
        candidates: list[list[str]] = []
        if quiz.kind == "多选题":
            from itertools import combinations

            for size in range(1, min(len(letters), 4) + 1):
                for combo in combinations(letters, size):
                    key = tuple(combo)
                    if key not in tried:
                        candidates.append(list(combo))
                    if len(candidates) >= 20:
                        return candidates
            return candidates
        for letter in letters:
            key = (letter,)
            if key not in tried:
                candidates.append([letter])
        if len(letters) >= 3 and all((letter,) in tried for letter in letters):
            # 题型识别成“选择题”但页面实际是多选时的兜底：
            # 单选项都试过仍错误，再试两两/三三组合。
            from itertools import combinations

            for size in (2, 3):
                if size > len(letters):
                    break
                for combo in combinations(letters, size):
                    key = tuple(combo)
                    if key not in tried:
                        candidates.append(list(combo))
                    if len(candidates) >= 20:
                        return candidates
        return candidates

    def _click_quiz_continue(self, quiz: QuizView | None) -> None:
        if not quiz:
            return
        if self.view is None:
            return
        line = find_popup_result_button(self.view.lines, self.view.width, self.view.height)
        if line:
            self._click_line(line, f"继续（{line.text}）")

    @staticmethod
    def _feedback_text(lines: list[OcrLine]) -> str:
        texts = [l.text for l in lines if l.text.strip()]
        hits = [
            t
            for t in texts
            if any(
                k in t
                for k in (
                    "回答正确",
                    "答案正确",
                    "答对了",
                    "恭喜",
                    "回答错误",
                    "答案错误",
                    "答错了",
                    "不正确",
                    "正确答案",
                    "你的答案",
                    "答案解析",
                )
            )
        ]
        return " ".join(hits[:8])

    @staticmethod
    def _feedback_polarity(text: str) -> tuple[bool, bool]:
        if any(k in text for k in ("回答错误", "答案错误", "答错了", "不正确")):
            return False, True
        if any(k in text for k in ("回答正确", "答案正确", "答对了", "恭喜")):
            return True, False
        return False, False

    # ------------------------------------------------------------------ 切下一节
    def _note_page_videos(self, view: PageView) -> None:
        """记录当前小节页面有几个视频（任务点），用于同页第二个视频。"""
        key = None
        if view.current_idx is not None and view.sections:
            key = view.sections[view.current_idx].key
        if key is None:
            key = view.page_title or self.current_key
        if not key or key == self._page_video_key:
            return
        self._page_video_key = key
        self._page_video_index = 0
        self._page_video_total = len(view.videos)
        if self._page_video_total >= 2:
            self._log(
                f"当前屏幕识别到 {self._page_video_total} 个播放器，将逐个监控同页视频",
                "info",
            )

    def _find_unfinished_video_below(
        self, frame: Frame, view: PageView, min_y: float
    ) -> VideoTask | None:
        """只使用这一帧中的任务点/时间，允许彩色封面及相同时长的视频。"""
        for video in view.videos:
            if video.completed is True:
                continue
            if video.time:
                if video.time.line.cy <= min_y or self._is_near_end(video.time):
                    continue
                return video
            if video.label and video.label.cy > min_y and video.completed is False:
                _, _, found = self._find_center_play_button(frame, video.bounds)
                if found:
                    return video
        return None

    def _activate_unfinished_video(
        self, frame: Frame, view: PageView, min_y: float
    ) -> bool:
        target = self._find_unfinished_video_below(frame, view, min_y)
        if target is None:
            return False
        view.active_video = target
        view.time = target.time
        view.task_line = target.label
        view.task_completed = target.completed
        self._reset_video_tracking(target.time)
        self._page_video_index += 1
        if target.time:
            # 有时间就先监控；已在播放时不能再点中央把它暂停。
            self._log(
                f"同页接管下一个视频：{target.time.current_text()} / "
                f"{target.time.duration_text()}，重新监控播放状态",
                "warning",
            )
            return True
        x, y, found = self._find_center_play_button(frame, target.bounds)
        if not found:
            return False
        # 定位函数返回屏幕坐标，已包含窗口偏移。
        self._log("同页发现未完成视频的播放按钮，点击后重新识别", "warning")
        self._click_screen(x, y, "同页未完成视频播放按钮")
        self._sleep(1.0)
        return True

    @staticmethod
    def _content_signature(frame: Frame) -> np.ndarray:
        h, w = frame.image.shape[:2]
        crop = frame.image[int(h * 0.14):int(h * 0.97), int(w * 0.04):int(w * 0.70)]
        return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (160, 100))

    def _try_next_video_on_page(self, frame: Frame) -> bool:
        """播完后逐屏扫描正文；确认到底且没有待播视频才允许离开小节。"""
        if self.settings.dry_run:
            self._log("[试运行] 视频结束后将扫描同页其余播放器，不执行滚动/点击", "dry")
            self._stop_reason = "试运行完成（同页视频扫描未执行）"
            raise StopAutomation()
        x = self.window.left + int(self.window.width * 0.42)
        y = self.window.top + int(self.window.height * 0.58)
        min_y = self.time_box.y1 if self.time_box else 0
        view = self._scan(frame, track_time=False)
        if view.quiz.detected or view.exam.detected:
            self.completion_handled = False
            self._force_full = True
            return True
        if self._activate_unfinished_video(frame, view, min_y):
            return True
        previous = self._content_signature(frame)
        stable = 0
        for _ in range(32):
            self._check_stop()
            if not self._ensure_foreground():
                raise StopAutomation()
            try:
                self._scroll_screen(x, y, -2)
            except Exception as exc:
                raise NavigationFailed(f"扫描同页视频时滚动失败：{exc}") from exc
            self._sleep(0.8)
            frame = self._grab()
            view = self._scan(frame, track_time=False)
            if view.quiz.detected or view.exam.detected:
                self._reset_video_tracking()
                return True
            # 滚动之后原 time_box 的屏幕纵坐标已经失效。
            # 已结束的视频按各自时长排除；新播放器允许从 0 秒或更低进度开始。
            if self._activate_unfinished_video(frame, view, 0):
                return True
            signature = self._content_signature(frame)
            diff = float(np.mean(cv2.absdiff(signature, previous)))
            stable = stable + 1 if diff < 0.5 else 0
            previous = signature
            if stable >= 2:
                unresolved = [video for video in view.videos if video.completed is False and
                              (video.time is None or not self._is_near_end(video.time))]
                if unresolved:
                    raise NavigationFailed("同页仍有未完成视频，但未能确认播放按钮或时间；已停止，避免漏播后跳节。")
                self._log("正文连续两次滚动无变化，未发现同页待播视频", "info")
                self._page_scan_complete = True
                return False
        raise NavigationFailed("同页视频扫描达到上限，尚未确认正文底部；已停止，避免跳过视频。")

    def _advance(self, reason: str) -> bool:
        if self.navigating:
            return True
        if (not self._browser_reader and not self._page_scan_complete and self.view and self.view.videos
                and not self.view.exam.detected):
            # 启动时已经结束、无时间的已完成任务点等入口也必须先查同页视频。
            if self._try_next_video_on_page(self._grab()):
                return True
        self.navigating = True
        try:
            if not self.settings.auto_next:
                self._log("视频已结束；自动下一节已关闭", "warning")
                self._status("completed", "视频已结束；自动下一节已关闭")
                self._stop_reason = "视频已结束（自动下一节已关闭）"
                return False
            self._log(f"准备进入下一节（{reason}）")
            self._status("navigating", "正在查找下一节…")
            frame = self._grab()
            view = self._scan(frame)
            if view.quiz.detected and not view.exam.detected:
                # 视频上的单题弹窗：直接作答，绝不进入会滚动的整页测验流程
                self._log("检测到视频弹题，直接作答（不滚动）")
                self._handle_quiz(view, frame)
                self.completion_handled = False
                return True
            if view.exam.detected:
                self._log("检测到章节测验页面，开始自动答题")
                self._handle_exam(view, frame)
                frame = self._grab()
                view = self._scan(frame)
            elif view.exam.quiz_tab:
                if not self.settings.auto_quiz:
                    self._stop_reason = "检测到章节测验，但自动答题已关闭；为避免跳过测验而停止"
                    raise NavigationFailed(self._stop_reason)
                current_completed = False
                if view.current_idx is not None and view.sections:
                    current_completed = view.sections[view.current_idx].completed
                elif self.current_key:
                    for row in view.sections:
                        if row.key == self.current_key:
                            current_completed = row.completed
                            break
                if current_completed:
                    self._log(
                        "当前小节右侧目录已打勾（含章节测验），跳过重复测验，直接进入下一节",
                        "success",
                    )
                    self._chapter_quiz_done = True
                else:
                    self._enter_chapter_quiz(view)
                    frame = self._grab()
                    view = self._scan(frame)
            if view.quiz.detected:
                self._handle_quiz(view, frame)
                self.completion_handled = False
                return True
            if view.exam.result and not view.next_button:
                self._scroll_exam(up=False, amount=6)
                self._sleep(1.0)
                frame = self._grab()
                view = self._scan(frame)
            if self._browser_reader:
                snapshot = self._browser_reader.read()
                if not snapshot.complete or not snapshot.page_key:
                    raise NavigationFailed(snapshot.problem or "无法确认整页目录状态")
                if snapshot.videos:
                    return self._accessible_video_tick(snapshot)
                return self._open_accessible_pending(snapshot)
            before_title = view.page_title
            before_key = self.sections[view.current_idx].key if view.current_idx is not None and view.sections else self.current_key
            before_current = view.time.current if view.time else None
            before_duration = self.duration

            target_button = view.next_button
            target_row = None
            target_number: str | None = None
            idx = view.current_idx
            if idx is None and before_key:
                for i, row in enumerate(view.sections):
                    if row.key == before_key:
                        idx = i
                        break
            if idx is not None:
                nxt = pick_next_section(view.sections, idx)
                if nxt is not None:
                    target_row = view.sections[nxt]
                    target_number = target_row.number
            if not target_button and not target_row:
                if self._audit_outline_large(frame, view):
                    self.completion_handled = False
                    return True
                if self.settings.experimental_navigation:
                    frame,view,_ = self._seek_footer()
                    target_button = view.next_button
            if not target_button and not target_row:
                self._status("finished", "已经是最后一节")
                self._log("没有找到下一节，可能已到课程最后一节", "success")
                self._stop_reason = "已到最后一节"
                return False

            attempts = max(1, int(self.settings.max_nav_attempts))
            for attempt in range(1, attempts + 1):
                self._check_stop()
                if attempt == 1 and target_button:
                    self._click_line(target_button, f"下一节按钮（{target_button.text}）")
                elif attempt == 1 and target_row:
                    self._click_line(target_row.line, f"下一节：{target_row.display}")
                elif target_row and target_button:
                    # 第一次点按钮/目录失败时换另一个入口
                    if attempt % 2 == 0:
                        self._click_line(target_row.line, f"重试目录：{target_row.display}")
                    else:
                        self._click_line(target_button, "重试下一节按钮")
                elif target_row:
                    self._click_line(target_row.line, f"重试：{target_row.display}")
                else:
                    self._click_line(target_button, "重试下一节按钮")
                self._status("navigating", f"已点击下一节，等待页面加载（{attempt}/{attempts}）…")
                # 页面切换通常 0.5~1.5 秒；先短等再确认，避免每次白等 5 秒。
                self._sleep(max(0.9, min(1.5, self.settings.nav_wait_seconds)))
                self._scroll_content_top()
                new_frame = self._grab()
                new_view = self._scan(new_frame, track_time=False)
                if self._handle_unfinished_confirm(new_view):
                    self.completion_handled = False
                    return True
                if new_view.quiz.detected:
                    self._handle_quiz(new_view, new_frame)
                    self.completion_handled = False
                    return True
                new_key = self.current_key
                if new_view.current_idx is not None and new_view.sections:
                    new_key = new_view.sections[new_view.current_idx].key
                changed = False
                detail = ""
                if target_number and new_key == target_number:
                    changed, detail = True, f"目录高亮已到 {new_key}"
                elif self._looks_like_intro_page(new_view):
                    # 点击“下一节”后先到学习目标页，也是有效切换；
                    # 后续主循环会自动点学习目标页的“下一节”。
                    changed, detail = True, "进入学习目标页"
                elif new_view.page_title and (
                    not before_title or new_view.page_title != before_title
                ):
                    changed, detail = True, f"页面标题变化：{new_view.page_title}"
                elif new_view.time and before_current is not None:
                    if before_duration and abs(self.duration - before_duration) > 2:
                        changed, detail = True, "视频时长变化"
                    elif new_view.time.current < max(8.0, before_current - 8.0):
                        changed, detail = True, "视频进度重置"
                elif new_view.time and before_current is None:
                    changed, detail = True, "进入新的视频页面"
                elif new_view.current_idx is not None and idx is not None and new_view.current_idx != idx:
                    changed, detail = True, "目录当前项变化"
                if new_view.quiz_entry:
                    self._log("新页面需要先开始答题，点击进入")
                    self._click_line(new_view.quiz_entry, "开始答题")
                    self._sleep(2.0)
                    changed = True
                    detail = "进入测验"
                if changed:
                    self._log(f"已进入下一节（{detail}）", "success")
                    self.sections_finished += 1
                    self.current_key = new_key or target_number
                    self.current_idx = new_view.current_idx if new_view.current_idx is not None else idx + 1 if idx is not None else None
                    self.completion_handled = False
                    self._reset_video_tracking(new_view.time)
                    self.last_full_scan = 0
                    self._force_full = True
                    self._no_time_since = None
                    self._chapter_quiz_done = False
                    self._emit("stats", sections=self.sections_finished, quizzes=self.quizzes_solved)
                    self._status("playing", "已进入下一节")
                    if new_view.time:
                        if self._is_near_end(new_view.time):
                            # 新视频还没加载出时间时不要误判；这里只处理明确的已结束
                            self._sleep(2.0)
                        else:
                            if new_view.task_completed is False:
                                self._log(
                                    "新小节任务点为黄色，自动开始/继续播放",
                                    "warning",
                                )
                            self._ensure_playing()
                    elif self._video_needs_play(new_view):
                        # 新小节是黄色任务点，且播放器时间还没出现：尝试点击中央开始
                        self._try_start_pending_video()
                    return True
                self._log(f"第 {attempt} 次切换后页面似乎未变化，重试…", "warning")
            # “下一节”按钮点不动时，大幅滚动右侧目录找漏掉的橙色小节。
            if self._audit_outline_large(new_frame, new_view):
                self.completion_handled = False
                return True
            self._save_debug(self._grab(), self.view, "nav_failed")
            self._stop_reason = "连续切换下一节失败，请检查右侧目录是否已展开或手动点击。"
            raise NavigationFailed(self._stop_reason)
        finally:
            self.navigating = False

    # ------------------------------------------------------------------ 点击
    def _click_line(self, line: OcrLine, desc: str) -> None:
        x = self.window.left + int((line.x0 + line.x1) / 2)
        y = self.window.top + line.cy
        self._click_screen(x, y, desc)

    def _click_screen(self, x: int, y: int, desc: str) -> None:
        self._last_click_attempted = False
        self._check_stop()
        if not self.window.contains(x, y):
            self._log(f"点击坐标超出目标窗口，已忽略：{desc} ({x},{y})", "warning")
            return
        if self.settings.dry_run:
            self._log(f"[试运行] 将点击：{desc} @ ({x}, {y})", "dry")
            return
        self._require_input_foreground()
        try:
            self._last_click_attempted = True
            self.clicker.click(x, y)
        except MouseInputError as exc:
            self._recover_pointer(exc)
        except Exception as exc:
            self._log(f"鼠标点击异常：{exc}", "error")
            self._stop_reason = f"鼠标点击异常：{exc}"
            raise NavigationFailed(self._stop_reason) from exc
        method = self.clicker.last_method
        before = getattr(self.clicker, "last_before", (-1, -1))
        after = getattr(self.clicker, "last_after", (-1, -1))
        self._log(f"点击：{desc} @ ({x}, {y})；鼠标 {before}->{after}，方式 {method}")
        if self.clicker.last_error:
            self._log(f"鼠标输入告警：{self.clicker.last_error}", "warning")
        self._pointer_failures = 0

    def _scroll_screen(self, x: int, y: int, notches: int) -> None:
        self._check_stop()
        if self.settings.dry_run:
            return
        self._require_input_foreground()
        try:
            self.clicker.scroll(x, y, notches)
            self._pointer_failures = 0
        except MouseInputError as exc:
            self._recover_pointer(exc)

    def _recover_pointer(self, error: MouseInputError) -> None:
        failures = getattr(self, '_pointer_failures', 0) + 1
        self._pointer_failures = failures
        delay = min(10, failures * 2)
        self._log(f"输入定位未确认，已暂停 {delay} 秒后重读页面；不执行旧动作：{error}", "warning")
        self._status('waiting_input', '等待鼠标稳定，重新定位后继续')
        self._sleep(delay)
        self._reset_after_focus_wait()
        raise ForegroundRecheck()

    def _require_input_foreground(self) -> None:
        generation = self._focus_generation
        if not self._ensure_foreground():
            raise StopAutomation()
        if generation != self._focus_generation:
            raise ForegroundRecheck()
        if self._refresh_geometry(force=True):
            self._reset_after_focus_wait()
            raise ForegroundRecheck()

    def _reset_after_focus_wait(self) -> None:
        self._focus_generation += 1
        self._exam_scan_context = None
        progress = getattr(self, '_exam_progress', None)
        if progress:
            progress.model_resume_identity = ''
            progress.model_resume_context = None
            progress.model_wait_count = 0
        self._force_full = True
        self.time_box = None
        self.time_reading = None
        self.duration = 0.0
        self.view = None
        self.quiz_active = self.exam_active = self.navigating = False
        self.last_full_scan = 0
        self._last_popup_probe_at = 0
        self._last_geom_check = 0
        self._pending_writeback_at = None
        self._body_signature = None
        self._action_failures.clear()
        self._refresh_geometry()
        self._status("scanning", "正在重新定位并识别页面", duration=0)

    def _ensure_foreground(self) -> bool:
        if self.settings.dry_run:
            return True
        start = time.monotonic()
        last_notice = -10.0
        warned = False
        while True:
            if self.stop_event.is_set():
                return False
            if not window_exists(self.window.hwnd):
                raise NavigationFailed("目标浏览器窗口已关闭，请重新选择课程窗口")
            if is_foreground(self.window.hwnd):
                if warned:
                    self._log("目标窗口已回到前台，重新识别后继续", "success")
                    self._reset_after_focus_wait()
                return True
            if not warned:
                self._log(f"目标窗口不在前台，当前为{foreground_description()}；已暂停，任务将保留等待恢复", "warning")
                warned = True
            elapsed = time.monotonic() - start
            if elapsed - last_notice >= 10:
                self._status("waiting_focus", f"已暂停 {int(elapsed)} 秒，点“回到课程”或切回浏览器继续", duration=0)
                last_notice = elapsed
            self.stop_event.wait(0.4)
