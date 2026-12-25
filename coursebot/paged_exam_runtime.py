"""Connect the paginated exam workflow to the desktop worker."""

from __future__ import annotations

import threading
import time
from dataclasses import replace

from .accessibility import AccessibilityActionError
from .ocr import TextOCR
from .paged_exam import PagedExamError, PagedExamPage, PagedQuestion, run_paged_exam
from .paged_exam_view import PagedExamView, PagedTarget, read_native_paged_exam, read_ocr_paged_exam


class _PagedExamRuntime:
    def __init__(self, worker):
        self.worker = worker
        self.reader = worker._browser_reader
        self.ocr_threads = threading.local()
        self.confirmed_page = False

    @staticmethod
    def _question(view: PagedExamView) -> PagedQuestion:
        return PagedQuestion(number=view.number, kind=view.kind, prompt=view.prompt, options=view.options,
                             selected=view.selected, text_values=view.text_values,
                             native_id=view.question_id, needs_ocr=not view.complete_text)

    def _check(self) -> None:
        self.worker._require_input_foreground()

    def _read_page(self) -> PagedExamPage:
        self._check()
        root = self.reader.read_paged_exam_tree()
        frame = self.worker._grab()
        view = read_native_paged_exam(root, frame) if root is not None else None
        if (view is None or not view.kind or view.has_next is None or
                view.has_next and view.next_target is None and view.number + 1 not in view.card_targets):
            # When UIA cannot identify the current page, OCR must establish navigation
            # and the question number before any input.
            view = read_ocr_paged_exam(self.worker.ocr.full(frame.image), frame, view)
        if view is None:
            raise PagedExamError("未确认分页考试题号和导航控件")
        self.confirmed_page = True
        self.worker._emit_preview(frame)
        question = self._question(view)
        return PagedExamPage(question, view.has_next, view.scope, frame if question.needs_ocr else None, controls=view)

    def _complete_text(self, page: PagedExamPage) -> PagedQuestion:
        frame = page.image
        if frame is None:
            raise PagedExamError(f"第 {page.question.number} 题缺少截图")
        ocr = getattr(self.ocr_threads, "engine", None)
        if ocr is None:
            # RapidOCR instances serialize internally, so each worker owns its reader.
            ocr = TextOCR(self.worker.settings.ocr_max_width, check_stop=self.worker._check_stop)
            self.ocr_threads.engine = ocr
        native = page.controls
        if native.crop:
            left, top, right, bottom = native.crop
            crop = frame.image[top:bottom, left:right]
            lines = [replace(line, x0=line.x0+left, y0=line.y0+top, x1=line.x1+left, y1=line.y1+top)
                     for line in ocr.full(crop)]
        else:
            lines = ocr.full(frame.image)
        view = read_ocr_paged_exam(lines, frame, native)
        if not view or view.number != page.question.number or view.scope != page.paper_key:
            raise PagedExamError(f"第 {page.question.number} 题截图无法与当前题匹配")
        return self._question(view)

    def _same_question(self, before: PagedExamPage) -> PagedExamPage:
        after = self._read_page()
        if (after.paper_key != before.paper_key or after.question.number != before.question.number
                or after.question.kind != before.question.kind
                or after.question.native_id != before.question.native_id):
            raise PagedExamError("分页考试题面已变化，停止操作")
        for attribute in ("prompt", "options"):
            old, new = getattr(before.question, attribute), getattr(after.question, attribute)
            if old and old != new:
                raise PagedExamError("分页考试题干或选项已变化，停止操作")
        return after

    def _click(self, target: PagedTarget | None, label: str) -> None:
        self._check()
        if target is None or target.bounds is None:
            raise PagedExamError(f"未定位到{label}")
        x0, y0, x1, y1 = target.bounds
        x, y = round((x0+x1)/2), round((y0+y1)/2)
        if not self.worker.window.contains(x, y):
            raise PagedExamError(f"{label}不可见")
        self.worker._click_screen(x, y, label)

    def _move(self, current: PagedExamPage, target: PagedTarget | None, number: int) -> PagedExamPage:
        if target is None:
            raise PagedExamError(f"找不到前往第 {number} 题的翻页控件")
        self._click(target, f"分页考试切到第 {number} 题")
        expires = time.monotonic() + 8
        while time.monotonic() < expires:
            self.worker._sleep(.25)
            try:
                view = self._read_page()
            except PagedExamError:
                continue
            if view.paper_key != current.paper_key:
                raise PagedExamError("切题后试卷身份发生变化")
            if view.question.number == number:
                return view
            if view.question.number != current.question.number:
                raise PagedExamError(f"切到了第 {view.question.number} 题，预期第 {number} 题")
        raise PagedExamError(f"切题后未确认第 {number} 题")

    def _go_next(self, page: PagedExamPage) -> PagedExamPage:
        current = self._same_question(page)
        number = current.question.number + 1
        target = current.controls.next_target or current.controls.card_targets.get(number)
        return self._move(current, target, number)

    def _go_to(self, page: PagedExamPage, number: int) -> PagedExamPage:
        current = self._same_question(page)
        if current.question.number == number:
            return current
        card = current.controls.card_targets.get(number)
        if card and card.bounds:
            return self._move(current, card, number)
        # An answer-card entry may be outside the visible portion on a long paper.
        while current.question.number > number:
            previous = current.question.number - 1
            target = current.controls.previous_target or current.controls.card_targets.get(previous)
            current = self._move(current, target, previous)
        if current.question.number != number:
            raise PagedExamError(f"答题卡不能直接定位到第 {number} 题")
        return current

    def _apply(self, page: PagedExamPage, answer: tuple[str, ...]) -> None:
        current = self._same_question(page)
        self.worker._status("quiz", f"分页考试正在回填第 {current.question.number} 题")
        if page.question.selected is not None:
            expected = set()
            for letter in answer:
                if current.question.selected is None or set(current.question.selected) != expected:
                    raise PagedExamError("分页考试选项状态已变化")
                self._click(current.controls.option_targets.get(letter), f"分页考试选择 {letter}")
                expected.add(letter)
                current = self._wait_for_value(current, lambda q: q.selected is not None and set(q.selected) == expected)
        else:
            for index, text in enumerate(answer):
                values = current.question.text_values
                targets = current.controls.text_targets
                if values is None or index >= len(values) or index >= len(targets) or values[index] != "":
                    raise PagedExamError("分页考试空位未确认或已有内容")
                self._check()
                try:
                    self.reader.fill_empty_paged_field(targets[index].token, text)
                except AccessibilityActionError as exc:
                    raise PagedExamError(str(exc)) from exc
                current = self._wait_for_value(current, lambda q: q.text_values is not None and
                                               index < len(q.text_values) and q.text_values[index] == text)

    def _wait_for_value(self, current, accepted) -> PagedExamPage:
        for _ in range(3):
            self.worker._sleep(.15)
            after = self._same_question(current)
            if accepted(after.question):
                return after
        raise PagedExamError(f"第 {current.question.number} 题回填后未能核验")

    def _resolve(self, questions) -> dict[int, list[str]]:
        self.worker._status("quiz", f"分页考试正在获取 {len(questions)} 题的答案")
        records = [{"number": q.number, "kind": q.kind, "prompt": q.prompt, "options": q.options,
                    "blank_count": len(q.text_values or ())} for q in questions]
        return self.worker.llm.solve_paged_batch(records)

    def run(self) -> int:
        return run_paged_exam(self._read_page, self._complete_text, self._resolve, self._go_next,
                              self._go_to, self._apply, self._check)


def run_paged_exam_worker(worker) -> str:
    from .automation import ForegroundRecheck, NavigationFailed

    runtime = None
    try:
        worker._prepare_window_capture()
        worker._browser_reader = worker._new_browser_reader()
        runtime = _PagedExamRuntime(worker)
        if worker.settings.dry_run:
            page = runtime._read_page()
            question = runtime._complete_text(page) if page.question.needs_ocr else page.question
            return f"试运行已识别第 {question.number} 题（{question.kind}）"
        worker._status("quiz", "分页考试正在采集，最多每批 30 题")
        filled = runtime.run()
        return f"分页考试已回填 {filled} 题，请核对答题卡后自行交卷"
    except ForegroundRecheck as exc:
        raise NavigationFailed("分页考试窗口或输入状态变化，已停止，请确认页面后重新开始") from exc
    except PagedExamError as exc:
        if runtime is not None and runtime.confirmed_page:
            raise
        raise NavigationFailed(f"未能识别可处理的分页考试：{exc}") from exc
