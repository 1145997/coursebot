"""Collect and refill a single-question exam in bounded, ordered batches."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field, replace


CHOICE_KINDS = frozenset({"单选题", "多选题", "不定项选择题", "判断题"})
TEXT_KINDS = frozenset({"填空题", "简答题", "名词解释", "论述题", "计算题"})


class PagedExamError(RuntimeError):
    """The current exam state is insufficient for a safe transition or edit."""


@dataclass(frozen=True)
class PagedQuestion:
    number: int
    kind: str
    prompt: str
    options: dict[str, str] = field(default_factory=dict)
    selected: tuple[str, ...] | None = None
    text_values: tuple[str, ...] | None = None
    native_id: str = ""
    needs_ocr: bool = False


@dataclass(frozen=True)
class PagedExamPage:
    question: PagedQuestion
    # False indicates a positively identified last question. None is unknown.
    has_next: bool | None
    paper_key: str
    image: object | None = None
    controls: object | None = None


def _text(value: str) -> str:
    return " ".join(value.split())


def _needs_ocr(question: PagedQuestion) -> bool:
    return (question.needs_ocr or not _text(question.prompt)
            or (question.kind in CHOICE_KINDS
                and (len(question.options) < 2 or not all(map(_text, question.options.values())))))


def _identity(question: PagedQuestion) -> tuple:
    return (question.kind, _text(question.prompt),
            tuple(sorted((letter, _text(value)) for letter, value in question.options.items())),
            len(question.text_values) if question.text_values is not None else None)


def _same_question(expected: PagedQuestion, current: PagedQuestion) -> bool:
    return (expected.number == current.number and _identity(expected) == _identity(current)
            and not (expected.native_id and expected.native_id != current.native_id))


def _merge_visible_text(base: PagedQuestion, recovered: PagedQuestion) -> PagedQuestion:
    if (base.number != recovered.number or base.kind != recovered.kind
            or recovered.native_id and base.native_id and recovered.native_id != base.native_id):
        raise PagedExamError(f"第 {base.number} 题截图身份不一致")
    options = recovered.options.copy()
    options.update({letter: value for letter, value in base.options.items() if _text(value)})
    prompt = base.prompt if _text(base.prompt) else recovered.prompt
    if base.needs_ocr and _text(recovered.prompt).startswith(_text(base.prompt)):
        prompt = recovered.prompt
    return replace(base, prompt=prompt, options=options, needs_ocr=False,
                   native_id=base.native_id or recovered.native_id)


def _answer(question: PagedQuestion, answer: object) -> tuple[str, ...]:
    if not isinstance(answer, (tuple, list)) or any(type(item) is not str for item in answer):
        raise PagedExamError(f"第 {question.number} 题答案格式无效")
    if question.kind in CHOICE_KINDS:
        letters = tuple(item.strip().upper() for item in answer)
        if (not letters or len(set(letters)) != len(letters)
                or not set(letters).issubset(question.options)
                or (question.kind in {"单选题", "判断题"} and len(letters) != 1)):
            raise PagedExamError(f"第 {question.number} 题答案与选项不一致")
        return tuple(sorted(letters))
    values = tuple(answer)
    if question.text_values is None or len(values) != len(question.text_values) or not all(item.strip() for item in values):
        raise PagedExamError(f"第 {question.number} 题答案与文本空位不一致")
    return values


def _existing(question: PagedQuestion) -> tuple[str, ...]:
    if question.kind in CHOICE_KINDS:
        if question.selected is None:
            raise PagedExamError(f"第 {question.number} 题原选择状态未确认")
        return _answer(question, question.selected) if question.selected else ()
    if question.kind in TEXT_KINDS and question.text_values:
        if not any(_text(value) for value in question.text_values):
            return ()
        if not all(_text(value) for value in question.text_values):
            raise PagedExamError(f"第 {question.number} 题已有部分文本，保留原内容")
        return _answer(question, question.text_values)
    raise PagedExamError(f"第 {question.number} 题文本输入状态或题型未确认")


def _require_complete(question: PagedQuestion) -> PagedQuestion:
    if question.kind not in CHOICE_KINDS | TEXT_KINDS or _needs_ocr(question):
        raise PagedExamError(f"第 {question.number} 题题干、题型或选项不完整")
    if question.kind in CHOICE_KINDS:
        labels = set(question.options)
        if len(labels) > 16 or labels != {chr(65 + index) for index in range(len(labels))}:
            raise PagedExamError(f"第 {question.number} 题选项编号不连续")
    _existing(question)
    return question


def _wait_ocr(future: Future[PagedQuestion], check_stop: Callable[[], None]) -> PagedQuestion:
    while True:
        check_stop()
        try:
            return future.result(timeout=.15)
        except TimeoutError:
            if future.done():
                return future.result()


def run_paged_exam(
    read_page: Callable[[], PagedExamPage],
    complete_text: Callable[[PagedExamPage], PagedQuestion],
    resolve: Callable[[tuple[PagedQuestion, ...]], Mapping[int, Sequence[str]]],
    go_next: Callable[[PagedExamPage], PagedExamPage],
    go_to: Callable[[PagedExamPage, int], PagedExamPage],
    apply: Callable[[PagedExamPage, tuple[str, ...]], None],
    check_stop: Callable[[], None],
    *,
    batch_size: int = 30,
    ocr_workers: int = 2,
) -> int:
    """Run until the confirmed last page and return the count of new answers."""
    if not 1 <= batch_size <= 30 or not 1 <= ocr_workers <= 4:
        raise ValueError("分页考试批量或 OCR 并发数超出范围")

    def verify(page: PagedExamPage, paper: str, number: int) -> PagedExamPage:
        if (not paper or page.paper_key != paper or type(page.question.number) is not int
                or page.question.number != number or number <= 0):
            raise PagedExamError(f"当前试卷或第 {number} 题切换未确认")
        if type(page.has_next) is not bool:
            raise PagedExamError(f"第 {number} 题翻页状态未确认")
        return page

    def prepare(page: PagedExamPage) -> PagedQuestion:
        if not _needs_ocr(page.question):
            return _require_complete(page.question)
        if page.image is None:
            raise PagedExamError(f"第 {page.question.number} 题缺少 OCR 截图")
        recovered = complete_text(page)
        return _require_complete(_merge_visible_text(page.question, recovered))

    def advance(page: PagedExamPage) -> PagedExamPage:
        check_stop()
        if page.has_next is not True:
            raise PagedExamError(f"第 {page.question.number} 题缺少已确认的下一题入口")
        return verify(go_next(page), paper, page.question.number + 1)

    def prepare_current(page: PagedExamPage) -> PagedQuestion:
        if _needs_ocr(page.question):
            return _wait_ocr(pool.submit(prepare, page), check_stop)
        return prepare(page)

    check_stop()
    page = read_page()
    paper = page.paper_key
    verify(page, paper, page.question.number)
    pool = ThreadPoolExecutor(max_workers=ocr_workers, thread_name_prefix="paged-ocr")
    filled = 0
    try:
        while True:
            questions = {}
            numbers = []
            pending: deque[tuple[int, Future[PagedQuestion]]] = deque()
            for index in range(batch_size):
                check_stop()
                number = page.question.number
                numbers.append(number)
                if _needs_ocr(page.question):
                    pending.append((number, pool.submit(prepare, page)))
                    if len(pending) >= ocr_workers * 2:
                        original_number, future = pending.popleft()
                        questions[original_number] = _wait_ocr(future, check_stop)
                else:
                    questions[number] = prepare(page)
                if not page.has_next or index + 1 == batch_size:
                    break
                page = advance(page)

            for number, future in pending:
                questions[number] = _wait_ocr(future, check_stop)
            existing = {number: _existing(questions[number]) for number in numbers}
            unanswered = tuple(questions[number] for number in numbers if not existing[number])
            answers = {}
            if unanswered:
                check_stop()
                response = resolve(unanswered)
                if (not isinstance(response, Mapping) or any(type(number) is not int for number in response)
                        or response.keys() != {question.number for question in unanswered}):
                    raise PagedExamError("批量答案题号与本批待填题目不一致")
                answers = {question.number: _answer(question, response[question.number]) for question in unanswered}

            if answers:
                check_stop()
                page = verify(read_page(), paper, numbers[-1])
                if len(numbers) > 1:
                    page = verify(go_to(page, numbers[0]), paper, numbers[0])
                for index, number in enumerate(numbers):
                    if index:
                        page = advance(page)
                    current = prepare_current(page)
                    if not _same_question(questions[number], current) or _existing(current) != existing[number]:
                        raise PagedExamError(f"第 {number} 题身份或已有答案已变化，停止回填")
                    if number in answers:
                        check_stop()
                        apply(page, answers[number])
                        page = verify(read_page(), paper, number)
                        verified = prepare_current(page)
                        if not _same_question(current, verified) or _existing(verified) != answers[number]:
                            raise PagedExamError(f"第 {number} 题回填后未读到一致结果")
                        filled += 1

            if not page.has_next:
                return filled
            page = advance(page)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
