"""Read the visible single-question exam layout through UIA or OCR."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import re
from urllib.parse import parse_qs, urlparse

from .accessibility import AccessibleNode
from .capture import Frame
from .ocr import OcrLine


_Rect = tuple[int, int, int, int]
_KINDS = ("不定项选择题", "单选题", "选择题", "多选题", "判断题", "填空题",
          "简答题", "论述题", "名词解释", "计算题")
_KIND_PATTERN = "|".join(_KINDS)
_HEADER = re.compile(
    rf"^\s*(?:第\s*)?([1-9]\d{{0,3}})\s*(?:题|[.．、:：])?\s*[（(【\[]\s*"
    rf"({_KIND_PATTERN})(?:[^）)】\]]*)[）)】\]]\s*"
)
_SECTION = re.compile(rf"^.*?[、.．]\s*({_KIND_PATTERN})\s*[（(]")
_OPTION = re.compile(r"^([A-Z])(?:[.．、:：]\s*|\s+)(.+)$", re.S)
_EXAM_PATH = "/exam-ans/exam/test/reVersionTestStartNew"
_ACTIONS = {"button", "link", "option", "radio", "checkbox", "menuitem"}
_ACTION_KINDS = {"ButtonControl", "HyperlinkControl", "ListItemControl",
                 "RadioButtonControl", "CheckBoxControl", "MenuItemControl"}
_FINAL_ACTIONS = {"交卷", "提交试卷", "提交考试"}
_CARD_LEGEND = {"当前题目", "未作答", "已作答", "已标记", "只看已标记"}
_NEXT = "下一题"
_PREVIOUS = "上一题"
_CHOICE = {"单选题", "多选题", "不定项选择题", "判断题"}


@dataclass(frozen=True)
class PagedTarget:
    bounds: _Rect
    token: str = ""


@dataclass(frozen=True)
class PagedExamView:
    scope: str
    number: int
    kind: str
    prompt: str = ""
    options: dict[str, str] = field(default_factory=dict)
    selected: tuple[str, ...] | None = None
    text_values: tuple[str, ...] | None = None
    option_targets: dict[str, PagedTarget] = field(default_factory=dict)
    text_targets: tuple[PagedTarget, ...] = ()
    next_target: PagedTarget | None = None
    previous_target: PagedTarget | None = None
    card_targets: dict[int, PagedTarget] = field(default_factory=dict)
    has_next: bool | None = None
    crop: _Rect | None = None
    question_id: str = ""

    @property
    def complete_text(self) -> bool:
        if not self.prompt.strip() or not self.kind:
            return False
        if self.kind not in _CHOICE:
            return True
        return (len(self.options) >= 2 and all(text.strip() for text in self.options.values())
                and sorted(self.options) == [chr(65+i) for i in range(len(self.options))]
                and (self.kind != "判断题" or len(self.options) == 2))


@dataclass(frozen=True)
class _Entry:
    text: str
    bounds: _Rect
    target: PagedTarget | None = None
    selected: bool | None = None
    disabled: bool = False

    @property
    def center_y(self) -> int:
        return (self.bounds[1] + self.bounds[3]) // 2


def _clean(text: str) -> str:
    return text.replace("\u200b", "").replace("\xa0", " ").strip()


def _caption(text: str) -> str:
    return "".join(_clean(text).split())


def _kind(label: str) -> str:
    return "单选题" if label == "选择题" else label


def _absolute_viewport(frame: Frame) -> _Rect:
    return frame.left, frame.top, frame.left + frame.width, frame.top + frame.height


def _overlap(a: _Rect, b: _Rect) -> _Rect | None:
    r = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return r if r[2] > r[0] and r[3] > r[1] else None


def _bounds(node: AccessibleNode, viewport: _Rect) -> _Rect | None:
    if node.offscreen is True or node.bounds is None:
        return None
    return _overlap(tuple(round(x) for x in node.bounds), viewport)


def _inside(entry: _Entry, area: _Rect) -> bool:
    x0, y0, x1, y1 = entry.bounds
    return area[0] <= (x0+x1)//2 < area[2] and area[1] <= (y0+y1)//2 < area[3]


def _native_entries(nodes: list[AccessibleNode], viewport: _Rect) -> list[_Entry]:
    entries = []
    for node in nodes:
        rect = _bounds(node, viewport)
        # Group names often concatenate every descendant; keep individual leaves.
        action = node.kind in _ACTION_KINDS or node.role in _ACTIONS or node.focusable is True
        text = _clean(node.label)
        if rect and text and (not node.children or action or _HEADER.match(text)):
            target = PagedTarget(rect, node.token) if action and node.enabled is not False else None
            entries.append(_Entry(text, rect, target, node.selected, node.enabled is False))
    return entries


def _ocr_entries(lines: list[OcrLine], frame: Frame) -> list[_Entry]:
    entries = []
    for line in lines:
        rect = (line.x0+frame.left, line.y0+frame.top, line.x1+frame.left, line.y1+frame.top)
        text = _clean(line.text)
        if line.score >= .45 and text and rect[2] > rect[0] and rect[3] > rect[1]:
            entries.append(_Entry(text, rect, PagedTarget(rect)))
    return entries


def _route(node: AccessibleNode) -> tuple[str, str] | None:
    for value in (node.value, node.name, node.help):
        try:
            parsed = urlparse(value)
            host = (parsed.hostname or "").lower()
        except ValueError:
            continue
        if ((host == "chaoxing.com" or host.endswith(".chaoxing.com"))
                and parsed.path.rstrip("/") == _EXAM_PATH):
            parameters = parse_qs(parsed.query, max_num_fields=128) if parsed.query.count("&") < 128 else {}
            accepted = {"examid", "testid", "workid", "taskid", "paperid", "courseid", "classid", "clazzid"}
            ids = sorted((k.casefold(), v[0]) for k, v in parameters.items()
                         if k.casefold() in accepted and len(v) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{1,96}", v[0]))
            identity = (host, ids, "" if ids or node.name.startswith("http") else node.name)
            scope = hashlib.blake2s(repr(identity).encode(), digest_size=12).hexdigest()
            question_id = next((v[0] for k, v in parameters.items() if k.casefold() in {"questionid", "quesid"}
                                and len(v) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{1,96}", v[0])), "")
            return scope, question_id
    return None


def _card_number(text: str) -> int | None:
    match = re.fullmatch(r"(?:第\s*)?([1-9]\d{0,3})(?:\s*题)?(?:\s*[，,:：]?\s*"
                         r"(?:当前题目|已作答|未作答|已标记))*", text)
    return int(match[1]) if match else None


def _card(entries: list[_Entry]) -> dict[int, PagedTarget]:
    cards: dict[int, PagedTarget] = {}
    conflicts = set()
    for entry in entries:
        number = _card_number(entry.text)
        if number is None or not entry.target:
            continue
        old = cards.get(number)
        if old and not _overlap(old.bounds, entry.target.bounds):
            conflicts.add(number)
        elif not old or (not old.token and entry.target.token):
            cards[number] = entry.target
    return {number: target for number, target in cards.items() if number not in conflicts}


def _filled_blue_card(frame: Frame, bounds: _Rect) -> bool:
    x0, y0, x1, y1 = bounds
    w, h = x1-x0, y1-y0
    if not (10 <= w <= 96 and 10 <= h <= 96 and .55 <= w/h <= 1.8):
        return False
    visible = _overlap(bounds, _absolute_viewport(frame))
    if visible != bounds:
        return False
    inset = max(1, round(min(w, h)*.16))
    image = frame.image[y0+inset-frame.top:y1-inset-frame.top,
                        x0+inset-frame.left:x1-inset-frame.left]
    if not image.size:
        return False
    blue, green, red = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    # The displayed active tile is saturated blue inside, while ordinary
    # numbered tiles have at most a narrow blue border or pale background.
    fill = (blue >= 185) & (green >= 83) & (green <= 195) & (red <= 105)
    return float(fill.mean()) >= .64


def _choose_target(entries: list[_Entry], names: set[str]) -> PagedTarget | None:
    candidates = [entry.target for entry in entries if _caption(entry.text) in names and entry.target]
    if not candidates:
        return None
    first = candidates[0]
    if any(target != first and not _overlap(first.bounds, target.bounds) for target in candidates[1:]):
        return None
    return next((target for target in candidates if target.token), first)


def _looks_like_navigation(text: str) -> bool:
    return _caption(text) in _CARD_LEGEND | _FINAL_ACTIONS | {_NEXT, _PREVIOUS}


def _join_rows(seed: list[str], entries: list[_Entry]) -> str:
    lines = [text for text in seed if text]
    rows: list[list[_Entry]] = []
    for entry in sorted(entries, key=lambda item: (item.center_y, item.bounds[0])):
        if not rows or abs(entry.center_y - rows[-1][0].center_y) > 7:
            rows.append([])
        rows[-1].append(entry)
    for row in rows:
        distinct = []
        for entry in sorted(row, key=lambda item: item.bounds[0]):
            if not any(entry.text == old.text and _overlap(entry.bounds, old.bounds) for old in distinct):
                distinct.append(entry)
        lines.append(" ".join(entry.text for entry in distinct))
    return "\n".join(lines)


def _read_options(entries: list[_Entry], body: _Rect, native: bool):
    candidates: dict[str, list[tuple[_Entry, str]]] = {}
    width = body[2] - body[0]
    for entry in entries:
        if entry.bounds[0] > body[0] + width*.45:
            continue
        match = _OPTION.match(entry.text)
        if match:
            candidates.setdefault(match[1], []).append((entry, _clean(match[2])))
        elif re.fullmatch(r"[A-Z][.．、:]?", entry.text):
            candidates.setdefault(entry.text[0], []).append((entry, ""))
    rows: list[tuple[str, _Entry, str]] = []
    for letter, matches in sorted(candidates.items()):
        if letter != chr(65+len(rows)):
            return {}, {}, None, body[3]
        entry = min((e for e, _ in matches), key=lambda e: (e.bounds[0], not bool(e.target), e.bounds[1]))
        tolerance = max(12, (entry.bounds[3]-entry.bounds[1]) // 2)
        if (any(abs(other.center_y-entry.center_y) > tolerance for other, _ in matches)
                or (rows and (entry.center_y <= rows[-1][1].center_y or
                              abs(entry.bounds[0]-rows[0][1].bounds[0]) > max(28, width*.12)))):
            return {}, {}, None, body[3]
        texts = {t for _, t in matches if t}
        if len(texts) > 1:
            return {}, {}, None, body[3]
        choice = texts.pop() if texts else ""
        sibling_text = [e for e in entries if e.bounds[0] >= entry.bounds[2] - 2
                        and abs(e.center_y-entry.center_y) <= max(9, tolerance)
                        and not _looks_like_navigation(e.text) and e is not entry]
        if not choice:
            choice = _join_rows([], sibling_text).replace("\n", " ")
        same_row = [e for e, _ in matches if abs(e.center_y-entry.center_y) <= tolerance]
        actionable = [e for e in sibling_text if e.target and e.text == choice]
        if len(actionable) == 1:
            same_row.extend(actionable)
        state = {e.selected for e in same_row if e.selected is not None}
        target = entry.target or next((e.target for e in same_row if e.target), None)
        rows.append((letter, replace(entry, selected=next(iter(state)) if len(state) == 1 else None,
                                     target=target), choice))
    if len(rows) < 2:
        return {}, {}, None, body[3]
    options = {letter: text for letter, _, text in rows}
    targets = {letter: entry.target for letter, entry, _ in rows if entry.target}
    selected = (tuple(letter for letter, entry, _ in rows if entry.selected is True)
                if native and all(entry.selected is not None for _, entry, _ in rows) else None)
    return options, targets, selected, rows[0][1].bounds[1]


def _read_layout(frame: Frame, entries: list[_Entry], body: _Rect, card: list[_Entry],
                 scope: str, question_id: str, native: bool) -> PagedExamView | None:
    body_entries = [entry for entry in entries if _inside(entry, body)]
    headers = [(entry, match) for entry in body_entries if (match := _HEADER.match(entry.text))]
    ids = {(int(match[1]), _kind(match[2])) for _, match in headers}
    if len(ids) > 1:
        return None
    header = None
    current = {_card_number(entry.text) for entry in card
               if entry.selected is True or "当前题目" in entry.text}
    current.discard(None)
    current.update(number for number, target in _card(card).items() if _filled_blue_card(frame, target.bounds))
    if headers:
        header, match = min(headers, key=lambda pair: (pair[0].bounds[1], -len(pair[0].text)))
        number, kind = int(match[1]), _kind(match[2])
        first_text = _clean(header.text[match.end():])
    else:
        if len(current) != 1:
            return None
        number = next(iter(current))
        sections = {_kind(match[1]) for entry in body_entries if (match := _SECTION.match(entry.text))}
        kind, first_text = (sections.pop() if len(sections) == 1 else ""), ""
    if current and current != {number}:
        return None

    # Exact navigation captions belong to the footer; option prose is above it.
    floor = body[1] + (body[3]-body[1])*.59
    footer = [entry for entry in body_entries if entry.center_y >= floor]
    next_action = _choose_target(footer, {_NEXT})
    previous = _choose_target(footer, {_PREVIOUS})
    cards = _card(card)
    later_card = any(n > number for n in cards)
    explicit_end = _choose_target(footer, _FINAL_ACTIONS) is not None
    disabled_next = any(_caption(entry.text) == _NEXT and entry.disabled for entry in footer)
    has_next = True if next_action or later_card else False if explicit_end or disabled_next else None

    question_floor = header.bounds[3] - 2 if header else body[1]
    question = [entry for entry in body_entries if question_floor <= entry.bounds[1] < floor
                and entry is not header and _HEADER.match(entry.text) is None]
    options: dict[str, str] = {}
    option_targets: dict[str, PagedTarget] = {}
    selected: tuple[str, ...] | None = None
    first_option = floor
    if kind in _CHOICE:
        options, option_targets, selected, first_option = _read_options(question, body, native)
        card_labels = [entry.text for entry in card if _card_number(entry.text) == number]
        if (selected is None and options and any("未作答" in label for label in card_labels)
                and not any("已作答" in label for label in card_labels)):
            selected = ()
    prompt_lines = [entry for entry in question if entry.bounds[1] < first_option - 2
                    and entry.text not in {"标记", "试题标记"} and _SECTION.match(entry.text) is None
                    and not _looks_like_navigation(entry.text)]
    # When UIA omits the title, OCR must bind the stem to the current number.
    prompt = _join_rows([first_text], prompt_lines) if header else ""
    if kind in _CHOICE and not options:
        prompt = first_text
    crop_bottom = max((entry.bounds[3] for entry in question), default=body[3])
    crop = (body[0]-frame.left, max(body[1], (header.bounds[1]-8 if header else body[1]))-frame.top,
            body[2]-frame.left, min(body[3], max(crop_bottom+20, round(floor)))-frame.top)
    return PagedExamView(scope, number, kind, prompt, options, selected, option_targets=option_targets,
                         next_target=next_action, previous_target=previous, card_targets=cards,
                         has_next=has_next, crop=crop, question_id=question_id)


def _card_start(entries: list[_Entry], viewport: _Rect) -> int | None:
    width = viewport[2]-viewport[0]
    legend = [e for e in entries if _caption(e.text) in _CARD_LEGEND and e.bounds[0] > viewport[0]+width*.4]
    if len({_caption(e.text) for e in legend}) < 2:
        return None
    edge = min(e.bounds[0] for e in legend)
    return max(viewport[0]+round(width*.4), edge-max(18, round(width*.018)))


def _attach_editors(view: PagedExamView, doc: AccessibleNode, nodes: list[AccessibleNode], body: _Rect,
                    entries: list[_Entry]) -> PagedExamView:
    editors = [(node, rect) for node in nodes
               if (node.kind in {"EditControl", "DocumentControl"} or node.role == "textbox")
               and node is not doc and node.enabled is not False and node.read_only is not True
               and node.token and (rect := _bounds(node, body))]
    editors.sort(key=lambda item: (item[1][1], item[1][0]))
    unique = []
    for node, rect in editors:
        if not any(_overlap(rect, previous) for _, previous in unique):
            unique.append((node, rect))
    targets = tuple(PagedTarget(rect, node.token) for node, rect in unique)
    values = (tuple(node.text_value if node.text_pattern else node.value for node, _ in unique)
              if unique and all(node.value_known or node.text_pattern is True for node, _ in unique) else None)
    if unique:
        editor_top = unique[0][1][1]
        names = [entry for entry in entries if entry.bounds[1] < editor_top and _inside(entry, body)]
        heads = [(entry, match) for entry in names if (match := _HEADER.match(entry.text))]
        if heads:
            head, match = min(heads, key=lambda pair: (pair[0].bounds[1], -len(pair[0].text)))
            stem = [entry for entry in names if head.bounds[3] <= entry.bounds[1]
                    and not _looks_like_navigation(entry.text)]
            view = replace(view, prompt=_join_rows([_clean(head.text[match.end():])], stem))
    return replace(view, text_targets=targets, text_values=values)


def read_native_paged_exam(root: AccessibleNode | None, frame: Frame) -> PagedExamView | None:
    if root is None:
        return None
    viewport = _absolute_viewport(frame)
    documents = [node for node in root.walk() if node.offscreen is not True
                 and (node.kind == "DocumentControl" or node.role == "document")]
    matched = [(node, route) for node in documents if (route := _route(node))]
    if len(matched) > 1:
        return None
    doc, route = matched[0] if matched else (None, None)
    if doc is None:
        structural = [node for node in documents if any(
            leaf.automation_id == "tabMarkingLeft" for leaf in node.walk()
        )]
        if len(structural) != 1:
            return None
        doc = structural[0]
    viewport = _bounds(doc, viewport) or viewport
    nodes = list(doc.walk())
    entries = _native_entries(nodes, viewport)
    card_nodes = [node for node in nodes if node.automation_id == "tabMarkingLeft"]
    card_area = _bounds(card_nodes[0], viewport) if len(card_nodes) == 1 else None
    card_edge = card_area[0] if card_area else _card_start(entries, viewport)
    if card_edge is None:
        if not route:
            return None
        # Browser versions without a sidebar rectangle still expose the exam
        # document. Keep the fallback text crop within the left pane.
        card_edge = viewport[0] + round((viewport[2]-viewport[0])*.8)
    if card_edge <= viewport[0] + (viewport[2]-viewport[0])*.38:
        return None
    body = viewport[0], viewport[1], card_edge, viewport[3]
    card = (_native_entries(list(card_nodes[0].walk()), viewport) if len(card_nodes) == 1 else
            [entry for entry in entries if entry.bounds[0] >= card_edge])
    scope, question_id = route or (
        hashlib.blake2s(("exam-structure:" + doc.name).encode(), digest_size=12).hexdigest(), ""
    )
    view = _read_layout(frame, entries, body, card, scope, question_id, native=True)
    if view is None or not (view.next_target or view.previous_target or view.card_targets or view.has_next is False):
        return None
    return _attach_editors(view, doc, nodes, body, entries) if view.kind and view.kind not in _CHOICE else view


def read_ocr_paged_exam(lines: list[OcrLine], frame: Frame,
                        native: PagedExamView | None = None) -> PagedExamView | None:
    viewport = _absolute_viewport(frame)
    entries = _ocr_entries(lines, frame)
    card_edge = _card_start(entries, viewport)
    if card_edge is None and native and native.crop:
        card_edge = frame.left + native.crop[2]
    if card_edge is None:
        return None
    body = viewport[0], viewport[1], card_edge, viewport[3]
    card = [entry for entry in entries if entry.bounds[0] >= card_edge]
    if native is None and len(_card(card)) < 3:
        return None
    view = _read_layout(frame, entries, body, card, native.scope if native else "paged-ocr",
                        native.question_id if native else "", native=False)
    if view is None:
        return native
    if native is None:
        return view if view.next_target or view.previous_target or view.has_next is False else None
    if (view.number != native.number or (view.kind and native.kind and view.kind != native.kind)
            or (view.options and native.options and set(view.options) != set(native.options))):
        return None
    options = {**view.options, **{key: option for key, option in native.options.items() if option}}
    return replace(native, kind=native.kind or view.kind, prompt=native.prompt or view.prompt, options=options,
                   option_targets={**view.option_targets, **native.option_targets},
                   next_target=native.next_target or view.next_target,
                   previous_target=native.previous_target or view.previous_target,
                   card_targets={**view.card_targets, **native.card_targets},
                   has_next=native.has_next if native.has_next is not None else view.has_next)
