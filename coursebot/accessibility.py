"""通过 Windows 浏览器可访问性树读取整页，而不是只数可见截图。

UIA 失效/截断时明确返回不完整，绝不把部分可见节点当成全部视频。
所有 COM 对象均在使用它们的工作线程创建和释放。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse
import math
import hashlib
import json

from .course_state import CourseSnapshot, CourseVideo, CourseDocument, DocumentPage, PendingChapter, VideoTab
from .vision import parse_time_text


class AccessibilityActionError(RuntimeError):
    """控件移动或失效后必须重新读取，再按当前状态决定操作。"""

    def __init__(self, message, *, diagnostic=None):
        super().__init__(message)
        self.diagnostic = diagnostic


def native_selection_state(kind: str, role: str, selected, toggle=None, toggle_available=False) -> bool | None:
    """CheckBox uses ToggleState; SelectionItem's unsupported default is not Off."""
    if kind == 'CheckBoxControl' or role == 'checkbox':
        if toggle_available is True or toggle_available == 1:
            if isinstance(toggle,(bool,int)) and toggle in (0,1):
                return bool(toggle)
        return None
    return bool(selected) if isinstance(selected,(bool,int)) else None


@dataclass
class AccessibleNode:
    name: str = ""
    help: str = ""
    automation_id: str = ""
    role: str = ""
    kind: str = ""
    value: str = ""
    token: str = ""
    children: list[AccessibleNode] = field(default_factory=list)
    selected: bool | None = None
    bounds: tuple[float, float, float, float] | None = None
    offscreen: bool | None = None
    enabled: bool | None = None
    value_known: bool = False
    value_pattern: bool | None = None
    read_only: bool | None = None
    text_pattern: bool | None = None
    text_value: str = ''
    focusable: bool | None = None

    @property
    def label(self) -> str:
        return self.name or self.help

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


def is_player(node: AccessibleNode) -> bool:
    return (node.label == "视频播放器" or node.automation_id == "video" or
            (node.kind == "DocumentControl" and
             any("/ananas/modules/video/" in value for value in (node.value, node.name))))


def is_embedded_video_file_card(node: AccessibleNode) -> bool:
    """正文中紧凑的视频文件附件卡不是可播放的任务视频播放器。

    超星富文本里的本地视频附件可能沿用 ananas/video 外壳，但只渲染为
    一行文件名和大小，没有播放/暂停控件与时间读数。真实播放器（含尚未
    加载控件的离屏播放器）不会同时满足无控件且高度很小、宽高比超过 4:1。
    """
    if not is_player(node):
        return False
    inside = list(node.walk())
    buttons = {item.label.strip() for item in inside
               if item.kind == "ButtonControl" or item.role == "button"}
    if buttons & {"暂停", "暂停视频", "Pause", "播放视频", "播放", "Play",
                  "重新播放", "重播", "Replay"}:
        return False
    raw = " ".join(item.label for item in inside if item.label)
    if parse_time_text(raw):
        return False
    if any(cue in raw for cue in ("下载中途失败", "尝试其他线路", "视频加载失败")):
        return False
    bounds = node.bounds
    if not bounds:
        return False
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    return height > 0 and height <= 240 and width >= height * 4


def task_status(node: AccessibleNode) -> bool | None:
    states = set()
    for value in (node.name, node.help):
        text = re.sub(r"\s+", "", value)
        if text in {"任务点未完成", "未完成任务点"}:
            states.add(False)
        if text in {"任务点已完成", "已完成任务点"}:
            states.add(True)
    return states.pop() if len(states) == 1 else None


def is_task_marker(node: AccessibleNode) -> bool:
    return any(re.sub(r"\s+", "", value) in
        {"任务点", "任务点未完成", "未完成任务点", "任务点已完成", "已完成任务点", "任务点状态未知"}
        for value in (node.name, node.help))


def page_identity(root: AccessibleNode) -> str:
    base = ""
    card = ""
    for node in root.walk():
        if node.kind != "DocumentControl":
            continue
        for candidate in (node.value, node.name, node.help):
            parsed = urlparse(candidate)
            if not parsed.hostname or not (parsed.hostname == "chaoxing.com" or parsed.hostname.endswith(".chaoxing.com")):
                continue
            query = parse_qs(parsed.query)
            chapter = query.get("chapterId") or query.get("knowledgeid")
            course = query.get("courseId") or query.get("courseid")
            if chapter and course:
                # 身份键只保留章节和课程编号，不存储 enc 等登录参数。
                if not base:
                    base = f"{course[0]}:{chapter[0]}"
                if "num" in query and f"{course[0]}:{chapter[0]}" == base:
                    card = query["num"][0]
    return f"{base}@{card}" if base and card else base


_PAGED_EXAM_PATH = "/exam-ans/exam/test/reVersionTestStartNew"
_PAGED_EXAM_PROBLEM = "当前活动页是考试页面；自动学习未操作试卷，请切回课程学习页或使用“开始分页考试”"
_BROWSER_ERROR_PREFIX = "当前活动页是浏览器错误页"
_BROWSER_ERROR_HEADINGS = (
    "此页存在问题", "此网页出现问题", "此页面存在问题", "页面崩溃", "网页崩溃",
    "Aw, Snap!", "This page isn't working", "This page has a problem",
    "This page is having a problem", "This site can't be reached",
    "This site can’t be reached", "无法访问此网站", "无法访问此页面",
    "网页无法访问", "找不到网页",
)
_BROWSER_ERROR_URL_SCHEMES = frozenset({"chrome-error", "edge-error", "brave-error", "opera-error"})
_BROWSER_ERROR_CODE_LABELS = ("错误代码", "錯誤代碼", "error code")
_BROWSER_ERROR_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(STATUS_[A-Z0-9_]{3,40}|SIGSEGV|SIGILL|SIGABRT|SIGBUS)(?![A-Za-z0-9_])"
)


def _browser_error_url(node: AccessibleNode) -> bool:
    for candidate in (node.value, node.name, node.help):
        text = (candidate or "").strip()
        if not text:
            continue
        try:
            parsed = urlparse(text)
        except ValueError:
            continue
        scheme = (parsed.scheme or "").lower()
        if scheme in _BROWSER_ERROR_URL_SCHEMES:
            return True
        if scheme in {"chrome", "edge", "brave", "opera"}:
            target = (parsed.netloc or parsed.path).strip("/").lower()
            if target in {"network-error", "dino", "crash"}:
                return True
        if scheme == "about" and (parsed.path or "").lower().startswith("neterror"):
            return True
    return False


def browser_error_details(node: AccessibleNode) -> tuple[bool, str]:
    """识别 Chromium/Edge 崩溃或加载失败页；不读取课程凭证或任意页面正文。"""
    if node.kind != "DocumentControl" or page_identity(node):
        return False, ""
    labels = [item.label.strip() for item in node.walk() if item.label and item.label.strip()]
    joined = " ".join(labels)
    folded = joined.casefold()
    compact = re.sub(r"\s+", "", folded)
    heading = any(re.sub(r"\s+", "", cue.casefold()) in compact for cue in _BROWSER_ERROR_HEADINGS)
    code = ""
    if "outofmemory" in compact:
        code = "Out of Memory"
    else:
        match = _BROWSER_ERROR_CODE_RE.search(joined)
        if match:
            code = match.group(1).upper()
    has_code_label = any(re.sub(r"\s+", "", cue.casefold()) in compact
                         for cue in _BROWSER_ERROR_CODE_LABELS)
    if _browser_error_url(node) or heading or (has_code_label and code):
        return True, code
    return False, ""


def browser_error_problem(code: str = "") -> str:
    detail = f"（错误代码：{code}）" if code else ""
    return f"{_BROWSER_ERROR_PREFIX}{detail}；请刷新或重新打开课程页后再继续"


def is_paged_exam_document(node: AccessibleNode) -> bool:
    """只按超星考试页路径识别，不读取题目、答案或登录参数。"""
    if node.kind != "DocumentControl":
        return False
    for value in (node.value, node.name, node.help):
        try:
            parsed = urlparse(value)
            host = (parsed.hostname or "").lower()
        except ValueError:
            continue
        if ((host == "chaoxing.com" or host.endswith(".chaoxing.com"))
                and parsed.path.rstrip("/") == _PAGED_EXAM_PATH):
            return True
    return False


def select_course_document(root: AccessibleNode) -> AccessibleNode | None:
    """优先识别课程 URL，不依赖浏览器为文档设置的精确标题。"""
    documents = [node for node in root.walk() if node.kind == "DocumentControl"]
    for node in documents:
        for value in (node.value, node.name, node.help):
            parsed = urlparse(value)
            if "/studentstudy" in parsed.path and page_identity(AccessibleNode(kind="DocumentControl", value=value)):
                return node
    for node in documents:
        if "学生学习页面" in node.label and page_identity(node):
            return node
    for node in documents:
        if page_identity(node) and any(child.automation_id.startswith("cur") for child in node.walk()):
            return node
    return None


def cached_bounds(value) -> tuple[float, float, float, float] | None:
    """UIA 属性数组为 x/y/width/height；对外统一成 left/top/right/bottom。"""
    try:
        if all(hasattr(value, key) for key in ("left", "top", "right", "bottom")):
            bounds = tuple(float(getattr(value,key)) for key in ("left","top","right","bottom"))
        elif isinstance(value,(tuple,list)) and len(value) == 4:
            x,y,w,h = map(float,value)
            bounds = (x,y,x+w,y+h)
        else:
            return None
        return bounds if all(math.isfinite(n) for n in bounds) and bounds[2]>bounds[0] and bounds[3]>bounds[1] else None
    except (TypeError,ValueError):
        return None


def footer_candidates(root: AccessibleNode) -> list[AccessibleNode]:
    result = []
    def visit(node, blocked=False):
        parsed = urlparse(node.value or node.name) if node.kind == 'DocumentControl' else None
        blocked = (blocked or is_player(node) or node.automation_id.startswith("cur") or
                   node.automation_id in {"coursetree","chapterList","prev_tab"} or
                   bool(parsed and any(part in parsed.path for part in
                        ('/work/','/quiz/','/exam/','/ananas/modules/pdf/'))))
        if blocked:
            return
        label = re.sub(r"\s+", "", node.label)
        interactive = node.kind in {"ButtonControl","HyperlinkControl"} or node.role in {"button","link"}
        known_id = node.automation_id.lower() in {"next","nextchapter","nextpage","nextbtn"}
        if label in {"下一节","下一页"} and node.token and (interactive or known_id):
            result.append(node)
            return  # 不重复登记按钮内同名的文字节点。
        for child in node.children:
            visit(child,blocked)
    visit(root)
    # 多个不同入口时不能猜；由诊断报告候选，正文滚动后再复核。
    return result


def _document_bounds(value) -> tuple[float, float, float, float] | None:
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(not isinstance(n, (int, float)) or isinstance(n, bool) or not math.isfinite(n) for n in value)):
        return None
    result = tuple(float(n) for n in value)
    return result if result[2] > result[0] and result[3] > result[1] else None


def _document_path(node: AccessibleNode) -> str:
    return urlparse(node.value or node.name).path if node.kind == 'DocumentControl' else ''


def _document_inventory(main: AccessibleNode, page_key: str, complete: bool) -> list[CourseDocument]:
    """只接受正文附件中的 PDF 阅读器；异常结构保留文档身份，禁止退回图片导览。"""
    if main.automation_id != 'mainid':
        return []
    documents = []
    seen = set()
    for card in (node for node in main.walk() if node.automation_id == 'pageDiv'):
        modules = [node for node in card.walk() if _document_path(node).startswith('/ananas/modules/pdf/')]
        for module in modules:
            if id(module) in seen:
                continue
            seen.add(id(module))
            problems = []
            containers = [node for node in module.walk() if node.automation_id == 'docContainer']
            pans = [node for node in containers[0].walk() if node.automation_id == 'panView'] if len(containers) == 1 else []
            readers = [node for node in pans[0].walk() if node is not pans[0]
                       and _document_path(node) and not _document_path(node).startswith('/ananas/modules/pdf/')] if len(pans) == 1 else []
            reader = readers[0] if len(readers) == 1 else None
            viewport = _document_bounds(reader.bounds) if reader else None
            if reader is None or viewport is None or not reader.token:
                problems.append('文档内层阅读视口未完整确认')
            page_nodes = [node for node in reader.walk() if node.automation_id.startswith('anchor')] if reader else []
            pages = []
            for node in page_nodes:
                match = re.fullmatch(r'anchor([1-9]\d*)', node.automation_id)
                bounds = _document_bounds(node.bounds)
                if match is None or bounds is None:
                    problems.append('文档页号或页面边界无效')
                    continue
                has_image = any((child.role == 'img' or child.kind == 'ImageControl')
                    and _document_bounds(child.bounds) is not None for child in node.walk() if child is not node)
                pages.append(DocumentPage(int(match.group(1)), bounds, has_image))
            pages.sort(key=lambda page: page.number)
            if not pages or [page.number for page in pages] != list(range(1, len(pages)+1)):
                problems.append('文档页面尚未形成从1开始的连续页号')
            if not complete:
                problems.append('文档所在整页清单不完整')
            # 只读取唯一资源附件外壳上的任务标记，不读取 PDF 正文同名文字。
            attachment = next((child for child in card.children if any(node is module for node in child.walk())), card)
            owned_modules = [node for node in attachment.walk()
                             if _document_path(node).startswith('/ananas/modules/') or is_player(node)]
            statuses = []
            if len(owned_modules) == 1:
                def collect_markers(node):
                    if node is module:
                        return
                    if is_task_marker(node):
                        statuses.append(task_status(node))
                    for child in node.children:
                        collect_markers(child)
                collect_markers(attachment)
            status = statuses[0] if statuses and len(set(statuses)) == 1 else None
            if True in statuses and False in statuses:
                problems.append('文档附件任务状态缺失或冲突')
            resource_path = _document_path(reader) if reader else _document_path(module)
            order = len(documents) + 1
            documents.append(CourseDocument(key=f'{page_key}:document:{order}:{resource_path}', order=order,
                viewport_token=reader.token if reader else '', viewport_bounds=viewport,
                viewport_offscreen=reader.offscreen if reader else None, pages=tuple(pages),
                completed=status if complete else None, problem='；'.join(dict.fromkeys(problems))))
    return documents


_QUESTION_KIND_RE = re.compile(r'[【\[]?(单选题|多选题|判断题|填空题|简答题)[】\]]?')
_TEXT_QUESTION_KINDS = {'填空题', '简答题'}
_CASE_KIND_RE = re.compile(r'[【\[]共用案例题[】\]]')
_CASE_CHILD_RE = re.compile(r'[(（]([1-9]\d{0,2})[)）]\s*[\[【](单选题|多选题|判断题)[\]】]')


def _exam_top_groups(main: AccessibleNode) -> list[AccessibleNode]:
    groups = []
    def visit(node):
        if re.fullmatch(r'question\d+', node.automation_id):
            groups.append(node)
            return
        for child in node.children:
            visit(child)
    visit(main)
    return groups


def _case_choice_rows(area: AccessibleNode) -> list[dict] | None:
    """案例子题暴露的是 listitem；只登记真实字母及其祖先控件几何。"""
    if area.role != 'list' or not 2 <= len(area.children) <= 8:
        return None
    rows = []
    for order, row in enumerate(area.children):
        if row.role != 'listitem' or row.enabled is False or not row.token or not _document_bounds(row.bounds):
            return None
        letters = [node for node in row.walk() if re.fullmatch(r'[A-H]', node.label.strip())]
        expected_letter = chr(65 + order)
        if not letters or any(node.label.strip() != expected_letter for node in letters):
            return None
        # 选中后控件组可能聚合出与其子文字相同的字母。只接受同一祖先链，
        # 独立分支上的重复标记仍无法证明选项归属。
        letter = letters[-1]
        if any(not any(descendant is letter for descendant in node.walk()) for node in letters[:-1]):
            return None
        candidates = [node.bounds for node in row.walk() if node is not row and _document_bounds(node.bounds)
            and any(part is letter for part in node.walk())
            and abs(node.bounds[0]-row.bounds[0]) < 5
            and 8 < node.bounds[2]-node.bounds[0] < 100
            and .65 < (node.bounds[2]-node.bounds[0])/(node.bounds[3]-node.bounds[1]) < 1.5]
        if not candidates or not _inside_bounds(row.bounds, area.bounds):
            return None
        control = min(candidates, key=lambda box: abs((box[2]-box[0])/(box[3]-box[1])-1))
        if not _inside_bounds(control, row.bounds):
            return None
        # listitem SelectionItem=False 并不证明实际复选框未选。
        rows.append(dict(letter=letter.label.strip(), token=row.token, bounds=row.bounds,
            control_bounds=control, selected=None, offscreen=row.offscreen, enabled=row.enabled))
    if any(a['bounds'][1] >= b['bounds'][1] or a['bounds'][3] > b['bounds'][1]+2
           for a, b in zip(rows, rows[1:])):
        return None
    return rows


def _inside_bounds(inner, outer) -> bool:
    return bool(_document_bounds(inner) and _document_bounds(outer)
        and outer[0] <= inner[0] < inner[2] <= outer[2]
        and outer[1] <= inner[1] < inner[3] <= outer[3])


def _case_question_groups(group: AccessibleNode, parent_number: str) -> list[dict] | None:
    """只接受已观察到的 header/stem/list 同父兄弟结构，不合并相邻子题。"""
    children = group.children
    headers = [(i, _CASE_CHILD_RE.fullmatch(node.label.strip())) for i, node in enumerate(children)
        if re.match(r'^[(（]\d+[)）]\s*[\[【]', node.label.strip())]
    if (not _document_bounds(group.bounds) or group.enabled is False or not headers
            or any(match is None for _, match in headers)
            or [match.group(1) for _, match in headers] != [str(i) for i in range(1, len(headers)+1)]):
        return None
    first = headers[0][0]
    if first != 2 or len(children[0].children) != 1 or children[0].children[0].label.strip() != parent_number:
        return None
    context = children[1]
    context_nodes = list(context.walk())
    if (sum(bool(_CASE_KIND_RE.fullmatch(node.label.strip())) for node in context_nodes) != 1
            or not _inside_bounds(context.bounds, group.bounds)):
        return None
    pieces = [node.label.strip() for node in context_nodes
        if node.kind == 'TextControl' and node.label.strip()
        and not _CASE_KIND_RE.fullmatch(node.label.strip())]
    parent_context = '\n'.join(dict.fromkeys(pieces))
    if not parent_context:
        return None
    entries, review_shapes = [], []
    for order, (index, match) in enumerate(headers):
        end = headers[order+1][0] if order+1 < len(headers) else len(children)
        segment = children[index:end]
        if len(segment) < 3:
            return None
        header, stem, area, *tail = segment
        if (header.enabled is False or stem.enabled is False or not header.token
                or not _inside_bounds(header.bounds, group.bounds)
                or not _inside_bounds(stem.bounds, group.bounds)
                or not _inside_bounds(area.bounds, group.bounds)
                or header.bounds[3] > stem.bounds[1] or stem.bounds[3] > area.bounds[1]+2
                or not any(node.kind == 'TextControl' and node.label.strip() for node in stem.walk())):
            return None
        rows = _case_choice_rows(area)
        if rows is None or match.group(2) == '判断题' and len(rows) != 2:
            return None
        review = [node for child in tail for node in child.walk()
            if re.fullmatch(r'我的答案\s*[:：]?', node.label.strip())]
        if (tail and (len(tail) != 1 or len(review) != 1 or any(not _inside_bounds(node.bounds, group.bounds)
                or node.bounds[1] < area.bounds[3] for node in tail))):
            return None
        if tail:
            def anchor_path(node):
                if node is review[0]:
                    return ((node.role, node.kind),)
                paths = [path for child in node.children if (path := anchor_path(child))]
                return ((node.role, node.kind),)+paths[0] if len(paths) == 1 else ()
            review_shapes.append(anchor_path(tail[0]))
        else:
            review_shapes.append(None)
        bottom = max(node.bounds[3] for node in segment if node.bounds)
        if review and (not _inside_bounds(review[0].bounds, (group.bounds[0], area.bounds[3], group.bounds[2], bottom))):
            return None
        if order+1 < len(headers) and bottom > children[headers[order+1][0]].bounds[1]:
            return None
        review_region = None
        if review:
            # CSS 的答案行 wrapper 只高一行，批改图标可真实溢出 wrapper；
            # 归属上限来自下一叶标题/末叶父容器，不用任意像素 padding 扩张。
            bottom = children[headers[order+1][0]].bounds[1] if order+1 < len(headers) else group.bounds[3]
            review_region = (group.bounds[0], area.bounds[3], group.bounds[2], bottom)
            if not _document_bounds(review_region) or any(node.bounds
                    and not _inside_bounds(node.bounds, review_region)
                    for child in tail for node in child.walk()):
                return None
        child_number = match.group(1)
        entries.append(dict(number=f'{parent_number}.{child_number}', kind=match.group(2),
            key=f'{group.automation_id}/sub/{child_number}', header_token=header.token,
            parent_number=parent_number, child_number=child_number,
            question_path=(parent_number, child_number), parent_key=group.automation_id,
            parent_context=parent_context, case_context_bounds=context.bounds,
            case_structure_complete=True,
            bounds=(group.bounds[0], header.bounds[1], group.bounds[2], bottom),
            stem_bounds=(min(header.bounds[0], stem.bounds[0]), header.bounds[1],
                max(header.bounds[2], stem.bounds[2]), stem.bounds[3]),
            type_bounds=header.bounds, option_bounds=area.bounds,
            review_bounds=review[0].bounds if review else None,
            review_region_bounds=review_region, choices=rows))
    # 末叶之后可能是父题总体反馈。只有各叶都具备同构的独立局部答案卡，
    # 才登记批改归属；不把末尾唯一父级答案/评分借给最后一个子题。
    if any(review_shapes) and (not all(review_shapes) or len(set(review_shapes)) != 1):
        return None
    return entries


def _extend_exam_case_inventory(main: AccessibleNode, snapshot: CourseSnapshot) -> None:
    groups = _exam_top_groups(main)
    compound = any(_CASE_KIND_RE.fullmatch(node.label.strip())
        or any(re.match(r'^[(（]\d+[)）]\s*[\[【]', child.label.strip()) for child in group.children)
        for group in groups for node in group.walk())
    totals = [int(match.group(1)) for node in main.walk()
        if (match := re.fullmatch(r'题量\s*[:：]\s*([1-9]\d{0,2})', node.label.strip()))]
    valid = bool(snapshot.complete and len(totals) == 1 and len(groups) == totals[0]
        and len({group.automation_id for group in groups}) == len(groups))
    expected, cases, numbers = [], [], []
    for group in groups:
        direct = [part.label.strip() for child in group.children[:2] for part in child.walk()
            if re.fullmatch(r'[1-9]\d{0,2}', part.label.strip())]
        if len(direct) != 1 or any(re.fullmatch(r'question\d+', node.automation_id)
                for node in list(group.walk())[1:]):
            valid = False
            continue
        number = direct[0]
        numbers.append(number)
        is_case = any(_CASE_KIND_RE.fullmatch(node.label.strip()) for node in group.walk())
        if is_case:
            entries = _case_question_groups(group, number)
            if entries is None:
                valid = False
                continue
            cases.extend(entries)
            expected.extend(entry['number'] for entry in entries)
        else:
            if any(re.match(r'^[(（]\d+[)）]\s*[\[【]', child.label.strip()) for child in group.children):
                valid = False
                continue
            entries = [entry for entry in snapshot.quiz_question_controls
                if entry['key'] == group.automation_id and entry['number'] == number]
            if len(entries) != 1:
                valid = False
                continue
            expected.append(number)
    if numbers != [str(i) for i in range(1, len(groups)+1)] or len(set(expected)) != len(expected):
        valid = False
    snapshot.diagnostics.update(exam_compound_detected=compound,
        exam_top_level_total=totals[0] if len(totals) == 1 else None,
        exam_structure_complete=valid,
        exam_expected_question_keys=expected if valid else [])
    if valid:
        for entry in cases:
            entry.update(parent_count=len(groups), leaf_count=len(expected))
        snapshot.quiz_question_controls.extend(cases)


def _is_text_input(node: AccessibleNode) -> bool:
    return node.kind == 'EditControl' or node.role.lower() in {'textbox', 'textarea'}


def _is_ueditor_document(node: AccessibleNode) -> bool:
    return (node.kind == 'DocumentControl' and node.role.lower() == 'document'
            and re.fullmatch(r'ueditor_\d+', node.automation_id) is not None)


def _ueditor_value(pattern) -> str:
    text = pattern.DocumentRange.GetText(-1)
    if not isinstance(text, str) or len(text) > 20002:
        raise AccessibilityActionError('编辑器文本值未完整读取')
    # TextPattern 常在段尾附一个换行；保留正文中的换行和空格。
    if text.endswith('\r\n'):
        return text[:-2]
    return text[:-1] if text.endswith(('\r', '\n')) else text


def _read_ueditor_state(node: AccessibleNode, control, auto) -> None:
    if not _is_ueditor_document(node):
        return
    node.value_known = False
    node.text_pattern = False
    focusable = getattr(control, 'IsKeyboardFocusable', None)
    node.focusable = focusable if isinstance(focusable, bool) else None
    try:
        pattern_id = getattr(auto.PatternId, 'TextPattern', None)
        pattern = control.GetPattern(pattern_id) if pattern_id is not None else None
        if pattern is None:
            return
        node.text_pattern = True
        node.text_value = _ueditor_value(pattern)
        node.value_known = True
        try:
            readonly = pattern.DocumentRange.GetAttributeValue(40015)
            node.read_only = readonly if isinstance(readonly, bool) else None
        except Exception:
            node.read_only = None
    except Exception:
        node.value_known = False


def _question_text_fields(group: AccessibleNode, number: str, kind: str,
                          stem_node: AccessibleNode | None, page_key: str) -> dict:
    """只登记本题真正的编辑控件；正文、空号与控件必须形成完整的一组。"""
    fields = []
    def visit(node, ancestors=()):
        if node is not group and re.fullmatch(r'question\d+', node.automation_id):
            return
        if _is_text_input(node):
            fields.append((node, 'value', node))
            return  # 不重复登记编辑器内部的同名文本/嵌套文本框。
        if _is_ueditor_document(node) and len(ancestors) >= 3:
            holder, shell, row = ancestors[-1], ancestors[-2], ancestors[-3]
            match = re.fullmatch(r'edui(\d+)_iframeholder', holder.automation_id)
            if match and shell.automation_id == f'edui{match.group(1)}':
                labels = [part for child in row.children if child is not shell for part in child.walk()
                    if re.fullmatch(r'第\s*[1-9]\d*\s*空\s*[:：]?', part.label.strip())]
                fields.append((node, 'ueditor', labels[0] if len(labels) == 1 else None))
                return
        for child in node.children:
            visit(child, ancestors+(node,))
    visit(group)
    pieces = []
    if stem_node is not None:
        for node in stem_node.walk():
            text = node.label.strip()
            if text and not _is_text_input(node) and (
                    node.kind == 'TextControl' or not node.children):
                if text not in pieces:
                    pieces.append(text)
    stem_text = '\n'.join(pieces)
    body_pieces = [text for text in pieces if not _QUESTION_KIND_RE.fullmatch(text)
                   and text != number]
    problems = []
    read_problems = []
    if _document_bounds(group.bounds) is None or stem_node is not None and _document_bounds(stem_node.bounds) is None:
        problems.append('文本题容器或题干边界无效')
    if stem_node is None or not body_pieces:
        problems.append('文本题完整题干尚未确认')
    if not fields:
        problems.append('文本题未提供实际编辑控件')
    entries = []
    for order, (node, mode, label_node) in enumerate(fields, 1):
        label = label_node.label if label_node else ''
        match = re.search(r'第\s*([1-9]\d*)\s*空', label)
        index = int(match.group(1)) if match else 1 if len(fields) == 1 else None
        if mode == 'ueditor' and label_node is None:
            problems.append('编辑器未与本题唯一第N空标签绑定')
        if index is None:
            problems.append('多个空缺少明确的第N空标签')
        bounds = _document_bounds(node.bounds)
        if not node.token or bounds is None:
            problems.append('文本控件令牌或边界不完整')
        if (bounds and group.bounds and not (
                group.bounds[0] <= bounds[0] < bounds[2] <= group.bounds[2]
                and group.bounds[1] <= bounds[1] < bounds[3] <= group.bounds[3])):
            problems.append('文本控件超出所属题目容器')
        if not node.value_known:
            read_problems.append('文本控件当前值未确认')
        if mode == 'value' and node.value_pattern is not True:
            read_problems.append('文本控件未提供可用ValuePattern')
        if mode == 'ueditor' and node.text_pattern is not True:
            read_problems.append('编辑器未提供可读TextPattern')
        entries.append(dict(index=index, label=label, label_token=label_node.token if label_node else '', mode=mode,
            automation_id=node.automation_id, token=node.token, value=node.text_value if mode == 'ueditor' else node.value,
            value_known=node.value_known, bounds=bounds, offscreen=node.offscreen,
            enabled=node.enabled, read_only=node.read_only, value_pattern=node.value_pattern,
            text_pattern=node.text_pattern, focusable=node.focusable))
    indices = [entry['index'] for entry in entries]
    if indices and (None in indices or sorted(indices) != list(range(1, len(entries)+1))):
        problems.append('文本题空号不连续或重复')
    if None not in indices:
        entries.sort(key=lambda entry: entry['index'])
    identity = ''
    if not problems:
        raw = [page_key, group.automation_id, number, kind, stem_text,
               [[entry['index'], entry['label']] for entry in entries]]
        identity = hashlib.sha256(json.dumps(raw, ensure_ascii=False).encode('utf-8')).hexdigest()
    return dict(fields=entries, stem_text=stem_text, identity=identity,
                fields_structure_complete=not problems,
                fields_structure_problem='；'.join(dict.fromkeys(problems)),
                fields_complete=not problems and not read_problems,
                fields_problem='；'.join(dict.fromkeys(problems+read_problems)))


def snapshot_from_tree(root: AccessibleNode, complete: bool = True, problem: str = "") -> CourseSnapshot:
    snapshot = CourseSnapshot(page_identity(root), complete=complete, problem=problem)
    if not snapshot.page_key:
        snapshot.complete = False
        snapshot.problem = snapshot.problem or "无法确认课程章节身份"
    ordered = list(root.walk())
    base = snapshot.page_key.split("@")[0]
    for node in ordered:
        if node.kind == "DocumentControl":
            parsed = urlparse(node.value or node.name)
            if "/knowledge/cards" in parsed.path:
                query = parse_qs(parsed.query)
                course, chapter = query.get("courseid"), query.get("knowledgeid")
                if course and chapter and base and f"{course[0]}:{chapter[0]}" != base:
                    snapshot.complete = False
                    snapshot.problem = "章节正文正在切换，整页任务清单尚未同步"
    main = next((node for node in ordered if node.automation_id == "mainid"), root)
    content_nodes = list(main.walk())
    markers = [node for node in content_nodes if is_task_marker(node)]
    marker_free = complete and snapshot.complete and not markers
    # 跳过浏览器有时提供的嵌套 video/region 重复壳，只保留最外层播放器；
    # 富文本正文中的紧凑视频文件附件卡不是待播播放器，不能阻塞本节完成。
    players: list[AccessibleNode] = []
    video_file_cards = []
    def collect(node):
        if is_player(node):
            if is_embedded_video_file_card(node):
                video_file_cards.append(dict(token=node.token, bounds=node.bounds))
            else:
                players.append(node)
        else:
            for child in node.children:
                collect(child)
    collect(main)
    snapshot.diagnostics['video_file_cards'] = video_file_cards
    # 同一正文可同时包含任务视频和普通教学视频。只在 pageDiv 的独立
    # 附件子块内确认归属，不能把前一个附件的任务标记传给后面的播放器。
    attachment_scopes: dict[int, AccessibleNode] = {}
    cards = [node for node in content_nodes if node.automation_id == 'pageDiv']
    if len(cards) == 1:
        for attachment in cards[0].children:
            nodes = list(attachment.walk())
            owned = [player for player in players if any(player is node for node in nodes)]
            if (len(owned) == 1 and attachment.bounds and owned[0].bounds
                and any(node.kind == 'DocumentControl' for node in nodes)
                and any(node.label == '知识点' and node.role == 'heading' for node in nodes)):
                x0,y0,x1,y1 = attachment.bounds
                px0,py0,px1,py1 = owned[0].bounds
                if x0 <= px0 < px1 <= x1 and y0 <= py0 < py1 <= y1:
                    attachment_scopes[id(owned[0])] = attachment
    last_task: bool | None = None
    previous_task_node = ""
    associated_tasks: set[str] = set()
    task_scopes = []
    player_ids = {id(node) for node in players}
    for index, node in enumerate(content_nodes):
        status = task_status(node)
        if is_task_marker(node):
            last_task = status
            previous_task_node = node.token or f"marker:{index}"
        if id(node) not in player_ids:
            continue
        inside = list(node.walk())
        texts = [item.label for item in inside if item.label]
        raw = " ".join(texts).replace("当前时间", "").replace("时长", "")
        parsed = parse_time_text(raw)
        buttons = [item for item in inside if item.kind == "ButtonControl" or item.role == "button"]
        # 超星弹题的“提交”可能是 div/span，不能要求它具有原生 Button 角色。
        if (any(kind in raw for kind in ("判断题", "单选题", "多选题", "不定项选择题")) and
                any(item.label.strip() in {"提交", "提交答案"} for item in inside)):
            snapshot.popup_quiz = True
        pause = next((item for item in buttons if item.label in {"暂停", "暂停视频", "Pause"}), None)
        play = next((item for item in buttons if item.label in {"播放视频", "播放", "Play", "重新播放", "重播", "Replay"}), None)
        replay = bool(play and play.label in {"重新播放", "重播", "Replay"})
        state = last_task
        task_required = False if marker_free else True if previous_task_node else None
        attachment = attachment_scopes.get(id(node))
        local_markers = [item for item in inside if is_task_marker(item)]
        if attachment is not None:
            local_markers = [item for item in attachment.walk() if is_task_marker(item)]
            local_states = {task_status(item) for item in local_markers}
            state = next(iter(local_states)) if len(local_states) == 1 else None
            task_required = True if local_markers else False if snapshot.complete else None
            associated_tasks.update(item.token for item in local_markers if item.token)
        elif local_markers:
            local_states = {task_status(item) for item in local_markers if task_status(item) is not None}
            state = next(iter(local_states)) if len(local_states) == 1 else None
            task_required = True
            associated_tasks.update(item.token for item in local_markers if item.token)
        elif previous_task_node in associated_tasks:
            # 缺失一个任务标记时不能借用上一段的状态。
            state = None
        elif previous_task_node:
            associated_tasks.add(previous_task_node)
        order = len(snapshot.videos) + 1
        snapshot.videos.append(CourseVideo(
            key=f"{snapshot.page_key}:video:{order}", order=order, completed=state,
            current=parsed[0] if parsed else None, duration=parsed[1] if parsed else None,
            paused=False if pause else True if play else None,
            play_token=(pause or play).token if (pause or play) else "",
            error_text=next((cue for cue in ("下载中途失败", "尝试其他线路", "视频加载失败") if cue in raw), ""),
            task_required=task_required,
            playback_finished=bool(not pause and (replay or (parsed and parsed[1] > 0 and parsed[0] >= parsed[1]-.5 and play))),
            player_token=node.token,
            player_bounds=node.bounds,
            player_offscreen=node.offscreen,
        ))
        if attachment is not None:
            task_scopes.append(dict(order=order,attachment=attachment.token,markers=len(local_markers),
                                    task_required=task_required))
    snapshot.diagnostics['video_tasks'] = dict(markers=len(markers), marker_free=marker_free,
        unmarked_players=sum(v.task_required is False for v in snapshot.videos),attachment_scopes=task_scopes)
    for node in ordered:
        if node.automation_id.startswith("cur"):
            children = list(node.walk())[1:]
            names = [item.label.strip() for item in children if item.label.strip()]
            # 橙色数字是该目录行的未完成任务数，只用于确认有待办。
            # 不能据此判断它是视频、测验还是阅读。
            if not any(re.fullmatch(r"\d+", name) and int(name) > 0 for name in names):
                continue
            title_node = next((item for item in children if item.label and
                               not re.fullmatch(r"[\d.\s]+", item.label)), None)
            if title_node:
                number = next((name for name in names if re.fullmatch(r"\d+(?:\.\d+)+", name)), "")
                title = f"{number} {title_node.label}".strip()
                snapshot.pending.append(PendingChapter(node.automation_id, title, title_node.token))
    # 学习知识是独立内容入口，只登记当前正文唯一真实 dct 标签；
    # offscreen 只是当前滚动位置，selected=False 也仅保留原生报告。
    mains = [node for node in ordered if node.automation_id == 'mainid']
    body_bars = [node for node in mains[0].walk() if node.automation_id == 'prev_tab'] if len(mains) == 1 else []
    body_tabs = [node for bar in body_bars for node in bar.walk()
                 if re.fullmatch(r'dct\d+', node.automation_id)]
    knowledge_tabs = [node for node in body_tabs if re.fullmatch(r'\d*\s*学习知识', node.label.strip())]
    snapshot.diagnostics['task_tabs'] = [dict(label=node.label, id=node.automation_id,
        role=node.role, token=node.token, selected=node.selected, bounds=node.bounds,
        offscreen=node.offscreen, enabled=node.enabled) for node in body_tabs]
    if (snapshot.complete and len(body_bars) == 1 and body_bars[0].token
            and body_bars[0].enabled is True and len(knowledge_tabs) == 1
            and len({node.automation_id for node in body_tabs}) == len(body_tabs)
            and all(node.token for node in body_tabs)
            and len({node.token for node in body_tabs}) == len(body_tabs)):
        content_tab = knowledge_tabs[0]
        if (content_tab.enabled is True and _document_bounds(content_tab.bounds) is not None
                and (content_tab.role in {'tab', 'option', 'listitem'}
                     or content_tab.kind in {'TabItemControl', 'ListItemControl'})):
            snapshot.content_tab_token = content_tab.token
            snapshot.content_tab_selected = content_tab.selected if type(content_tab.selected) is bool else None
            snapshot.content_tab_label = content_tab.label.strip()
    tab_bar = next((node for node in ordered if node.automation_id == "prev_tab"), None)
    bar_tabs = ([node for node in tab_bar.walk() if re.fullmatch(r"dct\d+", node.automation_id)]
                if tab_bar else [])
    tab_nodes = [node for node in ordered if node.role in {"option", "tab"}]
    if tab_bar:
        tab_nodes += bar_tabs
    def _video_tab_node(node):
        return bool(node.token) and bool(re.fullmatch(r"\d*\s*(?:学习)?视频", node.label.strip()))
    # 标签栏若存在，只从真实的 dct 标签读取多个视频卡片入口；没有标签栏时兼容
    # 原生 option/tab 角色。目录和正文中的同名文字不得冒充切换入口。
    video_candidates = [node for node in bar_tabs if _video_tab_node(node)]
    if not video_candidates:
        video_candidates = [node for node in tab_nodes if _video_tab_node(node)]
    used_keys = set()
    bar_positions = {id(node): index + 1 for index, node in enumerate(bar_tabs)}
    for order, node in enumerate(video_candidates, 1):
        if any(existing.token == node.token for existing in snapshot.video_tabs):
            continue
        label = node.label.strip()
        ordinal = bar_positions.get(id(node))
        if ordinal is None:
            match = re.match(r"\s*(\d+)\s+", label)
            ordinal = int(match.group(1)) if match else order
        ident = node.automation_id if re.fullmatch(r"dct\d+", node.automation_id or "") else ""
        fallback_key = f"ordinal:{ordinal}:{label}"
        key = ident if ident and ident not in used_keys else fallback_key
        suffix = 2
        while key in used_keys:
            key = f"{ident or fallback_key}#{suffix}"
            suffix += 1
        used_keys.add(key)
        snapshot.video_tabs.append(VideoTab(
            key=key, label=label, token=node.token, ordinal=ordinal,
            selected=node.selected if type(node.selected) is bool else None,
            offscreen=node.offscreen, enabled=node.enabled))
    if not snapshot.videos and snapshot.video_tabs:
        video_tab = snapshot.video_tabs[0]
        snapshot.video_tab_token = video_tab.token
        snapshot.video_tab_selected = video_tab.selected
    quiz_tab = next((node for node in tab_nodes if
                     re.fullmatch(r"\d*\s*(?:章节测验|学习测验)", node.label.strip()) and node.token), None)
    if quiz_tab:
        snapshot.quiz_tab_token = quiz_tab.token
    main = next((node for node in ordered if node.automation_id == "mainid"), root)
    main_nodes = list(main.walk())
    page_header = None
    if main is not root and main.children:
        header = main.children[0]
        if header.automation_id not in {'pageDiv','qqqq','selector','prev_tab'}:
            page_header = header
            title = next((node.label.strip() for node in header.walk() if node.label.strip()), '')
            if title:
                snapshot.diagnostics['page_title'] = title[:200]
    snapshot.body_token = main.token if main is not root else root.token
    snapshot.documents = _document_inventory(main, snapshot.page_key, snapshot.complete)
    navigation = footer_candidates(root)
    snapshot.diagnostics["footer_candidates"] = [dict(label=n.label,token=n.token,bounds=n.bounds,
            offscreen=n.offscreen,enabled=n.enabled) for n in navigation]
    if len(navigation) == 1:
        footer = navigation[0]
        snapshot.next_token, snapshot.next_label = footer.token, footer.label
        snapshot.next_bounds, snapshot.next_offscreen, snapshot.next_enabled = footer.bounds, footer.offscreen, footer.enabled
    text = " ".join(node.label for node in main_nodes)
    if snapshot.videos:
        snapshot.page_kind = "video"
    elif snapshot.documents:
        snapshot.page_kind = 'document'
    elif any(cue in text for cue in ("暂无内容", "暂无课程内容", "暂无学习内容", "暂无资源")):
        snapshot.page_kind = "empty"
    elif any(cue in text for cue in ("本章学习目标", "通过本章", "你需要掌握")):
        snapshot.page_kind = "intro"
    elif ("题量" in text or any(node.label in {"开始答题", "重新答题"} for node in main_nodes)
          or (any(label in text for label in ("章节测验","学习测验")) and any(cue in text for cue in ("得分", "成绩", "已提交")))):
        snapshot.page_kind = "quiz"
    elif (snapshot.complete and main is not root and snapshot.next_token and snapshot.next_enabled is not False
          and not markers and not snapshot.video_tab_token and not snapshot.quiz_tab_token and not knowledge_tabs
          and snapshot.diagnostics.get('page_title')):
        # 图片导览不会暴露“本章学习目标”等正文。只认可正文 pageDiv 内
        # 已显示的大图，并保留同章节任务、页尾和完整性门槛；目录图标不参与。
        card = next((node for node in main_nodes if node.automation_id == 'pageDiv'), None)
        if card is not None and card.bounds and card.offscreen is not True:
            card_nodes = list(card.walk())
            images = [node for node in card_nodes if (node.role == 'img' or node.kind == 'ImageControl')
                and node.label.strip() and node.bounds and node.offscreen is not True
                and node.bounds[2]-node.bounds[0] >= 200 and node.bounds[3]-node.bounds[1] >= 120
                and card.bounds[0] <= node.bounds[0] < node.bounds[2] <= card.bounds[2]
                and card.bounds[1] <= node.bounds[1] < node.bounds[3] <= card.bounds[3]]
            interactive = any(node.role in {'button','radio','checkbox'} or
                node.kind in {'ButtonControl','RadioButtonControl','CheckBoxControl'} or
                node.automation_id.startswith('question') for node in card_nodes)
            if images and not interactive:
                snapshot.page_kind = 'intro'
                snapshot.diagnostics['static_content'] = dict(kind='rendered-image-intro',images=len(images))
    if (snapshot.page_kind == 'unknown' and snapshot.complete and not snapshot.videos
            and not snapshot.documents and snapshot.content_tab_token and not markers):
        # 纯文字学习知识正文没有播放器/文档控件，须保留“已加载正文”的独立证据，
        # 不能把已加载的知识页当成仍在等待资源加载的未知页反复点击标签。
        excluded = set()
        for bar in body_bars:
            excluded.update(id(node) for node in bar.walk())
        if page_header is not None:
            excluded.update(id(node) for node in page_header.walk())
        body_text = "".join(
            node.label.strip() for node in main_nodes
            if id(node) not in excluded and node.label.strip()
            and not is_task_marker(node) and node.kind != 'DocumentControl')
        characters = len(re.sub(r'\s+', '', body_text))
        if characters >= 20:
            snapshot.diagnostics['knowledge_content'] = dict(text_chars=characters)
    if snapshot.page_kind == 'quiz' and markers:
        statuses = [task_status(marker) for marker in markers]
        if all(status is True for status in statuses):
            snapshot.quiz_completed = True
        elif any(status is False for status in statuses):
            snapshot.quiz_completed = False
    if snapshot.page_kind == 'quiz':
        for group in main_nodes:
            if not re.fullmatch(r'question\d+', group.automation_id):
                continue
            nodes = list(group.walk())[1:]
            number = next((node.label.strip() for node in nodes if re.fullmatch(r'\d{1,3}', node.label.strip())), '')
            kind = next((match.group(1) for node in nodes
                         if (match := _QUESTION_KIND_RE.fullmatch(node.label.strip()))), '')
            choices = []
            for node in nodes:
                if node.kind not in {'RadioButtonControl','CheckBoxControl'} and node.role not in {'radio','checkbox'}:
                    continue
                inside = list(node.walk())
                letter = next((child.label.strip() for child in inside if re.fullmatch(r'[A-H]', child.label.strip())), '')
                if not letter:
                    match = re.match(r'^([A-H])(?:\s|[.、．])',node.label)
                    letter = match.group(1) if match else ''
                if not letter or not node.bounds:
                    continue
                x0,y0,x1,y1 = node.bounds
                control = next((child.bounds for child in inside[1:] if child.bounds and
                    abs(child.bounds[0]-x0)<5 and 8<child.bounds[2]-child.bounds[0]<100
                    and .65<(child.bounds[2]-child.bounds[0])/max(1,child.bounds[3]-child.bounds[1])<1.5),None)
                choices.append(dict(letter=letter,token=node.token,bounds=node.bounds,control_bounds=control,
                                    selected=node.selected,offscreen=node.offscreen,enabled=node.enabled))
            if number and kind:
                stem_node = next((child for child in group.children if child.bounds and
                    any(_QUESTION_KIND_RE.fullmatch(part.label.strip())
                        for part in child.walk())), None)
                stem = stem_node.bounds if stem_node else None
                type_bounds = next((node.bounds for node in nodes if node.bounds and
                    _QUESTION_KIND_RE.fullmatch(node.label.strip())), None)
                review_bounds = next((node.bounds for node in nodes if node.bounds and
                    re.fullmatch(r'我的答案\s*[:：]?', node.label.strip())), None)
                option_areas = [child.bounds for child in group.children if stem and group.bounds and child.bounds
                    and child.bounds[1] >= stem[3] and child.bounds[3] <= (review_bounds[1] if review_bounds else group.bounds[3])
                    and child.bounds[2]-child.bounds[0] > (group.bounds[2]-group.bounds[0])*.6
                    and child.bounds[3]-child.bounds[1] > 40]
                option_bounds = option_areas[0] if len(option_areas)==1 else None
                entry = dict(number=number,kind=kind,key=group.automation_id,
                    bounds=group.bounds,stem_bounds=stem,type_bounds=type_bounds,
                    review_bounds=review_bounds,option_bounds=option_bounds,choices=choices)
                if kind in _TEXT_QUESTION_KINDS:
                    entry.update(_question_text_fields(group, number, kind, stem_node, snapshot.page_key))
                snapshot.quiz_question_controls.append(entry)
        for entry in snapshot.quiz_question_controls:
            if entry['kind'] in _TEXT_QUESTION_KINDS and any(other is not entry and
                    (other['key'] == entry['key'] or other['number'] == entry['number'])
                    for other in snapshot.quiz_question_controls):
                entry.update(fields_complete=False, identity='',
                    fields_structure_complete=False,
                    fields_structure_problem='文本题原生身份或题号重复，未确认输入归属',
                    fields_problem='文本题原生身份或题号重复，未确认输入归属')
        _extend_exam_case_inventory(main, snapshot)
        submits = [node for node in main_nodes if node.label.strip() in {'提交', '提交试卷', '交卷'}
                   and (node.kind == 'ButtonControl' or node.role == 'button') and node.token]
        snapshot.diagnostics['quiz_submit_candidates'] = len(submits)
        if len(submits) == 1:
            submit = submits[0]
            snapshot.quiz_submit_token = submit.token
            snapshot.quiz_submit_bounds = submit.bounds
            snapshot.quiz_submit_offscreen = submit.offscreen
            snapshot.quiz_submit_enabled = submit.enabled
    return snapshot


class BrowserAccessibility:
    def __init__(self, window, node_limit: int = 6000, seconds: float = 10):
        self.window = window
        self.node_limit = node_limit
        self.seconds = seconds
        self._auto = None
        self._initializer = None
        self._controls = {}
        self._generation = 0
        self._native = None
        self._ancestors = {}
        self._offscreen = {}
        self._document_tokens: set[str] = set()
        self._exam_text_fields: dict[str, dict] = {}
        self._exam_text_focus_fields: dict[str, dict] = {}
        self._snapshot_page_key = ''
        self._text_value_reader = None
        self._text_caret_reader = None
        self.last_text_diagnostic: dict = {}
        self._text_stage = 'idle'
        self.last_action = ""
        self.last_tree: AccessibleNode | None = None

    def close(self):
        self._controls.clear()
        self._ancestors.clear()
        self._offscreen.clear()
        self._document_tokens.clear()
        self._exam_text_fields.clear()
        self._exam_text_focus_fields.clear()
        self._snapshot_page_key = ''
        self._text_value_reader = None
        self._text_caret_reader = None
        self._native = None
        if self._initializer:
            self._initializer.Uninitialize()
            self._initializer = None

    def _open(self):
        if self._auto is None:
            import uiautomation as auto
            self._auto = auto
            self._initializer = auto.UIAutomationInitializerInThread()
            # 每个使用线程持有自己的 COM 客户端，不跨 GUI/工作线程共享控件。
            import comtypes.client
            typelib = comtypes.client.GetModule("UIAutomationCore.dll")
            self._native = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}", interface=typelib.IUIAutomation
            )

    def _read_cached(self, *, tree_only: bool = False) -> CourseSnapshot | AccessibleNode | None:
        """批量抓取原生树缓存，避开逐属性跨进程遍历浏览器标签栏。"""
        started = time.monotonic()
        self._generation += 1
        self._controls.clear()
        self._ancestors.clear()
        self._offscreen.clear()
        self._document_tokens.clear()
        self._exam_text_fields.clear()
        self._exam_text_focus_fields.clear()
        self._snapshot_page_key = ''
        self.last_tree = None
        client = self._native
        request = client.CreateCacheRequest()
        request.TreeScope = 7  # Element | Children | Descendants
        request.TreeFilter = client.RawViewCondition
        request.AutomationElementMode = 1  # Full: 保留对最近快照控件的实际操作能力
        props = {
            "name": 30005, "type": 30003, "id": 30011, "help": 30013,
            "role": 30101, "value": 30045, "legacy_value": 30093, "selected": 30079, "offscreen": 30022,
            "bounds": 30001, "enabled": 30010,
            "toggle": 30086, "toggle_available": 30041,
            "value_available": 30043, "value_read_only": 30046,
        }
        for prop in props.values():
            request.AddProperty(prop)
        root_element = client.ElementFromHandle(self.window.hwnd)
        cached = root_element.BuildUpdatedCache(request)
        count = 0
        truncated = False

        def value(element, key):
            try:
                return element.GetCachedPropertyValue(props[key])
            except Exception:
                return None

        def string(element, key):
            raw = value(element, key)
            return raw if isinstance(raw, str) else ""

        def visit(element, depth=0, ancestors=()):
            nonlocal count, truncated
            count += 1
            if count > self.node_limit or depth > 90:
                truncated = True
                return AccessibleNode()
            kind = {50030:"DocumentControl",50000:"ButtonControl",50005:"HyperlinkControl",
                    50013:"RadioButtonControl",50002:"CheckBoxControl",50020:"TextControl",
                    50033:"PaneControl",50025:"CustomControl",50004:"EditControl"}.get(value(element,"type"), "")
            token = f"{self._generation}:{count}"
            url = string(element, "value") or string(element, "legacy_value")
            node = AccessibleNode(
                name=string(element, "name"), help=string(element, "help"),
                automation_id=string(element, "id"), role=string(element, "role"),
                kind=kind, value=url, token=token,
            )
            node.selected = native_selection_state(kind,node.role,value(element,'selected'),
                value(element,'toggle'),value(element,'toggle_available'))
            if _is_text_input(node):
                available = value(element, 'value_available')
                read_only = value(element, 'value_read_only')
                raw_value = value(element, 'value')
                node.value_pattern = bool(available) if isinstance(available, (bool, int)) else None
                node.read_only = bool(read_only) if isinstance(read_only, (bool, int)) else None
                node.value_known = node.value_pattern is True and isinstance(raw_value, str)
                node.value = raw_value if node.value_known else ''
            node.bounds = cached_bounds(value(element,"bounds"))
            for key in ("offscreen","enabled"):
                raw = value(element,key)
                if isinstance(raw,(bool,int)):
                    setattr(node,key,bool(raw))
            self._controls[token] = self._auto.Control(element=element)
            _read_ueditor_state(node, self._controls[token], self._auto)
            self._ancestors[token] = ancestors
            self._offscreen[token] = value(element, "offscreen") is True
            try:
                children = element.GetCachedChildren()
                if children:
                    for index in range(children.Length):
                        node.children.append(visit(children.GetElement(index), depth + 1, ancestors + (token,)))
            except Exception:
                truncated = True
            return node

        tree = visit(cached)
        if tree_only:
            if truncated:
                self._controls.clear()
                return None
            return tree
        documents = [node for node in tree.walk() if node.kind == "DocumentControl"]
        diagnostics = {
            "strategy": "native-cache", "nodes": count, "documents": len(documents),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "document_titles": [node.name.split("?")[0][:100] for node in documents[:10]],
        }
        document = select_course_document(tree)
        if document is None:
            self._controls.clear()
            if any(is_paged_exam_document(node) for node in documents):
                diagnostics["active_page"] = "paged_exam"
                return CourseSnapshot("", complete=False,
                                      problem=_PAGED_EXAM_PROBLEM,
                                      diagnostics=diagnostics)
            for candidate in documents:
                is_error, code = browser_error_details(candidate)
                if is_error:
                    diagnostics["active_page"] = "browser_error"
                    if code:
                        diagnostics["error_code"] = code
                    return CourseSnapshot("", complete=False,
                                          problem=browser_error_problem(code),
                                          diagnostics=diagnostics)
            return CourseSnapshot("", complete=False,
                                  problem="浏览器未提供可识别的课程正文；已记录文档树诊断",
                                  diagnostics=diagnostics)
        self.last_tree = document
        result = snapshot_from_tree(document, not truncated,
                                    "浏览器文档树读取被截断" if truncated else "")
        diagnostics.update(result.diagnostics)
        result.diagnostics = diagnostics
        self._document_tokens = {document.viewport_token for document in result.documents
            if result.complete and document.viewport_token and document.viewport_bounds and not document.problem}
        self._register_exam_text_fields(result)
        tab_candidates = []
        def inspect_tabs(node, parents=()):
            if re.fullmatch(r"\d*\s*(?:视频|学习视频|章节测验|学习测验|学习知识)", node.label):
                tab_candidates.append({"label": node.label, "id": node.automation_id, "role": node.role,
                                       "token": node.token, "selected": node.selected,
                                       "bounds": node.bounds, "offscreen": node.offscreen,
                                       "enabled": node.enabled, "parents": list(parents[-5:])})
            label = node.label.split("?")[0][:60]
            for child in node.children:
                inspect_tabs(child, parents + (f"{node.automation_id}|{node.role}|{label}",))
        inspect_tabs(document)
        diagnostics["task_tabs"] = tab_candidates[:30]
        if not result.complete:
            self._controls.clear()
        return result

    def read_paged_exam_tree(self) -> AccessibleNode | None:
        """Read the visible exam document without requiring a course-section URL."""
        try:
            self._open()
            return self._read_cached(tree_only=True)
        except Exception:
            self._controls.clear()
            return None

    def fill_empty_paged_field(self, token: str, text: str) -> None:
        """Set a freshly identified empty field once. The caller verifies the new value."""
        from .windows import is_foreground, replace_focused_text

        control = self._controls.get(token)
        if control is None or not token.startswith(f"{self._generation}:"):
            raise AccessibilityActionError("分页考试文本控件已过期")
        try:
            if (not is_foreground(self.window.hwnd) or control.IsOffscreen or not control.IsEnabled
                    or control.GetTopLevelControl().NativeWindowHandle != self.window.hwnd):
                raise AccessibilityActionError("分页考试文本控件不在前台或不可用")
            pattern = control.GetPattern(self._auto.PatternId.ValuePattern)
            if pattern is not None:
                if pattern.IsReadOnly or pattern.Value != "":
                    raise AccessibilityActionError("分页考试空位不可写或已填入内容")
                if not pattern.SetValue(text, waitTime=.1):
                    raise AccessibilityActionError("分页考试文本输入未获确认")
                return
            if (control.ControlTypeName != "DocumentControl"
                    or not re.fullmatch(r"ueditor_\d+", str(control.AutomationId or ""))
                    or not control.IsKeyboardFocusable):
                raise AccessibilityActionError("分页考试空位没有可核验的写入方式")
            pattern = control.GetPattern(self._auto.PatternId.TextPattern)
            runtime = tuple(control.GetRuntimeId())
            if not pattern or not runtime or _ueditor_value(pattern) != "":
                raise AccessibilityActionError("分页考试编辑器值未确认或已有内容")
            control.SetFocus()

            def same_editor():
                return (tuple(control.GetRuntimeId()) == runtime
                        and self._ueditor_focus_matches(control, runtime))

            if (not same_editor() or _ueditor_value(pattern) != ""
                    or not replace_focused_text(text, self.window.hwnd, focus_check=same_editor)):
                raise AccessibilityActionError("分页考试编辑器焦点或输入未获确认")
        except AccessibilityActionError:
            raise
        except Exception as exc:
            raise AccessibilityActionError("无法核验分页考试文本输入") from exc

    def read(self) -> CourseSnapshot:
        try:
            self._open()
            if self._native is not None:
                return self._read_cached()
            root = self._auto.ControlFromHandle(self.window.hwnd)
            if root is None:
                return CourseSnapshot("", complete=False, problem="目标浏览器窗口已失效")
            self._generation += 1
            self._controls.clear()
            self._ancestors.clear()
            self._offscreen.clear()
            self._document_tokens.clear()
            self._exam_text_fields.clear()
            self._exam_text_focus_fields.clear()
            self._snapshot_page_key = ''
            self.last_tree = None
            started = time.monotonic()
            count = 0
            truncated = False
            def find_document(control, depth=0):
                if depth > 10 or time.monotonic() - started > self.seconds:
                    return None
                try:
                    if control.ControlTypeName == "DocumentControl" and control.Name == "学生学习页面":
                        return control
                    for child in control.GetChildren():
                        result = find_document(child, depth + 1)
                        if result is not None:
                            return result
                except Exception:
                    return None
                return None
            document = find_document(root)
            if document is None:
                def find_exam_page(control, depth=0):
                    if depth > 10 or time.monotonic() - started > self.seconds:
                        return False
                    try:
                        if control.ControlTypeName == "DocumentControl":
                            url = ""
                            for prop_name in ("ValueValueProperty", "LegacyIAccessibleValueProperty"):
                                prop = getattr(self._auto.PropertyId, prop_name, None)
                                if prop is not None:
                                    candidate = str(control.GetPropertyValue(prop) or "")
                                    if candidate.startswith("http"):
                                        url = candidate
                                        break
                            node = AccessibleNode(name=str(control.Name or ""),
                                                  kind="DocumentControl", value=url)
                            if is_paged_exam_document(node):
                                return True
                        for child in control.GetChildren():
                            if find_exam_page(child, depth + 1):
                                return True
                    except Exception:
                        return False
                    return False
                if find_exam_page(root):
                    return CourseSnapshot("", complete=False, problem=_PAGED_EXAM_PROBLEM,
                                          diagnostics={"strategy": "fallback", "active_page": "paged_exam"})
                def find_error_page(control, depth=0):
                    if depth > 10 or time.monotonic() - started > self.seconds:
                        return None
                    try:
                        if control.ControlTypeName == "DocumentControl":
                            urls = [str(control.Name or ""), str(control.HelpText or "")]
                            for prop_name in ("ValueValueProperty", "LegacyIAccessibleValueProperty"):
                                prop = getattr(self._auto.PropertyId, prop_name, None)
                                if prop is None:
                                    continue
                                candidate = str(control.GetPropertyValue(prop) or "")
                                if candidate:
                                    urls.append(candidate)
                            labels = []
                            pending = [(control, 0)]
                            seen = 0
                            while pending and seen < 200 and time.monotonic() - started <= self.seconds:
                                item, item_depth = pending.pop()
                                seen += 1
                                try:
                                    name = str(item.Name or "")
                                    help_text = str(item.HelpText or "")
                                    if name:
                                        labels.append(name)
                                    if help_text:
                                        labels.append(help_text)
                                    if item_depth < 8:
                                        for child in reversed(item.GetChildren()):
                                            pending.append((child, item_depth + 1))
                                except Exception:
                                    pass
                            doc = AccessibleNode(name=urls[0], help=urls[1],
                                                 kind="DocumentControl", value=urls[2] if len(urls) > 2 else "")
                            doc.children = [AccessibleNode(name=label) for label in labels]
                            is_error, code = browser_error_details(doc)
                            if is_error:
                                return code
                        for child in control.GetChildren():
                            result = find_error_page(child, depth + 1)
                            if result is not None:
                                return result
                    except Exception:
                        return None
                    return None
                error_code = find_error_page(root)
                if error_code is not None:
                    diagnostics = {"strategy": "fallback", "active_page": "browser_error"}
                    if error_code:
                        diagnostics["error_code"] = error_code
                    return CourseSnapshot("", complete=False,
                                          problem=browser_error_problem(error_code),
                                          diagnostics=diagnostics)
                return CourseSnapshot("", complete=False, problem="没有找到当前课程文档，请确认已选择课程浏览器窗口")
            def visit(control, depth=0, ancestors=()):
                nonlocal count, truncated
                count += 1
                if count > self.node_limit or depth > 55 or time.monotonic() - started > self.seconds:
                    truncated = True
                    return AccessibleNode()
                try:
                    token = f"{self._generation}:{count}"
                    name = str(control.Name or "")
                    kind = str(control.ControlTypeName or "")
                    automation_id = str(control.AutomationId or "")
                    help_text = str(control.HelpText or "")
                    role = str(control.GetPropertyValue(self._auto.PropertyId.AriaRoleProperty) or "")
                    value = ""
                    if kind == "DocumentControl":
                        for prop in (self._auto.PropertyId.ValueValueProperty,
                                     self._auto.PropertyId.LegacyIAccessibleValueProperty):
                            candidate = str(control.GetPropertyValue(prop) or "")
                            if candidate.startswith("http"):
                                value = candidate
                                break
                    node = AccessibleNode(name, help_text, automation_id, role, kind, value, token)
                    if _is_text_input(node):
                        value_id = getattr(self._auto.PatternId, 'ValuePattern', None)
                        pattern = control.GetPattern(value_id) if value_id is not None else None
                        node.value_pattern = bool(pattern)
                        if pattern:
                            raw_value = pattern.Value
                            node.value_known = isinstance(raw_value, str)
                            node.value = raw_value if node.value_known else ''
                            read_only = pattern.IsReadOnly
                            node.read_only = read_only if isinstance(read_only, bool) else None
                    _read_ueditor_state(node, control, self._auto)
                    node.bounds = cached_bounds(control.BoundingRectangle)
                    node.offscreen = bool(control.IsOffscreen)
                    enabled = getattr(control,'IsEnabled',None)
                    node.enabled = enabled if isinstance(enabled,bool) else None
                    if kind == 'CheckBoxControl' or role == 'checkbox':
                        toggle = control.GetPattern(self._auto.PatternId.TogglePattern)
                        if toggle:
                            node.selected = native_selection_state(kind,role,None,
                                control.GetPropertyValue(self._auto.PropertyId.ToggleToggleStateProperty),True)
                    elif role in {"option", "tab", "radio"} or kind == 'RadioButtonControl':
                        selection = control.GetPattern(self._auto.PatternId.SelectionItemPattern)
                        if selection:
                            node.selected = bool(control.GetPropertyValue(self._auto.PropertyId.SelectionItemIsSelectedProperty))
                    self._controls[token] = control
                    self._ancestors[token] = ancestors
                    self._offscreen[token] = node.offscreen
                    # 地址栏/工具栏不属于课程页面；只遍历文档内的内容。
                    for child in control.GetChildren():
                        node.children.append(visit(child, depth + 1, ancestors+(token,)))
                    return node
                except Exception:
                    truncated = True
                    return AccessibleNode()
            tree = visit(document)
            self.last_tree = tree
            is_error, error_code = browser_error_details(tree)
            if is_error:
                self._controls.clear()
                diagnostics = {"strategy": "fallback", "active_page": "browser_error"}
                if error_code:
                    diagnostics["error_code"] = error_code
                return CourseSnapshot("", complete=False,
                                      problem=browser_error_problem(error_code),
                                      diagnostics=diagnostics)
            result = snapshot_from_tree(tree, not truncated,
                                        "浏览器可访问性树读取不完整，请重试扫描" if truncated else "")
            self._document_tokens = {document.viewport_token for document in result.documents
                if result.complete and document.viewport_token and document.viewport_bounds and not document.problem}
            self._register_exam_text_fields(result)
            if not result.complete or not result.page_key:
                self._controls.clear()
            return result
        except Exception as exc:
            self._controls.clear()
            self._exam_text_fields.clear()
            self._exam_text_focus_fields.clear()
            self._snapshot_page_key = ''
            return CourseSnapshot("", complete=False, problem=f"整页可访问性读取失败：{type(exc).__name__}")

    def set_text_value_reader(self, callback) -> None:
        """注入实际截图读值；None代表无法证明内容，空串必须由调用方证明空白。"""
        if callback is not None and not callable(callback):
            raise TypeError('文本截图读取器必须可调用或为None')
        self._text_value_reader = callback
        self._exam_text_fields.clear()
        self._exam_text_focus_fields.clear()

    def set_text_caret_reader(self, callback) -> None:
        """注入新鲜闪烁caret读值；参数和返回值均为物理屏幕LTRB，None为未知。"""
        if callback is not None and not callable(callback):
            raise TypeError('文本光标读取器必须可调用或为None')
        self._text_caret_reader = callback
        self._exam_text_fields.clear()
        self._exam_text_focus_fields.clear()

    def _read_visual_text_value(self, token: str) -> str:
        callback = self._text_value_reader
        control = self._controls.get(token)
        bounds = cached_bounds(control.BoundingRectangle) if control else None
        if (not callable(callback) or control is None or control.IsOffscreen is not False
                or bounds is None or not self.window.contains(bounds[0], bounds[1])
                or not self.window.contains(bounds[2]-1, bounds[3]-1)):
            raise AccessibilityActionError('编辑器截图读值范围未确认')
        try:
            value = callback(bounds)
        except Exception as exc:
            raise AccessibilityActionError('编辑器截图内容未完整确认') from exc
        if not isinstance(value, str) or len(value) > 20000:
            raise AccessibilityActionError('编辑器截图内容未知，未把未知当空白')
        return value

    def _register_exam_text_fields(self, snapshot: CourseSnapshot) -> None:
        self._exam_text_fields.clear()
        self._exam_text_focus_fields.clear()
        self._snapshot_page_key = ''
        if not snapshot.complete or not snapshot.page_key or snapshot.page_kind != 'quiz':
            return
        self._snapshot_page_key = snapshot.page_key
        course_binding = None
        course_node = self.last_tree
        course_control = self._controls.get(course_node.token) if course_node else None
        if (course_node is not None and course_node.kind == 'DocumentControl'
                and course_node.automation_id == 'RootWebArea' and course_control is not None
                and page_identity(course_node) == snapshot.page_key):
            try:
                runtime = tuple(course_control.GetRuntimeId())
                bounds = _document_bounds(course_node.bounds)
                if runtime and all(type(value) is int for value in runtime) and bounds:
                    course_binding = dict(token=course_node.token, runtime=runtime, bounds=bounds)
            except Exception:
                pass  # 没有原生课程文档身份时，只保留原有同一编辑器UIA焦点证明。
        questions = snapshot.quiz_question_controls
        field_tokens = [field.get('token') for q in questions for field in q.get('fields', [])]
        question_keys = [q.get('key') for q in questions]
        question_numbers = [q.get('number') for q in questions]
        for question in questions:
            if (question['kind'] in _TEXT_QUESTION_KINDS and question.get('fields_structure_complete')
                    and question.get('identity')):
                for field in question['fields']:
                    token = field['token']
                    if (field.get('mode') == 'ueditor' and field.get('text_pattern') is not True
                            and token in self._controls and token.startswith(f'{self._generation}:')):
                        try:
                            value = self._read_visual_text_value(token)
                        except AccessibilityActionError:
                            continue
                        field.update(mode='ueditor_visual', value=value, value_known=True)
                readable = all(field.get('value_known') and (
                    field.get('mode') == 'ueditor_visual'
                    or field.get('mode') == 'ueditor' and field.get('text_pattern') is True
                    or field.get('mode') == 'value' and field.get('value_pattern') is True)
                    for field in question['fields'])
                question['fields_complete'] = readable
                question['fields_problem'] = '' if readable else '文本控件当前值或读取模式未确认'
                # 未读出的值只登记独立聚焦能力，不能提升为可读/可写令牌。
                if (callable(self._text_value_reader) and question_keys.count(question.get('key')) == 1
                        and question_numbers.count(question.get('number')) == 1):
                    for field in question['fields']:
                        token = field['token']
                        control = self._controls.get(token)
                        if (field.get('value_known') or field.get('mode') not in {'ueditor', 'ueditor_visual'}
                                or field.get('text_pattern') is True or field_tokens.count(token) != 1
                                or control is None or not token.startswith(f'{self._generation}:')):
                            continue
                        try:
                            bounds = _document_bounds(field.get('bounds'))
                            runtime = tuple(control.GetRuntimeId())
                            if (not bounds or cached_bounds(control.BoundingRectangle) != bounds
                                    or not runtime or not all(type(n) is int for n in runtime)
                                    or str(control.ControlTypeName) != 'DocumentControl'
                                    or str(control.AutomationId) != field.get('automation_id')
                                    or not re.fullmatch(r'ueditor_\d+', str(control.AutomationId))):
                                continue
                        except Exception:
                            continue
                        self._exam_text_focus_fields[token] = dict(field, mode='ueditor_visual',
                            focus_only=True, page_key=snapshot.page_key, question_key=question['key'],
                            question_number=question['number'], identity=question['identity'],
                            course_focus_binding=course_binding, editor_runtime=runtime)
            if question['kind'] not in _TEXT_QUESTION_KINDS or not question.get('fields_complete'):
                continue
            for field in question['fields']:
                token = field['token']
                if token in self._controls and token.startswith(f'{self._generation}:'):
                    editor_runtime = None
                    if field.get('mode') in {'ueditor','ueditor_visual'}:
                        try:
                            candidate = tuple(self._controls[token].GetRuntimeId())
                            if candidate and all(type(value) is int for value in candidate):
                                editor_runtime = candidate
                        except Exception:
                            pass
                    self._exam_text_fields[token] = dict(field, page_key=snapshot.page_key,
                        question_key=question['key'], question_number=question['number'],
                        identity=question['identity'], course_focus_binding=course_binding,
                        editor_runtime=editor_runtime)

    def _exam_text_target(self, token: str, *, page_key: str, question_key: str,
                          question_number: str, identity: str, writable: bool = False,
                          allow_focus_only: bool = False):
        self._text_stage = 'validate_binding'
        field = self._exam_text_fields.get(token)
        control = self._controls.get(token)
        if (control is None or field is None or (field.get('focus_only') and not allow_focus_only)
                or not token.startswith(f'{self._generation}:')
                or not identity or identity != field['identity'] or page_key != self._snapshot_page_key
                or page_key != field['page_key'] or question_key != field['question_key']
                or question_number != field['question_number']):
            raise AccessibilityActionError('文本题目标、题目身份或章节已过期，先重新读取')
        # 当前 URL 只用来核验课程/章节身份，绝不返回或记录登录参数。
        live_documents = []
        for node in self.last_tree.walk() if self.last_tree else ():
            if node.kind != 'DocumentControl' or not page_identity(AccessibleNode(kind='DocumentControl', value=node.value)):
                continue
            document = self._controls.get(node.token)
            if document is None:
                raise AccessibilityActionError('文本题所属课程文档已失效，先重新读取')
            candidate = ''
            for prop in (30045, 30093):
                try:
                    raw = document.GetPropertyValue(prop)
                except Exception:
                    continue
                if isinstance(raw, str) and raw.startswith('http'):
                    candidate = raw
                    break
            if not candidate:
                raise AccessibilityActionError('当前课程文档身份无法复核，未输入')
            live_documents.append(AccessibleNode(kind='DocumentControl', value=candidate))
        if not live_documents or page_identity(AccessibleNode(children=live_documents)) != page_key:
            raise AccessibilityActionError('当前课程章节发生变化，未输入')
        # 失效令牌不能借用另一个题目或页面中的文本框。
        parent = control
        for _ in range(30):
            native_id = str(getattr(parent, 'AutomationId', '') or '')
            if re.fullmatch(r'question\d+', native_id):
                if native_id != question_key:
                    raise AccessibilityActionError('文本框当前所属题目发生变化，未输入')
                break
            parent = parent.GetParentControl()
            if parent is None:
                raise AccessibilityActionError('无法复核文本框所属题目，未输入')
        else:
            raise AccessibilityActionError('文本框所属题目层级未确认，未输入')
        self._text_stage = 'validate_live_question'
        if self._live_text_question_identity(parent, page_key) != identity:
            raise AccessibilityActionError('文本题实际题干或空位结构发生变化，未输入')
        try:
            actual_role = control.GetPropertyValue(30101)
        except Exception:
            actual_role = ''
        mode = field.get('mode', 'value')
        if mode in {'ueditor', 'ueditor_visual'}:
            holder = control.GetParentControl()
            shell = holder.GetParentControl() if holder else None
            holder_match = re.fullmatch(r'edui(\d+)_iframeholder', str(getattr(holder, 'AutomationId', '')))
            if (str(getattr(control, 'ControlTypeName', '')) != 'DocumentControl' or actual_role != 'document'
                    or not re.fullmatch(r'ueditor_\d+', str(getattr(control, 'AutomationId', '')))
                    or not holder_match or str(getattr(shell, 'AutomationId', '')) != f'edui{holder_match.group(1)}'):
                raise AccessibilityActionError('目标不再是已确认的本题UEditor文档，未输入')
            label_control = self._controls.get(field.get('label_token', ''))
            if label_control is None:
                raise AccessibilityActionError('编辑器所属第N空标签已失效，未输入')
        else:
            if (str(getattr(control, 'ControlTypeName', '')) != 'EditControl'
                    and actual_role not in {'textbox', 'textarea'}):
                raise AccessibilityActionError('目标不再是实际文本编辑控件，未输入')
            label_control = control
        actual_label = str(getattr(label_control, 'Name', '') or getattr(label_control, 'HelpText', '') or '')
        if (field['label'] and re.sub(r'\s+', '', actual_label) != re.sub(r'\s+', '', field['label'])):
            raise AccessibilityActionError('文本框实际空号标签发生变化，未输入')
        if field['automation_id'] and str(getattr(control, 'AutomationId', '')) != field['automation_id']:
            raise AccessibilityActionError('文本框实际控件身份发生变化，未输入')
        pattern_id = getattr(self._auto.PatternId, 'TextPattern' if mode in {'ueditor', 'ueditor_visual'} else 'ValuePattern', None)
        pattern = control.GetPattern(pattern_id) if pattern_id is not None else None
        if mode == 'ueditor_visual':
            if not callable(self._text_value_reader):
                raise AccessibilityActionError('编辑器截图读取器尚未设置，未输入')
        elif pattern is None or field.get('text_pattern' if mode == 'ueditor' else 'value_pattern') is not True:
            raise AccessibilityActionError('文本控件未提供已确认的读取模式，未输入')
        if writable:
            self._text_stage = 'validate_window'
            from .windows import is_foreground
            top = control.GetTopLevelControl()
            if (top is None or int(top.NativeWindowHandle) != self.window.hwnd
                    or not is_foreground(self.window.hwnd)):
                raise AccessibilityActionError('文本控件所在窗口或前台已变化，未输入')
            self._text_stage = 'validate_editor_state'
            readonly = (pattern.DocumentRange.GetAttributeValue(40015) if pattern is not None
                else field.get('read_only')) if mode in {'ueditor', 'ueditor_visual'} else pattern.IsReadOnly
            if (control.IsOffscreen is not False or control.IsEnabled is not True
                    or field['offscreen'] is not False or field['enabled'] is not True
                    or (readonly is True if mode == 'ueditor_visual' else readonly is not False)):
                raise AccessibilityActionError('文本控件未确认可见、可用且非只读，未输入')
            bounds = cached_bounds(control.BoundingRectangle)
            if (bounds is None or not self.window.contains(bounds[0], bounds[1])
                    or not self.window.contains(bounds[2]-1, bounds[3]-1)):
                raise AccessibilityActionError('文本框未完整处于目标窗口可见区域，未输入')
        return pattern

    def _live_text_question_identity(self, control, page_key: str) -> str:
        """动作前重读当前题的小子树，不把同一原生ID当成题干未变化的证明。"""
        count = 0
        def visit(current, depth=0):
            nonlocal count
            count += 1
            if depth > 25 or count > 300:
                raise AccessibilityActionError('文本题当前子树未完整核验，未输入')
            try:
                role = current.GetPropertyValue(30101)
            except Exception:
                role = ''
            node = AccessibleNode(name=str(current.Name or ''), help=str(current.HelpText or ''),
                automation_id=str(current.AutomationId or ''), kind=str(current.ControlTypeName or ''),
                role=role if isinstance(role,str) else '', token=f'current:{count}',
                bounds=cached_bounds(current.BoundingRectangle))
            if (_is_text_input(node) or _is_ueditor_document(node)
                    or re.fullmatch(r'edui\d+_(?:toolbarbox|bottombar|scalelayer)',node.automation_id)):
                return node
            node.children = [visit(child, depth+1) for child in current.GetChildren()]
            return node
        group = visit(control)
        nodes = list(group.walk())[1:]
        number = next((n.label.strip() for n in nodes if re.fullmatch(r'\d{1,3}',n.label.strip())), '')
        kind = next((m.group(1) for n in nodes if (m:=_QUESTION_KIND_RE.fullmatch(n.label.strip()))), '')
        stem = next((child for child in group.children if child.bounds and
            any(_QUESTION_KIND_RE.fullmatch(n.label.strip()) for n in child.walk())), None)
        if not number or kind not in _TEXT_QUESTION_KINDS:
            return ''
        return _question_text_fields(group,number,kind,stem,page_key)['identity']

    def _exam_text_value(self, token, pattern) -> str:
        mode = self._exam_text_fields[token].get('mode', 'value')
        if mode == 'ueditor_visual':
            return self._read_visual_text_value(token)
        return _ueditor_value(pattern) if mode == 'ueditor' else pattern.Value

    @staticmethod
    def _text_diagnostic_node(control) -> dict:
        """只导出机械属性；绝不查询Name/Help/Value或文档URL。"""
        if control is None:
            return {}
        data = {}; errors = {}
        getters = dict(kind=lambda:control.ControlTypeName, automation_id=lambda:control.AutomationId,
            runtime_id=lambda:list(control.GetRuntimeId()), native_hwnd=lambda:control.NativeWindowHandle,
            bounds=lambda:cached_bounds(control.BoundingRectangle),
            focusable=lambda:control.IsKeyboardFocusable, enabled=lambda:control.IsEnabled,
            offscreen=lambda:control.IsOffscreen)
        for key, get in getters.items():
            try:
                value = get()
                if key == 'automation_id':
                    value = value if (isinstance(value,str) and re.fullmatch(r'[A-Za-z0-9_.: -]{0,160}',value)
                        and not re.search(r'https?|password|secret|token|auth|enc=|api.?key',value,re.I)) else '[redacted-id]'
                elif key == 'kind':
                    value = value if isinstance(value,str) and re.fullmatch(r'[A-Za-z]{0,60}',value) else None
                elif key == 'runtime_id':
                    value = value if isinstance(value,list) and len(value)<=32 and all(type(v) is int for v in value) else None
                elif key == 'native_hwnd':
                    value = value if type(value) is int else None
                elif key == 'bounds':
                    value = list(value) if value is not None else None
                elif key in {'focusable','enabled','offscreen'}:
                    value = value if isinstance(value,bool) else None
                data[key] = value
            except Exception as exc:
                errors[key] = type(exc).__name__
        if errors:
            data['property_errors'] = errors
        return data

    def _text_diagnostic_chain(self, control, *, raw=False) -> list[dict]:
        chain = []
        for _ in range(32):
            if control is None:
                break
            chain.append(self._text_diagnostic_node(control))
            try:
                if raw:
                    if self._native is None:
                        chain[-1]['parent_error'] = 'RawViewUnavailable'
                        break
                    element = self._native.RawViewWalker.GetParentElement(control.Element)
                    control = self._auto.Control(element=element) if element else None
                else:
                    control = control.GetParentControl()
            except Exception as exc:
                chain[-1]['parent_error'] = type(exc).__name__
                break
        return chain

    def _begin_text_diagnostic(self, token, *, inspection=False):
        self._text_stage = 'before'
        self.last_text_diagnostic = dict(schema=1, inspection_only=inspection, expected_hwnd=self.window.hwnd,
            generation=self._generation, keyboard_sent=False, keyboard_attempted=False, success=False,
            stages=[], clicker=dict(attempted=False))

    def _record_text_diagnostic(self, token, stage):
        from .windows import is_foreground
        data = dict(stage=stage, input_attempted=bool(getattr(self,'last_action_attempted',False)))
        target = self._controls.get(token)
        try:
            data['foreground'] = bool(is_foreground(self.window.hwnd))
        except Exception as exc:
            data['foreground'] = None;data['foreground_error'] = type(exc).__name__
        data['target'] = self._text_diagnostic_node(target)
        data['target_ancestors'] = self._text_diagnostic_chain(target)
        try:
            data['top'] = self._text_diagnostic_node(target.GetTopLevelControl()) if target else {}
        except Exception as exc:
            data['top'] = {};data['top_error'] = type(exc).__name__
        try:
            focus = self._auto.GetFocusedControl()
            data['focus_ancestors'] = self._text_diagnostic_chain(focus)
            data['focus_raw_ancestors'] = self._text_diagnostic_chain(focus,raw=True)
        except Exception as exc:
            data['focus_ancestors'] = [];data['focus_error'] = type(exc).__name__
        self.last_text_diagnostic['phase'] = stage
        self.last_text_diagnostic['stages'].append(data)

    def _finish_text_diagnostic_error(self, token, exc):
        self._record_text_diagnostic(token,self._text_stage)
        message = str(exc)
        codes = {'文本控件所在窗口或前台已变化':'window_or_foreground_changed',
            '未确认焦点属于本题同一编辑器':'editor_focus_unproven',
            '文本题实际题干或空位结构发生变化':'live_question_changed',
            '编辑器实际运行身份未确认':'editor_runtime_unproven'}
        code = next((value for prefix,value in codes.items() if message.startswith(prefix)),type(exc).__name__)
        self.last_text_diagnostic['error'] = dict(type=type(exc).__name__,code=code)
        exc.diagnostic = json.loads(json.dumps(self.last_text_diagnostic))

    @staticmethod
    def _ueditor_owns_control(current, control, expected_runtime: tuple) -> bool:
        try:
            for _ in range(30):
                if current is None:
                    return False
                if (str(getattr(current, 'ControlTypeName', '')) == 'DocumentControl'
                        and re.fullmatch(r'ueditor_\d+', str(getattr(current, 'AutomationId', '')))):
                    return (str(current.AutomationId) == str(control.AutomationId)
                        and tuple(current.GetRuntimeId()) == expected_runtime)
                current = current.GetParentControl()
        except Exception:
            return False
        return False

    def _ueditor_focus_matches(self, control, expected_runtime: tuple) -> bool:
        try:
            return self._ueditor_owns_control(self._auto.GetFocusedControl(),control,expected_runtime)
        except Exception:
            return False

    def _ueditor_container_matches(self, hit, control, expected_runtime: tuple, point, field) -> bool:
        """只接受本题内真实祖先，矩形重合或外层课程容器不能借用编辑器。"""
        if not field or str(hit.ControlTypeName) not in {'ListControl','GroupControl','PaneControl','CustomControl'}:
            return False
        hit_runtime = tuple(hit.GetRuntimeId())
        hit_bounds = cached_bounds(hit.BoundingRectangle)
        bounds = cached_bounds(control.BoundingRectangle)
        if (not hit_runtime or any(type(n) is not int for n in hit_runtime)
                or tuple(control.GetRuntimeId()) != expected_runtime or hit_bounds is None or bounds is None
                or not (hit_bounds[0] <= bounds[0] < bounds[2] <= hit_bounds[2]
                    and hit_bounds[1] <= bounds[1] < bounds[3] <= hit_bounds[3]
                    and bounds[0] < point[0] < bounds[2] and bounds[1] < point[1] < bounds[3])
                or int(hit.GetTopLevelControl().NativeWindowHandle) != self.window.hwnd):
            return False
        current, found, question = control.GetParentControl(), False, None
        for _ in range(40):
            if current is None:
                return False
            native_id = str(current.AutomationId or '')
            if re.fullmatch(r'question\d+',native_id):
                question = current
                break
            if (tuple(current.GetRuntimeId()) == hit_runtime
                    and str(current.ControlTypeName) == str(hit.ControlTypeName)
                    and cached_bounds(current.BoundingRectangle) == hit_bounds):
                found = True
            current = current.GetParentControl()
        if (not found or question is None or str(question.AutomationId) != field['question_key']
                or self._live_text_question_identity(question,field['page_key']) != field['identity']):
            return False
        editors, seen = [], set()
        def visit(node, depth=0):
            if depth > 25 or len(seen) >= 300:
                raise AccessibilityActionError('编辑器命中容器子树未完整核验')
            runtime = tuple(node.GetRuntimeId())
            if not runtime or any(type(n) is not int for n in runtime) or runtime in seen:
                raise AccessibilityActionError('编辑器命中容器身份不唯一')
            seen.add(runtime)
            native_id, kind = str(node.AutomationId or ''), str(node.ControlTypeName)
            if re.fullmatch(r'question\d+',native_id):
                raise AccessibilityActionError('编辑器命中容器跨越题目')
            if kind == 'DocumentControl':
                if not re.fullmatch(r'ueditor_\d+',native_id):
                    raise AccessibilityActionError('编辑器命中容器含未确认文档')
                editors.append((native_id,runtime,cached_bounds(node.BoundingRectangle)))
                return  # 编辑器内部正文不作为第二个输入目标。
            if kind == 'EditControl' or str(node.GetPropertyValue(30101) or '').lower() in {'textbox','textarea'}:
                raise AccessibilityActionError('编辑器命中容器含其它输入框')
            children = node.GetChildren()
            if not isinstance(children,(tuple,list)):
                raise AccessibilityActionError('编辑器命中容器子树未知')
            for child in children:
                visit(child,depth+1)
        visit(hit)
        return editors == [(str(control.AutomationId),expected_runtime,bounds)]

    @staticmethod
    def _text_hit_signature(hit):
        runtime, bounds, kind = hit.get('runtime_id'), hit.get('bounds'), hit.get('kind')
        if (not isinstance(runtime,list) or not runtime or any(type(n) is not int for n in runtime)
                or _document_bounds(bounds) is None or not isinstance(kind,str)):
            return None
        return (tuple(runtime),tuple(bounds),kind)

    def _ueditor_point_relation(self, point, control, expected_runtime: tuple, binding=None, field=None) -> str:
        """Hit ownership is evidence about the click, never keyboard focus by itself."""
        self._last_text_point_hit = {}
        try:
            hit = self._auto.ControlFromPoint(*point)
            self._last_text_point_hit = self._text_diagnostic_node(hit)
            hit_bounds = cached_bounds(hit.BoundingRectangle) if hit else None
            if (hit is None or str(hit.ControlTypeName) not in
                    {'DocumentControl','EditControl','PaneControl','TextControl','GroupControl','CustomControl','ParagraphControl','ListControl'}
                    or hit.IsOffscreen is not False or hit.IsEnabled is not True
                    or hit_bounds is None or not (hit_bounds[0] <= point[0] < hit_bounds[2]
                        and hit_bounds[1] <= point[1] < hit_bounds[3])):
                return 'unknown_or_foreign'
            if self._ueditor_owns_control(hit,control,expected_runtime):
                return 'editor'
            if self._ueditor_container_matches(hit,control,expected_runtime,point,field):
                return 'editor_container'
            # Only the hit object itself can be this exact coarse root. Walking
            # an overlay's ancestors to the course root must never count.
            if (binding and str(hit.ControlTypeName) == 'DocumentControl'
                    and str(hit.AutomationId) == 'RootWebArea'
                    and tuple(hit.GetRuntimeId()) == binding['runtime']
                    and hit_bounds == binding['bounds']
                    and int(hit.GetTopLevelControl().NativeWindowHandle) == self.window.hwnd):
                return 'course_root'
            # Some providers prune iframe descendants only in ControlView.
            current = hit
            if self._native is not None:
                for _ in range(32):
                    if current is None:
                        break
                    if (str(current.ControlTypeName) == 'DocumentControl'
                            and re.fullmatch(r'ueditor_\d+',str(current.AutomationId))):
                        return 'editor' if (str(current.AutomationId) == str(control.AutomationId)
                            and tuple(current.GetRuntimeId()) == expected_runtime) else 'unknown_or_foreign'
                    element = self._native.RawViewWalker.GetParentElement(current.Element)
                    current = self._auto.Control(element=element) if element else None
            return 'unknown_or_foreign'
        except Exception as exc:
            self._last_text_point_hit['error_type'] = type(exc).__name__
            return 'unknown_or_foreign'

    def _ueditor_point_matches(self, point, control, expected_runtime: tuple) -> bool:
        return self._ueditor_point_relation(point,control,expected_runtime) == 'editor'

    @staticmethod
    def _editor_caret_bounds(rect, bounds):
        caret = _document_bounds(rect)
        if (caret is not None and bounds[0] < caret[0] < caret[2] < bounds[2]
                and bounds[1] < caret[1] < caret[3] < bounds[3]
                and 0 < caret[2]-caret[0] <= 4
                and max(4,2*(caret[2]-caret[0])) <= caret[3]-caret[1] <= min(80,bounds[3]-bounds[1])):
            return caret
        return None

    def _ueditor_caret_focus_matches(self, token: str, expected_runtime: tuple, kwargs,
                                      click_proof=None) -> bool:
        """Chrome只报告课程根焦点时，额外要求同一课程与本空内真实原生caret。"""
        from . import windows as native_input
        field = self._exam_text_fields.get(token, {})
        binding = field.get('course_focus_binding')
        control = self._controls.get(token)
        proof = dict(accepted=False, source='native_caret', reason='course_binding_unproven')
        self.last_text_diagnostic['caret_proof'] = proof
        strict = getattr(native_input, 'native_caret_snapshot', None)
        raw = getattr(native_input, 'raw_native_caret_snapshot', None)
        def record(data):
            if not isinstance(data, dict):
                return
            mechanical = {}
            for key in ('hwnd','foreground_hwnd','thread_id','process_id','flags','hwnd_focus',
                        'hwnd_active','hwnd_caret','focus_root','active_root','caret_root'):
                value = data.get(key)
                if type(value) is int:
                    mechanical[key] = value
            for key in ('rect','client_rect'):
                value = data.get(key)
                if (isinstance(value,(list,tuple)) and len(value)==4 and
                        all(type(n) in (int,float) and math.isfinite(n) for n in value)):
                    mechanical[key] = list(value)
            proof['snapshot'] = mechanical
        try:
            if not binding or control is None:
                if callable(raw):record(raw(self.window.hwnd))
                return False
            proof.update(course_runtime=list(binding['runtime']),course_viewport=list(binding['bounds']))
            course = self._controls.get(binding['token'])
            bounds = cached_bounds(control.BoundingRectangle)
            if (course is None or tuple(control.GetRuntimeId()) != expected_runtime
                    or bounds is None or not native_input.is_foreground(self.window.hwnd)):
                proof['reason'] = 'editor_or_window_changed'
                return False
            # 本题编辑器必须仍属于登记时那个课程根，不能借用同浏览器另一页。
            ancestor = control
            for _ in range(64):
                if ancestor is None:
                    return False
                if (str(ancestor.ControlTypeName) == 'DocumentControl'
                        and str(ancestor.AutomationId) == 'RootWebArea'
                        and tuple(ancestor.GetRuntimeId()) == binding['runtime']):
                    break
                ancestor = ancestor.GetParentControl()
            else:
                return False
            viewport = binding['bounds']
            if not (viewport[0] <= bounds[0] < bounds[2] <= viewport[2]
                    and viewport[1] <= bounds[1] < bounds[3] <= viewport[3]):
                proof['reason'] = 'editor_outside_course_viewport'
                return False
            def same_course_focus():
                focused = self._auto.GetFocusedControl()
                return (focused is not None and str(focused.ControlTypeName) == 'DocumentControl'
                    and str(focused.AutomationId) == 'RootWebArea'
                    and tuple(focused.GetRuntimeId()) == binding['runtime']
                    and cached_bounds(focused.BoundingRectangle) == viewport
                    and tuple(course.GetRuntimeId()) == binding['runtime']
                    and cached_bounds(course.BoundingRectangle) == viewport
                    and course.IsOffscreen is False and course.IsEnabled is True
                    and int(course.GetTopLevelControl().NativeWindowHandle) == self.window.hwnd)
            if not same_course_focus():
                proof['reason'] = 'focused_course_document_changed'
                if callable(raw):record(raw(self.window.hwnd))
                return False
            def stable():
                self._exam_text_target(token,writable=True,**kwargs)
                return (native_input.is_foreground(self.window.hwnd) and same_course_focus()
                    and tuple(control.GetRuntimeId()) == expected_runtime
                    and cached_bounds(control.BoundingRectangle) == bounds)
            data = strict(self.window.hwnd) if callable(strict) else None
            if data is None:
                proof['reason'] = 'active_caret_unproven'
                if callable(raw):record(raw(self.window.hwnd))
            else:
                record(data)
                required = ('hwnd','foreground_hwnd','focus_root','active_root','caret_root')
                native_valid = (all(type(data.get(key)) is int and data[key] == self.window.hwnd for key in required)
                    and type(data.get('flags')) is int and data['flags'] == 1
                    and all(type(data.get(key)) is int and data[key] > 0 for key in
                        ('thread_id','process_id','hwnd_focus','hwnd_active','hwnd_caret')))
                if native_valid and self._editor_caret_bounds(data.get('rect'),bounds) and stable():
                    proof.update(accepted=True,reason='same_course_editor_caret')
                    return True
                proof['reason'] = 'caret_window_state_or_bounds_unproven'
            # 本地包装器未提供GetCaretRange便捷方法，实际COM pattern仍可查询。
            text_proof = dict(available=False,active=False,owner_matches=False)
            proof['textpattern2'] = text_proof
            try:
                pattern2 = control.GetPattern(getattr(self._auto.PatternId,'TextPattern2',10024))
                if pattern2 is not None:
                    text_proof['available'] = True
                    active, text_range = getattr(pattern2,'pattern',pattern2).GetCaretRange()
                    text_proof['active'] = type(active) in (int,bool) and active == 1
                    if text_proof['active'] and text_range is not None:
                        owner = text_range.GetEnclosingElement()
                        if not hasattr(owner,'ControlTypeName'):
                            owner = self._auto.Control.CreateControlFromElement(owner)
                        owned = self._ueditor_owns_control(owner,control,expected_runtime)
                        text_proof['owner_matches'] = owned
                        raw_rect = text_range.GetBoundingRectangles()
                        if (isinstance(raw_rect,(tuple,list)) and len(raw_rect)==4
                                and all(type(n) in (int,float) and math.isfinite(n) for n in raw_rect)):
                            x,y,w,h = raw_rect
                            rect = (x,y,x+(w if w>0 else 1),y+h) if w>=0 else None
                            caret = self._editor_caret_bounds(rect,bounds)
                            text_proof['rect'] = list(rect) if rect else None
                            if owned and caret and stable():
                                proof.update(accepted=True,source='textpattern2',reason='active_same_editor_text_range')
                                return True
            except Exception as exc:
                text_proof['error_type'] = type(exc).__name__
            # 截图caret不能独自授权；必须是本次真实点击前后都命中同一编辑器。
            callback = self._text_caret_reader
            visual = dict(configured=callable(callback),click_proven=False)
            proof['visual'] = visual
            if (not callable(callback) or not isinstance(click_proof,dict)
                    or click_proof.get('runtime') != expected_runtime or click_proof.get('bounds') != bounds
                    or click_proof.get('before') is not True or click_proof.get('after') is not True
                    or click_proof.get('clicked') is not True):
                return False
            visual['click_proven'] = True
            point = click_proof['point']
            relation = click_proof.get('before_relation')
            visual['hit_relation'] = relation
            def same_hit():
                current = self._ueditor_point_relation(point,control,expected_runtime,binding,field)
                return (current == relation and (relation != 'editor_container'
                    or self._text_hit_signature(self._last_text_point_hit) == click_proof.get('before_hit_signature')))
            if (relation not in {'editor','course_root','editor_container'} or click_proof.get('after_relation') != relation
                    or not same_hit() or not stable()):
                proof['reason'] = 'visual_click_target_changed'
                return False
            rect = callback(bounds)
            caret = self._editor_caret_bounds(rect,bounds)
            visual['rect'] = list(caret) if caret else None
            # The first fresh blink must be at this click's first-line insertion point.
            # Later chunks can move it while typing, but must prove a fresh blink again.
            near_click = bool(caret and caret[0]-20 <= point[0] <= caret[2]+20
                and caret[1] <= point[1] <= caret[3])
            if not click_proof.get('visual_established') and not near_click:
                proof['reason'] = 'visual_caret_not_at_this_click'
                return False
            if (caret and stable() and same_hit()
                    and stable()):
                click_proof['visual_established'] = True
                proof.update(accepted=True,source='visual_caret',reason='fresh_caret_after_same_editor_click')
                return True
            proof['reason'] = 'visual_caret_unknown_or_changed'
            return False
        except Exception as exc:
            proof.update(reason='caret_proof_unavailable', error_type=type(exc).__name__)
            return False

    def _focus_ueditor_target(self, token, kwargs, *, allow_focus_only=False):
        from . import windows as native_input
        control = self._controls[token]
        if self._exam_text_fields.get(token, {}).get('focus_only') and not allow_focus_only:
            raise AccessibilityActionError('只聚焦令牌不能用于普通编辑器操作，先重新读取')
        kwargs = dict(kwargs, allow_focus_only=allow_focus_only)
        self._text_stage = 'validate_runtime'
        runtime = tuple(control.GetRuntimeId())
        if (not runtime or not all(type(value) is int for value in runtime)
                or runtime != self._exam_text_fields[token].get('editor_runtime')):
            raise AccessibilityActionError('编辑器实际运行身份未确认，未输入')
        self.last_text_diagnostic['expected_editor_runtime'] = list(runtime)
        click_proof = None
        def focus_check():
            def reject(reason):
                proof = self.last_text_diagnostic.get('caret_proof')
                if isinstance(proof, dict):
                    proof.update(accepted=False, reason=reason)
                return False
            try:
                self._exam_text_target(token, writable=True, **kwargs)
                if tuple(control.GetRuntimeId()) != runtime:
                    return reject('editor_runtime_changed')
                if self._ueditor_focus_matches(control, runtime):
                    self.last_text_diagnostic['focus_proof_source'] = 'uia_editor'
                    return True
                matched = self._ueditor_caret_focus_matches(token, runtime, kwargs, click_proof)
                self.last_text_diagnostic['focus_proof_source'] = self.last_text_diagnostic['caret_proof']['source'] if matched else None
                return matched
            except Exception:
                return reject('focus_preflight_changed')
        if not native_input.is_foreground(self.window.hwnd):
            raise AccessibilityActionError('编辑器所在窗口不是前台，未输入')
        self._text_stage = 'set_focus'
        try:
            returned = control.SetFocus()
            self.last_text_diagnostic['set_focus'] = dict(returned=returned if isinstance(returned,bool) else None,
                return_kind=type(returned).__name__,returned_normally=True)
        except Exception as exc:
            self.last_text_diagnostic['set_focus'] = dict(returned_normally=False,error_type=type(exc).__name__)
        self._record_text_diagnostic(token,'after_set_focus')
        if not focus_check():
            if not native_input.is_foreground(self.window.hwnd):
                raise AccessibilityActionError('编辑器聚焦期间前台改变，未输入')
            self._exam_text_target(token, writable=True, **kwargs)
            rect = cached_bounds(control.BoundingRectangle)
            # Empty rich editors may only focus in their first text line; the
            # document centre can be blank page space below that editable line.
            interior = (math.floor(rect[0])+1, math.floor(rect[1])+1,
                math.ceil(rect[2])-1, math.ceil(rect[3])-1)
            if interior[0] > interior[2] or interior[1] > interior[3]:
                raise AccessibilityActionError('编辑器范围内无安全聚焦位置，未输入')
            point = [max(interior[0], min(interior[2], math.floor(rect[0]+min(16,(rect[2]-rect[0])/2)))),
                max(interior[1], min(interior[3], math.floor(rect[1]+min(16,(rect[3]-rect[1])/2))))]
            clicker = native_input.Clicker()
            self._text_stage = 'focus_click'
            report = self.last_text_diagnostic['clicker']
            report.update(attempted=True,point=point)
            binding = self._exam_text_fields[token].get('course_focus_binding')
            field = self._exam_text_fields[token]
            before_relation = self._ueditor_point_relation(point,control,runtime,binding,field)
            click_proof = dict(runtime=runtime,bounds=rect,point=point,clicked=False,
                before=before_relation in {'editor','course_root','editor_container'},after=False,
                before_relation=before_relation,before_hit_signature=self._text_hit_signature(self._last_text_point_hit))
            report['hit_before'] = click_proof['before']
            report['hit_before_relation'] = before_relation
            report['hit_before_node'] = self._last_text_point_hit
            try:
                returned = clicker.click(*report['point'])
                report.update(returned_normally=True,returned=returned if isinstance(returned,bool) else None,
                    return_kind=type(returned).__name__)
            except Exception as exc:
                report.update(returned_normally=False,error_type=type(exc).__name__)
                raise AccessibilityActionError('编辑器聚焦点击未确认，未输入') from exc
            finally:
                method = getattr(clicker,'last_method',None)
                report['last_method'] = method if isinstance(method,str) and re.fullmatch(r'[A-Za-z0-9_+/-]{0,100}',method) else None
                error = getattr(clicker,'last_error',None)
                report['last_error'] = next((prefix for prefix in ('目标不在虚拟桌面内','物理坐标核验失败',
                    'SendInput 点击返回','输入前光标位置已变化','鼠标无法移动到目标坐标')
                    if isinstance(error,str) and error.startswith(prefix)), 'present-unclassified' if isinstance(error,str) and error else None)
                for key in ('last_before','last_after'):
                    value = getattr(clicker,key,None)
                    report[key] = list(value) if isinstance(value,(list,tuple)) and len(value)==2 and all(type(n)is int for n in value) else None
                self._record_text_diagnostic(token,'after_focus_click')
            if returned is False:
                raise AccessibilityActionError('编辑器聚焦点击未确认，未输入')
            after_relation = self._ueditor_point_relation(point,control,runtime,binding,field)
            same_container = (after_relation != 'editor_container' or
                self._text_hit_signature(self._last_text_point_hit) == click_proof['before_hit_signature'])
            click_proof.update(clicked=True,after=after_relation in {'editor','course_root','editor_container'}
                and same_container,after_relation=after_relation)
            report['hit_after'] = click_proof['after']
            report['hit_after_relation'] = after_relation
            report['hit_after_node'] = self._last_text_point_hit
        confirmed = focus_check()
        self._text_stage = 'verify_focus'
        if not confirmed:
            raise AccessibilityActionError('未确认焦点属于本题同一编辑器，未输入')
        self._record_text_diagnostic(token,'focus_verified')
        return focus_check

    def inspect_exam_text_focus(self, token: str, *, page_key: str, question_key: str,
                                question_number: str, identity: str) -> dict:
        """只聚焦并诊断本题编辑器；绝不发键盘、填值或提交，结束后必须重读。"""
        self.last_action_attempted = False
        self.last_action = ''
        self._begin_text_diagnostic(token,inspection=True)
        self._record_text_diagnostic(token,'before')
        kwargs=dict(page_key=page_key,question_key=question_key,question_number=question_number,identity=identity)
        try:
            focus_only = token not in self._exam_text_fields and token in self._exam_text_focus_fields
            if focus_only:
                # 仅本次只聚焦检查临时绑定；默认读/写入口仍拒绝此能力。
                self._exam_text_fields[token] = dict(self._exam_text_focus_fields[token])
            self._exam_text_target(token,writable=True,allow_focus_only=focus_only,**kwargs)
            if self._exam_text_fields[token].get('mode') not in {'ueditor','ueditor_visual'}:
                raise AccessibilityActionError('聚焦诊断仅支持已确认UEditor，未操作其他控件')
            self._focus_ueditor_target(token,kwargs,allow_focus_only=focus_only)
            self.last_text_diagnostic['success'] = True
            self.last_action = 'UIA 编辑器聚焦诊断完成，未填写'
        except Exception as exc:
            self._finish_text_diagnostic_error(token,exc)
        finally:
            self._controls.clear()
            self._ancestors.clear()
            self._offscreen.clear()
            self._document_tokens.clear()
            self._exam_text_fields.clear()
            self._exam_text_focus_fields.clear()
            self._snapshot_page_key = ''
            self.last_tree = None
        return json.loads(json.dumps(self.last_text_diagnostic))

    def _replace_ueditor_text(self, token, text, kwargs, expected_value) -> None:
        from . import windows as native_input
        focus_check = self._focus_ueditor_target(token,kwargs)
        latest_pattern = self._exam_text_target(token, writable=True, **kwargs)
        if self._exam_text_value(token, latest_pattern) != expected_value:
            raise AccessibilityActionError('编辑器聚焦期间内容已变化，保留当前值，未输入')
        self.last_action_attempted = True
        self._text_stage = 'keyboard_input'
        self.last_text_diagnostic.update(keyboard_attempted=True,keyboard_sent=None)
        if native_input.replace_focused_text(text, self.window.hwnd, focus_check=focus_check) is not True:
            raise AccessibilityActionError('编辑器键盘输入结果未知，先重新读取，未重复输入')
        self.last_text_diagnostic['keyboard_sent'] = True

    def read_exam_text(self, token: str, *, page_key: str, question_key: str,
                       question_number: str, identity: str) -> str:
        """读取本代本题真实ValuePattern，不以标签或占位文字代替已填写值。"""
        try:
            pattern = self._exam_text_target(token, page_key=page_key, question_key=question_key,
                question_number=question_number, identity=identity)
            actual = self._exam_text_value(token, pattern)
            if not isinstance(actual, str):
                raise AccessibilityActionError('文本框当前值读取不完整，先重新读取')
            return actual
        except Exception as exc:
            self._controls.clear()
            self._exam_text_fields.clear()
            self._exam_text_focus_fields.clear()
            if isinstance(exc, AccessibilityActionError):
                raise
            raise AccessibilityActionError(f'文本框读取失效（{type(exc).__name__}），先重新读取') from exc

    def set_exam_text(self, token: str, text: str, *, page_key: str, question_key: str,
                      question_number: str, identity: str, expected_value: str) -> str:
        """比较当前值后只发送一次SetValue；结果不明必须重新读取，绝不补打按键。"""
        self.last_action_attempted = False
        self.last_action = ''
        self._begin_text_diagnostic(token)
        self._record_text_diagnostic(token,'before_write')
        if (not isinstance(text, str) or not text.strip() or len(text) > 20000
                or any(ord(char) < 32 and char not in '\r\n\t' for char in text)
                or not isinstance(expected_value, str)):
            error = AccessibilityActionError('填空内容或预期旧值无效，未输入')
            self._finish_text_diagnostic_error(token,error)
            raise error
        if (self._exam_text_fields.get(token, {}).get('mode') == 'ueditor_visual'
                and (len(text) > 64 or any(char in text for char in '\r\n\t'))):
            error = AccessibilityActionError('编辑器截图读值仅支持64字符内单行答案，未输入')
            self._finish_text_diagnostic_error(token,error)
            raise error
        try:
            pattern = self._exam_text_target(token, page_key=page_key, question_key=question_key,
                question_number=question_number, identity=identity, writable=True)
            mode = self._exam_text_fields[token].get('mode', 'value')
            actual = self._exam_text_value(token, pattern)
            if not isinstance(actual, str):
                raise AccessibilityActionError('文本框当前值未知，未输入')
            if actual == text:
                self.last_action = 'UIA 文本已匹配'
                self.last_text_diagnostic['success'] = True
                self._record_text_diagnostic(token,'already_matched_no_input')
                return actual
            if actual != expected_value:
                raise AccessibilityActionError('文本框内容已变化，保留当前值，未输入')
            if mode in {'ueditor', 'ueditor_visual'}:
                self._replace_ueditor_text(token, text, dict(page_key=page_key, question_key=question_key,
                    question_number=question_number, identity=identity), expected_value)
            else:
                pattern = self._exam_text_target(token, page_key=page_key, question_key=question_key,
                    question_number=question_number, identity=identity, writable=True)
                if pattern.Value != expected_value:
                    raise AccessibilityActionError('文本框内容在输入前变化，未覆盖')
                self.last_action_attempted = True
                self._text_stage = 'value_set'
                if pattern.SetValue(text, waitTime=.1) is not True:
                    raise AccessibilityActionError('文本输入结果未确认，先重新读取，未重复输入')
            observed = None
            for attempt in range(3):
                self.last_text_diagnostic['readback_attempts'] = attempt+1
                try:
                    pattern = self._exam_text_target(token, page_key=page_key, question_key=question_key,
                        question_number=question_number, identity=identity, writable=True)
                    observed = self._exam_text_value(token, pattern)
                    if observed == text:
                        break
                except Exception:
                    observed = None
                if attempt < 2:
                    time.sleep(.1)
            if not isinstance(observed, str) or observed != text:
                self._text_stage = 'readback_unconfirmed'
                raise AccessibilityActionError('文本输入后读回不一致或未知，先重新读取，未重复输入')
            self.last_action = ('UIA 编辑器聚焦输入并截图读回确认' if mode == 'ueditor_visual' else
                'UIA 编辑器聚焦输入并读回确认' if mode == 'ueditor' else 'UIA 文本填写并读回确认')
            self.last_text_diagnostic['success'] = True
            self._record_text_diagnostic(token,'readback_verified')
            return observed
        except Exception as exc:
            self._finish_text_diagnostic_error(token,exc)
            if isinstance(exc, AccessibilityActionError):
                raise
            raise AccessibilityActionError(f'文本输入结果未知（{type(exc).__name__}），先重新读取，未重复输入',
                diagnostic=json.loads(json.dumps(self.last_text_diagnostic))) from exc
        finally:
            if self.last_action_attempted:
                self._controls.clear()
                self._exam_text_fields.clear()
                self._exam_text_focus_fields.clear()

    def reveal(self, token: str) -> bool:
        """只滚动目标的祖先，不触发按钮；随后必须重新读取树再决定操作。"""
        if token not in self._controls or not token.startswith(f'{self._generation}:'):
            raise AccessibilityActionError('页尾目标已过期，需重新读取')
        attempted = False
        try:
            for key in self._ancestors.get(token,())+(token,):
                control = self._controls.get(key)
                pattern = control.GetPattern(self._auto.PatternId.ScrollItemPattern) if control else None
                if pattern:
                    try:
                        attempted = bool(pattern.ScrollIntoView(waitTime=.1)) or attempted
                    except Exception:
                        # 某些浏览器祖先宣称支持模式，但实际不允许滚动；继续试真正的正文子项。
                        continue
            return attempted
        except Exception as exc:
            self._controls.clear()
            raise AccessibilityActionError('滚动页尾目标时控件变化，需重新读取') from exc
        finally:
            self._controls.clear()  # 显露后必须读取新一代控件，不能直接激活旧令牌。

    def scroll_document_to_end(self, token: str) -> bool:
        """仅操作本代已确认的内层文档自身，绝不退回正文或祖先滚动。"""
        self.last_action_attempted = False
        if (token not in self._document_tokens or token not in self._controls
                or not token.startswith(f'{self._generation}:')):
            raise AccessibilityActionError('文档目标未确认或已过期，需重新读取')
        try:
            pattern_id = getattr(self._auto.PatternId, 'ScrollPattern', None)
            control = self._controls[token]
            pattern = control.GetPattern(pattern_id) if pattern_id is not None else None
            if not pattern or not pattern.VerticallyScrollable:
                return False
            self.last_action_attempted = True
            if not pattern.SetScrollPercent(-1, 100, waitTime=.1):
                raise AccessibilityActionError('已请求内层文档滚动但未确认，先重新读取，未补发滚动')
            self.last_action = 'UIA 内层文档滚动到末页'
            return True
        except Exception as exc:
            if isinstance(exc, AccessibilityActionError):
                raise
            raise AccessibilityActionError('内层文档滚动控件已变化，需重新读取') from exc
        finally:
            self._controls.clear()
            self._document_tokens.clear()

    def scroll_body_to_end(self, token: str) -> bool:
        """仅在正文及其祖先中寻找滚动容器；不遍历右侧目录的滚动条。"""
        return self._scroll_body_percent(token,100)

    def scroll_body_to_start(self, token: str) -> bool:
        return self._scroll_body_percent(token,0)

    def _scroll_body_percent(self, token: str, percent: int) -> bool:
        if token not in self._controls or not token.startswith(f'{self._generation}:'):
            raise AccessibilityActionError('正文目标已过期，需重新读取')
        pattern_id = getattr(self._auto.PatternId,'ScrollPattern',None)
        if pattern_id is None:
            return False
        try:
            for key in reversed(self._ancestors.get(token,())+(token,)):
                control = self._controls.get(key)
                pattern = control.GetPattern(pattern_id) if control else None
                if pattern and pattern.VerticallyScrollable:
                    return bool(pattern.SetScrollPercent(-1,percent,waitTime=.1))
            return False
        except Exception as exc:
            self._controls.clear()
            raise AccessibilityActionError('正文滚动容器已变化，需重新读取') from exc
        finally:
            self._controls.clear()

    def diagnostic_tree(self) -> dict:
        """导出最近缓存中的正文节点，不访问其它标签或再次跨进程读取。"""
        nodes = []
        if self.last_tree:
            def visit(node, parent='', depth=0):
                def clean(value):
                    return value.split('?',1)[0][:1200] if '://' in value else value[:1200]
                nodes.append(dict(token=node.token,label=clean(node.label),id=node.automation_id,
                    role=node.role,kind=node.kind,value=clean(node.value),bounds=node.bounds,
                    selected=node.selected,offscreen=node.offscreen,enabled=node.enabled,parent=parent,depth=depth))
                for child in node.children:
                    visit(child,node.token,depth+1)
            visit(self.last_tree)
        return dict(nodes=nodes,node_count=len(nodes),
            question_headers=sum(bool(re.match(r'^\d{1,3}\s*[.、．]?\s*[【\[(（]\s*(?:单选题|多选题|判断题|填空题|简答题)',n['label'])) for n in nodes),
            choice_controls=sum(n['kind'] in {'RadioButtonControl','CheckBoxControl'} for n in nodes),
            question_text_complete=False,
            note='树完整不等于题目完整；此导出不参与自动作答')

    def activate(self, token: str, click) -> None:
        """原生语义操作不依赖屏幕坐标；只有坐标回退才要求滚到可见。"""
        self.last_action_attempted = False
        control = self._controls.get(token)
        if control is None or not token.startswith(f"{self._generation}:"):
            raise AccessibilityActionError("操作目标已过期，需要重新扫描")
        self.last_action = ""
        try:
            self._activate_control(token, control, click)
        except Exception as exc:
            self._controls.clear()
            if isinstance(exc, AccessibilityActionError):
                raise
            raise AccessibilityActionError(f"浏览器控件已变化，重新定位（{type(exc).__name__}）") from exc

    def _activate_control(self, token, control, click):
        auto = self._auto
        invoke = control.GetPattern(auto.PatternId.InvokePattern)
        if invoke:
            self.last_action_attempted = True
            if not invoke.Invoke(waitTime=0.1):
                raise AccessibilityActionError("浏览器未确认按钮操作，先复核当前播放状态")
            self.last_action = "UIA Invoke" + ("（屏幕外控件）" if self._offscreen.get(token) else "")
            return
        legacy_id = getattr(auto.PatternId, "LegacyIAccessiblePattern", None)
        legacy = control.GetPattern(legacy_id) if legacy_id is not None else None
        if legacy and legacy.DefaultAction:
            self.last_action_attempted = True
            if not legacy.DoDefaultAction(waitTime=0.1):
                raise AccessibilityActionError("浏览器未确认默认动作，先重新读取页面")
            self.last_action = "UIA 默认动作"
            return
        # 嵌套 iframe 中仅滚动按钮不一定能移动外层正文，按外到内依次滚动祖先。
        for ancestor in self._ancestors.get(token, ()) + (token,):
            target = self._controls.get(ancestor)
            scroll = target.GetPattern(auto.PatternId.ScrollItemPattern) if target else None
            if scroll:
                scroll.ScrollIntoView(waitTime=0.1)
        if control.IsOffscreen:
            control.SetFocus()
        if control.IsOffscreen:
            raise AccessibilityActionError("目标尚未滚到可见区域，重新定位后再操作")
        rect = control.BoundingRectangle
        if control.IsOffscreen:
            raise AccessibilityActionError("滚动后目标位置改变，需要重新定位")
        x, y = int((rect.left + rect.right) / 2), int((rect.top + rect.bottom) / 2)
        if rect.right <= rect.left or rect.bottom <= rect.top or not self.window.contains(x, y):
            raise AccessibilityActionError("按钮未处于目标窗口可见区域")
        self.last_action_attempted = True
        click(x, y, "整页任务清单定位的控件")
        self.last_action = "重新定位后点击"
