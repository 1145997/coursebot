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

from .course_state import CourseSnapshot, CourseVideo, CourseDocument, DocumentPage, PendingChapter
from .vision import parse_time_text


class AccessibilityActionError(RuntimeError):
    """控件移动或失效后必须重新读取，再按当前状态决定操作。"""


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
    # 跳过浏览器有时提供的嵌套 video/region 重复壳，只保留最外层播放器。
    players: list[AccessibleNode] = []
    def collect(node):
        if is_player(node):
            players.append(node)
        else:
            for child in node.children:
                collect(child)
    collect(main)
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
    tab_bar = next((node for node in ordered if node.automation_id == "prev_tab"), None)
    tab_nodes = [node for node in ordered if node.role in {"option", "tab"}]
    if tab_bar:
        tab_nodes += [node for node in tab_bar.walk() if re.fullmatch(r"dct\d+", node.automation_id)]
    if not snapshot.videos:
        video_tab = next((node for node in tab_nodes if
                          re.fullmatch(r"\d*\s*(?:学习)?视频", node.label) and node.token), None)
        if video_tab:
            snapshot.video_tab_token = video_tab.token
            snapshot.video_tab_selected = video_tab.selected
    quiz_tab = next((node for node in tab_nodes if
                     re.fullmatch(r"\d*\s*(?:章节测验|学习测验)", node.label) and node.token), None)
    if quiz_tab:
        snapshot.quiz_tab_token = quiz_tab.token
    main = next((node for node in ordered if node.automation_id == "mainid"), root)
    main_nodes = list(main.walk())
    if main is not root and main.children:
        header = main.children[0]
        if header.automation_id not in {'pageDiv','qqqq','selector','prev_tab'}:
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
          and not markers and not snapshot.video_tab_token and not snapshot.quiz_tab_token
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
                         if (match := re.fullmatch(r'[【\[]?(单选题|多选题|判断题)[】\]]?', node.label.strip()))), '')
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
                stem = next((child.bounds for child in group.children if child.bounds and
                    any(re.fullmatch(r'[【\[]?(单选题|多选题|判断题)[】\]]?', part.label.strip())
                        for part in child.walk())), None)
                type_bounds = next((node.bounds for node in nodes if node.bounds and
                    re.fullmatch(r'[【\[]?(单选题|多选题|判断题)[】\]]?', node.label.strip())), None)
                review_bounds = next((node.bounds for node in nodes if node.bounds and
                    re.fullmatch(r'我的答案\s*[:：]?', node.label.strip())), None)
                option_areas = [child.bounds for child in group.children if stem and group.bounds and child.bounds
                    and child.bounds[1] >= stem[3] and child.bounds[3] <= (review_bounds[1] if review_bounds else group.bounds[3])
                    and child.bounds[2]-child.bounds[0] > (group.bounds[2]-group.bounds[0])*.6
                    and child.bounds[3]-child.bounds[1] > 40]
                option_bounds = option_areas[0] if len(option_areas)==1 else None
                snapshot.quiz_question_controls.append(dict(number=number,kind=kind,key=group.automation_id,
                    bounds=group.bounds,stem_bounds=stem,type_bounds=type_bounds,
                    review_bounds=review_bounds,option_bounds=option_bounds,choices=choices))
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
        self.last_action = ""
        self.last_tree: AccessibleNode | None = None

    def close(self):
        self._controls.clear()
        self._ancestors.clear()
        self._offscreen.clear()
        self._document_tokens.clear()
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

    def _read_cached(self) -> CourseSnapshot:
        """批量抓取原生树缓存，避开逐属性跨进程遍历浏览器标签栏。"""
        started = time.monotonic()
        self._generation += 1
        self._controls.clear()
        self._ancestors.clear()
        self._offscreen.clear()
        self._document_tokens.clear()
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
                    50033:"PaneControl",50025:"CustomControl"}.get(value(element,"type"), "")
            token = f"{self._generation}:{count}"
            url = string(element, "value") or string(element, "legacy_value")
            node = AccessibleNode(
                name=string(element, "name"), help=string(element, "help"),
                automation_id=string(element, "id"), role=string(element, "role"),
                kind=kind, value=url, token=token,
            )
            node.selected = native_selection_state(kind,node.role,value(element,'selected'),
                value(element,'toggle'),value(element,'toggle_available'))
            node.bounds = cached_bounds(value(element,"bounds"))
            for key in ("offscreen","enabled"):
                raw = value(element,key)
                if isinstance(raw,(bool,int)):
                    setattr(node,key,bool(raw))
            self._controls[token] = self._auto.Control(element=element)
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
        documents = [node for node in tree.walk() if node.kind == "DocumentControl"]
        diagnostics = {
            "strategy": "native-cache", "nodes": count, "documents": len(documents),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "document_titles": [node.name.split("?")[0][:100] for node in documents[:10]],
        }
        document = select_course_document(tree)
        if document is None:
            self._controls.clear()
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
        tab_candidates = []
        def inspect_tabs(node, parents=()):
            if re.fullmatch(r"\d*\s*(?:视频|学习视频|章节测验|学习测验)", node.label):
                tab_candidates.append({"label": node.label, "id": node.automation_id, "role": node.role,
                                       "parents": list(parents[-5:])})
            label = node.label.split("?")[0][:60]
            for child in node.children:
                inspect_tabs(child, parents + (f"{node.automation_id}|{node.role}|{label}",))
        inspect_tabs(document)
        diagnostics["task_tabs"] = tab_candidates[:30]
        if not result.complete:
            self._controls.clear()
        return result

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
            result = snapshot_from_tree(tree, not truncated,
                                        "浏览器可访问性树读取不完整，请重试扫描" if truncated else "")
            self._document_tokens = {document.viewport_token for document in result.documents
                if result.complete and document.viewport_token and document.viewport_bounds and not document.problem}
            if not result.complete or not result.page_key:
                self._controls.clear()
            return result
        except Exception as exc:
            return CourseSnapshot("", complete=False, problem=f"整页可访问性读取失败：{type(exc).__name__}")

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
