from __future__ import annotations

import hashlib
import re
from collections.abc import MutableMapping
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

import cv2
import numpy as np

from .ocr import OcrLine, compact_text, normalize_text, similarity

TIME_RE = re.compile(
    r"(?<![\d:])(\d{1,3})\s*[:：]\s*(\d{1,2})\s*[/／|]\s*(\d{1,3})\s*[:：]\s*(\d{1,2})(?![\d:])"
)
SECTION_RE = re.compile(r"^(?:第\s*)?(\d+(?:\.\d+){1,3})\s*[、.．]?\s*(.+)$")
OPTION_RE = re.compile(r"^\s*([A-H])\s*[.．、:：)）]\s*(\S.*)$")
OPTION_SPACE_RE = re.compile(r"^\s*([A-H])\s+(\S.*)$")
OPTION_ONLY_RE = re.compile(r"^\s*([A-H])\s*$")
OPTION_LETTER_RE = re.compile(r"^\s*([A-H])\s*[.．、:：)）]?\s*$")
_JUDGMENT_CANONICAL = frozenset(("对", "错", "正确", "错误", "是", "否"))
# 弹题选项的圆形控件和讲义虚线可能被 OCR 混入行首/行尾或字母与“对/错”之间。
# 仅对判断题的规范标签容忍这类装饰噪声，避免把正文长句当成选项。
_JUDGMENT_OPTION_NOISE = r"[\s\-–—―_.·•|!Il1○〇~]"
_JUDGMENT_OPTION_RE = re.compile(
    rf"^{_JUDGMENT_OPTION_NOISE}*([A-H])\s*[.．、:：)）]\s*"
    rf"{_JUDGMENT_OPTION_NOISE}*(正确|错误|对|错|是|否){_JUDGMENT_OPTION_NOISE}*$"
)
QUESTION_NO_RE = re.compile(r"第\s*(\d+)\s*题")
_QUESTION_KINDS = r"单选题|多选题|判断题|填空题|简答题"
# OCR 偶尔漏掉题头一侧括号（例如“5判断题】”）；至少保留一侧括号才能算题头，
# 仍须题号、题型与边界相邻，避免把普通正文行当成新题。
QUESTION_RE = re.compile(
    r"^\s*(\d{1,3})\s*[.．、]?\s*"
    rf"(?=[【\[\(（]|(?:{_QUESTION_KINDS})\s*[】\]\)）])"
    rf"(?:[【\[\(（]\s*)?({_QUESTION_KINDS})\s*[】\]\)）]?\s*(.*)$"
)
_QUESTION_HEADER_HINT_RE = re.compile(
    rf"^\s*\d{{1,3}}\s*[.．、]?\s*(?:[【\[\(（]\s*)?(?:{_QUESTION_KINDS})"
)
TOTAL_RE = re.compile(r"题量\s*[:：]\s*(\d+)")

UI_NOISE = {
    "返回课程",
    "章节详情",
    "目录",
    "讨论",
    "笔记",
    "标注",
    "搜索",
    "写笔记",
    "知识点",
    "任务点",
    "AI助教",
    "聊天",
    "学生学习页面",
}


@dataclass
class TimeReading:
    current: float
    duration: float
    line: OcrLine
    raw: str

    @property
    def percent(self) -> float:
        if self.duration <= 0:
            return 0.0
        return max(0.0, min(1.0, self.current / self.duration))

    def current_text(self) -> str:
        return format_seconds(self.current)

    def duration_text(self) -> str:
        return format_seconds(self.duration)


@dataclass
class VideoTask:
    """同一屏里的一个播放器；坐标均相对于窗口截图。"""

    bounds: tuple[int, int, int, int]
    label: OcrLine | None = None
    completed: bool | None = None
    time: TimeReading | None = None


@dataclass
class SectionRow:
    number: str
    title: str
    line: OcrLine
    level: int
    completed: bool = False
    pending_tasks: int | None = None

    @property
    def key(self) -> str:
        return self.number

    @property
    def display(self) -> str:
        return f"{self.number} {self.title}".strip()


@dataclass
class QuizOption:
    letter: str
    text: str
    line: OcrLine
    selected: bool = False
    control_center: tuple[int, int] | None = None
    control_radius: int | None = None


@dataclass
class QuizView:
    detected: bool = False
    kind: str = "选择题"
    question: str = ""
    options: list[QuizOption] = field(default_factory=list)
    submit: OcrLine | None = None
    next_button: OcrLine | None = None
    feedback: str = ""
    is_result: bool = False
    multiple_sets: bool = False
    signature: str = ""
    result_verdict: str = ""

    def option_map(self) -> dict[str, QuizOption]:
        return {o.letter: o for o in self.options}


@dataclass
class ExamQuestion:
    number: str
    kind: str
    text: str
    start: OcrLine
    options: list[QuizOption] = field(default_factory=list)
    complete: bool = True
    layout_scale: float | None = None
    native_key: str = ''
    text_fields: list[dict] = field(default_factory=list)
    text_identity: str = ''
    native_stem: str = ''
    text_review_structure_complete: bool = False
    text_review_question_bounds: tuple[int, int, int, int] | None = None
    text_review_anchor_bounds: tuple[int, int, int, int] | None = None
    case_identity: str = ''
    parent_number: str = ''
    child_number: str = ''
    case_question_bounds: tuple[int, int, int, int] | None = None
    case_review_bounds: tuple[int, int, int, int] | None = None
    case_review_region_bounds: tuple[int, int, int, int] | None = None
    image_options: bool = False

    @property
    def key(self) -> str:
        return self.number

    @property
    def display(self) -> str:
        return f"{self.number}【{self.kind}】{self.text}".strip()


@dataclass
class ExamFeedback:
    question: ExamQuestion
    answer: list[str] = field(default_factory=list)
    verdict: str = "unknown"
    evidence: str = ""


@dataclass
class ExamPage:
    detected: bool = False
    questions: list[ExamQuestion] = field(default_factory=list)
    submit: OcrLine | None = None
    confirm: bool = False
    confirm_submit: OcrLine | None = None
    cancel: OcrLine | None = None
    result: bool = False
    passed: bool = False
    result_evidence: str = ""
    next_button: OcrLine | None = None
    quiz_tab: OcrLine | None = None
    total: int | None = None
    alert: str = ""
    review: bool = False
    retry_required: bool = False
    retry_dialog: bool = False
    retry_cancel: OcrLine | None = None
    retry_confirm: OcrLine | None = None
    retry_button: OcrLine | None = None
    feedback: list[ExamFeedback] = field(default_factory=list)
    compound: bool = False
    expected_question_keys: tuple[str, ...] = ()
    structure_complete: bool = False
    parent_total: int | None = None

    @property
    def answered_count(self) -> int:
        return sum(1 for q in self.questions if q.options)


@dataclass
class PageView:
    width: int
    height: int
    lines: list[OcrLine]
    time: TimeReading | None = None
    sections: list[SectionRow] = field(default_factory=list)
    current_idx: int | None = None
    current_evidence: str = ""
    page_title: str = ""
    page_title_line: OcrLine | None = None
    quiz: QuizView = field(default_factory=QuizView)
    exam: ExamPage = field(default_factory=ExamPage)
    next_button: OcrLine | None = None
    resume_button: OcrLine | None = None
    start_button: OcrLine | None = None
    quiz_entry: OcrLine | None = None
    completion_line: OcrLine | None = None
    task_line: OcrLine | None = None
    task_completed: bool | None = None
    times: list[TimeReading] = field(default_factory=list)
    videos: list[VideoTask] = field(default_factory=list)
    active_video: VideoTask | None = None


def format_seconds(value: float) -> str:
    total = max(0, int(round(value)))
    m, s = divmod(total, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_time_text(text: str) -> tuple[float, float] | None:
    text = normalize_text(text)
    # 浅色控制栏的零常被 OCR 读成字母 O，只在完整时间格式前纠正。
    text = re.sub(r"(?<!\w)[Oo](?=\s*:\s*\d{1,2}\s*[/／|])", "0", text)
    m = TIME_RE.search(text)
    if not m:
        return None
    a, b, c, d = (int(x) for x in m.groups())
    if b >= 60 or d >= 60:
        return None
    current = a * 60 + b
    duration = c * 60 + d
    if duration <= 1 or current > duration + 3:
        return None
    if duration > 6 * 3600:
        return None
    return float(current), float(duration)


def find_time_readings(lines: Iterable[OcrLine]) -> list[TimeReading]:
    candidates: list[TimeReading] = []
    for line in lines:
        parsed = parse_time_text(line.text)
        if not parsed:
            continue
        candidates.append(TimeReading(parsed[0], parsed[1], line, line.text))
    candidates.sort(key=lambda t: (t.line.y0, t.line.x0))
    return candidates


def find_time_reading(lines: Iterable[OcrLine]) -> TimeReading | None:
    candidates = find_time_readings(lines)
    return candidates[0] if candidates else None


def find_video_tasks(
    image: np.ndarray, lines: list[OcrLine], readings: list[TimeReading]
) -> list[VideoTask]:
    """将任务点、完成状态、时间关联起来，不要求视频画面为黑色。"""
    h, w = image.shape[:2]
    content_right = int(w * 0.72)
    labels: list[OcrLine] = []
    for line in sorted(lines, key=lambda item: item.y0):
        text = compact_text(line.text)
        if line.x0 >= content_right or not text.startswith("任务点"):
            continue
        if "完成条件" in text or len(text) > 12:
            continue
        if labels and abs(line.cy - labels[-1].cy) < line.height:
            continue
        labels.append(line)
    videos: list[VideoTask] = []
    used: set[int] = set()
    for index, label in enumerate(labels):
        bottom = labels[index + 1].y0 - 8 if index + 1 < len(labels) else h - 2
        matches = [
            (i, reading) for i, reading in enumerate(readings)
            if label.y1 < reading.line.cy < bottom and reading.line.x0 < content_right
        ]
        reading = matches[0][1] if matches else None
        if matches:
            used.add(matches[0][0])
        completed = True if "已完成" in compact_text(label.text) else None
        if "未完成" in compact_text(label.text):
            completed = False
        if completed is None:
            x0, x1 = max(0, label.x0 - 40), max(0, label.x0 - 2)
            y0, y1 = max(0, label.cy - 18), min(h, label.cy + 18)
            crop = image[y0:y1, x0:x1]
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                yellow = int(np.count_nonzero(cv2.inRange(hsv, (8, 80, 100), (40, 255, 255))))
                green = int(np.count_nonzero(cv2.inRange(hsv, (40, 80, 80), (90, 255, 255))))
                if yellow >= 12 and yellow >= green:
                    completed = False
                elif green >= 12 and green > yellow:
                    completed = True
        x0 = max(0, label.x0 - 45)
        y0 = min(bottom - 1, label.y1 + 8)
        # 未显示控制栏时，仅估计这个任务点下方的画面，不跨入下个任务点。
        y1 = reading.line.y1 if reading else min(bottom, y0 + int((content_right - x0) * 0.65))
        videos.append(VideoTask((x0, y0, content_right, max(y0 + 1, y1)), label, completed, reading))
    for i, reading in enumerate(readings):
        if i in used or reading.line.x0 >= content_right:
            continue
        y0 = readings[i - 1].line.y1 + 12 if i else max(0, reading.line.y0 - int(w * 0.38))
        videos.append(VideoTask((int(w * 0.04), y0, content_right, reading.line.y1), time=reading))
    return sorted(videos, key=lambda video: video.bounds[1])


def select_video(videos: list[VideoTask], preferred: OcrLine | None = None) -> VideoTask | None:
    if preferred:
        # 周期性全页扫描继续跟踪当前控制栏，避免跳到同屏另一个播放器。
        nearby = [video for video in videos if video.time and
                  abs(video.time.line.cy - preferred.cy) <= max(24, preferred.height * 2) and
                  abs(video.time.line.cx - preferred.cx) <= max(80, preferred.width)]
        if nearby:
            return min(nearby, key=lambda video: abs(video.time.line.cy - preferred.cy))
        containing = [video for video in videos if video.time is None and
                      video.bounds[1] <= preferred.cy <= video.bounds[3] + 30]
        # 当前控制栏隐藏时不能把另一个播放器的时间接管过来。
        return containing[0] if containing else None
    pending = [video for video in videos if video.completed is not True and
               (video.time is None or video.time.current < video.time.duration - 0.5)]
    return next(iter(pending or videos), None)


def parse_section_line(text: str) -> tuple[str, str, int] | None:
    raw = normalize_text(text)
    if not raw or TIME_RE.search(raw):
        return None
    m = SECTION_RE.match(raw)
    if not m:
        return None
    number, title = m.group(1), m.group(2).strip(" .．、-—:：")
    if not title:
        return None
    if len(title) > 80:
        return None
    level = number.count(".") + 1
    if level > 4:
        return None
    if re.fullmatch(r"[\d\s.:：/]+", title):
        return None
    return number, title, level


def find_sections(lines: Iterable[OcrLine], width: int, height: int) -> list[SectionRow]:
    rows: dict[str, SectionRow] = {}
    for line in lines:
        if line.x0 < width * 0.58:
            continue
        if line.y0 < height * 0.05 or line.y0 > height * 0.99:
            continue
        parsed = parse_section_line(line.text)
        if not parsed:
            continue
        number, title, level = parsed
        row = SectionRow(number, title, line, level)
        old = rows.get(number)
        if old is None or line.score > old.line.score:
            rows[number] = row
    return sorted(rows.values(), key=lambda r: (r.line.y0, r.line.x0))


def _pale_blue_ratio(image: np.ndarray, row: SectionRow) -> float:
    h, w = image.shape[:2]
    x0 = max(0, row.line.x0 - 22)
    x1 = min(w, row.line.x1 + 70)
    y0 = max(0, row.line.y0 - 8)
    y1 = min(h, row.line.y1 + 8)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    mask = (b > 232) & (g > 228) & (r > 210) & ((b - r) >= 5) & ((b - g) >= 1)
    return float(mask.mean())


def find_page_title(
    lines: Iterable[OcrLine], width: int, sections: list[SectionRow]
) -> tuple[OcrLine | None, float, int | None]:
    """通过页内大标题与右侧目录标题的相似度识别当前小节。"""
    if not sections:
        return None, 0.0, None
    first_section_y = min(s.line.y0 for s in sections)
    candidates: list[OcrLine] = []
    for line in lines:
        if line.x0 > width * 0.60:
            continue
        if line.y0 > min(first_section_y - 8, 500):
            continue
        if compact_text(line.text) in {compact_text(x) for x in UI_NOISE}:
            continue
        if line.height < 16 or len(compact_text(line.text)) < 3:
            continue
        if TIME_RE.search(line.text):
            continue
        candidates.append(line)

    best_line = None
    best_score = 0.0
    best_idx = None
    for cand in candidates:
        for idx, sec in enumerate(sections):
            sim = similarity(cand.text, sec.title)
            # 标题越靠上、字号越大，越可能是页面标题
            score = sim + min(0.06, cand.height / 1000.0)
            if score > best_score:
                best_score, best_line, best_idx = score, cand, idx
    if best_line is None or best_score < 0.55:
        return None, 0.0, None
    return best_line, best_score, best_idx


def find_current_section(
    image: np.ndarray,
    sections: list[SectionRow],
    title_line: OcrLine | None,
    title_idx: int | None,
    title_score: float,
    previous_key: str | None = None,
) -> tuple[int | None, str]:
    if not sections:
        return None, ""
    ratios = [_pale_blue_ratio(image, row) for row in sections]
    best_ratio_idx = int(np.argmax(ratios)) if ratios else None
    best_ratio = ratios[best_ratio_idx] if best_ratio_idx is not None else 0.0

    selected: int | None = None
    evidence = ""
    if best_ratio >= 0.10 and best_ratio_idx is not None:
        selected = best_ratio_idx
        evidence = f"highlight:{best_ratio:.2f}"
    if title_idx is not None and title_score >= 0.58:
        if selected is None or title_score >= 0.80 and best_ratio < 0.18:
            selected = title_idx
            evidence = f"title:{title_score:.2f}"
    if selected is None and previous_key:
        for idx, row in enumerate(sections):
            if row.key == previous_key:
                selected = idx
                evidence = "previous"
                break
    if selected is None and ratios:
        # 没有高亮也没有标题匹配时，不贸然选择
        return None, ""
    return selected, evidence


def pick_next_section(
    sections: list[SectionRow], current_idx: int | None, current_level: int | None = None
) -> int | None:
    if not sections or current_idx is None or current_idx < 0:
        return None
    if current_idx >= len(sections) - 1:
        return None
    level = current_level or sections[current_idx].level
    for j in range(current_idx + 1, len(sections)):
        row = sections[j]
        if row.level < level:
            continue
        if row.completed:
            continue
        return j
    # 若被父节点截断，退回到紧邻的下一项（不点已完成项）
    fallback = current_idx + 1
    if fallback < len(sections) and not sections[fallback].completed:
        return fallback
    return None


def find_button(lines: Iterable[OcrLine], names: Iterable[str], exact: bool = True) -> OcrLine | None:
    wanted = [compact_text(n) for n in names]
    best: tuple[int, OcrLine] | None = None
    for line in lines:
        text = compact_text(line.text)
        if not text:
            continue
        for i, name in enumerate(wanted):
            ok = text == name if exact else name in text
            if ok:
                # 名称越靠前优先级越高；同优先级取面积较大的按钮
                key = i * 1_000_000 - min(line.width * line.height, 900_000)
                if best is None or key < best[0]:
                    best = (key, line)
                break
    return best[1] if best else None


def find_next_button(lines: Iterable[OcrLine]) -> OcrLine | None:
    return find_button(
        lines,
        [
            "下一节",
            "下一课",
            "下一讲",
            "继续下一节",
            "下一节视频",
            "下一章",
            "下一关",
        ],
        exact=True,
    )


def find_resume_button(lines: Iterable[OcrLine]) -> OcrLine | None:
    return find_button(
        lines,
        ["继续学习", "继续播放", "继续观看", "点击继续", "我知道了", "知道了", "好的", "确定", "关闭"],
        exact=False,
    )


def find_start_button(lines: Iterable[OcrLine]) -> OcrLine | None:
    return find_button(
        lines,
        ["开始学习", "开始播放", "开始观看", "继续学习", "播放视频", "播放"],
        exact=True,
    )


def find_quiz_entry(lines: Iterable[OcrLine]) -> OcrLine | None:
    return find_button(
        lines,
        ["开始答题", "开始测验", "开始考试", "去答题", "立即答题", "进入答题"],
        exact=False,
    )


def find_completion_line(lines: Iterable[OcrLine]) -> OcrLine | None:
    for line in lines:
        text = compact_text(line.text)
        if "任务点已完成" in text or "已完成学习" in text or "视频已看完" in text:
            return line
    return None


def find_quiz_tab(lines: Iterable[OcrLine], width: int, height: int) -> OcrLine | None:
    """视频页顶部的「2 章节测验」标签。"""
    candidates = []
    for line in lines:
        text = compact_text(line.text)
        if not any(label in text for label in ("章节测验","学习测验")):
            continue
        if line.y0 > height * 0.28:
            continue
        if line.x0 > width * 0.72:
            continue
        candidates.append(line)
    if not candidates:
        return None
    candidates.sort(key=lambda l: (l.y0, l.x0))
    return candidates[0]


def mark_completed_sections(image: np.ndarray, sections: list[SectionRow]) -> None:
    """右侧目录最右边的绿色勾表示已完成，橙色圆点数字表示未完成任务数。"""
    h, w = image.shape[:2]
    x0 = int(w * 0.925)
    for row in sections:
        y0 = max(0, row.line.cy - 26)
        y1 = min(h, row.line.cy + 26)
        patch = image[y0:y1, x0:w]
        if patch.size == 0:
            continue
        b = patch[:, :, 0].astype(np.int16)
        g = patch[:, :, 1].astype(np.int16)
        r = patch[:, :, 2].astype(np.int16)
        green = (g > 115) & (g > r + 25) & (g > b + 15) & (r < 190)
        green_count = int(green.sum())
        # 144 DPI 下勾号只有约 12×12 像素，占整条行块约 0.5%，不能按固定 0.6% 拒绝。
        row.completed = green_count >= 12 and float(green.mean()) >= 0.002
        if row.completed:
            row.pending_tasks = 0
            continue
        pending = _read_pending_badge(patch, row.line.cy - y0)
        if pending is not None:
            row.pending_tasks = pending


def _read_pending_badge(patch: np.ndarray, row_center_y: int) -> int | None:
    """识别橙色任务圆点中的白色数字：0/1/2。"""
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    orange = (
        (hsv[:, :, 0] > 5)
        & (hsv[:, :, 0] < 35)
        & (hsv[:, :, 1] > 80)
        & (hsv[:, :, 2] > 120)
    ).astype(np.uint8)
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_dist = 1_000_000
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if not (14 <= bw <= 52 and 14 <= bh <= 52 and area >= 120):
            continue
        dist = abs((y + bh / 2) - row_center_y)
        if dist < best_dist and dist < 35:
            best_dist = dist
            best = (x, y, bw, bh)
    if best is None:
        return None
    x, y, bw, bh = best
    roi = patch[y : y + bh, x : x + bw]
    hv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 橙色圆内白色数字
    digit = ((hv[:, :, 2] > 200) & (hv[:, :, 1] < 80)).astype(np.uint8)
    hh, ww = digit.shape
    yy, xx = np.ogrid[:hh, :ww]
    circle = (xx - ww / 2) ** 2 + (yy - hh / 2) ** 2 < (min(hh, ww) * 0.42) ** 2
    digit[~circle] = 0
    ys, xs = np.where(digit > 0)
    if len(xs) == 0:
        return None
    dw = int(xs.max() - xs.min() + 1)
    dh = int(ys.max() - ys.min() + 1)
    ratio = dw / max(1, dh)
    # 数字 0 有内孔；数字 1 很窄；其余按 2 处理
    sub = digit[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    cnts, hierarchy = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None:
        holes = sum(1 for item in hierarchy[0] if int(item[3]) >= 0)
    if ratio < 0.50 and holes == 0:
        return 1
    if holes > 0:
        return 0
    return 2


def _clean_option_text(text: str) -> str:
    text = normalize_text(text)
    if not re.match(r'^\(\s*\d',text):
        text = re.sub(r"^[^0-9A-Za-z\u4e00-\u9fff]+", "", text)
    text = re.sub(r"^[A-Ha-h]\s*[.．、:：)）]\s*", "", text)
    text = re.sub(r"^[A-Ha-h]\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[\s·•,，。;；:：!！?？、\-—_/\\|]+$", "", text)
    return text.strip()[:300]


def _image_option_placeholder(letter: str) -> str:
    return f"图片选项{letter}"


def _fill_image_option_placeholders(q: ExamQuestion) -> None:
    """图片选项没有可读文字时补稳定占位文本，供重试记忆和题目标识使用。

    占位文本只用于内部定位，文本模型不能据此作答；自动化在图片题分支中
    会跳过纯文本模型。真正的可见选项字母仍来自真实控件位置。
    """
    for option in q.options:
        if normalize_text(option.text):
            continue
        option.text = _image_option_placeholder(option.letter)
        option.line = replace(option.line, text=option.text)


def _question_starts(lines: list[OcrLine], width: int, height: int) -> list[ExamQuestion]:
    candidates: list[ExamQuestion] = []
    for line in lines:
        if line.x0 > width * 0.62 or line.y0 < height * 0.03:
            continue
        m = QUESTION_RE.match(normalize_text(line.text))
        if not m:
            continue
        number, kind, body = m.group(1), m.group(2), m.group(3).strip()
        candidates.append(ExamQuestion(number=number, kind=kind, text=body, start=line))
    # OCR 有时把“9【判断题】”和题干拆成两行；也可能把题干放在同一行右侧。
    for q in candidates:
        if q.text and len(compact_text(q.text)) >= 3:
            continue
        same_row: list[OcrLine] = []
        below: list[OcrLine] = []
        for line in lines:
            if line is q.start or line.x0 > width * 0.62:
                continue
            body = normalize_text(line.text)
            if not body or QUESTION_RE.match(body):
                continue
            if (
                abs(line.cy - q.start.cy) <= max(18, q.start.height)
                and line.x0 >= q.start.x1 - 6
            ):
                same_row.append(line)
            elif 0 < line.y0 - q.start.y1 < 45:
                below.append(line)
        for line in sorted(same_row, key=lambda item: item.x0)[:1] + below[:1]:
            q.text = normalize_text(line.text)
            if q.text:
                break
    dedup: dict[str, ExamQuestion] = {}
    for q in candidates:
        if q.number not in dedup:
            dedup[q.number] = q
    return sorted(dedup.values(), key=lambda q: (q.start.y0, q.start.x0))


def _exam_scale(q: ExamQuestion) -> float:
    return max(.45, min(3.0, q.layout_scale if q.layout_scale is not None else q.start.height / 28))


def _row_bands(image: np.ndarray, q: ExamQuestion, next_y: int, width: int) -> list[tuple[int, int]]:
    h = image.shape[0]
    scale = _exam_scale(q)
    x0 = max(0, q.start.x0 - 10)
    x1 = min(int(width*.72), q.start.x0 + int(880*scale))
    y0 = max(0, q.start.y0 + 8)
    y1 = min(h, next_y - 3)
    if x1 <= x0 or y1 <= y0:
        return []
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    ink = (gray < 185).sum(axis=1)
    rows = ink > 3
    bands: list[tuple[int, int]] = []
    start = None
    for i, has_ink in enumerate(rows):
        if has_ink and start is None:
            start = i
        elif not has_ink and start is not None:
            if i - start >= 6:
                bands.append((y0 + start, y0 + i - 1))
            start = None
    if start is not None and len(rows) - start >= 6:
        bands.append((y0 + start, y0 + len(rows) - 1))
    return bands


def _read_band_text(
    image: np.ndarray,
    q: ExamQuestion,
    y0: int,
    y1: int,
    line_reader: Callable[[np.ndarray], str] | None,
    fallback_lines: list[OcrLine],
    left_edge: int | None = None,
) -> str:
    h, w = image.shape[:2]
    scale = _exam_scale(q)
    left = max(0, left_edge if left_edge is not None else q.start.x0 + int(58 * scale))
    right = min(w, int(w * .72), q.start.x0 + int(880 * scale))
    if line_reader is None:
        text = ""
        for line in fallback_lines:
            if y0 - 5 <= line.cy <= y1 + 5 and left <= line.x0 and line.x1 <= right:
                text = line.text
                break
        return _clean_option_text(text)

    if right <= left:
        return ""
    gray = cv2.cvtColor(image[max(0, y0 - 2):min(h, y1 + 2), left:right], cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < 185)
    if len(xs) == 0:
        return ""
    x_min = left + int(xs.min())
    x_max = left + int(xs.max())
    y_top = max(0, y0 - 2 + int(ys.min()) - 5)
    y_bottom = min(h, y0 - 2 + int(ys.max()) + 6)
    attempts = [
        (max(left, x_min - 8), min(right, x_max + 12)),
        (max(left, x_min - 20), min(right, x_max + 35)),
        (left, min(right, left + 700)),
    ]
    best = ""
    for lx, rx in attempts:
        if rx - lx < 5:
            continue
        text = line_reader(image[y_top:y_bottom, lx:rx])
        text = _clean_option_text(text)
        if len(text) > len(best):
            best = text
    if not best:
        for line in fallback_lines:
            if y0 - 5 <= line.cy <= y1 + 5 and left <= line.x0 and line.x1 <= right:
                best = _clean_option_text(line.text)
                if best:
                    break
    return best


def _native_option_line_text(image: np.ndarray, bounds: tuple[int, int, int, int],
                             center_y: int, radius: int,
                             line_reader: Callable[[np.ndarray], str] | None) -> str:
    """完整原生行中的单行正文须在两种实际像素边距下逐字一致。"""
    if line_reader is None:
        return ''
    h, w = image.shape[:2]
    left, top, right, bottom = bounds
    # 不把截断的正文、多行或邻行内容当成可校正全文 OCR 的证据。
    if not (0 <= left < right <= int(w*.72) and 0 <= top < bottom <= h):
        return ''
    roi = image[top:bottom, left:right]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    ink = gray < 185
    ys, xs = np.where(ink)
    if len(xs) < 12:
        return ''
    x0, x1 = int(xs.min()), int(xs.max())+1
    y0, y1 = int(ys.min()), int(ys.max())+1
    if (min(x0, y0, right-left-x1, bottom-top-y1) < 2
            or y1-y0 < 6 or y1-y0 > radius*2
            or not center_y-radius <= top+y0 < top+y1 <= center_y+radius):
        return ''
    active_rows = np.flatnonzero(ink.sum(axis=1) >= 2)
    if len(active_rows) < 6 or np.any(np.diff(active_rows) > 3):
        return ''
    crops = [(max(left, left+x0-px), max(top, top+y0-py),
              min(right, left+x1+px), min(bottom, top+y1+py))
             for px, py in ((8, 5), (20, 8))]
    if crops[0] == crops[1]:
        return ''
    texts = []
    for a, b, c, d in crops:
        text = normalize_text(line_reader(image[b:d, a:c]))
        if not text:
            return ''
        texts.append(text)
    return _clean_option_text(texts[0]) if texts[0] == texts[1] else ''


def _memoized_multiline_option_text(image: np.ndarray, bounds: tuple[int, int, int, int],
                                   center_y: int, radius: int, lines: list[OcrLine],
                                   text: str, native_key: str, letter: str,
                                   cache: MutableMapping[tuple[str, str, str], str]) -> str:
    """完整隔离的多行文字像素完全相同时，保持本次测验的 OCR 正文一致。"""
    if (not text or normalize_text(text) != text or len(text) > 300
            or not re.fullmatch(r'question\d+(?:/sub/[1-9]\d*)?', native_key)
            or not re.fullmatch(r'[A-H]', letter) or radius < 4
            or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3):
        return text
    left, top, right, bottom = bounds
    height, width = image.shape[:2]
    if not (0 <= left < right <= int(width*.72) and 0 <= top < bottom <= height):
        return text
    roi = image[top:bottom, left:right]
    ink = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) < 185
    ys, xs = np.where(ink)
    if len(xs) < 24:
        return text
    x0, x1, y0, y1 = int(xs.min()), int(xs.max())+1, int(ys.min()), int(ys.max())+1
    # 截断字、边框或伸入邻行的内容均不能登记。原像素四边留白必须存在，
    # 不能靠 clamp 补成一个看似完整的 crop。
    if min(x0, y0, right-left-x1, bottom-top-y1) < 3:
        return text
    active = np.flatnonzero(ink.sum(axis=1) >= 2)
    if not len(active):
        return text
    bands = []
    start = previous = int(active[0])
    for value in active[1:]:
        row = int(value)
        if row-previous > 3:
            bands.append((top+start, top+previous+1))
            start = row
        previous = row
    bands.append((top+start, top+previous+1))
    if (not 2 <= len(bands) <= 6 or any(not 6 <= end-start <= radius*2 for start, end in bands)
            or not center_y-radius <= (bands[0][0]+bands[0][1])/2 <= center_y+radius):
        return text
    words = [line for line in lines if top <= line.cy < bottom and left <= line.cx < right]
    if (not words or any(not (left <= line.x0 < line.x1 <= right and top <= line.y0 < line.y1 <= bottom)
                         for line in words)
            or len({(line.x0, line.y0, line.x1, line.y1, line.text) for line in words}) != len(words)
            or any(not any(start <= line.cy < end for line in words) for start, end in bands)
            or any(not any(start <= line.cy < end for start, end in bands) for line in words)
            or _clean_option_text(' '.join(line.text for line in _visual_text_lines(words))) != text):
        return text
    # 不缩放、不二值化、不去标点；指纹只使用紧裁后原始 BGR 与形状。
    pixels = roi[y0-2:y1+2, x0-2:x1+2]
    digest = hashlib.sha256(np.asarray(pixels.shape, dtype=np.int32).tobytes()+pixels.tobytes()).hexdigest()
    key = (native_key, letter, digest)
    while len(cache) > 256:
        del cache[next(iter(cache))]
    previous_text = cache.get(key)
    if isinstance(previous_text, str) and previous_text and normalize_text(previous_text) == previous_text and len(previous_text) <= 300:
        return previous_text
    cache[key] = text
    while len(cache) > 256:
        del cache[next(iter(cache))]
    return text


def _option_selected(image: np.ndarray, q: ExamQuestion, center_y: int,
                     center_x: int | None = None, radius: int | None = None) -> bool:
    h, w = image.shape[:2]
    scale = _exam_scale(q)
    cx = center_x if center_x is not None else q.start.x0 + int(27*scale)
    r = max(4, radius or int(18*scale))
    x0, x1 = max(0,cx-r), min(w,cx+r+1)
    y0, y1 = max(0,center_y-r), min(h,center_y+r+1)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    red = patch[:, :, 2].astype(np.int16)
    blue = (b > 165) & (b > red + 55) & (g > red + 15) & (g < 235)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    inside = (xx-cx)**2 + (yy-center_y)**2 <= (r*.8)**2
    return bool(inside.any() and float(blue[inside].mean()) > .15)


def selected_exam_options(image: np.ndarray, q: ExamQuestion) -> set[str]:
    return {opt.letter for opt in q.options if _option_selected(
        image, q, opt.control_center[1] if opt.control_center else opt.line.cy,
        opt.control_center[0] if opt.control_center else None, opt.control_radius)}


def _exam_control_rows(image: np.ndarray, q: ExamQuestion, next_y: int,
                       column: tuple[float,float] | None = None,
                       min_y: int | None = None) -> list[tuple[int, int, int, int, int]]:
    """正文圆形选项提供行位置；短数字不再依赖连续深色像素行数。"""
    h, w = image.shape[:2]
    scale = _exam_scale(q)
    expected_x = q.start.x0 + 27 * scale
    if column is not None:
        expected_x, radius = column
        scale = max(.45,min(3.0,radius/18))
    if q.kind == '多选题':
        # 多选为方框，Hough 圆检测容易只找到 A/B 或漏掉未选中的 C/D。
        sx0, sx1 = max(0, int(expected_x-45*scale)), min(w, int(expected_x+55*scale))
        sy0, sy1 = max(0, q.start.y1+int(12*scale)), min(h, next_y-int(5*scale))
        if min_y is not None:
            sy0 = max(sy0,min_y)
        if sx1 > sx0 and sy1 > sy0:
            gray = cv2.cvtColor(image[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
            contours, _ = cv2.findContours((gray<248).astype(np.uint8)*255,
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            squares = []
            for contour in contours:
                bx, by, bw, bh = cv2.boundingRect(contour)
                cx, cy = sx0+bx+bw//2, sy0+by+bh//2
                if (12*scale <= min(bw,bh) <= 62*scale and .8 < bw/max(1,bh) < 1.25
                    and abs(cx-expected_x) <= 28*scale and cv2.contourArea(contour)/(bw*bh) > .82):
                    radius = round((bw+bh)/4)
                    half = max(8, int(18*scale))
                    squares.append((max(sy0,cy-half), min(sy1,cy+half), cx, cy, radius))
            if squares:
                return sorted(squares, key=lambda row: row[3])
        if column is not None:
            return []
    x0, x1 = max(0, int(expected_x - 38 * scale)), min(w, int(expected_x + 38 * scale))
    y0, y1 = max(0, q.start.y1 + max(5,int(12*scale))), min(h, next_y - max(3,int(5*scale)))
    if min_y is not None:
        y0 = max(y0,min_y)
    if x1 <= x0 or y1 <= y0:
        return []
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, max(12, int(35 * scale)),
                              param1=45, param2=max(8,min(18,int(14*scale))), minRadius=max(4, int(8 * scale)),
                              maxRadius=max(12, int(30 * scale)))
    centers = [(int(round(x+x0)), int(round(y+y0)), int(round(radius)))
               for x,y,radius in (circles[0] if circles is not None else [])
               if abs(x+x0-expected_x) <= max(9,12*scale)]
    # 实心蓝钮在部分半径下 Hough 会漏掉，补充闭合颜色轮廓；不能把它跳过后重编号。
    roi = image[y0:y1,x0:x1].astype(np.int16)
    blue = ((roi[:,:,0]>165) & (roi[:,:,0]>roi[:,:,2]+55) &
            (roi[:,:,1]>roi[:,:,2]+15) & (roi[:,:,1]<235)).astype(np.uint8)*255
    contours,_ = cv2.findContours(blue,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        bx,by,bw,bh = cv2.boundingRect(contour)
        perimeter = cv2.arcLength(contour,True)
        radius = round((bw+bh)/4)
        cx,cy = round(x0+bx+bw/2),round(y0+by+bh/2)
        if (max(4,int(7*scale)) <= radius <= int(30*scale)+2 and .7 < bw/max(1,bh) < 1.4
                and abs(cx-expected_x) <= max(9,12*scale) and perimeter
                and 4*np.pi*cv2.contourArea(contour)/(perimeter*perimeter) > .65):
            centers = [c for c in centers if abs(c[1]-cy) > max(8,int(12*scale))]
            centers.append((cx,cy,radius))
    centers.sort(key=lambda c:c[1])
    half = max(8, int(28 * scale * .65))
    return [(max(y0, cy - half), min(y1, cy + half), cx, cy, radius) for cx, cy, radius in centers]


def _build_exam_questions(
    image: np.ndarray,
    lines: list[OcrLine],
    width: int,
    height: int,
    line_reader: Callable[[np.ndarray], str] | None,
) -> list[ExamQuestion]:
    starts = _question_starts(lines, width, height)
    result: list[ExamQuestion] = []
    for i, q in enumerate(starts):
        if q.kind in {'填空题', '简答题'}:
            q.options = []
            q.complete = False
            result.append(q)
            continue
        next_y = starts[i + 1].start.y0 if i + 1 < len(starts) else height - 20
        # 批改卡不属于选项区域；卡片边框和“我的答案 A”不能成为新的圆钮/选项。
        cards = [l.y0 for l in lines if q.start.y1 < l.y0 < next_y
                 and l.x0 < width*.72 and '我的答案' in compact_text(l.text)]
        if cards:
            next_y = min(cards) - max(8, int(q.start.height*.7))
        reference = [l.height for l in lines if q.start.y1 < l.y0 < next_y
                     and q.start.x0 < l.x0 < width*.7 and l.height >= 8]
        if len(reference) >= 2 and q.start.height > float(np.median(reference))*1.6:
            q.layout_scale = float(np.median(reference))*1.2/28
        scale = _exam_scale(q)
        bands = _exam_control_rows(image, q, next_y)
        control_rows = bool(bands)
        if not bands:
            bands = [(b0, b1, None, None, None) for b0, b1 in _row_bands(image, q, next_y, width)]
        options: list[QuizOption] = []
        empty_row_options: list[tuple[str, int, int, int, int, int | None]] = []
        option_idx = 0
        empty_control_rows = 0
        for b0, b1, cx, cy, radius in bands:
            if (cy if cy is not None else b0) < q.start.y1 + max(8, int(20*scale)):
                continue
            band_h = b1 - b0
            if band_h < max(5,int(8*scale)) or band_h > int(65*scale):
                continue
            if q.kind == "判断题" and option_idx >= 2:
                break
            if q.kind != "判断题" and option_idx >= 6:
                break
            text = "" if q.kind == "判断题" else _read_band_text(
                image, q, b0, b1, line_reader, lines,
                left_edge=cx + radius + 5 if cx is not None else None,
            )
            if not text and q.kind == "判断题":
                text = "对" if option_idx == 0 else "错"
            if not text or any(
                k in compact_text(text)
                for k in ("暂时保存", "提交", "题量", "满分", "ai讲解", "上一节", "下一节", "我的答案", "正确答案", "答案解析")
            ):
                if control_rows:
                    # 真实圆钮已经占据一个选项位置；漏字不能让后续 B/C 被改成 A/B。
                    if cx is not None and cy is not None:
                        empty_control_rows += 1
                        empty_row_options.append((chr(ord("A") + option_idx), b0, b1, cx, cy, radius))
                    option_idx += 1
                    q.complete = False
                continue
            # 题型小标题（如“二、多选题（共1题）”）不是选项，不能占 E 位。
            if re.match(
                r"^[一二三四五六七八九十]+[、.．]?\s*(单选题|多选题|判断题|填空题|简答题)",
                text,
            ):
                # 遇到下一节题型标题，当前题选项到此为止，避免把下一题选项算进来。
                break
            if (
                any(k in text for k in ("单选题", "多选题", "判断题"))
                and "共" in text
                and "题" in text
            ):
                break
            letter = chr(ord("A") + option_idx)
            line = OcrLine(
                text=text,
                score=1.0,
                x0=q.start.x0 + 45,
                y0=b0,
                x1=min(width - 2, q.start.x0 + 650),
                y1=b1,
            )
            selected = _option_selected(image, q, cy if cy is not None else (b0 + b1) // 2, cx, radius)
            options.append(QuizOption(letter, text, line, selected=selected,
                                      control_center=(cx, cy) if cx is not None else None,
                                      control_radius=radius))
            option_idx += 1
        q.image_options = bool(
            control_rows and empty_control_rows >= 2
            and (len(options) <= 1 or all(not normalize_text(o.text) for o in options))
        )
        if q.image_options:
            # 多个真实控件行均无可读文字：保留控件位置作为图片选项，并补占位文本。
            # 这样重试记忆、题目标识和后续枚举都能定位到具体选项。
            for letter, b0, b1, cx, cy, radius in empty_row_options:
                placeholder = _image_option_placeholder(letter)
                option_line = OcrLine(
                    placeholder, 1.0, q.start.x0 + 45, b0,
                    min(width - 2, q.start.x0 + 650), b1,
                )
                selected = _option_selected(image, q, cy, cx, radius)
                options.append(QuizOption(
                    letter, placeholder, option_line, selected=selected,
                    control_center=(cx, cy), control_radius=radius,
                ))
            options.sort(key=lambda option: option.letter)
            q.complete = True
        q.options = options
        if len(options) >= 2:
            last_bottom = max(o.line.y1 for o in options)
            if last_bottom > height - int(55*scale):
                q.complete = False
            if q.kind in ("单选题", "多选题") and len(options) < 4 and last_bottom > height - int(130*scale):
                q.complete = False
        else:
            q.complete = False
        result.append(q)
    return result


def _radio_review_end(image, rows, box, stem, review, left, top) -> float | None:
    """批改文字框上方的实际横向卡片边界，不能把卡内留白算成漏选项。"""
    if not rows or not review:
        return None
    try:
        height, width = image.shape[:2]
        x0, x1 = max(0, int(box[0]-left+4)), min(width, int(box[2]-left-4))
        y0 = max(int(stem[3]-top), max(row[3]+row[4]+2 for row in rows),
                 int(review[1]-top-max(32, (review[3]-review[1])*2)))
        y1 = min(height, int(review[1]-top))
        if x1-x0 < 100 or y1-y0 < 2:
            return None
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
        transitions = np.where((np.abs(np.diff(gray, axis=0)) >= 3).mean(axis=1) >= .65)[0]
        return float(y0+int(transitions[0])+1+top) if len(transitions) else None
    except (TypeError, ValueError, IndexError):
        return None


def _radio_tail_is_blank(image, rows, box, end_y, left, top, lines) -> bool:
    """独立证明末项之后仅为留白，不能用尾距容差掩盖漏掉的末项正文。"""
    if not rows:
        return False
    try:
        height, width = image.shape[:2]
        radius = max(row[4] for row in rows)
        x0, x1 = max(0, int(box[0]-left+4)), min(width, int(box[2]-left-4))
        y0 = max(0, int(rows[-1][3]+radius+max(4, radius*.25)))
        y1 = min(height, int(end_y-top))
        if x1 <= x0 or y1 <= y0:
            return False
        if any(normalize_text(line.text) and y0 <= line.cy < y1 and x0 <= line.cx < x1 for line in lines):
            return False
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        return int(((gray < 200).sum(axis=1) >= 2).sum()) < 3
    except (TypeError, ValueError, IndexError):
        return False


def _complete_radio_rows(rows, box, stem, end_y, left, top, width, height, tail_blank=False) -> bool:
    """可变单选项数必须由完整原生范围和连续圆钮覆盖共同证明。"""
    if not 2 <= len(rows) <= 8:
        return False
    try:
        if (len(box) != 4 or len(stem) != 4
                or not (left <= box[0] < box[2] <= left+width
                        and top <= box[1] < box[3] <= top+height
                        and box[0] <= stem[0] < stem[2] <= box[2]
                        and box[1] <= stem[1] < stem[3] < end_y <= box[3])):
            return False
        ys = [row[3] for row in rows]
        radii = [row[4] for row in rows]
        radius = float(np.median(radii))
        gaps = np.diff(ys)
        # 两行只有一个 gap，不能用它自身放宽首尾容差；漏掉中间圆钮时
        # 翻倍的行距也须被独立的真实控件尺寸上限拦住。
        if (radius <= 0 or min(gaps) < max(radii)*2
                or max(gaps) > min(gaps)*1.5 or max(gaps) > radius*5
                or ys[0]-(stem[3]-top) > radius*4
                or (end_y-top-ys[-1] > radius*3 and not tail_blank)):
            return False
        # 圆钮轮廓按整像素取整并含 1~2px 抗锯齿边缘，原生容器边界紧贴
        # 首项/末项时常有 1px 溢出；只用小容差吸收取整误差，不放宽缺失控件门槛。
        tolerance = 2
        return all(stem[3]-top < cy-r < cy+r <= end_y-top+tolerance
                   and box[0]-left-tolerance <= cx-r < cx+r <= box[2]-left+tolerance
                   for _b0, _b1, cx, cy, r in rows)
    except (TypeError, ValueError, IndexError):
        return False


def _visual_text_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """OCR 框底边近似文字基线；先分视觉行，再按横坐标读取。"""
    rows: list[list[OcrLine]] = []
    for word in sorted(lines, key=lambda line: (line.y1, line.x0, line.y0)):
        matches = []
        for row in rows:
            baseline = float(np.median([part.y1 for part in row]))
            row_top = float(np.median([part.y0 for part in row]))
            row_height = float(np.median([part.height for part in row]))
            tolerance = max(3.0, min(word.height, row_height)*.35)
            span = max(word.y1, max(part.y1 for part in row))-min(word.y1, min(part.y1 for part in row))
            overlap = min(word.y1, baseline)-max(word.y0, row_top)
            # 限制整行基线跨度，不能通过一串逐渐错位的小框串入下一行。
            if span <= tolerance and overlap >= min(word.height, row_height)*.5:
                matches.append((abs(word.y1-baseline), row))
        if matches:
            min(matches, key=lambda match: match[0])[1].append(word)
        else:
            rows.append([word])
    rows.sort(key=lambda row: (float(np.median([part.y1 for part in row])), min(part.x0 for part in row)))
    return [word for row in rows for word in sorted(row, key=lambda part: (part.x0, part.y0, part.x1))]


def _case_bounds(value) -> tuple[float, float, float, float] | None:
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(isinstance(n, bool) or not isinstance(n, (int, float)) or not np.isfinite(n) for n in value)
            or value[0] >= value[2] or value[1] >= value[3]):
        return None
    return tuple(value)


def _inside_case_bounds(inner, outer) -> bool:
    return bool(inner and outer and outer[0] <= inner[0] < inner[2] <= outer[2]
        and outer[1] <= inner[1] < inner[3] <= outer[3])


def _native_case_identity(group: dict) -> str:
    """父原生文字仅隔离身份；不是可供答题的题干或父材料。"""
    parent, child = group.get('parent_number'), group.get('child_number')
    key, context = group.get('key'), group.get('parent_context')
    path = group.get('question_path')
    if (group.get('case_structure_complete') is not True
            or not isinstance(parent, str) or not re.fullmatch(r'[1-9]\d{0,2}', parent)
            or not isinstance(child, str) or not re.fullmatch(r'[1-9]\d{0,2}', child)
            or group.get('number') != f'{parent}.{child}'
            or not isinstance(key, str) or not re.fullmatch(r'question\d+/sub/'+child, key)
            or (group.get('parent_key') is not None and group['parent_key'] != key.split('/sub/')[0])
            or (path is not None and (not isinstance(path, (list, tuple)) or tuple(path) != (parent, child)))
            or not isinstance(context, str) or not normalize_text(context)):
        return ''
    return hashlib.sha256('\0'.join((key, parent, child, normalize_text(context))).encode('utf-8')).hexdigest()


def _native_case_question(group: dict, view: PageView, left: int, top: int) -> ExamQuestion | None:
    """只在完整父子拓扑提供的本叶边界内，恢复实际可见的子题 OCR。"""
    identity = _native_case_identity(group)
    box, stem, header, options = (_case_bounds(group.get(key))
        for key in ('bounds', 'stem_bounds', 'type_bounds', 'option_bounds'))
    if (not identity or group.get('kind') not in {'单选题', '多选题', '判断题'}
            or not all(_inside_case_bounds(part, box) for part in (stem, header, options))
            or not _inside_case_bounds(header, stem) or stem[3]-options[1] > 2):
        return None
    choices = group.get('choices', [])
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 8
            or [row.get('letter') for row in choices] != [chr(65+i) for i in range(len(choices))]
            or any(not _inside_case_bounds(_case_bounds(row.get('bounds')), options)
                or not _inside_case_bounds(_case_bounds(row.get('control_bounds')), _case_bounds(row.get('bounds')))
                for row in choices)
            or _case_bounds(choices[0].get('control_bounds'))[1] < stem[3]):
        return None
    local = lambda part: tuple(int(value-(left if i in (0, 2) else top)) for i, value in enumerate(part))
    visible = (0, 0, view.width, view.height)
    header_box, stem_box = local(header), local(stem)
    if not _inside_case_bounds(header_box, visible):
        return None
    # 不能把孤立的 (1)、父案例标题或邻题行恢复成一道子题；编号和题型
    # 必须同时来自本叶真实标题区域的 OCR，并与完整原生拓扑一致。
    pattern = re.compile(r'^\s*\(\s*(\d{1,3})\s*\)\s*[【\[(]\s*'
        r'(单选题|多选题|判断题)\s*[】\])]\s*(.*)$')
    tolerance = 5
    header_lines = [line for line in view.lines
        if header_box[0]-tolerance <= line.x0 < line.x1 <= header_box[2]+tolerance
        and header_box[1]-tolerance <= line.y0 < line.y1 <= header_box[3]+tolerance]
    matches = [(line, pattern.fullmatch(normalize_text(line.text))) for line in header_lines]
    matches = [(line, match) for line, match in matches if match]
    if (len(matches) != 1 or matches[0][1].group(1) != group['child_number']
            or matches[0][1].group(2) != group['kind']):
        return None
    start, match = matches[0]
    words = []
    if match.group(3).strip():
        words.append(match.group(3).strip())
    stem_lines = [line for line in view.lines if line is not start
        and stem_box[0]-tolerance <= line.x0 < line.x1 <= stem_box[2]+tolerance
        and header_box[3]-tolerance <= line.y0 < line.y1 <= stem_box[3]+tolerance]
    if any(pattern.fullmatch(normalize_text(line.text)) or QUESTION_RE.match(normalize_text(line.text))
            for line in stem_lines):
        return None
    for line in _visual_text_lines(stem_lines):
        text = normalize_text(line.text)
        if text and not pattern.fullmatch(text) and not QUESTION_RE.match(text):
            words.append(text)
    text = normalize_text(' '.join(words))
    question = ExamQuestion(group['number'], group['kind'], text, start,
        complete=False, native_key=group['key'], case_identity=identity,
        parent_number=group['parent_number'], child_number=group['child_number'],
        case_question_bounds=local(box))
    review = _case_bounds(group.get('review_bounds'))
    review_region = _case_bounds(group.get('review_region_bounds'))
    if (review and review_region and _inside_case_bounds(review_region, box)
            and _inside_case_bounds(review, review_region) and options[3] <= review_region[1]
            and _inside_case_bounds(local(review), visible)):
        question.case_review_bounds = local(review)
        question.case_review_region_bounds = local(review_region)
    return question


def apply_native_exam_controls(image: np.ndarray, view: PageView, groups: list[dict],
                               left: int = 0, top: int = 0,
                               line_reader: Callable[[np.ndarray], str] | None = None,
                               short_label_reader: Callable[[np.ndarray], str] | None = None,
                               short_option_reader: Callable[[np.ndarray], str] | None = None,
                               *, multiline_text_cache: MutableMapping[tuple[str, str, str], str] | None = None) -> list[str]:
    """原生控件只提供选项边界和状态；题干/选项文字仍读实际渲染图像。"""
    by_number = {group['number']: group for group in groups}
    case_numbers = {group['number'] for group in groups
        if 'case_structure_complete' in group or group.get('parent_number') or group.get('child_number')}
    duplicate_numbers = {number for number in case_numbers
        if sum(group.get('number') == number for group in groups) != 1}
    # 可见子题每次都从这一次真实 OCR 和原生边界重建，旧视图不能跨代次沿用。
    view.exam.questions = [q for q in view.exam.questions if q.number not in case_numbers]
    case_stems_complete = {}
    for group in groups:
        if group['number'] not in case_numbers or group['number'] in duplicate_numbers:
            continue
        question = _native_case_question(group, view, left, top)
        if question is not None:
            view.exam.questions.append(question)
            stem = _case_bounds(group.get('stem_bounds'))
            case_stems_complete[question.number] = bool(question.text and stem
                and left <= stem[0] < stem[2] <= left+view.width
                and top <= stem[1] < stem[3] <= top+view.height)
    recovered = []
    for group in groups:
        if (group.get('kind') not in {'填空题', '简答题'} or
                any(q.number == group['number'] for q in view.exam.questions)):
            continue
        bounds = group.get('stem_bounds')
        if bounds and 0 <= bounds[1]-top < bounds[3]-top <= view.height:
            view.exam.questions.append(ExamQuestion(group['number'], group['kind'], '',
                OcrLine(group.get('stem_text', ''), 1.0, int(bounds[0]-left), int(bounds[1]-top),
                    int(bounds[2]-left), int(bounds[3]-top)), complete=False))
    view.exam.questions.sort(key=lambda q:q.start.y0)
    for q in view.exam.questions:
        group = by_number.get(q.number)
        if group is None:
            continue
        choices = group.get('choices', [])
        q.kind = group['kind']
        q.native_key = group.get('key', '')
        if q.kind in {'填空题', '简答题'}:
            q.options = []
            q.text_fields = list(group.get('fields', []))
            q.text_identity = group.get('identity', '')
            q.native_stem = group.get('stem_text', '')
            stem = group.get('stem_bounds')
            words = []
            if stem:
                stem_lines = [word for word in view.lines
                    if stem[0]-left-8 <= word.cx <= stem[2]-left+8
                    and stem[1]-top-5 <= word.cy <= stem[3]-top+5]
                for word in _visual_text_lines(stem_lines):
                    text = normalize_text(word.text)
                    match = QUESTION_RE.match(text)
                    if match:text = match.group(3)
                    if compact_text(text).strip('[]【】()（）') not in {q.number,q.kind}:
                        words.append(text)
            # 平台可能使用混淆字体；模型只读实际渲染OCR，原生正文仅绑定身份。
            q.text = normalize_text(' '.join(words)) if words else q.text
            q.complete = bool(group.get('fields_complete') and q.text and q.text_identity
                and q.text_fields and all(field.get('value_known') and field.get('bounds')
                    and field.get('offscreen') is False
                    and 0 <= field['bounds'][0]-left < field['bounds'][2]-left <= view.width
                    and 0 <= field['bounds'][1]-top < field['bounds'][3]-top <= view.height
                    for field in q.text_fields))
            # 批改卡是独立的已提交正文。编辑器仍在页面但当前值不可读时，
            # 只登记批改归属结构，不把题目改成可输入/已作答状态。
            q.text_review_structure_complete = False
            q.text_review_question_bounds = None
            q.text_review_anchor_bounds = None
            box, review = group.get('bounds'), group.get('review_bounds')
            if (view.exam.review and q.kind == '填空题' and q.text
                    and group.get('fields_structure_complete') is True
                    and re.fullmatch(r'[0-9a-fA-F]{64}', q.text_identity or '')
                    and q.native_key and len(q.text_fields) == 1 and q.text_fields[0].get('index') == 1
                    and box and stem and review
                    and left <= box[0] < box[2] <= left+view.width
                    and top <= box[1] < box[3] <= top+view.height
                    and box[0] <= stem[0] < stem[2] <= box[2]
                    and box[1] <= stem[1] < stem[3] <= review[1]
                    and box[0] <= review[0] < review[2] <= box[2]
                    and review[1] < review[3] < box[3]
                    and all(field.get('bounds') and field.get('offscreen') is False
                        and box[0] <= field['bounds'][0] < field['bounds'][2] <= box[2]
                        and stem[3] <= field['bounds'][1] < field['bounds'][3] < review[1]
                        for field in q.text_fields)):
                q.text_review_structure_complete = True
                q.text_review_question_bounds = tuple(int(value-(left if i in (0, 2) else top))
                    for i, value in enumerate(box))
                q.text_review_anchor_bounds = tuple(int(value-(left if i in (0, 2) else top))
                    for i, value in enumerate(review))
            continue
        fallback = False
        fallback_text_coverage_ok = True
        stem, box = group.get('stem_bounds'), group.get('bounds')
        option_area = group.get('option_bounds')
        if not choices and stem and box:
            # 部分题目没有暴露 radio/checkbox 子树。只在已确认题干之后、
            # 本题容器之内检测实际圆钮，列位置及大小由其它同型真控件校准。
            samples = [(row['control_bounds'], other['bounds']) for other in groups
                if other.get('kind')==q.kind and other.get('bounds') for row in other.get('choices', [])
                if row.get('control_bounds')]
            column = None
            if len(samples)>=2:
                offsets = [(a[0]+a[2])/2-b[0] for a,b in samples]
                radii = [min(a[2]-a[0],a[3]-a[1])/2 for a,_ in samples]
                radius = float(np.median(radii))
                if max(offsets)-min(offsets)<=radius*.5:
                    cx = box[0]-left+float(np.median(offsets))
                    column = (cx,radius)
            review = group.get('review_bounds')
            type_box = group.get('type_bounds')
            visual_only = column is None
            if visual_only and type_box and (not view.exam.review or review):
                # 初始作答或批改都可能隐藏全部 radio 子树。只在本题完整题干
                # 之后、题容器/批改卡之前搜索，字号仅限定范围，位置仍取实际圆钮。
                font_height = type_box[3]-type_box[1]
                end = option_area[3] if option_area else review[1] if review else box[3]
                if 8<=font_height<=60 and stem[3]<end<=box[3]:
                    column = (box[0]-left+font_height,font_height)
            if column is not None:
                end_y = option_area[3] if option_area else min(box[3],review[1]) if review else box[3]
                rows = _exam_control_rows(image,q,int(end_y-top),
                    column=column,min_y=int(stem[3]-top+4))
                if rows and (visual_only or q.kind == '单选题'):
                    xs = [row[2] for row in rows]
                    rs = [row[4] for row in rows]
                    # 不能从任意文字圈或零散图案推断选项个数。
                    count_ok = (2 <= len(rows) <= 8) if q.kind in {'单选题', '多选题'} else len(rows)==2
                    coverage_ok = True
                    if q.kind == '单选题':
                        coverage_end = end_y
                        if review and not option_area:
                            card_top = _radio_review_end(image, rows, box, stem, review, left, top)
                            if card_top is not None:
                                coverage_end = card_top
                        coverage_ok = _complete_radio_rows(rows, box, stem, coverage_end,
                            left, top, view.width, view.height,
                            tail_blank=_radio_tail_is_blank(image, rows, box, coverage_end, left, top, view.lines))
                    if q.kind=='多选题' and len(rows)>=2:
                        # 多选没有固定选项数。完整题容器还须覆盖首尾方框，
                        # 行距出现缺口时不将后面的 C/D 重新编号为 B/C。
                        ys = [row[3] for row in rows]
                        gaps = np.diff(ys)
                        pitch = float(np.median(gaps))
                        coverage_ok = (max(gaps) <= min(gaps)*1.5
                            and ys[0]-(stem[3]-top) <= max(max(rs)*4,pitch*1.2)
                            and end_y-top-ys[-1] <= max(max(rs)*3,pitch*.9))
                    geometry_ok = (count_ok
                        and max(xs)-min(xs) <= max(4, column[1]*.3)
                        and max(rs) <= min(rs)*1.4)
                    if not geometry_ok:
                        rows = []
                    elif not coverage_ok:
                        # 大间距的真实图片选项可能让选项行不完全落入题容器，
                        # 但只保留完全无文字的行作为视觉候选；最终读取若补回
                        # 可读文字，下面的 image_options 判定仍会清除该标记。
                        has_text = any(
                            normalize_text(word.text)
                            and b0 <= word.cy < b1
                            and word.x0 >= cx + radius * .5
                            and word.x1 < view.width * .72
                            for b0, b1, cx, cy, radius in rows
                            for word in view.lines
                        )
                        if has_text:
                            rows = []
                        else:
                            fallback_text_coverage_ok = False
                choices = [dict(letter=chr(65+i),bounds=(box[0],b0+top,box[2],b1+top),
                    control_bounds=(x-r+left,y-r+top,x+r+left,y+r+top),selected=None,offscreen=False)
                    for i,(b0,b1,x,y,r) in enumerate(rows)]
                fallback = len(choices)>=2
        letters = [row['letter'] for row in choices]
        if len(choices)<2 or letters != [chr(ord('A')+i) for i in range(len(choices))]:
            q.complete = False
            continue
        options = []
        memo_regions = {}
        used_short_label = False
        visible_end = option_area[3] if option_area and q.kind=='多选题' else box[3] if box else None
        all_visible = not fallback or (box is not None and visible_end is not None
            and 0<=box[1]-top<visible_end-top<=view.height)
        first_y = min(row['bounds'][1]-top for row in choices)
        paragraphs = [] if q.case_identity else [normalize_text(line.text) for line in view.lines
            if q.start.y1<=line.y0<first_y and q.start.x0-15<=line.x0 and line.x1<view.width*.72
            and not QUESTION_RE.match(normalize_text(line.text))]
        for text in paragraphs:
            if text and compact_text(text) not in compact_text(q.text):
                q.text = normalize_text(q.text+' '+text)
        for row_index, row in enumerate(choices):
            x0,y0,x1,y1 = row['bounds']
            x0,x1,y0,y1 = x0-left,x1-left,y0-top,y1-top
            control = row.get('control_bounds')
            if not control or row.get('offscreen') is True or not (0<=y0<y1<=view.height):
                all_visible = False
                continue
            a,b,c,d = control
            cx,cy = int((a+c)/2-left),int((b+d)/2-top)
            radius = max(4,round(min(c-a,d-b)/2))
            if not (0<=cx-radius<cx+radius<=view.width and 0<=cy-radius<cy+radius<=view.height):
                all_visible = False
                continue
            words = [line for line in view.lines if y0<=line.cy<y1
                     and c-left+2<=line.x0 and line.x1<view.width*.72]
            text = normalize_text(' '.join(line.text for line in sorted(words,key=lambda l:(l.y0,l.x0))))
            short_bounds = None
            if q.kind in {'单选题', '多选题'} and stem and box:
                # CV 恢复的行框只是控件附近窄带；还须检查相邻行之间的完整
                # 纵向空间，避免将带外续行截掉后两次识别成相同的首行。
                label_top = (choices[row_index-1]['bounds'][3] if row_index else stem[3])-top
                label_bottom = (choices[row_index+1]['bounds'][1] if row_index+1 < len(choices)
                    else option_area[3] if option_area else group['review_bounds'][1]
                    if group.get('review_bounds') else box[3])-top
                # Chrome 的相邻原生行框可能因取整重叠 1--2 个物理像素。
                # 保留当前整行，而不是因此禁用短字补读；只修正邻行边界，
                # 题干/末端裁剪、较大重叠或伸入相邻真控件仍不放宽。
                if 0 < label_top-y0 <= 2 and row_index:
                    previous_control = choices[row_index-1].get('control_bounds')
                    if previous_control and previous_control[3]-top <= y0:
                        label_top = y0
                if 0 < y1-label_bottom <= 2 and row_index+1 < len(choices):
                    next_control = choices[row_index+1].get('control_bounds')
                    if next_control and next_control[1]-top >= y1:
                        label_bottom = y1
                if label_top <= y0 < y1 <= label_bottom:
                    # 题目容器可能横跨整个正文宽度并超过 72%；选项文字与单行
                    # 核验只取左侧正文列。超出列边界的真实文字会因紧邻裁切边
                    # 被 _native_option_line_text 拒绝，不能借此放宽核验门槛。
                    text_left = max(0, int(c-left+3))
                    text_right = min(int(x1), int(view.width*.72))
                    text_top = max(0, int(label_top))
                    text_bottom = min(view.height, int(label_bottom))
                    if option_area:
                        text_top = max(text_top, int(option_area[1]-top))
                        text_bottom = min(text_bottom, int(option_area[3]-top))
                    text_bounds = None
                    if text_left < text_right and text_top < text_bottom:
                        text_bounds = (text_left, text_top, text_right, text_bottom)
                        verified = _native_option_line_text(image, text_bounds, cy, radius, line_reader)
                        if verified:
                            text = verified
                    if (all_visible and not any(choice.get('offscreen') is True for choice in choices)
                            and left <= box[0] < box[2] <= left+view.width
                            and top <= box[1] < box[3] <= top+view.height
                            and box[0] <= stem[0] < stem[2] <= box[2]
                            and box[1] <= stem[1] < stem[3] <= box[3]):
                        short_bounds = text_bounds
            if not text:
                text = _read_band_text(image,q,max(0,int(cy-radius)),min(view.height,int(cy+radius)),
                                       line_reader,view.lines,left_edge=int(c-left+3))
            if not text and short_bounds and short_option_reader is not None:
                a0,b0,c0,d0 = short_bounds
                if 0 <= a0 < c0 <= int(view.width*.72) and 0 <= b0 < d0 <= view.height:
                    text = short_option_reader(image[b0:d0, a0:c0])
            if not text and q.kind == '判断题' and short_label_reader is not None:
                label_left = max(0, int(c-left+3))
                label_right = min(view.width, int(x1), int(view.width*.72))
                if label_left < label_right:
                    text = short_label_reader(image[int(y0):int(y1), label_left:label_right])
                    used_short_label |= bool(text)
            text = _clean_option_text(text)
            if short_bounds:
                memo_regions[row['letter']] = (short_bounds, cy, radius)
            selected = row.get('selected')
            if q.kind == '多选题' and selected is not True:
                # 已显示的实心蓝方框是选中的正面证据，不能被不支持的原生
                # SelectionItem 默认 False 覆盖，避免重扫后反复取消/勾选。
                selected = _option_selected(image,q,cy,cx,radius)
            elif selected is not True and selected is not False:
                selected = _option_selected(image,q,cy,cx,radius)
            options.append(QuizOption(row['letter'],text,
                OcrLine(text,1.0,int(c-left+3),max(0,int(y0)),min(view.width,int(x1)),min(view.height,int(y1))),
                selected=selected,control_center=(cx,cy),control_radius=radius))
        q.options = options
        # 只有由视觉检测补出的圆钮行才视为图片选项。原生选项树明确给出
        # 选项而文字读不出来，属于 OCR 失败，不能自动补占位文本并判定完成，
        # 否则会破坏“读不清就不猜”的既有约束。
        q.image_options = bool(
            fallback
            and len(options) >= 2
            and all(not normalize_text(option.text) for option in options)
        )
        if q.image_options:
            _fill_image_option_placeholders(q)
        q.complete = all_visible and len(options)==len(choices) and all(option.text for option in options)
        if not q.image_options and fallback and not fallback_text_coverage_ok:
            q.complete = False
        if q.case_identity:
            q.complete = q.complete and case_stems_complete.get(q.number, False)
        if used_short_label and (len(options) != 2 or len({option.text for option in options}) != 2):
            q.complete = False
        if (q.complete and not q.image_options
                and isinstance(multiline_text_cache, MutableMapping) and option_area and stem and box
                and len(options) == len(choices) == len(memo_regions)
                and len({normalize_text(option.text) for option in options}) == len(options)
                and sum(other.get('key') == q.native_key for other in groups) == 1
                and sum(other.get('number') == q.number for other in groups) == 1
                and _inside_case_bounds(_case_bounds(option_area), _case_bounds(box))
                and option_area[1] >= stem[3]-2
                and all(_inside_case_bounds(_case_bounds(row.get('control_bounds')), _case_bounds(option_area))
                    and option_area[1] <= row['bounds'][1] < row['bounds'][3] <= option_area[3]
                    for row in choices)):
            for option in options:
                region, cy, radius = memo_regions[option.letter]
                # 原生区域给出完整选项范围，既有控件核验给出行序；即使控件
                # 来自有界 CV 恢复，也只在完整像素和 OCR 行覆盖均吻合后缓存。
                if (option_area[0]-left <= region[0] < region[2] <= option_area[2]-left
                        and option_area[1]-top <= region[1] < region[3] <= option_area[3]-top):
                    canonical = _memoized_multiline_option_text(image, region, cy, radius, view.lines,
                        option.text, q.native_key, option.letter, multiline_text_cache)
                    option.text = canonical
                    option.line = replace(option.line, text=canonical)
        if (fallback or q.case_identity) and q.complete:
            recovered.append(q.number)
    return recovered


def _find_confirm_submit(lines: list[OcrLine], width: int | None = None) -> tuple[OcrLine | None, OcrLine | None, bool]:
    confirm_line = None
    for line in lines:
        text = compact_text(line.text)
        # 悬浮窗会显示“已确认提交，等待结果…”，它不是待操作的弹窗。
        # 题干中引用此短语、目录/悬浮窗里的状态文字也不能作为弹窗标题。
        request = (text.startswith(('确认提交', '是否确认提交', '是否提交')) or
                   ('确认提交' in text and any(cue in text for cue in ('未做完', '未作答', '还有未', '尚未'))))
        if (request and not QUESTION_RE.match(normalize_text(line.text))
                and not any(cue in text for cue in ('等待结果', '已确认提交'))
                and (width is None or line.cx < width*.75)):
            confirm_line = line
            break
    if confirm_line is None:
        return None, None, False
    def in_dialog_row(line):
        return (0 <= line.cy-confirm_line.cy <= max(220, confirm_line.height*12)
                and (width is None or line.cx < width*.75))
    submits = [l for l in lines if compact_text(l.text) == "提交" and in_dialog_row(l)]
    cancels = [l for l in lines if compact_text(l.text) == "取消" and in_dialog_row(l)]
    if not submits and not cancels:
        return None, None, False
    cancel = None
    if cancels:
        cancel = min(
            cancels,
            key=lambda l: (l.cx - confirm_line.cx) ** 2 + (l.cy - confirm_line.cy) ** 2,
        )
    submit = None
    if submits:
        # 优先选和“取消”同一行的弹窗按钮；页面底部的另一个“提交”通常离得很远
        if cancel is not None:
            same_row = [l for l in submits if abs(l.cy - cancel.cy) <= 35]
            if same_row:
                submit = min(same_row, key=lambda l: abs(l.cx - cancel.cx))
        if submit is None:
            below = [l for l in submits if 0 <= l.cy - confirm_line.cy <= 220]
            if below:
                submit = min(below, key=lambda l: abs(l.cy - confirm_line.cy))
        if submit is None:
            submit = min(
                submits,
                key=lambda l: (l.cx - confirm_line.cx) ** 2 + (l.cy - confirm_line.cy) ** 2,
            )
    return submit, cancel, True


def _answer_feedback_mark(image: np.ndarray, anchor: OcrLine, body_right: int,
                          *, reject_conflicts: bool = False,
                          vertical_bounds: tuple[int, int] | None = None) -> tuple[str, str]:
    """只看答案卡右侧标记；红框批注、橙色部分得分不当作明确答错。"""
    h,w=image.shape[:2]
    x0=max(anchor.x1+10,int(body_right*.65)); x1=min(w,body_right)
    pad=max(18,int(anchor.height*1.1))
    y0,y1=max(0,anchor.cy-pad),min(h,anchor.cy+pad)
    if vertical_bounds is not None:
        y0, y1 = max(y0, vertical_bounds[0]), min(y1, vertical_bounds[1])
    if x1<=x0 or y1<=y0:
        return 'unknown',''
    hsv=cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    masks={
        'wrong':((hsv[:,:,0]<9)|(hsv[:,:,0]>170))&(hsv[:,:,1]>105)&(hsv[:,:,2]>100),
        'correct':(hsv[:,:,0]>38)&(hsv[:,:,0]<95)&(hsv[:,:,1]>90)&(hsv[:,:,2]>110),
        'partial':(hsv[:,:,0]>=9)&(hsv[:,:,0]<38)&(hsv[:,:,1]>100)&(hsv[:,:,2]>130),
    }
    found = set()
    components = {'wrong': [], 'correct': [], 'partial': []}
    rejected_red = []
    for verdict in ('wrong','correct','partial'):
        mask=masks[verdict].astype(np.uint8)*255
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        # 连通域能读到批注矩形内部的独立叉号；外轮廓检索会丢掉它。
        for component in range(1, count):
            x,y,bw,bh,_ = stats[component]
            if not (max(7,anchor.height*.3)<=bw<=anchor.height*3 and max(7,anchor.height*.3)<=bh<=anchor.height*3):
                continue
            if not .45<bw/max(1,bh)<1.8:
                continue
            yy,xx=np.where(labels[y:y+bh,x:x+bw]==component)
            if len(xx)<12:
                continue
            component_data = (int(x), int(y), int(bw), int(bh), len(xx),
                labels[y:y+bh,x:x+bw] == component)
            if verdict=='wrong':
                nx,ny=xx/max(1,bw-1),yy/max(1,bh-1)
                d1,d2=np.abs(nx-ny)<.22,np.abs(nx+ny-1)<.22
                if float((d1|d2).mean())<.72 or float(d1.mean())<.25 or float(d2.mean())<.25:
                    if reject_conflicts:
                        rejected_red.append(component_data)
                    continue
            if not reject_conflicts:
                return verdict,{'wrong':'red-x','correct':'green-mark','partial':'orange-mark'}[verdict]
            found.add(verdict)
            components[verdict].append(component_data)
    if reject_conflicts and components['partial']:
        def same_glyph_edge(orange, red):
            ox, oy, ow, oh, area, pixels = orange
            rx, ry, rw, rh, red_area, red_pixels = red
            roi_height, roi_width = hsv.shape[:2]
            if any(x <= 0 or y <= 0 or x+cw >= roi_width or y+ch >= roi_height
                   for x, y, cw, ch in ((ox, oy, ow, oh), (rx, ry, rw, rh))):
                return False
            if (not (rx <= ox and ry <= oy and ox+ow <= rx+rw and oy+oh <= ry+rh)
                    or area > red_area/4):
                return False
            # 只担保同一个已核验 X：橙色每个像素都须紧邻这个红色连通域，
            # 不能吞掉 X 包围框空隙中的独立标记，也不能合并多个红色主体。
            adjacent = cv2.dilate(red_pixels.astype(np.uint8), np.ones((3, 3), np.uint8))
            local = adjacent[oy-ry:oy-ry+oh, ox-rx:ox-rx+ow]
            return bool(np.all(local[pixels]))
        remaining_orange = [orange for orange in components['partial']
            if not any(same_glyph_edge(orange, red) for red in components['wrong'])]
        if not remaining_orange:
            found.discard('partial')
        elif any(same_glyph_edge(orange, red) for orange in remaining_orange for red in rejected_red):
            # 红色主体没有通过 X 形核验时，同局部彩边仍不能解释为明确批改。
            return 'unknown', 'unverified-red-mark'
    if len(found) == 1:
        verdict = next(iter(found))
        return verdict,{'wrong':'red-x','correct':'green-mark','partial':'orange-mark'}[verdict]
    if len(found) > 1:
        return 'unknown', 'conflicting-marks'
    return 'unknown',''


def _judgment_label(text: str) -> str | None:
    """仅完整、明确的判断标签可同义归一；不从句子中截取“对/错”。"""
    text = normalize_text(text).casefold().replace('\ufe0f', '').strip()
    pairs = {'(': ')', '[': ']', '【': '】', '“': '”', '"': '"', "'": "'"}
    while len(text) >= 2 and text[0] in pairs and text[-1] == pairs[text[0]]:
        text = text[1:-1].strip()
    if text in {'对', '正确', '是', '真', 'true', '√', '✓', '✔', '✅'}:
        return 'true'
    if text in {'错', '错误', '否', '假', 'false', '×', '✕', '✖', '✗', '✘', '❌'}:
        return 'false'
    return None


def _judgment_submitted_letters(question: ExamQuestion, value: str) -> list[str]:
    """显示值须唯一对应本题实际选项；字母与标签同时出现时必须一致。"""
    if not question.complete or len(question.options) != 2:
        return []
    value = normalize_text(value)
    letters = {option.letter for option in question.options}
    if (len(letters) != 2 or any(not re.fullmatch(r'[A-H]', option.letter)
            or not normalize_text(option.text) for option in question.options)):
        return []
    # 纯字母本身是明确的已提交值，兼容无需真假标签语义的既有批改格式。
    if re.fullmatch(r'[A-H]', value, re.I):
        return [value.upper()] if value.upper() in letters else []
    labels = {}
    for option in question.options:
        label = _judgment_label(option.text)
        if label is None or label in labels:
            return []
        labels[label] = option.letter
    if set(labels) != {'true', 'false'}:
        return []
    candidates = set()
    label = _judgment_label(value)
    if label is not None:
        candidates.add(labels[label])
    explicit = re.fullmatch(r'([A-H])\s*(?:[.．、:：]\s*)?(.+)', value, re.I)
    if explicit and explicit.group(1).upper() in letters:
        label = _judgment_label(explicit.group(2))
        if label is None or labels[label] != explicit.group(1).upper():
            return []
        candidates.add(labels[label])
    return sorted(candidates) if len(candidates) == 1 else []


def _judgment_review_value(anchor: OcrLine, lines: list[OcrLine], width: int) -> str:
    match = re.search(r'我的答案\s*[:：]?\s*(.*)', normalize_text(anchor.text))
    if not match:
        return ''
    next_field = r'(?:正确答案|参考答案|答案解析|批改结果|得分|解析)\s*[:：]?'
    parts = re.split(next_field, match.group(1), maxsplit=1)
    value = parts[0]
    if len(parts) > 1:
        return value.strip()
    # 只拼紧邻答案字段的同基线小块；远处批改勾叉不能充当已提交标签。
    cursor = anchor.x1
    following = sorted((line for line in lines if line is not anchor
        and line.x0 >= anchor.x1 - 2 and line.x1 < width * .6
        and abs(line.cy-anchor.cy) < max(12, anchor.height*.6)), key=lambda line: line.x0)
    for line in following:
        if line.x0-cursor > max(32, anchor.height*2) or line.x1-anchor.x1 > max(96, anchor.height*6):
            break
        text = normalize_text(line.text)
        parts = re.split(next_field, text, maxsplit=1)
        value += ' ' + parts[0]
        if len(parts) > 1:
            break
        cursor = line.x1
    return value.strip()


def _text_review_value(anchor: OcrLine, lines: list[OcrLine], width: int) -> str:
    """Text answers are data: words such as 解析 inside them are not delimiters."""
    match = re.search(r'我的答案\s*[:：]\s*(.*)', anchor.text)
    if not match:
        return ''
    value = match.group(1)
    cursor = anchor.x1
    following = sorted((line for line in lines if line is not anchor
        and line.x0 >= anchor.x1-2 and line.x1 < width*.6
        and abs(line.cy-anchor.cy) < max(12,anchor.height*.6)),key=lambda line:line.x0)
    for line in following:
        if line.x0-cursor > max(32,anchor.height*2) or line.x1-anchor.x1 > max(96,anchor.height*6):
            break
        value += ' '+line.text
        cursor = line.x1
    # A merged reference/grade field has no safe text-value boundary. Refuse it
    # entirely instead of saving a shortened answer as confirmed-correct.
    if re.search(r'(?:正确答案|参考答案|答案解析|批改结果|得分|解析)\s*[:：]',value):
        return ''
    return value.strip()


def _single_blank_review_block(image: np.ndarray, lines: list[OcrLine], question: ExamQuestion,
                               anchor: OcrLine, width: int) -> ExamFeedback | None:
    """仅从本题原生边界内的“我的答案/第一空/正文”读取单空批改。"""
    if (question.kind != '填空题' or not question.text_review_structure_complete
            or not re.fullmatch(r'我的答案\s*[:：]\s*', normalize_text(anchor.text))):
        return None
    box, native_anchor = question.text_review_question_bounds, question.text_review_anchor_bounds
    if (not box or not native_anchor or len(question.text_fields) != 1
            or question.text_fields[0].get('index') != 1):
        return None
    tolerance = max(4, int(anchor.height*.35))
    if (not (box[0] <= anchor.x0 < anchor.x1 <= box[2]
            and box[1] <= anchor.y0 < anchor.y1 < box[3])
            or abs(anchor.x0-native_anchor[0]) > tolerance
            or not native_anchor[1]-tolerance <= anchor.cy <= native_anchor[3]+tolerance):
        return None
    text_right = min(box[2], int(width*.62))
    region = [line for line in lines if line is not anchor
        and anchor.y1 < line.y0 < box[3] and box[0] <= line.x0 < line.x1 < text_right]
    blank_pattern = r'第\s*[0-9一二三四五六七八九十]+\s*空\s*[:：]'
    labels = [line for line in region if re.match(blank_pattern, normalize_text(line.text))]
    if len(labels) != 1:
        return None
    label = labels[0]
    if (not re.fullmatch(r'第\s*(?:1|一)\s*空\s*[:：]', normalize_text(label.text))
            or abs(label.x0-anchor.x0) > tolerance
            or not 0 < label.y0-anchor.y1 <= max(60, anchor.height*3)
            or label.y1 >= box[3]):
        return None
    values = [line for line in region if line is not label and label.y1 <= line.y0
        and line.y0-label.y1 <= max(12, label.height*.7)
        and abs(line.x0-label.x0) <= tolerance]
    if len(values) != 1:
        return None
    value_line = values[0]
    value = value_line.text.strip() if isinstance(value_line.text, str) else ''
    if (not value or len(value) > 40 or value_line.y1 >= box[3]-2
            or any(line is not label and line is not value_line for line in region)
            or re.search(r'(?:正确答案|参考答案|答案解析|批改结果|得分|解析)\s*[:：]', value)
            or re.search(r'我的答案|'+blank_pattern, value)):
        return None
    # 只接受短单行。续行像素、截断正文以及参考字段都不能拼成已提交答案。
    below = image[value_line.y1+3:min(box[3]-2, value_line.y1+int(value_line.height*1.7)),
                  anchor.x0:text_right]
    if (below.size == 0 or np.count_nonzero(cv2.cvtColor(below, cv2.COLOR_BGR2GRAY) < 160) >= 12):
        return None
    body_right = min(box[2], int(width*.79))
    overall, overall_evidence = _answer_feedback_mark(image, anchor, body_right, reject_conflicts=True)
    individual, individual_evidence = _answer_feedback_mark(image, label, body_right, reject_conflicts=True)
    if overall not in {'wrong', 'correct', 'partial'} or individual != overall:
        return None
    # 反馈副本只保留空号结构，不能把批改卡或旧编辑令牌用于后续输入。
    graded = replace(question, complete=True, text_fields=[
        dict(index=field['index'], label=field.get('label', '')) for field in question.text_fields])
    return ExamFeedback(graded, [value], overall,
        'single-blank-review-block:'+overall_evidence+'/'+individual_evidence)


def read_exam_feedback(image: np.ndarray, lines: list[OcrLine], questions: list[ExamQuestion], width: int) -> list[ExamFeedback]:
    feedback=[]
    for anchor in lines:
        text=normalize_text(anchor.text)
        if '我的答案' not in compact_text(text) or anchor.x0>=width*.72:
            continue
        question=next((q for q in reversed(questions) if q.start.y0<anchor.y0),None)
        case_matches = []
        for candidate in questions:
            box, review, region = (candidate.case_question_bounds, candidate.case_review_bounds,
                candidate.case_review_region_bounds)
            if not candidate.case_identity or not box or not review or not region:
                continue
            tolerance = max(4, int(min(anchor.height, review[3]-review[1])*.35))
            if (_inside_case_bounds(box, (0, 0, width, image.shape[0]))
                    and _inside_case_bounds(region, box) and _inside_case_bounds(review, region)
                    and _inside_case_bounds((anchor.x0, anchor.y0, anchor.x1, anchor.y1), region)
                    and abs(anchor.x0-review[0]) <= tolerance
                    and review[1]-tolerance <= anchor.y0 < anchor.y1 <= review[3]+tolerance
                    and re.match(r'^我的答案\s*[:：]', text)
                    and not re.search(r'(?:正确答案|参考答案|答案解析|批改结果|得分|解析)\s*[:：]', text)):
                case_matches.append(candidate)
        if len(case_matches) > 1:
            continue
        if case_matches:
            question = case_matches[0]
        elif question is not None and question.case_identity:
            # 父总批改、邻叶批改或离屏的未知批改不能按“最近一题”分给子题。
            continue
        if question is None:
            continue
        if not case_matches and not question.case_identity:
            # 后一题的批改卡不能被归给前一题：题面与卡片之间若夹着未成功解析的
            # 下一题标题（OCR 可能漏括号或题型字），宁可不归属，也不伪造冲突。
            if any(line is not question.start
                   and question.start.y0 < line.y0 < anchor.y0
                   and abs(line.x0 - question.start.x0) <= max(60, question.start.height * 2)
                   and _QUESTION_HEADER_HINT_RE.match(normalize_text(line.text))
                   for line in lines):
                continue
        review_lines = lines
        # Grading marks sit beyond 72% on wide course pages. Keep them in the
        # scan while stopping before the right-hand directory (about 80%).
        body_right = int(width*.79)
        mark_options = {}
        if question.case_identity:
            region = question.case_review_region_bounds
            review_lines = [line for line in lines
                if region[0] <= line.x0 < line.x1 <= region[2] and region[1] <= line.y0 < line.y1 <= region[3]]
            body_right = min(body_right, region[2])
            mark_options = dict(reject_conflicts=True, vertical_bounds=(region[1], region[3]))
        if question.kind in {'填空题', '简答题'}:
            block = _single_blank_review_block(image, review_lines, question, anchor, width)
            if block is not None:
                feedback.append(block)
                continue
            # 单空批改只读取本题明示的已提交正文，不把输入框当前值或参考答案当作批改。
            values = []
            if len(question.text_fields) == 1 and question.kind == '填空题':
                value = _text_review_value(anchor, review_lines, width)
                below = image[min(image.shape[0],anchor.y1+3):min(image.shape[0],anchor.y1+int(anchor.height*1.7)),
                    max(0,anchor.x0):min(width,int(width*.62))]
                # 仅接纳完整可见的短单行；下方还有正文像素时可能是续行或另一批改字段。
                full_line = (anchor.x1 < width*.62 and anchor.y1+anchor.height*1.7 <= image.shape[0]
                    and below.size > 0 and np.count_nonzero(cv2.cvtColor(below,cv2.COLOR_BGR2GRAY)<160) < 12)
                if value and len(value) <= 40 and full_line:
                    values = [value]
            verdict, evidence = _answer_feedback_mark(image, anchor, body_right, **mark_options)
            feedback.append(ExamFeedback(question, values, verdict, evidence))
            continue
        if question.kind == '判断题':
            letters = _judgment_submitted_letters(question, _judgment_review_value(anchor, review_lines, width))
            verdict,evidence=_answer_feedback_mark(image,anchor,body_right,**mark_options)
            feedback.append(ExamFeedback(question,letters,verdict,evidence))
            continue
        match=re.search(r'我的答案\s*[:：]?\s*([A-H](?:[\s,，、]*[A-H])*)',text,re.I)
        if not match:
            following=[l for l in review_lines if l is not anchor and l.x0>=anchor.x1-2 and
                       l.x1<width*.6 and abs(l.cy-anchor.cy)<max(12,anchor.height*.6) and
                       re.fullmatch(r'[A-H](?:[\s,，、]*[A-H])*',normalize_text(l.text),re.I)]
            if following:
                text+=' '+min(following,key=lambda l:l.x0).text
                match=re.search(r'我的答案\s*[:：]?\s*([A-H](?:[\s,，、]*[A-H])*)',text,re.I)
        letters=sorted(set(re.findall(r'[A-H]',match.group(1).upper()))) if match else []
        verdict,evidence=_answer_feedback_mark(image,anchor,body_right,**mark_options)
        feedback.append(ExamFeedback(question,letters,verdict,evidence))
    return feedback


def detect_exam_page(
    image: np.ndarray,
    lines: list[OcrLine],
    width: int,
    height: int,
    has_time: bool,
    line_reader: Callable[[np.ndarray], str] | None = None,
) -> ExamPage:
    exam = ExamPage()
    texts = [normalize_text(l.text) for l in lines]
    compact_all = "\n".join(compact_text(t) for t in texts)
    exam.quiz_tab = find_quiz_tab(lines, width, height)

    m = TOTAL_RE.search(normalize_text(" ".join(texts)))
    if m:
        try:
            exam.total = int(m.group(1))
            if exam.total <= 0:
                exam.total = None
        except ValueError:
            exam.total = None

    confirm_submit, cancel, confirm = _find_confirm_submit(lines, width)
    exam.confirm = confirm
    exam.confirm_submit = confirm_submit
    exam.cancel = cancel

    next_button = find_next_button(lines)
    exam.next_button = next_button
    fail_lines=[line for line in lines if any(cue in compact_text(line.text) for cue in
        ('未达到及格线','未达及格线','未通过请重做','不及格请重做'))]
    exam.retry_required=bool(fail_lines)
    for notice in fail_lines:
        def dialog_button(label):
            candidates=[l for l in lines if compact_text(l.text)==label and
                        notice.cy<l.cy<notice.cy+height*.25 and width*.2<l.cx<width*.75]
            return min(candidates,key=lambda l:abs(l.cy-notice.cy)) if candidates else None
        retry_cancel=dialog_button('取消')
        retry_confirm=dialog_button('确定')
        paired = (retry_cancel is not None and retry_confirm is not None and
                  abs(retry_cancel.cy-retry_confirm.cy) < max(retry_cancel.height,retry_confirm.height)*1.5)
        title = any(compact_text(l.text)=='提示' and 0<notice.cy-l.cy<height*.2
                    and abs(l.cx-notice.cx)<width*.2 for l in lines)
        # 相同文案也出现在测验顶部的橙色状态条。只有弹窗结构才遮挡题面。
        if paired or title:
            exam.retry_dialog = True
            exam.retry_cancel=retry_cancel
            exam.retry_confirm=retry_confirm
            break
    exam.retry_button=find_button(lines,['重新答题','重新作答','重做','再做一次'],exact=True)
    exam.retry_required |= exam.retry_button is not None

    has_result = any("我的答案" in compact_text(t) for t in texts)
    exam.review=has_result
    exam.passed = bool(has_result and not exam.retry_required and any(
        l.x0 < width*.72 and compact_text(l.text) in {'任务点已完成','章节测验已完成','测验已通过','已通过','已完成'}
        for l in lines))
    if exam.passed:
        exam.result_evidence = 'visible-completion-label'
    has_score = any(re.search(r"\d+(?:\.\d+)?\s*分", t) for t in texts)
    exam.result = bool((exam.passed or (has_result and (next_button or has_score))) and not exam.retry_required)

    alerts = [t for t in texts if any(k in t for k in ("请完成所有题目", "还有题目未作答", "请答完", "未作答", "未做完"))]
    exam.alert = " ".join(alerts[:3])

    if exam.confirm:
        exam.detected = True
        return exam

    questions = _build_exam_questions(image, lines, width, height, line_reader)
    exam.questions = questions
    exam.feedback=read_exam_feedback(image,lines,questions,width)
    exam.submit = find_button(lines, ["提交", "提交试卷", "交卷"], exact=True)
    if exam.review or exam.retry_required:
        exam.detected=True
        return exam
    if questions:
        if len(questions) >= 2:
            exam.detected = True
        elif not has_time and (exam.submit or exam.total or exam.quiz_tab):
            exam.detected = True
        elif exam.total is not None:
            exam.detected = True
    if not exam.detected and not has_time and exam.submit:
        # 只有存在“题量”或解析出了带编号的题目时才按整页测验处理。
        # 视频上的单题弹窗也有“提交”和“章节测验”标签，但它没有题量/编号，
        # 必须交给 detect_quiz 直接作答，不能进入会滚动的整页测验流程。
        if exam.total is not None or questions:
            exam.detected = True
    if not exam.detected and not has_time and exam.total is not None:
        # 有些章节测验页先加载出“题量:5/满分”，题目和提交按钮稍后才渲染；
        # 只要确认有题量，就按整页测验进入，由 _handle_exam 继续滚动识别。
        exam.detected = True
    return exam


def _judgment_option_match(text: str) -> tuple[str, str] | None:
    """读取带圆形控件/虚线噪声的判断题选项行，只接受规范对错标签。"""
    match = _JUDGMENT_OPTION_RE.match(normalize_text(text))
    return (match.group(1).upper(), match.group(2)) if match else None


def _extract_options(lines: list[OcrLine], kind: str) -> tuple[list[QuizOption], bool]:
    options: dict[str, QuizOption] = {}
    standalone: dict[str, OcrLine] = {}
    for line in lines:
        text = normalize_text(line.text)
        m = OPTION_RE.match(text) or OPTION_SPACE_RE.match(text)
        if m:
            letter = m.group(1).upper()
            body = m.group(2).strip(" .．、:：")
            if body and len(body) <= 500:
                old = options.get(letter)
                clean = kind == "判断题" and compact_text(body) in _JUDGMENT_CANONICAL
                old_clean = (old is not None and kind == "判断题"
                             and compact_text(old.text) in _JUDGMENT_CANONICAL)
                if clean:
                    body = compact_text(body)
                if (old is None or (clean and not old_clean) or
                        (clean and old_clean and line.height < old.line.height) or
                        (not old_clean and len(body) > len(old.text))):
                    options[letter] = QuizOption(letter, body, line)
            else:
                standalone[letter] = line
            continue
        if kind == "判断题":
            noisy = _judgment_option_match(text)
            if noisy:
                letter, body = noisy
                old = options.get(letter)
                old_clean = (old is not None
                             and compact_text(old.text) in _JUDGMENT_CANONICAL)
                if old is None or not old_clean or line.height < old.line.height:
                    options[letter] = QuizOption(letter, body, line)
                continue
        m2 = OPTION_LETTER_RE.match(text)
        if m2:
            standalone[m2.group(1).upper()] = line

    # 有些页面把 A/B/C/D 单独识别成一个框，合并同一行右侧的文本
    for letter, letter_line in standalone.items():
        if letter in options:
            continue
        best_line = None
        best_dist = 10_000
        for line in lines:
            if line is letter_line:
                continue
            dy = abs(line.cy - letter_line.cy)
            # OCR 常把“A、”和“心理”拆成两个紧挨着的框，
            # 两者的 x 还可能重叠几像素，不能简单要求 x0 > x1。
            if dy > max(42, int(letter_line.height * 2.2)):
                continue
            if line.x0 < letter_line.x1 - 15:
                continue
            dist = max(0, line.x0 - letter_line.x1) + dy * 3
            if dist < best_dist and dist < 500:
                best_dist, best_line = dist, line
        if best_line is not None:
            options[letter] = QuizOption(letter, normalize_text(best_line.text), letter_line)

    # 少数播放器把复选框和选项文字分开渲染：例如字母 C 只在紫色方框里，
    # OCR 只读到“法律”。按行间距和字母顺序把这类“无字母的文字行”补回缺失选项。
    if kind != "判断题" and 2 <= len(options) + len(standalone) <= 8:
        used = {id(o.line) for o in options.values()} | {
            id(line) for line in standalone.values()
        }
        known = {letter: line.cy for letter, line in standalone.items()}
        known.update({letter: opt.line.cy for letter, opt in options.items()})
        ordered_known = sorted(known.values())
        gaps = [
            ordered_known[i + 1] - ordered_known[i]
            for i in range(len(ordered_known) - 1)
            if ordered_known[i + 1] - ordered_known[i] > 20
        ]
        spacing = sorted(gaps)[len(gaps) // 2] if gaps else 90
        # 多行选项会把下一项基线推远，实测选项间距可能明显大于单行行距；
        # 行距容差随实测间距放宽，避免漏掉紧随末项的无字母正文行。
        row_tolerance = max(30.0, min(90.0, spacing * .4))
        min_x = min((opt.line.x0 for opt in options.values()), default=0)
        min_x = min([min_x] + [line.x0 for line in standalone.values()])
        max_x = max((opt.line.x1 for opt in options.values()), default=0)
        for letter in "ABCDEFGH":
            if letter in options or letter in standalone:
                continue
            lower = [known[k] for k in known if k < letter]
            upper = [known[k] for k in known if k > letter]
            if lower and upper:
                expected = (max(lower) + min(upper)) / 2
            elif lower:
                expected = max(lower) + spacing
            elif upper:
                expected = min(upper) - spacing
            else:
                continue
            best_line = None
            best_dist = 999.0
            for line in lines:
                if id(line) in used:
                    continue
                if abs(line.cy - expected) > row_tolerance:
                    continue
                if line.x0 < min_x - 10 or line.x1 > max_x + 120:
                    continue
                text = normalize_text(line.text)
                if not text or len(text) > 80:
                    continue
                if any(k in text for k in ("提交", "回答", "下一", "上一", "知识点")):
                    continue
                dist = abs(line.cy - expected) + max(0, line.x0 - (min_x + 300))
                if dist < best_dist:
                    best_dist = dist
                    best_line = line
            if best_line is not None:
                options[letter] = QuizOption(
                    letter, normalize_text(best_line.text), best_line
                )
                used.add(id(best_line))
                known[letter] = best_line.cy

    if len(options) < 2 and kind == "判断题":
        right = find_button(lines, ["正确", "对", "√"], exact=True)
        wrong = find_button(lines, ["错误", "错", "×"], exact=True)
        if right and wrong:
            options.setdefault("A", QuizOption("A", "正确", right))
            options.setdefault("B", QuizOption("B", "错误", wrong))
    if kind == "判断题":
        options = {key: opt for key, opt in options.items() if key in {"A", "B"}}

    ordered = sorted(options.values(), key=lambda o: (o.line.cy, o.line.cx))
    letters = [o.letter for o in ordered]
    multiple_sets = len(set(letters)) != len(letters)
    return ordered, multiple_sets


def _quiz_kind(text: str) -> str:
    for kind in ("多选题", "单选题", "判断题", "填空题", "简答题", "不定项选择题"):
        if kind in text:
            return "多选题" if kind == "不定项选择题" else kind
    return "选择题"


def _popup_marker(lines: list[OcrLine], width: int, submit: OcrLine | None) -> OcrLine | None:
    if not submit:
        return None
    markers = [line for line in lines if compact_text(line.text) in
               {"判断题", "单选题", "多选题", "不定项选择题"} and
               line.x0 < width * .65 and line.y1 < submit.y0]
    return max(markers, key=lambda line: line.y0) if markers else None


_POPUP_SUBMIT_NAMES = ("提交答案", "提交试卷", "确认提交", "保存并提交", "提交", "交卷")


def _popup_question_marker(
    lines: list[OcrLine], width: int, before_y: int | None = None
) -> OcrLine | None:
    markers = [line for line in lines if compact_text(line.text) in
               {"判断题", "单选题", "多选题", "不定项选择题"} and
               line.x0 < width * .65 and (before_y is None or line.y1 < before_y)]
    return max(markers, key=lambda line: line.y0) if markers else None


def _recover_popup_submit_line(
    image: np.ndarray,
    quiz: QuizView,
    marker: OcrLine,
    reader: Callable[[np.ndarray], list[OcrLine]] | None,
) -> OcrLine | None:
    """只从弹层实际着色的按钮区补读提交文字，不按位置猜按钮。"""
    if not reader or quiz.submit is not None or not quiz.options or image is None:
        return None
    h, w = image.shape[:2]
    if h <= 0 or w <= 0 or image.ndim != 3 or image.shape[2] != 3:
        return None
    option_top = min(option.line.y0 for option in quiz.options)
    if marker.y0 >= option_top:
        return None
    margin = max(24, marker.height * 2)
    rx0 = max(0, min(marker.x0, min(option.line.x0 for option in quiz.options)) - margin)
    rx1 = min(w, int(w * .78))
    ry0 = max(0, marker.y0 - max(2, marker.height // 3))
    ry1 = min(h, int(h * .97))
    if rx1 - rx0 < max(40, int(w * .05)) or ry1 - ry0 < max(40, int(h * .05)):
        return None
    roi = image[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colored = ((hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 175) &
               (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 100)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(colored, 8)
    if count <= 1:
        return None
    roih, roiw = colored.shape
    wanted = {compact_text(name) for name in _POPUP_SUBMIT_NAMES}
    min_width = max(24, int(w * .012))
    min_height = max(12, int(h * .010))
    min_area = max(160, int(w * h * .00004))
    max_area = max(6000, int(w * h * .03))
    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        x, y, bw, bh, area = (int(value) for value in (x, y, bw, bh, area))
        if x <= 1 or y <= 1 or x + bw >= roiw - 1 or y + bh >= roih - 1:
            continue
        if bw < min_width or bh < min_height or area < min_area or area > max_area:
            continue
        ratio = bw / max(1, bh)
        if not 1.4 <= ratio <= 6.0 or area / max(1, bw * bh) < .45:
            continue
        candidates.append((area, x, y, bw, bh))
    recovered = []
    for _, x, y, bw, bh in sorted(candidates, reverse=True)[:6]:
        pad = max(2, min(6, min(bw, bh) // 8))
        cx0, cy0 = max(0, x - pad), max(0, y - pad)
        cx1, cy1 = min(roiw, x + bw + pad), min(roih, y + bh + pad)
        crop = roi[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            continue
        try:
            focused = reader(crop)
        except Exception:
            continue
        matches = []
        for line in focused or []:
            if not isinstance(line, OcrLine) or compact_text(line.text) not in wanted:
                continue
            if not (0 < line.x0 < line.x1 < crop.shape[1] - 1 and
                    0 < line.y0 < line.y1 < crop.shape[0] - 1):
                continue
            lx0, ly0 = line.x0 + cx0, line.y0 + cy0
            lx1, ly1 = line.x1 + cx0, line.y1 + cy0
            if lx0 < x - 1 or ly0 < y - 1 or lx1 > x + bw + 1 or ly1 > y + bh + 1:
                continue
            matches.append((line, lx0, ly0, lx1, ly1))
        if len(matches) == 1:
            line, lx0, ly0, lx1, ly1 = matches[0]
            recovered.append(OcrLine(line.text, line.score,
                rx0 + lx0, ry0 + ly0, rx0 + lx1, ry0 + ly1))
    return recovered[0] if len(recovered) == 1 else None


def _popup_terminal_failure(text: str) -> bool:
    # OCR may transcribe the icon immediately before the complete failure phrase as α.
    return compact_text(text).removeprefix('α') == '真遗憾再接再厉'


def _popup_terminal_success(text: str) -> bool:
    text = re.sub(r'[\s,，!！。:：]', '', normalize_text(text))
    return re.fullmatch(r'恭喜你答对了你的答题水准超过了(?:100|[1-9]?\d)%的同学',
                        text) is not None


def _popup_terminal_success_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """固定成功短语被 OCR 水平拆成相邻片段时，按同基线补接。"""
    result = [line for line in lines if _popup_terminal_success(line.text)]
    ordered = sorted(lines, key=lambda line: (line.x0, line.y0))
    used: set[int] = set()
    for index, first in enumerate(ordered):
        if index in used:
            continue
        chain = [(index, first)]
        while len(chain) < 4:
            previous = chain[-1][1]
            next_item = None
            for candidate_index in range(index + 1, len(ordered)):
                if any(candidate_index == item[0] for item in chain):
                    continue
                candidate = ordered[candidate_index]
                if candidate.x0 <= previous.x0:
                    continue
                height = min(previous.height, candidate.height)
                if (abs(candidate.cy - previous.cy) > max(4, height * .35)
                        or min(candidate.y1, previous.y1) - max(candidate.y0, previous.y0)
                        < height * .5):
                    continue
                tolerance = max(12, height * .8)
                gap = candidate.x0 - previous.x1
                if not -max(2, tolerance * .25) <= gap <= tolerance:
                    continue
                if next_item is None or candidate.x0 < next_item[1].x0:
                    next_item = (candidate_index, candidate)
            if next_item is None:
                break
            chain.append(next_item)
            combined_text = "".join(item[1].text for item in chain)
            if len(chain) >= 2 and _popup_terminal_success(combined_text):
                result.append(OcrLine(
                    combined_text,
                    min(item[1].score for item in chain),
                    chain[0][1].x0,
                    min(item[1].y0 for item in chain),
                    chain[-1][1].x1,
                    max(item[1].y1 for item in chain),
                ))
                used.update(item[0] for item in chain)
                break
    return result


def _popup_terminal_failure_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """固定短语同基线补接；允许检测框边缘小幅重叠，不借用远处正文。"""
    result = [line for line in lines if _popup_terminal_failure(line.text)]
    for first in lines:
        prefix = compact_text(first.text)
        if prefix not in {'真遗憾', '真遗憾再'}:
            continue
        following = [line for line in lines if compact_text(line.text) == '再接再厉'
            and first.x0 < line.x0 and first.x1 < line.x1
            and ((prefix == '真遗憾' and -min(first.height, line.height)*.75
                    <= line.x0-first.x1 <= max(8, min(first.height, line.height)))
                or (prefix == '真遗憾再' and first.x0 < line.x0 < first.x1 < line.x1
                    and 0 < first.x1-line.x0 <= min(first.height, line.height)*.75))
            and abs(line.y1-first.y1) <= max(3, min(first.height, line.height)*.25)]
        if len(following) == 1:
            second = following[0]
            # 原框真实重叠并重复识别同一个“再”；仅这对固定短语去重一次。
            prefix_text = first.text.rsplit('再', 1)[0] if prefix == '真遗憾再' else first.text
            result.append(OcrLine(prefix_text+second.text, min(first.score, second.score),
                first.x0, min(first.y0, second.y0), second.x1, max(first.y1, second.y1)))
    return result


def find_popup_result_button(lines: list[OcrLine], width: int, height: int) -> OcrLine | None:
    """结果短按钮须邻近正文中的明确判对/错，不从讲义参考答案推断弹层。"""
    # 播放器结果栏贴近窗口底部；实测 2560×1528 截图的反馈行下沿到 97.8% 高度。
    bottom = height * .99

    def in_body(line):
        return 0 <= line.x0 < line.x1 <= width*.72 and height*.08 <= line.y0 < line.y1 <= bottom

    def edge_continue(line):
        return (compact_text(line.text) == '继续学习' and 0 <= line.x0 < width*.72 < line.x1 <= width*.76
                and height*.08 <= line.y0 < line.y1 <= bottom)

    if any(in_body(line) and compact_text(line.text) in
            {'提交答案', '提交试卷', '确认提交', '保存并提交', '提交', '交卷'} for line in lines):
        return None
    markers = [line for line in lines if in_body(line) and compact_text(line.text) in
        {'单选题', '多选题', '判断题', '不定项选择题'}]
    feedback = [line for line in lines+_popup_terminal_failure_lines(lines)+_popup_terminal_success_lines(lines)
        if in_body(line) and len(compact_text(line.text)) <= 32
        and (re.fullmatch(r'(?:恭喜[你您]?[,，!！]?)?(?:回答正确|答案正确|答对了|回答错误|答案错误|答错了|不正确)[!！。.,，:：√✓×]*',
                         compact_text(line.text))
            or ((_popup_terminal_failure(line.text) or _popup_terminal_success(line.text))
                and any(marker.y1 < line.y0 for marker in markers)))]
    answer_labels = [line for line in lines if in_body(line) and compact_text(line.text).startswith('正确答案')]
    buttons = [line for line in lines if (in_body(line) or edge_continue(line)) and compact_text(line.text) in
        {'下一题', '继续答题', '继续', '继续学习', '关闭', '完成', '确定'}]
    matched = []
    for button in buttons:
        paired = []
        for result in feedback:
            if edge_continue(button) and not (
                (_popup_terminal_failure(result.text) or _popup_terminal_success(result.text))
                and abs(result.cy-button.cy) <= max(result.height, button.height)*.6
                and result.x1 < button.x0
                and any(label.x1 < result.x0 and 0 <= result.cy-label.cy <= height*.1 for label in answer_labels)
            ):
                continue
            gap = max(result.x0-button.x1, button.x0-result.x1, 0)
            if (result.cy-max(result.height, button.height)*.6 <= button.cy
                    and button.cy-result.cy <= height*.28 and gap <= width*.18):
                paired.append(result)
        if (paired and not (any(_popup_terminal_success(result.text) for result in paired)
                and any(_popup_terminal_failure(result.text) or re.fullmatch(
                    r'(?:回答错误|答案错误|答错了|不正确)[√✓×]*', compact_text(result.text))
                    for result in paired))):
            matched.append(button)
    return matched[0] if len(matched) == 1 else None


def detect_quiz(lines: list[OcrLine], width: int, height: int) -> QuizView:
    compact_all = "\n".join(compact_text(l.text) for l in lines)
    has_marker = any(
        k in compact_all
        for k in ("单选题", "多选题", "判断题", "填空题", "简答题", "不定项", "开始答题", "答题卡")
    ) or bool(QUESTION_NO_RE.search(compact_all))
    submit = find_button(
        lines,
        ["提交答案", "提交试卷", "确认提交", "保存并提交", "提交", "交卷"],
        exact=True,
    )
    feedback_lines = [
        l
        for l in lines
        if _popup_terminal_failure(l.text) or any(
            k in compact_text(l.text)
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
    feedback = " ".join(l.text for l in feedback_lines[:6])
    terminal_failures = _popup_terminal_failure_lines(lines)
    terminal_successes = _popup_terminal_success_lines(lines)
    for line in terminal_failures + terminal_successes:
        if line not in feedback_lines:
            feedback_lines.append(line)
    feedback = " ".join(l.text for l in feedback_lines[:6])

    # 结果弹窗：提交后出现对错提示和“下一题/关闭”
    if feedback_lines and not submit:
        nb = find_popup_result_button(lines, width, height)
        if nb:
            terminal_context = [line for line in lines if compact_text(line.text) in
                {'单选题', '多选题', '判断题', '不定项选择题'}
                or compact_text(line.text).startswith('正确答案')]
            terminal_wrong = find_popup_result_button(terminal_context+terminal_failures+[nb], width, height) is nb
            terminal_correct = find_popup_result_button(terminal_context+terminal_successes+[nb], width, height) is nb
            return QuizView(
                detected=True,
                kind="结果",
                question="",
                feedback=feedback,
                next_button=nb,
                is_result=True,
                signature=hashlib.md5(feedback.encode("utf-8", "ignore")).hexdigest()[:12],
                result_verdict='wrong' if terminal_wrong else 'correct' if terminal_correct else '',
            )

    marker = _popup_marker(lines, width, submit)
    body_lines = lines
    option_lines = lines
    if marker and submit:
        # 选项只属于题型标题下方的弹层，不能借用右侧勾号或底部“回答错误”。
        body_lines = [line for line in lines if marker.y0 <= line.y0 < submit.y0 - 5
                      and marker.x0 - 60 <= line.x0 < width * .72]
        option_lines = [line for line in body_lines if line.y0 >= marker.y1 and
                        line.x0 < marker.x0 + max(300, width * .22)]
    kind_hint = _quiz_kind(marker.text if marker else compact_all)
    options, multiple_sets = _extract_options(option_lines, kind_hint)
    if len(options) < 2:
        # 没有选项但存在明确题面 + 提交按钮，也可进入作答流程（填空题由人工处理）
        if submit and has_marker:
            question = _extract_question(body_lines, None, width, height)
            return QuizView(
                detected=True,
                kind=kind_hint,
                question=question,
                submit=submit,
                options=options,
                multiple_sets=False,
                signature=_quiz_signature(question, []),
            )
        return QuizView()

    if not (submit or has_marker):
        return QuizView()
    # 只有选项、没有提交/题型标记的，多半是视频字幕，不做处理
    if not submit and not has_marker:
        return QuizView()

    kind = kind_hint if marker else _quiz_kind(compact_all + " " + " ".join(o.text for o in options))
    question = _extract_question(body_lines, options, width, height)
    if not question and not has_marker:
        return QuizView()
    return QuizView(
        detected=True,
        kind=kind,
        question=question,
        options=options,
        submit=submit,
        multiple_sets=multiple_sets,
        signature=_quiz_signature(question, options),
    )


def _is_noise_line(text: str) -> bool:
    c = compact_text(text)
    if not c:
        return True
    if c in {compact_text(x) for x in UI_NOISE}:
        return True
    if parse_section_line(text):
        return True
    if TIME_RE.search(text):
        return True
    return False


def _extract_question(
    lines: list[OcrLine], options: list[QuizOption] | None, width: int, height: int
) -> str:
    if options:
        first_y = min(o.line.y0 for o in options)
        max_x = max(o.line.x1 for o in options)
        min_x = min(o.line.x0 for o in options)
        score_bottom = max(o.line.y1 for o in options)
    else:
        first_y = height
        max_x = width * 0.75
        min_x = width * 0.10
        score_bottom = height

    # 题面一般位于第一个选项上方；限制在合理区域，避免把视频字幕、侧栏带进来
    top = max(0, first_y - 520)
    left = max(0, min_x - 280)
    right = min(width, max_x + 300)
    region = []
    option_ids = {id(o.line) for o in options or []}
    for line in lines:
        if id(line) in option_ids:
            continue
        if not (top <= line.y0 <= first_y - 2):
            continue
        if not (left <= line.x0 <= right):
            continue
        if _is_noise_line(line.text):
            continue
        if line.x0 > width * 0.62:
            continue
        region.append(line)
    region.sort(key=lambda l: (l.y0, l.x0))
    if not region:
        # 有些弹窗题面与选项同一行，退化为取选项附近文本
        for line in lines:
            if id(line) in option_ids:
                continue
            if abs(line.cy - first_y) < 90 and min_x - 200 < line.x0 < max_x + 200:
                if not _is_noise_line(line.text):
                    region.append(line)
        region.sort(key=lambda l: (l.y0, l.x0))
    # 单题弹窗的题面通常以“判断题/单选题/多选题”开头；以此为界，
    # 排除上方页面标题、视频标签、完成条件等无关文字。
    marker_top = None
    for line in region:
        c = compact_text(line.text)
        if any(k in c for k in ("判断题", "单选题", "多选题", "填空题", "简答题")) and len(c) <= 8:
            marker_top = line.y0 if marker_top is None else min(marker_top, line.y0)
    if marker_top is not None:
        region = [l for l in region if l.y0 >= marker_top - 2]
    region = [
        l
        for l in region
        if "观看时长" not in l.text
        and "完成条件" not in l.text
        and compact_text(l.text) not in {"1视频", "2章节测验", "章节测验"}
    ]
    text = "\n".join(l.text for l in region[-30:]).strip()
    return text[:3500]


def _quiz_signature(question: str, options: list[QuizOption]) -> str:
    payload = question + "|" + "|".join(f"{o.letter}:{o.text}" for o in options)
    return hashlib.md5(payload.encode("utf-8", "ignore")).hexdigest()[:12]


def _read_missing_dark_popup_options(
    image: np.ndarray,
    quiz: QuizView,
    marker: OcrLine,
    bounds: tuple[int, int, int, int],
    reader: Callable[[np.ndarray], list[OcrLine]],
) -> list[OcrLine]:
    options = sorted(quiz.options, key=lambda option: option.letter)
    letters = {option.letter for option in options}
    missing = {chr(code) for code in range(ord("A"), ord(options[-1].letter))} - letters
    if not missing:
        return []

    x0, y0, x1, y1 = bounds
    margin = max(20, marker.height + 1)
    x1 = min(int(image.shape[1] * .72), max(x1, max(o.line.x1 for o in options) + margin))
    if x1 <= x0:
        return []
    crop = image[y0:y1, x0:x1]
    lightest = crop.min(axis=2)
    white = lightest >= 155
    if np.median(lightest) >= 115:
        return []

    for option in options:
        line = option.line
        ink = white[max(0, line.y0-y0):line.y1-y0, max(0, line.x0-x0):line.x1-x0]
        if not ink.size or float(ink.mean()) < .03:
            return []

    pitches = [(right.line.cy - left.line.cy) / (ord(right.letter) - ord(left.letter))
               for left, right in zip(options, options[1:])]
    if min(pitches) <= marker.height:
        return []
    pitch = float(np.median(pitches))
    column = float(np.median([option.line.x0 for option in options]))
    first = options[0]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    isolated = np.where(white, 255-gray, 255).astype(np.uint8)
    focused = reader(cv2.cvtColor(isolated, cv2.COLOR_GRAY2BGR))
    candidates: dict[str, list[OcrLine]] = {}
    for line in focused:
        value = normalize_text(line.text)
        match = OPTION_RE.match(value) or OPTION_SPACE_RE.match(value)
        if not match or match.group(1) not in missing:
            continue
        if not (1 < line.x0 < line.x1 < x1-x0-1 and 1 < line.y0 < line.y1 < y1-y0-1):
            continue
        letter = match.group(1)
        row = first.line.cy + pitch * (ord(letter) - ord(first.letter))
        if abs(line.x0 + x0 - column) > margin or abs(line.cy + y0 - row) > pitch * .4:
            continue
        candidates.setdefault(letter, []).append(
            OcrLine(line.text, line.score, line.x0+x0, line.y0+y0, line.x1+x0, line.y1+y0)
        )
    return [matches[0] for matches in candidates.values() if len(matches) == 1]


def analyze_page(
    image: np.ndarray,
    lines: list[OcrLine],
    previous_section: str | None = None,
    line_reader: Callable[[np.ndarray], str] | None = None,
    preferred_time: OcrLine | None = None,
    popup_reader: Callable[[np.ndarray], list[OcrLine]] | None = None,
) -> PageView:
    h, w = image.shape[:2]
    view = PageView(width=w, height=h, lines=lines)
    view.times = [reading for reading in find_time_readings(lines) if reading.line.x0 < w * 0.72]
    view.videos = find_video_tasks(image, lines, view.times)
    view.active_video = select_video(view.videos, preferred_time)
    if view.active_video:
        view.time = view.active_video.time
        view.task_line = view.active_video.label
        view.task_completed = view.active_video.completed
    view.sections = find_sections(lines, w, h)
    if view.sections:
        mark_completed_sections(image, view.sections)
    view.page_title_line, title_score, title_idx = find_page_title(lines, w, view.sections)
    if view.page_title_line:
        view.page_title = view.page_title_line.text
    view.current_idx, view.current_evidence = find_current_section(
        image, view.sections, view.page_title_line, title_idx, title_score, previous_section
    )
    view.exam = detect_exam_page(
        image, lines, w, h, has_time=view.time is not None, line_reader=line_reader
    )
    if not view.exam.detected:
        view.quiz = detect_quiz(lines, w, h)
        marker = _popup_marker(lines, w, view.quiz.submit)
        if (popup_reader and view.quiz.detected and view.quiz.options
                and view.quiz.submit is None):
            header = marker or _popup_question_marker(
                lines, w, min(option.line.y0 for option in view.quiz.options))
            if header is not None:
                recovered_submit = _recover_popup_submit_line(
                    image, view.quiz, header, popup_reader)
                if recovered_submit is not None:
                    lines = lines + [recovered_submit]
                    view.quiz = detect_quiz(lines, w, h)
                    view.lines = lines
                    marker = _popup_marker(lines, w, view.quiz.submit)
        suspect_judgment = view.quiz.kind == "判断题" and any(
            compact_text(option.text) not in _JUDGMENT_CANONICAL or
            (view.quiz.submit and option.line.height > view.quiz.submit.height * 1.8)
            for option in view.quiz.options)
        letters = {option.letter for option in view.quiz.options}
        choice_gap = (view.quiz.kind != "判断题" and len(letters) >= 2 and
                      letters != {chr(65+i) for i in range(len(letters))})
        if (popup_reader and marker and view.quiz.submit and
                (len(view.quiz.options) < 2 or choice_gap or suspect_judgment or (view.quiz.kind == "判断题" and
                 {option.letter for option in view.quiz.options} != {"A", "B"}))):
            # 全屏 OCR 可能把 A 与讲义背景合并；窄列重扫保留窗口坐标。
            x0 = max(0, marker.x0 - max(18, marker.height))
            x1 = min(w, x0 + max(280, marker.height * 11))
            y0, y1 = marker.y1, view.quiz.submit.y0 - 5
            if y1 > y0 and x1 > x0:
                focused = popup_reader(image[y0:y1, x0:x1])
                if choice_gap:
                    # 补缺项须在局部实际读到完整的字母+正文。窄列边缘的
                    # 截断文本和单独字母不能借用相邻项，也不覆盖原有全文。
                    focused = [line for line in focused
                        if 1 < line.x0 < line.x1 < x1-x0-1 and 1 < line.y0 < line.y1 < y1-y0-1
                        and (match := (OPTION_RE.match(normalize_text(line.text)) or
                                       OPTION_SPACE_RE.match(normalize_text(line.text))))
                        and match.group(1).upper() not in letters]
                marker_kind = _quiz_kind(marker.text)

                def usable_focused(line):
                    text = normalize_text(line.text)
                    if (OPTION_RE.match(text) or OPTION_SPACE_RE.match(text)
                            or OPTION_LETTER_RE.match(text)
                            or compact_text(text) in {"正确", "对", "错误", "错"}):
                        return True
                    return (marker_kind == "判断题"
                            and _judgment_option_match(text) is not None)

                rebased = [OcrLine(line.text, line.score, line.x0 + x0, line.y0 + y0,
                                  line.x1 + x0, line.y1 + y0)
                           for line in focused if usable_focused(line)]
                lines = lines + rebased
                view.quiz = detect_quiz(lines, w, h)
                if choice_gap and len(view.quiz.options) >= 2:
                    recovered = _read_missing_dark_popup_options(
                        image, view.quiz, marker, (x0, y0, x1, y1), popup_reader
                    )
                    if recovered:
                        lines += recovered
                        view.quiz = detect_quiz(lines, w, h)
                view.lines = lines
    view.next_button = find_next_button(lines)
    view.resume_button = find_resume_button(lines)
    view.start_button = find_start_button(lines)
    view.quiz_entry = find_quiz_entry(lines)
    view.completion_line = find_completion_line(lines)
    return view


def section_for_key(sections: list[SectionRow], key: str | None) -> int | None:
    if not key:
        return None
    for i, row in enumerate(sections):
        if row.key == key:
            return i
    return None


def quiz_answer_letters(text: str) -> list[str]:
    letters = re.findall(r"(?<![A-Z])[A-H](?![A-Z])", text.upper())
    result: list[str] = []
    for letter in letters:
        if letter not in result:
            result.append(letter)
    return result


def annotate_frame(
    image: np.ndarray,
    view: PageView | None,
    status: str = "",
    current_key: str | None = None,
) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    overlay = canvas.copy()

    if view:
        for index, video in enumerate(view.videos, 1):
            x0, y0, x1, y1 = video.bounds
            color = (60, 220, 120) if video is view.active_video else (220, 160, 60)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            cv2.putText(canvas, f"VIDEO {index}", (x0 + 5, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if view.time:
            x0, y0, x1, y1 = view.time.line.expanded(8)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (60, 220, 120), 3)
            cv2.putText(
                canvas,
                f"{view.time.current_text()}/{view.time.duration_text()}",
                (max(5, x0), max(24, y0 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (60, 220, 120),
                2,
                cv2.LINE_AA,
            )
        for idx, row in enumerate(view.sections):
            is_current = idx == view.current_idx or (
                current_key is not None and row.key == current_key
            )
            if is_current:
                color = (40, 170, 255)
            elif row.completed:
                color = (60, 190, 90)
            else:
                color = (140, 140, 90)
            thickness = 3 if is_current else 1
            x0, y0, x1, y1 = row.line.expanded(6)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness)
            if is_current:
                cv2.putText(
                    canvas,
                    row.number,
                    (max(5, x0 - 90), y0 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )
        quiz = view.quiz
        if quiz.detected:
            for opt in quiz.options:
                x0, y0, x1, y1 = opt.line.expanded(6)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (235, 90, 210), 3)
                cv2.putText(
                    canvas,
                    opt.letter,
                    (max(5, x0 - 35), opt.line.cy + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (235, 90, 210),
                    2,
                    cv2.LINE_AA,
                )
            if quiz.submit:
                x0, y0, x1, y1 = quiz.submit.expanded(8)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 70, 245), 3)
        if view.exam.detected:
            for q in view.exam.questions:
                x0, y0, x1, y1 = q.start.expanded(4)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (190, 90, 250), 2)
                for opt in q.options:
                    ox0, oy0, ox1, oy1 = opt.line.expanded(4)
                    color = (40, 190, 255) if opt.selected else (200, 100, 220)
                    cv2.rectangle(canvas, (ox0, oy0), (ox1, oy1), color, 2)
            if view.exam.submit:
                x0, y0, x1, y1 = view.exam.submit.expanded(8)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 70, 245), 3)
            if view.exam.quiz_tab:
                x0, y0, x1, y1 = view.exam.quiz_tab.expanded(6)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 210, 255), 2)
        if view.next_button:
            x0, y0, x1, y1 = view.next_button.expanded(8)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 210, 255), 3)

    if status:
        band = canvas[0:52, 0:w].copy()
        cv2.rectangle(band, (0, 0), (w, 52), (18, 22, 30), -1)
        cv2.addWeighted(band, 0.82, canvas[0:52, 0:w], 0.18, 0, canvas[0:52, 0:w])
        cv2.putText(
            canvas,
            status[:150],
            (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.86,
            (235, 242, 250),
            2,
            cv2.LINE_AA,
        )
    return canvas


def preview_jpeg(image: np.ndarray, max_width: int = 900, quality: int = 82) -> bytes:
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / w
        image = cv2.resize(image, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def ocr_debug_text(view: PageView) -> str:
    rows = [
        f"window={view.width}x{view.height}",
        f"time={view.time.raw if view.time else '-'}",
        f"visible_videos={len(view.videos)} times={len(view.times)}",
        f"title={view.page_title!r}",
        f"current_idx={view.current_idx} evidence={view.current_evidence}",
        f"completion={'yes' if view.completion_line else 'no'}",
        f"task_point={'completed' if view.task_completed else 'pending' if view.task_completed is False else 'unknown'}",
        f"quiz={view.quiz.detected} kind={view.quiz.kind} options={len(view.quiz.options)}",
        f"exam={view.exam.detected} questions={len(view.exam.questions)} confirm={view.exam.confirm} result={view.exam.result} passed={view.exam.passed} evidence={view.exam.result_evidence} total={view.exam.total} review={view.exam.review} retry_required={view.exam.retry_required} retry_dialog={view.exam.retry_dialog}",
        "exam_feedback=" + repr([(f.question.number, f.question.kind, f.answer, f.verdict, f.evidence) for f in view.exam.feedback]),
        f"quiz_tab={view.exam.quiz_tab.text if view.exam.quiz_tab else '-'}",
        f"next_button={view.next_button.text if view.next_button else '-'}",
    ]
    for index, video in enumerate(view.videos, 1):
        rows.append(f"video[{index}] bounds={video.bounds} completed={video.completed} time={video.time.raw if video.time else '-'} active={video is view.active_video}")
    rows.append("sections:")
    for i, row in enumerate(view.sections):
        if row.completed:
            status = "✓"
        elif row.pending_tasks is not None:
            status = str(row.pending_tasks)
        else:
            status = " "
        marks = ("*" if i == view.current_idx else " ") + status
        rows.append(f"  {i:02d} {marks} {row.number} {row.title}")
    if view.quiz.detected:
        rows.append("question:")
        rows.append(view.quiz.question)
        for opt in view.quiz.options:
            rows.append(f"  {opt.letter}. {opt.text}")
        rows.append(f"submit={view.quiz.submit.text if view.quiz.submit else '-'}")
    if view.exam.detected:
        rows.append("exam:")
        for q in view.exam.questions:
            rows.append(f"  {q.number} [{q.kind}] complete={q.complete} {q.text}")
            for opt in q.options:
                rows.append(f"    {opt.letter}. {opt.text} selected={opt.selected}")
        rows.append(f"  exam_submit={view.exam.submit.text if view.exam.submit else '-'}")
    return "\n".join(rows)
