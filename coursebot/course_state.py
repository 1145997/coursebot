"""整页课程状态与决策；不访问桌面，不根据橙色数字推断任务类型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class CourseVideo:
    key: str
    order: int
    completed: bool | None
    current: float | None = None
    duration: float | None = None
    paused: bool | None = None
    play_token: str = ""
    error_text: str = ""
    task_required: bool | None = None
    playback_finished: bool = False
    player_token: str = ""
    player_bounds: tuple[float, float, float, float] | None = None
    player_offscreen: bool | None = None

    @property
    def finished(self) -> bool:
        """无任务标记的视频用播放器自然结束核验，不伪造任务点已完成。"""
        return self.completed is True or (self.completed is None and self.task_required is False and self.playback_finished)


@dataclass(frozen=True)
class DocumentPage:
    number: int
    bounds: tuple[float, float, float, float]
    has_image: bool = True


@dataclass(frozen=True)
class CourseDocument:
    key: str
    order: int
    viewport_token: str = ''
    viewport_bounds: tuple[float, float, float, float] | None = None
    viewport_offscreen: bool | None = None
    pages: tuple[DocumentPage, ...] = ()
    completed: bool | None = None
    problem: str = ''


@dataclass(frozen=True)
class PendingChapter:
    key: str
    title: str
    token: str


@dataclass(frozen=True)
class VideoTab:
    """正文标签栏里的一个视频卡片入口；不根据标签名推断其任务是否完成。"""
    key: str
    label: str
    token: str
    ordinal: int = 0
    selected: bool | None = None
    offscreen: bool | None = None
    enabled: bool | None = None


@dataclass
class CourseSnapshot:
    page_key: str
    videos: list[CourseVideo] = field(default_factory=list)
    pending: list[PendingChapter] = field(default_factory=list)
    complete: bool = True
    problem: str = ""
    video_tab_token: str = ""
    quiz_tab_token: str = ""
    popup_quiz: bool = False
    video_tab_selected: bool | None = None
    video_tabs: list[VideoTab] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    page_kind: str = "unknown"
    next_token: str = ""
    next_label: str = ""
    next_bounds: tuple[float, float, float, float] | None = None
    next_offscreen: bool | None = None
    next_enabled: bool | None = None
    body_token: str = ""
    quiz_completed: bool | None = None
    quiz_submit_token: str = ""
    quiz_submit_bounds: tuple[float, float, float, float] | None = None
    quiz_submit_offscreen: bool | None = None
    quiz_submit_enabled: bool | None = None
    quiz_question_controls: list[dict] = field(default_factory=list)
    documents: list[CourseDocument] = field(default_factory=list)
    content_tab_token: str = ""
    content_tab_selected: bool | None = None
    content_tab_label: str = ""

    def navigation_block(self, quiz_done: bool = False) -> str:
        """只检查能否离开当前节；看到页尾按钮不等于任务已完成。"""
        if not self.complete or not self.page_key:
            return self.problem or "整页清单不完整"
        if self.popup_quiz:
            return "当前视频弹题尚未完成"
        if any(not video.finished for video in self.videos):
            return "本节仍有未完成或状态未知的视频"
        for document in self.documents:
            if document.completed is True:
                continue
            if document.problem:
                return document.problem
            if document.completed is not True:
                return "本节仍有未完成或状态未知的文档任务"
        chapter = self.page_key.split(":")[-1].split("@")[0]
        if any(row.key == f"cur{chapter}" for row in self.pending):
            return "本节目录仍有待办，等待完成状态回写"
        if (self.quiz_tab_token or self.page_kind == "quiz") and not (quiz_done or self.quiz_completed is True):
            return "本节测验尚未核验完成"
        if (not self.videos and not quiz_done and self.page_kind not in {"intro", "empty"}
                and not (self.page_kind == 'document' and self.documents)):
            return "尚未确认本节任务完成"
        return ""

    def inventory_text(self) -> str:
        done = [str(v.order) for v in self.videos if v.completed is True]
        pending = [str(v.order) for v in self.videos if v.completed is False]
        unknown = [str(v.order) for v in self.videos if v.completed is None and v.task_required is not False]
        unmarked = [str(v.order) for v in self.videos if v.task_required is False]
        return (f"整页视频 {len(self.videos)} 个；已完成：{','.join(done) or '无'}；"
                f"未完成：{','.join(pending) or '无'}；无任务标记：{','.join(unmarked) or '无'}；状态未知：{','.join(unknown) or '无'}")


class Action(Enum):
    WAIT = "wait"
    PLAY = "play"
    OPEN_VIDEO_TAB = "open_video_tab"
    OPEN_QUIZ_TAB = "open_quiz_tab"
    PAGE_DONE = "page_done"
    LEGACY_PAGE = "legacy_page"
    STOP = "stop"
    LOAD_ERROR = "load_error"
    PAUSE_COMPLETED = "pause_completed"


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    token: str = ""
    video_key: str = ""


@dataclass
class Progress:
    current: float | None = None
    advanced_at: float = 0.0
    observed_at: float = 0.0
    clicked_at: float | None = None
    attempts: int = 0


class CourseController:
    """每次重新观察后只产生一个动作；所有播放点击共用这一入口。"""

    def __init__(self):
        self.page_key = ""
        self.progress: dict[str, Progress] = {}
        self.page_seen_at = 0.0
        self.tab_clicked_at: float | None = None
        self.tab_attempts = 0
        self.pause_requests: dict[str, float] = {}
        self.unknown_since: dict[str, float] = {}

    def decide(self, snapshot: CourseSnapshot, now: float, auto_resume: bool = True) -> Decision:
        if not snapshot.complete or not snapshot.page_key:
            return Decision(Action.STOP, snapshot.problem or "整页清单不完整，不能确定视频总数")
        if snapshot.page_key != self.page_key:
            self.page_key = snapshot.page_key
            self.progress.clear()
            self.page_seen_at = now
            self.tab_clicked_at = None
            self.tab_attempts = 0
            self.pause_requests.clear()
            self.unknown_since.clear()
        if snapshot.documents and (not snapshot.videos or all(video.finished for video in snapshot.videos)):
            return Decision(Action.LEGACY_PAGE, "处理当前文档阅读内容，完成仍须平台任务状态核验")
        if not snapshot.videos:
            if snapshot.page_kind in {"quiz", "empty", "document"}:
                return Decision(Action.LEGACY_PAGE, "处理当前测验或空内容页")
            if snapshot.video_tab_token:
                if snapshot.video_tab_selected:
                    if now - self.page_seen_at > 30:
                        return Decision(Action.STOP, "视频标签已选中，但未能读取播放器")
                    return Decision(Action.WAIT, "视频标签已选中，等待播放器加载")
                if self.tab_clicked_at is not None and now - self.tab_clicked_at < 10:
                    return Decision(Action.WAIT, "等待视频标签切换生效")
                if self.tab_attempts >= 2:
                    return Decision(Action.STOP, "两次操作后视频标签仍未加载，停止重复点击")
                return Decision(Action.OPEN_VIDEO_TAB, "进入视频标签后重新盘点", snapshot.video_tab_token)
            if snapshot.page_kind in {"quiz", "intro", "empty", "other"}:
                return Decision(Action.LEGACY_PAGE, "已确认非视频内容，交给测验/导读流程")
            if snapshot.quiz_tab_token and not snapshot.popup_quiz:
                # 案件文字页可有测验标签而无播放器；先核验本节测验，不能猜测正文已完成。
                if self.tab_clicked_at is not None and now - self.tab_clicked_at < 10:
                    return Decision(Action.WAIT, "等待本节测验标签加载")
                if self.tab_attempts >= 2:
                    return Decision(Action.STOP, "两次操作后测验标签仍未加载，停止重复点击")
                return Decision(Action.OPEN_QUIZ_TAB, "正文无播放器，先进入本节测验标签核验", snapshot.quiz_tab_token)
            if now - self.page_seen_at > 20:
                return Decision(Action.STOP, "页面正文未完整加载，未确认任务类型，停止输入")
            return Decision(Action.WAIT, "等待章节正文和播放器加载完整")
        ambiguous = [v for v in snapshot.videos if v.completed is None and v.task_required is not False]
        for key in list(self.unknown_since):
            if not any(v.key == key for v in ambiguous):
                self.unknown_since.pop(key)
        if ambiguous:
            first = ambiguous[0]
            since = self.unknown_since.setdefault(first.key, now)
            if now-since < 15:
                return Decision(Action.WAIT, f"等待第 {first.order} 个视频的任务点状态复核")
            return Decision(Action.STOP, "任务标记持续缺失或不明确，复核后仍无法关联，未启动或跳过视频")
        pending = [video for video in snapshot.videos if not video.finished]
        if not pending:
            # 任务点完成后不再把播放钮当成“继续”，禁止重播。
            return Decision(Action.PAGE_DONE, "整页视频已核验完成（任务点或无标记视频自然结束）")
        completed_playing = next((v for v in snapshot.videos if v.finished and v.paused is False), None)
        if completed_playing:
            if completed_playing.key in self.pause_requests:
                if now - self.pause_requests[completed_playing.key] > 5:
                    return Decision(Action.STOP, "已完成视频的暂停操作未生效，停止重复切换")
                return Decision(Action.WAIT, "等待已完成的视频暂停")
            if not completed_playing.play_token:
                return Decision(Action.STOP, "已完成的视频仍在播放，但没有确认到暂停控件")
            return Decision(Action.PAUSE_COMPLETED, "暂停仍在播放的已完成项，再处理未完成项",
                            completed_playing.play_token, completed_playing.key)
        # 用户已经启动了后面某段时，先监控它，不再启动另一段造成并行播放。
        video = next((v for v in pending if v.paused is False), pending[0])
        p = self.progress.setdefault(video.key, Progress(advanced_at=now, observed_at=now))
        advanced = (video.current is not None and video.current > 0 and
                    (p.current is None or video.current > p.current + 0.2))
        if advanced:
            p.advanced_at = now
            p.current = video.current
            p.attempts = 0
        if p.current is None and video.current is not None:
            p.current = video.current
        p.observed_at = now
        if video.error_text:
            return Decision(Action.LOAD_ERROR, video.error_text, video_key=video.key)
        if video.paused is False or advanced:
            return Decision(Action.WAIT, f"监控第 {video.order} 个未完成视频", video_key=video.key)
        if video.current is not None and video.duration and video.current >= video.duration - 1:
            if now - p.advanced_at > 45:
                return Decision(Action.STOP, "视频已到结尾，但平台任务点仍未完成，停止跳节")
            return Decision(Action.WAIT, "等待平台回写任务点完成状态", video_key=video.key)
        if not auto_resume:
            return Decision(Action.WAIT, "自动恢复播放已关闭", video_key=video.key)
        if not video.play_token or video.paused is not True:
            if now - p.advanced_at > 45:
                return Decision(Action.STOP, "未能确认待播视频的播放按钮或播放状态")
            return Decision(Action.WAIT, "等待播放器控件加载", video_key=video.key)
        # 新视频零进度/未加载可立即开始；中途暂停必须先确认时间停止。
        if video.current and now - p.advanced_at < 8:
            return Decision(Action.WAIT, "复核时间是否继续增长", video_key=video.key)
        if p.clicked_at is not None and now - p.clicked_at < 15:
            return Decision(Action.WAIT, "等待上一次播放操作生效", video_key=video.key)
        if p.attempts >= 2:
            return Decision(Action.STOP, "两次播放操作后仍未确认进度，停止继续点击")
        reason = (f"播放第 {video.order} 个无任务标记视频，按播放器自然结束核验"
                  if video.task_required is False else f"播放第 {video.order} 个未完成视频")
        return Decision(Action.PLAY, reason, video.play_token, video.key)

    def acted(self, decision: Decision, now: float) -> None:
        """只有实际输入成功后才更新点击冷却，试运行不会改变状态。"""
        if decision.action is Action.PLAY:
            p = self.progress[decision.video_key]
            p.clicked_at = now
            p.attempts += 1
        elif decision.action in {Action.OPEN_VIDEO_TAB, Action.OPEN_QUIZ_TAB}:
            self.tab_clicked_at = now
            self.tab_attempts += 1
        elif decision.action is Action.PAUSE_COMPLETED:
            self.pause_requests[decision.video_key] = now
