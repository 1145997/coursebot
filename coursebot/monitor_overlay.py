"""运行状态与排障链路浮窗；由主界面的 Tk 主线程更新。"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import tkinter as tk

from .monitor_chain import STAGE_DEFS, ChainStage, RepairChain
from .progress_overlay import ProgressOverlay


_BG = "#0f172a"
_INK = "#e7eef9"
_MUTED = "#8fa4c2"
_STATUS_COLORS = {
    "pending": "#64748b",
    "active": "#38bdf8",
    "done": "#34d399",
    "failed": "#f87171",
    "skipped": "#fbbf24",
}
_STATUS_ICONS = {
    "pending": "○",
    "active": "●",
    "done": "✓",
    "failed": "✕",
    "skipped": "—",
}


class MonitorOverlay(ProgressOverlay):
    window_title = "CourseBot · 运行与排障"
    header_title = "运行与排障"

    def __init__(self, root: tk.Tk, scale: float, on_open: Callable,
                 on_stop: Callable, on_close: Callable, on_return: Callable):
        super().__init__(root, scale, on_open, on_stop, on_close, on_return)
        self.status.configure(wraplength=self.px(360))
        self.stats.configure(wraplength=self.px(360))
        self.footer.grid_configure(row=6)

        chain = tk.Frame(self.card, bg=_BG)
        chain.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(self.px(10), 0))
        chain.grid_columnconfigure(2, weight=1)
        tk.Label(chain, text="排障链路", bg=_BG, fg=_MUTED,
                 font=("Microsoft YaHei UI", 9, "bold")).grid(
                     row=0, column=0, columnspan=2, sticky="w", pady=(0, self.px(4)))
        self.chain_meta = tk.Label(chain, text="尚无排障记录", bg=_BG, fg=_MUTED,
                                   font=("Microsoft YaHei UI", 8), anchor="e")
        self.chain_meta.grid(row=0, column=2, sticky="e", pady=(0, self.px(4)))
        self._chain_rows: dict[str, tuple[tk.Label, tk.Label, tk.Label]] = {}
        for index, (key, label) in enumerate(STAGE_DEFS, start=1):
            icon = tk.Label(chain, text="○", bg=_BG, fg=_STATUS_COLORS["pending"],
                            font=("Microsoft YaHei UI", 9), width=2, anchor="w")
            icon.grid(row=index, column=0, sticky="w", pady=self.px(2))
            name = tk.Label(chain, text=label, bg=_BG, fg=_MUTED,
                            font=("Microsoft YaHei UI", 8, "bold"), width=6, anchor="w")
            name.grid(row=index, column=1, sticky="w", pady=self.px(2))
            detail = tk.Label(chain, text="—", bg=_BG, fg=_MUTED,
                              font=("Microsoft YaHei UI", 8), anchor="w", justify="left",
                              wraplength=self.px(255))
            detail.grid(row=index, column=2, sticky="ew", pady=self.px(2), padx=(self.px(4), 0))
            self._chain_rows[key] = (icon, name, detail)
        self.window.update_idletasks()

    def update(self, *, text: str, color: str, clock: str, percent: float, stats: str,
               running: bool, stopping: bool, chain: RepairChain | None = None) -> None:
        super().update(text=text, color=color, clock=clock, percent=percent, stats=stats,
                       running=running, stopping=stopping)
        if chain is not None:
            self.update_chain(chain)

    def update_chain(self, chain: RepairChain) -> None:
        self.chain_meta.configure(text=self._meta(chain))
        for key, (icon, name, detail) in self._chain_rows.items():
            stage = chain.stages.get(key, ChainStage())
            status = stage.status if stage.status in _STATUS_ICONS else "pending"
            status_color = _STATUS_COLORS[status]
            icon.configure(text=_STATUS_ICONS[status], fg=status_color)
            name.configure(fg=status_color if status in {"active", "failed"} else
                           _INK if status == "done" else _MUTED)
            detail.configure(text=self._detail(stage), fg=status_color if status != "pending" else _MUTED)

    @staticmethod
    def _meta(chain: RepairChain) -> str:
        if not chain.attempt and not chain.reason and not chain.provider:
            return "尚无排障记录"
        parts = ["最近排障"]
        provider = {"dsh": "DSH", "codex": "Codex"}.get(chain.provider.lower(), chain.provider)
        if provider:
            parts.append(provider)
        if chain.attempt:
            parts.append(chain.attempt[:8])
        return " · ".join(parts)

    @staticmethod
    def _detail(stage: ChainStage) -> str:
        if stage.status == "pending":
            return "—"
        text = stage.detail or "—"
        if not stage.updated_at:
            return text
        moment = datetime.fromtimestamp(stage.updated_at)
        stamp = moment.strftime("%H:%M:%S") if moment.date() == datetime.now().date() else moment.strftime("%m-%d %H:%M")
        return f"{stamp} · {text}"
