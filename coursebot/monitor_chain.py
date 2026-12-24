"""Persistent run-monitor state for the repair chain shown beside the course window."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .repair_resume import WATCHABLE_REPAIR_STATES

STAGE_DEFS = (
    ("failure", "故障捕获"),
    ("delivery", "排障交付"),
    ("result", "修复结果"),
    ("build", "验证打包"),
    ("continue", "自动继续"),
)
STAGE_LABELS = dict(STAGE_DEFS)
_STATUSES = frozenset({"pending", "active", "done", "failed", "skipped"})
_DELIVERY_LABELS = {
    "queued": "已送入 Codex 队列",
    "queued_resume_unconfirmed": "已送入 Codex 队列（恢复未确认）",
    "delivery_unknown": "投递超时，结果未知",
    "delivery_failed": "排障程序启动或投递失败",
    "missing_thread": "未配置 Codex 会话",
    "codex_missing": "未找到 Codex",
    "dsh_missing": "未找到 DSH",
    "dsh_args_invalid": "DSH 参数无效",
    "dsh_credentials_missing": "DSH 缺少模型凭据",
    "dsh_started": "DSH 排障任务已启动",
    "codex_started": "Codex 排障任务已启动",
    "workspace_missing": "未找到 CourseBot 源码目录",
    "duplicate": "检测到重复故障",
}
_OUTCOME_LABELS = {
    "fixed": "已修复",
    "unreproduced": "未能复现",
    "blocked": "排障受阻",
    "smoke_received": "自检已收到",
}


def _when(at: float | None) -> float:
    return time.time() if at is None else float(at)


def _clip(text: object, limit: int = 120) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


@dataclass
class ChainStage:
    status: str = "pending"
    detail: str = ""
    updated_at: float = 0.0


@dataclass
class RepairChain:
    stages: dict[str, ChainStage] = field(
        default_factory=lambda: {key: ChainStage() for key, _ in STAGE_DEFS}
    )
    attempt: str = ""
    provider: str = ""
    signature: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        prepared: dict[str, ChainStage] = {}
        for key, _ in STAGE_DEFS:
            stage = self.stages.get(key)
            if isinstance(stage, ChainStage) and stage.status in _STATUSES:
                prepared[key] = stage
            else:
                prepared[key] = ChainStage()
        self.stages = prepared
        self.attempt = str(self.attempt or "")
        self.provider = str(self.provider or "")
        self.signature = str(self.signature or "")
        self.reason = str(self.reason or "")

    def _set(self, key: str, status: str, detail: str, at: float | None) -> None:
        self.stages[key] = ChainStage(status, _clip(detail), _when(at))

    def _skip_tail(self, after: str, detail: str, at: float | None) -> None:
        keys = [key for key, _ in STAGE_DEFS]
        for key in keys[keys.index(after) + 1:]:
            self._set(key, "skipped", detail, at)

    def capture_failure(self, reason: str, provider: str, at: float | None = None) -> None:
        self.stages = {key: ChainStage() for key, _ in STAGE_DEFS}
        self.attempt = ""
        self.signature = ""
        self.provider = str(provider or "")
        self.reason = _clip(reason, 240)
        self._set("failure", "done", self.reason or "故障已捕获", at)

    def apply_repair(self, *, state: str, provider: str, attempt: str, receipt: str,
                     reason: str, at: float | None = None) -> bool:
        """Apply a worker ``repair`` message to the chain. Return whether state changed."""
        state = str(state or "")
        attempt = str(attempt or "")
        if state == "duplicate" and attempt == self.attempt and self.stages["result"].status == "active":
            return False
        if attempt != self.attempt or not self.reason:
            self.capture_failure(reason, provider, at)
        else:
            if reason and not self.reason:
                self.reason = _clip(reason, 240)
            if provider:
                self.provider = str(provider)
        self.attempt = attempt
        self.signature = Path(receipt).stem if receipt else ""
        if state in WATCHABLE_REPAIR_STATES:
            label = _DELIVERY_LABELS.get(state, "已交付排障任务")
            self._set("delivery", "done", label, at)
            self._set("result", "active", "等待修复结果", at)
            self.stages["build"] = ChainStage()
            self.stages["continue"] = ChainStage()
        elif state == "duplicate":
            self._set("delivery", "skipped", "重复故障，沿用现有排障记录", at)
            self._skip_tail("delivery", "未新建排障任务", at)
        else:
            label = _DELIVERY_LABELS.get(state, f"排障状态：{state or '未知'}")
            self._set("delivery", "failed", label, at)
            self._skip_tail("delivery", "排障未启动", at)
        return True

    def apply_skipped(self, *, reason: str, provider: str, enabled: bool,
                      at: float | None = None) -> None:
        self.capture_failure(reason, provider, at)
        detail = "未命中自动排障规则或转交记录失败" if enabled else "自动排障已关闭"
        self._set("delivery", "skipped", detail, at)
        self._skip_tail("delivery", "未启动排障", at)

    def apply_result(self, outcome: str, at: float | None = None) -> None:
        outcome = str(outcome or "")
        if outcome not in _OUTCOME_LABELS:
            self._set("result", "failed", "等待修复结果超时" if not outcome else f"未知结果：{outcome}", at)
            self._set("build", "skipped", "未自动重新打包", at)
            self._set("continue", "skipped", "未自动继续", at)
            return
        label = _OUTCOME_LABELS[outcome]
        if outcome == "fixed":
            self._set("result", "done", label, at)
            self.stages["build"] = ChainStage()
            self.stages["continue"] = ChainStage()
            return
        self._set("result", "failed" if outcome == "blocked" else "skipped", label, at)
        self._set("build", "skipped", "未自动重新打包", at)
        self._set("continue", "skipped", "未自动继续", at)

    def result_error(self, detail: str, at: float | None = None) -> None:
        self._set("result", "failed", detail or "读取修复结果失败", at)
        self._set("build", "skipped", "未自动重新打包", at)
        self._set("continue", "skipped", "未自动继续", at)

    def skip_auto_continue(self, detail: str, at: float | None = None) -> None:
        if self.stages["build"].status not in {"done", "failed"}:
            self._set("build", "skipped", detail or "未自动重新打包", at)
        self._set("continue", "skipped", detail or "未自动继续", at)

    def start_build(self, at: float | None = None) -> None:
        self._set("build", "active", "运行回归测试并打包新版本", at)
        self.stages["continue"] = ChainStage()

    def build_failed(self, detail: str, at: float | None = None) -> None:
        self._set("build", "failed", detail or "自动重新打包失败", at)
        self._set("continue", "skipped", "未自动继续", at)

    def build_done(self, detail: str = "打包完成", at: float | None = None) -> None:
        self._set("build", "done", detail, at)

    def launching(self, at: float | None = None) -> None:
        self._set("build", "done", "打包完成", at)
        self._set("continue", "active", "新版本已启动，等待自动继续", at)

    def continue_done(self, at: float | None = None) -> None:
        self._set("build", "done", "打包完成", at)
        self._set("continue", "done", "自动继续已启动", at)

    def continue_failed(self, detail: str, at: float | None = None) -> None:
        if self.stages["build"].status == "active":
            self._set("build", "done", "打包完成", at)
        self._set("continue", "failed", detail or "自动继续失败", at)

    def recover_interrupted(self, at: float | None = None) -> bool:
        """Mark work that could not survive an app restart as interrupted."""
        if self.stages["result"].status == "active":
            self._set("result", "failed", "应用重启，等待修复结果已中断", at)
            self._set("build", "skipped", "未自动重新打包", at)
            self._set("continue", "skipped", "未自动继续", at)
            return True
        if self.stages["build"].status == "active":
            self._set("build", "failed", "应用重启，自动打包未完成", at)
            self._set("continue", "skipped", "未自动继续", at)
            return True
        if self.stages["continue"].status == "active":
            self._set("continue", "failed", "应用重启前未完成自动继续", at)
            return True
        return False

    def to_dict(self) -> dict:
        return {
            "schema": 1,
            "attempt": self.attempt,
            "provider": self.provider,
            "signature": self.signature,
            "reason": self.reason,
            "stages": {
                key: {
                    "status": stage.status,
                    "detail": stage.detail,
                    "updated_at": stage.updated_at,
                }
                for key, stage in self.stages.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: object) -> "RepairChain":
        if not isinstance(raw, dict):
            return cls()
        stages: dict[str, ChainStage] = {}
        raw_stages = raw.get("stages")
        if isinstance(raw_stages, dict):
            for key, _ in STAGE_DEFS:
                stage = raw_stages.get(key)
                if not isinstance(stage, dict):
                    continue
                status = stage.get("status")
                updated_at = stage.get("updated_at")
                if (status in _STATUSES and isinstance(updated_at, (int, float))
                        and math.isfinite(float(updated_at))):
                    stages[key] = ChainStage(status, _clip(stage.get("detail")), float(updated_at))
        return cls(
            stages=stages,
            attempt=raw.get("attempt") if isinstance(raw.get("attempt"), str) else "",
            provider=raw.get("provider") if isinstance(raw.get("provider"), str) else "",
            signature=raw.get("signature") if isinstance(raw.get("signature"), str) else "",
            reason=_clip(raw.get("reason"), 240),
        )


def chain_state_path() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / "AppData" / "Local"
    return base / "CourseBot" / "repair_chain.json"


def load_repair_chain(path: Path) -> RepairChain:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return RepairChain()
    return RepairChain.from_dict(raw)


def save_repair_chain(path: Path, chain: RepairChain) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(chain.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
