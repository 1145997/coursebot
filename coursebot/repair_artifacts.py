"""Persist local evidence for one CourseBot repair attempt."""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from .repair_event import validate_event

if TYPE_CHECKING:
    import numpy as np

_TAIL_BYTES = 128 * 1024
_TAIL_RECORDS = 100
_MAX_PIXELS = 33_554_432
_MAX_ENCODED_BYTES = 128 * 1024 * 1024
_LOG_LINE = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:,[0-9]{3})?) "
    r"\[(DEBUG|INFO|WARNING|ERROR|CRITICAL)\] (.*)\Z"
)
_METRICS = (
    re.compile(r"性能扫描 total=[0-9]{1,5}\.[0-9]{3}s ocr=[0-9]{1,5}\.[0-9]{3}s "
               r"vision=[0-9]{1,5}\.[0-9]{3}s native=[0-9]{1,5}\.[0-9]{3}s tiles=[0-9]{1,4}"),
    re.compile(r"章节测验开始：识别到题量 (?:[0-9]{1,3}|未知)(?![0-9])"),
    re.compile(r"测验无进展恢复 [0-9]{1,3}/[0-9]{1,3}(?![0-9])"),
    re.compile(r"页面滚动后内容未变化（[0-9]{1,3}/[0-9]{1,3}，差异 [0-9]{1,4}\.[0-9]{2}）"),
    re.compile(r"目标 DPI=[0-9]{1,4}(?![0-9])"),
)
_STAGES = (
    ("分页考试处理停止", "分页考试处理停止"),
    ("同一底部缺题位置已微调", "页底补读未恢复题面"),
    ("测验底部提交入口仍未确认", "页底未识别到提交控件"),
    ("同一测验进度连续两次恢复失败", "测验反复恢复后停止"),
    ("未确认下一节按钮", "未确认页尾导航"),
    ("弹题选项字母不连续", "弹题选项不连续"),
    ("弹题选项识别失败", "弹题选项识别失败"),
    ("文本填写后读回不一致", "文本输入读回不一致"),
    ("读取未确认，已只读重查", "只读复核后仍无法确认字段"),
    ("已提交但反馈仍未确认；保留 pending", "弹题提交结果未确认，已保留提交状态并停止"),
    ("上次弹题提交结果尚未确认", "此前弹题提交结果仍待核验"),
    ("提交后未确认结果或有效提示", "章节测验提交结果未确认，已停止"),
    ("连续3次仍未确认新状态，已保留 pending 并停止恢复", "章节测验提交结果连续复查未确认，已停止"),
    ("未开始下一轮作答", "未开始再次作答"),
    ("已停止自动滚动", "正文滚动已停止"),
    ("运行出错", "桌面程序异常"),
)


def _atomic_write(path: Path, content: bytes) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _size_allowed(width: int, height: int) -> bool:
    return 0 < width <= 16384 and 0 < height <= 16384 and width * height <= _MAX_PIXELS


def _target_png(screenshot: bytes | np.ndarray) -> bytes:
    import numpy as np
    from PIL import Image

    if type(screenshot) is bytes:
        if not 0 < len(screenshot) <= _MAX_ENCODED_BYTES:
            raise ValueError("不正确的故障截图大小")
        try:
            with Image.open(io.BytesIO(screenshot)) as original:
                if (original.format not in {"PNG", "JPEG"}
                        or not _size_allowed(*original.size) or getattr(original, "n_frames", 1) != 1):
                    raise ValueError("不支持的故障截图格式或尺寸")
                mode = original.mode if original.mode in {"L", "RGB", "RGBA"} else "RGB"
                raster = original.convert(mode)
                # Keep the target pixels, including native resolution. Leave out
                # EXIF, timestamps, comments and embedded source paths.
                image = Image.frombytes(mode, raster.size, raster.tobytes())
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("无法读取故障截图") from exc
    elif isinstance(screenshot, np.ndarray):
        if (screenshot.dtype != np.uint8 or screenshot.ndim not in {2, 3}
                or not _size_allowed(screenshot.shape[1], screenshot.shape[0])):
            raise ValueError("不正确的故障截图格式或尺寸")
        if screenshot.ndim == 2:
            image = Image.fromarray(screenshot)
        elif screenshot.shape[2] == 3:
            image = Image.fromarray(screenshot[:, :, ::-1])
        elif screenshot.shape[2] == 4:
            image = Image.fromarray(screenshot[:, :, [2, 1, 0, 3]])
        else:
            raise ValueError("不支持的故障截图通道数")
    else:
        raise ValueError("不正确的故障截图类型")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _recent_log(run_log: Path) -> bytes | None:
    try:
        if not run_log.is_file():
            return None
        with run_log.open("rb") as handle:
            length = handle.seek(0, os.SEEK_END)
            start = max(0, length - _TAIL_BYTES)
            handle.seek(start)
            raw = handle.read(_TAIL_BYTES)
    except OSError:
        return None
    if start:
        raw = raw.partition(b"\n")[2]

    records = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        entry = _LOG_LINE.fullmatch(line)
        if entry is None:
            continue
        timestamp, level, message = entry.groups()
        fragments = [match.group() for pattern in _METRICS if (match := pattern.search(message))]
        fragments.extend(label for cue, label in _STAGES if cue in message)
        if not fragments and level in {"WARNING", "ERROR", "CRITICAL"}:
            fragments.append("其他告警，原文省略")
        if fragments:
            records.append(f"{timestamp} [{level}] " + "；".join(fragments))
    # No original log line flows into the output. Only numeric fields and
    # recognized stages are retained, even if a server response contains secrets.
    rows = ["CourseBot 运行记录摘要", *records[-_TAIL_RECORDS:]]
    return ("\n".join(rows) + "\n").encode("utf-8")


def write_fault_artifacts(
    directory: Path,
    event: object,
    *,
    screenshot: bytes | np.ndarray | None = None,
    run_log: Path | None = None,
) -> dict[str, Path]:
    """Preserve screenshot pixels and bounded log context in a caller-owned directory."""
    safe_event = validate_event(event)
    target_png = _target_png(screenshot) if screenshot is not None else None
    log_excerpt = _recent_log(run_log) if run_log is not None else None
    directory.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, filename, data in (("screenshot", "target.png", target_png), ("log", "recent.log", log_excerpt)):
        if data is not None:
            saved[name] = directory / filename
            _atomic_write(saved[name], data)
    # Write the context last so a visible context file marks an evidence set
    # that finished writing, even when the target window was unavailable.
    context = directory / "context.json"
    _atomic_write(context, (json.dumps(safe_event, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    saved["context"] = context
    return saved
