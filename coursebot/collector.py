from __future__ import annotations

"""本地、可选、压缩的运行数据采集。

采集只在本机落盘，供提速、优化和构建题库使用。默认关闭；调用方必须显式
传入 collect_data=True。任何采集异常都应被吞掉，不能拖垮自动化或 GUI。
"""

import gzip
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import threading
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import COLLECT_DIR, Settings

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = 1
JPEG_QUALITY = 85
PURPOSE = "仅用于提速、优化及构建题库；仅保存到本机"


def _iso(value: float | None = None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(float(value)).astimezone().isoformat(timespec="milliseconds")


def _now() -> str:
    return _iso(time.time()) or ""


def _jsonable(value: Any) -> Any:
    """把 dataclass / numpy 值转换成 JSON 安全结构。"""
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    return str(value)


def _settings_snapshot(settings: Settings) -> dict[str, Any]:
    data = _jsonable(asdict(settings))
    # 采集数据只用于本地性能/题库分析，不复制凭据。
    for key in ("api_key", "password", "passwd", "secret", "access_token", "refresh_token", "token"):
        data.pop(key, None)
    return data


def _frame_info(frame: Any) -> Any:
    if frame is None:
        return None
    if isinstance(frame, dict):
        return _jsonable(frame)
    image = getattr(frame, "image", None)
    shape = getattr(image, "shape", ())
    width = getattr(frame, "width", shape[1] if len(shape) > 1 else 0)
    height = getattr(frame, "height", shape[0] if len(shape) > 0 else 0)
    return {
        "width": int(width or 0),
        "height": int(height or 0),
        "left": int(getattr(frame, "left", 0) or 0),
        "top": int(getattr(frame, "top", 0) or 0),
        "timestamp": float(getattr(frame, "timestamp", 0.0) or 0.0),
    }


def _environment() -> dict[str, Any]:
    return {
        "platform": sys.platform,
        "release": platform.release(),
        "python": platform.python_version(),
        "cpu_count": int(os.cpu_count() or 0),
    }


class RunDataCollector:
    """把一次自动化运行的数据压缩写入本机目录。

    输出目录结构::

        <COLLECT_DIR>/<run_id>/
            metadata.json
            events.jsonl.gz
            images/<blake2s-128>.jpg
            run.log.gz              # 可选，有运行日志时

    所有公有方法都不应向外抛异常；失败只记录警告。
    """

    def __init__(
        self,
        settings: Settings,
        *,
        root: Path | str | None = None,
        started_at: float | None = None,
    ) -> None:
        self.settings = settings
        self.root = Path(root) if root is not None else COLLECT_DIR
        self.started_ts = time.time() if started_at is None else float(started_at)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_dir = self._claim_run_dir()
        self.run_id = self.run_dir.name
        self.images_dir = self.run_dir / "images"
        self.events_path = self.run_dir / "events.jsonl.gz"
        self.metadata_path = self.run_dir / "metadata.json"
        self.images_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._write_failed = False
        self._sequence = 0
        self._run_log: Path | None = None
        self._run_log_archive: str | None = None
        self._counts: dict[str, int] = {
            "scans": 0,
            "ui_events": 0,
            "image_files": 0,
            "image_events": 0,
            "collector_errors": 0,
            "skipped_previews": 0,
        }

        self._events = gzip.open(
            self.events_path,
            "wt",
            encoding="utf-8",
            compresslevel=6,
            newline="\n",
        )
        self._write_metadata(finished=False)
        self._write_event({"kind": "run_start", "ts": _iso(self.started_ts), "run_id": self.run_id})

    def _claim_run_dir(self) -> Path:
        stamp = datetime.fromtimestamp(self.started_ts).strftime("run_%Y%m%d_%H%M%S")
        for index in range(1, 1000):
            name = stamp if index == 1 else f"{stamp}_{index}"
            path = self.root / name
            try:
                path.mkdir()
                return path
            except FileExistsError:
                continue
        raise RuntimeError("无法为采集分配唯一运行目录")

    def _write_event(self, record: dict[str, Any]) -> None:
        if self._write_failed or getattr(self, "_events", None) is None:
            return
        try:
            self._sequence += 1
            record = {"seq": self._sequence, **record}
            line = json.dumps(_jsonable(record), ensure_ascii=False, separators=(",", ":"))
            self._events.write(line + "\n")
            self._events.flush()
        except Exception as exc:
            self._write_failed = True
            self._counts["collector_errors"] += 1
            LOGGER.warning("运行数据采集写入事件失败，后续仅保留已有数据: %s", exc)

    def _handle_error(self, where: str, exc: BaseException) -> None:
        try:
            self._counts["collector_errors"] += 1
        except Exception:
            pass
        LOGGER.warning("运行数据采集失败(%s): %s", where, exc)

    def _build_metadata(self, *, finished: bool, ended_ts: float | None = None) -> dict[str, Any]:
        artifacts: dict[str, Any] = {
            "events": self.events_path.name,
            "images_dir": self.images_dir.name,
            "run_log": self._run_log_archive,
        }
        return {
            "schema": SCHEMA_VERSION,
            "kind": "coursebot-run-collection",
            "purpose": PURPOSE,
            "run_id": self.run_id,
            "started_at": _iso(self.started_ts),
            "finished_at": _iso(ended_ts) if finished else None,
            "finished": bool(finished),
            "settings": _settings_snapshot(self.settings),
            "environment": _environment(),
            "counts": dict(self._counts),
            "artifacts": artifacts,
            "format": {
                "events": "gzip JSON Lines；每条记录一行",
                "images": "原始截图，JPEG 压缩，按像素哈希去重",
            },
            "notes": "不采集 API 密钥；采集失败不会影响自动化运行。",
        }

    def _write_metadata(self, *, finished: bool, ended_ts: float | None = None) -> None:
        data = self._build_metadata(finished=finished, ended_ts=ended_ts)
        tmp = self.metadata_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.metadata_path)

    def _image_digest(self, image: np.ndarray) -> str:
        array = np.ascontiguousarray(image)
        try:
            view = memoryview(array)
            return hashlib.blake2s(view, digest_size=16).hexdigest()
        except (TypeError, BufferError):
            return hashlib.blake2s(array.tobytes(), digest_size=16).hexdigest()

    def _store_image(self, image: Any) -> dict[str, Any] | None:
        if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            return None
        array = np.ascontiguousarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        digest = self._image_digest(array)
        name = f"{digest}.jpg"
        path = self.images_dir / name
        if not path.exists():
            ok, encoded = cv2.imencode(
                ".jpg",
                array,
                [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
            )
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            tmp = path.with_suffix(".jpg.tmp")
            tmp.write_bytes(encoded.tobytes())
            tmp.replace(path)
            self._counts["image_files"] += 1
        return {
            "file": f"images/{name}",
            "blake2s": digest,
            "width": int(array.shape[1]),
            "height": int(array.shape[0]),
            "bytes": int(path.stat().st_size),
            "encoding": "jpeg",
            "quality": JPEG_QUALITY,
        }

    def record_scan(
        self,
        frame: Any,
        view: Any,
        *,
        lines: Any = None,
        diagnostics: Any = None,
        timings: Any = None,
        extra: Any = None,
        source: str = "scan",
    ) -> None:
        """记录一次页面识别：截图引用、原始 OCR、解析结果、诊断和耗时。"""
        if self._closed:
            return
        try:
            with self._lock:
                if self._closed:
                    return
                image = None
                try:
                    image = self._store_image(getattr(frame, "image", None))
                except Exception as exc:
                    self._handle_error("store_scan_image", exc)
                record = {
                    "kind": "scan",
                    "ts": _now(),
                    "source": source,
                    "frame": _frame_info(frame),
                    "image": image,
                    "ocr_lines": _jsonable(lines if lines is not None else []),
                    "diagnostics": _jsonable(diagnostics if diagnostics is not None else {}),
                    "view": _jsonable(view),
                    "timings": _jsonable(timings if timings is not None else {}),
                    "extra": _jsonable(extra) if extra is not None else None,
                }
                self._write_event(record)
                self._counts["scans"] += 1
        except Exception as exc:
            self._handle_error("record_scan", exc)

    def record_ui_event(self, event: str, payload: Any = None) -> None:
        """记录 GUI 队列事件；图片预览的 binary 由 scan 截图覆盖，跳过。"""
        if self._closed:
            return
        if event == "preview":
            self._counts["skipped_previews"] += 1
            return
        try:
            with self._lock:
                if self._closed:
                    return
                record = {
                    "kind": "ui_event",
                    "ts": _now(),
                    "event": str(event),
                    "payload": _jsonable(payload if payload is not None else {}),
                }
                self._write_event(record)
                self._counts["ui_events"] += 1
        except Exception as exc:
            self._handle_error("record_ui_event", exc)

    def record_image(
        self,
        image: Any,
        tag: str,
        *,
        source: str = "debug",
        frame: Any = None,
        extra: Any = None,
    ) -> None:
        """记录一张单独的截图（例如 debug / repair 截图）。"""
        if self._closed:
            return
        try:
            with self._lock:
                if self._closed:
                    return
                stored = self._store_image(image)
                if stored is None:
                    return
                record = {
                    "kind": "image",
                    "ts": _now(),
                    "source": str(source),
                    "tag": str(tag),
                    "frame": _frame_info(frame),
                    "image": stored,
                    "extra": _jsonable(extra) if extra is not None else None,
                }
                self._write_event(record)
                self._counts["image_events"] += 1
        except Exception as exc:
            self._handle_error("record_image", exc)

    def attach_run_log(self, path: Path | str | None) -> None:
        try:
            if path:
                self._run_log = Path(path)
        except Exception as exc:
            self._handle_error("attach_run_log", exc)

    def _archive_run_log(self) -> None:
        log = self._run_log
        if log is None or not log.exists():
            return
        target = self.run_dir / "run.log.gz"
        tmp = self.run_dir / "run.log.gz.tmp"
        try:
            with log.open("rb") as source, gzip.open(tmp, "wb", compresslevel=6) as dest:
                shutil.copyfileobj(source, dest)
            tmp.replace(target)
            self._run_log_archive = target.name
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            self._handle_error("archive_run_log", exc)

    def close(self, reason: str | None = None) -> None:
        """结束采集，写入尾事件、归档运行日志并落盘最终 metadata。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._write_event(
                    {
                        "kind": "run_end",
                        "ts": _now(),
                        "reason": str(reason or ""),
                        "counts": dict(self._counts),
                    }
                )
                events = getattr(self, "_events", None)
                if events is not None:
                    try:
                        events.close()
                    except Exception as exc:
                        self._handle_error("close_events", exc)
                self._events = None
                self._archive_run_log()
                self._write_metadata(finished=True, ended_ts=time.time())
            except Exception as exc:
                self._handle_error("close", exc)


def start_collector(settings: Settings, *, root: Path | str | None = None) -> RunDataCollector | None:
    """按设置创建采集器；未开启时返回 None，任何初始化失败都不影响运行。"""
    if not getattr(settings, "collect_data", False):
        return None
    try:
        return RunDataCollector(settings, root=root)
    except Exception as exc:
        LOGGER.warning("初始化运行数据采集失败: %s", exc)
        return None
