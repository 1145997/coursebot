from __future__ import annotations

import re
import threading
import unicodedata
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator

import cv2
import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception as exc:  # pragma: no cover - 在缺少依赖时给出友好错误
    RapidOCR = None  # type: ignore
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass
class OcrLine:
    text: str
    score: float
    x0: int
    y0: int
    x1: int
    y1: int
    poly: tuple[tuple[int, int], ...] = ()

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def cx(self) -> int:
        return (self.x0 + self.x1) // 2

    @property
    def cy(self) -> int:
        return (self.y0 + self.y1) // 2

    def contains(self, x: int, y: int, pad: int = 0) -> bool:
        return (
            self.x0 - pad <= x <= self.x1 + pad
            and self.y0 - pad <= y <= self.y1 + pad
        )

    def expanded(self, pad: int) -> tuple[int, int, int, int]:
        return self.x0 - pad, self.y0 - pad, self.x1 + pad, self.y1 + pad


class OcrError(RuntimeError):
    pass


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u200b", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def compact_text(text: str) -> str:
    text = normalize_text(text).lower()
    return re.sub(r"[\s\u3000·•,，。.;；:：!！?？、\"'“”‘’()（）\[\]【】<>《》_\-—/\\|]+", "", text)


def similarity(a: str, b: str) -> float:
    import difflib

    a, b = compact_text(a), compact_text(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.92
    return difflib.SequenceMatcher(None, a, b).ratio()


def _editor_text_color_valid(crop: np.ndarray, signal: np.ndarray) -> bool:
    """允许黑字的局部亚像素彩边，不把普通彩色字或图案当成灰色正文。"""
    channels = crop.astype(np.int16)
    colored = (channels.max(axis=2)-channels.min(axis=2) > 16) & signal
    if not colored.any():
        return True
    # 黑字的 RGB 彩边必须紧靠各通道的实际暗笔画；不能借远端黑字担保。
    local_min = cv2.erode(crop, np.ones((3, 5), np.uint8))
    if np.any(colored & np.any(local_min >= 120, axis=2)):
        return False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(signal.astype(np.uint8), connectivity=8)
    if count > 200:
        return False
    for label in np.unique(labels[colored]):
        x, y, width, height, _ = (int(value) for value in stats[label])
        component = labels[y:y+height, x:x+width] == label
        region = channels[y:y+height, x:x+width]
        fringe = colored[y:y+height, x:x+width] & component
        warm = int(((region[:, :, 2]-region[:, :, 0] > 16) & fringe).sum())
        cool = int(((region[:, :, 0]-region[:, :, 2] > 16) & fringe).sum())
        paired = warm+cool
        if (warm < 2 or cool < 2 or paired < int(fringe.sum())*.8
                or min(warm, cool) < paired*.2):
            return False
    return True


class TextOCR:
    """RapidOCR 封装：全文检测 + 单行快速识别。"""

    def __init__(self, max_width: int = 2400, check_stop: Callable[[], None] | None = None):
        if RapidOCR is None:  # pragma: no cover
            raise OcrError(
                "未安装 OCR 依赖 rapidocr_onnxruntime，请先执行 pip install -r requirements.txt"
            ) from _IMPORT_ERROR
        self.max_width = max(800, int(max_width))
        self._lock = threading.RLock()
        self._line_cache_state = threading.local()
        self._full = None
        self._line = None
        self.last_diagnostics: dict = {}
        self.check_stop = check_stop

    @contextmanager
    def line_cache_scope(self) -> Iterator[None]:
        """同次截图分析内复用完全相同的单行像素，退出后不保留识别结果。"""
        # 单例被其它线程使用时，不能共享截图分析的缓存生命周期。
        with self._lock:
            state = getattr(self, '_line_cache_state', None)
            if state is None:
                state = self._line_cache_state = threading.local()
        if getattr(state, 'cache', None) is not None:
            yield
            return
        state.cache = {}
        try:
            yield
        finally:
            del state.cache

    def _ensure(self) -> None:
        if self._full is not None:
            return
        with self._lock:
            if self._full is None:
                self._full = RapidOCR(use_angle_cls=False)
            if self._line is None:
                self._line = RapidOCR(use_text_det=False, use_angle_cls=False, text_score=0.1)

    def warmup(self) -> None:
        self._ensure()
        dummy = np.full((64, 320, 3), 255, dtype=np.uint8)
        cv2.putText(dummy, "00:00 / 00:00", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
        try:
            self.line(dummy)
        except Exception:
            pass

    @staticmethod
    def _to_line(item, scale: float) -> OcrLine | None:
        try:
            box, text, score = item[0], str(item[1]), float(item[2])
        except (TypeError, ValueError, IndexError):
            return None
        text = normalize_text(text)
        if not text:
            return None
        pts: list[tuple[int, int]] = []
        for point in box:
            try:
                pts.append((int(round(float(point[0]) / scale)), int(round(float(point[1]) / scale))))
            except (TypeError, ValueError, IndexError):
                continue
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return OcrLine(text, score, min(xs), min(ys), max(xs), max(ys), tuple(pts))

    @staticmethod
    def _starts(length: int, limit: int) -> list[int]:
        if length <= limit:
            return [0]
        count = math.ceil((length - 256) / (limit - 256))
        return sorted({round(i * (length - limit) / (count - 1)) for i in range(count)})

    @staticmethod
    def _enhance(image: np.ndarray) -> np.ndarray:
        """仅作为低置信度备选，不覆盖原始截图或控件颜色。"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        if np.median(border) < 120:
            gray = 255 - gray
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        sharp = cv2.addWeighted(gray, 1.4, cv2.GaussianBlur(gray, (0, 0), .8), -.4, 0)
        return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _merge_lines(lines: list[OcrLine]) -> list[OcrLine]:
        # 重叠分块同一行只保留一次；不同位置的相同文字仍保留。
        kept: list[OcrLine] = []
        for line in sorted(lines, key=lambda l: (l.score, len(l.text)), reverse=True):
            duplicate = False
            for old in kept:
                iw = max(0, min(line.x1, old.x1) - max(line.x0, old.x0))
                ih = max(0, min(line.y1, old.y1) - max(line.y0, old.y0))
                overlap = iw * ih / max(1, min(line.width * line.height, old.width * old.height))
                if overlap > .65 and abs(line.cy-old.cy) < max(line.height, old.height) * .5:
                    a, b = compact_text(line.text), compact_text(old.text)
                    same_box = iw/min(line.width,old.width) > .85 and iw/max(line.width,old.width) > .85
                    if same_box or (a and b and (a in b or b in a or similarity(a, b) > .8)):
                        if len(line.text) > len(old.text) * 1.2 and line.score >= old.score - .08:
                            kept.remove(old)
                            break
                        duplicate = True
                        break
            if not duplicate:
                kept.append(line)
        return sorted(kept, key=lambda l: (l.y0, l.x0))

    @staticmethod
    def _ink_height(image: np.ndarray, line: OcrLine) -> int:
        # 检测框自带留白，不能把框高当成真实字高。
        crop=image[max(0,line.y0):line.y1,max(0,line.x0):line.x1]
        if crop.size == 0:
            return line.height
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        if int(gray.max())-int(gray.min()) < 12:
            return line.height
        threshold,_=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        ink=gray<=threshold if np.median(gray)>128 else gray>threshold
        rows=np.where(ink.sum(axis=1)>=2)[0]
        return int(rows[-1]-rows[0]+1) if len(rows) else line.height

    def full(self, image: np.ndarray, *, _force_tiles: bool = False) -> list[OcrLine]:
        """原像素重叠分块；坐标始终还原到原图，失败/小字时才增强补读。"""
        self._ensure()
        if image is None or image.size == 0:
            return []
        h, w = image.shape[:2]
        tile_width = self.max_width
        tile_height = min(self.max_width, 1600)
        # 2560×1528 等常见窗口只比 2400 宽少量；旧逻辑的两块重叠
        # 2240px，几乎把整屏识别两遍。短边仍为原图高度，保持检测缩放；
        # 大图、竖向分块和低矮长条继续走原有重叠分块。
        if (not _force_tiles and self.max_width < w <= self.max_width + 256
                and h <= tile_height and w <= h * 4):
            tile_width = w
        accelerated = tile_width > self.max_width
        xs = self._starts(w, tile_width)
        ys = self._starts(h, tile_height)
        self.last_diagnostics = dict(width=w, height=h, tiles=len(xs)*len(ys), enhanced_tiles=0, enhanced_lines=0)
        lines: list[OcrLine] = []
        for y in ys:
            for x in xs:
                if getattr(self,'check_stop',None):
                    self.check_stop()
                tile = image[y:y+tile_height, x:x+tile_width]
                local = None
                try:
                    with self._lock:
                        result, _ = self._full(tile)
                    local = [l for item in result or [] if (l := self._to_line(item, 1)) and l.score >= .5]
                    small = local and float(np.median([self._ink_height(tile,l) for l in local[:24]])) < 16
                    confidence = float(np.median([l.score for l in local])) if local else 0
                    weak = local and confidence < .75
                    needs_detail = small and (len(local) < 3 or confidence < .9)
                    if (needs_detail or weak or not local) and int(tile.max())-int(tile.min()) > 16:
                        factor = min(2.0, math.sqrt(5_000_000 / (tile.shape[0]*tile.shape[1])))
                        factor = max(1.0, factor)
                        enhanced = self._enhance(tile)
                        enhanced = cv2.resize(enhanced, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
                        with self._lock:
                            extra, _ = self._full(enhanced)
                        # 备选只补充，不用弱识别覆盖原图的可靠文字。
                        for item in extra or []:
                            line = self._to_line(item, factor)
                            if not line or line.score < .65:
                                continue
                            strong = any(old.score >= .85 and
                                max(0,min(line.x1,old.x1)-max(line.x0,old.x0)) *
                                max(0,min(line.y1,old.y1)-max(line.y0,old.y0)) /
                                max(1,min(line.width*line.height,old.width*old.height)) > .6 for old in local)
                            if not strong:
                                local.append(line)
                        self.last_diagnostics['enhanced_tiles'] += 1
                except Exception as exc:
                    if local is None:
                        if accelerated:
                            fallback = self.full(image, _force_tiles=True)
                            self.last_diagnostics['single_tile_fallback'] = 'error'
                            return fallback
                        raise OcrError(f"OCR 分块识别失败 ({x},{y})：{exc}") from exc
                    self.last_diagnostics['enhancement_errors'] = self.last_diagnostics.get('enhancement_errors',0)+1
                for line in local:
                    line.x0 += x; line.x1 += x; line.y0 += y; line.y1 += y
                    if line.poly:
                        line.poly = tuple((px+x, py+y) for px, py in line.poly)
                    lines.append(line)
        if accelerated and not lines and int(image.max())-int(image.min()) > 16:
            fallback = self.full(image, _force_tiles=True)
            self.last_diagnostics['single_tile_fallback'] = 'empty'
            return fallback
        return self._merge_lines(lines)

    def short_label(self, crop: np.ndarray) -> str:
        """仅补读完整原生选项 ROI 内的单字；不按选项字母推断标签。"""
        return self._short_character(crop, {'对', '错'})

    def short_option(self, crop: np.ndarray) -> str:
        """完整选项正文 ROI 的单汉字，须原图/增强高置信双读一致。"""
        return self._short_character(crop)

    def editor_value(self, crop: np.ndarray) -> str | None:
        """只核验白色编辑器内容视口；不确定、裁切或多行均不返回值。"""
        if getattr(self, 'check_stop', None):
            self.check_stop()
        if (not isinstance(crop, np.ndarray) or crop.dtype != np.uint8
                or crop.ndim not in (2, 3) or crop.size == 0
                or (crop.ndim == 3 and crop.shape[2] != 3)):
            return None
        h, w = crop.shape[:2]
        if not (24 <= h <= 240 and 40 <= w <= 2400):
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        signal = (crop.min(axis=2) if crop.ndim == 3 else gray) < 255
        if crop.ndim == 3 and not _editor_text_color_valid(crop, signal):
            return None
        # 原生内容框可能恰好包含四个 5px 浅色圆角；只忽略镜像一致的
        # 浅色装饰，不能泛裁四边而隐藏触边文字或单侧遮挡。
        corners = [gray[:5, :5], gray[:5, -5:][:, ::-1],
                   gray[-5:, :5][::-1], gray[-5:, -5:][::-1, ::-1]]
        corner_shape = np.array([[True]*5, [True, True, False, False, False],
                                 [True, False, False, False, False],
                                 [True, False, False, False, False],
                                 [True, False, False, False, False]])
        decoration = np.array_equal(corners[0] < 255, corner_shape)
        if decoration and min(int(corner.min()) for corner in corners) >= 235 and all(
                np.array_equal(corners[0], corner) for corner in corners[1:]):
            gray = gray.copy()
            signal = signal.copy()
            gray[:5, :5] = gray[:5, -5:] = gray[-5:, :5] = gray[-5:, -5:] = 255
            signal[:5, :5] = signal[:5, -5:] = signal[-5:, :5] = signal[-5:, -5:] = False
        # 浅灰、纹理、底色或遮罩不能因 OCR 没读到字而当作空答案。
        if not signal.any():
            return ''
        if float((gray >= 245).mean()) < .90:
            return None
        ink = gray < 230
        ys, xs = np.where(ink)
        if not len(xs):
            return None
        near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if np.any(signal & ~near_ink):
            return None
        x0, x1, y0, y1 = int(xs.min()), int(xs.max())+1, int(ys.min()), int(ys.max())+1
        ih, iw = y1-y0, x1-x0
        # 空编辑器只忽略左侧起点处单个实心细竖光标，横线/点/远端线不忽略。
        if (1 <= iw <= 2 and 14 <= ih <= 40 and 2 <= x0 <= 14
                and 4 <= y0 <= 24 and y1 <= h-4 and ink[y0:y1, x0:x1].all()):
            return ''
        if (min(x0, y0, w-x1, h-y1) < 4 or x0 > max(24, h*.35)
                or not 8 <= ih <= min(48, h*.65) or iw > min(1024, w-8)):
            return None
        active = np.flatnonzero(ink.sum(axis=1) >= 2)
        if (len(active) < 6 or np.any(np.diff(active) > 3)
                or active[0]-y0 > 2 or y1-1-active[-1] > 2):
            return None
        density = float(ink[y0:y1, x0:x1].mean())
        if not .04 <= density <= .65:
            return None
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        components = stats[1:]
        if count > 200 or any(c[cv2.CC_STAT_WIDTH] > ih*2.5 for c in components):
            return None
        if any(c[cv2.CC_STAT_WIDTH] >= 8 and c[cv2.CC_STAT_HEIGHT] >= 8
               and c[cv2.CC_STAT_AREA] / (c[cv2.CC_STAT_WIDTH]*c[cv2.CC_STAT_HEIGHT]) > .85
               for c in components):
            return None
        # 独立第二行的句号、点或很短的文字也不能被单行 OCR 吞掉。
        if any(c[cv2.CC_STAT_AREA] <= 2 for c in components):
            return None
        columns = np.flatnonzero(ink[y0:y1].any(axis=0))
        if len(columns) > 1 and np.max(np.diff(columns)) > ih*3:
            return None
        patch = crop[max(0, y0-5):min(h, y1+5), max(0, x0-8):min(w, x1+8)].copy()
        if patch.ndim == 2:
            patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        if patch.shape[0] < 36:
            factor = min(3.0, 48.0/patch.shape[0])
            patch = cv2.resize(patch, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        try:
            self._ensure()
        except Exception:
            return None

        def read(candidate: np.ndarray) -> str | None:
            if getattr(self, 'check_stop', None):
                self.check_stop()
            try:
                with self._lock:
                    result, _ = self._line(candidate)
                if not result or len(result) != 1 or len(result[0]) < 3:
                    return None
                text, score = result[0][1], float(result[0][2])
                # 不 NFKC、不 strip、不折叠空格；无法核验的首尾空白直接拒绝。
                if (not isinstance(text, str) or not 1 <= len(text) <= 64
                        or text[0].isspace() or text[-1].isspace()
                        or any(unicodedata.category(char).startswith('C') or char in '\r\n\t'
                               for char in text)):
                    return None
                letters = sum(not char.isspace() for char in text)
                if not letters or iw > ih*max(1, letters)*1.8:
                    return None
                # RapidOCR 当前解码 mean(conf_list+[0])；换算逐字均值须 >= .90。
                if not math.isfinite(score) or not 0 <= score <= 1 or score*(len(text)+1)/len(text) < .90:
                    return None
                return text
            except Exception:
                return None

        original = read(patch)
        if original is None:
            return None
        enhanced = read(self._enhance(patch))
        return original if original == enhanced else None

    def _short_character(self, crop: np.ndarray, labels: set[str] | None = None) -> str:
        if getattr(self, 'check_stop', None):
            self.check_stop()
        if (crop is None or crop.size == 0 or crop.dtype != np.uint8
                or crop.ndim not in (2, 3) or min(crop.shape[:2]) < 12):
            return ''
        if crop.ndim == 3 and crop.shape[2] != 3:
            return ''
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        background = float(np.median(border))
        ink = gray < min(200, background - 25) if background >= 128 else gray > max(55, background + 25)
        ys, xs = np.where(ink)
        if not len(xs):
            return ''
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        # 缺笔、越界、两字以上或其它控件污染的 ROI 不降低门槛补读。
        if (x0 < 2 or y0 < 2 or x1 >= gray.shape[1] - 2 or y1 >= gray.shape[0] - 2
                or min(x1 - x0 + 1, y1 - y0 + 1) < 8
                or not .4 <= (x1 - x0 + 1) / (y1 - y0 + 1) <= 1.7
                or not .08 <= float(ink[y0:y1+1, x0:x1+1].mean()) <= .8):
            return ''
        patch = crop[max(0, y0-5):y1+6, max(0, x0-8):x1+9]
        if patch.ndim == 2:
            patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        if patch.shape[0] < 36:
            factor = min(3.0, 48.0 / patch.shape[0])
            patch = cv2.resize(patch, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        self._ensure()

        def read(candidate: np.ndarray) -> tuple[str, float]:
            if getattr(self, 'check_stop', None):
                self.check_stop()
            try:
                with self._lock:
                    result, _ = self._line(candidate)
                if not result or len(result) != 1 or len(result[0]) < 3:
                    return '', 0.0
                text, score = normalize_text(str(result[0][1])), float(result[0][2])
                # 当前 RapidOCR 解码以 mean(conf_list + [0]) 计分，单字上限
                # 约为 .5；.45 对应逐字约 .9，且仍须原图/增强双读一致。
                valid = text in labels if labels is not None else bool(re.fullmatch(r'[\u3400-\u9fff]', text))
                return (text, score) if valid and 0 < score <= 1 else ('', 0.0)
            except Exception:
                return '', 0.0

        original, score = read(patch)
        if not original:
            return ''
        if labels is not None:
            if score < .45:
                if score < .2:
                    return ''
                # 单字的放大比例和外边距会影响解码。只改变完整字形外的留白，
                # 字形本身使用原像素，且两次高置信度读值都须与初读一致。
                glyph = crop[y0:y1+1, x0:x1+1]
                if glyph.ndim == 2:
                    glyph = cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)
                patch = cv2.copyMakeBorder(glyph, 7, 7, 10, 10, cv2.BORDER_CONSTANT,
                                           value=(round(background),) * 3)
                repeated, padded_score = read(patch)
                if repeated != original or padded_score < .45:
                    return ''
            enhanced, enhanced_score = read(self._enhance(patch))
            return original if original == enhanced and enhanced_score >= .45 else ''
        # 普通单汉字选项没有“对/错”白名单；紧凑小字号下 RapidOCR 单字
        # 分数上限约 .5，正确字也可能只有 .31--.46。高置信双读不成立时，
        # 只允许同一实际字形在两种留白/缩放与增强通道下至少三次一致读数
        # 且均不低于 .30；任一读数不同或像素结构不合格仍拒绝。
        enhanced, enhanced_score = read(self._enhance(patch))
        if enhanced and enhanced != original:
            return ''
        if score >= .45 and enhanced_score >= .45:
            return original
        votes = int(score >= .30) + int(enhanced_score >= .30)
        glyph = crop[y0:y1+1, x0:x1+1]
        if glyph.ndim == 2:
            glyph = cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)
        color = (round(background),) * 3
        padded = cv2.copyMakeBorder(glyph, 7, 7, 10, 10, cv2.BORDER_CONSTANT, value=color)
        wide = cv2.copyMakeBorder(glyph, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=color)
        wide = cv2.resize(wide, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for candidate in (padded, self._enhance(padded), wide, self._enhance(wide)):
            text, candidate_score = read(candidate)
            if text and text != original:
                return ''
            if text and candidate_score >= .30:
                votes += 1
        return original if votes >= 3 else ''

    def line(self, crop: np.ndarray) -> str:
        """识别一行文本（不跑检测模型，约 30-60ms）。"""
        if getattr(self, 'check_stop', None):
            self.check_stop()
        self._ensure()
        if crop is None or crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
            return ""
        h, w = crop.shape[:2]
        if h < 36:
            factor = min(3.0, 48.0 / max(1, h))
            crop = cv2.resize(crop, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_CUBIC)
        cache = getattr(getattr(self, '_line_cache_state', None), 'cache', None)
        key = (crop.shape, crop.dtype.str, crop.tobytes()) if cache is not None else None
        if cache is not None and key in cache:
            diag = getattr(self, 'last_diagnostics', {})
            diag['line_cache_hits'] = diag.get('line_cache_hits', 0) + 1
            return cache[key]

        def remember(text: str) -> str:
            if cache is not None and text:
                cache[key] = text
                # 不保留大图或无限累积选项像素；缓存只影响重复推理成本。
                while len(cache) > 128 or sum(len(k[2]) for k in cache) > 8 * 1024 * 1024:
                    del cache[next(iter(cache))]
            return text

        def read(candidate: np.ndarray) -> tuple[str, float]:
            if getattr(self, 'check_stop', None):
                self.check_stop()
            try:
                with self._lock:
                    result, _ = self._line(candidate)
                accepted = []
                for item in result or []:
                    if len(item) < 3:
                        continue
                    text, score = normalize_text(str(item[1])), float(item[2])
                    numeric = bool(re.fullmatch(r"[+−-]?\d+(?:[.,/]\d+)*(?:[%％])?", text))
                    if score >= .5 or (numeric and score >= .2):
                        accepted.append((text, score))
                return " ".join(t for t,s in accepted), min((s for t,s in accepted), default=0)
            except Exception:
                return "", 0
        best, score = read(crop)
        if score >= .85 or float(crop.std()) < 4:
            return remember(best)
        enhanced = self._enhance(crop)
        diag = getattr(self, 'last_diagnostics', {})
        diag['enhanced_lines'] = diag.get('enhanced_lines', 0) + 1
        candidate, confidence = read(enhanced)
        if candidate and (not best or confidence > score + .08):
            best, score = candidate, confidence
        return remember(best.strip())
