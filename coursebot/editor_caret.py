"""只从同一编辑器内容区的新鲜截图识别实际闪烁 caret，不读取文字。"""
from __future__ import annotations

import math
import time
from collections.abc import Callable

import cv2
import numpy as np


def _context(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 6
            or any(type(part) is not int for part in value)):
        return None
    hwnd, left, top, width, height, dpi = value
    return tuple(value) if hwnd > 0 and width > 0 and height > 0 and dpi > 0 else None


def _gray(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        return None
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        # 通道平均值不依赖 RGB/BGR 顺序。
        return np.rint(image.astype(np.float32).mean(axis=2)).astype(np.uint8)
    return None


def _blink_component(reference, current, difference):
    strong = difference >= 40
    if np.any((difference > 2) & ~strong):
        return None, 'ambiguous_change'
    count, _, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), connectivity=8)
    if count != 2:
        return None, 'multiple_changes'
    x, y, width, height, area = (int(number) for number in stats[1])
    h, w = reference.shape
    if (not 1 <= width <= 4 or not max(4, 2*width) <= height <= 80
            or min(x, y, w-x-width, h-y-height) < 2 or area != width*height):
        return None, 'not_complete_vertical_caret'
    a, b = reference[y:y+height, x:x+width], current[y:y+height, x:x+width]
    if not ((np.all(a >= 245) and np.all(b <= 200))
            or (np.all(b >= 245) and np.all(a <= 200))):
        return None, 'not_white_to_dark'
    # 允许 caret 紧跟已有文字，但至少另一侧必须是实际白色留空。
    blank_side = False
    for left, right in ((x-3, x), (x+width, x+width+3)):
        if 0 <= left < right <= w:
            blank_side |= bool(np.all(reference[y:y+height, left:right] >= 245)
                               and np.all(current[y:y+height, left:right] >= 245))
    return ((x, y, x+width, y+height), '') if blank_side else (None, 'no_blank_side')


def read_editor_caret(bounds, *, frame_provider: Callable, context_provider: Callable,
                      sleep=time.sleep, clock=time.monotonic, diagnostic=None) -> tuple | None:
    """Context=(hwnd,left,top,width,height,dpi), frame.timestamp 使用 time.time。

    最多约 1.2s、16 帧，须观察同位置 0→1→0；同步 provider 的阻塞时间
    无法抢占，但超预算帧绝不被采用。None 始终表示焦点证据未知。
    """
    report = dict(samples=0, transitions=0, reason='unknown', crop_shape=None, caret_rect=None)

    def finish(reason, result=None):
        report['reason'] = reason
        report['caret_rect'] = result
        if isinstance(diagnostic, dict):
            diagnostic.update(report)
        return result

    try:
        context = _context(context_provider())
        if context is None:
            return finish('context_unproven')
        if (len(bounds) != 4 or any(isinstance(v, bool) or not math.isfinite(float(v)) for v in bounds)):
            return finish('invalid_bounds')
        x0, y0, x1, y1 = (int(number) for number in bounds)
        if any(float(value) != number for value, number in zip(bounds, (x0, y0, x1, y1))):
            return finish('invalid_bounds')
        _, left, top, width, height, _ = context
        if not (left <= x0 < x1 <= left+width and top <= y0 < y1 <= top+height
                and x1-x0 >= 8 and y1-y0 >= 8):
            return finish('clipped_bounds')
        report['crop_shape'] = (y1-y0, x1-x0)
        start = float(clock())
        if not math.isfinite(start):
            return finish('invalid_clock')
        deadline, last_clock, last_stamp = start+1.2, start, None
        stamp_mode = None
        reference = opposite = candidate = None
        phase, last_transition = 0, start
        for _ in range(16):
            now = float(clock())
            if not math.isfinite(now) or now < last_clock:
                return finish('clock_changed')
            if now > deadline:
                return finish('sampling_timeout')
            if _context(context_provider()) != context:
                return finish('context_changed')
            requested = time.time()
            frame = frame_provider()
            received, now = time.time(), float(clock())
            report['samples'] += 1
            if not math.isfinite(now) or now < last_clock or now > deadline:
                return finish('sampling_timeout')
            last_clock = now
            if (_context(context_provider()) != context
                    or (frame.left, frame.top, frame.width, frame.height) != (left, top, width, height)):
                return finish('context_changed')
            stamp = getattr(frame, 'timestamp', None)
            if stamp_mode is None:
                stamp_mode = stamp is not None
            elif (stamp is not None) != stamp_mode:
                return finish('timestamp_changed')
            if stamp is not None:
                if (isinstance(stamp, bool) or not math.isfinite(float(stamp))
                        or received < requested-.02 or not requested-.25 <= stamp <= received+.02
                        or received-stamp > .25 or (last_stamp is not None and stamp <= last_stamp)):
                    return finish('stale_frame')
                last_stamp = stamp
            image = frame.image
            if not isinstance(image, np.ndarray) or image.shape[:2] != (height, width):
                return finish('frame_shape_changed')
            current = _gray(image[y0-top:y1-top, x0-left:x1-left])
            if current is None or current.shape != report['crop_shape']:
                return finish('invalid_pixels')
            if float((current >= 245).mean()) < .85:
                return finish('not_white_background')
            if reference is None:
                reference = current
            else:
                difference = np.abs(current.astype(np.int16)-reference.astype(np.int16))
                if np.max(difference) <= 2:
                    state = 0
                else:
                    rect, reason = _blink_component(reference, current, difference)
                    if rect is None:
                        return finish(reason)
                    if candidate is None:
                        candidate, opposite = rect, current
                    elif rect != candidate or np.max(np.abs(current.astype(np.int16)-opposite.astype(np.int16))) > 2:
                        return finish('caret_or_other_pixels_changed')
                    state = 1
                if state != phase:
                    if now-last_transition < .04:
                        return finish('transition_too_fast')
                    report['transitions'] += 1
                    phase, last_transition = state, now
                if candidate is not None and report['transitions'] >= 2 and state == 0:
                    if _context(context_provider()) != context:
                        return finish('context_changed')
                    end = float(clock())
                    if not math.isfinite(end) or end < last_clock or end > deadline:
                        return finish('sampling_timeout')
                    a, b, c, d = candidate
                    return finish('blink_confirmed', (x0+a, y0+b, x0+c, y0+d))
            if _context(context_provider()) != context:
                return finish('context_changed')
            remaining = deadline-float(clock())
            if remaining < .001:
                break
            sleep(min(.1, remaining))
        return finish('no_complete_blink')
    except (TypeError, ValueError, IndexError, AttributeError, OSError, RuntimeError, cv2.error):
        return finish('capture_or_validation_error')
