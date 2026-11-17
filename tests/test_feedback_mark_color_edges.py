"""单个真实红叉彩边与多个真实批改标记必须区分；不改变颜色阈值。"""
import base64
import hashlib
import unittest

import cv2
import numpy as np

from coursebot.ocr import OcrLine
from coursebot.vision import _answer_feedback_mark


# Original 20261117_183255_exam_review_0_03.png, RGB pixels only from the
# isolated mark ROI [1616,1204,1662,1250]; no question/answer or private UI.
# Original SHA256 23612438f6c865104a7c4477be777d8ff8640d7f02c62a0a2eca5e639b549127.
# PNG SHA256 64ebc35d181e2375e332f659329e8fe35cb27e2feec00145eb4698dfaec3a9d2.
_ACTUAL_X = (
    'iVBORw0KGgoAAAANSUhEUgAAAC4AAAAuCAIAAADY27xgAAADZklEQVRYCc3BIYzUWBwH4N//FdgWsjnxHKtQKEhQiAZVs6LJnmkCyaozJJwgJM1geKoYkibU4q+BBHNLKtZMKjYryArEKdQ5XMWlYvfxZu53dwnHQTudmZ7q9wlJTIOQxDQISUyDkMQ0CElMg5DENAhJTIOQxDQISUyDkMQ0CEmstfz96PMvp8Se/PjTzq1dhXEWv739/OsZcEMdHvo3djFMSGLY8v3z86dH+EIrU/qRVtiWm89sVuMLrV68u3r3CgYISQxqzp/sLz/gG1qZ0o+0wmZuPrNZjW/deea/PLiE1YQkBn06f3iw/IjvaWVKP9IK67j5zGY1Om4+3nl1eBmrCUkMc9Ujm5+hSytT+pFWWM3NZzar0SM/H11LrmOAkMQ6rc0TVzXo0sqUfqQVutx8ZrMafXERpKGHQUISG7Q2T1zVoEsrU/qRVviPm89sVqMvLoI09LCOkMRmrc0TVzXo0sqUfqQV/uHmM5vV6IuLIA09bCAksZXW5omrGnRpZUo/0sv5zGY1+uIiSEMPmwlJbKu1eeKqBl1aHdz+86hGX1wEaehhK0ISI7Q2T1zVYBtxEaShh20JSYzT2jxxVYP14iJIQw8jCEmM1to8cVWDIXERpKGHcYQk/o/2wuwvTj6j717mZ/uXMJqQxHiLE3NhjrGaVtlb/96uwjhCEiMtTsyFOcY6WmVv/Xu7CiMISYyxODEX5hibaWVKP9IK2xKS2NrixFyYY/T9sIs/WnRpZUo/0gpbEZLYjpvPbFajLy6C9PYiT1zVoEsrU/qRVthMSGILbj6zWY2+uAjS0MPfWpsnrmrQpZUp/UgrbCAksYmbz2xWoy8ugjT08FVr88RVDbq0MqUfaYV1hCTWcvOZzWr0xUWQhh46WpsnrmrQpZUp/UgrDBKSGLZ8//z86RH64iJIQw8rtTZPXNWgS6sX767evYIBQhKDmvMn+8sP6IqLIA09rNHaPHFVg447z/yXB5ewmpDEoE/nDw+WH/GduAjS0MNGrc0TVzX41s3HO68OL2M1IYlhrnpk8zN8FRdBGnrYUmvzxFUN/iXp8bVYY4CQxDqtfZMtXp8Se+qB2bl/y8MorX2TLV6fEnvqgdm5f8vDICGJaRCSmAYhiWkQkpgGIYlpEJKYBiGJaRCSmAYhiWn4C2RxsbRuMaj/AAAAAElFTkSuQmCC'
)


def scene():
    image = np.full((100, 220, 3), 255, np.uint8)
    original = cv2.imdecode(np.frombuffer(base64.b64decode(_ACTUAL_X), np.uint8), cv2.IMREAD_COLOR)
    image[26:72, 144:190] = original
    return image, OcrLine('我的答案:A', .99, 10, 40, 100, 64)


class FeedbackMarkColorEdgeTests(unittest.TestCase):
    def test_actual_red_x_with_twenty_orange_edge_pixels_is_one_wrong_mark(self):
        self.assertEqual(hashlib.sha256(base64.b64decode(_ACTUAL_X)).hexdigest(),
            '64ebc35d181e2375e332f659329e8fe35cb27e2feec00145eb4698dfaec3a9d2')
        image, anchor = scene()
        self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True), ('wrong', 'red-x'))

    def test_independent_orange_and_orange_outside_x_box_still_conflict(self):
        for bounds in ((196, 40, 204, 48), (179, 44, 187, 52)):
            image, anchor = scene()
            cv2.rectangle(image, bounds[:2], bounds[2:], (0, 165, 255), -1)
            self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True)[0], 'unknown')

    def test_small_orange_inside_x_bbox_but_not_adjacent_is_not_swallowed(self):
        image, anchor = scene()
        cv2.rectangle(image, (163, 36), (170, 43), (0, 165, 255), -1)
        self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True)[0], 'unknown')

    def test_larger_orange_inside_valid_x_is_not_an_edge(self):
        image, anchor = scene(); image[:] = 255
        cv2.line(image, (154, 36), (180, 62), (0, 0, 255), 1)
        cv2.line(image, (154, 62), (180, 36), (0, 0, 255), 1)
        cv2.rectangle(image, (163, 36), (170, 43), (0, 165, 255), -1)
        self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True)[0], 'unknown')

    def test_green_mark_always_preserves_conflict(self):
        image, anchor = scene()
        cv2.rectangle(image, (200, 42), (212, 54), (0, 190, 0), -1)
        self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True),
                         ('unknown', 'conflicting-marks'))

    def test_red_subject_without_x_geometry_does_not_authorize_edge_coalescing(self):
        image, anchor = scene(); image[:] = 255
        cv2.rectangle(image, (154, 36), (180, 63), (0, 0, 255), -1)
        cv2.line(image, (156, 40), (164, 56), (0, 165, 255), 1)
        self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True)[0], 'unknown')

    def test_clipped_x_at_feedback_roi_boundary_cannot_authorize_coalescing(self):
        image, anchor = scene()
        self.assertEqual(_answer_feedback_mark(image, anchor, 220, reject_conflicts=True,
            vertical_bounds=(0, 62))[0], 'unknown')

    def test_legacy_non_strict_red_first_behavior_is_unchanged(self):
        image, anchor = scene()
        cv2.rectangle(image, (196, 40), (204, 48), (0, 165, 255), -1)
        self.assertEqual(_answer_feedback_mark(image, anchor, 220), ('wrong', 'red-x'))


if __name__ == '__main__': unittest.main()
