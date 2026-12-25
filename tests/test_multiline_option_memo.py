"""只有完整隔离的同图多行选项可复用正文；不改变引号身份或当前选择。"""
from copy import deepcopy
import unittest

import cv2
import numpy as np

from coursebot.exam_retry import question_identity
from coursebot.ocr import OcrLine
from coursebot.vision import (ExamPage, ExamQuestion, PageView, apply_native_exam_controls,
    _memoized_multiline_option_text)


def line(text, x, y, width=420, height=14):
    return OcrLine(text, .99, x, y, x+width, y+height)


def fixture(shift=0, *, closing_quote=True, key='question405801825', selected=False, target='B'):
    image = np.full((1000, 1400, 3), 255, np.uint8)
    question = ExamQuestion('3', '多选题', '完整题干', line('3【多选题】完整题干', 100, 100+shift, height=24))
    words = [question.start]
    choices = []
    text = '末尾问句?"等内容' if closing_quote else '末尾问句?等内容'
    for index, letter in enumerate('AB'):
        cy = (230 if index == 0 else 340)+shift
        bounds = (100, (200 if index == 0 else 300)+shift, 950, (280 if index == 0 else 420)+shift)
        control = (110, cy-18, 146, cy+18)
        cv2.rectangle(image, control[:2], control[2:], (225, 225, 225), 2)
        if selected:
            cv2.rectangle(image, control[:2], control[2:], (255, 140, 60), -1)
        if letter == target:
            cv2.putText(image, 'LONG QUOTED TEXT', (170, cy-2), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
            cv2.putText(image, 'FINAL QUOTE END', (170, cy+28), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
            words.extend([line('第一行引述', 170, cy-14), line(text, 170, cy+16)])
        else:
            cv2.putText(image, 'OTHER OPTION', (170, cy-2), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
            words.append(line('另一普通选项', 170, cy-14))
        choices.append(dict(letter=letter, bounds=bounds, control_bounds=control,
            selected=selected, offscreen=False))
    group = dict(number='3', kind='多选题', key=key, bounds=(100, 100+shift, 950, 460+shift),
        stem_bounds=(100, 100+shift, 950, 150+shift), type_bounds=(100, 100+shift, 240, 124+shift),
        option_bounds=(100, 150+shift, 950, 430+shift), choices=choices)
    view = PageView(1400, 1000, words, exam=ExamPage(detected=True, questions=[question]))
    return image, view, group


def apply(data, cache, groups=None):
    image, view, group = data
    apply_native_exam_controls(image, view, groups or [group], multiline_text_cache=cache)
    return view.exam.questions[0]


class MultilineOptionMemoTests(unittest.TestCase):
    def test_same_raw_text_pixels_across_scroll_keep_quote_sensitive_identity(self):
        cache = {}
        first = apply(fixture(), cache)
        second = apply(fixture(shift=200, closing_quote=False), cache)
        self.assertTrue(first.complete and second.complete)
        self.assertEqual(first.options[1].text, '第一行引述 末尾问句?"等内容')
        self.assertEqual(first.options[1].text, second.options[1].text)
        self.assertEqual(question_identity(first), question_identity(second))
        self.assertEqual(len(cache), 1)
        key = next(iter(cache))
        self.assertEqual(key[:2], ('question405801825', 'B'))
        self.assertEqual(len(key[2]), 64)

    def test_without_scoped_cache_original_quote_difference_is_preserved(self):
        first = apply(fixture(), None)
        second = apply(fixture(closing_quote=False), None)
        self.assertNotEqual(first.options[1].text, second.options[1].text)
        self.assertNotEqual(question_identity(first), question_identity(second))

    def test_first_text_band_center_can_align_with_vertically_centered_multiline_control(self):
        first = fixture(); second = fixture(closing_quote=False)
        bounds = (149, 300, 949, 420)
        cache = {}
        first_text = '第一行引述 末尾问句?"等内容'
        other_text = '第一行引述 末尾问句?等内容'
        # The first physical band begins above cy-radius, but its center remains
        # aligned with the control. Both text bands and all pixels stay complete.
        value = _memoized_multiline_option_text(first[0], bounds, 348, 18,
            first[1].lines, first_text, 'question405801825', 'B', cache)
        self.assertEqual(len(cache), 1)
        self.assertEqual(_memoized_multiline_option_text(second[0], bounds, 348, 18,
            second[1].lines, other_text, 'question405801825', 'B', cache), value)
        outside = {}
        _memoized_multiline_option_text(first[0], bounds, 375, 18,
            first[1].lines, first_text, 'question405801825', 'B', outside)
        self.assertEqual(outside, {})

    def test_one_changed_bgr_pixel_does_not_reuse_text_even_if_ink_shape_is_identical(self):
        cache = {}; first = apply(fixture(), cache)
        changed = fixture(closing_quote=False)
        yy, xx = np.where(cv2.cvtColor(changed[0][320:345, 160:500], cv2.COLOR_BGR2GRAY) < 185)
        changed[0][320+int(yy[0]), 160+int(xx[0]), 0] += 1
        second = apply(changed, cache)
        self.assertNotEqual(first.options[1].text, second.options[1].text)
        self.assertEqual(len(cache), 2)

    def test_native_key_and_option_letter_are_part_of_the_fingerprint_binding(self):
        cache = {}
        apply(fixture(), cache)
        second = apply(fixture(closing_quote=False, key='question405801826'), cache)
        self.assertNotIn('问句?"等', second.options[1].text)
        third = apply(fixture(closing_quote=False, target='A'), cache)
        self.assertNotIn('问句?"等', third.options[0].text)
        self.assertEqual({key[:2] for key in cache},
            {('question405801825', 'B'), ('question405801826', 'B'), ('question405801825', 'A')})

    def test_selection_changes_are_read_fresh_and_not_part_of_text_crop(self):
        cache = {}
        apply(fixture(selected=False), cache)
        current = apply(fixture(selected=True, closing_quote=False), cache)
        self.assertTrue(all(option.selected for option in current.options))
        self.assertIn('问句?"等', current.options[1].text)
        self.assertEqual(len(cache), 1)

    def test_missing_whole_ocr_line_cannot_be_filled_from_cache(self):
        cache = {}; apply(fixture(), cache)
        data = fixture(closing_quote=False)
        data[1].lines.pop()
        current = apply(data, cache)
        self.assertEqual(current.options[1].text, '第一行引述')
        self.assertEqual(len(cache), 1)

    def test_missing_native_option_area_or_offscreen_row_never_registers(self):
        for change in ('area', 'offscreen', 'clipped', 'native_key'):
            data = fixture(); group = data[2]
            if change == 'area': group['option_bounds'] = None
            elif change == 'offscreen': group['choices'][1]['offscreen'] = True
            elif change == 'clipped': group['bounds'] = (100, 100, 950, 1100)
            else: group['key'] = 'volatile:token'
            cache = {}; apply(data, cache)
            self.assertEqual(cache, {}, change)

    def test_text_touching_isolated_region_edge_is_not_cached(self):
        data = fixture()
        cv2.rectangle(data[0], (149, 330), (152, 337), (40, 40, 40), -1)
        cache = {}; apply(data, cache)
        self.assertEqual(cache, {})

    def test_duplicate_ocr_or_native_scope_and_duplicate_options_are_not_cached(self):
        for change in ('ocr', 'native', 'options'):
            data = fixture(); groups = None
            if change == 'ocr': data[1].lines.append(deepcopy(data[1].lines[-1]))
            elif change == 'native':
                other = deepcopy(data[2]); other['number'] = '4'; groups = [data[2], other]
            else:
                data[1].lines[1].text = '第一行引述 末尾问句?"等内容'
            cache = {}; apply(data, cache, groups)
            self.assertEqual(cache, {}, change)

    def test_single_line_options_do_not_use_the_multiline_memo(self):
        data = fixture(); data[0][350:380] = 255; data[1].lines.pop()
        cache = {}; apply(data, cache)
        self.assertEqual(cache, {})

    def test_verified_cv_rows_still_require_full_native_area_and_complete_rendered_lines(self):
        cache = {}
        first = fixture(); first[2]['choices'] = []
        q1 = apply(first, cache)
        second = fixture(shift=200, closing_quote=False); second[2]['choices'] = []
        q2 = apply(second, cache)
        self.assertTrue(q1.complete and q2.complete)
        self.assertEqual(q1.options[1].text, q2.options[1].text)
        self.assertEqual(len(cache), 1)

    def test_full_width_container_with_spaced_option_area_uses_left_column_memo(self):
        def wide(shift=0, closing_quote=True):
            image = np.full((1000, 2560, 3), 255, np.uint8)
            question = ExamQuestion('3', '多选题', '完整题干', line('3【多选题】完整题干', 100, 100 + shift, height=24))
            words = [question.start]
            choices = []
            text = '末尾问句?"等内容' if closing_quote else '末尾问句?等内容'
            for index, letter in enumerate('AB'):
                cy = (230 if index == 0 else 340) + shift
                bounds = (100, (200 if index == 0 else 300) + shift, 1902, (280 if index == 0 else 420) + shift)
                control = (110, cy - 18, 146, cy + 18)
                cv2.rectangle(image, control[:2], control[2:], (225, 225, 225), 2)
                if index == 1:
                    cv2.putText(image, 'LONG QUOTED TEXT', (170, cy - 2), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
                    cv2.putText(image, 'FINAL QUOTE END', (170, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
                    words.extend([line('第一行引述', 170, cy - 14), line(text, 170, cy + 16)])
                else:
                    cv2.putText(image, 'OTHER OPTION', (170, cy - 2), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
                    words.append(line('另一普通选项', 170, cy - 14))
                choices.append(dict(letter=letter, bounds=bounds, control_bounds=control,
                    selected=False, offscreen=False))
            group = dict(number='3', kind='多选题', key='question405801825',
                bounds=(100, 100 + shift, 1902, 470 + shift),
                stem_bounds=(100, 100 + shift, 1902, 150 + shift),
                type_bounds=(100, 100 + shift, 240, 124 + shift),
                option_bounds=(100, 160 + shift, 1902, 440 + shift), choices=choices)
            view = PageView(2560, 1000, words, exam=ExamPage(detected=True, questions=[question]))
            return image, view, group
        cache = {}
        first = apply(wide(), cache)
        second = apply(wide(shift=200, closing_quote=False), cache)
        self.assertTrue(first.complete and second.complete)
        self.assertEqual(first.options[1].text, second.options[1].text)
        self.assertEqual(question_identity(first), question_identity(second))
        self.assertEqual(len(cache), 1)

    def test_cache_capacity_is_bounded_and_separate_exam_cache_does_not_inherit_text(self):
        cache = {('old', str(index), 'digest'): 'old text' for index in range(256)}
        apply(fixture(), cache)
        self.assertEqual(len(cache), 256)
        self.assertNotIn(('old', '0', 'digest'), cache)
        other_exam_cache = {}
        current = apply(fixture(closing_quote=False), other_exam_cache)
        self.assertNotIn('问句?"等', current.options[1].text)
        self.assertEqual(len(other_exam_cache), 1)


if __name__ == '__main__': unittest.main()
