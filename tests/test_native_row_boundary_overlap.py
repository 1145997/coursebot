"""原生选项行的微小取整重叠不能关闭实际单字补读。"""
import unittest
from unittest.mock import Mock

import numpy as np

from coursebot.vision import apply_native_exam_controls
from test_exam_recovery import line, page, question
from test_native_short_options import fake_ocr, ink_crop, raw


def overlapping_native_rows(overlap=1):
    # 实页 q2 的结构：行高 75、相邻行起点相距 74；真圆钮之间不重叠。
    image = np.full((1000, 1400, 3), 255, np.uint8)
    q = question('2', selected='C'); q.complete = False
    view = page([q], total=5)
    choices = []
    for index in range(4):
        start = 252+74*index
        choices.append(dict(letter=chr(65+index), bounds=(100, start, 1000, start+74+overlap),
            control_bounds=(100, start+12, 147, start+63), selected=index == 2, offscreen=False))
    group = dict(number='2', key='question405804204', kind='单选题',
        bounds=(100, 200, 1000, choices[-1]['bounds'][3]), stem_bounds=(111, 200, 1000, 233),
        option_bounds=(100, 252, 1000, choices[-1]['bounds'][3]), choices=choices)
    view.lines = [line(text, 180, choices[index]['bounds'][1]+25)
                  for index, text in enumerate(('化学粉剂', '泡沫', '干粉'))]
    image[477:547, 150:290] = ink_crop()
    return image, view, group


class NativeRowBoundaryOverlapTests(unittest.TestCase):
    def test_observed_one_pixel_row_overlap_recovers_last_single_han_from_its_pixels(self):
        image, view, group = overlapping_native_rows()
        ocr = fake_ocr(raw('水', .499), raw('水', .498))
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                   short_option_reader=ocr.short_option)
        q = view.exam.questions[0]
        self.assertTrue(q.complete)
        self.assertEqual([option.text for option in q.options], ['化学粉剂', '泡沫', '干粉', '水'])
        self.assertEqual([option.selected for option in q.options], [False, False, True, False])
        self.assertEqual(ocr._line.call_count, 2)

    def test_zero_and_two_pixel_boundaries_and_screen_origin_keep_the_same_contract(self):
        for overlap in (0, 2):
            with self.subTest(overlap=overlap):
                image, view, group = overlapping_native_rows(overlap)
                for key in ('bounds', 'stem_bounds', 'option_bounds'):
                    group[key] = tuple(value+(300 if index in (0, 2) else 400)
                                       for index, value in enumerate(group[key]))
                for row in group['choices']:
                    for key in ('bounds', 'control_bounds'):
                        row[key] = tuple(value+(300 if index in (0, 2) else 400)
                                         for index, value in enumerate(row[key]))
                ocr = fake_ocr(raw('水', .499), raw('水', .498))
                apply_native_exam_controls(image, view, [group], left=300, top=400,
                    line_reader=lambda crop: '', short_option_reader=ocr.short_option)
                self.assertTrue(view.exam.questions[0].complete)
                self.assertEqual(view.exam.questions[0].options[-1].text, '水')

    def test_larger_or_cross_control_overlap_does_not_enable_short_reader(self):
        for change in ('three_pixels', 'previous_control'):
            with self.subTest(change=change):
                image, view, group = overlapping_native_rows(3 if change == 'three_pixels' else 1)
                if change == 'previous_control':
                    # 前一圆钮进入当前行；不能当作只有边界取整差。
                    group['choices'][2]['control_bounds'] = (100, 412, 147, 475)
                short = Mock(return_value='不应采用')
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=short)
                short.assert_not_called()
                self.assertFalse(view.exam.questions[0].complete)
                self.assertEqual(view.exam.questions[0].options[-1].text, '')

    def test_clipped_question_or_offscreen_choice_still_blocks_short_reader(self):
        for change in ('question_top', 'question_bottom', 'choice_offscreen', 'stem_overlap'):
            with self.subTest(change=change):
                image, view, group = overlapping_native_rows()
                if change == 'question_top': group['bounds'] = (100, -1, 1000, 549)
                elif change == 'question_bottom': group['bounds'] = (100, 200, 1000, 1001)
                elif change == 'choice_offscreen': group['choices'][-1]['offscreen'] = True
                else:
                    group['stem_bounds'] = (111, 200, 1000, 253)
                    view.lines = [word for word in view.lines if word.text != '化学粉剂']
                    view.lines.append(line('水', 180, 499))
                short = Mock(return_value='不应采用')
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=short)
                short.assert_not_called()
                self.assertFalse(view.exam.questions[0].complete)

    def test_missing_or_disagreeing_pixel_reader_does_not_fabricate_the_last_option(self):
        for short in (None, fake_ocr(raw('水', .499), raw('火', .499)).short_option):
            with self.subTest(short=short):
                image, view, group = overlapping_native_rows()
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=short)
                self.assertFalse(view.exam.questions[0].complete)
                self.assertEqual(view.exam.questions[0].options[-1].text, '')


if __name__ == '__main__':
    unittest.main()
