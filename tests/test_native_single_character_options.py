"""完整原生选项 ROI 的单汉字补读；普通 OCR 和判断标签契约不变。"""
import unittest
from unittest.mock import Mock

import numpy as np

from coursebot.ocr import OcrLine
from coursebot.vision import apply_native_exam_controls
from test_native_short_options import fake_ocr, ink_crop, native_view, raw


class SingleCharacterOCRTests(unittest.TestCase):
    def test_actual_decoded_han_character_requires_original_and_enhanced_agreement(self):
        for text in ('水', '火', '干', '甲', '乙'):
            with self.subTest(text=text):
                ocr = fake_ocr(raw(text, .499), raw(text, .498))
                self.assertEqual(ocr.short_option(ink_crop()), text)
                self.assertEqual(ocr._line.call_count, 2)

    def test_low_confidence_different_characters_and_non_han_are_rejected(self):
        cases = [(raw('水', .449), raw('水', .499)),
                 (raw('水', .499), raw('水', .449)),
                 (raw('水', .499), raw('火', .499)),
                 (raw('水', float('nan')), raw('水', .499))]
        cases += [(raw(text, .99), raw(text, .99)) for text in ('清水', 'A', '1', '√', '')]
        for responses in cases:
            with self.subTest(responses=responses):
                self.assertEqual(fake_ocr(*responses).short_option(ink_crop()), '')

    def test_blank_touching_sparse_or_wide_foreground_is_not_read(self):
        original = ink_crop(); blank = np.full_like(original, 255)
        sparse = blank.copy(); sparse[25, 35] = 0
        wide = blank.copy(); wide[:, :70] = original[:, :70]; wide[:, 70:] = original[:, :70]
        for crop in (blank, sparse, wide, original[:, 35:57], original[23:44]):
            with self.subTest(shape=crop.shape):
                ocr = fake_ocr(raw('水'), raw('水'))
                self.assertEqual(ocr.short_option(crop), '')
                ocr._line.assert_not_called()

    def test_stops_before_read_and_between_inferences_are_preserved(self):
        ocr = fake_ocr(raw('水'), raw('水'))
        ocr.check_stop = Mock(side_effect=[None, None, InterruptedError('stop')])
        with self.assertRaises(InterruptedError):
            ocr.short_option(ink_crop())
        ocr._line.assert_called_once()

    def test_standard_line_numeric_threshold_and_judgment_whitelist_are_unchanged(self):
        self.assertEqual(fake_ocr(raw('水', .499), raw('水', .499)).line(ink_crop()), '')
        self.assertEqual(fake_ocr(raw('4', .28), raw('4', .28)).line(ink_crop()), '4')
        self.assertEqual(fake_ocr(raw('水', .499), raw('水', .499)).short_label(ink_crop()), '')
        self.assertEqual(fake_ocr(raw('错', .499), raw('错', .499)).short_label(ink_crop()), '错')

    def test_small_single_han_option_requires_three_low_confidence_agreeing_reads(self):
        # 15px 小字单汉字有效读数可能只有 .31--.46；须原图/增强/留白与放大通道一致。
        accepted = fake_ocr(raw('镉', .32), raw('镉', .28), raw('镉', .31),
                            raw('镉', .33), raw('镉', .29), raw('镉', .20))
        self.assertEqual(accepted.short_option(ink_crop()), '镉')
        self.assertEqual(accepted._line.call_count, 6)
        only_two_strong = fake_ocr(raw('镉', .32), raw('镉', .28), raw('镉', .31),
                                   raw('镉', .29), raw('镉', .28), raw('镉', .20))
        self.assertEqual(only_two_strong.short_option(ink_crop()), '')
        too_weak = fake_ocr(raw('镉', .29), raw('镉', .29), raw('镉', .29),
                            raw('镉', .29), raw('镉', .29), raw('镉', .29))
        self.assertEqual(too_weak.short_option(ink_crop()), '')

    def test_small_single_han_option_rejects_any_conflicting_or_non_han_rescue_read(self):
        conflicting = fake_ocr(raw('镉', .32), raw('镉', .32), raw('铜', .49))
        self.assertEqual(conflicting.short_option(ink_crop()), '')
        self.assertEqual(conflicting._line.call_count, 3)
        non_han = fake_ocr(raw('镉', .32), raw('镉', .32), raw('A', .49))
        self.assertEqual(non_han.short_option(ink_crop()), '')


class NativeSingleCharacterMergeTests(unittest.TestCase):
    def test_short_actual_option_texts_are_not_inferred_from_letter_or_order(self):
        for values in (('水', '火'), ('火', '水')):
            with self.subTest(values=values):
                image, view, group = native_view('单选题')
                ocr = fake_ocr(*(raw(value) for value in values for _ in range(2)))
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=ocr.short_option)
                q = view.exam.questions[0]
                self.assertTrue(q.complete)
                self.assertEqual([o.text for o in q.options], list(values))
                self.assertEqual([o.letter for o in q.options], ['A', 'B'])
                self.assertTrue(all(o.selected is False for o in q.options))

    def test_missing_short_reader_or_disagreement_keeps_question_incomplete(self):
        for reader in (None, fake_ocr(raw('水'), raw('火'), raw('火'), raw('水')).short_option):
            with self.subTest(reader=reader):
                image, view, group = native_view('多选题')
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=reader)
                self.assertFalse(view.exam.questions[0].complete)
                self.assertEqual([o.text for o in view.exam.questions[0].options], ['', ''])

    def test_low_confidence_small_han_options_complete_after_consensus(self):
        image, view, group = native_view('单选题')
        # 第一项高置信双读，第二项按 15px 小字低分共识通道补读。
        ocr = fake_ocr(raw('水', .499), raw('水', .498),
                       raw('火', .32), raw('火', .28), raw('火', .31),
                       raw('火', .33), raw('火', .29), raw('火', .20))
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                   short_option_reader=ocr.short_option)
        q = view.exam.questions[0]
        self.assertTrue(q.complete)
        self.assertEqual([o.text for o in q.options], ['水', '火'])

    def test_incomplete_question_geometry_never_uses_lower_score_reader(self):
        for change in ('top', 'bottom', 'left', 'right', 'stem', 'offscreen', 'last_offscreen'):
            with self.subTest(change=change):
                image, view, group = native_view('单选题')
                if change == 'top': group['bounds'] = (100, -1, 1000, 460)
                elif change == 'bottom': group['bounds'] = (100, 200, 1000, 1100)
                elif change == 'left': group['bounds'] = (-1, 200, 1000, 460)
                elif change == 'right': group['bounds'] = (100, 200, 1500, 460)
                elif change == 'stem': group['stem_bounds'] = None
                else: group['choices'][int(change == 'last_offscreen')]['offscreen'] = True
                reader = Mock(return_value='水')
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=reader)
                reader.assert_not_called()
                self.assertFalse(view.exam.questions[0].complete)

    def test_existing_words_and_judgment_options_do_not_use_generic_short_reader(self):
        for kind in ('单选题', '多选题', '判断题'):
            with self.subTest(kind=kind):
                image, view, group = native_view(kind)
                view.lines = [OcrLine('水', .99, 180, 300, 202, 325),
                              OcrLine('火', .99, 180, 380, 202, 405)]
                reader = Mock(return_value='不应采用')
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_option_reader=reader)
                reader.assert_not_called()
                self.assertEqual([o.text for o in view.exam.questions[0].options], ['水', '火'])

    def test_foreground_clipped_at_native_text_boundary_does_not_fabricate_a_character(self):
        image, view, group = native_view('单选题')
        # 实际文字前景触及控件后的裁剪边界，不允许用单字低分通道补全。
        group['choices'][0]['control_bounds'] = (150, 290, 183, 335)
        ocr = fake_ocr(raw('火'), raw('火'))
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                   short_option_reader=ocr.short_option)
        self.assertFalse(view.exam.questions[0].complete)
        self.assertEqual(view.exam.questions[0].options[0].text, '')


if __name__ == '__main__':
    unittest.main()
