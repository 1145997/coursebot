"""完整原生短标签须读实际 ROI，拒绝反序猜测、截断与不一致识别。"""
import threading
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.ocr import OcrLine, TextOCR
from coursebot.vision import apply_native_exam_controls
from test_exam_recovery import question, page


def ink_crop():
    crop = np.full((70, 140, 3), 255, np.uint8)
    cv2.line(crop, (35, 23), (56, 43), (60, 60, 60), 2)
    cv2.line(crop, (35, 43), (56, 23), (60, 60, 60), 2)
    cv2.line(crop, (35, 33), (56, 33), (60, 60, 60), 2)
    return crop


def raw(text, score=.49):
    return ([[[], text, str(score)]], None)


def fake_ocr(*responses):
    ocr = TextOCR.__new__(TextOCR)
    ocr._ensure = Mock()
    ocr._lock = threading.RLock()
    ocr.check_stop = None
    ocr._line = Mock(side_effect=list(responses))
    return ocr


def native_view(kind='判断题'):
    q = question('4')
    q.kind = kind
    q.complete = False
    view = page([q], total=4)
    image = np.full((1000, 1400, 3), 255, np.uint8)
    patch = ink_crop()
    image[275:345, 150:290] = patch
    image[355:425, 150:290] = patch
    group = dict(number='4', key='offline-question-4', kind=kind,
        bounds=(100, 200, 1000, 460), stem_bounds=(100, 200, 1000, 235),
        option_bounds=(100, 280, 1000, 430), choices=[
            dict(letter='A', bounds=(100, 275, 1000, 345), control_bounds=(110, 290, 145, 335),
                 selected=False, offscreen=False),
            dict(letter='B', bounds=(100, 355, 1000, 425), control_bounds=(110, 370, 145, 415),
                 selected=False, offscreen=False)])
    return image, view, group


class ShortLabelOCRTests(unittest.TestCase):
    def test_single_character_requires_original_and_enhanced_agreement(self):
        for label in ('对', '错'):
            with self.subTest(label=label):
                ocr = fake_ocr(raw(label, .499), raw(label, .496))
                crop = ink_crop(); original = crop.copy()
                self.assertEqual(ocr.short_label(crop), label)
                self.assertEqual(ocr._line.call_count, 2)
                np.testing.assert_array_equal(crop, original)

    def test_low_score_disagreement_and_other_characters_are_rejected(self):
        cases = [(raw('对', .449), raw('对', .499)),
                 (raw('对', .499), raw('对', .449)),
                 (raw('对', .499), raw('错', .499)),
                 (raw('正确', .99), raw('正确', .99)),
                 (raw('A', .99), raw('A', .99)),
                 (raw('对', float('nan')), raw('对', .499))]
        for responses in cases:
            with self.subTest(responses=responses):
                self.assertEqual(fake_ocr(*responses).short_label(ink_crop()), '')

    def test_low_confidence_judgment_uses_original_pixels_with_two_strong_rereads(self):
        crop = ink_crop()
        ocr = fake_ocr(raw('错', .274), raw('错', .468), raw('错', .472))
        self.assertEqual(ocr.short_label(crop), '错')
        self.assertEqual(ocr._line.call_count, 3)
        padded = ocr._line.call_args_list[1].args[0]
        y, x = np.where(crop[:, :, 0] < 200)
        np.testing.assert_array_equal(padded[7:-7, 10:-10],
                                      crop[y.min():y.max()+1, x.min():x.max()+1])

    def test_low_confidence_judgment_cannot_be_overridden_or_read_with_one_strong_result(self):
        for repeated in [(raw('对'), raw('对')), (raw('错'), raw('错', .449)),
                         (raw('错'), raw('对'))]:
            with self.subTest(repeated=repeated):
                ocr = fake_ocr(raw('错', .274), *repeated)
                self.assertEqual(ocr.short_label(ink_crop()), '')
        tiny_score = fake_ocr(raw('错', .199), raw('错'), raw('错'))
        self.assertEqual(tiny_score.short_label(ink_crop()), '')
        tiny_score._line.assert_called_once()

    def test_blank_sparse_or_multiple_glyph_roi_is_not_read(self):
        blank = np.full((70, 140, 3), 255, np.uint8)
        sparse = blank.copy()
        for x, y in [(30, 20), (50, 20), (30, 40), (50, 40)]:
            sparse[y, x] = 0
        multiple = blank.copy()
        multiple[:, :70] = ink_crop()[:, :70]
        multiple[:, 70:] = ink_crop()[:, :70]
        for crop in [blank, sparse, multiple]:
            with self.subTest(shape=crop.shape):
                ocr = fake_ocr(raw('对'), raw('对'))
                self.assertEqual(ocr.short_label(crop), '')
                ocr._line.assert_not_called()

    def test_clipped_foreground_and_small_crop_are_not_read(self):
        original = ink_crop()
        for crop in [original[:, 35:57], original[23:44], np.zeros((8, 8, 3), np.uint8)]:
            with self.subTest(shape=crop.shape):
                ocr = fake_ocr(raw('对'), raw('对'))
                self.assertEqual(ocr.short_label(crop), '')
                ocr._line.assert_not_called()

    def test_error_or_missing_result_is_not_a_short_label(self):
        for result in [RuntimeError('model unavailable'), (None, None), ([[]], None)]:
            with self.subTest(result=result):
                ocr = fake_ocr(result)
                self.assertEqual(ocr.short_label(ink_crop()), '')

    def test_stop_is_checked_before_read_and_between_two_inferences(self):
        ocr = fake_ocr(raw('对'), raw('对'))
        ocr.check_stop = Mock(side_effect=[None, None, InterruptedError('stop')])
        with self.assertRaises(InterruptedError):
            ocr.short_label(ink_crop())
        ocr._line.assert_called_once()
        ocr = fake_ocr(raw('对'), raw('对'))
        ocr.check_stop = Mock(side_effect=InterruptedError('stop'))
        with self.assertRaises(InterruptedError):
            ocr.short_label(ink_crop())
        ocr._line.assert_not_called()

    def test_existing_line_threshold_and_numeric_logic_are_unchanged(self):
        ocr = fake_ocr(raw('对', .49), raw('对', .49))
        self.assertEqual(ocr.line(ink_crop()), '')
        ocr = fake_ocr(raw('4', .28), raw('4', .28))
        self.assertEqual(ocr.line(ink_crop()), '4')


class NativeShortOptionMergeTests(unittest.TestCase):
    def test_two_visible_labels_complete_judgment_after_a_low_confidence_single_glyph(self):
        image, view, group = native_view()
        ocr = fake_ocr(raw('对'), raw('对'), raw('错', .274), raw('错', .468), raw('错', .472))
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                   short_label_reader=ocr.short_label)
        q = view.exam.questions[0]
        self.assertTrue(q.complete)
        self.assertEqual([(option.letter, option.text, option.selected) for option in q.options],
                         [('A', '对', False), ('B', '错', False)])

    def test_real_reader_output_can_reverse_the_label_order(self):
        image, view, group = native_view()
        ocr = fake_ocr(raw('错'), raw('错'), raw('对'), raw('对'))
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                   short_label_reader=ocr.short_label)
        q = view.exam.questions[0]
        self.assertTrue(q.complete)
        self.assertEqual([(o.letter, o.text) for o in q.options], [('A', '错'), ('B', '对')])
        self.assertEqual([o.control_center for o in q.options], [(127, 312), (127, 392)])
        self.assertTrue(all(o.selected is False for o in q.options))

    def test_without_pixel_reader_empty_labels_remain_incomplete(self):
        image, view, group = native_view()
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '')
        q = view.exam.questions[0]
        self.assertFalse(q.complete)
        self.assertEqual([o.text for o in q.options], ['', ''])

    def test_one_missing_label_or_duplicate_decodes_cannot_complete_question(self):
        for responses in [[raw('对'), raw('对')], [raw('对'), raw('对'), raw('对'), raw('对')]]:
            with self.subTest(responses=len(responses)):
                image, view, group = native_view()
                if len(responses) == 2:
                    image[355:425, 150:290] = 255
                ocr = fake_ocr(*responses)
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_label_reader=ocr.short_label)
                self.assertFalse(view.exam.questions[0].complete)

    def test_offscreen_or_clipped_control_does_not_get_a_fabricated_label(self):
        for change in ['offscreen', 'clipped']:
            with self.subTest(change=change):
                image, view, group = native_view()
                if change == 'offscreen':
                    group['choices'][1]['offscreen'] = True
                else:
                    group['choices'][1]['bounds'] = (100, 990, 1000, 1060)
                reader = Mock(return_value='对')
                apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '',
                                           short_label_reader=reader)
                self.assertFalse(view.exam.questions[0].complete)
                reader.assert_called_once()

    def test_nonjudgment_question_and_existing_words_do_not_use_short_reader(self):
        image, view, group = native_view('多选题')
        reader = Mock(return_value='对')
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '', short_label_reader=reader)
        reader.assert_not_called()
        image, view, group = native_view()
        view.lines = [OcrLine('对', .99, 180, 300, 202, 325),
                      OcrLine('错', .99, 180, 380, 202, 405)]
        apply_native_exam_controls(image, view, [group], line_reader=lambda crop: '', short_label_reader=reader)
        reader.assert_not_called()
        self.assertTrue(view.exam.questions[0].complete)


if __name__ == '__main__':
    unittest.main()
