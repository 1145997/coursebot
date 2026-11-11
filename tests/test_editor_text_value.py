"""编辑器像素只读核验：明确空白、完整短单行和不确定状态不得混淆。"""
import threading
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.ocr import TextOCR


def blank():
    return np.full((86, 1231, 3), 255, np.uint8)


def rendered(text='SAFE  TEXT', *, color=(40, 40, 40), y=28):
    image = blank()
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .6,
                color, 1, cv2.LINE_AA)
    return image


def subpixel_rendered():
    image=blank()
    # 明确构造 1px RGB 子像素偏移；不额外叠加宽范围灰度模糊光晕。
    cv2.putText(image,'SAFE  TEXT',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(40,40,40),2,cv2.LINE_8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    shifted_left = np.full_like(gray,255); shifted_left[:,:-1] = gray[:,1:]
    shifted_right = np.full_like(gray,255); shifted_right[:,1:] = gray[:,:-1]
    return np.stack((shifted_left,gray,shifted_right),axis=2)


def response(text, confidence=.99):
    # 当前 RapidOCR 的额外 0 分母项；参数使用换算后的逐字均值。
    score = confidence*len(text)/(len(text)+1) if text else 0
    return ([[[], text, score]], None)


def reader(*responses):
    ocr = TextOCR.__new__(TextOCR)
    ocr._ensure = Mock()
    ocr._lock = threading.RLock()
    ocr._line = Mock(side_effect=list(responses))
    ocr.check_stop = None
    return ocr


class EditorTextValueTests(unittest.TestCase):
    def test_plain_white_is_empty_without_loading_or_calling_ocr(self):
        ocr = reader()
        self.assertEqual(ocr.editor_value(blank()), '')
        ocr._ensure.assert_not_called(); ocr._line.assert_not_called()

    def test_matching_light_rounded_corners_do_not_hide_real_empty_editor(self):
        image = blank()
        corner = np.full((5, 5, 3), 255, np.uint8)
        corner[0, 0] = (254, 252, 251)
        corner[0, 1] = corner[1, 0] = (246, 238, 231)
        corner[0, 2] = corner[2, 0] = (248, 242, 236)
        corner[1, 1] = (250, 245, 241)
        corner[0, 3] = corner[3, 0] = 250
        corner[0, 4] = corner[4, 0] = 254
        image[:5, :5] = corner; image[:5, -5:] = corner[:, ::-1]
        image[-5:, :5] = corner[::-1]; image[-5:, -5:] = corner[::-1, ::-1]
        ocr = reader()
        self.assertEqual(ocr.editor_value(image), '')
        ocr._line.assert_not_called()
        image[1, 0] = 0
        self.assertIsNone(ocr.editor_value(image))

    def test_single_solid_thin_caret_near_left_origin_can_be_ignored(self):
        for width in (1, 2):
            image = blank(); image[10:34, 8:8+width] = 30
            ocr = reader()
            self.assertEqual(ocr.editor_value(image), '')
            ocr._line.assert_not_called()

    def test_other_thin_marks_or_multiple_carets_are_not_empty(self):
        for change in ('far', 'short', 'wide', 'two', 'horizontal'):
            image = blank()
            if change == 'far': image[10:34, 200:201] = 0
            elif change == 'short': image[10:18, 8:9] = 0
            elif change == 'wide': image[10:34, 8:11] = 0
            elif change == 'two': image[10:34, 8:9] = image[10:34, 16:17] = 0
            else: image[20:21, 8:32] = 0
            with self.subTest(change=change):
                self.assertIsNone(reader((None, None)).editor_value(image))

    def test_short_single_line_preserves_raw_internal_spaces_and_fullwidth_characters(self):
        for value in ('SAFE  TEXT', 'SAFE TEXT', 'ＳAFE  TEXT', 'SAFE\u3000TEXT'):
            with self.subTest(value=value):
                ocr = reader(response(value), response(value))
                original = rendered().copy(); untouched = original.copy()
                self.assertEqual(ocr.editor_value(original), value)
                np.testing.assert_array_equal(original, untouched)
                self.assertEqual(ocr._line.call_count, 2)

    def test_local_balanced_subpixel_black_text_keeps_original_pixels_and_caret(self):
        image=subpixel_rendered()
        image[10:40,160:162] = 30
        for candidate in (image,image[:,:,::-1].copy()):
            with self.subTest(channel_order=candidate[20,12].tolist()):
                ocr=reader(response('SAFE  TEXT'),response('SAFE  TEXT'))
                original=candidate.copy()
                self.assertEqual(ocr.editor_value(candidate),'SAFE  TEXT')
                np.testing.assert_array_equal(candidate,original)
                patch=ocr._line.call_args_list[0].args[0]
                self.assertTrue(np.any(patch.max(axis=2)-patch.min(axis=2)>16))
                # 实际竖线仍在完整推理图中；只改变颜色验证，不擦掉 caret 或改字。
                mask=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)<100
                _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
                self.assertTrue(any(s[cv2.CC_STAT_WIDTH]<=3 and s[cv2.CC_STAT_HEIGHT]>=28 for s in stats[1:]))

    def test_colored_fonts_cannot_borrow_opposite_fringe_from_another_component(self):
        for color in ((0,0,90),(90,0,0),(0,90,0),(0,0,200)):
            ocr=reader(response('SAFE  TEXT'),response('SAFE  TEXT'))
            self.assertIsNone(ocr.editor_value(rendered(color=color)))
            ocr._line.assert_not_called()
        mixed=rendered('RED',color=(0,0,90))
        cv2.putText(mixed,'BLUE',(100,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(90,0,0),1,cv2.LINE_AA)
        ocr=reader(response('RED BLUE'),response('RED BLUE'))
        self.assertIsNone(ocr.editor_value(mixed));ocr._line.assert_not_called()

    def test_wide_color_halos_and_remote_colored_specks_stay_unknown(self):
        gray=cv2.cvtColor(rendered(),cv2.COLOR_BGR2GRAY)
        shifted=np.full_like(gray,255);shifted[:,4:]=gray[:,:-4]
        halo=np.stack((shifted,gray,gray),axis=2)
        speck=subpixel_rendered();speck[60,300]=(0,0,180)
        for image in (halo,speck):
            ocr=reader(response('SAFE  TEXT'),response('SAFE  TEXT'))
            self.assertIsNone(ocr.editor_value(image));ocr._line.assert_not_called()

    def test_subpixel_path_keeps_strict_dual_read_whitespace_confidence_and_crop_guards(self):
        for responses in [(response('SAFE TEXT'),response('SAFE  TEXT')),
                          (response('SAFE  TEXT',.89),response('SAFE  TEXT')),
                          ((None,None),)]:
            self.assertIsNone(reader(*responses).editor_value(subpixel_rendered()))
        clipped=subpixel_rendered();clipped[16:25,0:2]=30
        ocr=reader(response('SAFE  TEXT'),response('SAFE  TEXT'))
        self.assertIsNone(ocr.editor_value(clipped));ocr._line.assert_not_called()

    def test_high_confidence_single_and_two_character_values_use_decoder_calibration(self):
        for value, image in [('水', rendered('H')), ('根部', rendered('AB'))]:
            with self.subTest(value=value):
                self.assertEqual(reader(response(value), response(value)).editor_value(image), value)
                self.assertIsNone(reader(response(value, .89), response(value)).editor_value(image))

    def test_empty_ocr_and_disagreement_are_unknown_never_empty_values(self):
        cases = [((None, None),), (response(''),),
                 (response('SAFE  TEXT'), response('SAFE TEXT')),
                 (response('SAFE TEXT'), response('safe text')),
                 (response('SAFE TEXT'), (None, None))]
        for responses in cases:
            with self.subTest(responses=responses):
                self.assertIsNone(reader(*responses).editor_value(rendered()))

    def test_low_nonfinite_or_invalid_confidences_are_unknown(self):
        for score in (.1, float('nan'), float('inf'), -1, 1.1):
            with self.subTest(score=score):
                raw = ([[[], 'SAFE TEXT', score]], None)
                self.assertIsNone(reader(raw, raw).editor_value(rendered()))

    def test_control_characters_outer_whitespace_and_long_values_are_not_normalized_away(self):
        for value in (' SAFE', 'SAFE ', 'SA\nFE', 'SA\tFE', 'SA\u200bFE', 'A'*65):
            with self.subTest(value=value):
                self.assertIsNone(reader(response(value), response(value)).editor_value(rendered()))

    def test_second_line_including_a_tiny_tail_mark_is_rejected_before_ocr(self):
        images = []
        multiline = rendered('LINE ONE', y=26)
        cv2.putText(multiline, 'LINE TWO', (10, 56), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1)
        images.append(multiline)
        tiny = rendered(); tiny[52:55, 16] = 0; images.append(tiny)
        for image in images:
            ocr = reader(response('LINE ONE'), response('LINE ONE'))
            self.assertIsNone(ocr.editor_value(image)); ocr._line.assert_not_called()

    def test_touching_any_boundary_or_a_wrapped_edge_is_not_accepted(self):
        for edge in ('left', 'right', 'top', 'bottom'):
            image = rendered()
            if edge == 'left': image[14:28, :2] = 0
            elif edge == 'right': image[14:28, -2:] = 0
            elif edge == 'top': image[:2, 10:20] = 0
            else: image[-2:, 10:20] = 0
            ocr = reader(response('SAFE TEXT'), response('SAFE TEXT'))
            with self.subTest(edge=edge):
                self.assertIsNone(ocr.editor_value(image)); ocr._line.assert_not_called()

    def test_pictures_shading_color_and_faint_nonwhite_pixels_are_not_blank_or_text(self):
        images = [np.full_like(blank(), 245), rendered(color=(252, 252, 252)),
                  rendered(color=(0, 0, 200))]
        block = blank(); block[10:40, 10:110] = 30; images.append(block)
        picture = blank()
        for y in range(10, 42, 8):
            for x in range(10, 106, 8):
                if (x+y)//8 % 2: picture[y:y+8, x:x+8] = 0
        images.append(picture)
        for image in images:
            ocr = reader(response('SAFE TEXT'), response('SAFE TEXT'))
            self.assertIsNone(ocr.editor_value(image)); ocr._line.assert_not_called()

    def test_engine_failure_multiple_results_and_impossible_short_text_are_unknown(self):
        for result in (RuntimeError('unavailable'), ([[]], None),
                       ([[[], 'SAFE', .9], [[], 'TEXT', .9]], None), response('A')):
            with self.subTest(result=result):
                self.assertIsNone(reader(result, result).editor_value(rendered()))

    def test_stop_is_observed_even_on_blank_and_between_both_reads(self):
        ocr = reader(); ocr.check_stop = Mock(side_effect=InterruptedError('stop'))
        with self.assertRaises(InterruptedError): ocr.editor_value(blank())
        ocr = reader(response('SAFE TEXT'), response('SAFE TEXT'))
        ocr.check_stop = Mock(side_effect=[None, None, InterruptedError('stop')])
        with self.assertRaises(InterruptedError): ocr.editor_value(rendered())
        ocr._line.assert_called_once()

    def test_invalid_crop_shapes_and_nonwhite_background_are_unknown(self):
        for image in (None, np.zeros((8, 8, 3), np.uint8), np.zeros((86, 1231, 4), np.uint8),
                      np.ones((86, 1231), np.float32), np.zeros((86, 1231, 3), np.uint8)):
            ocr = reader()
            self.assertIsNone(ocr.editor_value(image)); ocr._line.assert_not_called()


if __name__ == '__main__':
    unittest.main()
