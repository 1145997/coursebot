"""OCR 提速的像素、生命周期和取消边界；不操作桌面或加载真实模型。"""
import threading
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.ocr import OcrError, TextOCR


def fake_ocr():
    ocr = TextOCR.__new__(TextOCR)
    ocr._ensure = Mock()
    ocr._lock = threading.RLock()
    ocr.max_width = 2400
    ocr.last_diagnostics = {}
    ocr.check_stop = None
    ocr._line = Mock(return_value=([[[], '原始选项', .95]], None))
    return ocr


class OCRPerformanceTests(unittest.TestCase):
    def test_single_tile_error_retries_original_tiles_once(self):
        ocr = fake_ocr()
        box = [[10, 10], [100, 10], [100, 34], [10, 34]]
        ocr._full = Mock(side_effect=[RuntimeError('wide engine'),
            ([[box, '原分块恢复', .99]], None), ([[box, '原分块恢复', .99]], None)])
        ocr._ink_height = Mock(return_value=24)
        lines = ocr.full(np.zeros((1528, 2560, 3), np.uint8))
        self.assertEqual([c.args[0].shape[1] for c in ocr._full.call_args_list], [2560, 2400, 2400])
        self.assertTrue(lines)
        self.assertEqual(ocr.last_diagnostics['single_tile_fallback'], 'error')

    def test_single_tile_empty_nonblank_retries_original_tiles_after_enhancement(self):
        ocr = fake_ocr()
        image = np.zeros((1528, 2560, 3), np.uint8)
        image[20:50, 20:500] = 255
        box = [[10, 10], [100, 10], [100, 34], [10, 34]]
        ocr._full = Mock(side_effect=[(None, None), (None, None),
            ([[box, '恢复', .99]], None), ([[box, '恢复', .99]], None)])
        ocr._ink_height = Mock(return_value=24)
        self.assertTrue(ocr.full(image))
        self.assertEqual(ocr._full.call_count, 4)
        self.assertEqual(ocr.last_diagnostics['single_tile_fallback'], 'empty')

    def test_original_tiles_failure_remains_error_and_never_loops(self):
        ocr = fake_ocr()
        ocr._full = Mock(side_effect=RuntimeError('engine failure'))
        with self.assertRaises(OcrError):
            ocr.full(np.zeros((1528, 2560, 3), np.uint8))
        self.assertEqual(ocr._full.call_count, 2)

    def test_stop_before_fallback_is_propagated(self):
        ocr = fake_ocr()
        ocr._full = Mock(side_effect=RuntimeError('wide engine'))
        ocr.check_stop = Mock(side_effect=[None, InterruptedError('stop')])
        with self.assertRaises(InterruptedError):
            ocr.full(np.zeros((1528, 2560, 3), np.uint8))
        ocr._full.assert_called_once()

    def test_slightly_wide_window_keeps_every_original_pixel_in_one_tile(self):
        ocr = fake_ocr()
        image = np.zeros((1528, 2560, 3), np.uint8)
        image[10:30, 2500:2550] = 150
        box = [[2500, 10], [2550, 10], [2550, 34], [2500, 34]]
        ocr._full = Mock(return_value=([[box, '提交', .99]], None))
        ocr._ink_height = Mock(return_value=24)
        lines = ocr.full(image)
        ocr._full.assert_called_once()
        np.testing.assert_array_equal(ocr._full.call_args.args[0], image)
        self.assertEqual((lines[0].x0, lines[0].x1), (2500, 2550))
        self.assertEqual(ocr.last_diagnostics['tiles'], 1)

    def test_large_or_tall_images_keep_original_overlapping_tiles(self):
        for height, width, expected in [(1528, 2657, 2), (1601, 2560, 4),
                                         (1918, 2880, 4), (200, 2560, 2)]:
            with self.subTest(size=(width, height)):
                ocr = fake_ocr()
                ocr._full = Mock(return_value=(None, None))
                ocr.full(np.zeros((height, width, 3), np.uint8))
                self.assertEqual(ocr._full.call_count, expected)
                self.assertTrue(all(c.args[0].shape[1] == 2400
                                    for c in ocr._full.call_args_list))

    def test_single_tile_range_includes_exact_overlap_boundary(self):
        ocr = fake_ocr()
        ocr._full = Mock(return_value=(None, None))
        ocr.full(np.zeros((1600, 2656, 3), np.uint8))
        ocr._full.assert_called_once()
        self.assertEqual(ocr._full.call_args.args[0].shape, (1600, 2656, 3))

    def test_line_cache_matches_pixels_including_noncontiguous_views(self):
        ocr = fake_ocr()
        image = np.arange(40 * 120 * 3, dtype=np.uint8).reshape(40, 120, 3)
        crop = image[:, ::2]
        with ocr.line_cache_scope():
            self.assertEqual(ocr.line(crop), '原始选项')
            self.assertEqual(ocr.line(crop.copy()), '原始选项')
        ocr._line.assert_called_once()
        self.assertEqual(ocr.last_diagnostics['line_cache_hits'], 1)

    def test_line_cache_uses_final_resized_pixels(self):
        ocr = fake_ocr()
        crop = np.arange(24 * 100 * 3, dtype=np.uint8).reshape(24, 100, 3)
        resized = cv2.resize(crop, (200, 48), interpolation=cv2.INTER_CUBIC)
        with ocr.line_cache_scope():
            ocr.line(crop)
            ocr.line(resized)
        ocr._line.assert_called_once()

    def test_pixel_shape_and_dtype_changes_each_require_fresh_recognition(self):
        ocr = fake_ocr()
        crop = np.zeros((40, 80, 3), np.uint8)
        changed = crop.copy()
        changed[10, 10, 0] = 1
        with ocr.line_cache_scope():
            for candidate in [crop, changed, crop.reshape(80, 40, 3), crop.view(np.int8)]:
                ocr.line(candidate)
        self.assertEqual(ocr._line.call_count, 4)

    def test_cache_is_never_shared_between_scans_or_outside_scope(self):
        ocr = fake_ocr()
        crop = np.zeros((40, 80, 3), np.uint8)
        for _ in range(2):
            with ocr.line_cache_scope():
                ocr.line(crop)
                with ocr.line_cache_scope():
                    ocr.line(crop)
        ocr.line(crop)
        ocr.line(crop)
        self.assertEqual(ocr._line.call_count, 4)

    def test_exception_releases_scope_cache(self):
        ocr = fake_ocr()
        crop = np.zeros((40, 80, 3), np.uint8)
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            with ocr.line_cache_scope():
                ocr.line(crop)
                raise RuntimeError('interrupted')
        with ocr.line_cache_scope():
            ocr.line(crop)
        self.assertEqual(ocr._line.call_count, 2)

    def test_other_thread_does_not_reuse_or_release_current_scan_cache(self):
        ocr = fake_ocr()
        crop = np.zeros((40, 80, 3), np.uint8)
        result = []

        def read_other_thread():
            with ocr.line_cache_scope():
                result.append(ocr.line(crop))

        with ocr.line_cache_scope():
            ocr.line(crop)
            thread = threading.Thread(target=read_other_thread)
            thread.start()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            ocr.line(crop)
        self.assertEqual(result, ['原始选项'])
        self.assertEqual(ocr._line.call_count, 2)

    def test_stop_is_checked_even_when_pixels_hit_cache(self):
        ocr = fake_ocr()
        crop = np.zeros((40, 80, 3), np.uint8)
        with ocr.line_cache_scope():
            ocr.line(crop)
            ocr.check_stop = Mock(side_effect=InterruptedError('stop'))
            with self.assertRaises(InterruptedError):
                ocr.line(crop)
        ocr._line.assert_called_once()

    def test_stop_between_original_and_enhanced_read_is_not_swallowed(self):
        ocr = fake_ocr()
        crop = np.arange(40 * 80 * 3, dtype=np.uint8).reshape(40, 80, 3)
        ocr._line = Mock(return_value=([[[], '短选项', .6]], None))
        ocr.check_stop = Mock(side_effect=[None, None, InterruptedError('stop')])
        with self.assertRaises(InterruptedError):
            ocr.line(crop)
        ocr._line.assert_called_once()

    def test_failed_or_empty_line_reads_are_not_cached(self):
        ocr = fake_ocr()
        ocr._line = Mock(side_effect=[RuntimeError('temporary'),
                                      ([[[], '恢复识别', .95]], None)])
        crop = np.zeros((40, 80, 3), np.uint8)
        with ocr.line_cache_scope():
            self.assertEqual(ocr.line(crop), '')
            self.assertEqual(ocr.line(crop), '恢复识别')
        self.assertEqual(ocr._line.call_count, 2)

    def test_cache_is_bounded_and_eviction_only_triggers_fresh_recognition(self):
        ocr = fake_ocr()
        original = np.zeros((40, 80, 3), np.uint8)
        with ocr.line_cache_scope():
            for value in range(129):
                ocr.line(np.full((40, 80, 3), value, np.uint8))
            self.assertEqual(len(ocr._line_cache_state.cache), 128)
            self.assertEqual(ocr.line(original), '原始选项')
        self.assertEqual(ocr._line.call_count, 130)

    def test_cache_pixel_memory_is_bounded(self):
        ocr = fake_ocr()
        with ocr.line_cache_scope():
            for value in range(100):
                ocr.line(np.full((100, 300, 3), value, np.uint8))
            self.assertLessEqual(sum(len(key[2]) for key in ocr._line_cache_state.cache),
                                 8 * 1024 * 1024)
            ocr.line(np.zeros((100, 300, 3), np.uint8))
        self.assertEqual(ocr._line.call_count, 101)

    def test_cache_keeps_final_enhanced_text_without_changing_input(self):
        ocr = fake_ocr()
        crop = np.arange(40 * 80 * 3, dtype=np.uint8).reshape(40, 80, 3)
        original = crop.copy()
        ocr._line = Mock(side_effect=[([[[], '弱识别', .4]], None),
                                      ([[[], '补读选项', .95]], None)])
        with ocr.line_cache_scope():
            self.assertEqual(ocr.line(crop), '补读选项')
            self.assertEqual(ocr.line(crop.copy()), '补读选项')
        self.assertEqual(ocr._line.call_count, 2)
        np.testing.assert_array_equal(crop, original)


if __name__ == '__main__':
    unittest.main()
