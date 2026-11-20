"""弹题缺项须从实际像素恢复完整字母和正文。"""
import unittest
from unittest.mock import Mock

import numpy as np

from coursebot.ocr import OcrLine
from coursebot.vision import analyze_page


def line(text, x0, y0, x1, y1):
    return OcrLine(text, .99, x0, y0, x1, y1)


def full_lines(letters='BCD', kind='单选题'):
    values = {'A': '1', 'B': '2~3', 'C': '4~5', 'D': '完整的较长正文'}
    result = [line(kind, 290, 529, 376, 562),
              line('请按实际题面选择一个选项', 358, 596, 800, 621)]
    for index, letter in enumerate('ABCD'):
        if letter in letters:
            y = 692+index*92
            result.append(line(letter+'、'+values[letter], 413, y,
                               790 if letter == 'D' else 500, y+24))
    result.append(line('提交', 1619, 1260, 1669, 1290))
    return result


def local(text, y=692, x0=413, x1=471):
    # 实际现有窄列的原图原点为 (257, 562)，只测试坐标还原。
    return line(text, x0-257, y-562, x1-257, y+24-562)


class PopupChoiceGapRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1528, 2560, 3), np.uint8)

    def test_three_options_missing_a_trigger_one_read_of_actual_a_and_numeric_body(self):
        reader = Mock(return_value=[local('A、1'), local('D、被截断', 968, x1=620)])
        found = analyze_page(self.image, full_lines(), popup_reader=reader).quiz
        self.assertEqual([(o.letter, o.text) for o in found.options],
                         [('A', '1'), ('B', '2~3'), ('C', '4~5'), ('D', '完整的较长正文')])
        self.assertEqual((found.options[0].line.x0, found.options[0].line.y0), (413, 692))
        reader.assert_called_once()
        crop = reader.call_args.args[0]
        self.assertTrue(np.shares_memory(self.image, crop))
        self.assertEqual(crop.shape, (693, 363, 3))

    def test_missing_middle_letter_is_recovered_only_from_explicit_local_letter_and_body(self):
        for kind in ('单选题', '多选题'):
            with self.subTest(kind=kind):
                reader = Mock(return_value=[local('B、2~3', 784, x1=500)])
                found = analyze_page(self.image, full_lines('ACD', kind), popup_reader=reader).quiz
                self.assertEqual([o.letter for o in found.options], list('ABCD'))
                self.assertEqual(found.options[1].text, '2~3')
                self.assertEqual(found.kind, kind)
                reader.assert_called_once()

    def test_no_actual_missing_option_keeps_the_gap_and_does_not_loop(self):
        for focused in ([], [local('A')], [local('1')], [local('别处的正文')]):
            with self.subTest(focused=focused):
                reader = Mock(return_value=focused)
                found = analyze_page(self.image, full_lines(), popup_reader=reader).quiz
                self.assertEqual([o.letter for o in found.options], list('BCD'))
                reader.assert_called_once()

    def test_dark_popup_recovers_letter_from_isolated_white_text_in_wider_crop(self):
        lines = full_lines('ABD')
        self.image[:] = 45
        for option in lines[2:-1]:
            self.image[option.y0+5:option.y0+12, option.x0:option.x0+45] = 238
        reader = Mock(side_effect=[
            [local('C、裁切正文', 876, x1=620)],
            [local('C、完整正文', 876, x1=641), local('D、错误改写', 968)],
        ])
        found = analyze_page(self.image, lines, popup_reader=reader).quiz
        self.assertEqual([(o.letter, o.text) for o in found.options], [
            ('A', '1'), ('B', '2~3'), ('C', '完整正文'), ('D', '完整的较长正文'),
        ])
        narrow, isolated = [call.args[0] for call in reader.call_args_list]
        self.assertGreater(isolated.shape[1], narrow.shape[1])
        self.assertEqual(isolated[0, 0, 0], 255)
        self.assertEqual(isolated[692+5-562, 413-257, 0], 17)

    def test_white_text_recovery_rejects_wrong_row_column_duplicate_and_trailing_letter(self):
        lines = full_lines('ABD')
        for option in lines[2:-1]:
            self.image[option.y0+5:option.y0+12, option.x0:option.x0+45] = 238
        for enhanced in (
            [local('C、错误行', 651)],
            [local('C、错误列', 876, x0=550, x1=615)],
            [local('C、重叠甲', 876), local('C、重叠乙', 876)],
            [local('E、尾部误识别', 1060)],
        ):
            with self.subTest(enhanced=enhanced):
                reader = Mock(side_effect=[[], enhanced])
                found = analyze_page(self.image, lines, popup_reader=reader).quiz
                self.assertEqual([o.letter for o in found.options], list('ABD'))
                self.assertEqual(reader.call_count, 2)

    def test_cropped_or_outside_missing_option_is_not_accepted(self):
        for option in [local('A、截断正文', x1=620), local('A、1', x0=257),
                       local('A、1', y=562), local('A、1', y=1240)]:
            with self.subTest(option=option):
                reader = Mock(return_value=[option])
                found = analyze_page(self.image, full_lines(), popup_reader=reader).quiz
                self.assertEqual([o.letter for o in found.options], list('BCD'))
                reader.assert_called_once()

    def test_existing_complete_option_is_not_replaced_by_focused_partial_text(self):
        reader = Mock(return_value=[local('A、1'), local('B、错误改写', 784, x1=600),
                                    local('D、短正文', 968, x1=600)])
        found = analyze_page(self.image, full_lines(), popup_reader=reader).quiz
        self.assertEqual(found.options[1].text, '2~3')
        self.assertEqual(found.options[-1].text, '完整的较长正文')

    def test_already_contiguous_variable_option_counts_do_not_add_focused_ocr(self):
        for letters in ('AB', 'ABC', 'ABCD'):
            with self.subTest(letters=letters):
                reader = Mock(return_value=[local('D、不得补造', 968, x1=600)])
                found = analyze_page(self.image, full_lines(letters), popup_reader=reader).quiz
                self.assertEqual([o.letter for o in found.options], list(letters))
                reader.assert_not_called()

    def test_no_exact_popup_marker_or_no_submit_does_not_start_a_focused_read(self):
        for omitted in ('marker', 'submit'):
            with self.subTest(omitted=omitted):
                lines = full_lines()
                if omitted == 'marker': lines.pop(0)
                else: lines.pop()
                reader = Mock(return_value=[local('A、1')])
                analyze_page(self.image, lines, popup_reader=reader)
                reader.assert_not_called()

    def test_absent_reader_preserves_incomplete_letters_for_existing_stop_guard(self):
        found = analyze_page(self.image, full_lines()).quiz
        self.assertEqual([o.letter for o in found.options], list('BCD'))
        self.assertEqual([o.text for o in found.options], ['2~3', '4~5', '完整的较长正文'])


if __name__ == '__main__':
    unittest.main()
