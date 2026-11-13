"""固定失败短语的两个真实OCR框仅在重复一字的几何重叠时去重。"""
import unittest

from coursebot.vision import detect_quiz, find_popup_result_button, _popup_terminal_failure_lines
from test_exam_recovery import line


WIDTH, HEIGHT = 2560, 1528


def actual_layout(*, result=True):
    lines = [line('单选题', 289, 529, 100, 33),
        line('该情境中的两车碰撞的事故可以通过当事人双方协商解决吗?', 358, 596, 800, 26),
        line('A、可以', 414, 690, 110, 27), line('B、 不可以', 414, 785, 140, 27)]
    if result:
        lines.extend([line('真遗憾,再', 1286, 1260, 121, 30),
                      line('再接再厉!', 1393, 1263, 121, 27),
                      line('继续学习', 1600, 1261, 89, 27)])
    else:
        lines.append(line('提交', 1619, 1260, 51, 30))
    return lines


class PopupOverlappingFeedbackTests(unittest.TestCase):
    def test_initial_real_ab_and_submit_remain_answerable_without_a_result(self):
        lines = actual_layout(result=False)
        quiz = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(quiz.detected); self.assertFalse(quiz.is_result)
        self.assertEqual([option.letter for option in quiz.options], ['A', 'B'])
        self.assertIs(quiz.submit, lines[-1])
        self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))

    def test_observed_fourteen_pixel_overlap_deduplicates_only_one_actual_repeated_character(self):
        lines = actual_layout()
        merged = _popup_terminal_failure_lines(lines)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].text, '真遗憾,再接再厉!')
        self.assertEqual((merged[0].x0, merged[0].y0, merged[0].x1, merged[0].y1), (1286, 1260, 1514, 1290))
        quiz = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(quiz.is_result)
        self.assertEqual(quiz.result_verdict, 'wrong')
        self.assertEqual(quiz.options, [])
        self.assertIs(quiz.next_button, lines[-1])

    def test_unproven_overlap_baseline_direction_or_literal_stays_unknown(self):
        for change in ('no_overlap', 'too_much', 'different_baseline', 'reversed',
                       'wrong_prefix', 'extra_prefix_character', 'wrong_suffix', 'ambiguous'):
            with self.subTest(change=change):
                lines = actual_layout(); first, second = lines[-3], lines[-2]
                if change == 'no_overlap': second.x0 = first.x1; second.x1 = first.x1+121
                elif change == 'too_much': second.x0 = first.x1-30
                elif change == 'different_baseline': second.y0 += 15; second.y1 += 15
                elif change == 'reversed': second.x0 = first.x0-10
                elif change == 'wrong_prefix': first.text = '真遗憾再再'
                elif change == 'extra_prefix_character': first.text = '感到真遗憾,再'
                elif change == 'wrong_suffix': second.text = '再接再励!'
                else: lines.append(line('再接再厉!', 1393, 1263, 121, 27))
                self.assertEqual(_popup_terminal_failure_lines(lines), [])
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)

    def test_body_marker_unique_button_and_no_submit_constraints_are_preserved(self):
        for change in ('sidebar_feedback', 'sidebar_button', 'missing_marker', 'two_buttons', 'submit'):
            with self.subTest(change=change):
                lines = actual_layout()
                if change == 'sidebar_feedback':
                    for item in lines[-3:-1]: item.x0 += 800; item.x1 += 800
                elif change == 'sidebar_button': lines[-1].x0 += 800; lines[-1].x1 += 800
                elif change == 'missing_marker': lines.pop(0)
                elif change == 'two_buttons': lines.append(line('继续', 1600, 1320, 89, 27))
                else: lines.append(line('提交', 1619, 1260, 51, 30))
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)

    def test_original_nonoverlapping_two_chunk_path_is_not_reinterpreted_as_a_duplicate(self):
        lines = actual_layout()
        lines[-3] = line('真遗憾,', 1087, 1262, 94, 28)
        lines[-2] = line('再接再厉!', 1195, 1263, 120, 27)
        self.assertEqual(_popup_terminal_failure_lines(lines)[0].text, '真遗憾,再接再厉!')
        self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), lines[-1])
        self.assertEqual(detect_quiz(lines, WIDTH, HEIGHT).result_verdict, 'wrong')

    def test_new_actual_overlap_without_a_repeated_character_keeps_both_complete_phrases(self):
        # 20261113_185446: 检测框重叠10px，文字本身没有重复“再”。
        lines = actual_layout()
        lines[-3] = line('真遗憾,', 1286, 1260, 117, 30)
        merged = _popup_terminal_failure_lines(lines)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].text, '真遗憾,再接再厉!')
        self.assertEqual((merged[0].x0, merged[0].x1), (1286, 1514))
        result = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(result.is_result)
        self.assertEqual(result.result_verdict, 'wrong')
        self.assertEqual(result.options, [])
        self.assertIs(result.next_button, lines[-1])

    def test_complete_phrase_pair_accepts_only_bounded_overlap_or_original_small_gap(self):
        for gap in (-20, -10, -1, 0, 10, 27):
            with self.subTest(gap=gap):
                lines = actual_layout()
                lines[-3] = line('真遗憾,', 1286, 1260, 117, 30)
                lines[-2] = line('再接再厉!', 1403+gap, 1263, 121, 27)
                self.assertEqual(len(_popup_terminal_failure_lines(lines)), 1)
        for gap in (-21, -30, 28, 60):
            with self.subTest(rejected_gap=gap):
                lines = actual_layout()
                lines[-3] = line('真遗憾,', 1286, 1260, 117, 30)
                lines[-2] = line('再接再厉!', 1403+gap, 1263, 121, 27)
                self.assertEqual(_popup_terminal_failure_lines(lines), [])
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)

    def test_nonduplicate_overlap_still_rejects_baseline_direction_and_phrase_changes(self):
        for change in ('baseline', 'reverse_start', 'reverse_end', 'prefix', 'suffix', 'ambiguous'):
            with self.subTest(change=change):
                lines = actual_layout()
                lines[-3] = line('真遗憾,', 1286, 1260, 117, 30)
                if change == 'baseline': lines[-2].y0 += 15; lines[-2].y1 += 15
                elif change == 'reverse_start': lines[-2].x0 = 1280
                elif change == 'reverse_end': lines[-2].x1 = 1400
                elif change == 'prefix': lines[-3].text = '遗憾'
                elif change == 'suffix': lines[-2].text = '再接再励!'
                else: lines.append(line('再接再厉!', 1393, 1263, 121, 27))
                self.assertEqual(_popup_terminal_failure_lines(lines), [])
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))


if __name__ == '__main__':
    unittest.main()
