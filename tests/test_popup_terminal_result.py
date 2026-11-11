"""提交后的实际终结反馈优先于剩余可见选项；不能被当成新题枚举。"""
import unittest

from coursebot.vision import detect_quiz, find_popup_result_button
from test_exam_recovery import line


WIDTH, HEIGHT = 1400, 1000


def popup_lines(*, result=False):
    question = line('实验室操作里“五双”管理原则包含什么？', 260, 261 if result else 260, 500)
    note = line('（注：本题共6个选项，下拉查看F选项。）', 260, 260 if result else 261, 500)
    lines = [line('多选题', 200, 200, 100), question, note]
    for index, letter in enumerate('ABCDE' if result else 'ABCDEF'):
        lines.append(line(letter+'.真实选项'+letter, 280, 350+index*75, 270))
    if result:
        lines.extend([line('正确答案：A,B,C,D,F', 260, 755, 340),
                      line('真遗憾，再接再厉！', 650, 810, 220),
                      line('继续学习', 900, 810, 95)])
    else:
        lines.append(line('提交', 900, 900, 95))
    return lines


class PopupTerminalResultTests(unittest.TestCase):
    def test_actual_terminal_failure_with_hidden_f_is_a_result_before_option_or_question_identity(self):
        before = detect_quiz(popup_lines(), WIDTH, HEIGHT)
        self.assertFalse(before.is_result)
        self.assertEqual([option.letter for option in before.options], list('ABCDEF'))
        after_lines = popup_lines(result=True)
        after = detect_quiz(after_lines, WIDTH, HEIGHT)
        self.assertTrue(after.is_result)
        self.assertEqual(after.result_verdict, 'wrong')
        self.assertEqual(after.kind, '结果')
        self.assertEqual(after.options, [])
        self.assertIsNone(after.submit)
        self.assertEqual(after.question, '')
        self.assertIs(after.next_button, after_lines[-1])

    def test_exact_observed_failure_phrase_allows_punctuation_but_not_longer_lecture_sentences(self):
        for text in ('真遗憾，再接再厉！', '真遗憾,再接再厉!', '真遗憾 再接再厉。'):
            with self.subTest(text=text):
                lines = popup_lines(result=True); lines[-2].text = text
                self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), lines[-1])
                self.assertEqual(detect_quiz(lines, WIDTH, HEIGHT).result_verdict, 'wrong')
        for text in ('真遗憾', '再接再厉', '学习中即使真遗憾也要再接再厉', '真遗憾，再接再厉，继续练习'):
            with self.subTest(text=text):
                lines = popup_lines(result=True); lines[-2].text = text
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)

    def test_actual_split_footer_is_joined_only_when_both_literal_fragments_share_a_nearby_baseline(self):
        lines = popup_lines(result=True)
        lines[-2:-1] = [line('真遗憾,', 650, 810, 94, 28), line('再接再厉!', 758, 811, 120, 27)]
        self.assertIs(find_popup_result_button(lines, WIDTH, HEIGHT), lines[-1])
        result = detect_quiz(lines, WIDTH, HEIGHT)
        self.assertTrue(result.is_result); self.assertEqual(result.result_verdict, 'wrong')
        for change in ('far', 'different_row', 'sentence', 'missing', 'ambiguous'):
            with self.subTest(change=change):
                changed = popup_lines(result=True)
                first = line('真遗憾,', 650, 810, 94, 28)
                second = line('再接再厉!', 758, 811, 120, 27)
                if change == 'far': second.x0 += 100; second.x1 += 100
                elif change == 'different_row': second.y0 += 35; second.y1 += 35
                elif change == 'sentence': second.text = '请再接再厉学习'
                elif change == 'missing': second.text = ''
                changed[-2:-1] = [first, second]
                if change == 'ambiguous': changed.append(line('再接再厉!', 758, 812, 120, 27))
                self.assertIsNone(find_popup_result_button(changed, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(changed, WIDTH, HEIGHT).is_result)

    def test_lecture_or_reference_alone_does_not_bind_continue_learning(self):
        for text in ('正确答案：A,B,C,D,F', '答案解析：参见教材', '你的答案：A,B', '恭喜'):
            with self.subTest(text=text):
                lines = [line(text, 650, 810, 220), line('继续学习', 900, 810, 95)]
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)
        lines = [line('真遗憾，再接再厉！', 650, 810, 220), line('继续学习', 900, 810, 95)]
        self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
        self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).detected)

    def test_terminal_phrase_requires_a_real_body_quiz_marker_above_it(self):
        for marker in (line('多选题', 1150, 200, 100), line('多选题', 200, 900, 100),
                       line('本讲介绍多选题', 200, 200, 250)):
            with self.subTest(marker=marker.text, position=(marker.x0, marker.y0)):
                lines = [marker, line('真遗憾，再接再厉！', 650, 810, 220),
                         line('继续学习', 900, 810, 95)]
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))

    def test_submit_or_ambiguous_distant_or_sidebar_continue_buttons_prevent_result_action(self):
        for change in ('submit', 'duplicate', 'sidebar', 'distant', 'sentence'):
            with self.subTest(change=change):
                lines = popup_lines(result=True)
                if change == 'submit': lines.append(line('提交', 900, 900, 95))
                elif change == 'duplicate': lines.append(line('继续', 900, 860, 95))
                elif change == 'sidebar': lines[-1].x0 = 1150; lines[-1].x1 = 1245
                elif change == 'distant': lines[-1].y0 = 300; lines[-1].y1 = 326
                else: lines[-1].text = '点击关闭后继续学习'
                self.assertIsNone(find_popup_result_button(lines, WIDTH, HEIGHT))
                self.assertFalse(detect_quiz(lines, WIDTH, HEIGHT).is_result)


if __name__ == '__main__':
    unittest.main()
