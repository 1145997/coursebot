"""批改显示标签必须映射本题实际选项，不按字母、当前选择或颜色猜答案。"""
import unittest

import cv2
import numpy as np

from coursebot.exam_retry import ExamRetryMemory
from coursebot.vision import QuizOption, read_exam_feedback
from test_exam_recovery import line, question


def fixture(value='错', labels=('对', '错'), *, marker='correct'):
    q = question('2')
    q.kind = '判断题'
    for option, text in zip(q.options, labels):
        option.text = text
    image = np.full((1000, 1400, 3), 255, np.uint8)
    anchor = line('我的答案：' + value, 100, 600, 200, 26)
    if marker == 'correct':
        cv2.line(image, (900, 613), (910, 623), (0, 180, 0), 4)
        cv2.line(image, (910, 623), (932, 599), (0, 180, 0), 4)
    elif marker == 'wrong':
        cv2.line(image, (905, 600), (930, 625), (0, 0, 255), 5)
        cv2.line(image, (930, 600), (905, 625), (0, 0, 255), 5)
    return image, q, anchor


def read(value='错', labels=('对', '错'), *, marker='correct'):
    image, q, anchor = fixture(value, labels, marker=marker)
    return read_exam_feedback(image, [anchor], [q], 1400)[0]


class JudgmentReviewLabelTests(unittest.TestCase):
    def test_actual_text_labels_map_to_letters_including_reversed_order(self):
        cases = [(('对', '错'), '错', ['B']), (('错', '对'), '错', ['A']),
                 (('正确', '错误'), '错误', ['B']), (('错误', '正确'), '对', ['B']),
                 (('√', '×'), '×', ['B']), (('×', '√'), '正确', ['B']),
                 (('✗', '✓'), '✓', ['B']), (('True', 'False'), 'false', ['B'])]
        for labels, value, expected in cases:
            with self.subTest(labels=labels, value=value):
                self.assertEqual(read(value, labels).answer, expected)

    def test_letters_and_labels_must_agree_when_both_are_displayed(self):
        for value, expected in [('A', ['A']), ('b', ['B']), ('A 对', ['A']),
                                ('B.错误', ['B']), ('A（正确）', ['A']), ('b：错', ['B']),
                                ('A错', []), ('B 正确', []), ('A（×）', []),
                                ('AB', []), ('A/B', []), ('A，B', []), ('C错', []),
                                ('A（对', []), ('B 错误的说法', [])]:
            with self.subTest(value=value):
                self.assertEqual(read(value).answer, expected)

    def test_reversed_options_also_validate_explicit_letter_label_agreement(self):
        self.assertEqual(read('A 错', ('错', '对')).answer, ['A'])
        self.assertEqual(read('A 对', ('错', '对')).answer, [])
        self.assertEqual(read('B 正确', ('错', '对')).answer, ['B'])

    def test_current_selection_never_supplies_or_overrides_submitted_label(self):
        image, q, anchor = fixture()
        q.options[0].selected = True
        q.options[1].selected = False
        parsed = read_exam_feedback(image, [anchor], [q], 1400)[0]
        self.assertEqual(parsed.answer, ['B'])
        self.assertEqual(parsed.verdict, 'correct')
        memory = ExamRetryMemory(); memory.observe(parsed)
        self.assertEqual(memory.confirmed(q), ['B'])

    def test_verdict_color_is_independent_of_the_submitted_label(self):
        parsed = read('对', marker='wrong')
        self.assertEqual(parsed.answer, ['A'])
        self.assertEqual(parsed.verdict, 'wrong')
        parsed = read('错', marker=None)
        self.assertEqual(parsed.answer, ['B'])
        self.assertEqual(parsed.verdict, 'unknown')
        self.assertEqual(read('', marker='correct').answer, [])

    def test_unanswered_truncated_and_ambiguous_values_are_not_substrings(self):
        for value in ['', '未作答', '不正确', '错误答案', '对或错', '对、错',
                      '正确错误', '错（', '不是', '答案解析', '我的答案：对']:
            with self.subTest(value=value):
                self.assertEqual(read(value).answer, [])

    def test_missing_incomplete_or_same_polarity_options_cannot_map(self):
        for labels in [('对', ''), ('对', '正确'), ('错', '错误'), ('选项甲', '选项乙')]:
            with self.subTest(labels=labels):
                self.assertEqual(read('错', labels).answer, [])
                self.assertEqual(read('A', labels).answer, ['A'] if all(labels) else [])
        for change in ['incomplete', 'one_option', 'extra_option', 'duplicate_letter']:
            with self.subTest(change=change):
                image, q, anchor = fixture()
                if change == 'incomplete':
                    q.complete = False
                elif change == 'one_option':
                    q.options.pop()
                elif change == 'extra_option':
                    q.options.append(QuizOption('C', '错', line('错', 160, 460)))
                else:
                    q.options[1].letter = 'A'
                self.assertEqual(read_exam_feedback(image, [anchor], [q], 1400)[0].answer, [])

    def test_pure_letter_preserves_nonstandard_actual_option_text_compatibility(self):
        self.assertEqual(read('B', ('已发生', '未发生')).answer, ['B'])
        self.assertEqual(read('A', ('选项甲', '选项乙')).answer, ['A'])
        self.assertEqual(read('B 对', ('已发生', '未发生')).answer, [])
        self.assertEqual(read('C', ('已发生', '未发生')).answer, [])

    def test_next_explicit_field_is_not_part_of_my_answer(self):
        self.assertEqual(read('错 正确答案：对').answer, ['B'])
        self.assertEqual(read('A 答案解析：该选项错误').answer, ['A'])
        self.assertEqual(read(' 正确答案：错').answer, [])
        self.assertEqual(read('错 得分：1分').answer, ['B'])

    def test_split_adjacent_label_is_read_but_far_or_other_row_is_ignored(self):
        image, q, _ = fixture()
        anchor = line('我的答案：', 100, 600, 110, 26)
        adjacent = line('错', 220, 600, 25, 26)
        self.assertEqual(read_exam_feedback(image, [anchor, adjacent], [q], 1400)[0].answer, ['B'])
        for other in [line('错', 800, 600, 25, 26), line('错', 220, 650, 25, 26),
                      line('√', 900, 600, 25, 26)]:
            with self.subTest(bounds=other.expanded(0)):
                self.assertEqual(read_exam_feedback(image, [anchor, other], [q], 1400)[0].answer, [])

    def test_split_letter_and_label_conflict_cannot_fall_back_to_letter_regex(self):
        image, q, _ = fixture()
        anchor = line('我的答案：A', 100, 600, 140, 26)
        for label, expected in [('错', []), ('对', ['A'])]:
            with self.subTest(label=label):
                following = line(label, 250, 600, 25, 26)
                self.assertEqual(read_exam_feedback(image, [anchor, following], [q], 1400)[0].answer, expected)
        anchor = line('我的答案：', 100, 600, 110, 26)
        pieces = [line('A', 220, 600, 18, 26), line('错', 246, 600, 25, 26)]
        self.assertEqual(read_exam_feedback(image, [anchor, *pieces], [q], 1400)[0].answer, [])

    def test_adjacent_correct_answer_field_does_not_override_history(self):
        image, q, _ = fixture()
        anchor = line('我的答案：A', 100, 600, 140, 26)
        next_field = line('正确答案：错', 250, 600, 140, 26)
        self.assertEqual(read_exam_feedback(image, [anchor, next_field], [q], 1400)[0].answer, ['A'])

    def test_nonjudgment_letter_parser_remains_unchanged(self):
        image, q, anchor = fixture('A,B')
        q.kind = '多选题'
        self.assertEqual(read_exam_feedback(image, [anchor], [q], 1400)[0].answer, ['A', 'B'])
        q.kind = '单选题'; anchor.text = '我的答案：错'
        self.assertEqual(read_exam_feedback(image, [anchor], [q], 1400)[0].answer, [])


if __name__ == '__main__':
    unittest.main()
