"""批改单空块独立于当前编辑值；只采实际提交正文与两层一致标记。"""
from copy import deepcopy
import unittest

import cv2
import numpy as np

from coursebot.exam_retry import ExamRetryMemory, question_identity
from coursebot.vision import apply_native_exam_controls, read_exam_feedback, _single_blank_review_block
from test_exam_recovery import line, page
from test_text_question_vision import text_group


def mark(image, y, verdict, x=960):
    color = {'correct': (0, 200, 0), 'wrong': (0, 0, 230), 'partial': (0, 170, 240)}[verdict]
    if verdict == 'wrong':
        cv2.line(image, (x-8, y-8), (x+8, y+8), color, 4)
        cv2.line(image, (x-8, y+8), (x+8, y-8), color, 4)
    else:
        cv2.circle(image, (x, y), 8, color, -1)


def review_case(overall='correct', individual='correct'):
    image = np.full((1000, 1400, 3), 255, np.uint8)
    group = text_group()
    group.update(bounds=(100, 200, 1000, 850), review_bounds=(180, 600, 285, 629),
                 fields_structure_complete=True, fields_complete=False)
    group['fields'][0].update(value='当前编辑值不是提交批改', value_known=False)
    anchor = line('我的答案：', 180, 600, 105)
    label = line('第一空：', 180, 650, 90)
    value = line('实际提交', 180, 680, 120)
    view = page([], total=5); view.exam.review = True
    view.lines = [line('5【填空题】实际题干()', 100, 200, 350),
                  line('第1空：', 160, 300), line('当前编辑值不是提交批改', 200, 330, 300),
                  anchor, label, value]
    cv2.putText(image, 'SUBMITTED', (180, 700), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1)
    if overall: mark(image, anchor.cy, overall)
    if individual: mark(image, label.cy, individual)
    apply_native_exam_controls(image, view, [group])
    return image, view, group, anchor, label, value


class SingleBlankReviewBlockTests(unittest.TestCase):
    def test_fresh_process_uses_actual_block_while_editor_value_and_input_completeness_remain_unknown(self):
        image, view, group, anchor, label, value = review_case()
        q = view.exam.questions[0]
        self.assertFalse(q.complete)
        self.assertFalse(q.text_fields[0]['value_known'])
        self.assertEqual(question_identity(q), '')
        self.assertTrue(q.text_review_structure_complete)
        feedback = read_exam_feedback(image, view.lines, [q], view.width)[0]
        self.assertEqual(feedback.answer, ['实际提交'])
        self.assertEqual(feedback.verdict, 'correct')
        self.assertEqual(question_identity(feedback.question), group['identity'])
        self.assertEqual(feedback.question.text_fields, [dict(index=1, label='第1空')])
        self.assertFalse(q.complete)  # 批改副本不能把原题变成可输入或已作答。
        memory = ExamRetryMemory(); memory.observe(feedback)
        self.assertEqual(memory.records[group['identity']].text_correct, ('实际提交',))

    def test_both_explicit_marks_must_match_and_conflicting_colors_are_rejected(self):
        for overall, individual in [('correct', 'wrong'), ('wrong', 'correct'),
                                    ('correct', 'partial'), (None, 'correct'), ('correct', None)]:
            with self.subTest(overall=overall, individual=individual):
                image, view, _, anchor, _, _ = review_case(overall, individual)
                self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width))
        for row in ('overall', 'individual'):
            image, view, _, anchor, label, _ = review_case()
            mark(image, anchor.cy if row == 'overall' else label.cy, 'wrong', x=900)
            self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width))

    def test_matching_explicit_wrong_and_partial_feedback_keep_their_actual_verdicts(self):
        for verdict in ('wrong', 'partial'):
            with self.subTest(verdict=verdict):
                image, view, _, anchor, _, _ = review_case(verdict, verdict)
                feedback = _single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width)
                self.assertIsNotNone(feedback)
                self.assertEqual(feedback.verdict, verdict)
                self.assertEqual(feedback.answer, ['实际提交'])

    def test_duplicate_other_blank_and_multiple_fields_are_not_collapsed_into_one(self):
        for change in ('duplicate_label', 'other_blank', 'multiple_fields'):
            with self.subTest(change=change):
                image, view, group, anchor, label, value = review_case()
                if change == 'duplicate_label': view.lines.append(line('第1空：', 180, 730, 90))
                elif change == 'other_blank': label.text = '第二空：'
                else:
                    group['fields'].append(dict(index=2, label='第2空', token='fresh:2',
                        value_known=False, bounds=(160, 450, 800, 500), offscreen=False))
                    apply_native_exam_controls(image, view, [group])
                self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width))

    def test_editor_value_neighbor_question_and_reference_fields_do_not_supply_submitted_text(self):
        for change in ('editor_only', 'neighbor', 'reference_value', 'extra_reference'):
            with self.subTest(change=change):
                image, view, _, anchor, label, value = review_case()
                if change in ('editor_only', 'neighbor'):
                    view.lines.remove(label); view.lines.remove(value)
                    if change == 'neighbor':
                        view.lines.extend([line('第一空：', 180, 900, 90), line('邻题内容', 180, 930, 120)])
                elif change == 'reference_value': value.text = '参考答案：标准'
                else: view.lines.append(line('正确答案：标准', 180, 730, 220))
                self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width))

    def test_wrapped_or_clipped_submitted_line_is_not_saved_as_its_first_fragment(self):
        for change in ('visible_continuation', 'unread_continuation', 'bottom', 'outside_question'):
            with self.subTest(change=change):
                image, view, _, anchor, label, value = review_case()
                if change == 'visible_continuation': view.lines.append(line('续行', 180, 715, 60))
                elif change == 'unread_continuation':
                    cv2.putText(image, 'CONTINUED', (180, 736), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1)
                elif change == 'bottom': value.y1 = 849
                else: value.x0 = 99
                self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width))

    def test_unknown_or_clipped_native_structure_cannot_be_promoted_by_green_marks(self):
        for change in ('structure', 'identity', 'top', 'bottom', 'anchor', 'field_offscreen', 'kind'):
            with self.subTest(change=change):
                image, view, group, anchor, label, value = review_case()
                if change == 'structure': group['fields_structure_complete'] = False
                elif change == 'identity': group['identity'] = ''
                elif change == 'top': group['bounds'] = (100, -1, 1000, 850)
                elif change == 'bottom': group['bounds'] = (100, 200, 1000, 1001)
                elif change == 'anchor': group['review_bounds'] = None
                elif change == 'field_offscreen': group['fields'][0]['offscreen'] = True
                else: group['kind'] = '简答题'
                apply_native_exam_controls(image, view, [group])
                self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width))

    def test_plain_answer_words_are_data_and_no_reference_delimiter_is_invented(self):
        image, view, _, anchor, label, value = review_case()
        value.text = '矩阵分解与解析方法'
        feedback = _single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width)
        self.assertEqual(feedback.answer, ['矩阵分解与解析方法'])

    def test_submitted_internal_spaces_and_punctuation_are_preserved_exactly(self):
        image, view, _, anchor, label, value = review_case()
        value.text = '  矩阵  解析方法（Ａ－Ｂ），保留。  '
        feedback = _single_blank_review_block(image, view.lines, view.exam.questions[0], anchor, view.width)
        self.assertEqual(feedback.answer, ['矩阵  解析方法（Ａ－Ｂ），保留。'])

    def test_native_anchor_and_same_question_boundaries_prevent_borrowing_another_card(self):
        image, view, _, anchor, label, value = review_case()
        for shifted in (line('我的答案：', 180, 560, 105), line('我的答案：', 130, 600, 105)):
            self.assertIsNone(_single_blank_review_block(image, view.lines, view.exam.questions[0], shifted, view.width))


if __name__ == '__main__':
    unittest.main()
