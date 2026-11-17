"""案例子题只在完整原生父子拓扑内恢复；普通 OCR 编号规则保持。"""
import copy
import unittest

import cv2
import numpy as np

from coursebot.ocr import OcrLine
from coursebot.vision import (ExamPage, ExamQuestion, PageView, _question_starts,
    apply_native_exam_controls, read_exam_feedback)


def line(text, x, y, width=320, height=24):
    return OcrLine(text, .99, x, y, x+width, y+height)


def case(number='1.1', y=100, kind='多选题', parent='1', child='1', review=False):
    group = dict(number=number, key='question405801339/sub/'+child, kind=kind,
        parent_number=parent, child_number=child, parent_context='【共用案例题】原生混淆材料与附件',
        header_token='1:header'+child, case_structure_complete=True,
        bounds=(100, y, 950, y+300 if review else y+240),
        stem_bounds=(100, y, 950, y+70), type_bounds=(100, y, 430, y+24),
        option_bounds=(100, y+90, 950, y+240), review_bounds=None, review_region_bounds=None, choices=[])
    lines = [line('('+child+') ['+kind+']', 100, y), line('实际渲染题干'+child, 120, y+40)]
    for index, text in enumerate(('视觉正文甲', '视觉正文乙')):
        cy = y+115+index*80
        group['choices'].append(dict(letter=chr(65+index), bounds=(100, cy-25, 950, cy+25),
            control_bounds=(105, cy-20, 145, cy+20), selected=None, offscreen=False))
        lines.append(line(text, 160, cy-12))
    if review:
        group['review_bounds'] = (120, y+260, 470, y+284)
        group['review_region_bounds'] = (100, y+240, 950, y+300)
        lines.append(line('我的答案：A', 120, y+260))
    return group, lines


def view_for(*items, height=1000):
    image = np.full((height, 1400, 3), 255, np.uint8)
    lines = [entry for _group, words in items for entry in words]
    return image, PageView(1400, height, lines, exam=ExamPage(detected=True, total=1))


def red_x(image, x, y):
    cv2.line(image, (x, y), (x+15, y+15), (0, 0, 255), 3)
    cv2.line(image, (x, y+15), (x+15, y), (0, 0, 255), 3)


class CompoundCaseQuestionTests(unittest.TestCase):
    def test_recovery_uses_native_leaf_topology_and_actual_ocr_text(self):
        first, second = case(), case('1.2', y=460, child='2', kind='单选题')
        image, view = view_for(first, second)
        recovered = apply_native_exam_controls(image, view, [first[0], second[0]])
        self.assertEqual(recovered, ['1.1', '1.2'])
        self.assertEqual([q.key for q in view.exam.questions], ['1.1', '1.2'])
        self.assertEqual([q.text for q in view.exam.questions], ['实际渲染题干1', '实际渲染题干2'])
        self.assertTrue(all(q.complete and len(q.options) == 2 for q in view.exam.questions))
        self.assertEqual([o.text for o in view.exam.questions[0].options], ['视觉正文甲', '视觉正文乙'])
        self.assertNotIn('混淆', str([(q.text, [o.text for o in q.options]) for q in view.exam.questions]))
        self.assertEqual(view.exam.total, 1)
        self.assertNotEqual(view.exam.questions[0].case_identity, view.exam.questions[1].case_identity)

    def test_isolated_parenthesized_ocr_is_not_a_global_question_start(self):
        group, words = case()
        self.assertEqual(_question_starts(words, 1400, 1000), [])
        image, view = view_for((group, words))
        self.assertEqual(apply_native_exam_controls(image, view, []), [])
        self.assertEqual(view.exam.questions, [])

    def test_complete_native_body_is_never_a_replacement_for_missing_visual_stem(self):
        group, words = case(); group['stem_text'] = '不许用于模型的原生正文'
        image, view = view_for((group, [words[0]]+words[2:]))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(len(view.exam.questions), 1)
        self.assertEqual(view.exam.questions[0].text, '')
        self.assertFalse(view.exam.questions[0].complete)

    def test_unknown_structure_wrong_path_or_missing_parent_context_cannot_recover(self):
        original, words = case()
        invalid = [dict(case_structure_complete=False), dict(case_structure_complete=None),
            dict(key='question405801339/sub/2'), dict(number='1'), dict(parent_number='2'),
            dict(child_number='2'), dict(parent_context=''), dict(parent_context=None),
            dict(parent_key='question99999'), dict(question_path=['1', '2'])]
        for change in invalid:
            with self.subTest(change=change):
                group = copy.deepcopy(original); group.update(change)
                image, view = view_for((group, words))
                apply_native_exam_controls(image, view, [group])
                self.assertEqual(view.exam.questions, [])

    def test_duplicate_number_and_conflicting_header_are_not_resolved_by_first_match(self):
        group, words = case()
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group, copy.deepcopy(group)])
        self.assertEqual(view.exam.questions, [])
        for header in ('(2) [多选题]', '(1) [单选题]', '1 [多选题]', '(1)'):
            image, view = view_for((group, [line(header, 100, 100)]+words[1:]))
            apply_native_exam_controls(image, view, [group])
            self.assertEqual(view.exam.questions, [], header)

    def test_bounded_duplicate_header_is_ambiguous(self):
        group, words = case(); words.append(copy.copy(words[0]))
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(view.exam.questions, [])

    def test_other_leaf_and_parent_text_outside_stem_do_not_enter_prompt(self):
        group, words = case()
        words += [line('父案例外部正文', 120, 20), line('(2) [单选题]另一叶题干', 120, 430)]
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(view.exam.questions[0].text, '实际渲染题干1')

    def test_second_question_header_inside_leaf_stem_is_not_silently_discarded(self):
        group, words = case(); words.append(line('(2) [单选题]', 120, 140))
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(view.exam.questions, [])

    def test_native_stem_row_rounding_overlap_requires_bounded_size_and_control_below(self):
        for overlap in (1, 2, 3):
            group, words = case()
            group['stem_bounds'] = (100, 100, 950, 190+overlap)
            image, view = view_for((group, words))
            apply_native_exam_controls(image, view, [group])
            self.assertEqual(bool(view.exam.questions), overlap <= 2)
        group, words = case()
        group['stem_bounds'] = (100, 100, 950, 192)
        group['choices'][0]['control_bounds'] = (105, 191, 145, 231)
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(view.exam.questions, [])

    def test_clipped_leaf_cannot_become_complete_and_offscreen_header_is_not_recovered(self):
        group, words = case(y=800)
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(len(view.exam.questions), 1)
        self.assertFalse(view.exam.questions[0].complete)
        group, words = case(y=-20)
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(view.exam.questions, [])

    def test_invalid_containment_and_noncontiguous_choices_are_rejected(self):
        original, words = case()
        for change in ('stem', 'options', 'control', 'letter'):
            group = copy.deepcopy(original)
            if change == 'stem': group['stem_bounds'] = (100, 90, 950, 170)
            elif change == 'options': group['option_bounds'] = (100, 190, 1100, 340)
            elif change == 'control': group['choices'][0]['control_bounds'] = (105, 10, 145, 50)
            else: group['choices'][1]['letter'] = 'C'
            image, view = view_for((group, words))
            apply_native_exam_controls(image, view, [group])
            self.assertEqual(view.exam.questions, [], change)

    def test_parent_context_and_native_leaf_path_isolate_identity_but_generation_does_not(self):
        original, words = case()
        identities = []
        for change in ({}, {'header_token': '99:new-generation'}, {'parent_context': '真正不同的案例'},
                       {'key': 'question999999999/sub/1'}):
            group = copy.deepcopy(original); group.update(change)
            image, view = view_for((group, words))
            apply_native_exam_controls(image, view, [group])
            identities.append(view.exam.questions[0].case_identity)
        self.assertEqual(identities[0], identities[1])
        self.assertEqual(len(set(identities)), 3)

    def test_in_memory_native_tuple_and_serialized_list_paths_have_identical_identity(self):
        identities = []
        for path in (('1', '1'), ['1', '1']):
            group, words = case(); group['question_path'] = path
            image, view = view_for((group, words))
            apply_native_exam_controls(image, view, [group])
            self.assertEqual([q.key for q in view.exam.questions if q.complete], ['1.1'])
            identities.append(view.exam.questions[0].case_identity)
        self.assertEqual(identities[0], identities[1])

    def test_native_path_requires_exact_sequence_type_length_and_string_members(self):
        for path in ('1.1', {'1': '1'}, {'1'}, iter(['1', '1']),
                     ('1',), ['1', '1', '2'], ('1', '2'), (1, 1), np.array(['1', '1'])):
            group, words = case(); group['question_path'] = path
            image, view = view_for((group, words))
            apply_native_exam_controls(image, view, [group])
            self.assertEqual(view.exam.questions, [], type(path).__name__)

    def test_previous_view_leaf_is_revoked_when_current_group_no_longer_binds(self):
        group, words = case(); image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        group['case_structure_complete'] = False
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(view.exam.questions, [])

    def test_compound_page_defaults_do_not_change_ordinary_question_numbering(self):
        exam = ExamPage(total=1)
        self.assertFalse(exam.compound)
        self.assertEqual(exam.expected_question_keys, ())
        self.assertFalse(exam.structure_complete)
        self.assertIsNone(exam.parent_total)
        starts = _question_starts([line('2【单选题】普通题目', 100, 100)], 1400, 1000)
        self.assertEqual([q.key for q in starts], ['2'])
        self.assertEqual(starts[0].case_identity, '')


class CompoundCaseFeedbackTests(unittest.TestCase):
    def test_merged_ocr_answer_may_extend_label_but_stays_in_leaf_review_region(self):
        group, words = case(review=True)
        group['review_bounds'] = (120, 360, 220, 384)
        words[-1] = line('我的答案：AB', 120, 360, width=230)
        image, view = view_for((group, words))
        cv2.rectangle(image, (820, 362), (835, 378), (0, 190, 0), -1)
        apply_native_exam_controls(image, view, [group])
        feedback = read_exam_feedback(image, view.lines, view.exam.questions, 1400)
        self.assertEqual([(f.question.key, f.answer, f.verdict) for f in feedback],
                         [('1.1', ['A', 'B'], 'correct')])
        self.assertEqual(view.exam.questions[0].case_review_bounds, group['review_bounds'])
        self.assertEqual(view.exam.questions[0].case_review_region_bounds, group['review_region_bounds'])

    def test_mark_can_overflow_native_label_row_but_not_true_leaf_review_region(self):
        group, words = case(review=True)
        group['review_bounds'] = (120, 360, 220, 384)
        words[-1] = line('我的答案：A', 120, 360, width=150)
        image, view = view_for((group, words))
        cv2.rectangle(image, (820, 379), (835, 391), (0, 190, 0), -1)
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400)[0].verdict, 'correct')
        image[:] = 255
        cv2.rectangle(image, (820, 401), (835, 414), (0, 190, 0), -1)
        self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400)[0].verdict, 'unknown')

    def test_answer_requires_prefix_native_left_start_and_same_row(self):
        group, words = case(review=True)
        group['review_bounds'] = (120, 360, 220, 384)
        for text, x, y in [('引用我的答案：A', 120, 360), ('我的答案A', 120, 360),
                           ('我的答案：A 参考答案：B', 120, 360),
                           ('我的答案：A', 155, 360), ('我的答案：A', 120, 379)]:
            modified = words[:-1]+[line(text, x, y, width=250)]
            image, view = view_for((group, modified))
            cv2.rectangle(image, (820, 362), (835, 378), (0, 190, 0), -1)
            apply_native_exam_controls(image, view, [group])
            self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400), [], text)

    def test_region_is_required_bounded_to_leaf_and_after_option_list(self):
        original, words = case(review=True)
        for region in (None, (90, 340, 950, 400), (100, 339, 950, 400),
                       (100, 340, 950, 401), (100, 370, 950, 400)):
            group = copy.deepcopy(original); group['review_region_bounds'] = region
            image, view = view_for((group, words))
            apply_native_exam_controls(image, view, [group])
            self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400), [], region)

    def test_merged_answer_crossing_leaf_region_is_not_shortened_into_a_valid_value(self):
        group, words = case(review=True)
        words[-1] = line('我的答案：A', 120, 360, width=840)
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400), [])

    def test_leaf_local_reviews_are_independent_and_parent_review_is_not_inherited(self):
        first, second = case(review=True), case('1.2', y=460, child='2', review=True)
        image, view = view_for(first, second)
        cv2.rectangle(image, (820, 362), (835, 378), (0, 190, 0), -1)
        red_x(image, 820, 722)
        parent_grade = line('我的答案：AB', 120, 850)
        view.lines.append(parent_grade)
        cv2.rectangle(image, (820, 852), (835, 868), (0, 190, 0), -1)
        apply_native_exam_controls(image, view, [first[0], second[0]])
        feedback = read_exam_feedback(image, view.lines, view.exam.questions, 1400)
        self.assertEqual([(f.question.key, f.answer, f.verdict) for f in feedback],
                         [('1.1', ['A'], 'correct'), ('1.2', ['A'], 'wrong')])

    def test_missing_or_foreign_native_review_anchor_never_uses_nearest_leaf(self):
        group, words = case(review=True)
        image, view = view_for((group, words)); group['review_bounds'] = None
        cv2.rectangle(image, (820, 362), (835, 378), (0, 190, 0), -1)
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400), [])
        group['review_bounds'] = (120, 800, 470, 824)
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400), [])

    def test_conflicting_local_marks_remain_unknown(self):
        group, words = case(review=True)
        image, view = view_for((group, words))
        cv2.rectangle(image, (790, 362), (805, 378), (0, 190, 0), -1)
        red_x(image, 850, 362)
        apply_native_exam_controls(image, view, [group])
        feedback = read_exam_feedback(image, view.lines, view.exam.questions, 1400)
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0].verdict, 'unknown')
        self.assertEqual(feedback[0].evidence, 'conflicting-marks')

    def test_crop_review_is_not_read_and_ordinary_review_behavior_is_unchanged(self):
        group, words = case(y=740, review=True)
        image, view = view_for((group, words))
        apply_native_exam_controls(image, view, [group])
        self.assertEqual(read_exam_feedback(image, view.lines, view.exam.questions, 1400), [])
        ordinary = ExamQuestion('2', '单选题', '普通题干', line('2【单选题】普通题干', 100, 100))
        anchor = line('我的答案：B', 120, 300)
        image = np.full((1000, 1400, 3), 255, np.uint8)
        cv2.rectangle(image, (820, 302), (835, 318), (0, 190, 0), -1)
        feedback = read_exam_feedback(image, [anchor], [ordinary], 1400)
        self.assertEqual([(f.question.key, f.answer, f.verdict) for f in feedback], [('2', ['B'], 'correct')])


if __name__ == '__main__':
    unittest.main()
