import unittest

import numpy as np

from coursebot.accessibility import AccessibleNode as N
from coursebot.capture import Frame
from coursebot.ocr import OcrLine
from coursebot.paged_exam_view import read_native_paged_exam, read_ocr_paged_exam


FRAME = Frame(np.zeros((1000, 1200, 3), dtype=np.uint8), 150, 70, 0)
STEM = 'if (flag = true) { System.out.println("真"); } // flag == true'


def node(text, x, y, w, h=24, **fields):
    return N(name=text, bounds=(FRAME.left+x, FRAME.top+y, FRAME.left+x+w, FRAME.top+y+h), **fields)


def text(value, x, y, right, bottom=None):
    return OcrLine(value, .95, x, y, right, y+22 if bottom is None else bottom)


def native_doc(*, stem=True, heading=True, next_enabled=True, later_card=True,
               known_choices=False, blank_card=True):
    children = [node('一、单选题（共 80 题）', 32, 70, 240)]
    if heading:
        children.append(node('12. （单选题，0.5 分）', 32, 120, 220))
    if stem:
        children.append(node(STEM, 32, 165, 640))
    for i, value in enumerate(('16', '4', '5', '编译错误')):
        letter = chr(65+i)
        y = 232 + i*45
        children.extend([node(letter, 42, y, 25, kind='RadioButtonControl', token=f'opt-{letter}',
                              selected=letter == 'B' if known_choices else None),
                         node(value, 80, y, 92)])
    children.extend([node('上一题', 420, 924, 82, kind='ButtonControl', token='prev'),
                     node('下一题', 530, 924, 82, kind='ButtonControl', token='next', enabled=next_enabled)])
    cards = [node('11 已作答', 900, 180, 55, kind='ButtonControl', token='card11'),
             node('12 当前题目' + (' 未作答' if blank_card else ''), 960, 180, 55,
                  kind='ButtonControl', selected=True, token='card12')]
    if later_card:
        cards.append(node('13 未作答', 1020, 180, 55, kind='ButtonControl', token='card13'))
    children.append(node('', 890, 25, 300, 940, automation_id='tabMarkingLeft', children=cards))
    return node('考试页面', 0, 0, 1200, 1000, kind='DocumentControl', children=children,
                value='https://mooc1.chaoxing.com/exam-ans/exam/test/reVersionTestStartNew'
                      '?testId=314&questionId=12345&enc=private')


class PagedExamViewTests(unittest.TestCase):
    def test_native_tree_reads_literal_text_separate_options_and_absolute_targets(self):
        actual = read_native_paged_exam(native_doc(known_choices=True, blank_card=False), FRAME)
        self.assertIsNotNone(actual)
        self.assertEqual((actual.number, actual.kind, actual.prompt, actual.question_id), (12, '单选题', STEM, '12345'))
        self.assertEqual(actual.options, {'A': '16', 'B': '4', 'C': '5', 'D': '编译错误'})
        self.assertEqual(actual.selected, ('B',))
        self.assertTrue(actual.complete_text)
        self.assertEqual(actual.crop[2], 890)
        self.assertEqual(actual.option_targets['A'].bounds[:2], (192, 302))
        self.assertEqual(actual.card_targets[11].token, 'card11')
        self.assertEqual(actual.next_target.token, 'next')
        self.assertNotIn('enc', actual.scope)

    def test_repeated_visible_code_lines_are_preserved(self):
        doc = native_doc(stem=False)
        for y in (157, 188):
            doc.children.append(node('count++;', 35, y, 90))
        view = read_native_paged_exam(doc, FRAME)
        self.assertEqual(view.prompt, 'count++;\ncount++;')

    def test_separate_option_text_control_supplies_action_and_selected_state(self):
        doc = native_doc(blank_card=False)
        for i, letter in enumerate('ABCD'):
            badge, option = doc.children[3+2*i:5+2*i]
            badge.kind, badge.token = 'TextControl', ''
            option.kind, option.token, option.selected = 'ListItemControl', f'answer-{letter}', i == 1
        view = read_native_paged_exam(doc, FRAME)
        self.assertEqual(view.selected, ('B',))
        self.assertEqual(view.option_targets['B'].token, 'answer-B')

    def test_hidden_heading_needs_ocr_and_merge_keeps_native_state_and_targets(self):
        partial = read_native_paged_exam(native_doc(stem=False, heading=False), FRAME)
        self.assertFalse(partial.complete_text)
        self.assertEqual(partial.selected, ())
        lines = [text('12. （单选题，0.5 分）', 32, 120, 240), text(STEM, 32, 165, 700)]
        for i, answer in enumerate(('17', '4', '5', '编译错误')):
            lines.append(text(f'{chr(65+i)}. {answer}', 42, 232+i*45, 210))
        actual = read_ocr_paged_exam(lines, FRAME, partial)
        self.assertTrue(actual.complete_text)
        self.assertEqual(actual.prompt, STEM)
        self.assertEqual(actual.options['A'], '16')
        self.assertEqual(actual.question_id, '12345')
        self.assertEqual(actual.option_targets['A'].token, 'opt-A')
        self.assertEqual(actual.next_target.token, 'next')
        self.assertIs(actual.has_next, True)
        lines[0] = text('13. （单选题，0.5 分）', 32, 120, 240)
        self.assertIsNone(read_ocr_paged_exam(lines, FRAME, partial))

    def test_explicit_last_and_contradictory_later_card(self):
        last = read_native_paged_exam(native_doc(next_enabled=False, later_card=False), FRAME)
        self.assertIs(last.has_next, False)
        self.assertIsNone(last.next_target)
        more = read_native_paged_exam(native_doc(next_enabled=False, later_card=True), FRAME)
        self.assertIs(more.has_next, True)
        self.assertIsNone(more.next_target)

    def test_card_pixel_identity_can_read_the_current_question_without_accessible_heading(self):
        frame = Frame(np.full((1000, 1200, 3), 255, dtype=np.uint8), 150, 70, 0)
        doc = native_doc(stem=False, heading=False)
        card = doc.children[-1].children[1]
        card.name = '12 未作答'
        card.selected = None
        self.assertIsNone(read_native_paged_exam(doc, frame))
        frame.image[180:204, 960:1015] = (247, 130, 62)
        # Real answer-card controls are square. Narrow the fixture to match.
        card.bounds = (1110, 250, 1144, 274)
        partial = read_native_paged_exam(doc, frame)
        self.assertEqual(partial.number, 12)
        self.assertFalse(partial.complete_text)
        self.assertEqual(partial.next_target.token, 'next')

    def test_ocr_layout_requests_positive_evidence_of_exam_and_leaves_selection_unknown(self):
        lines = [text('12. （单选题，0.5 分）', 32, 120, 240), text(STEM, 32, 165, 680),
                 text('A. 16', 42, 236, 100), text('B. 4', 42, 282, 100), text('C. 5', 42, 328, 100),
                 text('下一题', 530, 930, 612), text('上一题', 430, 930, 512),
                 text('当前题目', 912, 45, 983), text('已作答', 995, 45, 1070), text('未作答', 1090, 45, 1160),
                 text('11', 907, 180, 941), text('12', 969, 180, 1003), text('13', 1028, 180, 1062)]
        actual = read_ocr_paged_exam(lines, FRAME)
        self.assertIsNotNone(actual)
        self.assertEqual(actual.prompt, STEM)
        self.assertIsNone(actual.selected)
        self.assertIsNone(read_ocr_paged_exam(lines[:7], FRAME))

    def test_fillable_native_editor_requires_positive_known_empty_state(self):
        children = [node('81. （填空题，1 分）', 32, 120, 220), node('两个空。', 32, 165, 300),
                    node('第一空', 40, 225, 410, token='first', kind='EditControl', value_known=True),
                    node('第二空', 40, 275, 410, token='second', kind='EditControl', value_known=True, value='已存在'),
                    node('上一题', 420, 924, 82, kind='ButtonControl', token='prev'),
                    node('交卷', 540, 924, 82, kind='ButtonControl', token='final')]
        doc = node('考试页面', 0, 0, 1200, 1000, kind='DocumentControl', children=children,
                   value='https://mooc1.chaoxing.com/exam-ans/exam/test/reVersionTestStartNew?testId=314')
        actual = read_native_paged_exam(doc, FRAME)
        self.assertEqual(actual.prompt, '两个空。')
        self.assertEqual(actual.text_values, ('', '已存在'))
        self.assertEqual([target.token for target in actual.text_targets], ['first', 'second'])
        self.assertIs(actual.has_next, False)
        self.assertIsNone(actual.next_target)


if __name__ == '__main__':
    unittest.main()
