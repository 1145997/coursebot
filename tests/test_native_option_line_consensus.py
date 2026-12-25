"""原生完整单行的局部像素双读；不放宽题目 identity 或批改冲突门槛。"""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.exam_retry import ExamRetryMemory, question_identity
from coursebot.vision import (ExamFeedback, _native_option_line_text,
                             apply_native_exam_controls)
from test_exam_recovery import line, page, question


def native_case(words=('漏读正文甲', '错字正文乙'), kind='多选题'):
    q = question('2'); q.kind = kind
    image = np.full((1000, 1400, 3), 255, np.uint8)
    view = page([q])
    choices = []
    for index, text in enumerate(words):
        cy = 310+index*80
        cv2.putText(image, 'ACTUAL OPTION '+str(index), (190, cy+7),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 50, 50), 1)
        view.lines.append(line(text, 190, cy-12))
        choices.append(dict(letter=chr(65+index), bounds=(100, cy-35, 900, cy+35),
            control_bounds=(110, cy-25, 147, cy+25), selected=index == 0, offscreen=False))
    group = dict(number='2', key='native-question', kind=kind, bounds=(100, 200, 900, 460),
                 stem_bounds=(100, 200, 900, 235), choices=choices)
    return image, view, group


class NativeOptionLineConsensusTests(unittest.TestCase):
    def test_nonempty_full_page_omission_and_substitution_are_replaced_by_exact_local_agreement(self):
        image, view, group = native_case()
        reader = Mock(side_effect=['完整正文甲']*2+['完整正文乙']*2)
        apply_native_exam_controls(image, view, [group], line_reader=reader)
        q = view.exam.questions[0]
        self.assertTrue(q.complete)
        self.assertEqual([o.text for o in q.options], ['完整正文甲', '完整正文乙'])
        self.assertEqual([o.selected for o in q.options], [True, False])
        self.assertEqual(reader.call_count, 4)
        crops = [call.args[0] for call in reader.call_args_list]
        self.assertNotEqual(crops[0].shape, crops[1].shape)
        self.assertTrue(all(np.shares_memory(crop, image) for crop in crops))
        self.assertTrue(all(crop.shape[0] < 70 and crop.shape[1] < 400 for crop in crops))

    def test_disagreement_is_not_resolved_by_longer_text_or_substring(self):
        image, view, group = native_case()
        reader = Mock(side_effect=['正文甲', '完整正文甲', '正文乙', '不同正文乙'])
        apply_native_exam_controls(image, view, [group], line_reader=reader)
        self.assertEqual([o.text for o in view.exam.questions[0].options], ['漏读正文甲', '错字正文乙'])

    def test_normalized_whitespace_is_allowed_but_character_changes_are_not(self):
        image, _, _ = native_case()
        bounds = (150, 275, 900, 345)
        self.assertEqual(_native_option_line_text(image, bounds, 310, 25,
            Mock(side_effect=['完整　正文', '完整 正文'])), '完整 正文')
        self.assertEqual(_native_option_line_text(image, bounds, 310, 25,
            Mock(side_effect=['六个月', '六人月'])), '')

    def test_blank_clipped_touching_and_multiline_rois_are_not_read(self):
        base, _, _ = native_case()
        cases = []
        cases.append((np.full_like(base, 255), (150, 275, 900, 345)))
        cases.append((base, (150, -1, 900, 345)))
        cases.append((base, (150, 275, 1200, 345)))
        touching = base.copy(); cv2.rectangle(touching, (150, 302), (158, 316), (0, 0, 0), -1)
        cases.append((touching, (150, 275, 900, 345)))
        multiline = np.full_like(base, 255)
        for baseline in (300, 333):
            cv2.putText(multiline, 'ACTUAL TEXT', (190, baseline),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 50, 50), 1)
        cases.append((multiline, (150, 275, 900, 345)))
        for image, bounds in cases:
            with self.subTest(bounds=bounds, ink=int((image < 185).sum())):
                reader = Mock(return_value='不应采用')
                self.assertEqual(_native_option_line_text(image, bounds, 310, 25, reader), '')
                reader.assert_not_called()

    def test_empty_local_read_keeps_nonempty_full_page_text(self):
        image, view, group = native_case()
        reader = Mock(return_value='')
        apply_native_exam_controls(image, view, [group], line_reader=reader)
        self.assertEqual([o.text for o in view.exam.questions[0].options], ['漏读正文甲', '错字正文乙'])
        self.assertEqual(reader.call_count, 2)

    def test_continuation_outside_narrow_cv_row_is_not_lost(self):
        image, view, group = native_case(('首行及完整续行', '错字正文乙'))
        first = group['choices'][0]
        first['bounds'] = (100, 292, 900, 328)
        cv2.putText(image, 'CONTINUED TEXT', (190, 348),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 50, 50), 1)
        reader = Mock(return_value='只有首行')
        apply_native_exam_controls(image, view, [group], line_reader=reader)
        self.assertEqual([o.text for o in view.exam.questions[0].options], ['首行及完整续行', '错字正文乙'])
        reader.assert_not_called()

    def test_detected_checkbox_rows_also_keep_text_with_a_continuation_outside_the_band(self):
        image, view, group = native_case(('首行及完整续行', '错字正文乙'))
        for cy in (310, 390):
            cv2.rectangle(image, (108, cy-20), (148, cy+20), (225, 225, 225), 2)
        cv2.putText(image, 'CONTINUED TEXT', (190, 348),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 50, 50), 1)
        group.update(choices=[], type_bounds=(100, 200, 210, 222))
        reader = Mock(return_value='只有首行')
        self.assertEqual(apply_native_exam_controls(image, view, [group], line_reader=reader), ['2'])
        self.assertEqual([o.text for o in view.exam.questions[0].options], ['首行及完整续行', '错字正文乙'])
        reader.assert_not_called()

    def test_judgment_short_label_reader_contract_is_unchanged(self):
        image, view, group = native_case(('对', '错'), kind='判断题')
        reader = Mock(return_value='不应采用')
        apply_native_exam_controls(image, view, [group], line_reader=reader)
        self.assertEqual([o.text for o in view.exam.questions[0].options], ['对', '错'])
        reader.assert_not_called()

    def test_identical_verified_text_restores_identity_and_feedback_mapping_across_scans(self):
        questions = []
        for words in [('漏读正文甲', '错字正文乙'), ('另一漂移甲', '另一漂移乙')]:
            image, view, group = native_case(words)
            apply_native_exam_controls(image, view, [group],
                line_reader=Mock(side_effect=['完整正文甲']*2+['完整正文乙']*2))
            questions.append(view.exam.questions[0])
        self.assertEqual(question_identity(questions[0]), question_identity(questions[1]))
        memory = ExamRetryMemory()
        memory.observe(ExamFeedback(questions[0], ['B'], 'correct'))
        self.assertEqual(memory.confirmed(questions[1]), ['B'])
        self.assertTrue(questions[1].options[0].selected)
        self.assertFalse(questions[1].options[1].selected)

    def test_full_width_container_uses_left_column_consensus_across_scroll(self):
        images, views, groups = [], [], []
        for shift, drift in ((0, '漂移正文甲'), (200, '漂移正文乙')):
            image = np.full((1000, 2560, 3), 255, np.uint8)
            q = question('2'); q.kind = '多选题'
            view = page([q]); view.width = 2560
            choices, words = [], [q.start]
            for index, letter in enumerate('AB'):
                cy = 310 + index * 80 + shift
                cv2.putText(image, 'ACTUAL OPTION ' + str(index), (190, cy + 7),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 50, 50), 1)
                text = drift + letter
                words.append(line(text, 190, cy - 12))
                choices.append(dict(letter=letter, bounds=(100, cy - 35, 1902, cy + 35),
                    control_bounds=(110, cy - 25, 147, cy + 25), selected=index == 0, offscreen=False))
            view.lines = words
            groups.append(dict(number='2', key='native-question', kind='多选题',
                bounds=(100, 200 + shift, 1902, 460 + shift),
                stem_bounds=(100, 200 + shift, 1902, 235 + shift),
                option_bounds=(100, 240 + shift, 1902, 430 + shift), choices=choices))
            images.append(image); views.append(view)
        reader = Mock(side_effect=['完整正文甲'] * 2 + ['完整正文乙'] * 2
                                + ['完整正文甲'] * 2 + ['完整正文乙'] * 2)
        apply_native_exam_controls(images[0], views[0], [groups[0]], line_reader=reader)
        apply_native_exam_controls(images[1], views[1], [groups[1]], line_reader=reader)
        self.assertEqual(reader.call_count, 8)
        first, second = (view.exam.questions[0] for view in views)
        self.assertTrue(first.complete and second.complete)
        self.assertEqual([o.text for o in first.options], ['完整正文甲', '完整正文乙'])
        self.assertEqual([o.text for o in second.options], ['完整正文甲', '完整正文乙'])
        self.assertEqual(question_identity(first), question_identity(second))

    def test_real_option_content_and_native_key_changes_still_change_identity(self):
        identities = []
        for text, key in [('完整正文乙', 'native-question'), ('真实变更正文', 'native-question'),
                          ('完整正文乙', 'another-native-question')]:
            image, view, group = native_case(); group['key'] = key
            apply_native_exam_controls(image, view, [group],
                line_reader=Mock(side_effect=['完整正文甲']*2+[text]*2))
            identities.append(question_identity(view.exam.questions[0]))
        self.assertEqual(len(set(identities)), 3)


if __name__ == '__main__':
    unittest.main()
