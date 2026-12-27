"""可变单选圆钮须有完整容器及首尾/行距证据，缺钮不能重新编号。"""
import unittest

import cv2
import numpy as np

from coursebot.exam_retry import ExamRetryMemory
from coursebot.vision import apply_native_exam_controls, read_exam_feedback
from test_exam_recovery import line, question, page


def radio_case(count=3, *, calibrated=False, review=False, selected=(), card_margin=0):
    q = question('1')
    q.text = '完整的单选题干'
    q.start = line('1【单选题】完整的单选题干', 100, 100)
    view = page([q]); view.exam.review = review
    image = np.full((1000, 1400, 3), 255, np.uint8)
    for index in range(count):
        cy = 300+index*80
        chosen = chr(65+index) in selected
        cv2.circle(image, (120, cy), 20, (255, 140, 0) if chosen else (225, 225, 225), -1 if chosen else 2)
        view.lines.append(line(f'实际单选正文{index+1}', 180, cy-12))
    end = 300+(count-1)*80+40
    target = dict(number='1', key='single-question-1', kind='单选题', bounds=(100, 100, 900, end),
        stem_bounds=(100, 100, 900, 230), type_bounds=(100, 100, 210, 120), choices=[], option_bounds=None)
    if review:
        card_top = end+10
        anchor_top = card_top+25+card_margin
        card_bottom = anchor_top+55
        target.update(bounds=(100, 100, 900, card_bottom), review_bounds=(150, anchor_top, 350, anchor_top+26))
        cv2.rectangle(image, (100, card_top), (900, card_bottom), (244, 246, 250), -1)
        view.lines.append(line('我的答案：B', 150, anchor_top, 180, 26))
        cv2.line(image, (840, anchor_top+14), (850, anchor_top+24), (0, 180, 0), 4)
        cv2.line(image, (850, anchor_top+24), (872, anchor_top), (0, 180, 0), 4)
    groups = [target]
    if calibrated:
        groups.append(dict(number='9', key='native-column-reference', kind='单选题', bounds=(100, -500, 900, -100),
            choices=[dict(letter='A', control_bounds=(100, -420, 140, -380)),
                     dict(letter='B', control_bounds=(100, -340, 140, -300))]))
    return q, view, image, groups


class VariableRadioTests(unittest.TestCase):
    def test_complete_two_to_eight_radios_recover_in_both_column_modes(self):
        for count in range(2, 9):
            for calibrated in (False, True):
                with self.subTest(count=count, calibrated=calibrated):
                    q, view, image, groups = radio_case(count, calibrated=calibrated)
                    self.assertEqual(apply_native_exam_controls(image, view, groups), ['1'])
                    self.assertTrue(q.complete)
                    self.assertEqual([o.letter for o in q.options], [chr(65+i) for i in range(count)])
                    self.assertEqual([o.text for o in q.options], [f'实际单选正文{i+1}' for i in range(count)])

    def test_control_antialias_rounding_within_native_box_is_accepted(self):
        for count in (2, 4):
            with self.subTest(count=count):
                q, view, image, groups = radio_case(count)
                # 原生容器左边界比圆钮检测轮廓内缩 2px，属于真实抗锯齿取整误差。
                for field in ('bounds', 'stem_bounds', 'type_bounds'):
                    x0, y0, x1, y1 = groups[0][field]
                    groups[0][field] = (x0+2, y0, x1, y1)
                self.assertEqual(apply_native_exam_controls(image, view, groups), ['1'])
                self.assertTrue(q.complete)
                self.assertEqual([o.letter for o in q.options], [chr(65+i) for i in range(count)])

    def test_calibrated_native_column_accepts_one_pixel_antialias_rounding(self):
        q, view, image, groups = radio_case(4, calibrated=True)
        # 实页底部单选题：同型题的原生列校准圆钮，目标题圆钮轮廓比容器左边界外扩 1px。
        for field in ('bounds', 'stem_bounds', 'type_bounds'):
            x0, y0, x1, y1 = groups[0][field]
            groups[0][field] = (x0+1, y0, x1, y1)
        self.assertEqual(apply_native_exam_controls(image, view, groups), ['1'])
        self.assertTrue(q.complete)
        self.assertEqual([o.letter for o in q.options], list('ABCD'))

    def test_uncalibrated_one_pixel_outline_rounding_recovers_first_visible_question(self):
        q, view, image, groups = radio_case(4)
        # 复现顶部首个单选：原生未暴露 radio 子树且无同型列样本，圆钮检测轮廓
        # 比容器左边界外扩 1px；不能因此把完整题判为不完整并跳过作答。
        for field in ('bounds', 'stem_bounds', 'type_bounds'):
            x0, y0, x1, y1 = groups[0][field]
            groups[0][field] = (x0+1, y0, x1, y1)
        self.assertEqual(apply_native_exam_controls(image, view, groups), ['1'])
        self.assertTrue(q.complete)
        self.assertEqual([o.letter for o in q.options], list('ABCD'))

    def test_consecutive_unlabeled_top_single_choice_questions_all_recover(self):
        # 同卷开头连续两道单选都未暴露原生选项子树且都有 1px 轮廓取整误差时，
        # 不能只恢复第一题而把第二题继续留在缺题状态。
        view = page([question('1'), question('2')], total=2)
        view.height = 1200
        view.lines = []
        image = np.full((1200, 1400, 3), 255, np.uint8)
        groups = []
        for index, (number, top) in enumerate((('1', 100), ('2', 620))):
            q = view.exam.questions[index]
            q.kind = '单选题'
            q.text = f'完整的单选题干{number}'
            q.start = line(f'{number}【单选题】完整的单选题干{number}', 100, top)
            q.options = []
            view.lines.append(q.start)
            for option_index in range(4):
                cy = top + 200 + option_index * 80
                cv2.circle(image, (120, cy), 20, (225, 225, 225), 2)
                view.lines.append(line(f'题目{number}单选正文{option_index+1}',
                                       180, cy-12))
            groups.append(dict(
                number=number, key=f'single-question-{number}', kind='单选题',
                bounds=(101, top, 901, top+480),
                stem_bounds=(101, top, 901, top+130),
                type_bounds=(101, top, 211, top+20),
                choices=[], option_bounds=None))
        self.assertEqual(apply_native_exam_controls(image, view, groups), ['1', '2'])
        self.assertTrue(all(q.complete for q in view.exam.questions))
        for number, q in zip(('1', '2'), view.exam.questions):
            self.assertEqual([o.text for o in q.options],
                             [f'题目{number}单选正文{i}' for i in range(1, 5)])

    def test_control_materially_outside_native_box_is_still_rejected(self):
        q, view, image, groups = radio_case()
        for field in ('bounds', 'stem_bounds', 'type_bounds'):
            x0, y0, x1, y1 = groups[0][field]
            groups[0][field] = (x0+5, y0, x1, y1)
        self.assertEqual(apply_native_exam_controls(image, view, groups), [])
        self.assertFalse(q.complete)

    def test_three_options_missing_middle_cannot_masquerade_as_two(self):
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated):
                q, view, image, groups = radio_case(calibrated=calibrated)
                cv2.rectangle(image, (90, 355), (150, 405), (255, 255, 255), -1)
                self.assertEqual(apply_native_exam_controls(image, view, groups), [])
                self.assertFalse(q.complete)

    def test_missing_first_middle_last_or_alternating_radios_are_rejected(self):
        for missing in [(0,), (2,), (4,), (1, 3)]:
            for calibrated in (False, True):
                with self.subTest(missing=missing, calibrated=calibrated):
                    q, view, image, groups = radio_case(5, calibrated=calibrated)
                    for index in missing:
                        cy = 300+index*80
                        cv2.rectangle(image, (90, cy-25), (150, cy+25), (255, 255, 255), -1)
                    self.assertEqual(apply_native_exam_controls(image, view, groups), [])
                    self.assertFalse(q.complete)

    def test_clipped_question_container_or_stem_cannot_claim_complete(self):
        for change in ['top', 'bottom', 'left', 'stem']:
            with self.subTest(change=change):
                q, view, image, groups = radio_case()
                if change == 'top': groups[0]['bounds'] = (100, -10, 900, 500)
                elif change == 'bottom': groups[0]['bounds'] = (100, 100, 900, 1100)
                elif change == 'left': groups[0]['bounds'] = (-10, 100, 900, 500)
                else: groups[0]['stem_bounds'] = (100, 90, 900, 230)
                self.assertEqual(apply_native_exam_controls(image, view, groups), [])
                self.assertFalse(q.complete)

    def test_misaligned_column_or_changed_radius_is_not_renumbered(self):
        for change in ['column', 'radius']:
            with self.subTest(change=change):
                q, view, image, groups = radio_case()
                cv2.rectangle(image, (90, 355), (155, 405), (255, 255, 255), -1)
                cv2.circle(image, (132 if change == 'column' else 120, 380), 12 if change == 'radius' else 20,
                           (225, 225, 225), 2)
                self.assertEqual(apply_native_exam_controls(image, view, groups), [])
                self.assertFalse(q.complete)

    def test_missing_option_text_is_not_an_accepted_candidate(self):
        q, view, image, groups = radio_case()
        view.lines.pop(1)
        apply_native_exam_controls(image, view, groups)
        self.assertFalse(q.complete)

    def test_native_coordinates_are_rebased_without_changing_order(self):
        q, view, image, groups = radio_case(selected=('B',))
        for field in ['bounds', 'stem_bounds', 'type_bounds']:
            x0, y0, x1, y1 = groups[0][field]
            groups[0][field] = (x0+50, y0+100, x1+50, y1+100)
        self.assertEqual(apply_native_exam_controls(image, view, groups, left=50, top=100), ['1'])
        self.assertEqual([o.letter for o in q.options if o.selected], ['B'])
        self.assertEqual([o.control_center[1] for o in q.options], [300, 380, 460])


class GradedVariableRadioTests(unittest.TestCase):
    def test_three_option_review_uses_card_border_not_text_anchor_as_option_end(self):
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated):
                q, view, image, groups = radio_case(calibrated=calibrated, review=True, selected=('B',), card_margin=15)
                self.assertEqual(apply_native_exam_controls(image, view, groups), ['1'])
                self.assertTrue(q.complete)
                self.assertEqual([o.letter for o in q.options], list('ABC'))
                feedback = read_exam_feedback(image, view.lines, [q], view.width)
                self.assertEqual(feedback[0].answer, ['B'])
                self.assertEqual(feedback[0].verdict, 'correct')
                memory = ExamRetryMemory(); memory.observe(feedback[0])
                self.assertEqual(memory.confirmed(q), ['B'])

    def test_review_padding_does_not_hide_a_missing_last_radio(self):
        q, view, image, groups = radio_case(review=True, card_margin=15)
        cv2.rectangle(image, (90, 435), (150, 485), (255, 255, 255), -1)
        self.assertEqual(apply_native_exam_controls(image, view, groups), [])
        self.assertFalse(q.complete)

    def test_unconfirmed_review_boundary_is_not_replaced_with_guessed_padding(self):
        q, view, image, groups = radio_case(review=True, card_margin=15)
        cv2.rectangle(image, (100, 510), (900, 620), (255, 255, 255), -1)
        # 留白中仍有无法绑定圆钮的实际正文像素，不能靠猜卡片 padding 放行。
        cv2.putText(image, 'unknown row', (180, 528), cv2.FONT_HERSHEY_SIMPLEX, .6, (60, 60, 60), 2)
        self.assertEqual(apply_native_exam_controls(image, view, groups), [])
        self.assertFalse(q.complete)

    def test_large_native_tail_padding_is_accepted_only_when_independently_blank(self):
        for review in (False, True):
            with self.subTest(review=review):
                q, view, image, groups = radio_case(4, review=review)
                if review:
                    cv2.rectangle(image, (100, 590), (900, 700), (255, 255, 255), -1)
                    groups[0].update(bounds=(100, 100, 900, 700), review_bounds=(150, 650, 350, 676))
                    view.lines = [line for line in view.lines if '我的答案' not in line.text]
                else:
                    groups[0]['bounds'] = (100, 100, 900, 680)
                self.assertEqual(apply_native_exam_controls(image, view, groups), ['1'])
                self.assertTrue(q.complete)


if __name__ == '__main__':
    unittest.main()
