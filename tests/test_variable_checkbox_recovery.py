"""Variable option counts and bounded incomplete-question recovery."""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from coursebot.automation import ExamProgress, ExamRecoveryWait, NavigationFailed
from coursebot.vision import apply_native_exam_controls
from test_exam_recovery import line, question, page, worker


def checkbox_case(count=5, review=False, selected=()):
    q=question('5');q.kind='多选题';q.text='完整多选题干';q.start=line('5【多选题】完整多选题干',100,100)
    view=page([q]);view.exam.review=review
    image=np.full((1000,1400,3),255,np.uint8)
    for i in range(count):
        y=300+i*80
        color=(255,140,0) if chr(65+i) in selected else (225,225,225)
        cv2.rectangle(image,(100,y-20),(140,y+20),color,-1 if chr(65+i) in selected else 2)
        view.lines.append(line('选项正文'+str(i+1),180,y-12))
    end=300+(count-1)*80+40
    target=dict(number='5',key='question5',kind='多选题',bounds=(100,100,900,end),
        stem_bounds=(100,100,900,230),type_bounds=(100,100,210,120),choices=[])
    if review:target.update(bounds=(100,100,900,end+60),review_bounds=(100,end,210,end+25))
    return q,view,image,[target]


class VariableCheckboxTests(unittest.TestCase):
    def test_initial_multiselect_supports_variable_two_to_eight_options(self):
        for count in range(2,9):
            with self.subTest(count=count):
                q,view,image,groups=checkbox_case(count)
                self.assertEqual(apply_native_exam_controls(image,view,groups),['5'])
                self.assertEqual([o.letter for o in q.options],[chr(65+i) for i in range(count)])
                self.assertTrue(q.complete)

    def test_review_five_choices_keeps_selected_square_states(self):
        q,view,image,groups=checkbox_case(review=True,selected=('B','E'))
        self.assertEqual(apply_native_exam_controls(image,view,groups),['5'])
        self.assertEqual({o.letter for o in q.options if o.selected},{'B','E'})

    def test_missing_first_middle_or_last_checkbox_cannot_renumber_options(self):
        for index in (0,2,4):
            with self.subTest(index=index):
                q,view,image,groups=checkbox_case()
                y=300+index*80;cv2.rectangle(image,(95,y-25),(145,y+25),(255,255,255),-1)
                self.assertEqual(apply_native_exam_controls(image,view,groups),[])
                self.assertFalse(q.complete)

    def test_clipped_container_cannot_claim_complete_variable_option_count(self):
        q,view,image,groups=checkbox_case();groups[0]['bounds']=(100,100,900,1200)
        self.assertEqual(apply_native_exam_controls(image,view,groups),[])
        self.assertFalse(q.complete)

    def test_circular_text_shapes_are_not_checkbox_fallback(self):
        q,view,image,groups=checkbox_case();image[:]=255
        for i in range(5):cv2.circle(image,(120,300+i*80),20,(225,225,225),2)
        self.assertEqual(apply_native_exam_controls(image,view,groups),[])
        self.assertFalse(q.complete)


class BottomIncompleteTests(unittest.TestCase):
    def test_same_incomplete_bottom_has_two_adjustments_then_retains_progress(self):
        q=question('5');q.complete=False;view=page([q],total=5)
        w,frame=worker(view);w.settings.exam_enumerate_wrong=True
        progress=ExamProgress(total=5,answered={'1':{'C'},'2':{'B'},'3':{'B'}})
        with self.assertRaisesRegex(ExamRecoveryWait,'微调两次'):
            w._handle_exam(view,frame,_progress=progress)
        upward=[c for c in w._scroll_exam.call_args_list if c.kwargs.get('up')]
        self.assertEqual(len(upward),2)
        self.assertEqual(progress.answered,{'1':{'C'},'2':{'B'},'3':{'B'}})
        w._submit_exam.assert_not_called();w.llm.solve.assert_not_called()

    def test_legacy_nonpersistent_mode_also_has_bounded_scrolls(self):
        q=question('1');q.complete=False;view=page([q],total=1);w,frame=worker(view)
        with self.assertRaisesRegex(NavigationFailed,'持续空滚'):w._handle_exam(view,frame)
        self.assertEqual(sum(bool(c.kwargs.get('up')) for c in w._scroll_exam.call_args_list),2)
        w._submit_exam.assert_not_called()


if __name__=='__main__':unittest.main()
