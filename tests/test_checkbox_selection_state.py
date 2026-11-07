"""Checkbox ToggleState must survive native-subtree appearance after clicking."""
import unittest
from unittest.mock import Mock

from coursebot.accessibility import native_selection_state
from coursebot.automation import ExamProgress
from coursebot.vision import apply_native_exam_controls
from test_variable_checkbox_recovery import checkbox_case
from test_exam_recovery import worker


class NativeToggleStateTests(unittest.TestCase):
    def test_checkbox_uses_on_off_toggle_instead_of_selectionitem(self):
        self.assertTrue(native_selection_state('CheckBoxControl','checkbox',False,1,True))
        self.assertFalse(native_selection_state('CheckBoxControl','checkbox',True,0,True))

    def test_checkbox_unknown_or_indeterminate_is_not_forced_to_off(self):
        for state,available in [(None,True),(2,True),(0,False),(1,False)]:
            self.assertIsNone(native_selection_state('CheckBoxControl','checkbox',False,state,available))

    def test_custom_checkbox_role_also_uses_toggle(self):
        self.assertTrue(native_selection_state('','checkbox',False,1,1))

    def test_radio_and_tab_keep_selectionitem_state(self):
        self.assertFalse(native_selection_state('RadioButtonControl','radio',False,1,True))
        self.assertTrue(native_selection_state('','tab',True,0,True))
        self.assertIsNone(native_selection_state('','tab',None))


class CheckboxRescanTests(unittest.TestCase):
    def visible_native_case(self):
        q,view,image,groups=checkbox_case(selected=('B','E'))
        groups[0]['choices']=[dict(letter=chr(65+i),bounds=(100,y-35,900,y+35),
            control_bounds=(100,y-20,140,y+20),selected=False,offscreen=False)
            for i,y in enumerate([300,380,460,540,620])]
        return q,view,image,groups

    def test_false_native_default_does_not_override_filled_blue_checkboxes(self):
        q,view,image,groups=self.visible_native_case()
        apply_native_exam_controls(image,view,groups)
        self.assertTrue(q.complete)
        self.assertEqual({o.letter for o in q.options if o.selected},{'B','E'})

    def test_rescan_is_idempotent_when_native_subtree_returns(self):
        q,view,image,groups=self.visible_native_case()
        for _ in range(3):
            apply_native_exam_controls(image,view,groups)
            self.assertEqual({o.letter for o in q.options if o.selected},{'B','E'})

    def test_matching_existing_multiselect_does_not_toggle_again_before_submit(self):
        q,view,image,groups=self.visible_native_case();q.number='1';groups[0]['number']='1'
        view.exam.total=1;apply_native_exam_controls(image,view,groups)
        w,frame=worker(view);frame.image[:]=image;w._select_exam_options=Mock()
        self.assertTrue(w._handle_exam(view,frame,_progress=ExamProgress(total=1)))
        w._select_exam_options.assert_not_called();w.llm.solve.assert_not_called()
        w._submit_exam.assert_called_once()


if __name__=='__main__':unittest.main()
