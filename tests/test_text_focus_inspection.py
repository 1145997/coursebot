import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest

from coursebot.automation import NavigationFailed
from coursebot.course_state import CourseSnapshot
from test_exam_recovery import worker
from coursebot.vision import PageView


class TextFocusInspectionTests(unittest.TestCase):
    def setup_worker(self):
        w,_=worker(PageView(1400,1000,[]))
        reader=Mock()
        reader.read.return_value=CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_question_controls=[
            dict(key='question5',number='5',identity='a'*64,fields_complete=True,
                 fields=[dict(token='1:edit',mode='ueditor_visual',offscreen=False)])])
        reader.inspect_exam_text_focus.return_value=dict(error='target root differs',stages=[])
        w._prepare_window_capture=Mock();w._new_browser_reader=Mock(return_value=reader)
        w._require_input_foreground=Mock();w._start=Mock();w._main_loop=Mock()
        return w,reader

    def test_probe_saves_actual_run_binding_without_solving_typing_or_submitting(self):
        w,reader=self.setup_worker();w.log_file=Path('run_probe.log')
        with TemporaryDirectory() as folder,patch('coursebot.automation.LOG_DIR',Path(folder)):
            w._inspect_text_focus()
            data=json.loads((Path(folder)/'text_focus_probe.json').read_text('utf-8'))
        self.assertEqual(data['run_log'],'run_probe.log')
        self.assertEqual(data['question_key'],'question5')
        self.assertEqual(data['diagnostic']['error'],'target root differs')
        reader.inspect_exam_text_focus.assert_called_once()
        reader.set_exam_text.assert_not_called();w.llm.solve_text.assert_not_called()
        w._submit_exam.assert_not_called();w._scroll_exam.assert_not_called()

    def test_dry_run_ambiguous_editor_and_unconfirmed_scope_do_not_probe(self):
        for case in ['dry','ambiguous','scope']:
            w,reader=self.setup_worker()
            if case=='dry':w.settings.dry_run=True
            elif case=='ambiguous':reader.read.return_value.quiz_question_controls*=2
            else:reader.read.return_value.complete=False
            if case=='dry':w._inspect_text_focus()
            else:
                with self.assertRaises(NavigationFailed):w._inspect_text_focus()
            reader.inspect_exam_text_focus.assert_not_called()
            reader.set_exam_text.assert_not_called();w.llm.solve_text.assert_not_called()

    def test_unknown_current_value_can_be_diagnosed_but_never_filled(self):
        w,reader=self.setup_worker()
        group=reader.read.return_value.quiz_question_controls[0]
        group.update(fields_complete=False,fields_structure_complete=True)
        group['fields'][0].update(mode='ueditor',value_known=False)
        with TemporaryDirectory() as folder,patch('coursebot.automation.LOG_DIR',Path(folder)):
            w._inspect_text_focus()
            data=json.loads((Path(folder)/'text_focus_probe.json').read_text('utf-8'))
        self.assertFalse(data['diagnostic']['read_state']['value_known'])
        reader.inspect_exam_text_focus.assert_called_once()
        reader.set_exam_text.assert_not_called();w.llm.solve_text.assert_not_called()


if __name__=='__main__':unittest.main()
