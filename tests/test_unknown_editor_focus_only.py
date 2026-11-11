"""Unreadable editor focus is a separate capability and never a write token."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import test_accessible_text_questions as fixture
from coursebot.accessibility import AccessibilityActionError


def unknown_adapter():
    reader, _, target, focus, _, state, callback, _ = fixture.visual_adapter()
    state['value'] = None
    snapshot = reader.read()
    q = snapshot.quiz_question_controls[0]
    kwargs = dict(page_key=snapshot.page_key, question_key=q['key'],
                  question_number=q['number'], identity=q['identity'])
    return reader, snapshot, target, focus, kwargs, state, callback


class UnknownEditorFocusOnlyTests(unittest.TestCase):
    def assert_revoked(self, reader):
        for name in ('_controls', '_ancestors', '_offscreen', '_document_tokens',
                     '_exam_text_fields', '_exam_text_focus_fields'):
            self.assertFalse(getattr(reader, name), name)
        self.assertEqual(reader._snapshot_page_key, '')
        self.assertIsNone(reader.last_tree)

    def test_unknown_value_registers_only_separate_focus_capability(self):
        reader, snapshot, target, _, kwargs, _, callback = unknown_adapter()
        q = snapshot.quiz_question_controls[0]
        field = q['fields'][0]
        token = field['token']
        self.assertTrue(q['fields_structure_complete'])
        self.assertFalse(q['fields_complete'])
        self.assertFalse(field['value_known'])
        self.assertEqual(field['mode'], 'ueditor')
        self.assertEqual(reader._exam_text_fields, {})
        self.assertTrue(reader._exam_text_focus_fields[token]['focus_only'])
        self.assertEqual(reader._exam_text_focus_fields[token]['mode'], 'ueditor_visual')
        callback.reset_mock()
        target.GetPattern = Mock(wraps=target.GetPattern)
        with patch('coursebot.windows.is_foreground', return_value=True), \
                patch('coursebot.windows.replace_focused_text') as keyboard:
            result = reader.inspect_exam_text_focus(token, **kwargs)
        self.assertTrue(result['success'])
        self.assertTrue(result['inspection_only'])
        self.assertFalse(result['keyboard_attempted'])
        self.assertFalse(result['keyboard_sent'])
        self.assertFalse(reader.last_action_attempted)
        self.assertFalse(q['fields_complete'])
        self.assertFalse(field['value_known'])
        callback.assert_not_called()
        keyboard.assert_not_called()
        self.assertNotIn(10002, [call.args[0] for call in target.GetPattern.call_args_list])
        self.assert_revoked(reader)

    def test_normal_read_and_write_reject_even_temporarily_bound_focus_only_token(self):
        for method in ('read', 'write', 'target'):
            for temporary in (False, True):
                with self.subTest(method=method, temporary=temporary):
                    reader, snapshot, target, _, kwargs, _, _ = unknown_adapter()
                    token = snapshot.quiz_question_controls[0]['fields'][0]['token']
                    if temporary:
                        reader._exam_text_fields[token] = dict(reader._exam_text_focus_fields[token])
                    with patch('coursebot.windows.replace_focused_text') as keyboard:
                        with self.assertRaises(AccessibilityActionError):
                            if method == 'read':
                                reader.read_exam_text(token, **kwargs)
                            elif method == 'write':
                                reader.set_exam_text(token, 'must not be written', expected_value='', **kwargs)
                            else:
                                reader._exam_text_target(token, **kwargs)
                    target.SetFocus.assert_not_called()
                    keyboard.assert_not_called()
                    self.assertFalse(getattr(reader, 'last_action_attempted', False))

    def test_private_focus_helper_requires_explicit_focus_only_route(self):
        reader, snapshot, target, _, kwargs, _, _ = unknown_adapter()
        token = snapshot.quiz_question_controls[0]['fields'][0]['token']
        reader._exam_text_fields[token] = dict(reader._exam_text_focus_fields[token])
        with patch('coursebot.windows.replace_focused_text') as keyboard:
            with self.assertRaises(AccessibilityActionError):
                reader._focus_ueditor_target(token, kwargs)
        target.SetFocus.assert_not_called()
        keyboard.assert_not_called()

    def test_unknown_focus_still_requires_same_live_generation_scope_and_identity(self):
        for change in ('generation', 'scope_argument', 'live_scope', 'identity', 'number', 'key', 'stem'):
            with self.subTest(change=change):
                reader, snapshot, target, _, kwargs, _, _ = unknown_adapter()
                token = snapshot.quiz_question_controls[0]['fields'][0]['token']
                course = target
                while course.GetParentControl() is not None:
                    course = course.GetParentControl()
                if change == 'generation': reader._generation += 1
                elif change == 'scope_argument': kwargs['page_key'] = 'c:other@1'
                elif change == 'live_scope': course.url = course.url.replace('chapterId=k', 'chapterId=other')
                elif change == 'identity': kwargs['identity'] = 'f' * 64
                elif change == 'number': kwargs['question_number'] = '4'
                elif change == 'key': kwargs['question_key'] = 'question99'
                else:
                    next(c for c in course.walk() if c.Name.startswith('实际题干')).Name = 'Changed question'
                with patch('coursebot.windows.is_foreground', return_value=True), \
                        patch('coursebot.windows.Clicker') as clicker, \
                        patch('coursebot.windows.replace_focused_text') as keyboard:
                    result = reader.inspect_exam_text_focus(token, **kwargs)
                self.assertFalse(result['success'])
                target.SetFocus.assert_not_called()
                clicker.assert_not_called()
                keyboard.assert_not_called()
                self.assert_revoked(reader)

    def test_incomplete_duplicate_or_unreadable_contract_cannot_register_focus(self):
        for change in ('snapshot', 'quiz_kind', 'structure', 'identity', 'duplicate_question',
                       'duplicate_token', 'no_callback', 'bounds', 'not_ueditor'):
            with self.subTest(change=change):
                reader, snapshot, target, _, kwargs, _, _ = unknown_adapter()
                q = snapshot.quiz_question_controls[0]
                token = q['fields'][0]['token']
                if change == 'snapshot': snapshot.complete = False
                elif change == 'quiz_kind': snapshot.page_kind = 'video'
                elif change == 'structure': q['fields_structure_complete'] = False
                elif change == 'identity': q['identity'] = ''
                elif change == 'duplicate_question': snapshot.quiz_question_controls.append(deepcopy(q))
                elif change == 'duplicate_token': q['fields'].append(deepcopy(q['fields'][0]))
                elif change == 'no_callback': reader.set_text_value_reader(None)
                elif change == 'bounds': target.BoundingRectangle.right += 1
                else: target.AutomationId = 'ordinary_document'
                reader._register_exam_text_fields(snapshot)
                self.assertNotIn(token, reader._exam_text_focus_fields)
                with patch('coursebot.windows.Clicker') as clicker, \
                        patch('coursebot.windows.replace_focused_text') as keyboard:
                    result = reader.inspect_exam_text_focus(token, **kwargs)
                self.assertFalse(result['success'])
                target.SetFocus.assert_not_called()
                clicker.assert_not_called()
                keyboard.assert_not_called()
                self.assert_revoked(reader)

    def test_focus_only_retains_window_visibility_and_editor_shape_guards(self):
        for change in ('window', 'foreground', 'disabled', 'offscreen', 'label', 'holder', 'readonly', 'callback'):
            with self.subTest(change=change):
                reader, snapshot, target, _, kwargs, _, _ = unknown_adapter()
                token = snapshot.quiz_question_controls[0]['fields'][0]['token']
                if change == 'window': target.owner_hwnd = 2
                elif change == 'disabled': target.IsEnabled = False
                elif change == 'offscreen': target.IsOffscreen = True
                elif change == 'label':
                    reader._controls[snapshot.quiz_question_controls[0]['fields'][0]['label_token']].Name = '第2空：'
                elif change == 'holder': target.GetParentControl().AutomationId = 'other_holder'
                elif change == 'readonly': reader._exam_text_focus_fields[token]['read_only'] = True
                elif change == 'callback': reader._text_value_reader = None
                with patch('coursebot.windows.is_foreground', return_value=change != 'foreground'), \
                        patch('coursebot.windows.Clicker') as clicker, \
                        patch('coursebot.windows.replace_focused_text') as keyboard:
                    result = reader.inspect_exam_text_focus(token, **kwargs)
                self.assertFalse(result['success'])
                target.SetFocus.assert_not_called()
                clicker.assert_not_called()
                keyboard.assert_not_called()
                self.assert_revoked(reader)

    def test_unknown_focus_uses_existing_click_and_fresh_blink_proofs_without_keyboard(self):
        reader, _, target, _, _, state, _, caret = fixture.NativeCaretEditorFocusTests().visual_caret_adapter()
        state['value'] = None
        snapshot = reader.read()
        q = snapshot.quiz_question_controls[0]
        kwargs = dict(page_key=snapshot.page_key, question_key=q['key'], question_number=q['number'], identity=q['identity'])
        with patch('coursebot.windows.is_foreground', return_value=True), \
                patch('coursebot.windows.native_caret_snapshot', return_value=None), \
                patch('coursebot.windows.raw_native_caret_snapshot', return_value=None), \
                patch('coursebot.windows.Clicker') as clicker, \
                patch('coursebot.windows.replace_focused_text') as keyboard:
            clicker.return_value.click.return_value = None
            result = reader.inspect_exam_text_focus(q['fields'][0]['token'], **kwargs)
        self.assertTrue(result['success'])
        self.assertEqual(result['focus_proof_source'], 'visual_caret')
        clicker.return_value.click.assert_called_once_with(316, 356)
        self.assertGreaterEqual(caret.call_count, 1)
        keyboard.assert_not_called()
        self.assertFalse(q['fields_complete'])
        self.assert_revoked(reader)

    def test_focus_click_error_revokes_every_capability_without_keyboard(self):
        reader, snapshot, target, _, kwargs, _, _ = unknown_adapter()
        target.SetFocus.side_effect = lambda: True
        token = snapshot.quiz_question_controls[0]['fields'][0]['token']
        with patch('coursebot.windows.is_foreground', return_value=True), \
                patch('coursebot.windows.Clicker') as clicker, \
                patch('coursebot.windows.replace_focused_text') as keyboard:
            clicker.return_value.click.side_effect = RuntimeError('private failure must stay private')
            result = reader.inspect_exam_text_focus(token, **kwargs)
        self.assertFalse(result['success'])
        self.assertTrue(result['clicker']['attempted'])
        self.assertNotIn('private failure', str(result))
        keyboard.assert_not_called()
        self.assert_revoked(reader)

    def test_known_visual_values_keep_the_original_normal_read_contract(self):
        reader, snapshot, _, _, kwargs, _, _, _ = fixture.visual_adapter('existing value')
        token = snapshot.quiz_question_controls[0]['fields'][0]['token']
        self.assertIn(token, reader._exam_text_fields)
        self.assertEqual(reader._exam_text_focus_fields, {})
        self.assertEqual(reader.read_exam_text(token, **kwargs), 'existing value')


if __name__ == '__main__':
    unittest.main()
