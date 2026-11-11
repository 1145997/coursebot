"""已判对单空仅一次只读聚焦，聚焦成功也必须用新令牌逐空读回。"""
from dataclasses import replace
import json
from unittest.mock import Mock
import unittest

from coursebot.accessibility import AccessibilityActionError
from coursebot.automation import ExamProgress, ForegroundRecheck, NavigationFailed, StopAutomation
from coursebot.vision import ExamFeedback
from test_exam_text_flow import TextReader, setup


class FocusReader(TextReader):
    def __init__(self, *, recover=True):
        super().__init__(('已确认正文',))
        self.focused = False; self.recover = recover
        self.snapshots = []; self.read_tokens = []; self.focus_tokens = []
        self.change = None; self.after_probe = None
        self.probe_success = True

    def read(self):
        snapshot = super().read()
        group = snapshot.quiz_question_controls[0]
        group['fields'][0].update(mode='ueditor', read_only=None)
        if not (self.focused and self.recover):
            group['fields_complete'] = False; group['fields'][0]['value_known'] = False
        if self.change: self.change(snapshot)
        self.snapshots.append(snapshot)
        return snapshot

    def inspect_exam_text_focus(self, token, **kwargs):
        if token != f'{self.generation}:1': raise AccessibilityActionError('stale focus token')
        self.focus_tokens.append(token)
        self.focused = True; self.generation += 1  # 后端检查结束即废弃原令牌。
        if self.after_probe: self.after_probe()
        return dict(success=self.probe_success, inspection_only=True,
                    keyboard_sent=False, keyboard_attempted=False)

    def read_exam_text(self, token, **kwargs):
        self.read_tokens.append(token)
        return super().read_exam_text(token, **kwargs)


def confirmed_case(*, recover=True):
    w, _, q, progress = setup(('已确认正文',))
    reader = FocusReader(recover=recover)
    w._browser_reader = reader
    q.complete = False; q.text_review_structure_complete = True
    progress.in_retry = True
    graded = replace(q, complete=True)
    progress.memory.observe(ExamFeedback(graded, ['已确认正文'], 'correct'))
    return w, reader, q, progress


class ConfirmedTextReadonlyFocusTests(unittest.TestCase):
    def test_focus_itself_never_counts_or_writes_and_success_uses_entirely_new_read_tokens(self):
        w, reader, q, progress = confirmed_case()
        candidate = w._focus_confirmed_text_for_readback(q, progress)
        self.assertIsNotNone(candidate); self.assertFalse(q.complete)
        self.assertNotIn('token', candidate.text_fields[0])
        self.assertEqual(reader.focus_tokens, ['1:1'])
        self.assertEqual(progress.answered, {}); self.assertEqual(reader.inputs, [])
        w.llm.solve_text.assert_not_called(); w._submit_exam.assert_not_called()
        diagnostic = w._save_text_diagnostic.call_args.args[0]
        self.assertEqual(diagnostic['status'], 'focus_verified_fresh_read_required')
        self.assertNotIn('已确认正文', json.dumps(diagnostic, ensure_ascii=False))
        self.assertTrue(w._answer_exam_text(candidate, progress))
        self.assertEqual(progress.answered, {'5': {'已确认正文'}})
        self.assertTrue(all(int(token.split(':')[0]) >= 3 for token in reader.read_tokens))
        self.assertEqual(reader.inputs, []); self.assertEqual(w.quizzes_solved, 0)
        w.llm.solve_text.assert_not_called(); w._submit_exam.assert_not_called()

    def test_successful_focus_does_not_replace_unknown_current_value_with_the_old_correct_answer(self):
        w, reader, q, progress = confirmed_case(recover=False)
        candidate = w._focus_confirmed_text_for_readback(q, progress)
        with self.assertRaisesRegex(NavigationFailed, '当前值读取未确认'):
            w._answer_exam_text(candidate, progress)
        self.assertEqual(progress.answered, {}); self.assertEqual(reader.inputs, [])
        w.llm.solve_text.assert_not_called(); w._submit_exam.assert_not_called()
        self.assertIsNone(w._focus_confirmed_text_for_readback(q, progress))
        self.assertEqual(len(reader.focus_tokens), 1)

    def test_focus_is_once_per_identity_for_the_whole_run_even_with_new_progress(self):
        for success in (True, False):
            with self.subTest(success=success):
                w, reader, q, progress = confirmed_case(); reader.probe_success = success
                first = w._focus_confirmed_text_for_readback(q, progress)
                self.assertEqual(first is not None, success)
                self.assertIsNone(w._focus_confirmed_text_for_readback(q, progress))
                next_progress = ExamProgress(scope=progress.scope, in_retry=True, memory=progress.memory)
                self.assertIsNone(w._focus_confirmed_text_for_readback(q, next_progress))
                self.assertEqual(len(reader.focus_tokens), 1)
                self.assertEqual(reader.inputs, [])

    def test_wrong_ungraded_unidentified_or_non_retry_questions_never_request_focus(self):
        for change in ('wrong', 'ungraded', 'identity', 'structure', 'multi', 'not_retry',
                       'dry', 'verify', 'inspect', 'submission_pending', 'already_complete'):
            with self.subTest(change=change):
                w, reader, q, progress = confirmed_case()
                if change in ('wrong', 'ungraded'):
                    progress.memory.records.clear()
                    if change == 'wrong':
                        progress.memory.observe(ExamFeedback(replace(q, complete=True), ['已确认正文'], 'wrong'))
                elif change == 'identity': q.text_identity = ''
                elif change == 'structure': q.text_review_structure_complete = False
                elif change == 'multi': q.text_fields *= 2
                elif change == 'not_retry': progress.in_retry = False
                elif change == 'dry': w.settings.dry_run = True
                elif change == 'verify': w.verify_exam_only = True
                elif change == 'inspect': w.inspect_review_only = True
                elif change == 'submission_pending': progress.submission_pending = True
                else: q.complete = True
                self.assertIsNone(w._focus_confirmed_text_for_readback(q, progress))
                self.assertEqual(reader.snapshots, []); self.assertEqual(reader.focus_tokens, [])
                self.assertEqual(reader.inputs, []); w.llm.solve_text.assert_not_called()

    def test_changed_or_ambiguous_fresh_snapshot_does_not_use_old_field_token(self):
        for change in ('scope', 'incomplete', 'page_kind', 'videos', 'key', 'number', 'kind', 'identity',
                       'structure', 'count', 'duplicate', 'offscreen', 'clipped', 'mode', 'index',
                       'disabled', 'readonly', 'token'):
            with self.subTest(change=change):
                w, reader, q, progress = confirmed_case()
                def alter(snapshot):
                    group = snapshot.quiz_question_controls[0]; field = group['fields'][0]
                    if change == 'scope': snapshot.page_key = 'course:other@1'
                    elif change == 'incomplete': snapshot.complete = False
                    elif change == 'page_kind': snapshot.page_kind = 'video'
                    elif change == 'videos': snapshot.videos = [object()]
                    elif change == 'key': group['key'] = 'question6'
                    elif change == 'number': group['number'] = '6'
                    elif change == 'kind': group['kind'] = '简答题'
                    elif change == 'identity': group['identity'] = '2'*64
                    elif change == 'structure': group['fields_structure_complete'] = False
                    elif change == 'count': group['fields'] *= 2
                    elif change == 'duplicate': snapshot.quiz_question_controls *= 2
                    elif change == 'offscreen': field['offscreen'] = True
                    elif change == 'clipped': field['bounds'] = (100, 900, 800, 1100)
                    elif change == 'mode': field['mode'] = 'value'
                    elif change == 'index': field['index'] = 2
                    elif change == 'disabled': field['enabled'] = False
                    elif change == 'readonly': field['read_only'] = True
                    else: field['token'] = ''
                reader.change = alter
                self.assertIsNone(w._focus_confirmed_text_for_readback(q, progress))
                self.assertEqual(reader.focus_tokens, []); self.assertEqual(reader.inputs, [])
                self.assertEqual(progress.answered, {}); w.llm.solve_text.assert_not_called()

    def test_stop_and_foreground_change_before_during_or_after_focus_propagate_without_counting(self):
        for change in ('stop_before', 'front_before', 'stop_during_read', 'front_before_probe',
                       'stop_after_probe', 'front_after_probe'):
            with self.subTest(change=change):
                w, reader, q, progress = confirmed_case()
                if change == 'stop_before': w.stop_event.set()
                elif change == 'front_before': w._require_input_foreground.side_effect = ForegroundRecheck()
                elif change == 'stop_during_read': reader.change = lambda snapshot: w.stop_event.set()
                elif change == 'front_before_probe': w._require_input_foreground.side_effect = [None, ForegroundRecheck()]
                elif change == 'stop_after_probe': reader.after_probe = w.stop_event.set
                else: w._require_input_foreground.side_effect = [None, None, ForegroundRecheck()]
                expected = StopAutomation if change.startswith('stop') else ForegroundRecheck
                with self.assertRaises(expected): w._focus_confirmed_text_for_readback(q, progress)
                self.assertEqual(len(reader.focus_tokens), int(change.endswith('after_probe')))
                self.assertEqual(progress.answered, {}); self.assertEqual(reader.inputs, [])
                w.llm.solve_text.assert_not_called(); w._submit_exam.assert_not_called()

    def test_probe_claiming_keyboard_or_noninspection_success_is_not_accepted(self):
        for change in ('keyboard', 'not_inspection', 'error'):
            with self.subTest(change=change):
                w, reader, q, progress = confirmed_case()
                data = dict(success=True, inspection_only=True, keyboard_attempted=False, keyboard_sent=False)
                if change == 'keyboard': data['keyboard_attempted'] = True
                elif change == 'not_inspection': data['inspection_only'] = False
                else: data['error'] = 'unconfirmed'
                reader.inspect_exam_text_focus = Mock(return_value=data)
                self.assertIsNone(w._focus_confirmed_text_for_readback(q, progress))
                self.assertEqual(progress.answered, {}); self.assertEqual(reader.inputs, [])


if __name__ == '__main__':
    unittest.main()
