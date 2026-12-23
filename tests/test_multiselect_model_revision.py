"""A model revision cannot reuse a platform-rejected whole set or consume a new grading round."""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock

from coursebot.automation import ExamProgress, ExamRecoveryWait
from coursebot.config import Settings
from coursebot.llm import LLMClient, LLMError
from coursebot.exam_retry import ExamRetryMemory, question_identity
from coursebot.vision import ExamFeedback
from test_exam_recovery import question, page, worker


class MultiselectModelRevisionTests(unittest.TestCase):
    def client(self, *answers):
        client = LLMClient(Settings())
        client._chat = Mock(side_effect=[(answer, '', {}) for answer in answers])
        return client

    def test_known_failed_set_is_rechecked_and_only_model_revision_is_accepted(self):
        client = self.client('{"answer":["C","A"]}', '{"answer":["A","B","C"]}')
        result = client.solve('普通多选题', dict(A='甲', B='乙', C='丙'), kind='多选题',
            feedback='上一组部分正确', rejected_answers=[['A', 'C']])
        self.assertEqual(result.letters, ['A', 'B', 'C'])
        self.assertEqual(client._chat.call_count, 2)
        first, second = client._chat.call_args_list
        for call in (first, second):
            self.assertIn('A. 甲', call.args[1])
            self.assertIn('B. 乙', call.args[1])
            self.assertIn('C. 丙', call.args[1])
        self.assertIn('刚才返回的整组', second.args[1])

    def test_unchanged_failed_response_is_bounded_and_rejected(self):
        client = self.client('{"answer":["A"]}', '{"answer":["A"]}')
        with self.assertRaisesRegex(LLMError, '未改选或提交'):
            client.solve('多选题', dict(A='甲', B='乙'), kind='多选题', rejected_answers=[['A']])
        self.assertEqual(client._chat.call_count, 2)

    def test_model_cannot_alternate_between_two_previously_failed_groups(self):
        client = self.client('{"answer":["A","C"]}', '{"answer":["B"]}')
        with self.assertRaises(LLMError):
            client.solve('多选题', dict(A='甲', B='乙', C='丙'), kind='多选题',
                rejected_answers=[['A', 'C'], ['B']])
        self.assertEqual(client._chat.call_count, 2)

    def test_no_feedback_does_not_trigger_extra_model_call(self):
        client = self.client('{"answer":["A"]}')
        self.assertEqual(client.solve('多选题', dict(A='甲', B='乙'), kind='多选题').letters, ['A'])
        client._chat.assert_called_once()

    def test_invalid_whole_set_is_not_silently_trimmed_into_a_different_constraint(self):
        client = self.client()
        with self.assertRaisesRegex(LLMError, '不匹配'):
            client.solve('多选题', dict(A='甲', B='乙'), kind='多选题', rejected_answers=[['A', 'D']])
        client._chat.assert_not_called()

    def test_model_wait_keeps_review_without_starting_another_platform_retry(self):
        q = question('1'); q.kind = '多选题'
        view = page([q], total=1); w, frame = worker(view)
        w.settings.exam_enumerate_wrong = True
        progress = ExamProgress(total=1, initialized=True, in_retry=True, retry_attempts=1)
        prior = ExamFeedback(q, ('A',), 'partial', 'orange-mark')
        progress.review_items['1'] = prior
        w.llm.solve.side_effect = LLMError('model revision not ready')
        w._select_exam_options = Mock()
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(view, frame, _progress=progress)
        self.assertFalse(progress.failure_pending)
        self.assertEqual(progress.retry_attempts, 1)
        self.assertIs(progress.review_items['1'], prior)
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()


class MultiselectWholeHistoryTests(unittest.TestCase):
    def test_two_actual_failed_groups_survive_reload_and_do_not_exclude_any_members(self):
        q = question(); q.kind = '多选题'; memory = ExamRetryMemory()
        for answer, verdict in [(['A'], 'partial'), (['B'], 'wrong')]:
            memory.observe(ExamFeedback(q, answer, verdict))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'history.json'; memory.save(path, 'course:chapter')
            loaded = ExamRetryMemory(); loaded.load(path, 'course:chapter')
            self.assertEqual(loaded.failed_multi_groups(q), [(['A'], 'partial'), (['B'], 'wrong')])
            self.assertEqual(loaded.excluded(q), set())
            self.assertIsNone(loaded.wrong_answer_plan([ExamFeedback(q, ['B'], 'wrong')]))
            other = ExamRetryMemory(); other.load(path, 'other:chapter')
            self.assertEqual(other.failed_multi_groups(q), [])

    def test_whole_group_maps_by_text_when_letters_change(self):
        q = question(); q.kind = '多选题'; memory = ExamRetryMemory()
        memory.observe(ExamFeedback(q, ['A'], 'partial'))
        q.options[0].text, q.options[1].text = q.options[1].text, q.options[0].text
        self.assertEqual(memory.failed_multi_groups(q), [(['B'], 'partial')])
        q.options[1].text = '另外的选项'
        self.assertEqual(memory.failed_multi_groups(q), [])

    def test_incomplete_or_unknown_grading_never_enters_whole_history(self):
        q = question(); q.kind = '多选题'; memory = ExamRetryMemory()
        memory.observe(ExamFeedback(q, ['A'], 'unknown'))
        memory.observe(ExamFeedback(q, ['D'], 'wrong'))
        q.complete = False; memory.observe(ExamFeedback(q, ['A'], 'partial'))
        self.assertEqual(memory.multi_feedback, {})

    def test_conflicting_correct_and_failed_whole_set_is_not_overwritten(self):
        for first, second in [('partial', 'correct'), ('correct', 'wrong')]:
            q = question(); q.kind = '多选题'; memory = ExamRetryMemory()
            memory.observe(ExamFeedback(q, ['A'], first))
            with self.assertRaisesRegex(ValueError, '冲突'):
                memory.observe(ExamFeedback(q, ['A'], second))

    def test_corrupt_multi_history_is_ignored_without_affecting_single_history(self):
        q = question(); q.kind = '多选题'; key = question_identity(q)
        for entries in [None, [], [None], [dict(answer=['x','x'],verdict='partial')],
                        [dict(answer=['x'],verdict='correct')]]:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'history.json'
                path.write_text(json.dumps({'scope':{key:dict(kind='多选题',whole_feedback=entries)}}),encoding='utf-8')
                memory = ExamRetryMemory(); memory.load(path, 'scope')
                self.assertEqual(memory.multi_feedback, {})

    def test_automation_passes_all_actual_failed_groups_to_original_model(self):
        q = question(); q.kind = '多选题'; view = page([q], total=1); w, frame = worker(view)
        progress = ExamProgress(total=1, initialized=True, in_retry=True)
        for answer in [['A'], ['B']]:
            progress.memory.observe(ExamFeedback(q, answer, 'partial'))
        progress.review_items['1'] = ExamFeedback(q, ['B'], 'partial')
        w.llm.solve.return_value.letters = ['A', 'B']
        def select(target, letters):
            for option in target.options: option.selected = option.letter in letters
            return True
        w._select_exam_options = select
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        call = w.llm.solve.call_args
        self.assertEqual(call.kwargs['rejected_answers'], [['A'], ['B']])
        self.assertEqual(set(call.args[1]), {'A','B'})
        self.assertNotIn('excluded_letters', call.kwargs)


if __name__ == '__main__':
    unittest.main()
