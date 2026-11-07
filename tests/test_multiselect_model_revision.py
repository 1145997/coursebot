"""A model revision cannot reuse a platform-rejected whole set or consume a new grading round."""
import unittest
from unittest.mock import Mock

from coursebot.automation import ExamProgress, ExamRecoveryWait
from coursebot.config import Settings
from coursebot.llm import LLMClient, LLMError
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


if __name__ == '__main__':
    unittest.main()
