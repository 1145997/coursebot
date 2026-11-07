"""同证据的旧整组重复请求有外层上限；全部模型回复均为离线替身。"""
import unittest
from unittest.mock import Mock, patch

from coursebot.automation import ExamProgress, ExamRecoveryWait, StopAutomation
from coursebot.config import Settings
from coursebot.llm import (LLMClient, LLMError, LLMStalledError,
                          RepeatedRejectedAnswer)
from coursebot.vision import ExamFeedback
from test_exam_recovery import page, question, worker


REJECTED_REPLY = ('{"answer":["A"],"reason":"离线测试回复"}', '', {})
VALID_REPLY = ('{"answer":["B"],"reason":"离线测试回复"}', '', {})


def client():
    value = LLMClient(Settings(llm_mode='local', local_model='qwen3:4b'))
    value._chat = Mock(return_value=REJECTED_REPLY)
    return value


def solve(value, **changes):
    args = dict(question='普通测试题', options={'A': '测试选项甲', 'B': '测试选项乙'},
        kind='多选题', feedback='平台对原整组判为未通过', rejected_answers=[['A']],
        retry_scope='test-course:test-chapter:native-question')
    args.update(changes)
    return value.solve(**args)


class ModelStagnationBudgetTests(unittest.TestCase):
    def test_two_failed_solves_use_four_chats_then_future_attempts_use_zero(self):
        value = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        self.assertEqual(value._chat.call_count, 2)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 4)
        for _ in range(5):
            with self.assertRaises(LLMStalledError):
                solve(value)
        self.assertEqual(value._chat.call_count, 4)

    def test_feedback_change_has_own_budget_without_erasing_old_context(self):
        value = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value, feedback='平台新增了本题真实批改反馈')
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 6)

    def test_changed_rejected_history_has_own_budget(self):
        value = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value, rejected_answers=[['A'], ['B']])
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 6)

    def test_same_history_order_or_whitespace_cannot_create_a_fresh_budget(self):
        value = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value, question='普通 Ａ 测试题', feedback='平台 反馈',
                  rejected_answers=[['A'], ['B']])
        with self.assertRaises(LLMStalledError):
            solve(value, question='普通a\n测试题', feedback='平台\n反馈',
                  rejected_answers=[['B'], ['A'], ['A']])
        self.assertEqual(value._chat.call_count, 4)

    def test_chapter_or_native_question_scope_change_has_own_budget(self):
        for changed_scope in ['test-course:other-chapter:native-question',
                              'test-course:test-chapter:other-question']:
            with self.subTest(scope=changed_scope):
                value = client()
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value)
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value, retry_scope=changed_scope)
                with self.assertRaises(LLMStalledError):
                    solve(value)
                self.assertEqual(value._chat.call_count, 6)

    def test_full_question_and_ordered_option_text_are_part_of_budget(self):
        long_prefix = '用于验证完整题面参与指纹的普通文字。' * 180
        variants = [
            dict(question=long_prefix + '结尾条件乙'),
            dict(options={'A': '新的测试选项甲', 'B': '测试选项乙'}),
            dict(options={'B': '测试选项乙', 'A': '测试选项甲'}),
        ]
        for change in variants:
            with self.subTest(change=list(change)):
                value = client()
                original = dict(question=long_prefix + '结尾条件甲')
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value, **original)
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value, **(original | change))
                with self.assertRaises(LLMStalledError):
                    solve(value, **original)
                self.assertEqual(value._chat.call_count, 6)

    def test_model_configuration_changes_have_separate_budgets(self):
        changes = [('mode', 'test-compatible-mode'), ('url', 'offline-test-endpoint'),
                   ('model', 'qwen3:4b-offline-config-test'), ('temperature', .2),
                   ('max_tokens', 1000), ('enable_thinking', True)]
        for field, changed in changes:
            with self.subTest(field=field):
                value = client()
                original = getattr(value, field)
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value)
                setattr(value, field, changed)
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value)
                setattr(value, field, original)
                with self.assertRaises(LLMStalledError):
                    solve(value)
                self.assertEqual(value._chat.call_count, 6)

    def test_prompt_change_has_own_budget_without_resetting_original(self):
        value = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        with patch('coursebot.llm.SYSTEM_PROMPT', '离线测试提示版本二'):
            with self.assertRaises(RepeatedRejectedAnswer):
                solve(value)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 6)

    def test_network_and_format_errors_neither_consume_nor_clear_semantic_budget(self):
        for failure in [LLMError('离线模拟网络暂错'), ('invalid-json-response', '', {})]:
            with self.subTest(failure=type(failure).__name__):
                value = client()
                value._chat.side_effect = [REJECTED_REPLY, REJECTED_REPLY, failure,
                                           REJECTED_REPLY, REJECTED_REPLY]
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value)
                with self.assertRaises(LLMError) as caught:
                    solve(value)
                self.assertNotIsInstance(caught.exception, RepeatedRejectedAnswer)
                self.assertNotIsInstance(caught.exception, LLMStalledError)
                with self.assertRaises(LLMStalledError):
                    solve(value)
                self.assertEqual(value._chat.call_count, 5)

    def test_interrupted_second_internal_chat_does_not_consume_semantic_budget(self):
        value = client()
        value._chat.side_effect = [REJECTED_REPLY, LLMError('离线模拟连接中断'),
                                   REJECTED_REPLY, REJECTED_REPLY,
                                   REJECTED_REPLY, REJECTED_REPLY]
        with self.assertRaises(LLMError) as caught:
            solve(value)
        self.assertNotIsInstance(caught.exception, RepeatedRejectedAnswer)
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 6)

    def test_valid_reply_does_not_erase_old_repeated_group_failures(self):
        value = client()
        value._chat.side_effect = [REJECTED_REPLY, REJECTED_REPLY, VALID_REPLY,
                                   REJECTED_REPLY, REJECTED_REPLY]
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        self.assertEqual(solve(value).letters, ['B'])
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 5)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 5)

    def test_explicitly_new_client_gets_new_budget(self):
        old = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(old)
        with self.assertRaises(LLMStalledError):
            solve(old)
        fresh = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(fresh)
        self.assertEqual(old._chat.call_count, 4)
        self.assertEqual(fresh._chat.call_count, 2)


class ModelStagnationAutomationTests(unittest.TestCase):
    def test_focus_and_geometry_changes_cannot_reset_client_budget(self):
        view = page([question('1')], total=1)
        w, _frame = worker(view)
        w._refresh_geometry = Mock(return_value=False)
        w.llm = value = client()
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(w.llm)
        w.window.left += 50
        w.window.width += 100
        w._window_dpi = 144
        w._reset_after_focus_wait()
        self.assertIs(w.llm, value)
        with self.assertRaises(LLMStalledError):
            solve(w.llm)
        w._reset_after_focus_wait()
        with self.assertRaises(LLMStalledError):
            solve(w.llm)
        self.assertEqual(value._chat.call_count, 4)

    def test_stalled_model_stops_worker_when_enumeration_is_disabled(self):
        q = question('1')
        q.kind = '多选题'
        q.native_key = 'offline-native-question'
        view = page([q], total=1)
        w, frame = worker(view)
        w._refresh_geometry = Mock(return_value=False)
        w._select_exam_options = Mock()
        w.settings.exam_enumerate_wrong = True
        w._course_controller.page_key = 'test-course:test-chapter@body'
        progress = ExamProgress(total=1, initialized=True, in_retry=True, retry_attempts=1)
        prior = ExamFeedback(q, ['A'], 'partial', 'offline-platform-feedback')
        progress.review_items['1'] = prior
        progress.memory.observe(prior)
        w.llm = value = client()

        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam(view, frame, _progress=progress)
        self.assertEqual(value._chat.call_count, 2)
        w.settings.exam_enumerate_wrong = False  # 关闭新枚举后仍保留有限停止。
        w.window.left += 40
        w._reset_after_focus_wait()
        with self.assertRaises(StopAutomation):
            w._handle_exam(view, frame, _progress=progress)
        self.assertEqual(value._chat.call_count, 4)
        self.assertIn('自动作答已停止', w._stop_reason)
        self.assertIs(w._exam_progress, progress)
        self.assertEqual(progress.retry_attempts, 1)
        self.assertIs(progress.review_items['1'], prior)
        self.assertFalse(progress.submission_pending)
        self.assertEqual(progress.memory.failed_multi_groups(q), [(['A'], 'partial')])
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()
        with self.assertRaises(StopAutomation):
            w._handle_exam(view, frame, _progress=progress)
        self.assertEqual(value._chat.call_count, 4)


if __name__ == '__main__':
    unittest.main()
