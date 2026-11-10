"""文本模型接口的完整结构和有限复核；所有请求均替身，不访问网络。"""
import json
import unittest
from unittest.mock import Mock

from coursebot.config import Settings
from coursebot.llm import LLMClient, LLMError, LLMStalledError


def reply(values, reason='离线回复'):
    return json.dumps(dict(answers=values, reason=reason), ensure_ascii=False), '', {}


def client(*responses):
    value = LLMClient(Settings(llm_mode='local', local_model='qwen3:4b'))
    value._chat = Mock(side_effect=list(responses))
    return value


class TextLLMTests(unittest.TestCase):
    def test_normal_single_field_uses_one_request_and_does_not_split_text(self):
        raw = reply([' 甲,乙 丙 ']); value = client(raw)
        result = value.solve_text('完整测试题干', 1)
        self.assertEqual(result.values, ['甲,乙 丙'])
        self.assertEqual(result.reason, '离线回复')
        self.assertEqual(result.raw, raw[0])
        self.assertGreaterEqual(result.latency, 0)
        self.assertEqual(value._chat.call_count, 1)
        self.assertTrue(value._chat.call_args.kwargs['json_mode'])
        self.assertTrue(value.local)

    def test_multi_field_order_and_duplicate_values_are_kept(self):
        value = client(reply(['乙', '甲', '甲']))
        self.assertEqual(value.solve_text('三个实际空', 3).values, ['乙', '甲', '甲'])
        self.assertEqual(value._chat.call_count, 1)

    def test_short_answer_uses_same_explicit_field_count(self):
        value = client(reply(['一句话，含 空格。']))
        self.assertEqual(value.solve_text('简答题干', 1, kind='简答题').values, ['一句话，含 空格。'])

    def test_invalid_arguments_and_rejected_evidence_make_no_requests(self):
        changes = [dict(question=''), dict(blank_count=True), dict(blank_count=0), dict(blank_count=-1),
            dict(blank_count='1'), dict(blank_count=1.0), dict(kind='单选题'), dict(kind=[]), dict(feedback=None),
            dict(rejected_answers='甲'), dict(rejected_answers=[[]]), dict(rejected_answers=[['甲', '乙']]),
            dict(rejected_answers=[[1]]), dict(rejected_answers=[[' ']])]
        for change in changes:
            with self.subTest(change=change):
                value = client(); args = dict(question='测试题干', blank_count=1); args.update(change)
                with self.assertRaises(LLMError): value.solve_text(**args)
                value._chat.assert_not_called()

    def test_malformed_answers_are_never_recovered_from_reason_or_split(self):
        bodies = ['```json\n{"answers":["甲"]}\n```', '答案：{"answers":["甲"]}',
            '[]', 'null', '{"answer_text":"甲"}', '{"answer":["甲"]}',
            '{"answers":"甲"}', '{"answers":{"1":"甲"}}', '{"answers":[]}',
            '{"answers":["甲","乙"]}', '{"answers":[1]}', '{"answers":[null]}',
            '{"answers":[""]}', '{"answers":["  "]}', '{"answers":[["甲"]]}',
            '{"reason":"answers:甲"}', '{"answers":["甲"],"reason":7}',
            '{"answers":["甲"]} extra', '{"answers":["甲"],"answers":["乙"]}',
            '{"answers":["甲"],"confidence":NaN}']
        for body in bodies:
            with self.subTest(body=body):
                value = client((body, '', {}))
                with self.assertRaises(LLMError) as caught: value.solve_text('题干', 1)
                self.assertNotIsInstance(caught.exception, LLMStalledError)
                self.assertEqual(value._chat.call_count, 1)

    def test_empty_content_does_not_adopt_reasoning_as_an_answer(self):
        value = client(('', '{"answers":["甲"]}', {}))
        with self.assertRaises(LLMError): value.solve_text('题干', 1)
        self.assertEqual(value._chat.call_count, 1)

    def test_new_group_with_failed_evidence_needs_only_one_request(self):
        value = client(reply(['乙']))
        self.assertEqual(value.solve_text('题干', 1, rejected_answers=[['甲']]).values, ['乙'])
        self.assertEqual(value._chat.call_count, 1)

    def test_repeated_failed_group_gets_exactly_one_extra_review(self):
        value = client(reply(['甲']), reply(['乙']))
        self.assertEqual(value.solve_text('题干', 1, feedback='真实判错', rejected_answers=[['甲']]).values, ['乙'])
        self.assertEqual(value._chat.call_count, 2)
        self.assertIn('仅再复核一次', value._chat.call_args.args[1])

    def test_two_known_failed_groups_cannot_be_alternated_or_generate_candidates(self):
        value = client(reply(['甲']), reply(['乙']))
        args = dict(question='题干', blank_count=1, rejected_answers=[['甲'], ['乙']])
        with self.assertRaises(LLMStalledError): value.solve_text(**args)
        self.assertEqual(value._chat.call_count, 2)
        with self.assertRaises(LLMStalledError): value.solve_text(**args)
        self.assertEqual(value._chat.call_count, 2)

    def test_failed_multifield_answer_is_ordered_not_a_set(self):
        value = client(reply(['乙', '甲']))
        result = value.solve_text('两个空', 2, rejected_answers=[['甲', '乙']])
        self.assertEqual(result.values, ['乙', '甲'])
        self.assertEqual(value._chat.call_count, 1)

    def test_transport_or_incomplete_second_reply_does_not_mark_semantic_stall(self):
        for invalid in [LLMError('离线连接失败'), ('{"answers":[""]}', '', {})]:
            with self.subTest(invalid=invalid):
                value = client(reply(['甲']), invalid, reply(['乙']))
                args = dict(question='题干', blank_count=1, rejected_answers=[['甲']])
                with self.assertRaises(LLMError) as caught: value.solve_text(**args)
                self.assertNotIsInstance(caught.exception, LLMStalledError)
                self.assertEqual(value.solve_text(**args).values, ['乙'])
                self.assertEqual(value._chat.call_count, 3)

    def test_new_actual_feedback_or_scope_has_a_separate_review_context(self):
        value = client(reply(['甲']), reply(['甲']), reply(['乙']), reply(['丙']))
        args = dict(question='题干', blank_count=1, rejected_answers=[['甲']], retry_scope='scope1')
        with self.assertRaises(LLMStalledError): value.solve_text(**args)
        self.assertEqual(value.solve_text(**args, feedback='新增真实批改').values, ['乙'])
        self.assertEqual(value.solve_text(**(args | dict(retry_scope='scope2'))).values, ['丙'])


if __name__ == '__main__':
    unittest.main()
