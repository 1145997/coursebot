"""Batch solver contracts tested with synthetic questions and an offline provider."""
import json
import unittest
from unittest.mock import Mock

from coursebot.config import Settings
from coursebot.llm import LLMClient, LLMError


def choice(number=12, kind="单选题"):
    return dict(number=number, kind=kind, prompt="if (flag = true)\n    value += 1;",
                options={"A": "4", "B": "15", "C": "16"})


def text(number=81, count=2):
    return dict(number=number, kind="填空题", prompt="依次填写两项。", blank_count=count)


def row(number, *values):
    return dict(number=number, values=list(values))


def response(*rows):
    return json.dumps(dict(answers=list(rows)), ensure_ascii=False)


def client(body):
    value = LLMClient(Settings(llm_mode="local", local_model="qwen3:4b"))
    value._chat = Mock(return_value=(body, "", {}))
    return value


class PagedExamLLMTests(unittest.TestCase):
    def test_late_answer_order_does_not_change_identity_or_blank_order(self):
        records = [choice(), choice(14, "多选题"), text()]
        # The returned JSON rows can arrive in any order. Their number is required.
        value = client(response(row(81, "  x, y", "甲\n乙"), row(14, "C", "A"), row(12, "B")))
        answers = value.solve_paged_batch(records)
        self.assertEqual(answers, {12: ["B"], 14: ["A", "C"], 81: ["  x, y", "甲\n乙"]})
        self.assertEqual(list(answers), [12, 14, 81])
        value._chat.assert_called_once()
        self.assertEqual(json.loads(value._chat.call_args.args[1]), {"questions": records})
        self.assertGreaterEqual(value._chat.call_args.kwargs["output_tokens"], 512)

    def test_only_complete_batches_with_valid_values_are_returned(self):
        cases = [
            response(row(12, "A")),
            response(row(12, "A"), row(12, "A", "B")),
            response(row(12, "A"), row(82, "A", "B")),
            response(row("12", "A"), row(81, "A", "B")),
            response(row(True, "A"), row(81, "A", "B")),
            response(row(12, "A", "B"), row(81, "A", "B")),
            response(row(12, "D"), row(81, "A", "B")),
            response(row(12, "A"), row(81, "A")),
            response(row(12, "A"), row(81, "A", " ")),
            response(row(12, "A"), row(81, 2, "B")),
            '{"answers":[{"number":12,"number":13,"values":["A"]},{"number":81,"values":["A","B"]}]}',
            '{"answers":[{"number":12,"values":["A"]},{"number":81,"values":[NaN,"B"]}]}',
            '{"answers":[],"extra":"field"}',
            '```json\n{"answers":[]}\n```',
            "",
        ]
        for body in cases:
            with self.subTest(body=body):
                value = client(body)
                with self.assertRaises(LLMError):
                    value.solve_paged_batch([choice(), text()])
                value._chat.assert_called_once()

    def test_duplicate_multiple_choice_letters_are_not_deduplicated(self):
        value = client(response(row(12, "A", "A")))
        with self.assertRaises(LLMError):
            value.solve_paged_batch([choice(kind="多选题")])

    def test_invalid_inputs_fail_before_a_model_request(self):
        cases = [
            [],
            [choice(number=num) for num in range(1, 32)],
            [choice(), choice()],
            [dict(choice(), prompt="")],
            [dict(choice(), options={"A": "1", "B": ""})],
            [dict(choice(), options={"A": "1", "BB": "2"})],
            [text(count=True)],
            [text(count=0)],
        ]
        for records in cases:
            with self.subTest(records=records):
                value = client("")
                with self.assertRaises(LLMError):
                    value.solve_paged_batch(records)
                value._chat.assert_not_called()

    def test_full_batch_uses_selected_local_endpoint_and_larger_request_budget(self):
        value = LLMClient(Settings(llm_mode="local", local_model="qwen3:4b",
                                   max_tokens=512, local_api_url="http://127.0.0.1:11434/api/chat"))
        records = [text(number=number) for number in range(81, 111)]
        answers = response(*(row(number, "甲", "乙") for number in range(81, 111)))
        value.session.post = Mock(return_value=Mock(status_code=200, json=lambda: {"message": {"content": answers}}))
        self.assertEqual(len(value.solve_paged_batch(records)), 30)
        value.session.post.assert_called_once()
        call = value.session.post.call_args
        self.assertEqual(call.args, ("http://127.0.0.1:11434/api/chat",))
        payload = call.kwargs["json"]
        self.assertEqual(payload["model"], "qwen3:4b")
        self.assertEqual(payload["format"], "json")
        self.assertGreater(payload["options"]["num_predict"], 512)
        self.assertEqual(value.max_tokens, 512)

    def test_cloud_selected_provider_keeps_existing_request_path(self):
        value = LLMClient(Settings(llm_mode="cloud", model="test-configured-model"))
        value._post = Mock(return_value=(response(row(12, "A")), "", {}))
        self.assertEqual(value.solve_paged_batch([choice()]), {12: ["A"]})
        value._post.assert_called_once()
        self.assertEqual(value._post.call_args.args[0]["model"], "test-configured-model")


if __name__ == "__main__":
    unittest.main()
