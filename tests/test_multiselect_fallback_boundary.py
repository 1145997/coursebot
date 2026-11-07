"""只有完整有效的模型语义失败才能触发多选枚举；全程使用离线替身。"""
import copy
import json
import unittest
from unittest.mock import Mock

from coursebot.automation import (ExamProgress, ExamRecoveryWait, ExamRoundRestart,
                                 StopAutomation)
from coursebot.config import Settings
from coursebot.exam_retry import question_identity, text_identity
from coursebot.llm import (LLMClient, LLMError, LLMStalledError,
                          RepeatedRejectedAnswer)
from coursebot.vision import ExamFeedback
from test_exam_recovery import page, question, worker


def reply(answer, reason="离线回复"):
    return (json.dumps(dict(answer=answer, reason=reason), ensure_ascii=False), "", {})


REJECTED = reply(["A"])


def client():
    value = LLMClient(Settings(llm_mode="local", local_model="offline-test-model"))
    value._chat = Mock(return_value=REJECTED)
    return value


def solve(value):
    return value.solve("独立离线多选题", dict(A="选项甲", B="选项乙", C="选项丙", D="选项丁"),
                       kind="多选题", feedback="平台已判原整组未通过",
                       rejected_answers=[["A"]], retry_scope="offline-course:chapter:question")


class MultiselectReplyBoundaryTests(unittest.TestCase):
    def assert_ordinary_error(self, value):
        with self.assertRaises(LLMError) as caught:
            solve(value)
        self.assertNotIsInstance(caught.exception, RepeatedRejectedAnswer)
        self.assertNotIsInstance(caught.exception, LLMStalledError)

    def test_invalid_answer_is_not_trimmed_into_rejected_group_or_a_failed_solve(self):
        invalid = {
            "A_plus_out_of_current_range_E": reply(["A", "E"]),
            "outside_supported_alphabet_I": reply(["I"]),
            "empty_list": reply([]),
            "string_instead_of_array": reply("A"),
            "empty_string_in_array": reply([""]),
            "combined_letters_in_one_item": reply(["AB"]),
            "null": reply(None),
            "number": reply([1]),
            "boolean": reply([True]),
            "nested_array": reply([["A"]]),
            "object": reply({"answer": "A"}),
            "duplicate": reply(["A", "A"]),
            "duplicate_after_normalization": reply(["A", " a "]),
            "reason_only": ('{"reason":"答案：A；旧组 A"}', "", {}),
            "answer_text_without_array": ('{"answer_text":"A","reason":"A"}', "", {}),
            "truncated_json": ('{"answer":["A"]', "", {}),
            "invalid_json_array": ('{"answer":["A",],"reason":"A"}', "", {}),
        }
        for label, bad in invalid.items():
            with self.subTest(reply_kind=label):
                value = client()
                value._chat.side_effect = [bad, REJECTED, REJECTED, REJECTED, REJECTED]
                self.assert_ordinary_error(value)
                self.assertEqual(value._chat.call_count, 1)
                self.assertEqual(value._rejected_group_failures, {})
                with self.assertRaises(RepeatedRejectedAnswer):
                    solve(value)
                with self.assertRaises(LLMStalledError):
                    solve(value)
                self.assertEqual(value._chat.call_count, 5)

    def test_invalid_reply_neither_consumes_nor_clears_existing_semantic_failure(self):
        value = client()
        value._chat.side_effect = [REJECTED, REJECTED, reply(["A", "E"]), REJECTED, REJECTED]
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        before = dict(value._rejected_group_failures)
        self.assert_ordinary_error(value)
        self.assertEqual(value._rejected_group_failures, before)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 5)

    def test_invalid_second_internal_reply_does_not_complete_a_failed_solve(self):
        value = client()
        value._chat.side_effect = [REJECTED, reply(["A", "E"]),
                                  REJECTED, REJECTED, REJECTED, REJECTED]
        self.assert_ordinary_error(value)
        self.assertEqual(value._rejected_group_failures, {})
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 6)

    def test_reason_letters_do_not_become_answer_letters_or_failed_solves(self):
        value = client()
        value._chat.return_value = reply(["B"], "A C D E I；答案：A；仅为解释正文")
        self.assertEqual(solve(value).letters, ["B"])
        self.assertEqual(value._rejected_group_failures, {})
        value._chat.assert_called_once()

    def test_normalized_valid_answer_uses_two_complete_solves_before_stalling(self):
        value = client()
        value._chat.return_value = reply([" a "], "其它字母 B C D 不参与答案")
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        self.assertEqual(value._chat.call_count, 2)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 4)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 4)

    def test_network_failure_does_not_authorize_fallback(self):
        value = client()
        value._chat.side_effect = [REJECTED, LLMError("离线模拟连接中断"),
                                  REJECTED, REJECTED, REJECTED, REJECTED]
        self.assert_ordinary_error(value)
        self.assertEqual(value._rejected_group_failures, {})
        with self.assertRaises(RepeatedRejectedAnswer):
            solve(value)
        with self.assertRaises(LLMStalledError):
            solve(value)
        self.assertEqual(value._chat.call_count, 6)


def fallback_worker(total=1, enumerate_enabled=True):
    q = question("1")
    q.kind = "多选题"
    q.native_key = "offline-native-multiselect"
    view = page([q], total=total)
    w, frame = worker(view)
    w.settings.exam_enumerate_wrong = enumerate_enabled
    w._course_controller.page_key = "offline-course:chapter@body"
    w._select_exam_options = Mock()
    w.llm.solve.side_effect = LLMStalledError("离线已完成两轮语义复核")
    progress = ExamProgress(total=total, initialized=True, in_retry=True,
                            retry_attempts=1, scope="offline-course:chapter")
    prior = ExamFeedback(copy.deepcopy(q), ["A"], "partial", "offline-feedback")
    progress.review_items["1"] = prior
    progress.review_feedback["1"] = (("A",), "partial")
    progress.memory.observe(prior)
    return q, view, w, frame, progress


class MultiselectFallbackWorkerBoundaryTests(unittest.TestCase):
    def test_stalled_complete_review_forces_plan_and_full_restart_without_platform_retry(self):
        q, view, w, frame, progress = fallback_worker()
        identity = question_identity(q)
        progress.model_resume_identity = identity
        progress.model_resume_context = ("old-context",)
        progress.answered["1"] = {"A"}
        with self.assertRaises(ExamRoundRestart) as caught:
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertIs(caught.exception.progress, progress)
        self.assertIn(identity, progress.force_multi_enumeration)
        self.assertIn(identity, progress.enumeration_plan)
        self.assertIn(identity, progress.enumeration_targets)
        candidate = set(progress.enumeration_plan[identity])
        self.assertTrue(candidate)
        self.assertTrue(candidate.issubset({text_identity(o.text) for o in q.options}))
        self.assertNotEqual(candidate, {text_identity(q.options[0].text)})
        self.assertEqual(progress.retry_attempts, 1)
        self.assertEqual(progress.answered, {})
        self.assertEqual(progress.model_resume_identity, "")
        self.assertIsNone(progress.model_resume_context)
        self.assertFalse(progress.submission_pending)
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_missing_other_question_review_stops_without_forcing_or_selecting(self):
        q, view, w, frame, progress = fallback_worker(total=2)
        with self.assertRaises(StopAutomation):
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertEqual(progress.force_multi_enumeration, set())
        self.assertEqual(progress.enumeration_plan, {})
        self.assertEqual(progress.retry_attempts, 1)
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_disabled_enumeration_still_stops_on_stalled_model(self):
        q, view, w, frame, progress = fallback_worker(enumerate_enabled=False)
        with self.assertRaises(StopAutomation):
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertEqual(progress.force_multi_enumeration, set())
        self.assertEqual(progress.enumeration_plan, {})
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_ordinary_model_failure_keeps_waiting_without_forcing_enumeration(self):
        q, view, w, frame, progress = fallback_worker()
        w.llm.solve.side_effect = LLMError("离线模拟网络或格式失败")
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertEqual(progress.force_multi_enumeration, set())
        self.assertEqual(progress.enumeration_plan, {})
        self.assertEqual(progress.retry_attempts, 1)
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_pending_submission_never_requests_model_or_consumes_candidate(self):
        q, view, w, frame, progress = fallback_worker()
        progress.submission_pending = True
        before = copy.deepcopy(progress.memory.multi_feedback)
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam_round(view, frame, _progress=progress)
        self.assertTrue(progress.submission_pending)
        self.assertEqual(progress.force_multi_enumeration, set())
        self.assertEqual(progress.enumeration_plan, {})
        self.assertEqual(progress.memory.multi_feedback, before)
        self.assertEqual(progress.retry_attempts, 1)
        w.llm.solve.assert_not_called()
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()

    def test_pending_submission_preserves_existing_enumeration_candidate(self):
        q, view, w, frame, progress = fallback_worker()
        identity = question_identity(q)
        progress.force_multi_enumeration.add(identity)
        progress.enumeration_plan[identity] = (text_identity(q.options[1].text),)
        progress.enumeration_targets[identity] = q.number
        progress.plans[q.number] = [q.options[1].letter]
        progress.submission_pending = True
        before = copy.deepcopy((progress.force_multi_enumeration, progress.enumeration_plan,
                                progress.enumeration_targets, progress.plans,
                                progress.memory.multi_feedback))
        with self.assertRaises(ExamRecoveryWait):
            w._handle_exam_round(view, frame, _progress=progress)
        after = (progress.force_multi_enumeration, progress.enumeration_plan,
                 progress.enumeration_targets, progress.plans, progress.memory.multi_feedback)
        self.assertEqual(after, before)
        self.assertTrue(progress.submission_pending)
        self.assertEqual(progress.retry_attempts, 1)
        w.llm.solve.assert_not_called()
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()


if __name__ == "__main__":
    unittest.main()
