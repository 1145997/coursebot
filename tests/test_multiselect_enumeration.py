"""多选按真实整组反馈逐题推进，保留正确组；不操作桌面或调用模型。"""
import json
import tempfile
import unittest
from pathlib import Path

from coursebot.exam_retry import (ExamRetryMemory, MultiAnswersExhausted,
                                 question_identity, text_identity)
from coursebot.vision import ExamFeedback, QuizOption
from test_exam_recovery import line, question


def multi(number='1', count=4, letters=None):
    q = question(str(number))
    q.kind = '多选题'
    q.native_key = f'offline-question-{number}'
    q.options = [QuizOption(letter, f'测试选项{index}', line(f'测试选项{index}', 160, 300 + 60 * index))
                 for index, letter in enumerate(letters or list('ABCDEFGHI')[:count])]
    return q


def observe(memory, q, letters, verdict='wrong'):
    item = ExamFeedback(q, letters, verdict)
    memory.observe(item)
    return item


class MultiselectCandidateTests(unittest.TestCase):
    def test_two_distinct_actual_failed_groups_trigger_enumeration(self):
        q = multi()
        memory = ExamRetryMemory()
        observe(memory, q, ['A'])
        self.assertIsNone(memory.next_multi_answer(q))
        for _ in range(8):
            observe(memory, q, ['A'], 'partial')
        self.assertIsNone(memory.next_multi_answer(q))
        observe(memory, q, ['B'], 'partial')
        self.assertEqual(memory.next_multi_answer(q), list('ABCD'))
        self.assertEqual(memory.excluded(q), set())
        self.assertEqual(len(memory.failed_multi_groups(q)), 2)

    def test_force_bypasses_only_threshold_and_does_not_create_fake_feedback(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        self.assertIsNone(memory.next_multi_answer(q))
        for _ in range(3):
            self.assertEqual(memory.next_multi_answer(q, force=True), list('ABC'))
        self.assertEqual(memory.multi_feedback, {})
        self.assertEqual(memory.records, {})
        observe(memory, q, list('ABC'), 'partial')
        self.assertIsNone(memory.next_multi_answer(q))
        self.assertEqual(memory.next_multi_answer(q, force=True), list('AB'))

    def test_cardinality_then_actual_option_order_includes_singletons(self):
        q = multi(count=3, letters=['C', 'A', 'B'])
        memory = ExamRetryMemory()
        expected = [['C', 'A', 'B'], ['C', 'A'], ['C', 'B'], ['A', 'B'], ['C'], ['A'], ['B']]
        for candidate in expected:
            self.assertEqual(memory.next_multi_answer(q, force=True), candidate)
            observe(memory, q, candidate)
        with self.assertRaises(MultiAnswersExhausted):
            memory.next_multi_answer(q, force=True)

    def test_two_and_eight_options_cover_each_nonempty_group_once_then_exhaust(self):
        for count in (2, 8):
            with self.subTest(count=count):
                q = multi(count=count)
                memory = ExamRetryMemory()
                candidates = []
                for _ in range(2 ** count - 1):
                    candidate = memory.next_multi_answer(q, force=True)
                    self.assertTrue(candidate)
                    self.assertTrue(set(candidate).issubset(o.letter for o in q.options))
                    candidates.append(tuple(candidate))
                    observe(memory, q, candidate, 'partial' if len(candidate) > 1 else 'wrong')
                self.assertEqual(len(set(candidates)), 2 ** count - 1)
                self.assertEqual([len(c) for c in candidates], sorted((len(c) for c in candidates), reverse=True))
                self.assertEqual(candidates[0], tuple(o.letter for o in q.options))
                self.assertEqual(candidates[-count:], [(o.letter,) for o in q.options])
                for _ in range(2):
                    with self.assertRaises(MultiAnswersExhausted):
                        memory.next_multi_answer(q, force=True)

    def test_only_actual_wrong_or_partial_groups_are_skipped_not_their_members(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        observe(memory, q, list('ABC'), 'partial')
        observe(memory, q, list('AB'), 'wrong')
        self.assertEqual(memory.next_multi_answer(q), list('AC'))
        self.assertEqual(memory.excluded(q), set())
        self.assertEqual(memory.records, {})
        self.assertEqual(memory.next_multi_answer(q), list('AC'))
        self.assertEqual(len(memory.failed_multi_groups(q)), 2)

    def test_unknown_feedback_does_not_count_toward_threshold(self):
        q = multi()
        memory = ExamRetryMemory()
        for verdict in ('unknown', '', 'unreadable'):
            observe(memory, q, ['A'], verdict)
        self.assertIsNone(memory.next_multi_answer(q))
        self.assertEqual(memory.multi_feedback, {})

    def test_correct_group_is_fixed_even_after_force_or_old_failed_groups(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        observe(memory, q, ['A'], 'wrong')
        observe(memory, q, ['B'], 'partial')
        observe(memory, q, ['A', 'C'], 'correct')
        self.assertEqual(memory.next_multi_answer(q), ['A', 'C'])
        self.assertEqual(memory.next_multi_answer(q, force=True), ['A', 'C'])
        self.assertNotIn(question_identity(q), memory.redo_multi)

    def test_history_and_correct_group_map_by_text_after_option_reordering(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        observe(memory, q, list('ABC'), 'wrong')
        observe(memory, q, list('AB'), 'partial')
        q.options[0].text, q.options[1].text, q.options[2].text = (
            q.options[2].text, q.options[0].text, q.options[1].text)
        self.assertEqual(memory.next_multi_answer(q), ['A', 'B'])
        observe(memory, q, ['A', 'B'], 'correct')
        q.options[0].text, q.options[2].text = q.options[2].text, q.options[0].text
        self.assertEqual(memory.next_multi_answer(q, force=True), ['B', 'C'])

    def test_incomplete_ambiguous_or_unsupported_options_are_not_enumerated(self):
        variants = []
        q = multi(); q.complete = False; variants.append(q)
        q = multi(); q.text = ''; variants.append(q)
        q = multi(); q.options[0].text = ''; variants.append(q)
        q = multi(); q.options[0].text = q.options[1].text; variants.append(q)
        q = multi(); q.options[1].letter = q.options[0].letter; variants.append(q)
        variants.extend([multi(count=1), multi(count=9), multi(letters=['A', 'I'])])
        for q in variants:
            with self.subTest(options=len(q.options), complete=q.complete):
                self.assertIsNone(ExamRetryMemory().next_multi_answer(q, force=True))
        self.assertIsNone(ExamRetryMemory().next_multi_answer(question(), force=True))

    def test_changed_option_text_cannot_inherit_other_question_failures(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        observe(memory, q, ['A'])
        observe(memory, q, ['B'])
        q.options[0].text = '另一份实际选项文本'
        self.assertIsNone(memory.next_multi_answer(q))


class MultiselectRoundPlanTests(unittest.TestCase):
    def test_default_preserves_legacy_contract_and_enabled_flag_adds_multi(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        observe(memory, q, ['A'])
        last = observe(memory, q, ['B'], 'partial')
        self.assertIsNone(memory.wrong_answer_plan([last]))
        plan = memory.wrong_answer_plan([last], enable_multi=True)
        self.assertEqual(plan.targets, {question_identity(q): q.number})
        self.assertEqual(plan.answers[question_identity(q)], tuple(text_identity(o.text) for o in q.options))

    def test_forced_question_below_threshold_is_targeted_without_excluding_members(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        last = observe(memory, q, ['A'], 'partial')
        self.assertIsNone(memory.wrong_answer_plan([last], enable_multi=True))
        plan = memory.wrong_answer_plan([last], enable_multi=True, force_multi={question_identity(q)})
        self.assertEqual(plan.targets, {question_identity(q): '1'})
        self.assertEqual(len(plan.answers[question_identity(q)]), 3)
        self.assertEqual(memory.excluded(q), set())

    def test_plan_also_respects_actual_feedback_not_previously_observed(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        actual = ExamFeedback(q, list('ABC'), 'partial')
        plan = memory.wrong_answer_plan([actual], enable_multi=True, force_multi={question_identity(q)})
        self.assertEqual(plan.answers[question_identity(q)], ('测试选项0', '测试选项1'))
        self.assertEqual(memory.failed_multi_groups(q), [(list('ABC'), 'partial')])
        self.assertEqual(memory.excluded(q), set())

    def test_each_wrong_question_advances_in_one_round_while_correct_multi_is_fixed(self):
        first, second, correct = multi('1', 3), multi('2', 3), multi('3', 2)
        single = question('4'); single.native_key = 'offline-single-4'
        memory = ExamRetryMemory()
        observe(memory, first, list('ABC'))
        f1 = observe(memory, first, list('AB'), 'partial')
        observe(memory, second, list('ABC'))
        f2 = observe(memory, second, list('AC'), 'partial')
        f3 = observe(memory, correct, ['A'], 'correct')
        f4 = observe(memory, single, ['A'], 'wrong')
        plan = memory.wrong_answer_plan([f4, f2, f3, f1], enable_multi=True)
        self.assertEqual(list(plan.targets.values()), ['1', '2', '4'])
        self.assertEqual(plan.answers[question_identity(first)], ('测试选项0', '测试选项2'))
        self.assertEqual(plan.answers[question_identity(second)], ('测试选项0', '测试选项1'))
        self.assertEqual(plan.answers[question_identity(correct)], ('测试选项0',))
        self.assertEqual(plan.answers[question_identity(single)], ('选项乙',))
        self.assertEqual(len(plan.answers), 4)

    def test_multi_exhaustion_is_distinct_from_untriggered_plan(self):
        q = multi(count=2)
        memory = ExamRetryMemory()
        for letters in (['A', 'B'], ['A'], ['B']):
            last = observe(memory, q, letters)
        with self.assertRaisesRegex(MultiAnswersExhausted, '全部非空'):
            memory.wrong_answer_plan([last], enable_multi=True)

    def test_conflicting_correct_and_failed_feedback_cannot_become_a_plan(self):
        q, other = multi('1', 2), multi('2', 2)
        memory = ExamRetryMemory()
        observe(memory, q, ['A'], 'correct')
        observe(memory, other, ['A'])
        latest = observe(memory, other, ['B'])
        with self.assertRaises(ValueError):
            memory.wrong_answer_plan([ExamFeedback(q, ['A'], 'partial'), latest], enable_multi=True)


class MultiselectPersistenceTests(unittest.TestCase):
    def test_correct_multi_and_prior_failed_groups_survive_restart(self):
        q = multi(count=3)
        memory = ExamRetryMemory()
        observe(memory, q, ['A'])
        observe(memory, q, ['B'], 'partial')
        observe(memory, q, ['A', 'C'], 'correct')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'
            memory.save(path, 'scope')
            saved = json.loads(path.read_text(encoding='utf-8'))['scope'][question_identity(q)]
            self.assertNotIn('wrong', saved)
            self.assertEqual(len(saved['whole_feedback']), 2)
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.confirmed(q), ['A', 'C'])
            self.assertEqual(restored.next_multi_answer(q, force=True), ['A', 'C'])
            self.assertEqual(len(restored.failed_multi_groups(q)), 2)
            self.assertEqual(restored.records[question_identity(q)].wrong, set())
            self.assertNotIn(question_identity(q), restored.redo_multi)

    def test_correct_multi_without_failed_history_survives_restart(self):
        q = multi(count=3)
        memory = ExamRetryMemory(); observe(memory, q, ['A', 'B'], 'correct')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'; memory.save(path, 'scope')
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.confirmed(q), ['A', 'B'])
            self.assertEqual(restored.multi_feedback, {})

    def test_exhaustion_survives_restart_and_does_not_repeat_old_groups(self):
        q = multi(count=2)
        memory = ExamRetryMemory()
        for letters in (['A', 'B'], ['A'], ['B']):
            observe(memory, q, letters)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'; memory.save(path, 'scope')
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            with self.assertRaises(MultiAnswersExhausted):
                restored.next_multi_answer(q)

    def test_legacy_whole_feedback_loads_and_enumerates_without_new_fields(self):
        q = multi(count=3)
        entry = dict(kind='多选题', whole_feedback=[
            dict(answer=['测试选项0'], verdict='wrong'), dict(answer=['测试选项1'], verdict='partial')])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'
            path.write_text(json.dumps({'scope': {question_identity(q): entry}}), encoding='utf-8')
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.next_multi_answer(q), list('ABC'))
            other = ExamRetryMemory(); other.load(path, 'other-scope')
            self.assertEqual(other.multi_feedback, {})

    def test_invalid_or_conflicting_correct_record_is_rejected_atomically(self):
        q = multi(count=3)
        variants = [None, '测试选项0', [''], ['\u200b'], ['测试选项0', '测试选项0'],
                    [f'测试选项{i}' for i in range(9)], ['测试选项0']]
        for correct in variants:
            with self.subTest(correct=correct):
                entry = dict(kind='多选题', correct=correct,
                    whole_feedback=[dict(answer=['测试选项0'], verdict='wrong')])
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'history.json'
                    path.write_text(json.dumps({'scope': {question_identity(q): entry}}), encoding='utf-8')
                    restored = ExamRetryMemory(); restored.load(path, 'scope')
                    self.assertEqual(restored.records, {})
                    self.assertEqual(restored.multi_feedback, {})

    def test_disk_correct_group_is_never_truncated_to_matching_members(self):
        q = multi(count=3)
        entry = dict(kind='多选题', correct=['测试选项0', '当前题不存在的文本'], whole_feedback=[])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'
            path.write_text(json.dumps({'scope': {question_identity(q): entry}}), encoding='utf-8')
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.confirmed(q), [])
            self.assertIsNone(restored.next_multi_answer(q))

    def test_history_with_correct_verdict_is_not_inferred_as_a_correct_answer(self):
        q = multi(count=3)
        entry = dict(kind='多选题', whole_feedback=[dict(answer=['测试选项0'], verdict='correct')])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.json'
            path.write_text(json.dumps({'scope': {question_identity(q): entry}}), encoding='utf-8')
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.confirmed(q), [])
            self.assertEqual(restored.multi_feedback, {})


if __name__ == '__main__':
    unittest.main()
