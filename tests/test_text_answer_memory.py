"""文本题只记实际有序整组；全部证据为离线构造，不访问页面。"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from coursebot.exam_retry import ExamRetryMemory, question_identity


def question(count=2, kind='填空题', scope='course:chapter:question'):
    return SimpleNamespace(number='5', kind=kind, text='测试题干，第1空与第2空', options=[],
        complete=True, native_key='question5',
        text_fields=[dict(index=i, value='', value_known=True) for i in range(1, count+1)],
        text_identity=hashlib.sha256((scope+kind+str(count)).encode()).hexdigest())


def feedback(q, answer, verdict):
    return SimpleNamespace(question=q, answer=answer, verdict=verdict)


class TextQuestionIdentityTests(unittest.TestCase):
    def test_complete_text_identity_does_not_depend_on_current_field_values(self):
        q = question()
        key = question_identity(q)
        q.text_fields[0]['value'] = '已填写的值'
        q.text_fields[1]['value'] = '带空格,和标点'
        self.assertEqual(question_identity(q), key)
        q.text_identity = q.text_identity.upper()
        self.assertEqual(question_identity(q), key)

    def test_unverified_identity_or_field_order_is_rejected(self):
        changes = [dict(complete=False), dict(text='  '), dict(text=None),
            dict(text_identity='g'*64), dict(text_identity='a'*63), dict(text_identity=None),
            dict(text_fields=[]), dict(text_fields=None), dict(text_fields=[None]),
            dict(text_fields=[{'index': True}]), dict(text_fields=[{'index': 0}]),
            dict(text_fields=[{'index': 1}, {'index': 3}]),
            dict(text_fields=[{'index': 2}, {'index': 1}]),
            dict(text_fields=[{'index': 1}, {'index': 1}])]
        for change in changes:
            with self.subTest(change=change):
                q = question(); q.__dict__.update(change)
                self.assertEqual(question_identity(q), '')


class TextAnswerMemoryTests(unittest.TestCase):
    def test_failed_groups_keep_order_punctuation_and_repeated_values(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(feedback(q, [' 甲,乙 丙 ', '甲'], 'partial'))
        memory.observe(feedback(q, ['甲', '甲,乙 丙'], 'wrong'))
        memory.observe(feedback(q, ['甲', '甲'], 'wrong'))
        self.assertEqual(memory.failed_text_groups(q), [
            (['甲', '甲'], 'wrong'), (['甲', '甲,乙 丙'], 'wrong'), (['甲,乙 丙', '甲'], 'partial')])
        self.assertEqual(memory.excluded(q), set())
        self.assertIsNone(memory.next_multi_answer(q, force=True))
        self.assertIsNone(memory.wrong_answer_plan([feedback(q, ['甲', '甲'], 'wrong')], enable_multi=True))

    def test_confirmed_text_is_an_ordered_copy_and_never_choice_letters(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['甲 乙', '丙,丁'], 'correct'))
        values = memory.confirmed_text(q); values.reverse()
        self.assertEqual(memory.confirmed_text(q), ['甲 乙', '丙,丁'])
        self.assertEqual(memory.confirmed(q), [])
        self.assertEqual(memory.failed_text_groups(q), [])

    def test_invalid_feedback_cannot_create_history(self):
        for values in [None, '', '甲乙', [], ['甲'], ['甲', '乙', '丙'], ['', '乙'],
                       ['  ', '乙'], [None, '乙'], [1, '乙'], [['甲'], '乙'], {'1': '甲', '2': '乙'}]:
            with self.subTest(values=values):
                q = question(); memory = ExamRetryMemory()
                self.assertFalse(memory.observe(feedback(q, values, 'wrong')))
                self.assertEqual(memory.records, {})
                self.assertEqual(memory.text_feedback, {})
        for verdict in ['unknown', None, [], {}]:
            q = question(); memory = ExamRetryMemory()
            self.assertFalse(memory.observe(feedback(q, ['甲', '乙'], verdict)))
            self.assertEqual(memory.records, {})

    def test_actual_correct_and_failed_same_group_conflict_in_both_orders(self):
        for failure in ['wrong', 'partial']:
            for first, second in [('correct', failure), (failure, 'correct')]:
                with self.subTest(first=first, second=second):
                    q = question(); memory = ExamRetryMemory()
                    memory.observe(feedback(q, ['甲', '乙'], first))
                    before = repr(memory)
                    with self.assertRaises(ValueError):
                        memory.observe(feedback(q, ['甲', '乙'], second))
                    self.assertEqual(repr(memory), before)

    def test_two_different_correct_groups_are_not_merged_or_reordered(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['甲', '乙'], 'correct'))
        with self.assertRaises(ValueError):
            memory.observe(feedback(q, ['乙', '甲'], 'correct'))
        self.assertEqual(memory.confirmed_text(q), ['甲', '乙'])

    def test_other_failed_groups_can_coexist_with_one_confirmed_group(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['甲', '乙'], 'partial'))
        memory.observe(feedback(q, ['乙', '甲'], 'correct'))
        memory.observe(feedback(q, ['丙', '甲'], 'wrong'))
        self.assertEqual(memory.confirmed_text(q), ['乙', '甲'])
        self.assertEqual(len(memory.failed_text_groups(q)), 2)

    def test_invalid_text_review_does_not_enter_enumeration_plan(self):
        q = question(); memory = ExamRetryMemory()
        for values, verdict in [(['甲'], 'wrong'), (['甲', '乙'], 'unknown')]:
            with self.subTest(values=values, verdict=verdict), self.assertRaises(ValueError):
                memory.wrong_answer_plan([feedback(q, values, verdict)], enable_multi=True)
        self.assertEqual(memory.records, {})

    def test_text_and_single_choice_can_share_review_without_text_candidates(self):
        q = question(); memory = ExamRetryMemory()
        choice = SimpleNamespace(number='1', kind='单选题', text='独立选项题', complete=True,
            native_key='question1', options=[SimpleNamespace(letter='A', text='选项甲'),
                                           SimpleNamespace(letter='B', text='选项乙')])
        item = feedback(choice, ['A'], 'wrong'); memory.observe(item)
        plan = memory.wrong_answer_plan([item, feedback(q, ['文本甲', '文本乙'], 'partial')], enable_multi=True)
        self.assertEqual(plan.targets, {question_identity(choice): '1'})
        self.assertNotIn(question_identity(q), plan.answers)
        self.assertEqual(memory.failed_text_groups(q), [(['文本甲', '文本乙'], 'partial')])

    def test_backend_scope_or_field_shape_changes_do_not_reuse_text_history(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['甲', '乙'], 'correct'))
        for changed in [question(scope='other'), question(count=1), question(kind='简答题')]:
            self.assertEqual(memory.confirmed_text(changed), [])
            self.assertEqual(memory.failed_text_groups(changed), [])

    def test_text_and_legacy_choice_history_round_trip_without_touching_other_scope(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['甲,乙', '丙 丁'], 'partial'))
        memory.observe(feedback(q, ['丙 丁', '甲,乙'], 'wrong'))
        memory.observe(feedback(q, ['根', '本'], 'correct'))
        legacy_key = 'b'*64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.json'
            path.write_text(json.dumps({'other': {'untouched': 7}, 'scope': {
                legacy_key: dict(kind='单选题', wrong=['旧错项'], correct=['旧对项'])}}), encoding='utf-8')
            memory.load(path, 'scope'); memory.save(path, 'scope')
            stored = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(stored['other'], {'untouched': 7})
            self.assertEqual(stored['scope'][legacy_key], dict(kind='单选题', wrong=['旧错项'], correct=['旧对项']))
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.confirmed_text(q), ['根', '本'])
            self.assertEqual(restored.failed_text_groups(q), memory.failed_text_groups(q))
            other = ExamRetryMemory(); other.load(path, 'elsewhere')
            self.assertEqual(other.confirmed_text(q), [])

    def test_single_field_short_answer_persists_as_one_text_value(self):
        q = question(count=1, kind='简答题'); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['第一句，第二句 含空格。'], 'correct'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.json'; memory.save(path, 'scope')
            restored = ExamRetryMemory(); restored.load(path, 'scope')
            self.assertEqual(restored.confirmed_text(q), ['第一句，第二句 含空格。'])

    def test_malformed_or_conflicting_saved_text_record_is_rejected_atomically(self):
        q = question(); key = question_identity(q)
        valid = dict(kind='填空题', text_field_count=2, text_correct=['甲', '乙'], text_feedback=[])
        mutations = [dict(text_field_count=True), dict(text_field_count=0), dict(text_correct='甲乙'),
            dict(text_correct=['甲']), dict(text_correct=['甲', '']), dict(text_feedback={}),
            dict(text_feedback=[None]), dict(text_feedback=[dict(answer=['甲'], verdict='wrong')]),
            dict(text_feedback=[dict(answer=['甲', '乙'], verdict='correct')]),
            dict(text_feedback=[dict(answer=['甲', '乙'], verdict='partial')])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.json'
            for mutation in mutations:
                with self.subTest(mutation=mutation):
                    path.write_text(json.dumps({'scope': {key: valid | mutation}}), encoding='utf-8')
                    memory = ExamRetryMemory(); memory.load(path, 'scope')
                    self.assertEqual(memory.records, {})
                    self.assertEqual(memory.text_feedback, {})

    def test_loading_conflicting_record_preserves_existing_correct_group(self):
        q = question(); key = question_identity(q); memory = ExamRetryMemory()
        memory.observe(feedback(q, ['甲', '乙'], 'correct'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.json'
            path.write_text(json.dumps({'scope': {key: dict(kind=q.kind, text_field_count=2,
                text_correct=[], text_feedback=[dict(answer=['甲', '乙'], verdict='wrong')])}}), encoding='utf-8')
            memory.load(path, 'scope')
        self.assertEqual(memory.confirmed_text(q), ['甲', '乙'])
        self.assertEqual(memory.failed_text_groups(q), [])


if __name__ == '__main__':
    unittest.main()
