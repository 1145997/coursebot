"""父题题量与作答叶子独立盘点；不访问平台、桌面或真实模型。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from coursebot.automation import AutomationWorker, ExamProgress, NavigationFailed
from coursebot.exam_retry import question_identity
from coursebot.vision import ExamFeedback
from test_exam_recovery import page, question, worker
from test_exam_native_context import native


def compound(questions=(), keys=('1.1', '1.2', '1.3', '1.4'), total=1):
    view = page(list(questions), total=total)
    view.exam.compound = True
    view.exam.structure_complete = True
    view.exam.expected_question_keys = keys
    view.exam.parent_total = total
    return view


def leaf(number, selected=None):
    q = question(number, selected)
    q.parent_number, q.child_number = number.split('.')
    q.native_key = f'question101/sub/{q.child_number}'
    q.case_identity = 'a' * 64
    return q


class CompoundProgressTests(unittest.TestCase):
    def test_one_parent_requires_all_four_leaves(self):
        p = ExamProgress()
        self.assertEqual(p.bind_structure(compound().exam), 4)
        self.assertEqual(p.total, 1)
        p.answered['1'] = {'A'}
        p.answered['1.1'] = {'A'}
        self.assertEqual(p.missing(), ['1.2', '1.3', '1.4'])
        p.answered.update({key: {'A'} for key in ('1.2', '1.3', '1.4')})
        self.assertEqual(p.missing(), [])

    def test_mixed_normal_parent_and_compound_parent(self):
        p = ExamProgress()
        p.bind_structure(compound(keys=('1.1', '1.2', '2'), total=2).exam)
        p.answered = {'1.1': {'B'}, '2': {'A'}}
        self.assertEqual(p.missing(), ['1.2'])

    def test_invalid_or_changed_topology_never_counts_as_complete(self):
        for change in (
            lambda e: setattr(e, 'structure_complete', False),
            lambda e: setattr(e, 'expected_question_keys', ('1.1', '1.3')),
            lambda e: setattr(e, 'expected_question_keys', ('1', '1.1')),
            lambda e: setattr(e, 'expected_question_keys', ('1.1', '1.1')),
            lambda e: setattr(e, 'expected_question_keys', ('2.1',)),
            lambda e: setattr(e, 'expected_question_keys', ([],)),
            lambda e: setattr(e, 'total', 2),
        ):
            with self.subTest(change=change):
                e = compound().exam; change(e)
                with self.assertRaises(NavigationFailed): ExamProgress().bind_structure(e)
        p = ExamProgress(); p.bind_structure(compound().exam)
        with self.assertRaisesRegex(NavigationFailed, '清单发生变化'):
            p.bind_structure(compound(keys=('1.1', '1.2')).exam)
        with self.assertRaises(NavigationFailed): p.bind_structure(page([], total=1).exam)

    def test_bottom_with_only_last_leaf_does_not_submit(self):
        view = compound([leaf('1.4', 'A')]); w, frame = worker(view)
        with self.assertRaisesRegex(NavigationFailed, '1.1, 1.2, 1.3'):
            w._handle_exam_round(view, frame, _rescan_depth=2)
        w._submit_exam.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_all_four_existing_choices_submit_once(self):
        view = compound([leaf(f'1.{i}', 'A') for i in range(1, 5)])
        w, frame = worker(view)
        self.assertTrue(w._handle_exam(view, frame))
        w._submit_exam.assert_called_once()
        w.llm.solve.assert_not_called()

    def test_partial_leaf_review_never_commits(self):
        q = leaf('1.1')
        view = compound([q]); view.exam.review = True
        view.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        w, _ = worker(view); p = ExamProgress(scope='course:chapter')
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(NavigationFailed, '批改仍未读齐'):
                w._collect_exam_review(p)
            self.assertFalse((Path(folder) / 'exam_retry_history.json').exists())
        self.assertEqual(p.memory.records, {})

    def test_complete_leaf_review_is_atomic_and_individually_isolated(self):
        qs = [leaf(f'1.{i}') for i in range(1, 5)]
        view = compound(qs); view.exam.review = True
        view.exam.feedback = [ExamFeedback(q, ['A'], 'correct' if i == 0 else 'wrong')
                              for i, q in enumerate(qs)]
        w, _ = worker(view); p = ExamProgress(scope='course:chapter')
        with TemporaryDirectory() as folder, patch('coursebot.automation.LOG_DIR', Path(folder)):
            w._collect_exam_review(p)
            self.assertTrue((Path(folder) / 'exam_retry_history.json').exists())
        self.assertEqual(p.memory.confirmed(qs[0]), ['A'])
        self.assertEqual(p.memory.excluded(qs[0]), set())
        self.assertEqual(p.memory.excluded(qs[1]), {'A'})

    def test_case_context_and_path_are_part_of_persisted_identity(self):
        q = leaf('1.1'); sibling = leaf('1.2'); changed = deepcopy(q)
        changed.case_identity = 'b' * 64
        self.assertNotEqual(question_identity(q), question_identity(sibling))
        self.assertNotEqual(question_identity(q), question_identity(changed))
        changed.case_identity = ''
        self.assertEqual(question_identity(changed), '')
        changed = deepcopy(q); changed.number = '1.2'
        self.assertEqual(question_identity(changed), '')

    def test_fresh_native_metadata_survives_an_empty_ocr_question_list(self):
        view = page([], total=1); w, frame = worker(view)
        from unittest.mock import Mock
        w._browser_reader = Mock()
        snapshot = native(diagnostics=dict(exam_compound_detected=True,
            exam_structure_complete=True, exam_top_level_total=1,
            exam_expected_question_keys=['1.1', '1.2', '1.3', '1.4']))
        w._browser_reader.read.return_value = snapshot
        w._course_controller.page_key = snapshot.page_key
        w._restore_native_exam_context(frame, view)
        p = ExamProgress()
        self.assertEqual(p.bind_structure(view.exam), 4)
        self.assertEqual(p.missing(), ['1.1', '1.2', '1.3', '1.4'])
        w.llm.solve.assert_not_called()

    def test_incomplete_native_case_cannot_fall_back_to_normal_parent(self):
        view = page([question('1', 'A')], total=1); w, frame = worker(view)
        from unittest.mock import Mock
        w._browser_reader = Mock()
        snapshot = native(diagnostics=dict(exam_compound_detected=True,
            exam_structure_complete=False, exam_top_level_total=1,
            exam_expected_question_keys=[]))
        w._browser_reader.read.return_value = snapshot
        w._course_controller.page_key = snapshot.page_key
        w._restore_native_exam_context(frame, view)
        with self.assertRaisesRegex(NavigationFailed, '结构或题量'):
            w._handle_exam_round(view, frame)
        w._submit_exam.assert_not_called()
        w.llm.solve.assert_not_called()

    def test_retry_plan_handles_all_leaves_and_multi_two_failures(self):
        p = ExamProgress()
        qs = [leaf(f'1.{i}') for i in range(1, 5)]
        qs[0].kind = '多选题'
        feedback = [ExamFeedback(qs[0], ['A'], 'wrong'),
                    ExamFeedback(qs[1], ['A'], 'correct'),
                    ExamFeedback(qs[2], ['A'], 'wrong'),
                    ExamFeedback(qs[3], ['B'], 'correct')]
        for item in feedback: p.memory.observe(item)
        first = p.memory.wrong_answer_plan(reversed(feedback), enable_multi=True, multi_after=2)
        self.assertNotIn(question_identity(qs[0]), first.targets)
        feedback[0] = ExamFeedback(qs[0], ['B'], 'partial')
        p.memory.observe(feedback[0])
        plan = p.memory.wrong_answer_plan(reversed(feedback), enable_multi=True, multi_after=2)
        self.assertEqual(list(plan.targets.values()), ['1.1', '1.3'])
        self.assertEqual(set(plan.answers[question_identity(qs[0])]), {'选项甲', '选项乙'})
        self.assertEqual(plan.answers[question_identity(qs[1])], ('选项甲',))
        self.assertEqual(plan.answers[question_identity(qs[2])], ('选项乙',))
        self.assertEqual(plan.answers[question_identity(qs[3])], ('选项乙',))
        self.assertEqual(p.memory.excluded(qs[0]), set())

    def test_invalid_retry_path_does_not_observe_earlier_valid_feedback(self):
        p = ExamProgress()
        a, b = leaf('1.1'), leaf('1.2')
        b.number = '1..2'
        with self.assertRaisesRegex(ValueError, '路径无效'):
            p.memory.wrong_answer_plan([ExamFeedback(a, ['A'], 'wrong'),
                                       ExamFeedback(b, ['A'], 'wrong')])
        self.assertEqual(p.memory.records, {})

    def test_synthetic_child_path_cannot_reuse_changed_child_text(self):
        p = ExamProgress(); q = leaf('1.1')
        p.memory.observe(ExamFeedback(q, ['A'], 'correct'))
        changed = deepcopy(q); changed.text = '同一位置更新后的不同问题'
        self.assertNotEqual(question_identity(q), question_identity(changed))
        self.assertEqual(p.memory.confirmed(changed), [])
        moved = deepcopy(q); moved.start.y0 += 500
        self.assertEqual(question_identity(q), question_identity(moved))

    def test_fresh_submit_topology_must_match_before_any_action(self):
        from unittest.mock import Mock
        for diagnostics in (
            dict(exam_compound_detected=True, exam_structure_complete=False,
                 exam_expected_question_keys=[], exam_top_level_total=1),
            dict(exam_compound_detected=True, exam_structure_complete=True,
                 exam_expected_question_keys=['1.1', '1.2'], exam_top_level_total=1),
            dict(exam_compound_detected=False),
        ):
            with self.subTest(diagnostics=diagnostics):
                view = compound([leaf(f'1.{i}', 'A') for i in range(1, 5)])
                w, frame = worker(view); p = ExamProgress()
                p.bind_structure(view.exam)
                p.answered = {key: {'A'} for key in p.expected_keys}
                snapshot = native(diagnostics=diagnostics)
                w._course_controller.page_key = snapshot.page_key
                w._browser_reader = Mock(); w._browser_reader.read.return_value = snapshot
                w._activate_accessible = Mock(); w._click_line = Mock()
                with self.assertRaises(NavigationFailed):
                    AutomationWorker._submit_exam(w, view, frame, progress=p)
                w._activate_accessible.assert_not_called(); w._click_line.assert_not_called()
                self.assertFalse(p.submission_pending)

    def test_matching_fresh_topology_allows_one_submit_and_unknown_stays_pending(self):
        from unittest.mock import Mock
        view = compound([leaf(f'1.{i}', 'A') for i in range(1, 5)])
        w, frame = worker(view); p = ExamProgress()
        p.bind_structure(view.exam); p.answered = {key: {'A'} for key in p.expected_keys}
        snapshot = native(diagnostics=dict(exam_compound_detected=True,
            exam_structure_complete=True, exam_top_level_total=1,
            exam_expected_question_keys=list(p.expected_keys)))
        w._course_controller.page_key = snapshot.page_key
        w._browser_reader = Mock(); w._browser_reader.read.return_value = snapshot
        w._activate_accessible = Mock(return_value=True)
        with self.assertRaisesRegex(NavigationFailed, '停止重复提交'):
            AutomationWorker._submit_exam(w, view, frame, progress=p)
        w._activate_accessible.assert_called_once()
        self.assertTrue(p.submission_pending)
        with self.assertRaisesRegex(NavigationFailed, '未重复提交正文'):
            AutomationWorker._submit_exam(w, view, frame, progress=p)
        w._activate_accessible.assert_called_once()


if __name__ == '__main__': unittest.main()
