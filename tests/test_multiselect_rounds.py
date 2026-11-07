"""混合卷按题推进多选整组，正确题固定；不枚举整卷答案笛卡尔积。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import ExamProgress
from coursebot.vision import ExamFeedback
from test_exam_enumeration import four
from test_exam_recovery import page, worker


class MixedEnumerationRoundsTests(unittest.TestCase):
    def test_multiple_wrong_multiselects_advance_together_and_correct_groups_stay_fixed(self):
        qs = [four(1), four(2), four(3), four(4)]
        for q in qs[1:]:
            q.kind = '多选题'
        for option in qs[3].options:
            option.selected = option.letter in 'AC'
        desired = ['B', 'ABC', 'BCD', 'AC']

        def reviewed(picked):
            view = page(qs, total=4)
            view.exam.review = True
            view.exam.retry_required = True
            view.exam.feedback = [ExamFeedback(q, list(answer),
                'correct' if answer == expected else ('partial' if q.kind == '多选题' else 'wrong'))
                for q, answer, expected in zip(qs, picked, desired)]
            return view

        initial = reviewed(['A', 'A', 'A', 'AC'])
        w, frame = worker(initial)
        w.settings.exam_enumerate_wrong = True
        w.settings.exam_retry = 0  # 真实未失败组合仍可逐题推进。
        progress = ExamProgress()
        for q in qs[1:3]:
            for prior in ['A', 'B']:
                progress.memory.observe(ExamFeedback(q, [prior], 'partial'))
        stage = [initial]
        rounds = []
        w._scan.side_effect = lambda _: stage[0]

        def select(q, letters):
            for option in q.options:
                option.selected = option.letter in letters
            return True

        def submit(*_args, **_kwargs):
            picked = [''.join(o.letter for o in q.options if o.selected) for q in qs]
            rounds.append(picked)
            stage[0] = page([], result=True) if picked == desired else reviewed(picked)
            return frame, stage[0]

        w._select_exam_options = Mock(side_effect=select)
        w._submit_exam.side_effect = submit
        self.assertTrue(w._handle_exam(initial, frame, _progress=progress))
        self.assertEqual(rounds, [
            ['B', 'ABCD', 'ABCD', 'AC'],
            ['B', 'ABC', 'ABC', 'AC'],
            ['B', 'ABC', 'ABD', 'AC'],
            ['B', 'ABC', 'ACD', 'AC'],
            ['B', 'ABC', 'BCD', 'AC'],
        ])
        w.llm.solve.assert_not_called()
        self.assertFalse(any(c.args[0].number == '4' for c in w._select_exam_options.call_args_list))


if __name__ == '__main__':
    unittest.main()
