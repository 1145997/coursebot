"""各题独立排除、同轮推进、持续等待及未知提交防重复。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import ExamProgress, ExamRecoveryWait, NavigationFailed
from coursebot.exam_retry import ExamRetryMemory, question_identity
from coursebot.vision import ExamFeedback, QuizOption
from test_exam_recovery import question, line, page, worker


def four(number, selected='A'):
    q = question(str(number), selected)
    q.native_key = 'question' + str(number)
    q.options += [QuizOption('C', '选项丙', line('丙', 160, 460), selected=='C'),
                  QuizOption('D', '选项丁', line('丁', 160, 540), selected=='D')]
    return q


class EnumerationTests(unittest.TestCase):
    def test_each_wrong_question_skips_its_own_history_in_same_round(self):
        qs = [four(1), four(2, 'B'), four(3, 'C'), four(4, 'D')]
        feedback = [ExamFeedback(q, [a], v) for q,a,v in
                    zip(qs, 'ABCD', ['wrong','wrong','wrong','correct'])]
        memory = ExamRetryMemory()
        for item in feedback: memory.observe(item)
        plan = memory.wrong_answer_plan(feedback)
        self.assertEqual(list(plan.targets.values()), ['1','2','3'])
        self.assertEqual([plan.answers[question_identity(q)] for q in qs],
                         [('选项乙',), ('选项甲',), ('选项甲',), ('选项丁',)])
        newer = [ExamFeedback(qs[0], ['B'], 'correct'), ExamFeedback(qs[1], ['A'], 'wrong'),
                 ExamFeedback(qs[2], ['A'], 'wrong'), feedback[3]]
        for item in newer: memory.observe(item)
        plan = memory.wrong_answer_plan(newer)
        self.assertEqual(list(plan.targets.values()), ['2','3'])
        self.assertEqual(plan.answers[question_identity(qs[1])], ('选项丙',))
        self.assertEqual(plan.answers[question_identity(qs[2])], ('选项乙',))

    def test_multiselect_is_not_enumerated(self):
        q=four(1);q.kind='多选题';memory=ExamRetryMemory()
        feedback=ExamFeedback(q,['A','D'],'partial');memory.observe(feedback)
        self.assertIsNone(memory.wrong_answer_plan([feedback]))
        self.assertEqual(memory.excluded(q),set())

    def test_exhausted_options_do_not_repeat_a_known_wrong_answer(self):
        q=four(1);memory=ExamRetryMemory()
        for letter in 'ABCD':memory.observe(ExamFeedback(q,[letter],'wrong'))
        with self.assertRaisesRegex(ValueError,'全部选项'):
            memory.wrong_answer_plan([ExamFeedback(q,['D'],'wrong')])

    def test_native_identity_survives_stem_ocr_drift_but_not_different_question_or_options(self):
        old=four(1);new=four(1);new.text='题干一次识别有错字'
        self.assertEqual(question_identity(old),question_identity(new))
        self.assertNotEqual(question_identity(old),question_identity(four(2)))
        new.options[0].text='完全不同选项'
        self.assertNotEqual(question_identity(old),question_identity(new))

    def test_all_wrong_questions_advance_together_beyond_legacy_zero_budget_without_llm(self):
        qs=[four(1),four(2,'B'),four(3,'C'),four(4,'D')]
        desired=['B','D','B','D'];view=page(qs,total=4)
        view.exam.review=True;view.exam.retry_required=True
        view.exam.feedback=[ExamFeedback(q,[a],'correct' if a==b else 'wrong')
                            for q,a,b in zip(qs,'ABCD',desired)]
        w,frame=worker(view);w.settings.exam_enumerate_wrong=True;w.settings.exam_retry=0
        stage=[view];rounds=[];w._scan.side_effect=lambda _:stage[0]
        def select(q, letters):
            for opt in q.options:opt.selected=opt.letter in letters
            return True
        w._select_exam_options=Mock(side_effect=select)
        def submit(*args,**kwargs):
            picked=[''.join(o.letter for o in q.options if o.selected) for q in qs]
            rounds.append(picked)
            if picked==desired:stage[0]=page([],result=True)
            else:
                stage[0]=page(qs,total=4);stage[0].exam.review=True;stage[0].exam.retry_required=True
                stage[0].exam.feedback=[ExamFeedback(q,[a],'correct' if a==b else 'wrong')
                    for q,a,b in zip(qs,picked,desired)]
            return frame,stage[0]
        w._submit_exam.side_effect=submit
        self.assertTrue(w._handle_exam(view,frame))
        self.assertEqual(rounds,[['B','A','A','D'],['B','C','B','D'],['B','D','B','D']])
        w.llm.solve.assert_not_called()
        self.assertFalse(any(call.args[0].number=='4' for call in w._select_exam_options.call_args_list))

    def test_selection_failure_waits_with_progress_instead_of_ending_worker(self):
        q=four(1,selected=None);view=page([q],total=1);w,frame=worker(view)
        w.settings.exam_enumerate_wrong=True;w._select_exam_options=Mock(return_value=False)
        with self.assertRaises(ExamRecoveryWait):w._handle_exam(view,frame)
        self.assertIsNotNone(w._exam_progress)
        self.assertFalse(w.stop_event.is_set());w._submit_exam.assert_not_called()

    def test_unknown_submission_is_only_checked_again_never_resubmitted(self):
        view=page([four(1)],total=1);w,frame=worker(view);w.settings.exam_enumerate_wrong=True
        def dispatched(*args,**kwargs):
            kwargs['progress'].submission_pending=True
            raise NavigationFailed('提交结果未知')
        w._submit_exam.side_effect=dispatched
        with self.assertRaises(ExamRecoveryWait):w._handle_exam(view,frame)
        self.assertTrue(w._exam_progress.submission_pending)
        with self.assertRaises(ExamRecoveryWait):w._handle_exam(view,frame)
        self.assertEqual(w._submit_exam.call_count,1)


if __name__=='__main__':unittest.main()
