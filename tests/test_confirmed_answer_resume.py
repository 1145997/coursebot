"""Previously checked selections must still match positive grading after recovery."""
import unittest
from unittest.mock import Mock

from coursebot.automation import ExamProgress
from coursebot.vision import ExamFeedback
from test_exam_recovery import question, page, worker


class ConfirmedAnswerResumeTests(unittest.TestCase):
    def test_already_counted_multi_with_missing_member_is_rechecked_against_correct_grading(self):
        q=question(selected='A'); q.kind='多选题'; view=page([q],total=1); w,frame=worker(view)
        progress=ExamProgress(total=1,initialized=True,in_retry=True)
        progress.memory.observe(ExamFeedback(q,['A','B'],'correct'))
        progress.answered[q.key]={'A','B'}; progress.plans[q.key]=['A','B']; progress.counted.add(q.key)
        def select(target,letters):
            for opt in target.options: opt.selected=opt.letter in letters
            return True
        w._select_exam_options=Mock(side_effect=select)
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        w._select_exam_options.assert_called_once_with(q,['A','B'])
        w.llm.solve.assert_not_called()
        self.assertEqual(progress.answered[q.key],{'A','B'})
        self.assertEqual(w.quizzes_solved,0)

    def test_confirmed_single_is_preserved_even_outside_retry_round(self):
        q=question(selected='B'); view=page([q],total=1); w,frame=worker(view)
        progress=ExamProgress(total=1,initialized=True)
        progress.memory.observe(ExamFeedback(q,['A'],'correct'))
        def select(target,letters):
            for opt in target.options: opt.selected=opt.letter in letters
            return True
        w._select_exam_options=Mock(side_effect=select)
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        w._select_exam_options.assert_called_once_with(q,['A'])
        w.llm.solve.assert_not_called()

    def test_still_matching_correct_selection_is_not_clicked(self):
        q=question(selected='A'); view=page([q],total=1); w,frame=worker(view)
        progress=ExamProgress(total=1,initialized=True,in_retry=True)
        progress.memory.observe(ExamFeedback(q,['A'],'correct')); progress.answered[q.key]={'A'}
        w._select_exam_options=Mock()
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        w._select_exam_options.assert_not_called(); w.llm.solve.assert_not_called()


if __name__=='__main__': unittest.main()
