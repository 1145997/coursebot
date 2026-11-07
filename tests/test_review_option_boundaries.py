"""Review-card padding is not a missing checkbox row; multi retry uses whole-set feedback."""
import unittest

from coursebot.accessibility import AccessibleNode as N,snapshot_from_tree
from coursebot.automation import ExamProgress
from coursebot.vision import apply_native_exam_controls,ExamFeedback,read_exam_feedback
from test_variable_checkbox_recovery import checkbox_case
from test_exam_recovery import question,page,worker


class ReviewOptionBoundaryTests(unittest.TestCase):
    def review_case(self):
        q,view,image,groups=checkbox_case(4,review=True,selected=('A','B','D'))
        groups[0].update(bounds=(100,100,900,820),review_bounds=(100,750,210,775),
                         option_bounds=(100,250,900,580))
        return q,view,image,groups

    def test_review_padding_is_outside_actual_option_region(self):
        q,view,image,groups=self.review_case()
        self.assertEqual(apply_native_exam_controls(image,view,groups),['5'])
        self.assertTrue(q.complete)
        self.assertEqual([o.letter for o in q.options],list('ABCD'))
        self.assertEqual({o.letter for o in q.options if o.selected},{'A','B','D'})

    def test_offscreen_review_tail_does_not_hide_fully_visible_question_options(self):
        q,view,image,groups=self.review_case()
        groups[0].update(bounds=(100,100,900,1400),review_bounds=(100,1200,210,1225))
        self.assertEqual(apply_native_exam_controls(image,view,groups),['5'])
        self.assertTrue(q.complete)
        self.assertEqual(read_exam_feedback(image,view.lines,[q],view.width),[])

    def test_clipped_actual_option_area_still_blocks_completion(self):
        q,view,image,groups=self.review_case();groups[0]['option_bounds']=(100,250,900,1200)
        self.assertEqual(apply_native_exam_controls(image,view,groups),[])
        self.assertFalse(q.complete)

    def test_native_tree_keeps_unique_options_area_separate_from_review_card(self):
        stem=N(bounds=(100,100,900,150),children=[N('【多选题】',bounds=(100,100,210,120))])
        choices=N(bounds=(100,170,900,580))
        review=N(bounds=(100,700,900,800),children=[N('我的答案：',bounds=(120,730,230,755))])
        group=N(automation_id='question55',bounds=(100,100,900,820),children=[N('5'),stem,choices,review])
        root=N(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=p',
            children=[N(automation_id='mainid',children=[N('题量：5'),group])])
        q=snapshot_from_tree(root).quiz_question_controls[0]
        self.assertEqual(q['option_bounds'],(100,170,900,580))
        self.assertEqual(q['review_bounds'],(120,730,230,755))
        group.children.insert(3,N(bounds=(100,590,900,650)))
        self.assertIsNone(snapshot_from_tree(root).quiz_question_controls[0]['option_bounds'])


class MultiselectFeedbackTests(unittest.TestCase):
    def test_multi_retry_passes_whole_answer_feedback_without_excluding_members(self):
        q=question('1');q.kind='多选题';view=page([q],total=1)
        w,frame=worker(view);progress=ExamProgress(total=1,initialized=True,in_retry=True)
        progress.review_items['1']=ExamFeedback(q,('A',),'partial','orange-mark')
        w.llm.solve.return_value.letters=['A','B']
        def select(target,letters):
            for option in target.options:option.selected=option.letter in letters
            return True
        w._select_exam_options=select
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        args=w.llm.solve.call_args
        self.assertEqual(set(args.args[1]),{'A','B'})
        self.assertIn('部分正确',args.kwargs['feedback'])
        self.assertEqual(args.kwargs['rejected_answers'], [['A']])
        self.assertNotIn('excluded_letters',args.kwargs)
        w.llm.solve.assert_called_once()

    def test_feedback_from_another_question_identity_is_not_reused(self):
        q=question('1');q.kind='多选题';view=page([q],total=1)
        w,frame=worker(view);progress=ExamProgress(total=1,initialized=True,in_retry=True)
        other=question('1');other.kind='多选题';other.options[0].text='另一题选项'
        progress.review_items['1']=ExamFeedback(other,('A',),'partial','orange-mark')
        def select(target,letters):
            for option in target.options:option.selected=option.letter in letters
            return True
        w._select_exam_options=select
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        self.assertNotIn('feedback',w.llm.solve.call_args.kwargs)


if __name__=='__main__':unittest.main()
