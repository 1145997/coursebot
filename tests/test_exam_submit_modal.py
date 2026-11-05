"""漏题弹窗、提交结果等待和原生选项几何隔离。"""
import unittest
from unittest.mock import Mock
import cv2
import numpy as np

from coursebot.automation import AutomationWorker, NavigationFailed
from coursebot.accessibility import AccessibleNode as Node, snapshot_from_tree
from coursebot.vision import (_find_confirm_submit,apply_native_exam_controls,QuizOption,PageView,
                            _option_selected)
from coursebot.course_state import CourseSnapshot
from test_exam_recovery import line,question,page,worker


class SubmitModalTests(unittest.TestCase):
    def test_unfinished_message_can_precede_confirmation_words(self):
        message=line('您还有未做完的 单选题，确认提交吗？',500,450,400)
        cancel=line('取消',550,600);submit=line('提交',750,600)
        self.assertEqual(_find_confirm_submit([message,cancel,submit],1400),(submit,cancel,True))

    def test_question_quoting_unfinished_confirmation_is_not_a_modal(self):
        message=line('1【单选题】您还有未做完的题，确认提交吗？',100,200,400)
        self.assertEqual(_find_confirm_submit([message,line('提交',700,900)],1400),(None,None,False))

    def test_unresolved_submission_stops_after_one_input(self):
        v=page([question('1','A')],total=1);w,f=worker(v);w._click_line=Mock()
        with self.assertRaisesRegex(NavigationFailed,'停止重复提交'):
            AutomationWorker._submit_exam(w,v,f)
        w._click_line.assert_called_once()
        self.assertLess(w._scan.call_count,8)

    def test_delayed_confirmation_is_processed_without_second_submit(self):
        v=page([question('1','A')],total=1);w,f=worker(v);w._click_line=Mock()
        dialog=page([]);dialog.exam.confirm=True
        done=page([],result=True)
        w._scan.side_effect=[v,dialog]
        w._confirm_exam=Mock(return_value=done)
        _,result=AutomationWorker._submit_exam(w,v,f)
        self.assertTrue(result.exam.result)
        w._click_line.assert_called_once();w._confirm_exam.assert_called_once()

    def test_incomplete_confirmation_cancels_and_returns_for_rescan(self):
        v=page([]);v.exam.confirm=True;v.lines=[line('您还有未做完的单选题，确认提交吗？',500,450)]
        v.exam.cancel=line('取消',550,600)
        w,f=worker(v);w._click_line=Mock()
        AutomationWorker._confirm_exam(w,v)
        self.assertTrue(w._exam_incomplete_rescan)
        self.assertEqual(w._click_line.call_args.args[1],'取消提交-还有未做题')

    def test_modal_never_injects_background_native_submit(self):
        v=page([]);v.exam.confirm=True
        w,f=worker(v);w._browser_reader=Mock()
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter',page_kind='quiz',
            quiz_submit_token='background',quiz_submit_bounds=(700,850,830,910))
        w._restore_native_exam_context(f,v)
        self.assertIsNone(v.exam.submit)


class NativeChoiceGeometryTests(unittest.TestCase):
    def fallback_case(self, bottom=590, stem=True):
        q=question('4');q.text='长题干';q.start=line('4【单选题】长题干',100,100)
        v=page([q]);v.lines=[line('题干末行',180,170)]
        image=np.full((1000,1400,3),255,np.uint8)
        cv2.circle(image,(120,180),20,(220,220,220),2)
        for i,y in enumerate([300,380,460,540]):
            cv2.circle(image,(120,y),20,(220,220,220),2)
            v.lines.append(line('真实选项'+str(i+1),180,y-12))
        target=dict(number='4',kind='单选题',bounds=(100,100,900,bottom),choices=[])
        if stem:target['stem_bounds']=(100,100,900,230)
        reference=dict(number='9',kind='单选题',bounds=(100,650,900,900),choices=[
            dict(control_bounds=(100,700,140,740)),dict(control_bounds=(100,780,140,820))])
        return q,v,image,[target,reference]

    def test_missing_native_choices_use_real_circles_after_full_stem_only(self):
        q,v,image,groups=self.fallback_case()
        recovered=apply_native_exam_controls(image,v,groups)
        self.assertEqual(recovered,['4'])
        self.assertEqual([(o.letter,o.text) for o in q.options],
                         [(chr(65+i),'真实选项'+str(i+1)) for i in range(4)])
        self.assertIn('题干末行',q.text)
        self.assertTrue(q.complete)
        self.assertTrue(all(o.control_center[1]>230 for o in q.options))

    def test_missing_stem_boundary_keeps_unknown_choices_incomplete(self):
        q,v,image,groups=self.fallback_case(stem=False)
        self.assertEqual(apply_native_exam_controls(image,v,groups),[])
        self.assertFalse(q.complete)

    def test_clipped_question_container_cannot_claim_all_choices_seen(self):
        q,v,image,groups=self.fallback_case(bottom=1200)
        self.assertEqual(apply_native_exam_controls(image,v,groups),[])
        self.assertFalse(q.complete)

    def test_review_without_any_native_choices_uses_bounded_actual_circles(self):
        q,v,image,groups=self.fallback_case(bottom=680)
        v.exam.review=True
        groups=groups[:1]
        groups[0].update(type_bounds=(100,100,210,120),review_bounds=(100,630,210,655))
        cv2.circle(image,(120,650),20,(220,220,220),2)
        self.assertEqual(apply_native_exam_controls(image,v,groups),['4'])
        self.assertEqual([o.letter for o in q.options],list('ABCD'))
        self.assertTrue(all(230<o.control_center[1]<630 for o in q.options))
        self.assertTrue(q.complete)

    def test_review_needs_native_answer_anchor_without_calibration(self):
        q,v,image,groups=self.fallback_case()
        v.exam.review=True
        groups=groups[:1];groups[0]['type_bounds']=(100,100,210,120)
        self.assertEqual(apply_native_exam_controls(image,v,groups),[])
        self.assertFalse(q.complete)

    def test_review_cannot_renumber_missing_visual_control(self):
        q,v,image,groups=self.fallback_case(bottom=680)
        v.exam.review=True
        groups=groups[:1]
        groups[0].update(type_bounds=(100,100,210,120),review_bounds=(100,630,210,655))
        cv2.rectangle(image,(90,350),(150,410),(255,255,255),-1)
        self.assertEqual(apply_native_exam_controls(image,v,groups),[])
        self.assertFalse(q.complete)

    def test_initial_answering_without_any_native_choices_uses_bounded_actual_circles(self):
        q,v,image,groups=self.fallback_case(bottom=680)
        groups=groups[:1]
        groups[0].update(type_bounds=(100,100,210,120))
        self.assertEqual(apply_native_exam_controls(image,v,groups),['4'])
        self.assertEqual([o.letter for o in q.options],list('ABCD'))
        self.assertTrue(q.complete)

    def test_initial_answering_needs_type_geometry_when_all_choices_are_missing(self):
        q,v,image,groups=self.fallback_case(bottom=680)
        groups=groups[:1]
        self.assertEqual(apply_native_exam_controls(image,v,groups),[])
        self.assertFalse(q.complete)

    def test_native_reader_keeps_multiline_stem_boundary_without_choice_subtree(self):
        stem=Node(bounds=(100,100,900,230),children=[Node(name='【单选题】'),Node(name='多行正文')])
        group=Node(automation_id='question124',bounds=(100,100,900,590),children=[Node(name='4'),stem])
        tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=p',
            children=[Node(automation_id='mainid',children=[Node(name='题量：1'),group])])
        s=snapshot_from_tree(tree)
        self.assertEqual(s.quiz_question_controls[0]['stem_bounds'],(100,100,900,230))
        self.assertEqual(s.quiz_question_controls[0]['choices'],[])

    def test_native_reader_preserves_review_anchor_and_type_geometry(self):
        stem=Node(bounds=(100,100,900,230),children=[Node(name='【单选题】',bounds=(100,100,220,120))])
        group=Node(automation_id='question124',bounds=(100,100,900,680),children=[Node(name='4'),stem,
            Node(name='我的答案：',bounds=(100,630,210,655)),Node(name='D')])
        tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=p',
            children=[Node(automation_id='mainid',children=[Node(name='题量：1'),group])])
        row=snapshot_from_tree(tree).quiz_question_controls[0]
        self.assertEqual(row['type_bounds'],(100,100,220,120))
        self.assertEqual(row['review_bounds'],(100,630,210,655))

    def test_paragraph_rows_are_removed_and_original_letters_restored(self):
        q=question('3');q.text='请选择组合';q.start=line('3【单选题】请选择组合',100,100)
        q.options=[QuizOption(chr(65+i),'假选项',line('假选项',160,140+i*40)) for i in range(6)]
        v=PageView(1400,1000,[line('(1) 条件甲',110,160),line('(2) 条件乙',110,210),
            line('(1)(2)',180,310),line('(1)(2)(3)',180,390)])
        v.exam.questions=[q]
        choices=[dict(letter=l,bounds=(100,y-35,900,y+35),control_bounds=(106,y-20,146,y+20),
            selected=l=='B',offscreen=False) for l,y in [('A',320),('B',400)]]
        apply_native_exam_controls(np.full((1000,1400,3),255,np.uint8),v,
            [dict(number='3',kind='单选题',choices=choices)])
        self.assertEqual([(o.letter,o.text) for o in q.options],[('A','(1)(2)'),('B','(1)(2)(3)')])
        self.assertIn('条件甲',q.text);self.assertIn('条件乙',q.text)
        self.assertEqual(q.options[0].control_center,(126,320))
        self.assertTrue(q.options[1].selected);self.assertTrue(q.complete)

    def test_hidden_native_choice_prevents_full_question_claim(self):
        q=question();v=page([q]);choices=[dict(letter=l,bounds=(100,y-35,900,y+35),
            control_bounds=(106,y-20,146,y+20),offscreen=l=='B') for l,y in [('A',320),('B',400)]]
        apply_native_exam_controls(np.full((1000,1400,3),255,np.uint8),v,
            [dict(number='1',kind='单选题',choices=choices)])
        self.assertFalse(q.complete)

    def test_native_reader_preserves_choice_geometry_and_ignores_obfuscated_text(self):
        option=Node(name='A 错乱字选择',kind='RadioButtonControl',token='radio',selected=True,
            bounds=(100,300,900,380),children=[Node(name='A'),Node(bounds=(100,310,140,350))])
        group=Node(automation_id='question123',children=[Node(name='1'),Node(name='【单选题】'),option])
        tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=p',
            children=[Node(automation_id='mainid',children=[Node(name='题量：1'),group])])
        s=snapshot_from_tree(tree)
        row=s.quiz_question_controls[0]['choices'][0]
        self.assertEqual((row['letter'],row['control_bounds'],row['selected']),('A',(100,310,140,350),True))
        self.assertNotIn('错乱字',str(s.quiz_question_controls))

    def test_selection_mask_excludes_blue_outside_actual_circle(self):
        q=question();im=np.full((500,500,3),255,np.uint8)
        cv2.rectangle(im,(107,293),(113,333),(255,120,0),-1)
        self.assertFalse(_option_selected(im,q,313,127,20))
        cv2.circle(im,(127,313),15,(255,120,0),-1)
        self.assertTrue(_option_selected(im,q,313,127,20))
