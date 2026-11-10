"""文本题须绑定真实编辑框；输入值不等于平台批改证据。"""
from copy import deepcopy
import unittest

import cv2
import numpy as np

from coursebot.vision import ExamQuestion, PageView, apply_native_exam_controls, _build_exam_questions, read_exam_feedback
from test_exam_recovery import line, page


def text_group():
    return dict(number='5',kind='填空题',key='question5',stem_text='完整题干()尾文',
        stem_bounds=(100,200,800,230),bounds=(100,200,900,600),fields_complete=True,identity='a'*64,
        fields=[dict(index=1,label='第1空',token='1:field',value='',value_known=True,
            bounds=(160,300,800,400),offscreen=False,enabled=True)])


class TextQuestionVisionTests(unittest.TestCase):
    def test_text_question_never_turns_blank_label_into_a_radio_option(self):
        image=np.full((1000,1400,3),255,np.uint8)
        lines=[line('5【填空题】实际题干()',100,200),line('第1空:',160,300)]
        found=_build_exam_questions(image,lines,1400,1000,None)[0]
        self.assertEqual(found.options,[]);self.assertFalse(found.complete)

    def test_native_complete_editor_restores_full_stem_without_options(self):
        image=np.full((1000,1400,3),255,np.uint8)
        q=ExamQuestion('5','填空题','截断题干',line('5【填空题】截断题干',100,200))
        view=page([q],total=5)
        view.lines=[line('5【填空题】实际题干()',100,200,250),line('尾文',600,200,90)]
        group=text_group();group['stem_text']='原生混淆码宬宨'
        apply_native_exam_controls(image,view,[group])
        self.assertTrue(q.complete);self.assertEqual(q.text,'实际题干() 尾文')
        self.assertEqual(q.options,[]);self.assertEqual(q.text_fields[0]['index'],1)

    def test_missing_ocr_header_is_recovered_only_from_visible_native_text_stem(self):
        image=np.full((1000,1400,3),255,np.uint8); view=page([],total=5)
        view.lines=[line('实际渲染题干()',200,200,250)]
        apply_native_exam_controls(image,view,[text_group()])
        self.assertEqual([q.number for q in view.exam.questions],['5'])
        self.assertTrue(view.exam.questions[0].complete)
        group=text_group();group['stem_bounds']=(100,-200,800,-170)
        hidden=page([],total=5);apply_native_exam_controls(image,hidden,[group])
        self.assertEqual(hidden.exam.questions,[])

    def test_clipped_or_unknown_editor_is_incomplete(self):
        for change in (dict(bounds=(160,900,800,1100)),dict(value_known=False),dict(offscreen=True)):
            image=np.full((1000,1400,3),255,np.uint8); view=page([],total=5)
            view.lines=[line('实际渲染题干()',200,200,250)]
            group=text_group();group['fields'][0].update(change)
            apply_native_exam_controls(image,view,[group])
            self.assertFalse(view.exam.questions[0].complete)

    def test_single_blank_review_reads_explicit_submitted_text_and_mark_only(self):
        image=np.full((1000,1400,3),255,np.uint8);view=page([],total=5)
        view.lines=[line('实际渲染题干()',200,200,250)]
        apply_native_exam_controls(image,view,[text_group()])
        anchor=line('我的答案：模型正文',180,600)
        cv2.circle(image,(900,613),8,(0,200,0),-1)
        feedback=read_exam_feedback(image,[anchor],view.exam.questions,1400)[0]
        self.assertEqual(feedback.answer,['模型正文']);self.assertEqual(feedback.verdict,'correct')
        view.exam.questions[0].text_fields[0]['value']='模型正文'
        self.assertEqual(read_exam_feedback(image,[],view.exam.questions,1400),[])

    def test_wrapped_submitted_answer_is_not_saved_as_short_first_line(self):
        image=np.full((1000,1400,3),255,np.uint8);view=page([],total=5)
        view.lines=[line('实际渲染题干()',200,200,250)]
        apply_native_exam_controls(image,view,[text_group()])
        anchor=line('我的答案：首行',180,600)
        cv2.rectangle(image,(300,635),(480,650),(30,30,30),-1)
        cv2.circle(image,(900,613),8,(0,200,0),-1)
        result=read_exam_feedback(image,[anchor,line('续行内容',300,633)],view.exam.questions,1400)[0]
        self.assertEqual(result.answer,[])

    def test_answer_words_are_preserved_and_merged_reference_fields_are_refused(self):
        image=np.full((1000,1400,3),255,np.uint8);view=page([],total=5)
        view.lines=[line('实际渲染题干()',200,200,250)]
        apply_native_exam_controls(image,view,[text_group()])
        cv2.circle(image,(900,613),8,(0,200,0),-1)
        for value in ['矩阵分解与解析方法','批改结果的分析','文本  内部 空格']:
            anchor=line('我的答案：'+value,180,600,400)
            feedback=read_exam_feedback(image,[anchor],view.exam.questions,1400)[0]
            self.assertEqual(feedback.answer,[value])
        for value in ['短答 正确答案：参考','短答；解析：另一字段']:
            anchor=line('我的答案：'+value,180,600,400)
            feedback=read_exam_feedback(image,[anchor],view.exam.questions,1400)[0]
            self.assertEqual(feedback.answer,[])


if __name__=='__main__':unittest.main()
