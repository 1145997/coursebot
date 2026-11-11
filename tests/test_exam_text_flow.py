"""真实文本控件语义的填空事务：按空号、读回、变更保护和去重。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from coursebot.accessibility import AccessibilityActionError
from coursebot.automation import ExamProgress, NavigationFailed, StopAutomation
from coursebot.course_state import CourseSnapshot
from coursebot.vision import ExamQuestion, PageView
from test_exam_recovery import line, worker, page, question


class TextReader:
    def __init__(self, values):
        self.values = list(values); self.generation = 0; self.inputs = []
        self.page = 'course:chapter@1'; self.identity = '1'*64
        self.unknown = False

    def read(self):
        self.generation += 1
        fields = [dict(index=index+1, label=f'第{index+1}空', value=value, value_known=True,
            bounds=(100, 300+index*80, 800, 350+index*80), offscreen=False, enabled=True,
            token=f'{self.generation}:{index+1}') for index,value in enumerate(self.values)]
        group = dict(number='5', key='question5', kind='填空题', fields=fields,
            fields_complete=True, stem_text='实际题干()', identity=self.identity)
        return CourseSnapshot(self.page, page_kind='quiz', quiz_question_controls=[group])

    def read_exam_text(self, token, **kw):
        generation,index = map(int,token.split(':'))
        if generation != self.generation: raise AccessibilityActionError('stale')
        return self.values[index-1]

    def set_exam_text(self, token, text, *, expected_value, **kw):
        self.asserted = self.read_exam_text(token, **kw)
        if self.asserted != expected_value: raise AccessibilityActionError('changed')
        index = int(token.split(':')[1])-1
        self.inputs.append((index+1,text))
        if self.unknown: raise AccessibilityActionError('unknown after input')
        self.values[index] = text
        self.generation += 1
        return text


def setup(values=('',)):
    w, _ = worker(PageView(1400,1000,[])); reader = TextReader(values)
    group = reader.read().quiz_question_controls[0]
    q = ExamQuestion('5','填空题','实际题干()',line('5【填空题】实际题干()',100,200),
        native_key='question5',text_fields=group['fields'],text_identity=group['identity'])
    p = ExamProgress(scope='course:chapter', initialized=True)
    w._browser_reader = reader; w._require_input_foreground = Mock()
    w.llm.solve_text.return_value = SimpleNamespace(values=['模型正文'], reason='测试', latency=.1)
    return w, reader, q, p


class ExamTextFlowTests(unittest.TestCase):
    def test_cancel_swallowed_by_accessibility_still_stops_worker_without_recovery_or_submit(self):
        w,r,q,p=setup()
        def cancelled(*args,**kwargs):
            w.stop_event.set()
            raise AccessibilityActionError('caret proof unavailable')
        r.set_exam_text=Mock(side_effect=cancelled)
        with self.assertRaises(StopAutomation):
            w._answer_exam_text(q,p)
        self.assertEqual(p.answered,{})
        w._submit_exam.assert_not_called()

    def test_five_question_sheet_fills_last_text_question_then_submits_once(self):
        w,r,q,p=setup()
        view=page([question(str(index),'A') for index in range(1,5)]+[q],total=5)
        w._scan.return_value=view
        frame=w._grab()
        self.assertTrue(w._handle_exam(view,frame,_progress=p))
        self.assertEqual(set(p.answered),{'1','2','3','4','5'})
        self.assertEqual(r.inputs,[(1,'模型正文')])
        w._submit_exam.assert_called_once()
        w.llm.solve.assert_not_called()
    def test_fill_is_counted_only_after_exact_final_readback_and_is_not_repeated(self):
        w,r,q,p = setup()
        self.assertTrue(w._answer_exam_text(q,p))
        self.assertEqual(r.inputs,[(1,'模型正文')]); self.assertEqual(p.answered['5'],{'模型正文'})
        self.assertEqual(w.quizzes_solved,1)
        self.assertFalse(w._answer_exam_text(q,p))
        w.llm.solve_text.assert_called_once(); self.assertEqual(len(r.inputs),1)

    def test_existing_content_is_preserved_without_model_or_recount(self):
        w,r,q,p = setup(('已有正文',))
        self.assertTrue(w._answer_exam_text(q,p))
        w.llm.solve_text.assert_not_called(); self.assertEqual(r.inputs,[])
        self.assertEqual(w.quizzes_solved,0)

    def test_multi_blank_only_fills_missing_positions_and_refreshes_tokens(self):
        w,r,q,p = setup(('已有正文','',''))
        w.llm.solve_text.return_value.values=['第二空,含逗号','第三 空']
        self.assertTrue(w._answer_exam_text(q,p))
        self.assertEqual(r.values,['已有正文','第二空,含逗号','第三 空'])
        self.assertEqual(r.inputs,[(2,'第二空,含逗号'),(3,'第三 空')])
        self.assertEqual(w.llm.solve_text.call_args.args[1],2)

    def test_identity_or_page_change_after_model_wait_never_inputs(self):
        for change in ('identity','page'):
            w,r,q,p = setup()
            def solve(*args,**kwargs):
                setattr(r,change,'2'*64 if change=='identity' else 'course:other@1')
                return SimpleNamespace(values=['答案'])
            w.llm.solve_text.side_effect=solve
            with self.assertRaises(NavigationFailed):w._answer_exam_text(q,p)
            self.assertEqual(r.inputs,[]);self.assertEqual(p.answered,{})

    def test_unknown_input_is_not_repeated_or_counted_until_fresh_value_matches(self):
        w,r,q,p=setup();r.unknown=True
        with self.assertRaises(NavigationFailed):w._answer_exam_text(q,p)
        with self.assertRaises(NavigationFailed):w._answer_exam_text(q,p)
        self.assertEqual(len(r.inputs),1);self.assertEqual(p.answered,{})
        r.values[0]='模型正文';r.unknown=False
        self.assertTrue(w._answer_exam_text(q,p))
        self.assertEqual(len(r.inputs),1)

    def test_changed_existing_value_during_model_wait_is_not_overwritten(self):
        w,r,q,p=setup()
        def solve(*args,**kwargs):
            r.values[0]='用户新输入'
            return SimpleNamespace(values=['模型正文'])
        w.llm.solve_text.side_effect=solve
        with self.assertRaisesRegex(NavigationFailed,'内容已变化'):w._answer_exam_text(q,p)
        self.assertEqual(r.values,['用户新输入']);self.assertEqual(r.inputs,[])

    def test_dry_run_and_verification_never_fill_or_request_model(self):
        w,r,q,p=setup();w.settings.dry_run=True
        with self.assertRaises(StopAutomation):w._answer_exam_text(q,p)
        w.llm.solve_text.assert_not_called();self.assertEqual(r.inputs,[])
        w.settings.dry_run=False;w.verify_exam_only=True
        self.assertFalse(w._answer_exam_text(q,p))
        w.llm.solve_text.assert_not_called()


if __name__=='__main__':unittest.main()
