"""批改证据、排除记忆及重做状态机；不访问桌面或真实模型。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from coursebot.automation import AutomationWorker, ExamProgress, NavigationFailed, ForegroundRecheck
from coursebot.exam_retry import ExamRetryMemory, question_identity
from coursebot.llm import LLMClient, LLMError
from coursebot.config import Settings
from coursebot.course_state import CourseSnapshot
from coursebot.vision import (ExamFeedback, _answer_feedback_mark, read_exam_feedback,
                             detect_exam_page, _build_exam_questions, QuizOption)
from test_exam_recovery import line, question, page, worker


def select_and_confirm(q, letters):
    for option in q.options:
        option.selected = option.letter in letters
    return True


class RetryMemoryTests(unittest.TestCase):
    def test_new_wrong_answers_accumulate_and_survive_restart(self):
        q=question(); memory=ExamRetryMemory()
        memory.observe(ExamFeedback(q,['A'],'wrong'))
        memory.observe(ExamFeedback(q,['B'],'wrong'))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'history.json'; memory.save(path,'scope')
            loaded=ExamRetryMemory(); loaded.load(path,'scope')
            self.assertEqual(loaded.excluded(q),{'A','B'})

    def test_exam_retry_migration_is_separate_from_popup_retry_and_keeps_explicit_choices(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json'
            for payload,expected in [({},3),({'quiz_retry':1},3),({'quiz_retry':0},0),
                                     ({'quiz_retry':5},5),({'quiz_retry':1,'exam_retry':1},1)]:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload),encoding='utf-8')
                    self.assertEqual(Settings.load(path).exam_retry,expected)
    def test_single_wrong_is_excluded_but_unknown_and_partial_are_not(self):
        q = question()
        for verdict, expected in [('wrong', {'A'}), ('unknown', set()), ('partial', set())]:
            memory = ExamRetryMemory()
            memory.observe(ExamFeedback(q, ['A'], verdict))
            self.assertEqual(memory.excluded(q), expected)

    def test_true_false_wrong_is_excluded(self):
        q = question(); q.kind = '判断题'
        memory = ExamRetryMemory()
        memory.observe(ExamFeedback(q, ['B'], 'wrong'))
        self.assertEqual(memory.excluded(q), {'B'})

    def test_multi_wrong_or_partial_never_excludes_members(self):
        q = question(); q.kind = '多选题'
        for verdict in ['wrong', 'partial']:
            memory = ExamRetryMemory()
            memory.observe(ExamFeedback(q, ['A', 'B'], verdict))
            self.assertEqual(memory.excluded(q), set())
            self.assertEqual(memory.records, {})

    def test_reordered_letters_map_by_option_text_and_ignore_question_number(self):
        old = question(); new = question('5')
        new.options[0].text, new.options[1].text = new.options[1].text, new.options[0].text
        memory = ExamRetryMemory()
        memory.observe(ExamFeedback(old, ['A'], 'wrong'))
        self.assertEqual(question_identity(old), question_identity(new))
        self.assertEqual(memory.excluded(new), {'B'})

    def test_changed_stem_or_options_cannot_inherit_wrong_choices(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(ExamFeedback(q, ['A'], 'wrong'))
        other = question(); other.text += '不同'
        self.assertEqual(memory.excluded(other), set())
        other = question(); other.options[1].text += '不同'
        self.assertEqual(memory.excluded(other), set())

    def test_semantically_meaningful_punctuation_is_not_removed_from_identity(self):
        first = question(); second = question()
        first.text = '甲-乙'; second.text = '甲乙'
        self.assertNotEqual(question_identity(first), question_identity(second))

    def test_trailing_terminal_punctuation_drift_keeps_option_identity(self):
        first = question(); second = question()
        first.options[1].text = '选项乙。'; second.options[1].text = '选项乙'
        self.assertEqual(question_identity(first), question_identity(second))
        first.text = '题干结束.'; second.text = '题干结束'
        self.assertEqual(question_identity(first), question_identity(second))

    def test_incomplete_or_unbound_submitted_answer_is_not_evidence(self):
        for incomplete, answer in [(True, ['A']), (False, []), (False, ['D']), (False, ['A', 'B'])]:
            q = question(); q.complete = not incomplete
            memory = ExamRetryMemory()
            memory.observe(ExamFeedback(q, answer, 'wrong'))
            self.assertEqual(memory.excluded(q), set())

    def test_confirmed_correct_answer_survives_option_reorder(self):
        q = question(); memory = ExamRetryMemory()
        memory.observe(ExamFeedback(q, ['B'], 'correct'))
        q.options[0].text, q.options[1].text = q.options[1].text, q.options[0].text
        self.assertEqual(memory.confirmed(q), ['A'])

    def test_conflicting_feedback_is_not_silently_overwritten(self):
        memory = ExamRetryMemory(); q = question()
        memory.observe(ExamFeedback(q, ['A'], 'wrong'))
        with self.assertRaisesRegex(ValueError, '冲突'):
            memory.observe(ExamFeedback(q, ['A'], 'correct'))

    def test_history_is_scoped_and_multiselect_members_are_not_excluded_after_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'history.json'
            q = question(); memory = ExamRetryMemory()
            memory.observe(ExamFeedback(q, ['A'], 'wrong'))
            multi = question(); multi.kind = '多选题'
            memory.observe(ExamFeedback(multi, ['A', 'B'], 'partial'))
            memory.save(path, 'course:chapter')
            loaded = ExamRetryMemory(); loaded.load(path, 'course:chapter')
            self.assertEqual(loaded.excluded(q), {'A'})
            other = ExamRetryMemory(); other.load(path, 'other:chapter')
            self.assertEqual(other.records, {})
            self.assertEqual(loaded.failed_multi_groups(multi), [(['A', 'B'], 'partial')])
            self.assertEqual(loaded.excluded(multi), set())
            self.assertEqual(other.multi_feedback, {})

    def test_corrupt_history_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'history.json'
            for payload in ['bad json', '[]', json.dumps({'scope': {'a'*64: dict(kind='单选题', wrong='A')}})]:
                path.write_text(payload, encoding='utf-8')
                memory = ExamRetryMemory(); memory.load(path, 'scope')
                self.assertEqual(memory.records, {})


class FeedbackVisionTests(unittest.TestCase):
    def test_completed_result_header_is_positive_evidence(self):
        image=np.full((1000,1400,3),255,np.uint8)
        lines=[line('已完成',700,200),line('我的答案:B',100,600)]
        exam=detect_exam_page(image,lines,1400,1000,False)
        self.assertTrue(exam.passed and exam.result)
        self.assertEqual(exam.result_evidence,'visible-completion-label')

    def test_scores_and_correct_answer_alone_are_not_positive_pass_evidence(self):
        image=np.full((1000,1400,3),255,np.uint8)
        lines=[line('我的答案:B',100,600),line('正确答案:B',100,650),line('33.3分',700,600)]
        exam=detect_exam_page(image,lines,1400,1000,False)
        self.assertTrue(exam.result)
        self.assertFalse(exam.passed)

    def test_sidebar_completed_label_and_failed_banner_do_not_confirm_success(self):
        image=np.full((1000,1400,3),255,np.uint8)
        for lines in [[line('已完成',1100,200),line('我的答案:B',100,600)],
                      [line('任务点已完成',100,200),line('未达到及格线，请重做',500,300),line('我的答案:B',100,600)]]:
            self.assertFalse(detect_exam_page(image,lines,1400,1000,False).passed)
    def test_answer_card_border_cannot_become_a_fifth_option(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line('1【单选题】普通题目', 100, 100)]
        for y, text in zip([210, 290, 370, 450], ['甲', '乙', '丙', '丁']):
            cv2.circle(image, (127, y), 20, (235, 235, 235), 2)
            lines.append(line(text, 170, y-10, 50))
        cv2.rectangle(image, (100, 550), (1000, 620), (220, 220, 220), 3)
        lines.append(line('我的答案:A', 120, 570))
        q = _build_exam_questions(image, lines, 1400, 1000, None)[0]
        self.assertTrue(q.complete)
        self.assertEqual([o.letter for o in q.options], ['A', 'B', 'C', 'D'])

    def test_multiselect_square_controls_include_unselected_members(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line('1【多选题】普通题目', 100, 100)]
        for i, y in enumerate([210, 290, 370, 450]):
            cv2.rectangle(image, (120, y-20), (160, y+20),
                          (255, 150, 50) if i in (0, 3) else (230, 230, 230),
                          -1 if i in (0, 3) else 1)
            lines.append(line('选项' + str(i), 180, y-10, 90))
        lines.append(line('我的答案:AD', 120, 570))
        q = _build_exam_questions(image, lines, 1400, 1000, None)[0]
        self.assertEqual([o.letter for o in q.options], ['A', 'B', 'C', 'D'])
        self.assertEqual([o.letter for o in q.options if o.selected], ['A', 'D'])
    def test_failed_modal_is_not_a_passed_result(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line('未达到及格线，请重做', 450, 440), line('取消', 650, 550, 70),
                 line('确定', 800, 550, 70), line('我的答案:A', 100, 700), line('下一节', 600, 900)]
        exam = detect_exam_page(image, lines, 1400, 1000, False)
        self.assertTrue(exam.detected and exam.retry_required)
        self.assertTrue(exam.retry_dialog)
        self.assertFalse(exam.result)
        self.assertEqual(exam.retry_cancel.text, '取消')

    def test_inline_failed_badge_is_not_an_obstructing_modal(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line('章节测验', 100, 210), line('未达到及格线，请重做', 760, 210),
                 line('题量:3', 100, 300), line('1【单选题】普通题目', 100, 390),
                 line('我的答案:A', 120, 700)]
        exam = detect_exam_page(image, lines, 1400, 1000, False)
        self.assertTrue(exam.retry_required and exam.review)
        self.assertFalse(exam.retry_dialog or exam.result)
        self.assertIsNone(exam.retry_cancel)
        self.assertIsNone(exam.retry_confirm)

    def test_modal_title_is_evidence_even_when_buttons_are_unreadable(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line('提示', 450, 350), line('未达到及格线，请重做', 450, 440)]
        exam = detect_exam_page(image, lines, 1400, 1000, False)
        self.assertTrue(exam.retry_dialog)

    def test_modal_is_found_even_when_same_failed_badge_is_visible_above_it(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        lines = [line('未达到及格线，请重做', 760, 150), line('提示', 450, 350),
                 line('未达到及格线，请重做', 450, 440), line('取消', 650, 550, 70),
                 line('确定', 800, 550, 70)]
        exam = detect_exam_page(image, lines, 1400, 1000, False)
        self.assertTrue(exam.retry_dialog)
        self.assertEqual(exam.retry_cancel.text, '取消')

    def test_red_annotation_rectangle_is_not_a_wrong_mark(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        anchor = line('我的答案:A', 100, 600)
        cv2.rectangle(image, (900, 590), (947, 637), (0, 0, 255), 4)
        self.assertEqual(_answer_feedback_mark(image, anchor, 1008)[0], 'unknown')
        cv2.line(image, (910, 601), (936, 627), (0, 0, 255), 5)
        cv2.line(image, (936, 601), (910, 627), (0, 0, 255), 5)
        self.assertEqual(_answer_feedback_mark(image, anchor, 1008)[0], 'wrong')

    def test_orange_partial_is_separate_from_wrong(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        anchor = line('我的答案:AB', 100, 600)
        cv2.line(image, (910, 601), (936, 627), (0, 170, 255), 5)
        cv2.line(image, (936, 601), (910, 627), (0, 170, 255), 5)
        self.assertEqual(_answer_feedback_mark(image, anchor, 1008)[0], 'partial')

    def test_submitted_letter_is_bound_to_its_question_not_current_selection(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        q = question(selected='B')
        anchor = line('我的答案:', 100, 600, 110)
        for a, b in [((910, 601), (936, 627)), ((936, 601), (910, 627))]:
            cv2.line(image, a, b, (0, 0, 255), 5)
        feedback = read_exam_feedback(image, [anchor, line('A', 220, 600, 20)], [q], 1400)
        self.assertEqual(feedback[0].answer, ['A'])
        self.assertEqual(feedback[0].verdict, 'wrong')

    def test_grading_mark_beyond_72_percent_is_read(self):
        image = np.full((1000, 1400, 3), 255, np.uint8)
        anchor = line('我的答案:A', 100, 600, 110)
        cv2.line(image, (1022, 606), (1034, 618), (0, 180, 0), 5)
        cv2.line(image, (1034, 618), (1052, 590), (0, 180, 0), 5)
        feedback = read_exam_feedback(image, [anchor], [question()], 1400)
        self.assertEqual(feedback[0].verdict, 'correct')
        self.assertEqual(feedback[0].answer, ['A'])


class RetryLLMTests(unittest.TestCase):
    def client(self, reply):
        client = LLMClient(Settings())
        client._chat = Mock(return_value=(json.dumps(dict(answer=reply, reason='测试')), '', None))
        return client

    def test_prompt_removes_wrong_choice_without_renumbering(self):
        client = self.client(['C'])
        answer = client.solve('题干', {'A': '甲', 'B': '乙', 'C': '丙'}, kind='单选题', excluded_letters={'B'})
        prompt = client._chat.call_args.args[1]
        self.assertNotIn('B. 乙', prompt)
        self.assertIn('C. 丙', prompt)
        self.assertEqual(answer.letters, ['C'])

    def test_blocked_model_answer_cannot_be_clicked(self):
        for reply in [['A'], ['A', 'B']]:
            client = self.client(reply)
            with self.assertRaises(LLMError):
                client.solve('题干', {'A': '甲', 'B': '乙'}, kind='单选题', excluded_letters={'A'})

    def test_multiselect_prompt_always_keeps_all_options(self):
        client = self.client(['A', 'B'])
        self.assertEqual(client.solve('题干', {'A': '甲', 'B': '乙'}, kind='多选题', excluded_letters={'A'}).letters, ['A', 'B'])
        self.assertIn('A. 甲', client._chat.call_args.args[1])


class RetryFlowTests(unittest.TestCase):
    def test_unchanged_correct_last_question_accepts_new_native_completion_after_submit(self):
        q=question('3'); view=page([q],total=3,result=True); view.exam.review=True
        view.exam.feedback=[ExamFeedback(q,['A'],'correct')]
        w,frame=worker(view); w._click_line=Mock(); w._browser_reader=Mock()
        w._course_controller.page_key='course:chapter@1'
        w._browser_reader.read.side_effect=[CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=False),
            CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=False),
            CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=True)]
        _,result=AutomationWorker._submit_exam(w,view,frame,previous_feedback=(('1',('A',),'wrong'),('3',('A',),'correct')))
        self.assertTrue(result.exam.passed)
        w._click_line.assert_called_once()
        w._scroll_exam_to_top.assert_not_called()

    def test_already_passed_result_is_accepted_without_answering_even_when_auto_quiz_off(self):
        view=page([question('3')],total=3,result=True); view.exam.review=True
        w,frame=worker(view); w.settings.auto_quiz=False; w._browser_reader=Mock()
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=True)
        w._select_exam_options=Mock()
        self.assertTrue(w._handle_exam(view,frame))
        self.assertTrue(w._chapter_quiz_done)
        w.llm.solve.assert_not_called(); w._select_exam_options.assert_not_called(); w._submit_exam.assert_not_called()

    def test_already_completed_result_is_not_submitted_again(self):
        view=page([question('3')],result=True); view.exam.review=True
        w,frame=worker(view); w._click_line=Mock(); w._browser_reader=Mock()
        w._course_controller.page_key='course:chapter@1'
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=True)
        _,result=AutomationWorker._submit_exam(w,view,frame,previous_feedback=())
        self.assertTrue(result.exam.passed)
        w._click_line.assert_not_called()

    def test_completion_from_another_chapter_is_not_accepted(self):
        view=page([],result=True); view.exam.review=True
        w,frame=worker(view); w._browser_reader=Mock(); w._course_controller.page_key='course:chapter'
        w._browser_reader.read.return_value=CourseSnapshot('course:other',page_kind='quiz',quiz_completed=True)
        with self.assertRaisesRegex(NavigationFailed,'章节已变化'):
            w._confirm_exam_result(view)
        self.assertFalse(view.exam.passed)

    def test_native_incomplete_or_false_status_cannot_be_replaced_by_visible_success_text(self):
        for s in [CourseSnapshot('course:chapter',complete=False,quiz_completed=True),
                  CourseSnapshot('course:chapter',quiz_completed=False)]:
            view=page([],result=True); view.exam.review=True; view.exam.passed=True
            view.exam.result_evidence='visible-completion-label'
            w,frame=worker(view); w._browser_reader=Mock(); w._browser_reader.read.return_value=s
            self.assertFalse(w._confirm_exam_result(view))

    def test_changed_grading_still_waits_for_native_task_completion(self):
        q=question(); view=page([q],total=1,result=True); view.exam.review=True
        view.exam.feedback=[ExamFeedback(q,['B'],'correct')]
        w,frame=worker(view); w._browser_reader=Mock(); w._click_line=Mock()
        w._course_controller.page_key='course:chapter@1'
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=False)
        with self.assertRaisesRegex(NavigationFailed,'未确认新的批改'):
            AutomationWorker._submit_exam(w,view,frame,previous_feedback=(('1',('A',),'wrong'),))
        w._click_line.assert_called_once()
        self.assertFalse(w._chapter_quiz_done)

    def test_header_completion_is_read_when_last_visible_feedback_has_not_changed(self):
        q=question('3'); bottom=page([q],total=3,result=True); bottom.exam.review=True
        bottom.exam.feedback=[ExamFeedback(q,['A'],'correct')]
        top=page([],total=3,result=True); top.exam.review=True; top.exam.passed=True
        top.exam.result_evidence='visible-completion-label'
        w,frame=worker(bottom); stage=[False]; w._click_line=Mock()
        w._scan.side_effect=lambda _:top if stage[0] else bottom
        def scroll_top():
            stage[0]=True
            return frame
        w._scroll_exam_to_top.side_effect=scroll_top
        _,result=AutomationWorker._submit_exam(w,bottom,frame,previous_feedback=(('3',('A',),'correct'),))
        self.assertTrue(result.exam.passed)
        w._click_line.assert_called_once(); w._scroll_exam_to_top.assert_called_once()

    def test_native_completed_quiz_continues_to_pending_flow_without_llm_or_submit(self):
        view=page([question('3')],result=True); view.exam.review=True
        w,frame=worker(view); w.settings.auto_quiz=False; w._browser_reader=Mock()
        snapshot=CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=True)
        w._browser_reader.read.return_value=snapshot; w._open_accessible_pending=Mock(return_value=True)
        self.assertTrue(w._handle_accessible_nonvideo(snapshot))
        w._open_accessible_pending.assert_called_once()
        w.llm.solve.assert_not_called(); w._submit_exam.assert_not_called()

    def test_readonly_inspection_confirms_passed_quiz_without_resolving_questions(self):
        view=page([question('3')],result=True); view.exam.review=True
        w,frame=worker(view); w.capture=Mock(); w._browser_reader=Mock()
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter@1',page_kind='quiz',quiz_completed=True)
        w._collect_exam_review=Mock()
        w._inspect_exam_review()
        w._collect_exam_review.assert_not_called(); w._submit_exam.assert_not_called()
        self.assertIn('已通过',w._stop_reason)

    def test_four_choice_wrong_answers_accumulate_until_only_untried_choice_remains(self):
        q=question(selected='A')
        q.options += [QuizOption('C','选项丙',line('丙',160,460)), QuizOption('D','选项丁',line('丁',160,540))]
        first=page([q],total=1); first.exam.review=True; first.exam.retry_required=True
        first.exam.feedback=[ExamFeedback(q,['A'],'wrong')]
        w,frame=worker(first); stage=[first]; submits=[0]
        w.settings.quiz_retry=1; w.settings.exam_retry=3
        w._scan.side_effect=lambda _:stage[0]
        w._select_exam_options=Mock(side_effect=select_and_confirm)
        w.llm.solve.side_effect=[Mock(letters=['B'],reason='test',latency=0,confidence=1),
                                 Mock(letters=['C'],reason='test',latency=0,confidence=1)]
        def submit(*args,**kwargs):
            submits[0]+=1
            if submits[0]==3:
                stage[0]=page([],result=True)
            else:
                stage[0]=page([q],total=1)
                stage[0].exam.review=True; stage[0].exam.retry_required=True
                stage[0].exam.feedback=[ExamFeedback(q,['B' if submits[0]==1 else 'C'],'wrong')]
            return frame,stage[0]
        w._submit_exam.side_effect=submit
        progress=ExamProgress(initialized=True)
        self.assertTrue(w._handle_exam(first,frame,_progress=progress))
        self.assertEqual(progress.memory.excluded(q),{'A','B','C'})
        self.assertEqual(w._select_exam_options.call_args.args[1],['D'])
        self.assertEqual(w.llm.solve.call_count,2)
        self.assertEqual(w._submit_exam.call_count,3)
        self.assertEqual(w.quizzes_solved,1)

    def test_missing_grading_is_rescanned_before_next_attempt(self):
        first=page([question('1')],total=2); first.exam.review=True
        first.exam.feedback=[ExamFeedback(first.exam.questions[0],['A'],'wrong')]
        second=page([question('1'),question('2')],total=2); second.exam.review=True
        second.exam.feedback=[ExamFeedback(q,['A'],'wrong') for q in second.exam.questions]
        w,frame=worker(first); stage=[0]
        def top():
            stage[0]+=1
            return frame
        w._scroll_exam_to_top.side_effect=top
        w._scan.side_effect=lambda _:first if stage[0]==1 else second
        progress=ExamProgress()
        self.assertTrue(w._collect_exam_review(progress)[2])
        self.assertEqual(w._scroll_exam_to_top.call_count,2)
        self.assertEqual(progress.retry_attempts,0)
        w.llm.solve.assert_not_called(); w._submit_exam.assert_not_called()

    def test_persistently_missing_grading_never_starts_another_attempt(self):
        view=page([question('2')],total=2); view.exam.review=True
        view.exam.feedback=[ExamFeedback(view.exam.questions[0],['A'],'wrong')]
        w,frame=worker(view); progress=ExamProgress()
        with self.assertRaisesRegex(NavigationFailed,'批改仍未读齐.*1'):
            w._collect_exam_review(progress)
        self.assertEqual(w._scroll_exam_to_top.call_count,2)
        self.assertEqual(progress.retry_attempts,0)
        w._submit_exam.assert_not_called()

    def test_unchanged_failed_multiselect_is_not_submitted_again(self):
        q=question(selected='A'); q.kind='多选题'
        view=page([q],total=1); w,frame=worker(view)
        progress=ExamProgress(initialized=True,in_retry=True,review_feedback={'1':(('A',),'wrong')})
        w._select_exam_options=Mock(side_effect=select_and_confirm)
        with self.assertRaisesRegex(NavigationFailed,'完全相同，未重复提交'):
            w._handle_exam(view,frame,_progress=progress)
        w._submit_exam.assert_not_called()

    def test_read_only_review_inspection_never_solves_selects_submits_or_navigates(self):
        view=page([question()],total=1); w,frame=worker(view)
        w.capture=Mock(); w._browser_reader=Mock()
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter',complete=True)
        w._collect_exam_review=Mock(return_value=(frame,view,True))
        w._select_exam_options=Mock(); w._advance=Mock()
        w._inspect_exam_review()
        w._collect_exam_review.assert_called_once()
        w.llm.solve.assert_not_called(); w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called(); w._advance.assert_not_called()
        self.assertIn('未改选项',w._stop_reason)

    def test_read_only_review_does_not_close_a_modal(self):
        view=page([],total=1); view.exam.retry_dialog=True
        w,frame=worker(view); w.capture=Mock(); w._browser_reader=Mock()
        w._browser_reader.read.return_value=CourseSnapshot('course:chapter',complete=True)
        w._collect_exam_review=Mock(); w._click_line=Mock()
        with self.assertRaisesRegex(NavigationFailed,'请先手动关闭'):
            w._inspect_exam_review()
        w._click_line.assert_not_called(); w._collect_exam_review.assert_not_called()

    def test_editable_failed_badge_can_be_retried_in_place_and_does_not_loop(self):
        q = question(selected='A'); view = page([q], total=1)
        view.exam.retry_required = True; view.exam.review = True
        view.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        w, frame = worker(view); w._click_line = Mock()
        w._select_exam_options = Mock(side_effect=select_and_confirm)
        progress = ExamProgress(initialized=True)
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        w._click_line.assert_not_called()
        w._select_exam_options.assert_called_once()
        self.assertEqual(w._select_exam_options.call_args.args[1], ['B'])
        self.assertEqual(progress.retry_attempts, 1)
        w._submit_exam.assert_called_once()
        self.assertEqual(w._submit_exam.call_args.kwargs['previous_feedback'], (('1', ('A',), 'wrong'),))

    def test_dismissing_modal_to_persistent_badge_allows_in_place_retry(self):
        q = question(selected='A'); badge = page([q], total=1)
        badge.exam.retry_required = True; badge.exam.review = True
        badge.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        modal = page([]); modal.exam.retry_required = True; modal.exam.retry_dialog = True
        modal.exam.retry_cancel = line('取消', 500, 500)
        w, frame = worker(badge); w._click_line = Mock()
        w._select_exam_options = Mock(side_effect=select_and_confirm)
        self.assertTrue(w._handle_exam(modal, frame))
        w._click_line.assert_called_once()
        self.assertEqual(w._click_line.call_args.args[0].text, '取消')
        self.assertEqual(w._select_exam_options.call_args.args[1], ['B'])

    def test_new_modal_still_interrupts_an_active_retry(self):
        view = page([]); view.exam.retry_required = True; view.exam.retry_dialog = True
        self.assertTrue(AutomationWorker._exam_needs_retry(view, ExamProgress(in_retry=True)))

    def test_modal_with_unreadable_cancel_never_clicks_behind_it(self):
        view = page([]); view.exam.retry_required = True; view.exam.retry_dialog = True
        w, frame = worker(view); w._click_line = Mock()
        with self.assertRaisesRegex(NavigationFailed, '未找到取消按钮'):
            w._handle_exam(view, frame)
        w._click_line.assert_not_called()
        w._select_exam_options = Mock()
        w._submit_exam.assert_not_called()

    def test_unchanged_badge_after_submit_is_not_a_new_failure(self):
        q = question(); view = page([q], total=1)
        view.exam.review = True; view.exam.retry_required = True
        view.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        w, frame = worker(view); w._click_line = Mock()
        with self.assertRaisesRegex(NavigationFailed, '未确认新的批改'):
            AutomationWorker._submit_exam(w, view, frame, previous_feedback=(('1', ('A',), 'wrong'),))
        w._click_line.assert_called_once()

    def test_changed_grading_with_failed_badge_is_a_new_failure(self):
        q = question(); view = page([q], total=1)
        view.exam.review = True; view.exam.retry_required = True
        view.exam.feedback = [ExamFeedback(q, ['B'], 'wrong')]
        w, frame = worker(view); w._click_line = Mock()
        _, observed = AutomationWorker._submit_exam(w, view, frame, previous_feedback=(('1', ('A',), 'wrong'),))
        self.assertTrue(observed.exam.retry_required)
        w._click_line.assert_called_once()

    def test_failed_submit_collects_feedback_then_repairs_and_submits_once_per_attempt(self):
        q = question(selected='A'); form = page([q], total=1)
        review = page([q], total=1, result=True); review.exam.review = True
        review.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        modal = page([]); modal.exam.retry_required = True; modal.exam.retry_dialog = True
        modal.exam.retry_cancel = line('取消', 500, 500)
        w, frame = worker(form); stage = [form]
        w._scan.side_effect = lambda _: stage[0]
        w._click_line = Mock(side_effect=lambda *args: stage.__setitem__(0, review))
        w._select_exam_options = Mock(side_effect=select_and_confirm)
        w._submit_exam.side_effect = [(frame, modal), (frame, page([], result=True))]
        self.assertTrue(w._handle_exam(form, frame))
        w.llm.solve.assert_not_called()
        self.assertEqual(w._select_exam_options.call_args.args[1], ['B'])
        self.assertEqual(w._submit_exam.call_count, 2)
        self.assertTrue(w._chapter_quiz_done)
        self.assertEqual(w.quizzes_solved, 0)

    def test_focus_rescan_keeps_failure_state_and_retry_budget(self):
        view = page([]); view.exam.retry_required = True
        w, frame = worker(view)
        def interrupted(_view, _frame, progress):
            progress.failure_pending = True
            progress.retry_attempts = 1
            raise ForegroundRecheck()
        w._retry_failed_exam = Mock(side_effect=interrupted)
        with self.assertRaises(ForegroundRecheck): w._handle_exam(view, frame)
        cached = w._exam_progress
        w._retry_failed_exam = Mock(side_effect=NavigationFailed('仍需重做'))
        ordinary_review = page([], result=True)
        with self.assertRaisesRegex(NavigationFailed, '仍需重做'):
            w._handle_exam(ordinary_review, frame)
        self.assertIs(w._retry_failed_exam.call_args.args[2], cached)
        self.assertEqual(cached.retry_attempts, 1)
        self.assertFalse(w._chapter_quiz_done)

    def test_single_remaining_candidate_skips_model_and_old_wrong_selection(self):
        q = question(selected='A'); view = page([q], total=1)
        w, frame = worker(view)
        progress = ExamProgress(in_retry=True, initialized=True)
        progress.memory.observe(ExamFeedback(q, ['A'], 'wrong'))
        w._select_exam_options = Mock(side_effect=select_and_confirm)
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        w.llm.solve.assert_not_called()
        self.assertEqual(w._select_exam_options.call_args.args[1], ['B'])

    def test_failed_verification_never_clicks_or_retries(self):
        view = page([], result=True); view.exam.retry_required = True
        w, frame = worker(view); w.verify_exam_only = True; w._click_line = Mock()
        with self.assertRaisesRegex(NavigationFailed, '核验模式'):
            w._handle_exam(view, frame)
        w._click_line.assert_not_called(); w.llm.solve.assert_not_called()
        self.assertFalse(w._chapter_quiz_done)

    def test_all_excluded_stops_without_model_or_submit(self):
        q = question(); view = page([q], total=1); w, frame = worker(view)
        progress = ExamProgress(initialized=True)
        for a in ['A', 'B']: progress.memory.observe(ExamFeedback(q, [a], 'wrong'))
        with self.assertRaisesRegex(NavigationFailed, '全部选项'):
            w._handle_exam(view, frame, _progress=progress)
        w.llm.solve.assert_not_called(); w._submit_exam.assert_not_called()

    def test_retry_resolves_multi_with_full_candidates(self):
        q = question(selected='A'); q.kind = '多选题'
        view = page([q], total=1); w, frame = worker(view)
        progress = ExamProgress(in_retry=True, initialized=True)
        progress.memory.observe(ExamFeedback(q, ['A'], 'partial'))
        w.llm.solve.return_value.letters = ['A', 'B']
        w._select_exam_options = Mock(side_effect=select_and_confirm)
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(w.llm.solve.call_args.args[1], {'A': '选项甲', 'B': '选项乙'})
        self.assertNotIn('excluded_letters', w.llm.solve.call_args.kwargs)

    def test_known_correct_answer_is_reapplied_after_reset_without_model(self):
        q = question(); view = page([q], total=1); w, frame = worker(view)
        progress = ExamProgress(in_retry=True, initialized=True)
        progress.memory.observe(ExamFeedback(q, ['B'], 'correct'))
        w._select_exam_options = Mock(side_effect=select_and_confirm)
        self.assertTrue(w._handle_exam(view, frame, _progress=progress))
        self.assertEqual(w._select_exam_options.call_args.args[1], ['B'])
        w.llm.solve.assert_not_called()

    def test_retry_budget_exhausted_keeps_failed_state_and_feedback(self):
        q = question(selected='A'); view = page([q], total=1)
        view.exam.review = True; view.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        w, frame = worker(view); progress = ExamProgress(retry_attempts=1)
        w.settings.exam_retry = 1
        with self.assertRaisesRegex(NavigationFailed, '用完 1/1 轮'):
            w._retry_failed_exam(view, frame, progress)
        self.assertEqual(progress.memory.excluded(q), {'A'})
        self.assertFalse(w._chapter_quiz_done)
        w._submit_exam.assert_not_called()

    def test_overall_failure_does_not_blacklist_ungraded_questions(self):
        view = page([question(selected='A')], total=1); view.exam.review = True
        w, frame = worker(view); w.settings.exam_retry = 0
        progress = ExamProgress()
        with self.assertRaises(NavigationFailed): w._retry_failed_exam(view, frame, progress)
        self.assertEqual(progress.memory.records, {})

    def test_retry_stale_cards_are_not_submission_success_or_repeated_submit(self):
        q = question(); view = page([q], total=1, result=True)
        view.exam.review = True; view.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        w, frame = worker(view); w._click_line = Mock()
        with self.assertRaisesRegex(NavigationFailed, '未确认新的批改'):
            AutomationWorker._submit_exam(w, view, frame, previous_feedback=w._exam_feedback_signature(view))
        w._click_line.assert_called_once()

    def test_changed_visible_subset_is_not_fresh_grading(self):
        q = question('2'); view = page([q], result=True); view.exam.review = True
        view.exam.feedback = [ExamFeedback(q, ['B'], 'wrong')]
        w, frame = worker(view); w._click_line = Mock()
        with self.assertRaisesRegex(NavigationFailed, '未确认新的批改'):
            AutomationWorker._submit_exam(w, view, frame,
                previous_feedback=(('1', ('A',), 'wrong'), ('2', ('B',), 'wrong')))
        w._click_line.assert_called_once()

    def test_submit_returns_failed_modal_before_generic_result(self):
        view = page([], result=True); view.exam.retry_required = True; view.exam.retry_dialog = True
        w, frame = worker(view); w._click_line = Mock()
        _, result = AutomationWorker._submit_exam(w, view, frame, previous_feedback=())
        self.assertTrue(result.exam.retry_required)

    def test_modal_cancel_is_used_before_feedback_scan_and_confirm_is_never_clicked(self):
        modal = page([]); modal.exam.retry_required = True; modal.exam.retry_dialog = True
        modal.exam.retry_cancel = line('取消', 500, 500)
        modal.exam.retry_confirm = line('确定', 700, 500)
        q = question(); review = page([q], total=1); review.exam.review = True
        review.exam.feedback = [ExamFeedback(q, ['A'], 'wrong')]
        w, frame = worker(review); w._click_line = Mock(); w.settings.exam_retry = 0
        progress = ExamProgress()
        with self.assertRaisesRegex(NavigationFailed, '用完'):
            w._retry_failed_exam(modal, frame, progress)
        self.assertEqual(w._click_line.call_args.args[0].text, '取消')
        self.assertEqual(progress.memory.excluded(q), {'A'})


if __name__ == '__main__':
    unittest.main()
