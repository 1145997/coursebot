"""提交前失败、迟到确认框、有效批改隔离与长时间恢复。"""
import unittest
from unittest.mock import Mock

from coursebot.automation import (AutomationWorker, ExamProgress, ExamRecoveryWait,
                                 ExamRoundRestart, NavigationFailed, ForegroundRecheck)
from coursebot.course_state import CourseSnapshot
from coursebot.vision import ExamFeedback
from test_exam_recovery import page, question, line, worker


def snapshot(**changes):
    fields=dict(page_key='course:chapter@1',page_kind='quiz',quiz_submit_token='submit',
                quiz_submit_enabled=True,quiz_submit_bounds=(700,850,830,910))
    fields.update(changes)
    return CourseSnapshot(**fields)


class TransactionRecoveryTests(unittest.TestCase):
    def test_preflight_rejection_does_not_mark_an_unissued_submission_pending(self):
        view=page([question('1','A')],total=1);w,frame=worker(view)
        w._browser_reader=Mock();w._browser_reader.read.return_value=snapshot(complete=False)
        w._course_controller.page_key='course:chapter@1';w._activate_accessible=Mock()
        progress=ExamProgress()
        with self.assertRaisesRegex(NavigationFailed,'提交前'):
            AutomationWorker._submit_exam(w,view,frame,progress=progress)
        self.assertFalse(progress.submission_pending);w._activate_accessible.assert_not_called()

    def test_native_pre_dispatch_failure_can_retry_but_uncertain_dispatch_stays_pending(self):
        for attempted in (False,True):
            with self.subTest(attempted=attempted):
                view=page([question('1','A')],total=1);w,frame=worker(view)
                w._browser_reader=Mock();w._browser_reader.read.return_value=snapshot()
                w._course_controller.page_key='course:chapter@1';progress=ExamProgress()
                def fail(*args):
                    w._last_accessible_action_attempted=attempted
                    return False
                w._activate_accessible=Mock(side_effect=fail)
                with self.assertRaisesRegex(NavigationFailed,'未确认操作'):
                    AutomationWorker._submit_exam(w,view,frame,progress=progress)
                self.assertEqual(progress.submission_pending,attempted)
                w._activate_accessible.assert_called_once()

    def test_foreground_change_before_mouse_input_does_not_lock_submission(self):
        view=page([question('1','A')],total=1);w,frame=worker(view);progress=ExamProgress()
        def before_input(*args):
            w._last_click_attempted=False
            raise ForegroundRecheck()
        w._click_line=Mock(side_effect=before_input)
        with self.assertRaises(ForegroundRecheck):
            AutomationWorker._submit_exam(w,view,frame,progress=progress)
        self.assertFalse(progress.submission_pending)

    def dialog(self):
        view=page([]);view.exam.confirm=True;view.exam.confirm_submit=line('提交',750,600)
        view.exam.cancel=line('取消',550,600)
        w,frame=worker(view);w.settings.exam_enumerate_wrong=True;w._click_line=Mock()
        w._select_exam_options=Mock()
        progress=ExamProgress(initialized=True,submission_pending=True)
        return view,w,frame,progress

    def test_late_confirmation_can_finish_without_second_initial_submit(self):
        view,w,frame,progress=self.dialog();done=page([],result=True)
        w._scan.return_value=done
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        self.assertTrue(progress.confirmation_sent);self.assertFalse(progress.submission_pending)
        w._click_line.assert_called_once();w._submit_exam.assert_not_called()

    def test_same_late_confirmation_is_not_confirmed_twice(self):
        view,w,frame,progress=self.dialog();w._scan.return_value=view
        for _ in range(2):
            with self.assertRaises(ExamRecoveryWait):w._handle_exam(view,frame,_progress=progress)
        self.assertTrue(progress.confirmation_sent);self.assertTrue(progress.submission_pending)
        w._click_line.assert_called_once();w._submit_exam.assert_not_called()

    def test_late_incomplete_confirmation_cancels_then_rescans_preserving_choice(self):
        view,w,frame,progress=self.dialog()
        view.lines=[line('您还有未做完的单选题，确认提交吗？',400,450)]
        answered=page([question('1','A')],total=1);w._scan.return_value=answered
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        self.assertEqual(w._click_line.call_args.args[1],'取消提交-还有未做题')
        w._select_exam_options.assert_not_called();w.llm.solve.assert_not_called()
        w._submit_exam.assert_called_once()

    def test_clipped_feedback_cannot_overwrite_complete_review_evidence(self):
        q=question('1','A');good=page([q],total=1);good.exam.review=True
        good.exam.feedback=[ExamFeedback(q,['A'],'correct')]
        clipped=question('1','B');clipped.complete=False
        partial=page([clipped],total=1);partial.exam.review=True
        partial.exam.feedback=[ExamFeedback(clipped,['B'],'wrong')]
        w,frame=worker(good);w._scan.side_effect=[good,partial,partial]
        progress=ExamProgress()
        w._collect_exam_review(progress)
        self.assertEqual(progress.review_feedback,{'1':(('A',),'correct')})
        self.assertEqual(progress.review_items['1'].verdict,'correct')
        self.assertEqual(progress.memory.confirmed(q),['A'])

    def test_many_round_restarts_keep_constant_call_depth(self):
        view=page([]);w,frame=worker(view);progress=ExamProgress();depths=[];rounds=[0]
        def depth():
            import sys
            current=sys._getframe();n=0
            while current is not None:n+=1;current=current.f_back
            return n
        def next_round(*args):
            if rounds[0] in (0,1199):depths.append(depth())
            rounds[0]+=1
            if rounds[0]<1200:raise ExamRoundRestart(view,frame,progress)
            return True
        w._handle_exam_round=Mock(side_effect=next_round)
        self.assertTrue(w._handle_exam(view,frame,_progress=progress))
        self.assertEqual(rounds[0],1200);self.assertEqual(depths[0],depths[1])

    def test_invalid_multiple_submitted_letters_are_not_complete_single_choice_grading(self):
        q=question('1','A');view=page([q],total=1);view.exam.review=True
        view.exam.feedback=[ExamFeedback(q,['A','B'],'wrong')]
        w,frame=worker(view);progress=ExamProgress()
        with self.assertRaisesRegex(NavigationFailed,'批改仍未读齐'):
            w._collect_exam_review(progress)
        self.assertEqual(progress.review_feedback,{})

    def test_changed_complete_grading_in_one_scan_is_not_mixed_into_a_retry_plan(self):
        q=question('1','A');first=page([q],total=1);first.exam.review=True
        first.exam.feedback=[ExamFeedback(q,['A'],'wrong')]
        second=page([q],total=1);second.exam.review=True
        second.exam.feedback=[ExamFeedback(q,['B'],'wrong')]
        w,frame=worker(first);w._scan.side_effect=[first,second]
        progress=ExamProgress()
        with self.assertRaisesRegex(NavigationFailed,'同次盘点的批改发生变化'):
            w._collect_exam_review(progress)
        self.assertEqual(progress.memory.excluded(q),set())
        self.assertEqual(progress.review_feedback,{})


if __name__=='__main__':unittest.main()
