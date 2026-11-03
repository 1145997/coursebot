"""测验底部重启、OCR 漏提交与无效滚动恢复；不操作真实桌面。"""
import unittest
from unittest.mock import Mock

from coursebot.accessibility import AccessibleNode as Node, snapshot_from_tree
from coursebot.automation import AutomationWorker, NavigationFailed
from coursebot.course_state import CourseSnapshot
from coursebot.vision import PageView
from test_exam_recovery import worker, page, question


def native(**kwargs):
    return CourseSnapshot('course:chapter@1', page_kind='quiz',
        quiz_submit_token='1:submit', quiz_submit_bounds=(700,850,830,910),
        quiz_submit_offscreen=False, quiz_submit_enabled=True, **kwargs)


def tree(*buttons, sidebar=None, video=False):
    body = Node(automation_id='mainid', children=[Node(name='题量：2'), *buttons])
    if video:
        body.children.append(Node(name='视频播放器', token='player'))
    return Node(kind='DocumentControl', value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=course&chapterId=chapter',
                children=[body, sidebar or Node()])


def button(token='submit', label='提交', **kwargs):
    return Node(name=label, kind='ButtonControl', role='button', token=token,
                bounds=(700,850,830,910), **kwargs)


class NativeExamTreeTests(unittest.TestCase):
    def test_submit_is_limited_to_current_quiz_body(self):
        s=snapshot_from_tree(tree(button(), sidebar=button('sidebar')))
        self.assertEqual(s.quiz_submit_token,'submit')
        self.assertEqual(s.quiz_submit_bounds,(700,850,830,910))

    def test_plain_text_and_save_button_are_not_submit_controls(self):
        s=snapshot_from_tree(tree(Node(name='提交',token='text'),button('save','暂时保存')))
        self.assertFalse(s.quiz_submit_token)

    def test_multiple_submit_controls_are_not_guessed(self):
        s=snapshot_from_tree(tree(button('first'),button('second')))
        self.assertFalse(s.quiz_submit_token)
        self.assertEqual(s.diagnostics['quiz_submit_candidates'],2)

    def test_video_popup_submit_is_not_a_chapter_exam_submit(self):
        s=snapshot_from_tree(tree(button(),video=True))
        self.assertEqual(s.page_kind,'video')
        self.assertFalse(s.quiz_submit_token)

    def test_disabled_and_offscreen_properties_survive(self):
        s=snapshot_from_tree(tree(button(enabled=False,offscreen=True)))
        self.assertFalse(s.quiz_submit_enabled)
        self.assertTrue(s.quiz_submit_offscreen)


class NativeExamRecoveryTests(unittest.TestCase):
    def setup_worker(self, snapshot=None):
        v=PageView(1400,1000,[])
        w,f=worker(v);w._browser_reader=Mock()
        w._browser_reader.read.return_value=snapshot or native()
        w._course_controller.page_key='course:chapter@1'
        return w,f,v

    def test_bottom_fragment_restores_exam_and_native_submit_without_answer_changes(self):
        w,f,v=self.setup_worker();q=question('2',selected='B');v.exam.questions=[q]
        w._restore_native_exam_context(f,v)
        self.assertTrue(v.exam.detected)
        self.assertEqual((v.exam.submit.cx,v.exam.submit.cy),(765,880))
        self.assertTrue(q.options[1].selected)
        w.llm.solve.assert_not_called()

    def test_restart_at_bottom_uses_exam_handler_instead_of_stopping(self):
        w,f,v=self.setup_worker();w._handle_exam=Mock();w._scan.return_value=v
        self.assertTrue(w._handle_accessible_nonvideo(native()))
        w._handle_exam.assert_called_once_with(v,f)

    def test_unrelated_page_or_incomplete_tree_does_not_promote_exam(self):
        for s in [CourseSnapshot('course:chapter',page_kind='video'),native(complete=False)]:
            w,f,v=self.setup_worker(s)
            w._restore_native_exam_context(f,v)
            self.assertFalse(v.exam.detected);self.assertIsNone(v.exam.submit)

    def test_chapter_change_discards_old_exam_and_button(self):
        w,f,v=self.setup_worker(CourseSnapshot('course:other',page_kind='quiz'))
        with self.assertRaisesRegex(NavigationFailed,'章节已变化'):
            w._restore_native_exam_context(f,v)
        self.assertIsNone(v.exam.submit)

    def test_hidden_or_disabled_button_does_not_create_visible_target(self):
        for prop in ['quiz_submit_offscreen','quiz_submit_enabled']:
            s=native();setattr(s,prop,prop=='quiz_submit_offscreen')
            w,f,v=self.setup_worker(s);w._restore_native_exam_context(f,v)
            self.assertTrue(v.exam.detected);self.assertIsNone(v.exam.submit)

    def test_only_current_fresh_native_submit_is_invoked_once(self):
        v=page([question('1',selected='A')],total=1)
        w,f=worker(v);w._browser_reader=Mock();w._browser_reader.read.return_value=native()
        w._course_controller.page_key='course:chapter@1';w._activate_accessible=Mock(return_value=True)
        w._click_line=Mock()
        with self.assertRaisesRegex(NavigationFailed,'停止重复提交'):
            AutomationWorker._submit_exam(w,v,f)
        w._activate_accessible.assert_called_once_with('1:submit','提交当前章节测验')
        w._click_line.assert_not_called()

    def test_completion_arriving_immediately_before_input_prevents_resubmit(self):
        v=page([question('1')],total=1,result=True);v.exam.review=True
        w,f=worker(v);w._browser_reader=Mock();w._course_controller.page_key='course:chapter@1'
        w._browser_reader.read.side_effect=[native(quiz_completed=False),native(quiz_completed=True)]
        w._activate_accessible=Mock();w._click_line=Mock()
        _,result=AutomationWorker._submit_exam(w,v,f)
        self.assertTrue(result.exam.passed)
        w._activate_accessible.assert_not_called();w._click_line.assert_not_called()

    def test_stable_missing_submit_has_one_rescan_and_bounded_exit(self):
        v=page([question('1',selected='A')],total=1);v.exam.submit=None
        w,f=worker(v)
        with self.assertRaisesRegex(NavigationFailed,'停止空滚'):
            w._handle_exam(v,f)
        self.assertLess(w._scan.call_count,15)
        w._submit_exam.assert_not_called();w.llm.solve.assert_not_called()
        self.assertTrue(v.exam.questions[0].options[0].selected)
