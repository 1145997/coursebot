"""纯图导览页的正文边界、任务门槛和五个真实任务完成计数。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from coursebot.accessibility import AccessibleNode as Node, snapshot_from_tree
from coursebot.automation import StopAutomation
from coursebot.course_state import CourseSnapshot, CourseVideo, PendingChapter, CourseController, Action
from coursebot.vision import PageView
from test_exam_recovery import worker


def intro_tree(image=True, offscreen=False, sidebar=False, footer=True, disabled=False, extras=()):
    img=Node(name='1.3.png',role='img',bounds=(530,442,1490,1058),offscreen=offscreen)
    card=Node(automation_id='pageDiv',bounds=(263,378,1757,1178),
              children=([img] if image and not sidebar else [])+list(extras))
    children=[Node(name='治安安全',bounds=(113,279,1907,333)),card]
    if footer:children.append(Node(name='下一节',role='button',kind='ButtonControl',token='next',
        automation_id='prevNextFocusNext',bounds=(1484,1252,1607,1307),enabled=not disabled))
    if sidebar:children.append(Node(automation_id='selector',children=[img]))
    return Node(name='学生学习页面',kind='DocumentControl',
        value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=p',
        children=[Node(automation_id='mainid',children=children)])


def task_snapshot(number,done,**changes):
    values=dict(page_key=f'c:p{number}@0',page_kind='video',
        videos=[CourseVideo(f'v{number}',1,done,current=100 if done else 0,duration=100)],
        next_token='next',next_enabled=True)
    values.update(changes)
    return CourseSnapshot(**values)


class ImageIntroTests(unittest.TestCase):
    def test_rendered_body_image_with_confirmed_footer_is_intro(self):
        snapshot=snapshot_from_tree(intro_tree())
        self.assertEqual(snapshot.page_kind,'intro')
        self.assertEqual(snapshot.diagnostics['static_content']['images'],1)
        self.assertEqual(snapshot.diagnostics['page_title'],'治安安全')
        self.assertEqual(snapshot.navigation_block(),'')
        self.assertEqual(CourseController().decide(snapshot,0).action,Action.LEGACY_PAGE)

    def test_missing_image_or_footer_or_disabled_or_hidden_image_cannot_unlock_unknown_page(self):
        for args in [dict(image=False),dict(footer=False),dict(disabled=True),dict(offscreen=True),dict(sidebar=True)]:
            with self.subTest(args=args):
                snapshot=snapshot_from_tree(intro_tree(**args))
                self.assertEqual(snapshot.page_kind,'unknown')
                self.assertTrue(snapshot.navigation_block())

    def test_incomplete_tree_remains_blocked(self):
        snapshot=snapshot_from_tree(intro_tree(),complete=False,problem='truncated')
        self.assertNotEqual(snapshot.page_kind,'intro')
        self.assertEqual(snapshot.navigation_block(),'truncated')

    def test_task_markers_and_real_quiz_tab_or_controls_prevent_image_intro_classification(self):
        for extra in [Node(name='任务点未完成'),Node(name='章节测验',role='option',token='quiz'),
                      Node(role='radio',automation_id='question123')]:
            with self.subTest(extra=extra):
                self.assertNotEqual(snapshot_from_tree(intro_tree(extras=[extra])).page_kind,'intro')

    def test_current_directory_pending_tasks_still_block_navigation(self):
        tree=intro_tree();tree.children[0].children.append(Node(automation_id='curp',children=[Node(name='1'),Node(name='本节')]))
        snapshot=snapshot_from_tree(tree)
        self.assertEqual(snapshot.page_kind,'intro')
        self.assertIn('目录仍有待办',snapshot.navigation_block())

    def test_worker_routes_confirmed_image_intro_to_footer_not_video_click(self):
        snapshot=snapshot_from_tree(intro_tree());view=PageView(1400,1000,[])
        w,frame=worker(view);w._browser_reader=Mock();w._browser_reader.read.return_value=snapshot
        w._navigate_footer=Mock(return_value=True);w._click_line=Mock()
        self.assertTrue(w._handle_accessible_nonvideo(snapshot))
        w._navigate_footer.assert_called_once_with(snapshot);w._click_line.assert_not_called()


class ContinuousValidationTests(unittest.TestCase):
    def setup_worker(self):
        w,_=worker(PageView(1400,1000,[]));w.settings.validation_section_limit=5
        return w

    def test_intro_and_previously_completed_tasks_do_not_fill_trial_count(self):
        w=self.setup_worker()
        intro=snapshot_from_tree(intro_tree());old=task_snapshot(1,True)
        for snapshot in [intro,old]:
            w._observe_validation_section(snapshot);w._record_validation_completion(snapshot)
        self.assertEqual(w._validation_completed,[])

    def test_fifth_newly_completed_task_stops_before_sixth_navigation(self):
        w=self.setup_worker();w._seek_footer=Mock();w._activate_accessible=Mock()
        for number in range(1,6):
            w._observe_validation_section(task_snapshot(number,False))
            done=task_snapshot(number,True)
            if number<5:w._record_validation_completion(done)
            else:
                with self.assertRaises(StopAutomation):w._navigate_footer(done)
        self.assertEqual(len(w._validation_completed),5)
        self.assertIn('未进入下一节',w._stop_reason)
        w._seek_footer.assert_not_called();w._activate_accessible.assert_not_called()

    def test_ordinary_video_on_precompleted_chapter_cannot_fill_task_count(self):
        w=self.setup_worker()
        snapshot=CourseSnapshot('c:p1@0',page_kind='video',videos=[
            CourseVideo('required',1,True,task_required=True),
            CourseVideo('ordinary',2,None,task_required=False)])
        w._observe_validation_section(snapshot)
        snapshot.videos[1]=CourseVideo('ordinary',2,None,task_required=False,playback_finished=True)
        w._record_validation_completion(snapshot)
        self.assertEqual(w._validation_completed,[])

    def test_pending_chapter_with_unmarked_video_can_still_enter_trial(self):
        w=self.setup_worker()
        snapshot=CourseSnapshot('c:p1@0',page_kind='video',videos=[
            CourseVideo('ordinary',1,None,task_required=False)],
            pending=[PendingChapter('curp1','本节','row')])
        w._observe_validation_section(snapshot)
        self.assertIn('c:p1',w._validation_started)

    def test_quiz_or_pending_directory_still_blocks_counting_finished_video(self):
        for changes in [dict(quiz_tab_token='quiz',quiz_completed=False),
                        dict(pending=[PendingChapter('curp1','本节','row')])]:
            w=self.setup_worker();w._observe_validation_section(task_snapshot(1,False))
            w._record_validation_completion(task_snapshot(1,True,**changes))
            self.assertEqual(w._validation_completed,[])

    def test_missing_task_after_switch_to_static_card_is_not_completion_evidence(self):
        w=self.setup_worker();w._observe_validation_section(task_snapshot(1,False))
        w._record_validation_completion(CourseSnapshot('c:p1@1',page_kind='intro'))
        self.assertEqual(w._validation_completed,[])

    def test_duplicate_cards_cannot_count_same_chapter_twice(self):
        w=self.setup_worker();w._observe_validation_section(task_snapshot(1,False))
        w._record_validation_completion(task_snapshot(1,True))
        w._chapter_quiz_done=True
        w._record_validation_completion(CourseSnapshot('c:p1@1',page_kind='quiz',quiz_completed=True))
        self.assertEqual(len(w._validation_completed),1)

    def test_progress_file_records_actual_task_evidence(self):
        w=self.setup_worker();w.settings.save_debug_frames=True
        with tempfile.TemporaryDirectory() as directory,patch('coursebot.automation.LOG_DIR',Path(directory)):
            w._observe_validation_section(task_snapshot(1,False))
            w._record_validation_completion(task_snapshot(1,True))
            proof=json.loads((Path(directory)/'continuous_validation.json').read_text(encoding='utf-8'))
        self.assertEqual(proof['target'],5)
        self.assertEqual(proof['completed'][0]['page_key'],'c:p1')
        self.assertTrue(proof['completed'][0]['videos'][0]['task_completed'])


if __name__=='__main__':unittest.main()
