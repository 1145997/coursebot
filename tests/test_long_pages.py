"""长正文、独立目录滚动和页尾完成门槛；均不访问真实桌面或模型。"""
import queue
import threading
import types
import unittest
from unittest.mock import Mock

import numpy as np

from coursebot.accessibility import (AccessibleNode as Node, BrowserAccessibility,
    AccessibilityActionError, cached_bounds, footer_candidates, snapshot_from_tree)
from coursebot.automation import AutomationWorker, NavigationFailed, StopAutomation
from coursebot.capture import Frame
from coursebot.config import Settings
from coursebot.course_state import (CourseDocument, CourseSnapshot, CourseVideo, DocumentPage,
                                    PendingChapter)
from coursebot.ocr import OcrLine
from coursebot.vision import PageView, find_quiz_tab
from coursebot.windows import WindowInfo


def snapshot(key='course:chapter', visible=False, pending=False):
    s=CourseSnapshot(key,videos=[CourseVideo('v1',1,not pending)],page_kind='video')
    if visible:
        s.next_token='next'; s.next_label='下一节'; s.next_bounds=(900,750,1100,810)
        s.next_offscreen=False; s.next_enabled=True
    return s


def page():
    line=OcrLine('下一节',.99,900,750,1040,810)
    previous=OcrLine('上一节',.99,650,750,800,810)
    return PageView(1400,1000,[previous,line],next_button=line)


def worker():
    w=AutomationWorker(Settings(save_debug_frames=False),WindowInfo(1,'test','browser',0,0,1400,1000),
        queue.Queue(),threading.Event())
    w._log=Mock(); w._status=Mock(); w._sleep=Mock(); w._save_debug=Mock()
    w._require_input_foreground=Mock(); w._scroll_screen=Mock(); w._click_line=Mock()
    w._activate_accessible=Mock(return_value=True); w._reset_video_tracking=Mock()
    w._browser_reader=Mock(); w._browser_reader.read.return_value=snapshot()
    w._browser_reader.scroll_body_to_end.return_value=False
    w._grab=Mock(return_value=Frame(np.zeros((1000,1400,3),np.uint8),0,0,0))
    w._scan=Mock(return_value=PageView(1400,1000,[]))
    w.llm=Mock()
    return w


class FooterTreeTests(unittest.TestCase):
    def test_learning_video_and_quiz_aliases_are_detected(self):
        tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=course&chapterId=chapter',
            children=[Node(automation_id='prev_tab',children=[
                Node(name='1 学习视频',automation_id='dct1',token='video',selected=True),
                Node(name='2 学习测验',automation_id='dct2',token='quiz')])])
        s=snapshot_from_tree(tree)
        self.assertEqual((s.video_tab_token,s.quiz_tab_token),('video','quiz'))
        self.assertTrue(s.video_tab_selected)
        self.assertIsNotNone(find_quiz_tab([OcrLine('2 学习测验',.99,100,140,240,170)],1400,1000))

    def test_footer_is_read_beyond_long_body_with_geometry(self):
        footer=Node(name='下一节',kind='HyperlinkControl',token='footer',bounds=(900,18000,1100,18060),offscreen=True,enabled=True)
        tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=course&chapterId=chapter',
            children=[Node(automation_id='mainid',token='body',children=[Node(name='很长的正文') for _ in range(1000)]+[footer])])
        s=snapshot_from_tree(tree)
        self.assertEqual(s.next_token,'footer'); self.assertTrue(s.next_offscreen)
        self.assertEqual(s.next_bounds,footer.bounds); self.assertEqual(s.body_token,'body')

    def test_text_mentions_player_next_and_directory_are_not_footer(self):
        tree=Node(children=[Node(name='下一节',kind='TextControl',token='mention'),
            Node(name='视频播放器',children=[Node(name='下一节',kind='ButtonControl',token='player')]),
            Node(automation_id='cur123',children=[Node(name='下一节',kind='HyperlinkControl',token='sidebar')])])
        self.assertEqual(footer_candidates(tree),[])

    def test_quiz_pagination_is_not_chapter_navigation(self):
        tree=Node(children=[Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/work/doWork',
            children=[Node(name='下一页',kind='ButtonControl',token='question-page')])])
        self.assertEqual(footer_candidates(tree),[])

    def test_ambiguous_footer_is_not_guessed(self):
        tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=course&chapterId=chapter',
            children=[Node(name='下一节',kind='ButtonControl',token='a'),Node(name='下一页',kind='ButtonControl',token='b')])
        s=snapshot_from_tree(tree)
        self.assertFalse(s.next_token)
        self.assertEqual(len(s.diagnostics['footer_candidates']),2)

    def test_cached_rectangle_uses_width_and_height_not_right_bottom(self):
        self.assertEqual(cached_bounds((-1500,100,200,60)),(-1500,100,-1300,160))
        self.assertIsNone(cached_bounds((100,100,0,50)))
        self.assertIsNone(cached_bounds((0,0,float('nan'),50)))

    def test_diagnostic_is_separate_from_question_completeness_and_removes_url_query(self):
        r=BrowserAccessibility(WindowInfo(1,'test','browser',0,0,1400,1000))
        r.last_tree=Node(kind='DocumentControl',value='https://mooc1.chaoxing.com/work/doWork?enc=private',
            children=[Node(name='1【单选题】普通题目',kind='TextControl'),Node(name='A',kind='RadioButtonControl')])
        report=r.diagnostic_tree()
        self.assertEqual(report['choice_controls'],1)
        self.assertEqual(report['question_headers'],1)
        self.assertFalse(report['question_text_complete'])
        self.assertNotIn('private',str(report))

    def test_chapter_numbers_and_long_reading_text_are_not_question_headers(self):
        r=BrowserAccessibility(WindowInfo(1,'test','browser',0,0,1400,1000))
        r.last_tree=Node(children=[Node(name='1.1.2 大学生安全教育的内容与要求'),
            Node(name='1、基本知识'),Node(name='2.3 大学生安全常识')])
        self.assertEqual(r.diagnostic_tree()['question_headers'],0)


class FooterScrollAdapterTests(unittest.TestCase):
    def reader(self):
        r=BrowserAccessibility(WindowInfo(1,'test','browser',0,0,1400,1000)); r._generation=1
        r._auto=types.SimpleNamespace(PatternId=types.SimpleNamespace(ScrollItemPattern=5,ScrollPattern=8))
        return r

    def test_reveal_scrolls_ancestors_without_invoking_or_clicking(self):
        r=self.reader(); root=Mock(); target=Mock(); reveal=Mock()
        root.GetPattern.return_value=None; target.GetPattern.return_value=reveal
        r._controls={'1:root':root,'1:next':target};r._ancestors={'1:next':('1:root',)}
        self.assertTrue(r.reveal('1:next'))
        reveal.ScrollIntoView.assert_called_once()
        target.Click.assert_not_called(); reveal.Invoke.assert_not_called()

    def test_scroll_body_never_uses_directory_sibling(self):
        r=self.reader(); body=Mock(); sidebar=Mock(); scroll=Mock(VerticallyScrollable=True)
        body.GetPattern.return_value=scroll
        r._controls={'1:body':body,'1:sidebar':sidebar};r._ancestors={'1:body':()}
        self.assertTrue(r.scroll_body_to_end('1:body'))
        scroll.SetScrollPercent.assert_called_once_with(-1,100,waitTime=.1)
        sidebar.GetPattern.assert_not_called()

    def test_stale_reveal_target_cannot_scroll(self):
        r=self.reader(); r._controls={'0:next':Mock()}
        with self.assertRaises(AccessibilityActionError): r.reveal('0:next')
        r._controls['0:next'].GetPattern.assert_not_called()

    def test_scroll_to_start_uses_body_container_not_directory(self):
        r=self.reader();body=Mock();scroll=Mock(VerticallyScrollable=True)
        body.GetPattern.return_value=scroll;r._controls={'1:body':body}
        self.assertTrue(r.scroll_body_to_start('1:body'))
        scroll.SetScrollPercent.assert_called_once_with(-1,0,waitTime=.1)

    def test_unsupported_ancestor_reveal_does_not_block_child_and_revokes_tokens(self):
        r=self.reader();root=Mock();target=Mock();bad=Mock();good=Mock()
        bad.ScrollIntoView.side_effect=RuntimeError('unsupported');good.ScrollIntoView.return_value=True
        root.GetPattern.return_value=bad;target.GetPattern.return_value=good
        r._controls={'1:root':root,'1:next':target};r._ancestors={'1:next':('1:root',)}
        self.assertTrue(r.reveal('1:next'))
        good.ScrollIntoView.assert_called_once()
        with self.assertRaises(AccessibilityActionError):r.activate('1:next',Mock())


class FooterSearchTests(unittest.TestCase):
    def test_more_than_ten_screens_are_searched_without_clicking_next(self):
        w=worker(); counter=[0]
        def read():
            counter[0]+=1
            return snapshot(visible=counter[0]>=13)
        w._browser_reader.read.side_effect=read
        w._grab.side_effect=lambda:Frame(np.full((1000,1400,3),counter[0]*10,np.uint8),0,0,0)
        w._seek_footer(snapshot())
        self.assertGreaterEqual(w._scroll_screen.call_count,12)
        w._click_line.assert_not_called(); w._activate_accessible.assert_not_called()

    def test_offscreen_footer_is_revealed_then_reobserved(self):
        w=worker(); first=snapshot(visible=True);first.next_offscreen=True;first.next_bounds=(900,18000,1100,18060)
        w._browser_reader.read.side_effect=[first,snapshot(visible=True)]
        _,_,found=w._seek_footer(first)
        self.assertFalse(found.next_offscreen)
        w._browser_reader.reveal.assert_called_once_with('next')
        w._scroll_screen.assert_not_called()

    def test_unchanged_body_is_unknown_not_last_section(self):
        w=worker()
        with self.assertRaisesRegex(NavigationFailed,'没有当作末节'):
            w._seek_footer(snapshot())
        w._activate_accessible.assert_not_called(); w._click_line.assert_not_called()

    def test_page_change_during_search_aborts_old_navigation(self):
        w=worker();w._browser_reader.read.side_effect=[snapshot(),snapshot('course:other')]
        with self.assertRaisesRegex(NavigationFailed,'章节已变化'):w._seek_footer(snapshot())
        w._activate_accessible.assert_not_called()

    def test_same_chapter_card_suffix_change_during_reveal_is_not_chapter_change(self):
        w=worker()
        origin=snapshot('course:chapter@1',visible=True)
        origin.next_offscreen=True; origin.next_bounds=(900,18000,1100,18060)
        changed=snapshot('course:chapter@0',visible=True)
        w._browser_reader.read.side_effect=[origin,changed]
        _,_,found=w._seek_footer(origin)
        self.assertEqual(found.page_key,'course:chapter@0')
        w._browser_reader.reveal.assert_called_once_with('next')
        w._scroll_screen.assert_not_called()
        w._activate_accessible.assert_not_called()

    def test_ocr_footer_fallback_requires_real_button_evidence(self):
        w=worker();w._scan.return_value=page()
        _,view,_=w._seek_footer(snapshot())
        self.assertEqual(view.next_button.text,'下一节')
        w._activate_accessible.assert_not_called()


class FooterNavigationTests(unittest.TestCase):
    def test_unfinished_video_is_blocked_before_search(self):
        w=worker();w._seek_footer=Mock()
        with self.assertRaisesRegex(NavigationFailed,'未完成'):w._navigate_footer(snapshot(pending=True))
        w._seek_footer.assert_not_called()

    def test_missing_quiz_completion_and_current_orange_task_block_navigation(self):
        for kind in ['quiz','pending']:
            with self.subTest(kind=kind):
                w=worker();s=snapshot()
                if kind=='quiz':s.quiz_tab_token='quiz'
                else:s.pending=[PendingChapter('curchapter','当前节','cur')]
                with self.assertRaises(NavigationFailed):w._navigate_footer(s)
                w._activate_accessible.assert_not_called()

    def test_fresh_inventory_can_block_previously_completed_page(self):
        w=worker();w._seek_footer=Mock(return_value=(w._grab(),page(),snapshot(visible=True)))
        w._browser_reader.read.return_value=snapshot(visible=True,pending=True)
        with self.assertRaisesRegex(NavigationFailed,'未完成'):w._navigate_footer(snapshot())
        w._activate_accessible.assert_not_called()

    def test_disabled_footer_is_never_activated(self):
        w=worker();s=snapshot(visible=True);s.next_enabled=False
        w._seek_footer=Mock(return_value=(w._grab(),page(),s));w._browser_reader.read.return_value=s
        with self.assertRaisesRegex(NavigationFailed,'不可用'):w._navigate_footer(snapshot())
        w._activate_accessible.assert_not_called()

    def test_ambiguous_fresh_targets_are_not_guessed(self):
        w=worker();s=snapshot();s.diagnostics['footer_candidates']=[{'token':'a'},{'token':'b'}]
        w._seek_footer=Mock(return_value=(w._grab(),page(),s));w._browser_reader.read.return_value=s
        with self.assertRaisesRegex(NavigationFailed,'多个不同'):w._navigate_footer(snapshot())
        w._activate_accessible.assert_not_called();w._click_line.assert_not_called()

    def test_ocr_target_is_rechecked_after_inventory_refresh(self):
        w=worker();s=snapshot()
        w._seek_footer=Mock(return_value=(w._grab(),page(),s));w._browser_reader.read.return_value=s
        w._scan.return_value=PageView(1400,1000,[])
        with self.assertRaisesRegex(NavigationFailed,'未复用旧坐标'):w._navigate_footer(snapshot())
        w._click_line.assert_not_called()

    def test_click_is_not_repeated_when_page_identity_does_not_change(self):
        w=worker();s=snapshot(visible=True)
        w._seek_footer=Mock(return_value=(w._grab(),page(),s));w._browser_reader.read.return_value=s
        with self.assertRaisesRegex(NavigationFailed,'停止重复点击'):w._navigate_footer(snapshot())
        w._activate_accessible.assert_called_once(); self.assertEqual(w.sections_finished,0)

    def test_same_chapter_card_advance_after_footer_reinventories_without_counting(self):
        from copy import deepcopy
        w=worker();w._chapter_quiz_done=True;s=snapshot(visible=True)
        w._seek_footer=Mock(return_value=(w._grab(),page(),s))
        next_card=deepcopy(s); next_card.page_key='course:chapter@1'; next_card.page_kind='quiz'
        w._browser_reader.read.side_effect=[s,next_card]
        self.assertTrue(w._navigate_footer(s))
        w._activate_accessible.assert_called_once_with('next','正文页尾下一节')
        self.assertEqual(w.sections_finished,0)
        self.assertTrue(w._chapter_quiz_done)
        w._reset_video_tracking.assert_called_once()
        self.assertTrue(any('同章下一卡片' in str(call.args[0]) for call in w._log.call_args_list))

    def test_confirmed_new_page_increments_count_once(self):
        w=worker();s=snapshot(visible=True)
        w._seek_footer=Mock(return_value=(w._grab(),page(),s));w._browser_reader.read.side_effect=[s,snapshot('course:new')]
        self.assertTrue(w._navigate_footer(snapshot()))
        w._activate_accessible.assert_called_once();self.assertEqual(w.sections_finished,1)

    def test_post_click_card_suffix_change_is_not_counted_as_new_section(self):
        w=worker();w.settings.validation_section_limit=0
        origin=snapshot('course:chapter@1',visible=True)
        fresh=snapshot('course:chapter@0',visible=True)
        w._seek_footer=Mock(return_value=(w._grab(),page(),fresh))
        w._browser_reader.read.side_effect=[fresh,snapshot('course:chapter@1',visible=True),
                                            snapshot('course:next@1',visible=True)]
        self.assertTrue(w._navigate_footer(origin))
        w._activate_accessible.assert_called_once_with('next','正文页尾下一节')
        self.assertEqual(w.sections_finished,1)

    def test_same_chapter_card_change_keeps_verified_documents_and_uses_fresh_footer(self):
        w=worker();w.settings.validation_section_limit=0
        origin=snapshot('course:chapter@1',visible=True);origin.videos=[];origin.page_kind='document'
        origin.documents=[CourseDocument('course:chapter@1:document:1:/screen/book',1,'inner',
            (100,100,900,700),False,(DocumentPage(1,(100,-1100,900,-200)),),True)]
        fresh=snapshot('course:chapter@0',visible=True);fresh.videos=[];fresh.page_kind='document'
        fresh.next_token='fresh-footer'
        fresh.documents=[CourseDocument('course:chapter@0:document:1:/screen/book',1,'inner',
            (100,100,900,700),False,(DocumentPage(1,(100,-1100,900,-200)),),None)]
        w._seek_footer=Mock(return_value=(w._grab(),page(),fresh))
        w._browser_reader.read.side_effect=[fresh,snapshot('course:next@0')]
        self.assertTrue(w._navigate_footer(origin))
        w._activate_accessible.assert_called_once_with('fresh-footer','正文页尾下一节')
        self.assertEqual(w.sections_finished,1)

    def test_same_chapter_card_change_can_reuse_verified_content_omitted_after_reveal(self):
        w=worker();w.settings.validation_section_limit=0
        origin=snapshot('course:chapter@1',visible=True);origin.videos=[];origin.page_kind='document'
        origin.documents=[CourseDocument('course:chapter@1:document:1:/screen/book',1,'inner',
            (100,100,900,700),False,(DocumentPage(1,(100,-1100,900,-200)),),True)]
        fresh=CourseSnapshot('course:chapter@0',page_kind='unknown',next_token='fresh-footer',
            next_label='下一节',next_bounds=(900,750,1100,810),next_offscreen=False,
            next_enabled=True,diagnostics=dict(footer_candidates=[dict(label='下一节',
                token='fresh-footer',bounds=[900,750,1100,810],offscreen=False,enabled=True)]))
        w._seek_footer=Mock(return_value=(w._grab(),page(),fresh))
        w._browser_reader.read.side_effect=[fresh,snapshot('course:next@0')]
        self.assertTrue(w._navigate_footer(origin))
        w._activate_accessible.assert_called_once_with('fresh-footer','正文页尾下一节')
        self.assertEqual(w.sections_finished,1)

    def test_same_chapter_changed_or_incomplete_fresh_content_is_not_reused(self):
        w=worker();w.settings.validation_section_limit=0
        origin=snapshot('course:chapter@1',visible=True);origin.videos=[];origin.page_kind='document'
        origin.documents=[CourseDocument('course:chapter@1:document:1:/screen/book',1,'inner',
            (100,100,900,700),False,(DocumentPage(1,(100,-1100,900,-200)),),True)]
        fresh=snapshot('course:chapter@0',visible=True);fresh.videos=[];fresh.page_kind='document'
        fresh.documents=[CourseDocument('course:chapter@0:document:1:/screen/other',1,'inner',
            (100,100,900,700),False,(DocumentPage(1,(100,-1100,900,-200)),),None)]
        w._seek_footer=Mock(return_value=(w._grab(),page(),fresh))
        w._browser_reader.read.return_value=fresh
        with self.assertRaisesRegex(NavigationFailed,'未完成或状态未知的文档'):
            w._navigate_footer(origin)
        w._activate_accessible.assert_not_called();self.assertEqual(w.sections_finished,0)

    def test_same_chapter_popup_after_card_change_still_blocks_navigation(self):
        w=worker();w.settings.validation_section_limit=0
        origin=snapshot('course:chapter@1',visible=True);origin.videos=[];origin.page_kind='document'
        origin.documents=[CourseDocument('course:chapter@1:document:1:/screen/book',1,'inner',
            (100,100,900,700),False,(DocumentPage(1,(100,-1100,900,-200)),),True)]
        fresh=CourseSnapshot('course:chapter@0',page_kind='unknown',popup_quiz=True,
            next_token='fresh-footer',next_enabled=True)
        w._seek_footer=Mock(return_value=(w._grab(),page(),fresh))
        w._browser_reader.read.return_value=fresh
        with self.assertRaisesRegex(NavigationFailed,'弹题尚未完成'):
            w._navigate_footer(origin)
        w._activate_accessible.assert_not_called()

    def test_auto_next_off_and_dry_run_do_not_search_or_activate(self):
        for setting in ['auto_next','dry_run']:
            with self.subTest(setting=setting):
                w=worker();setattr(w.settings,setting,setting=='dry_run');w._seek_footer=Mock()
                with self.assertRaises(StopAutomation):w._navigate_footer(snapshot())
                w._seek_footer.assert_not_called();w._activate_accessible.assert_not_called()

    def test_no_orange_tasks_uses_footer_instead_of_declaring_finished(self):
        w=worker();w._navigate_footer=Mock(return_value=True)
        self.assertTrue(w._open_accessible_pending(snapshot()))
        w._navigate_footer.assert_called_once()

    def test_known_footer_precedes_distant_orange_tasks(self):
        w=worker();s=snapshot(visible=True)
        s.pending=[PendingChapter('curdistant','2.1.1 远处待办','distant')]
        w._navigate_footer=Mock(return_value=True)
        self.assertTrue(w._open_accessible_pending(s))
        w._navigate_footer.assert_called_once_with(s)
        w._activate_accessible.assert_not_called()

    def test_known_footer_still_checks_current_quiz_first(self):
        w=worker();s=snapshot(visible=True);s.quiz_tab_token='quiz'
        s.pending=[PendingChapter('curdistant','远处待办','distant')]
        w._navigate_footer=Mock()
        self.assertTrue(w._open_accessible_pending(s))
        w._activate_accessible.assert_called_once_with('quiz','核验本节测验后顺序切节')
        w._navigate_footer.assert_not_called()

    def test_current_pending_is_not_bypassed_by_sequential_footer(self):
        w=worker();s=snapshot(visible=True)
        s.pending=[PendingChapter('curchapter','当前节','current')]
        w._navigate_footer=Mock()
        self.assertTrue(w._open_accessible_pending(s))
        w._navigate_footer.assert_not_called();w._activate_accessible.assert_not_called()

    def test_disabled_experiment_keeps_orange_queue(self):
        w=worker();w.settings.experimental_navigation=False;s=snapshot(visible=True)
        s.pending=[PendingChapter('curdistant','远处待办','distant')]
        w._navigate_footer=Mock()
        w._browser_reader.read.return_value=snapshot('course:distant')
        self.assertTrue(w._open_accessible_pending(s))
        w._activate_accessible.assert_called_once_with('distant','curdistant')
        w._navigate_footer.assert_not_called()

    def test_inspection_preserves_unfinished_tasks_and_never_solves_or_navigates(self):
        w=worker();w.capture=Mock();s=snapshot(pending=True);s.body_token='body';w._browser_reader.read.return_value=s
        w._seek_footer=Mock(return_value=(w._grab(),page(),snapshot(visible=True,pending=True)))
        w._inspect_footer()
        w.llm.solve.assert_not_called();w._activate_accessible.assert_not_called();w._click_line.assert_not_called()
        self.assertIn('未作答或切换',w._stop_reason)

    def test_dry_run_inspection_does_not_scroll(self):
        w=worker();w.capture=Mock();w.settings.dry_run=True;w._seek_footer=Mock()
        w._inspect_footer()
        w._seek_footer.assert_not_called();w._browser_reader.reveal.assert_not_called()
        w._browser_reader.scroll_body_to_start.assert_not_called()
