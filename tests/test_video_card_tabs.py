"""同一章节多个视频卡片标签的离线回归；不访问真实课程或桌面。"""
from dataclasses import replace
import queue
import threading
import unittest
from unittest.mock import Mock, patch

from coursebot.accessibility import AccessibleNode as Node, snapshot_from_tree
from coursebot.automation import AutomationWorker, NavigationFailed
from coursebot.config import Settings
from coursebot.course_state import CourseSnapshot, CourseVideo, PendingChapter
from coursebot.windows import WindowInfo


def video_tree(*, num='0', selected=True, completed=True, pending='1', tab_count=2):
    tabs = []
    for index in range(1, tab_count + 1):
        tabs.append(Node(
            name=f'{index} 学习视频', automation_id=f'dct{index}', role='listitem',
            token=f'video-tab-{index}', enabled=True,
            selected=(selected and index == selected) if isinstance(selected, int) else False))
    marker = Node(name='任务点已完成' if completed else '任务点未完成', token='task')
    player = Node(
        name='视频播放器', automation_id='video', token='player',
        children=[Node(name='重新播放', kind='ButtonControl', token='replay')])
    main = Node(automation_id='mainid', token='body', children=[
        Node(automation_id='prev_tab', token='bar', children=tabs),
        Node(automation_id='pageDiv', token='card', children=[marker, player]),
    ])
    pending_node = Node(automation_id='cursection', token='cur', children=[
        Node(name='2.2.3 合成章节', token='title'), Node(name=pending, token='badge')])
    return Node(
        kind='DocumentControl', token='root',
        value=f'https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=section&num={num}',
        children=[main, pending_node])


def worker():
    result = AutomationWorker(
        Settings(preview_enabled=False, auto_quiz=False, save_debug_frames=False),
        WindowInfo(1, 'test', 'test', 350, 180, 1400, 900), queue.Queue(), threading.Event())
    result._sleep = Mock()
    result._click_screen = Mock()
    result._ensure_foreground = Mock(return_value=True)
    result._refresh_geometry = Mock(return_value=False)
    result._probe_accessible_popup = Mock(return_value=False)
    result._require_input_foreground = Mock()
    result._reset_video_tracking = Mock()
    result._activate_accessible = Mock(return_value=True)
    result._last_accessible_action_attempted = False
    result._browser_reader = Mock()
    result._log = Mock()
    result._status = Mock()
    result._save_debug = Mock()
    return result


def prime(w, snapshot, at=90):
    w._body_signature = (snapshot.page_key, snapshot.page_kind, len(snapshot.videos),
                         bool(snapshot.video_tab_token), bool(snapshot.quiz_tab_token),
                         bool(snapshot.content_tab_token))
    w._body_seen_at = w._body_changed_at = at


class VideoCardTabInventoryTests(unittest.TestCase):
    def test_two_video_cards_are_exposed_without_claiming_the_hidden_card_is_done(self):
        snapshot = snapshot_from_tree(video_tree())
        self.assertEqual(snapshot.page_key, 'c:section@0')
        self.assertEqual(len(snapshot.videos), 1)
        self.assertTrue(snapshot.videos[0].completed)
        self.assertEqual([row.key for row in snapshot.pending], ['cursection'])
        self.assertEqual(snapshot.video_tab_token, '')
        self.assertEqual([(tab.key, tab.token, tab.ordinal, tab.label) for tab in snapshot.video_tabs],
                         [('dct1', 'video-tab-1', 1, '1 学习视频'),
                          ('dct2', 'video-tab-2', 2, '2 学习视频')])
        self.assertTrue(snapshot.video_tabs[0].selected)
        self.assertFalse(snapshot.video_tabs[1].selected)

    def test_two_video_tabs_without_a_loaded_player_keep_existing_first_tab_entry(self):
        tree = Node(
            kind='DocumentControl',
            value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=section&num=0',
            children=[Node(automation_id='mainid', children=[
                Node(automation_id='prev_tab', children=[
                    Node(name='1 学习视频', automation_id='dct1', role='listitem',
                         token='video-tab-1', selected=True, enabled=True),
                    Node(name='2 学习视频', automation_id='dct2', role='listitem',
                         token='video-tab-2', selected=False, enabled=True),
                ]),
            ])])
        snapshot = snapshot_from_tree(tree)
        self.assertEqual(snapshot.videos, [])
        self.assertEqual(len(snapshot.video_tabs), 2)
        self.assertEqual(snapshot.video_tab_token, 'video-tab-1')
        self.assertTrue(snapshot.video_tab_selected)


class MultiVideoCardNavigationTests(unittest.TestCase):
    def test_completed_first_card_switches_to_unvisited_second_card_instead_of_timing_out(self):
        snapshot = snapshot_from_tree(video_tree(selected=1))
        w = worker()
        prime(w, snapshot)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(snapshot))
        w._activate_accessible.assert_called_once_with('video-tab-2', '当前章节视频标签:dct2')
        self.assertTrue(any('视频标签' in str(call.args[0]) for call in w._log.call_args_list))
        with patch('coursebot.automation.time.monotonic', return_value=131):
            self.assertTrue(w._accessible_video_tick(snapshot))
        self.assertEqual(w._activate_accessible.call_count, 1)

    def test_unreported_selection_uses_card_identity_to_consume_current_and_visit_other(self):
        snapshot = snapshot_from_tree(video_tree(selected=False))
        snapshot = replace(snapshot, video_tabs=[replace(tab, selected=False) for tab in snapshot.video_tabs])
        w = worker()
        prime(w, snapshot)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(snapshot))
        w._activate_accessible.assert_called_once_with('video-tab-2', '当前章节视频标签:dct2')

    def test_second_card_current_explores_first_unvisited_card(self):
        snapshot = snapshot_from_tree(video_tree(num='1', selected=False))
        snapshot = replace(snapshot, video_tabs=[replace(tab, selected=False) for tab in snapshot.video_tabs])
        w = worker()
        prime(w, snapshot)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(snapshot))
        w._activate_accessible.assert_called_once_with('video-tab-1', '当前章节视频标签:dct1')

    def test_after_card_switch_does_not_bounce_back_to_completed_card(self):
        first = snapshot_from_tree(video_tree(selected=False))
        first = replace(first, video_tabs=[replace(tab, selected=False) for tab in first.video_tabs])
        w = worker()
        prime(w, first)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(first))
        w._activate_accessible.assert_called_once_with('video-tab-2', '当前章节视频标签:dct2')
        second = snapshot_from_tree(video_tree(num='1', selected=False))
        second = replace(second, video_tabs=[replace(tab, selected=False) for tab in second.video_tabs])
        prime(w, second, at=100)
        with patch('coursebot.automation.time.monotonic', return_value=110):
            self.assertTrue(w._accessible_video_tick(second))
        self.assertEqual(w._activate_accessible.call_count, 1)
        with patch('coursebot.automation.time.monotonic', return_value=141):
            with self.assertRaisesRegex(NavigationFailed, '本节目录仍有待办'):
                w._accessible_video_tick(second)
        self.assertEqual(w._activate_accessible.call_count, 1)

    def test_pending_navigation_path_also_switches_video_card(self):
        snapshot = snapshot_from_tree(video_tree(selected=1))
        w = worker()
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._open_accessible_pending(snapshot))
        w._activate_accessible.assert_called_once_with('video-tab-2', '当前章节视频标签:dct2')
        self.assertIsNone(w._pending_writeback_at)

    def test_single_video_card_still_waits_for_platform_writeback_and_stops_bounded(self):
        snapshot = CourseSnapshot(
            'c:section@0', [CourseVideo('v1', 1, True)],
            pending=[PendingChapter('cursection', '当前节', 'cur')], page_kind='video')
        w = worker()
        prime(w, snapshot)
        with patch('coursebot.automation.time.monotonic', return_value=100):
            self.assertTrue(w._accessible_video_tick(snapshot))
        with patch('coursebot.automation.time.monotonic', return_value=131):
            with self.assertRaisesRegex(NavigationFailed, '本节目录仍有待办'):
                w._accessible_video_tick(snapshot)
        w._activate_accessible.assert_not_called()


if __name__ == '__main__':
    unittest.main()
