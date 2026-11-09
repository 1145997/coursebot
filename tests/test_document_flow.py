"""内嵌阅读器到末页后核验真实任务状态，外层滚动和旧完成不计数。"""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from coursebot.accessibility import AccessibilityActionError
from coursebot.automation import AutomationWorker, DocumentProgress, ExamProgress, NavigationFailed, StopAutomation
from coursebot.course_state import CourseDocument, CourseSnapshot, CourseVideo, DocumentPage, PendingChapter
from coursebot.vision import PageView
from test_exam_recovery import worker


def document(*, done=None, end=False, offset=0, key='c:p:document:file', problem=''):
    start = -1100 if end else 100
    pages = tuple(DocumentPage(i+1, (100, start+i*900+offset, 900, start+(i+1)*900+offset))
                  for i in range(2))
    return CourseDocument(key, 1, 'inner-reader', (100, 100+offset, 900, 700+offset),
                          False, pages, done, problem)


def snapshot(doc=None, *, pending=True, page='c:p@0', **kw):
    return CourseSnapshot(page, page_kind='document', documents=[doc or document()],
        pending=[PendingChapter('cur'+page.split(':')[-1].split('@')[0], '当前节', 'row')] if pending else [],
        next_token='footer', next_enabled=True, **kw)


class DocumentFlowTests(unittest.TestCase):
    def setUp(self):
        self.w, self.frame = worker(PageView(1400, 1000, []))
        self.w.settings.validation_section_limit = 5
        self.w._browser_reader = Mock()
        self.w._browser_reader.scroll_document_to_end.return_value = True
        self.w._require_input_foreground = Mock()
        self.w._scroll_screen = Mock()
        self.w._open_accessible_pending = Mock(return_value=True)

    def handle(self, snap, now=0):
        with patch('coursebot.automation.time.monotonic', return_value=now):
            return self.w._handle_accessible_document(snap)

    def test_native_action_targets_only_the_inner_document(self):
        self.handle(snapshot())
        self.w._browser_reader.scroll_document_to_end.assert_called_once_with('inner-reader')
        self.w._browser_reader.scroll_body_to_end.assert_not_called()
        self.w._scroll_screen.assert_not_called(); self.w._open_accessible_pending.assert_not_called()

    def test_no_native_pattern_uses_wheel_inside_fresh_viewport(self):
        self.w._browser_reader.scroll_document_to_end.return_value = False
        self.handle(snapshot())
        self.w._scroll_screen.assert_called_once_with(500, 400, -120)
        self.w._open_accessible_pending.assert_not_called()

    def test_uncertain_native_dispatch_rechecks_before_any_fallback_or_repeat(self):
        self.w._browser_reader.scroll_document_to_end.side_effect = AccessibilityActionError('unknown')
        self.handle(snapshot())
        self.handle(snapshot(document(end=True), pending=False), now=1)
        self.assertEqual(self.w._browser_reader.scroll_document_to_end.call_count, 1)
        self.w._scroll_screen.assert_not_called()
        self.w._open_accessible_pending.assert_called_once()

    def test_end_of_document_does_not_override_current_pending(self):
        snap = snapshot(document(end=True))
        self.handle(snap)
        with self.assertRaisesRegex(NavigationFailed, '未确认任务完成'):
            self.handle(snap, now=31)
        self.w._open_accessible_pending.assert_not_called()
        self.w._scroll_screen.assert_not_called()

    def test_explicit_incomplete_marker_does_not_get_replaced_by_end_position(self):
        snap = snapshot(document(done=False, end=True), pending=False)
        self.handle(snap)
        self.assertFalse(self.w._verified_document_snapshot(snap).documents[0].completed)
        with self.assertRaises(NavigationFailed): self.handle(snap, now=31)
        self.w._open_accessible_pending.assert_not_called()

    def test_real_native_completion_skips_repeated_reading(self):
        snap = snapshot(document(done=True), pending=False)
        self.w._observe_validation_section(snap); self.handle(snap)
        self.assertEqual(self.w._validation_started, set())
        self.w._browser_reader.scroll_document_to_end.assert_not_called()
        self.w._scroll_screen.assert_not_called()
        self.w._open_accessible_pending.assert_called_once()

    def test_current_run_pending_then_real_completion_is_one_actual_task(self):
        start = snapshot(document(done=False)); self.w._observe_validation_section(start); self.handle(start)
        done = snapshot(document(done=True), pending=False); self.handle(done)
        verified = self.w._open_accessible_pending.call_args.args[0]
        self.w._record_validation_completion(verified)
        self.w._record_validation_completion(verified)
        self.assertEqual(len(self.w._validation_completed), 1)
        self.assertEqual(self.w._validation_completed[0]['documents'], [{'order': 1, 'task_completed': True}])

    def test_previously_completed_document_with_stale_directory_pending_is_not_new_task(self):
        stale = snapshot(document(done=True), pending=True)
        self.w._observe_validation_section(stale); self.handle(stale)
        cleared = snapshot(document(done=True), pending=False)
        self.w._observe_validation_section(cleared); self.handle(cleared, now=1)
        self.w._record_validation_completion(self.w._open_accessible_pending.call_args.args[0])
        self.assertEqual(self.w._validation_started, set())
        self.assertEqual(self.w._validation_completed, [])

    def test_ordinary_document_without_pending_cannot_fill_the_trial(self):
        snap = snapshot(document(end=True), pending=False)
        self.w._observe_validation_section(snap); self.handle(snap)
        verified = self.w._open_accessible_pending.call_args.args[0]
        self.w._record_validation_completion(verified)
        self.assertEqual(self.w._validation_completed, [])

    def test_incomplete_document_structure_waits_briefly_then_stops_without_input(self):
        snap = snapshot(replace(document(), viewport_bounds=None, problem='视口缺失'))
        self.handle(snap)
        with self.assertRaisesRegex(NavigationFailed, '视口缺失'): self.handle(snap, now=21)
        self.w._browser_reader.scroll_document_to_end.assert_not_called()

    def test_unchanged_inner_position_stops_after_two_actual_attempts(self):
        snap = snapshot(); self.handle(snap); self.handle(snap, now=1)
        with self.assertRaisesRegex(NavigationFailed, '滚动没有推进'): self.handle(snap, now=2)
        self.assertEqual(self.w._browser_reader.scroll_document_to_end.call_count, 2)
        self.w._open_accessible_pending.assert_not_called()

    def test_outer_page_movement_is_not_inner_reading_progress(self):
        self.handle(snapshot(document(offset=0)))
        self.handle(snapshot(document(offset=30)), now=1)
        with self.assertRaisesRegex(NavigationFailed, '滚动没有推进'):
            self.handle(snapshot(document(offset=60)), now=2)
        self.assertEqual(self.w._browser_reader.scroll_document_to_end.call_count, 2)

    def test_different_document_cannot_reuse_old_end_proof(self):
        old = document(); self.w._document_progress[old.key] = DocumentProgress(0, end_reached=True)
        fresh = snapshot(document(key='c:new:document:another'), pending=False, page='c:new@0')
        self.assertIsNone(self.w._verified_document_snapshot(fresh).documents[0].completed)

    def test_hidden_viewport_is_revealed_but_not_clicked_or_scrolled_outside(self):
        snap = snapshot(replace(document(offset=2000), viewport_offscreen=True))
        self.handle(snap); self.handle(snap, now=1)
        with self.assertRaisesRegex(NavigationFailed, '两次仍未显露'): self.handle(snap, now=2)
        self.assertEqual(self.w._browser_reader.reveal.call_count, 2)
        self.w._browser_reader.scroll_document_to_end.assert_not_called()
        self.w._scroll_screen.assert_not_called()

    def test_pending_exam_transaction_blocks_document_input(self):
        self.w._exam_progress = ExamProgress(scope='c:p', submission_pending=True)
        self.handle(snapshot())
        self.w._browser_reader.scroll_document_to_end.assert_not_called()
        self.w._open_accessible_pending.assert_not_called()

    def test_dry_run_never_scrolls_even_when_already_at_the_end(self):
        self.w.settings.dry_run = True
        with self.assertRaises(StopAutomation): self.handle(snapshot(document(end=True)))
        self.w._browser_reader.scroll_document_to_end.assert_not_called()
        self.w._open_accessible_pending.assert_not_called()

    def test_fifth_actual_document_completion_stops_before_navigation(self):
        self.w._open_accessible_pending = AutomationWorker._open_accessible_pending.__get__(self.w)
        self.w._navigate_footer = Mock()
        for number in range(1, 6):
            key = f'c:p{number}@0'
            self.w._observe_validation_section(snapshot(document(done=False), page=key))
            done = snapshot(document(done=True), page=key, pending=False)
            if number < 5: self.w._record_validation_completion(done)
            else:
                with self.assertRaises(StopAutomation): self.handle(done)
        self.assertEqual(len(self.w._validation_completed), 5)
        self.w._navigate_footer.assert_not_called()

    def test_worker_routes_documents_after_fresh_inventory_without_legacy_video_click(self):
        self.w._ensure_foreground = Mock(return_value=True)
        self.w._probe_accessible_popup = Mock(return_value=False)
        self.w._handle_accessible_document = Mock(return_value=True)
        self.w._handle_accessible_nonvideo = Mock()
        snap = snapshot()
        for now in [0, 4]:
            with patch('coursebot.automation.time.monotonic', return_value=now):
                self.assertTrue(self.w._accessible_video_tick(snap))
        self.w._handle_accessible_document.assert_called_once_with(snap)
        self.w._handle_accessible_nonvideo.assert_not_called()

    def test_unfinished_video_on_same_page_keeps_video_handling_first(self):
        self.w._ensure_foreground = Mock(return_value=True)
        self.w._probe_accessible_popup = Mock(return_value=False)
        self.w._handle_accessible_document = Mock(return_value=True)
        self.w._activate_accessible = Mock(return_value=True)
        snap = snapshot()
        snap.page_kind = 'video'
        snap.videos = [CourseVideo('v', 1, False, 0, 60, True, 'play')]
        for now in [0, 4]:
            with patch('coursebot.automation.time.monotonic', return_value=now):
                self.assertTrue(self.w._accessible_video_tick(snap))
        self.w._handle_accessible_document.assert_not_called()
        self.w._activate_accessible.assert_called_once_with('play', 'v')

    def test_footer_rechecks_preserve_same_document_end_and_real_cleared_pending(self):
        self.w.settings.validation_section_limit = 0
        snap = snapshot(document(end=True), pending=False)
        self.handle(snap)
        self.w._seek_footer = Mock(return_value=(self.frame, PageView(1400, 1000, []), True))
        self.w._activate_accessible = Mock(return_value=True)
        self.w._browser_reader.read.side_effect = [snap, CourseSnapshot('c:next@0', page_kind='intro')]
        self.assertTrue(self.w._navigate_footer(snap))
        self.w._activate_accessible.assert_called_once_with('footer', '正文页尾下一节')

    def test_fresh_problem_cannot_reuse_old_end_proof_to_unlock_footer(self):
        self.w.settings.validation_section_limit = 0
        snap = snapshot(document(end=True), pending=False); self.handle(snap)
        fresh = snapshot(replace(document(end=True), problem='文档加载中'), pending=False)
        self.w._seek_footer = Mock(return_value=(self.frame, PageView(1400, 1000, []), True))
        self.w._browser_reader.read.return_value = fresh
        self.w._activate_accessible = Mock()
        with self.assertRaisesRegex(NavigationFailed, '加载中'): self.w._navigate_footer(snap)
        self.w._activate_accessible.assert_not_called()
        self.assertIsNone(self.w._verified_document_snapshot(fresh).documents[0].completed)

    def test_missing_fresh_pages_cannot_reuse_old_end_proof(self):
        snap = snapshot(document(end=True), pending=False); self.handle(snap)
        fresh = snapshot(replace(document(end=True), pages=()), pending=False)
        self.assertIsNone(self.w._verified_document_snapshot(fresh).documents[0].completed)

    def test_changed_page_geometry_requires_new_end_observation(self):
        doc = document(end=True); self.handle(snapshot(doc, pending=False))
        pages = tuple(replace(page, bounds=(100, page.bounds[1], 800, page.bounds[3])) for page in doc.pages)
        fresh = snapshot(replace(doc, pages=pages), pending=False)
        self.assertIsNone(self.w._verified_document_snapshot(fresh).documents[0].completed)


if __name__ == '__main__': unittest.main()
