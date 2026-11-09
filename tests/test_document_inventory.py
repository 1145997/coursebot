"""已确认内层 PDF 清单、任务归属和仅目标自身的滚动契约。"""
from dataclasses import FrozenInstanceError
import types
import unittest
from unittest.mock import Mock

from coursebot.accessibility import (AccessibleNode as Node, AccessibilityActionError,
                                    BrowserAccessibility, snapshot_from_tree)
from coursebot.course_state import (Action, CourseController, CourseDocument, CourseSnapshot,
                                   CourseVideo, DocumentPage, PendingChapter)
from coursebot.windows import WindowInfo


def pdf_attachment(asset='book', count=3, status=None):
    pages = [Node(automation_id=f'anchor{i}', role='listitem', bounds=(200, 300+(i-1)*1000, 1200, 1300+(i-1)*1000),
        offscreen=i>1, children=[Node(role='img', name='图像' if i==1 else '',
            bounds=(200, 300+(i-1)*1000, 1200, 1270+(i-1)*1000), offscreen=i>1)]) for i in range(1, count+1)]
    reader = Node(kind='DocumentControl', automation_id='RootWebArea', token=f'1:inner-{asset}',
        value=f'https://reader.example/screen/v2/file_{asset}?login=secret', bounds=(200, 300, 1220, 900),
        offscreen=False, children=[Node(role='list', children=pages)])
    pan = Node(kind='DocumentControl', automation_id='panView', token=f'1:pan-{asset}',
        bounds=(198, 298, 1220, 900), children=[reader])
    container = Node(automation_id='docContainer', children=[pan])
    module = Node(kind='DocumentControl', value='https://mooc1.chaoxing.com/ananas/modules/pdf/index.html?auth=secret',
        children=[container])
    attachment = Node(role='group', children=([Node(name=status)] if status else [])+[module])
    return attachment, module, container, pan, reader, pages


def tree(*attachments):
    return Node(name='学生学习页面', kind='DocumentControl',
        value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=course&chapterId=chapter&enc=private',
        children=[Node(automation_id='mainid', token='1:body', children=[
            Node(name='当前文档', role='heading'),
            Node(automation_id='pageDiv', bounds=(100, 200, 1300, 5000), children=list(attachments)),
            Node(name='下一节', role='button', token='1:footer', enabled=True,
                 bounds=(1000, 950, 1200, 990))])])


class DocumentInventoryTests(unittest.TestCase):
    def test_real_reader_shape_recognizes_all_43_pages_without_intro(self):
        attachment, _module, _container, _pan, reader, _pages = pdf_attachment(count=43)
        snapshot = snapshot_from_tree(tree(attachment))
        self.assertEqual(snapshot.page_kind, 'document')
        self.assertEqual(len(snapshot.documents), 1)
        doc = snapshot.documents[0]
        self.assertEqual([page.number for page in doc.pages], list(range(1, 44)))
        self.assertTrue(all(page.has_image for page in doc.pages))
        self.assertEqual(doc.viewport_token, reader.token)
        self.assertEqual(doc.viewport_bounds, reader.bounds)
        self.assertIsNone(doc.completed)
        self.assertEqual(doc.problem, '')
        self.assertNotIn('rendered-image-intro', str(snapshot.diagnostics))
        self.assertNotIn('secret', doc.key)
        self.assertNotIn('?', doc.key)

    def test_known_pdf_with_missing_structure_stays_document_and_blocked(self):
        for missing in ['container', 'pan', 'reader']:
            with self.subTest(missing=missing):
                attachment, module, container, pan, _reader, _pages = pdf_attachment(status='任务点未完成')
                {'container': module, 'pan': container, 'reader': pan}[missing].children.clear()
                snapshot = snapshot_from_tree(tree(attachment))
                self.assertEqual(snapshot.page_kind, 'document')
                self.assertTrue(snapshot.documents[0].problem)
                self.assertIs(snapshot.documents[0].completed, False)
                self.assertTrue(snapshot.navigation_block())

    def test_invalid_duplicate_or_noncontinuous_pages_are_not_complete(self):
        for change in ['gap', 'duplicate', 'zero', 'bad_bounds', 'nan', 'missing_image']:
            with self.subTest(change=change):
                attachment, _module, _container, _pan, _reader, pages = pdf_attachment(status='任务点未完成')
                if change == 'gap': pages[1].automation_id = 'anchor5'
                elif change == 'duplicate': pages[1].automation_id = 'anchor1'
                elif change == 'zero': pages[0].automation_id = 'anchor0'
                elif change == 'bad_bounds': pages[0].bounds = (200, 300, 200, 900)
                elif change == 'nan': pages[0].bounds = (200, float('nan'), 1200, 900)
                else: pages[0].children.clear()
                doc = snapshot_from_tree(tree(attachment)).documents[0]
                self.assertEqual(bool(doc.problem), change != 'missing_image')
                self.assertIsNot(doc.completed, True)
                if change == 'missing_image': self.assertFalse(doc.pages[0].has_image)

    def test_offscreen_and_negative_page_coordinates_are_valid_not_completion(self):
        attachment, _module, _container, _pan, _reader, pages = pdf_attachment()
        pages[0].bounds = (200, -700, 1200, 300)
        pages[-1].offscreen = False
        doc = snapshot_from_tree(tree(attachment)).documents[0]
        self.assertEqual(doc.problem, '')
        self.assertIsNone(doc.completed)

    def test_task_status_only_comes_from_own_attachment(self):
        first = pdf_attachment('first', status='任务点已完成')[0]
        second = pdf_attachment('second')[0]
        snapshot = snapshot_from_tree(tree(first, second))
        self.assertEqual([doc.completed for doc in snapshot.documents], [True, None])
        self.assertTrue(snapshot.navigation_block())
        self.assertNotEqual(snapshot.documents[0].key, snapshot.documents[1].key)

    def test_pdf_content_or_sidebar_marker_does_not_finish_attachment(self):
        attachment, _module, _container, _pan, reader, _pages = pdf_attachment()
        reader.children.append(Node(name='任务点已完成'))
        root = tree(attachment)
        root.children.append(Node(automation_id='selector', children=[Node(name='任务点已完成')]))
        self.assertIsNone(snapshot_from_tree(root).documents[0].completed)

    def test_unfinished_and_conflicting_native_markers_are_preserved(self):
        attachment = pdf_attachment(status='任务点未完成')[0]
        self.assertIs(snapshot_from_tree(tree(attachment)).documents[0].completed, False)
        attachment.children.insert(0, Node(name='任务点已完成'))
        doc = snapshot_from_tree(tree(attachment)).documents[0]
        self.assertIsNone(doc.completed)
        self.assertTrue(doc.problem)

    def test_multiple_pdf_resources_in_one_shell_do_not_share_marker(self):
        first = pdf_attachment('first')[1]
        second = pdf_attachment('second')[1]
        attachment = Node(children=[Node(name='任务点已完成'), first, second])
        self.assertEqual([doc.completed for doc in snapshot_from_tree(tree(attachment)).documents], [None, None])

    def test_invalid_viewport_or_truncated_tree_cannot_be_finished(self):
        for bad in [None, (200, 300, 200, 900), (200, 300, float('inf'), 900)]:
            with self.subTest(bounds=bad):
                attachment, _module, _container, _pan, reader, _pages = pdf_attachment(status='任务点未完成')
                reader.bounds = bad
                doc = snapshot_from_tree(tree(attachment)).documents[0]
                self.assertIsNot(doc.completed, True)
                self.assertTrue(doc.problem)
        attachment = pdf_attachment(status='任务点已完成')[0]
        snapshot = snapshot_from_tree(tree(attachment), complete=False, problem='truncated')
        self.assertIsNone(snapshot.documents[0].completed)
        self.assertEqual(snapshot.navigation_block(), 'truncated')

    def test_lazy_page_images_do_not_block_confirmed_inner_scroll_target(self):
        attachment, _module, _container, _pan, _reader, pages = pdf_attachment()
        pages[-1].children.clear()
        doc = snapshot_from_tree(tree(attachment)).documents[0]
        self.assertFalse(doc.pages[-1].has_image)
        self.assertEqual(doc.problem, '')
        self.assertIsNone(doc.completed)

    def test_native_completed_document_does_not_need_pages_to_reload(self):
        attachment, _module, _container, _pan, reader, _pages = pdf_attachment(status='任务点已完成')
        reader.children.clear()
        snapshot = snapshot_from_tree(tree(attachment))
        self.assertIs(snapshot.documents[0].completed, True)
        self.assertTrue(snapshot.documents[0].problem)
        self.assertEqual(snapshot.navigation_block(), '')

    def test_pdf_outside_current_main_pagediv_is_not_a_reading_target(self):
        attachment = pdf_attachment()[0]
        root = tree(); root.children.append(attachment)
        self.assertEqual(snapshot_from_tree(root).documents, [])
        root = tree(); root.children[0].children.append(attachment)
        self.assertEqual(snapshot_from_tree(root).documents, [])

    def test_scroll_and_query_token_changes_do_not_create_new_document_identity(self):
        attachment, module, _container, _pan, reader, pages = pdf_attachment()
        before = snapshot_from_tree(tree(attachment)).documents[0].key
        module.value = module.value.replace('secret', 'changed')
        reader.value = reader.value.replace('secret', 'changed')
        reader.token = '99:new-token'
        reader.bounds = (200, 100, 1220, 700)
        for page in pages:
            x0, y0, x1, y1 = page.bounds
            page.bounds = (x0, y0-200, x1, y1-200)
        self.assertEqual(snapshot_from_tree(tree(attachment)).documents[0].key, before)

    def test_inner_next_page_is_not_a_chapter_footer(self):
        attachment, _module, _container, _pan, reader, _pages = pdf_attachment()
        reader.children.append(Node(name='下一页', role='button', token='1:pdf-next'))
        snapshot = snapshot_from_tree(tree(attachment))
        self.assertEqual(snapshot.next_token, '1:footer')
        self.assertEqual(len(snapshot.diagnostics['footer_candidates']), 1)


class DocumentStateTests(unittest.TestCase):
    def doc(self, completed=None, problem=''):
        return CourseDocument('scope:document:1:/screen/book', 1, completed=completed, problem=problem)

    def test_inventory_records_are_frozen(self):
        page = DocumentPage(1, (0, 0, 100, 200))
        with self.assertRaises(FrozenInstanceError): page.number = 2
        with self.assertRaises(FrozenInstanceError): self.doc().completed = True

    def test_document_defaults_are_appended_without_changing_video_position(self):
        video = CourseVideo('v', 1, True)
        snapshot = CourseSnapshot('scope', [video])
        self.assertEqual(snapshot.videos, [video])
        self.assertEqual(snapshot.documents, [])

    def test_unknown_or_unfinished_documents_block_even_quiz_done(self):
        for completed in [None, False]:
            with self.subTest(completed=completed):
                snapshot = CourseSnapshot('course:chapter', page_kind='document', documents=[self.doc(completed)])
                self.assertTrue(snapshot.navigation_block(quiz_done=True))
                self.assertEqual(CourseController().decide(snapshot, 0).action, Action.LEGACY_PAGE)

    def test_completed_document_can_reach_normal_footer_but_pending_still_blocks(self):
        snapshot = CourseSnapshot('course:chapter', page_kind='document', documents=[self.doc(True)])
        self.assertEqual(snapshot.navigation_block(), '')
        self.assertEqual(CourseController().decide(snapshot, 0).action, Action.LEGACY_PAGE)
        snapshot.pending.append(PendingChapter('curchapter', '当前章节', 'row'))
        self.assertIn('目录仍有待办', snapshot.navigation_block())
        snapshot.pending.clear(); snapshot.documents = [self.doc(True, 'bad geometry')]
        self.assertEqual(snapshot.navigation_block(), '')
        snapshot.documents = [self.doc(None, 'bad geometry')]
        self.assertEqual(snapshot.navigation_block(), 'bad geometry')

    def test_completed_videos_do_not_default_to_page_done_with_a_document(self):
        snapshot = CourseSnapshot('scope', videos=[CourseVideo('v', 1, True)],
                                  page_kind='video', documents=[self.doc()])
        self.assertEqual(CourseController().decide(snapshot, 0).action, Action.LEGACY_PAGE)
        self.assertTrue(snapshot.navigation_block())


class DocumentScrollTests(unittest.TestCase):
    def reader(self, own_pattern):
        reader = BrowserAccessibility(WindowInfo(1, 'test', 'test', 0, 0, 1400, 1000))
        reader._generation = 7
        reader._auto = types.SimpleNamespace(PatternId=types.SimpleNamespace(ScrollPattern=9))
        inner = Mock(); inner.GetPattern.return_value = own_pattern
        parent = Mock()
        reader._controls = {'7:inner': inner, '7:body': parent}
        reader._ancestors = {'7:inner': ('7:body',)}
        reader._document_tokens = {'7:inner'}
        return reader, inner, parent

    def test_only_confirmed_inner_document_self_is_scrolled(self):
        pattern = types.SimpleNamespace(VerticallyScrollable=True, SetScrollPercent=Mock(return_value=True))
        reader, inner, parent = self.reader(pattern)
        self.assertTrue(reader.scroll_document_to_end('7:inner'))
        pattern.SetScrollPercent.assert_called_once_with(-1, 100, waitTime=.1)
        parent.GetPattern.assert_not_called()
        self.assertTrue(reader.last_action_attempted)
        self.assertEqual(reader._controls, {})
        self.assertEqual(reader._document_tokens, set())

    def test_no_self_pattern_returns_false_without_ancestor_fallback_or_dispatch(self):
        for pattern in [None, types.SimpleNamespace(VerticallyScrollable=False)]:
            with self.subTest(pattern=pattern):
                reader, _inner, parent = self.reader(pattern)
                self.assertFalse(reader.scroll_document_to_end('7:inner'))
                self.assertFalse(reader.last_action_attempted)
                parent.GetPattern.assert_not_called()

    def test_unconfirmed_dispatch_raises_instead_of_allowing_same_frame_wheel(self):
        pattern = types.SimpleNamespace(VerticallyScrollable=True, SetScrollPercent=Mock(return_value=False))
        reader, _inner, parent = self.reader(pattern)
        with self.assertRaises(AccessibilityActionError): reader.scroll_document_to_end('7:inner')
        self.assertTrue(reader.last_action_attempted)
        pattern.SetScrollPercent.assert_called_once()
        parent.GetPattern.assert_not_called()
        self.assertEqual(reader._controls, {})

    def test_stale_or_outer_body_token_is_rejected_before_any_action(self):
        reader, inner, parent = self.reader(Mock())
        for token in ['6:inner', '7:body', '7:missing']:
            with self.subTest(token=token):
                with self.assertRaises(AccessibilityActionError): reader.scroll_document_to_end(token)
        inner.GetPattern.assert_not_called(); parent.GetPattern.assert_not_called()


if __name__ == '__main__':
    unittest.main()
