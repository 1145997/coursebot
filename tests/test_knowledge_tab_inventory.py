"""知识入口只来自当前正文内真实且唯一的任务标签。"""
from copy import deepcopy
import unittest

from coursebot.accessibility import AccessibleNode as Node, snapshot_from_tree


def fixture():
    knowledge = Node(name='学习知识', automation_id='dct1', role='listitem', token='1:224',
                     bounds=(263, -2164, 404, -2116), enabled=True, offscreen=True, selected=False)
    quiz = Node(name='学习测验', automation_id='dct2', role='listitem', token='1:225',
                bounds=(424, -2164, 566, -2116), enabled=True, offscreen=True, selected=False)
    bar = Node(automation_id='prev_tab', role='group', token='1:222', enabled=True,
               children=[Node(role='list', token='1:223', children=[knowledge, quiz])])
    main = Node(automation_id='mainid', token='1:218', children=[bar])
    pending = Node(automation_id='cur2', children=[Node(name='1.7.3'), Node(name='知识正文'), Node(name='1')])
    root = Node(kind='DocumentControl', token='root',
        value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=1&chapterId=2&num=1',
        children=[main, pending])
    return root, main, bar, knowledge, quiz


class KnowledgeTabInventoryTests(unittest.TestCase):
    def test_actual_offscreen_tab_is_independent_from_video_and_keeps_pending(self):
        root, _, _, knowledge, quiz = fixture()
        result = snapshot_from_tree(root)
        self.assertEqual(result.content_tab_token, knowledge.token)
        self.assertEqual(result.content_tab_label, '学习知识')
        self.assertIs(result.content_tab_selected, False)
        self.assertEqual(result.quiz_tab_token, quiz.token)
        self.assertEqual(result.video_tab_token, '')
        self.assertEqual(result.videos, [])
        self.assertEqual([p.key for p in result.pending], ['cur2'])
        self.assertIsNone(result.quiz_completed)
        self.assertEqual(result.diagnostics['task_tabs'][0]['token'], knowledge.token)

    def test_sidebar_or_unknown_body_cannot_supply_a_content_token(self):
        for change in ('sidebar', 'no_main', 'duplicate_main', 'no_bar'):
            with self.subTest(change=change):
                root, main, bar, _, _ = fixture()
                if change == 'sidebar': main.children.remove(bar); root.children.append(bar)
                elif change == 'no_main': main.automation_id = 'not-main'
                elif change == 'duplicate_main': root.children.append(deepcopy(main))
                else: bar.automation_id = 'unrelated-tabs'
                self.assertEqual(snapshot_from_tree(root).content_tab_token, '')

    def test_ambiguous_bars_ids_tokens_or_knowledge_tabs_are_rejected(self):
        for change in ('two_bars', 'two_knowledge', 'duplicate_id', 'duplicate_token'):
            with self.subTest(change=change):
                root, main, bar, knowledge, quiz = fixture()
                if change == 'two_bars': main.children.append(deepcopy(bar))
                elif change == 'two_knowledge': quiz.name = '学习知识'
                elif change == 'duplicate_id': quiz.automation_id = knowledge.automation_id
                else: quiz.token = knowledge.token
                self.assertEqual(snapshot_from_tree(root).content_tab_token, '')

    def test_disabled_unknown_or_unbound_controls_do_not_authorize_entry(self):
        for target in ('bar', 'tab'):
            for change in ('disabled', 'unknown', 'missing_token'):
                with self.subTest(target=target, change=change):
                    root, _, bar, knowledge, _ = fixture()
                    node = bar if target == 'bar' else knowledge
                    if change == 'missing_token': node.token = ''
                    else: node.enabled = False if change == 'disabled' else None
                    self.assertEqual(snapshot_from_tree(root).content_tab_token, '')

    def test_invalid_geometry_or_wrong_role_and_unobserved_labels_are_rejected(self):
        for value in (None, (0, 0, 0, 20), (0, 0, float('nan'), 20)):
            root, _, _, knowledge, _ = fixture(); knowledge.bounds = value
            self.assertEqual(snapshot_from_tree(root).content_tab_token, '')
        for label in ('知识', '学习资料', '点击学习知识', '目录学习知识'):
            root, _, _, knowledge, _ = fixture(); knowledge.name = label
            self.assertEqual(snapshot_from_tree(root).content_tab_token, '')
        root, _, _, knowledge, _ = fixture(); knowledge.role = 'description'
        self.assertEqual(snapshot_from_tree(root).content_tab_token, '')

    def test_incomplete_or_unidentified_tree_does_not_supply_action(self):
        root, _, _, _, _ = fixture()
        self.assertEqual(snapshot_from_tree(root, complete=False).content_tab_token, '')
        root.value = 'https://mooc1.chaoxing.com/mycourse/studentstudy'
        self.assertEqual(snapshot_from_tree(root).content_tab_token, '')

    def test_selection_is_metadata_and_does_not_promote_unknown_to_false(self):
        for selected in (False, True, None):
            root, _, _, knowledge, _ = fixture(); knowledge.selected = selected
            self.assertIs(snapshot_from_tree(root).content_tab_selected, selected)

    def test_knowledge_with_picture_is_not_an_empty_picture_guide(self):
        root, main, bar, _, _ = fixture()
        bar.children[0].children.pop()  # Only the actual knowledge tab remains.
        main.children.insert(0, Node(name='本节知识', token='header'))
        main.children.append(Node(automation_id='pageDiv', bounds=(0, 0, 1200, 900), offscreen=False,
            children=[Node(name='正文图片', role='img', bounds=(50, 100, 1000, 800), offscreen=False)]))
        main.children.append(Node(name='下一节', role='button', token='next', enabled=True,
                                  bounds=(900, 920, 1000, 950)))
        self.assertNotEqual(snapshot_from_tree(root).page_kind, 'intro')

    def test_loaded_text_knowledge_content_is_recorded_independently_from_loading_shell(self):
        root, main, _, _, _ = fixture()
        self.assertNotIn('knowledge_content', snapshot_from_tree(root).diagnostics)
        main.children.append(Node(name='这是已经加载完成的纯文字学习知识正文，没有视频或文档控件。', token='body'))
        result = snapshot_from_tree(root)
        self.assertEqual(result.page_kind, 'unknown')
        self.assertGreaterEqual(result.diagnostics['knowledge_content']['text_chars'], 20)
        self.assertEqual(result.content_tab_token, '1:224')


if __name__ == '__main__':
    unittest.main()
