"""共用案例的原生父子归属与叶题清单；不访问桌面、模型或平台。"""
from copy import deepcopy
import unittest

from coursebot.accessibility import AccessibleNode as N, snapshot_from_tree


def case_group(number='1', identity='question900', top=100, kinds=('多选题', '单选题')):
    children = [N(bounds=(100, top, 115, top+30), children=[N(name=number)]),
        N(bounds=(115, top, 1000, top+80), children=[
            N(name='【共用案例题】', kind='TextControl'),
            N(name='案例共同正文，原生身份用途。', kind='TextControl'),
            N(name='案例附件.mp4', kind='TextControl')])]
    y = top+100
    for order, kind in enumerate(kinds, 1):
        header = N(name=f'({order}) [{kind}]', kind='TextControl', token=f'h:{number}:{order}',
            bounds=(105, y, 240, y+25), enabled=True)
        stem = N(bounds=(115, y+40, 980, y+80), children=[
            N(name=f'子题{order}的原生混淆正文', kind='TextControl')], enabled=True)
        rows = []
        for index, letter in enumerate('ABC'):
            row_y = y+80+index*60
            rows.append(N(role='listitem', name=letter+'原生选项正文', token=f'o:{number}:{order}:{letter}',
                selected=False, bounds=(100, row_y, 1000, row_y+61), enabled=True, offscreen=False,
                children=[N(bounds=(100, row_y+8, 140, row_y+48), children=[
                    N(name=letter, kind='TextControl', bounds=(114, row_y+15, 128, row_y+40))]),
                    N(name='原生混淆选项正文', role='link')]))
        area = N(role='list', bounds=(100, y+80, 1000, y+261), children=rows)
        children.extend([header, stem, area])
        y += 290
    return N(automation_id=identity, bounds=(100, top, 1000, y), token='parent:'+number,
        children=children, enabled=True)


def regular_group(number='2', identity='question901'):
    return N(automation_id=identity, children=[N(name=number),
        N(bounds=(100, 800, 1000, 850), children=[N(name='【单选题】')])])


def tree(*groups, total=None):
    return N(kind='DocumentControl',
        value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=k',
        children=[N(automation_id='mainid', children=[N(name=f'题量: {total or len(groups)}'), *groups])])


def review_card(area):
    return N(role='group', bounds=(100, area.bounds[3], 1000, area.bounds[3]+15), children=[
        N(name='我的答案：', kind='TextControl',
            bounds=(120, area.bounds[3]+1, 220, area.bounds[3]+12))])


def all_leaf_reviews(group):
    for index in range(len(group.children)-1, -1, -1):
        if group.children[index].role == 'list':
            group.children.insert(index+1, review_card(group.children[index]))
    return group


class AccessibleCompoundQuestionsTests(unittest.TestCase):
    def assert_rejected(self, root, *, complete=True):
        snapshot = snapshot_from_tree(root, complete=complete)
        self.assertTrue(snapshot.diagnostics['exam_compound_detected'])
        self.assertFalse(snapshot.diagnostics['exam_structure_complete'])
        self.assertEqual(snapshot.diagnostics['exam_expected_question_keys'], [])
        self.assertFalse(any('parent_number' in item for item in snapshot.quiz_question_controls))

    def test_actual_flat_sibling_shape_exposes_only_path_leaves(self):
        group = case_group(kinds=('多选题', '多选题', '单选题', '单选题'))
        snapshot = snapshot_from_tree(tree(group))
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertEqual(snapshot.diagnostics['exam_top_level_total'], 1)
        self.assertEqual(snapshot.diagnostics['exam_expected_question_keys'], ['1.1', '1.2', '1.3', '1.4'])
        self.assertEqual([item['number'] for item in snapshot.quiz_question_controls], ['1.1', '1.2', '1.3', '1.4'])
        for index, item in enumerate(snapshot.quiz_question_controls, 1):
            self.assertEqual(item['key'], f'question900/sub/{index}')
            self.assertEqual(item['question_path'], ('1', str(index)))
            self.assertEqual((item['parent_count'], item['leaf_count']), (1, 4))
            self.assertTrue(item['case_structure_complete'])
            self.assertEqual(item['parent_number'], '1')
            self.assertEqual(item['header_token'], f'h:1:{index}')
            self.assertEqual([row['letter'] for row in item['choices']], list('ABC'))
            self.assertTrue(all(row['selected'] is None for row in item['choices']))
            self.assertNotIn('原生混淆选项正文', str(item))
            self.assertNotIn('子题', str(item))
            self.assertLessEqual(item['stem_bounds'][3], item['option_bounds'][1]+2)
            self.assertEqual(item['bounds'][3], item['option_bounds'][3])
            self.assertIsNone(item['review_region_bounds'])

    def test_same_child_numbers_under_two_real_parents_are_distinct(self):
        snapshot = snapshot_from_tree(tree(case_group(), case_group('2', 'question901', 1000)))
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertEqual(snapshot.diagnostics['exam_expected_question_keys'], ['1.1', '1.2', '2.1', '2.2'])
        self.assertEqual(len({item['key'] for item in snapshot.quiz_question_controls}), 4)

    def test_known_regular_and_case_parent_use_top_level_total_without_flattening(self):
        snapshot = snapshot_from_tree(tree(case_group(), regular_group()))
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertEqual(snapshot.diagnostics['exam_top_level_total'], 2)
        self.assertEqual(snapshot.diagnostics['exam_expected_question_keys'], ['1.1', '1.2', '2'])
        self.assertEqual(next(item for item in snapshot.quiz_question_controls if item['number']=='2')['key'], 'question901')

    def test_regular_only_inventory_stays_regular(self):
        snapshot = snapshot_from_tree(tree(regular_group('1')))
        self.assertFalse(snapshot.diagnostics['exam_compound_detected'])
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertEqual(snapshot.diagnostics['exam_expected_question_keys'], ['1'])
        self.assertNotIn('parent_number', snapshot.quiz_question_controls[0])

    def test_parent_context_changes_identity_input_without_dynamic_tokens(self):
        first = case_group(); second = deepcopy(first)
        second.children[1].children[1].name = '不同的共同案例正文'
        second.children[2].token = 'new-generation:header'
        a = snapshot_from_tree(tree(first)).quiz_question_controls[0]
        b = snapshot_from_tree(tree(second)).quiz_question_controls[0]
        self.assertEqual(a['key'], b['key'])
        self.assertNotEqual(a['parent_context'], b['parent_context'])
        self.assertNotIn(a['header_token'], a['parent_context'])

    def test_offscreen_geometry_is_inventory_not_visibility_or_selection_proof(self):
        group = case_group(top=-900)
        for node in group.walk():
            node.offscreen = True
        snapshot = snapshot_from_tree(tree(group))
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertLess(snapshot.quiz_question_controls[0]['bounds'][1], 0)
        self.assertTrue(all(row['offscreen'] for row in snapshot.quiz_question_controls[0]['choices']))
        self.assertTrue(all(row['selected'] is None for row in snapshot.quiz_question_controls[0]['choices']))

    def test_incomplete_tree_total_mismatch_and_duplicate_parent_are_rejected(self):
        cases = [(tree(case_group()), False), (tree(case_group(), total=2), True),
            (tree(case_group(), case_group('2', 'question900', 1000)), True),
            (tree(case_group(), case_group('1', 'question901', 1000)), True)]
        for root, complete in cases:
            with self.subTest(complete=complete):
                self.assert_rejected(root, complete=complete)

    def test_duplicate_gap_unknown_and_unbound_child_headers_are_rejected(self):
        for label in ['(1) [单选题]', '(3) [单选题]', '(2) [未知题]', '(2) [填空题]']:
            group = case_group(); group.children[5].name = label
            with self.subTest(label=label): self.assert_rejected(tree(group))
        group = case_group(); group.children[1].children[0].name = '未知父题型'
        self.assert_rejected(tree(group))

    def test_missing_stem_list_context_and_ambiguous_extra_content_are_rejected(self):
        for change in ['stem', 'list', 'context', 'extra', 'nested']:
            group = case_group()
            if change == 'stem': group.children[3].children.clear()
            elif change == 'list': group.children[4].role = 'group'
            elif change == 'context': group.children[1].children = group.children[1].children[:1]
            elif change == 'extra': group.children.insert(5, N(name='无归属内容'))
            else: group.children[3].children.append(regular_group())
            with self.subTest(change=change): self.assert_rejected(tree(group))

    def test_malformed_choice_letters_controls_disabled_and_cross_leaf_bounds_are_rejected(self):
        for change in ['letter', 'duplicate', 'control', 'disabled', 'cross', 'overlap']:
            group = case_group(); area = group.children[4]; row = area.children[1]
            if change == 'letter': row.children[0].children[0].name = 'C'
            elif change == 'duplicate': row.children.append(N(name='B'))
            elif change == 'control': row.children[0].bounds = None
            elif change == 'disabled': row.enabled = False
            elif change == 'cross': row.bounds = (100, 100, 1000, 900)
            else: row.bounds = area.children[0].bounds
            with self.subTest(change=change): self.assert_rejected(tree(group))

    def test_selected_choice_can_repeat_its_letter_on_the_same_control_chain(self):
        group = all_leaf_reviews(case_group(kinds=('多选题', '多选题', '单选题', '单选题')))
        baseline = snapshot_from_tree(tree(group))
        area = [node for node in group.children if node.role == 'list'][2]
        marker = area.children[1].children[0]
        marker.name = 'B'
        current = snapshot_from_tree(tree(group))
        self.assertTrue(current.diagnostics['exam_structure_complete'])
        self.assertEqual(current.diagnostics['exam_expected_question_keys'], ['1.1', '1.2', '1.3', '1.4'])
        self.assertEqual(current.quiz_question_controls, baseline.quiz_question_controls)

    def test_same_letter_in_independent_control_branch_and_conflicting_ancestor_are_rejected(self):
        for mode in ('independent', 'conflicting'):
            group = all_leaf_reviews(case_group())
            row = group.children[4].children[1]
            if mode == 'independent':
                row.children.append(deepcopy(row.children[0]))
            else:
                row.children[0].name = 'C'
            with self.subTest(mode=mode):
                self.assert_rejected(tree(group))

    def test_review_anchor_is_leaf_local_and_cannot_be_borrowed_from_neighbor(self):
        group = all_leaf_reviews(case_group()); card = group.children[5]
        snapshot = snapshot_from_tree(tree(group))
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertEqual(snapshot.quiz_question_controls[0]['review_bounds'], card.children[0].bounds)
        self.assertNotEqual(snapshot.quiz_question_controls[1]['review_bounds'], card.children[0].bounds)
        card.children.append(deepcopy(card.children[0]))
        self.assert_rejected(tree(group))

    def test_parent_footer_only_after_last_leaf_is_not_last_child_review(self):
        group = case_group(); group.children.append(review_card(group.children[-1]))
        self.assert_rejected(tree(group))

    def test_grade_child_can_overflow_line_wrapper_within_structural_leaf_region(self):
        group = all_leaf_reviews(case_group())
        cards = [node for node in group.children if node.children
            and node.children[0].label == '我的答案：']
        for card in cards:
            x0, y0, x1, y1 = card.bounds
            # 实页 grade group 比单行答案 wrapper 底部溢出 12px。
            card.children.append(N(role='group', bounds=(900, y0, 940, y1+12)))
        snapshot = snapshot_from_tree(tree(group))
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        first, last = snapshot.quiz_question_controls
        next_header = next(node for node in group.children if node.label == '(2) [单选题]')
        self.assertEqual(first['bounds'][3], next_header.bounds[1])
        self.assertEqual(first['review_region_bounds'],
            (100, first['option_bounds'][3], 1000, next_header.bounds[1]))
        self.assertEqual(last['bounds'][3], group.bounds[3])
        self.assertEqual(last['review_region_bounds'],
            (100, last['option_bounds'][3], 1000, group.bounds[3]))
        self.assertEqual(last['review_bounds'], cards[-1].children[0].bounds)
        self.assertGreater(last['review_region_bounds'][3], cards[-1].children[-1].bounds[3])

    def test_grade_overflow_cannot_cross_next_child_header(self):
        group = all_leaf_reviews(case_group()); first_card = group.children[5]
        next_header = group.children[6]
        first_card.children.append(N(role='group',
            bounds=(900, first_card.bounds[1], 940, next_header.bounds[1]+1)))
        self.assert_rejected(tree(group))

    def test_last_child_cannot_extend_review_into_parent_external_footer(self):
        group = all_leaf_reviews(case_group()); last_card = group.children[-1]
        last_card.children.append(N(role='group',
            bounds=(900, last_card.bounds[1], 940, group.bounds[3]+1)))
        self.assert_rejected(tree(group))

    def test_last_leaf_extra_parent_footer_or_second_anchor_rejects_all_reviews(self):
        for extra in ['footer', 'anchor', 'different_shape', 'missing_first']:
            group = all_leaf_reviews(case_group())
            if extra == 'footer':
                footer = deepcopy(group.children[-1]); footer.children[0].name = '本次成绩'
                group.children.append(footer)
            elif extra == 'anchor': group.children[-1].children.append(deepcopy(group.children[-1].children[0]))
            elif extra == 'different_shape': group.children[-1].children = [N(children=group.children[-1].children)]
            else: group.children.pop(5)
            with self.subTest(extra=extra): self.assert_rejected(tree(group))

    def test_sidebar_fake_case_headers_cannot_enter_current_main_inventory(self):
        root = tree(regular_group('1'))
        root.children.append(N(automation_id='sidebar', children=[case_group()]))
        snapshot = snapshot_from_tree(root)
        self.assertFalse(snapshot.diagnostics['exam_compound_detected'])
        self.assertEqual(snapshot.diagnostics['exam_expected_question_keys'], ['1'])


if __name__ == '__main__': unittest.main()
