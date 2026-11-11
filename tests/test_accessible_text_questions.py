"""章节文本题控件归属、ValuePattern填写及未知输入结果保护；不访问桌面。"""
from copy import deepcopy
import json
import types
import unittest
from unittest.mock import Mock, patch

from coursebot.accessibility import (
    AccessibleNode as N, AccessibilityActionError, BrowserAccessibility, snapshot_from_tree,
)
from coursebot.windows import WindowInfo


def text_tree(count=1, kind='填空题'):
    stem = N(bounds=(100, 100, 1200, 240), children=[
        N(name='【'+kind+'】', kind='TextControl', bounds=(100, 100, 240, 130)),
        N(name='实际题干：请填写正文中的空白。', kind='TextControl', bounds=(100, 160, 1100, 210)),
    ])
    fields = [N(name=f'第{i}空', kind='EditControl', role='textbox', token=f'1:edit{i}',
        automation_id=f'answer5-{i}', value='', value_known=True, value_pattern=True, read_only=False,
        bounds=(200, 260+i*80, 1000, 310+i*80), enabled=True, offscreen=False)
        for i in range(1, count+1)]
    group = N(automation_id='question55', token='1:question', bounds=(100, 80, 1200, 850),
        children=[N(name='5', kind='TextControl'), stem, N(children=fields)])
    root = N(name='学生学习页面', kind='DocumentControl', token='1:document',
        value='https://mooc1.chaoxing.com/mycourse/studentstudy?courseId=c&chapterId=k&num=1&enc=private',
        children=[N(automation_id='mainid', token='1:main', children=[N(name='题量：5'), group])])
    return root, group, stem, fields


class FakeValue:
    def __init__(self, value='', readonly=False):
        self._value = value
        self.IsReadOnly = readonly
        self.SetValue = Mock(side_effect=self.set)
        self.read_failure = False
        self.failure_after_set = False
        self.return_value = True
        self.set_exception = None

    @property
    def Value(self):
        if self.read_failure:
            raise RuntimeError('provider unavailable')
        return self._value

    def set(self, value, waitTime):
        self._value = value
        self.read_failure = self.failure_after_set
        if self.set_exception:
            raise self.set_exception
        return self.return_value


class FakeControl:
    def __init__(self, node):
        self.Name, self.HelpText, self.AutomationId = node.name, node.help, node.automation_id
        self.ControlTypeName, self.role, self.url = node.kind, node.role, node.value
        self.IsOffscreen, self.IsEnabled = node.offscreen is True, node.enabled is not False
        box = node.bounds or (0, 0, 1400, 900)
        self.BoundingRectangle = types.SimpleNamespace(left=box[0], top=box[1], right=box[2], bottom=box[3])
        self.pattern = FakeValue(node.value, node.read_only is True) if node.value_pattern is True else None
        self.children = [FakeControl(child) for child in node.children]
        self.parent = None
        for child in self.children:
            child.parent = self

    def GetChildren(self):
        return self.children

    def GetParentControl(self):
        return self.parent

    def GetPropertyValue(self, prop):
        return self.role if prop == 30101 else self.url if prop in (30045, 30093) else ''

    def GetPattern(self, prop):
        return self.pattern if prop == 10002 else None

    def GetTopLevelControl(self):
        return types.SimpleNamespace(NativeWindowHandle=getattr(self,'owner_hwnd',1))

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


def adapter():
    tree, _, _, _ = text_tree()
    document = FakeControl(tree)
    root = types.SimpleNamespace(GetChildren=lambda: [document], ControlTypeName='WindowControl', Name='browser')
    reader = BrowserAccessibility(WindowInfo(1, 'test', 'browser', 0, 0, 1400, 900))
    reader._auto = types.SimpleNamespace(ControlFromHandle=Mock(return_value=root),
        PropertyId=types.SimpleNamespace(AriaRoleProperty=30101, ValueValueProperty=30045,
            LegacyIAccessibleValueProperty=30093), PatternId=types.SimpleNamespace(ValuePattern=10002))
    snapshot = reader.read()
    question = snapshot.quiz_question_controls[0]
    target = next(node for node in document.walk() if node.AutomationId == 'answer5-1')
    kwargs = dict(page_key=snapshot.page_key, question_key=question['key'], question_number=question['number'],
                  identity=question['identity'])
    return reader, snapshot, target, document, kwargs


class TextQuestionInventoryTests(unittest.TestCase):
    def test_actual_single_blank_exposes_current_empty_value_instead_of_placeholder(self):
        root, _, _, _ = text_tree()
        snapshot = snapshot_from_tree(root)
        item = snapshot.quiz_question_controls[0]
        self.assertEqual((item['number'], item['kind'], item['key']), ('5', '填空题', 'question55'))
        self.assertTrue(item['fields_complete']); self.assertEqual(item['fields_problem'], '')
        self.assertEqual(len(item['identity']), 64)
        field = item['fields'][0]
        self.assertEqual((field['index'], field['label'], field['value']), (1, '第1空', ''))
        self.assertTrue(field['value_known']); self.assertEqual(field['token'], '1:edit1')
        self.assertNotIn('enc=', item['identity']); self.assertEqual(item['choices'], [])

    def test_multiple_fields_follow_real_blank_labels_even_if_dom_order_changes(self):
        root, group, _, fields = text_tree(3)
        fields[1].value = '已有文本'
        group.children[-1].children.reverse()
        item = snapshot_from_tree(root).quiz_question_controls[0]
        self.assertTrue(item['fields_complete'])
        self.assertEqual([f['index'] for f in item['fields']], [1, 2, 3])
        self.assertEqual(item['fields'][1]['value'], '已有文本')

    def test_ambiguous_missing_or_duplicate_blank_labels_do_not_authorize_input(self):
        for labels in [('空白', '空白'), ('第1空', '第3空'), ('第1空', '第1空')]:
            with self.subTest(labels=labels):
                root, _, _, fields = text_tree(2)
                for field, label in zip(fields, labels): field.name = label
                item = snapshot_from_tree(root).quiz_question_controls[0]
                self.assertFalse(item['fields_complete']); self.assertEqual(item['identity'], '')

    def test_a_unique_unlabelled_textarea_is_supported_but_unreadable_controls_are_explicit(self):
        root, _, _, fields = text_tree(kind='简答题')
        fields[0].name = ''; fields[0].kind = 'CustomControl'; fields[0].role = 'textarea'
        self.assertTrue(snapshot_from_tree(root).quiz_question_controls[0]['fields_complete'])
        fields[0].value_pattern = False; fields[0].value_known = False
        item = snapshot_from_tree(root).quiz_question_controls[0]
        self.assertFalse(item['fields_complete']); self.assertIn('ValuePattern', item['fields_problem'])

    def test_another_question_or_search_box_cannot_become_this_questions_blank(self):
        root, group, _, _ = text_tree()
        root.children.append(N(name='搜索', kind='EditControl', role='textbox', token='1:search'))
        other = N(automation_id='question99', children=[N(name='其他题编辑框', kind='EditControl', token='1:other')])
        group.children.append(other)
        item = snapshot_from_tree(root).quiz_question_controls[0]
        self.assertEqual([f['token'] for f in item['fields']], ['1:edit1'])

    def test_bad_geometry_missing_stem_and_unknown_values_remain_incomplete(self):
        for condition in ('outside', 'bad_bounds', 'missing_stem', 'unknown_value'):
            with self.subTest(condition=condition):
                root, group, stem, fields = text_tree()
                if condition == 'outside': fields[0].bounds = (1201, 340, 1350, 390)
                elif condition == 'bad_bounds': fields[0].bounds = (200, 340, 200, 390)
                elif condition == 'missing_stem': stem.children.pop()
                else: fields[0].value_known = False
                item = snapshot_from_tree(root).quiz_question_controls[0]
                self.assertFalse(item['fields_complete'])
                self.assertEqual(bool(item['identity']), condition == 'unknown_value')

    def test_duplicate_native_question_identity_never_authorizes_fields(self):
        root, group, _, _ = text_tree()
        root.children[0].children.append(deepcopy(group))
        self.assertTrue(all(not q['fields_complete'] for q in snapshot_from_tree(root).quiz_question_controls))

    def test_identity_includes_scope_stem_and_field_contract_but_not_values_or_viewport(self):
        root, _, stem, fields = text_tree()
        initial = snapshot_from_tree(root).quiz_question_controls[0]['identity']
        fields[0].value = '已填答案'; fields[0].offscreen = True
        self.assertEqual(snapshot_from_tree(root).quiz_question_controls[0]['identity'], initial)
        stem.children[-1].name = '另一道真实题干'
        self.assertNotEqual(snapshot_from_tree(root).quiz_question_controls[0]['identity'], initial)
        root.value = root.value.replace('chapterId=k', 'chapterId=other')
        self.assertNotEqual(snapshot_from_tree(root).quiz_question_controls[0]['identity'], initial)


class TextQuestionActionTests(unittest.TestCase):
    def setUp(self):
        self.foreground=patch('coursebot.windows.is_foreground',return_value=True)
        self.foreground.start();self.addCleanup(self.foreground.stop)
    def test_native_cache_retains_edit_type_pattern_and_real_empty_value(self):
        reader, _, _, document, _ = adapter()
        class Cached:
            def __init__(self, control):
                self.control = control
                self.children = [Cached(child) for child in control.children]
            def GetCachedPropertyValue(self, prop):
                c = self.control
                box = c.BoundingRectangle
                props = {30005:c.Name, 30011:c.AutomationId, 30013:c.HelpText, 30101:c.role,
                    30003:{'DocumentControl':50030, 'TextControl':50020, 'EditControl':50004}.get(c.ControlTypeName,50033),
                    30045:c.pattern.Value if c.pattern else c.url, 30093:c.url,
                    30001:(box.left,box.top,box.right-box.left,box.bottom-box.top),
                    30022:c.IsOffscreen, 30010:c.IsEnabled,
                    30043:c.pattern is not None, 30046:c.pattern.IsReadOnly if c.pattern else False}
                return props.get(prop, '')
            def GetCachedChildren(self):
                return types.SimpleNamespace(Length=len(self.children), GetElement=self.children.__getitem__)
        request = types.SimpleNamespace(AddProperty=Mock())
        live = types.SimpleNamespace(BuildUpdatedCache=Mock(return_value=Cached(document)))
        reader._native = types.SimpleNamespace(CreateCacheRequest=Mock(return_value=request), RawViewCondition=object(),
            ElementFromHandle=Mock(return_value=live))
        reader._auto.Control = lambda element: element.control
        snapshot = reader.read()
        item = snapshot.quiz_question_controls[0]
        self.assertTrue(item['fields_complete'])
        self.assertEqual(item['fields'][0]['value'], '')
        self.assertTrue(item['fields'][0]['value_known'])
        self.assertTrue(item['fields'][0]['value_pattern'])
        self.assertFalse(item['fields'][0]['read_only'])
        request.AddProperty.assert_any_call(30043)
        request.AddProperty.assert_any_call(30046)

    def test_adapter_reads_and_registers_real_edit_value_then_sets_once_and_reads_back(self):
        reader, snapshot, target, _, kwargs = adapter()
        field = snapshot.quiz_question_controls[0]['fields'][0]
        self.assertTrue(field['value_known']); self.assertEqual(field['value'], '')
        self.assertEqual(reader.read_exam_text(field['token'], **kwargs), '')
        self.assertEqual(reader.set_exam_text(field['token'], '实际答案', expected_value='', **kwargs), '实际答案')
        target.pattern.SetValue.assert_called_once_with('实际答案', waitTime=.1)
        self.assertTrue(reader.last_action_attempted)
        self.assertEqual(reader._controls, {})
        with self.assertRaises(AccessibilityActionError): reader.read_exam_text(field['token'], **kwargs)

    def test_matching_value_is_idempotent_without_any_input(self):
        reader, snapshot, target, _, kwargs = adapter()
        token = snapshot.quiz_question_controls[0]['fields'][0]['token']
        target.pattern._value = '已有答案'
        self.assertEqual(reader.set_exam_text(token, '已有答案', expected_value='', **kwargs), '已有答案')
        target.pattern.SetValue.assert_not_called(); self.assertFalse(reader.last_action_attempted)

    def test_fresh_generation_scope_full_identity_and_question_binding_are_required(self):
        for change in ('generation', 'scope', 'identity', 'key', 'number'):
            with self.subTest(change=change):
                reader, snapshot, target, _, kwargs = adapter()
                token = snapshot.quiz_question_controls[0]['fields'][0]['token']
                if change == 'generation': reader.read()
                elif change == 'scope': kwargs['page_key'] = 'c:other@1'
                elif change == 'identity': kwargs['identity'] = 'f'*64
                elif change == 'key': kwargs['question_key'] = 'question99'
                else: kwargs['question_number'] = '4'
                with self.assertRaises(AccessibilityActionError):
                    reader.set_exam_text(token, '不应写入', expected_value='', **kwargs)
                target.pattern.SetValue.assert_not_called()

    def test_live_document_scope_or_question_parent_changes_block_before_input(self):
        for change in ('document', 'parent'):
            with self.subTest(change=change):
                reader, snapshot, target, document, kwargs = adapter()
                if change == 'document': document.url = document.url.replace('chapterId=k', 'chapterId=other')
                else: target.parent = types.SimpleNamespace(AutomationId='question99')
                token = snapshot.quiz_question_controls[0]['fields'][0]['token']
                with self.assertRaises(AccessibilityActionError):
                    reader.set_exam_text(token, '不应写入', expected_value='', **kwargs)
                target.pattern.SetValue.assert_not_called()

    def test_changed_existing_text_is_preserved_instead_of_overwritten(self):
        reader, snapshot, target, _, kwargs = adapter()
        target.pattern._value = '用户已修改'
        with self.assertRaisesRegex(AccessibilityActionError, '内容已变化'):
            reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'], '模型答案', expected_value='', **kwargs)
        target.pattern.SetValue.assert_not_called()
        self.assertEqual(target.pattern.Value, '用户已修改')

    def test_same_native_id_with_changed_live_stem_or_blank_structure_is_not_written(self):
        for condition in ('stem','fields'):
            with self.subTest(condition=condition):
                reader,snapshot,target,document,kwargs=adapter()
                if condition=='stem':
                    next(c for c in document.walk() if c.Name.startswith('实际题干')).Name='同一ID的另一道真实题目'
                else:target.parent.children.clear()
                with self.assertRaisesRegex(AccessibilityActionError,'实际题干或空位结构'):
                    reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'答案',expected_value='',**kwargs)
                target.pattern.SetValue.assert_not_called()

    def test_valuepattern_requires_actual_foreground_and_same_browser_window(self):
        for condition in ('foreground','window'):
            with self.subTest(condition=condition):
                reader,snapshot,target,_,kwargs=adapter()
                if condition=='window':target.owner_hwnd=2
                with patch('coursebot.windows.is_foreground',return_value=condition!='foreground'):
                    with self.assertRaisesRegex(AccessibilityActionError,'窗口或前台'):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'答案',expected_value='',**kwargs)
                target.pattern.SetValue.assert_not_called()

    def test_foreground_lost_after_set_keeps_unknown_and_does_not_set_again(self):
        reader,snapshot,target,_,kwargs=adapter();foreground={'active':True}
        def write(value,waitTime):
            target.pattern._value=value;foreground['active']=False;return True
        target.pattern.SetValue.side_effect=write
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        with patch('coursebot.windows.is_foreground',side_effect=lambda hwnd:foreground['active']):
            with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'答案',expected_value='',**kwargs)
        self.assertTrue(reader.last_action_attempted);target.pattern.SetValue.assert_called_once()
        self.assertEqual(reader._controls,{})

    def test_live_editor_type_blank_label_or_control_identity_changes_are_rejected(self):
        for change in ('kind', 'label', 'id'):
            with self.subTest(change=change):
                reader, snapshot, target, _, kwargs = adapter()
                if change == 'kind': target.ControlTypeName = 'ComboBoxControl'; target.role = 'combobox'
                elif change == 'label': target.Name = '第2空'
                else: target.AutomationId = 'other-input'
                with self.assertRaises(AccessibilityActionError):
                    reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'], '答案', expected_value='', **kwargs)
                target.pattern.SetValue.assert_not_called()

    def test_readback_mismatch_revokes_the_issued_token_without_rewriting(self):
        reader, snapshot, target, _, kwargs = adapter()
        def changed(value, waitTime):
            target.pattern._value = '平台显示的另一值'
            return True
        target.pattern.SetValue.side_effect = changed
        token = snapshot.quiz_question_controls[0]['fields'][0]['token']
        with self.assertRaisesRegex(AccessibilityActionError, '读回不一致'):
            reader.set_exam_text(token, '答案', expected_value='', **kwargs)
        with self.assertRaises(AccessibilityActionError):
            reader.set_exam_text(token, '答案', expected_value='', **kwargs)
        target.pattern.SetValue.assert_called_once()

    def test_readonly_disabled_offscreen_or_outside_window_never_receives_input(self):
        for condition in ('readonly', 'disabled', 'offscreen', 'outside'):
            with self.subTest(condition=condition):
                reader, snapshot, target, _, kwargs = adapter()
                if condition == 'readonly': target.pattern.IsReadOnly = True
                elif condition == 'disabled': target.IsEnabled = False
                elif condition == 'offscreen': target.IsOffscreen = True
                else: target.BoundingRectangle.right = 1500
                with self.assertRaises(AccessibilityActionError):
                    reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'], '答案', expected_value='', **kwargs)
                target.pattern.SetValue.assert_not_called()

    def test_unknown_set_result_is_not_sent_twice_with_the_same_token(self):
        for condition in ('false', 'exception', 'readback'):
            with self.subTest(condition=condition):
                reader, snapshot, target, _, kwargs = adapter()
                if condition == 'false': target.pattern.return_value = False
                elif condition == 'exception': target.pattern.set_exception = RuntimeError('provider disconnected')
                else: target.pattern.failure_after_set = True
                token = snapshot.quiz_question_controls[0]['fields'][0]['token']
                for _ in range(2):
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(token, '答案', expected_value='', **kwargs)
                target.pattern.SetValue.assert_called_once()
                self.assertEqual(reader._controls, {})

    def test_unreadable_value_and_missing_pattern_do_not_use_focus_or_html_fallback(self):
        for condition in ('read', 'pattern'):
            with self.subTest(condition=condition):
                reader, snapshot, target, _, kwargs = adapter()
                original = target.pattern
                if condition == 'read': target.pattern.read_failure = True
                else: target.pattern = None
                with self.assertRaises(AccessibilityActionError):
                    reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'], '答案', expected_value='', **kwargs)
                original.SetValue.assert_not_called()


def ueditor_tree():
    root, group, stem, _ = text_tree()
    label = N(name='第1空：', kind='TextControl', token='1:label', bounds=(200, 340, 290, 390))
    document = N(kind='DocumentControl', role='document', automation_id='ueditor_0', token='1:editor',
        bounds=(300, 340, 1000, 420), enabled=True, offscreen=False, value_known=True,
        text_pattern=True, text_value='', read_only=False, focusable=True)
    holder = N(automation_id='edui1_iframeholder', children=[document])
    shell = N(automation_id='edui1', children=[holder])
    row = N(children=[N(children=[label]), shell])
    group.children[-1] = N(children=[row])
    return root, document, label, holder


class FakeTextPattern:
    def __init__(self, text='', readonly=False):
        self.text = text+'\r\n'
        self.readonly = readonly
        self.DocumentRange = types.SimpleNamespace(GetText=lambda limit:self.text,
            GetAttributeValue=lambda prop:self.readonly)


class UEControl(FakeControl):
    def __init__(self, node):
        super().__init__(node)
        self.children = [UEControl(child) for child in node.children]
        for child in self.children: child.parent = self
        self.IsKeyboardFocusable = node.focusable is True
        self.text_pattern = FakeTextPattern(node.text_value, node.read_only) if node.text_pattern else None
        self.SetFocus = Mock(return_value=True)

    def GetPattern(self, prop):
        return self.text_pattern if prop == 10014 else super().GetPattern(prop)

    def GetRuntimeId(self):
        return [42, id(self)]


def ue_adapter():
    root, _, _, _ = ueditor_tree()
    document = UEControl(root)
    top = types.SimpleNamespace(GetChildren=lambda:[document],ControlTypeName='WindowControl',Name='browser')
    reader = BrowserAccessibility(WindowInfo(1, 'test', 'browser', 0, 0, 1400, 900))
    focus = {'target':None}
    reader._auto = types.SimpleNamespace(ControlFromHandle=Mock(return_value=top),
        GetFocusedControl=lambda:focus['target'],
        PropertyId=types.SimpleNamespace(AriaRoleProperty=30101,ValueValueProperty=30045,LegacyIAccessibleValueProperty=30093),
        PatternId=types.SimpleNamespace(ValuePattern=10002,TextPattern=10014))
    snapshot = reader.read(); q = snapshot.quiz_question_controls[0]
    target = next(node for node in document.walk() if node.AutomationId == 'ueditor_0')
    def set_focus():
        focus['target'] = target
        return True
    target.SetFocus.side_effect = set_focus
    kwargs = dict(page_key=snapshot.page_key,question_key=q['key'],question_number=q['number'],identity=q['identity'])
    return reader, snapshot, target, focus, kwargs


class UEditorTextQuestionTests(unittest.TestCase):
    def test_actual_ueditor_iframe_shape_binds_sibling_blank_label(self):
        root, doc, _, _ = ueditor_tree()
        q = snapshot_from_tree(root).quiz_question_controls[0]
        self.assertTrue(q['fields_complete'])
        field = q['fields'][0]
        self.assertEqual((field['mode'],field['index'],field['automation_id']), ('ueditor',1,'ueditor_0'))
        self.assertEqual(field['label_token'],'1:label')
        self.assertEqual(field['value'],'')
        self.assertFalse(doc.children)

    def test_unknown_pattern_or_ambiguous_sibling_label_cannot_authorize_editor(self):
        for change in ('pattern','label','holder'):
            with self.subTest(change=change):
                root, doc, label, holder = ueditor_tree()
                if change == 'pattern': doc.text_pattern=False;doc.value_known=False
                elif change == 'label': label.name='普通说明'
                else: holder.automation_id='unrelated_iframeholder'
                q=snapshot_from_tree(root).quiz_question_controls[0]
                self.assertFalse(q['fields_complete'])
                self.assertEqual(bool(q['identity']), change == 'pattern')

    def test_real_textpattern_value_preserves_internal_lines_and_spaces(self):
        reader,snapshot,target,_,kwargs=ue_adapter()
        target.text_pattern.text=' 第一行\r\n第二行 \r\n'
        value=reader.read_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],**kwargs)
        self.assertEqual(value,' 第一行\r\n第二行 ')

    def test_focused_unicode_input_is_read_back_and_revokes_token_once(self):
        reader,snapshot,target,_,kwargs=ue_adapter()
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        def type_value(text, hwnd, *, focus_check):
            self.assertTrue(focus_check());self.assertEqual(hwnd,1)
            target.text_pattern.text=text+'\r\n'
            return True
        with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.replace_focused_text',side_effect=type_value) as keyboard:
            self.assertEqual(reader.set_exam_text(token,'模型正文',expected_value='',**kwargs),'模型正文')
        keyboard.assert_called_once();target.SetFocus.assert_called_once()
        self.assertEqual(reader._controls,{})

    def test_address_bar_or_other_editor_focus_does_not_receive_text(self):
        for wrong in ('address','editor'):
            with self.subTest(wrong=wrong):
                reader,snapshot,target,focus,kwargs=ue_adapter()
                if wrong=='address': other=UEControl(N(kind='EditControl',name='地址栏'))
                else: other=UEControl(N(kind='DocumentControl',role='document',automation_id='ueditor_0'))
                target.SetFocus.side_effect=lambda:focus.update(target=other) or True
                token=snapshot.quiz_question_controls[0]['fields'][0]['token']
                with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.Clicker') as clicker, patch('coursebot.windows.replace_focused_text') as keyboard:
                    with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'不应输入',expected_value='',**kwargs)
                clicker.return_value.click.assert_called_once_with(316,356)
                keyboard.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_nonfocusable_document_uses_only_verified_editor_bounds_then_checks_focus(self):
        reader,snapshot,target,focus,kwargs=ue_adapter()
        target.SetFocus.side_effect=None;target.SetFocus.return_value=False;target.IsKeyboardFocusable=False
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        def type_value(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());target.text_pattern.text=text+'\r\n';return True
        with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.Clicker') as clicker, patch('coursebot.windows.replace_focused_text',side_effect=type_value):
            clicker.return_value.click.side_effect=lambda x,y:focus.update(target=target)
            self.assertEqual(reader.set_exam_text(token,'正文',expected_value='',**kwargs),'正文')
        clicker.return_value.click.assert_called_once_with(316,356)

    def test_real_editor_shape_clicks_first_line_inset_instead_of_blank_centre(self):
        reader,snapshot,target,focus,kwargs=ue_adapter()
        reader.window=WindowInfo(1,'test','browser',0,0,2560,1528)
        target.BoundingRectangle=types.SimpleNamespace(left=430,top=1060,right=1661,bottom=1146)
        row=target.GetParentControl().GetParentControl().GetParentControl()
        label=next(node for node in row.walk() if node.Name=='第1空：')
        label.BoundingRectangle=types.SimpleNamespace(left=300,top=1060,right=420,bottom=1110)
        question=row.GetParentControl().GetParentControl()
        question.BoundingRectangle=types.SimpleNamespace(left=100,top=80,right=1800,bottom=1200)
        target.SetFocus.side_effect=lambda:True
        def type_value(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());target.text_pattern.text=text+'\r\n';return True
        with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.Clicker') as clicker, patch('coursebot.windows.replace_focused_text',side_effect=type_value):
            clicker.return_value.click.side_effect=lambda x,y:focus.update(target=target)
            self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'正文',expected_value='',**kwargs),'正文')
        clicker.return_value.click.assert_called_once_with(446,1076)

    def test_small_editor_inset_stays_strictly_inside_or_refuses_click(self):
        for box,expected in (((300,340,308,346),(304,343)),((300.2,340.2,302.2,342.2),(301,341)),((300,340,301,341),None)):
            with self.subTest(box=box):
                reader,snapshot,target,_,kwargs=ue_adapter()
                target.BoundingRectangle=types.SimpleNamespace(left=box[0],top=box[1],right=box[2],bottom=box[3])
                target.SetFocus.side_effect=lambda:True
                with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.Clicker') as clicker, patch('coursebot.windows.replace_focused_text') as keyboard:
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'正文',expected_value='',**kwargs)
                if expected is None:clicker.return_value.click.assert_not_called()
                else:
                    clicker.return_value.click.assert_called_once_with(*expected)
                    self.assertTrue(box[0]<expected[0]<box[2] and box[1]<expected[1]<box[3])
                keyboard.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_false_or_partial_unicode_input_is_pending_and_never_resent(self):
        reader,snapshot,target,_,kwargs=ue_adapter()
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.replace_focused_text',return_value=False) as keyboard:
            with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'正文',expected_value='',**kwargs)
            self.assertTrue(reader.last_action_attempted)
            with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'正文',expected_value='',**kwargs)
        keyboard.assert_called_once();self.assertEqual(reader._controls,{})

    def test_setfocus_error_or_true_without_focus_can_recover_once_with_verified_click(self):
        for condition in ('exception','no_effect'):
            with self.subTest(condition=condition):
                reader,snapshot,target,focus,kwargs=ue_adapter()
                target.SetFocus.side_effect=RuntimeError('not focusable') if condition=='exception' else lambda:True
                def type_value(text,hwnd,*,focus_check):
                    self.assertTrue(focus_check());target.text_pattern.text=text+'\r\n';return True
                with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.Clicker') as clicker, patch('coursebot.windows.replace_focused_text',side_effect=type_value):
                    clicker.return_value.click.side_effect=lambda x,y:focus.update(target=target)
                    self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'正文',expected_value='',**kwargs),'正文')
                clicker.return_value.click.assert_called_once()

    def test_text_changed_during_focus_is_preserved_without_keyboard_input(self):
        reader,snapshot,target,focus,kwargs=ue_adapter()
        def changed():
            focus['target']=target;target.text_pattern.text='用户新输入\r\n';return True
        target.SetFocus.side_effect=changed
        with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.replace_focused_text') as keyboard:
            with self.assertRaisesRegex(AccessibilityActionError,'聚焦期间内容已变化'):
                reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'正文',expected_value='',**kwargs)
        keyboard.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_readonly_editor_and_changed_foreground_never_type(self):
        for condition in ('readonly','foreground'):
            with self.subTest(condition=condition):
                reader,snapshot,target,_,kwargs=ue_adapter()
                if condition=='readonly':target.text_pattern.readonly=True
                with patch('coursebot.windows.is_foreground',return_value=condition!='foreground'), patch('coursebot.windows.replace_focused_text') as keyboard:
                    with self.assertRaises(AccessibilityActionError):reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'正文',expected_value='',**kwargs)
                keyboard.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_changed_focus_during_a_keyboard_batch_stops_without_confirmation(self):
        reader,snapshot,target,focus,kwargs=ue_adapter()
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        def incomplete(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());focus['target']=None
            self.assertFalse(focus_check());return False
        with patch('coursebot.windows.is_foreground',return_value=True), patch('coursebot.windows.replace_focused_text',side_effect=incomplete) as keyboard:
            with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'正文',expected_value='',**kwargs)
        keyboard.assert_called_once();self.assertTrue(reader.last_action_attempted)


def visual_adapter(value=''):
    reader, first, target, focus, _ = ue_adapter()
    identity=first.quiz_question_controls[0]['identity']
    target.text_pattern=None
    target.IsKeyboardFocusable=None
    state={'value':value}
    callback=Mock(side_effect=lambda bounds:state['value'])
    reader.set_text_value_reader(callback)
    snapshot=reader.read();q=snapshot.quiz_question_controls[0]
    kwargs=dict(page_key=snapshot.page_key,question_key=q['key'],question_number=q['number'],identity=q['identity'])
    return reader,snapshot,target,focus,kwargs,state,callback,identity


class VisualUEditorTextQuestionTests(unittest.TestCase):
    def test_visual_target_outside_single_line_64_character_contract_is_rejected_before_focus(self):
        for text in ('字'*65,'第一行\n第二行','第一行\r第二行','正文\t内容'):
            with self.subTest(text=repr(text)):
                reader,snapshot,target,_,kwargs,_,_,_=visual_adapter()
                token=snapshot.quiz_question_controls[0]['fields'][0]['token']
                with patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text') as typed:
                    with self.assertRaisesRegex(AccessibilityActionError,'64字符内单行'):
                        reader.set_exam_text(token,text,expected_value='',**kwargs)
                target.SetFocus.assert_not_called();clicker.assert_not_called();typed.assert_not_called()
                self.assertFalse(reader.last_action_attempted)

    def test_visual_64_character_boundary_and_native_long_multiline_targets_remain_supported(self):
        reader,snapshot,_,_,kwargs,state,_,_=visual_adapter()
        token=snapshot.quiz_question_controls[0]['fields'][0]['token'];text='字'*64
        def type_visual(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());state['value']=text;return True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.replace_focused_text',side_effect=type_visual):
            self.assertEqual(reader.set_exam_text(token,text,expected_value='',**kwargs),text)
        reader,snapshot,target,_,kwargs=adapter();text='长'*65+'\n第二行\t原生文本'
        with patch('coursebot.windows.is_foreground',return_value=True):
            self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],text,expected_value='',**kwargs),text)
        target.pattern.SetValue.assert_called_once_with(text,waitTime=.1)

    def test_callback_confirms_actual_empty_editor_in_physical_screen_bounds(self):
        reader,snapshot,_,_,kwargs,_,callback,_=visual_adapter()
        q=snapshot.quiz_question_controls[0];field=q['fields'][0]
        self.assertTrue(q['fields_complete']);self.assertEqual(field['mode'],'ueditor_visual')
        self.assertTrue(field['value_known']);self.assertEqual(field['value'],'')
        callback.assert_called_once_with((300.0,340.0,1000.0,420.0))
        self.assertEqual(reader.read_exam_text(field['token'],**kwargs),'')
        self.assertEqual(callback.call_count,2)

    def test_identity_does_not_change_with_native_or_visual_read_mode_or_value(self):
        reader,snapshot,_,_,_,state,_,native_identity=visual_adapter()
        self.assertEqual(snapshot.quiz_question_controls[0]['identity'],native_identity)
        state['value']='实际可见值'
        reread=reader.read().quiz_question_controls[0]
        self.assertEqual(reread['identity'],native_identity)
        self.assertEqual(reread['fields'][0]['value'],'实际可见值')

    def test_none_exception_or_nonstring_callback_does_not_mean_empty(self):
        for value in (None,False,[],42):
            with self.subTest(value=value):
                reader,snapshot,_,_,_,_,callback,_=visual_adapter(value)
                q=snapshot.quiz_question_controls[0]
                self.assertFalse(q['fields_complete']);self.assertEqual(q['fields'][0]['mode'],'ueditor')
                self.assertFalse(q['fields'][0]['value_known']);self.assertEqual(reader._exam_text_fields,{})
                callback.assert_called_once()
        reader,_,_,_,_,_,callback,_=visual_adapter()
        callback.side_effect=RuntimeError('screenshot unavailable')
        self.assertFalse(reader.read().quiz_question_controls[0]['fields_complete'])

    def test_unrelated_document_or_missing_blank_label_cannot_use_visual_reader(self):
        for condition in ('shell','label','document'):
            with self.subTest(condition=condition):
                reader,_,target,_,_,_,callback,_=visual_adapter()
                if condition=='shell':target.parent.AutomationId='unrelated_holder'
                elif condition=='label':
                    next(c for c in reader._auto.ControlFromHandle(1).GetChildren()[0].walk() if c.Name=='第1空：').Name='普通说明'
                else:target.AutomationId='ordinary-document'
                callback.reset_mock()
                q=reader.read().quiz_question_controls[0]
                self.assertFalse(q['fields_complete']);self.assertEqual(q['identity'],'')
                callback.assert_not_called()

    def test_unknown_focusable_property_requires_actual_same_editor_focus_before_typing(self):
        reader,snapshot,target,_,kwargs,state,callback,_=visual_adapter()
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        self.assertIsNone(snapshot.quiz_question_controls[0]['fields'][0]['focusable'])
        def keyboard(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());state['value']=text;return True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
            self.assertEqual(reader.set_exam_text(token,'模型文字',expected_value='',**kwargs),'模型文字')
        typed.assert_called_once();target.SetFocus.assert_called_once();self.assertEqual(reader._controls,{})
        self.assertGreaterEqual(callback.call_count,4)

    def test_visual_preflight_or_posttyping_unknown_is_never_retyped(self):
        for phase in ('before','after'):
            with self.subTest(phase=phase):
                reader,snapshot,_,_,kwargs,state,_,_=visual_adapter()
                token=snapshot.quiz_question_controls[0]['fields'][0]['token']
                if phase=='before':state['value']=None
                def keyboard(text,hwnd,*,focus_check):state['value']=None;return True
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
                    with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'模型文字',expected_value='',**kwargs)
                    self.assertEqual(reader.last_action_attempted,phase=='after')
                    if phase=='after':
                        with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'模型文字',expected_value='',**kwargs)
                self.assertEqual(typed.call_count,int(phase=='after'))

    def test_explicit_readonly_or_wrong_focus_blocks_visual_keyboard(self):
        for condition in ('readonly','focus'):
            with self.subTest(condition=condition):
                reader,snapshot,target,focus,kwargs,_,_,_=visual_adapter()
                token=snapshot.quiz_question_controls[0]['fields'][0]['token']
                if condition=='readonly':reader._exam_text_fields[token]['read_only']=True
                else:target.SetFocus.side_effect=lambda:focus.update(target=UEControl(N(kind='EditControl',name='地址栏'))) or True
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.Clicker'),patch('coursebot.windows.replace_focused_text') as typed:
                    with self.assertRaises(AccessibilityActionError):reader.set_exam_text(token,'模型文字',expected_value='',**kwargs)
                typed.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_regular_valuepattern_or_readable_textpattern_does_not_invoke_visual_callback(self):
        reader,_,_,_,_=adapter();callback=Mock(return_value='不应使用')
        reader.set_text_value_reader(callback);self.assertTrue(reader.read().quiz_question_controls[0]['fields_complete'])
        callback.assert_not_called()
        reader,_,_,_,_=ue_adapter();reader.set_text_value_reader(callback)
        self.assertEqual(reader.read().quiz_question_controls[0]['fields'][0]['mode'],'ueditor')
        callback.assert_not_called()

    def test_visual_render_delay_is_reread_up_to_three_times_without_another_input(self):
        reader,snapshot,_,_,kwargs,state,callback,_=visual_adapter()
        state['sent']=False;state['after_reads']=0
        def read(bounds):
            if state['sent']:
                state['after_reads']+=1
                return '模型文字' if state['after_reads']==3 else ''
            return ''
        callback.side_effect=read
        def keyboard(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());state['sent']=True;return True
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
            self.assertEqual(reader.set_exam_text(token,'模型文字',expected_value='',**kwargs),'模型文字')
        self.assertEqual(state['after_reads'],3);typed.assert_called_once()


class NativeCaretEditorFocusTests(unittest.TestCase):
    def adapter(self):
        reader,_,target,focus,_,state,_,_=visual_adapter()
        course=target
        while course.GetParentControl() is not None:course=course.GetParentControl()
        course.AutomationId='RootWebArea'
        course.BoundingRectangle=types.SimpleNamespace(left=0,top=0,right=1400,bottom=900)
        snapshot=reader.read();q=snapshot.quiz_question_controls[0]
        kwargs=dict(page_key=snapshot.page_key,question_key=q['key'],question_number=q['number'],identity=q['identity'])
        focus['target']=course;target.SetFocus.side_effect=lambda:True
        caret=dict(hwnd=1,foreground_hwnd=1,thread_id=10,process_id=20,flags=1,
            hwnd_focus=11,hwnd_active=1,hwnd_caret=11,focus_root=1,active_root=1,caret_root=1,
            rect=(316,356,318,380),client_rect=(0,0,2,24))
        return reader,snapshot,target,focus,kwargs,state,course,caret

    def test_exact_course_root_and_live_native_caret_authorize_only_same_editor(self):
        reader,snapshot,_,_,kwargs,state,_,caret=self.adapter()
        def keyboard(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());self.assertTrue(focus_check())
            state['value']=text;return True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=caret) as native,patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
            self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs),'模型文字')
        typed.assert_called_once();clicker.assert_not_called();self.assertGreaterEqual(native.call_count,4)
        proof=reader.last_text_diagnostic['caret_proof']
        self.assertTrue(proof['accepted']);self.assertEqual(proof['snapshot']['rect'],[316,356,318,380])
        self.assertNotIn('模型文字',json.dumps(proof,ensure_ascii=False))

    def test_inactive_neighbor_wrong_root_or_spoofed_course_never_types(self):
        for attack in ('absent','inactive','neighbor','wrong_owner','wide','foreign_course','viewport','editor_runtime'):
            with self.subTest(attack=attack):
                reader,snapshot,target,focus,kwargs,_,course,caret=self.adapter()
                strict=caret
                if attack=='absent':strict=None
                elif attack=='inactive':caret['flags']=0
                elif attack=='neighbor':caret['rect']=(1020,356,1022,380)
                elif attack=='wrong_owner':caret['caret_root']=2
                elif attack=='wide':caret['rect']=(316,356,340,380)
                elif attack=='foreign_course':
                    other=UEControl(N(kind='DocumentControl',automation_id='RootWebArea',bounds=(0,0,1400,900)))
                    focus['target']=other
                elif attack=='viewport':course.BoundingRectangle.bottom=901
                else:target.GetRuntimeId=Mock(return_value=[42,9999])
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=strict),patch('coursebot.windows.raw_native_caret_snapshot',return_value=dict(caret,flags=0)),patch('coursebot.windows.Clicker'),patch('coursebot.windows.replace_focused_text') as typed:
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'不应输入',expected_value='',**kwargs)
                typed.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_native_caret_or_window_race_stops_next_keyboard_chunk_without_resend(self):
        for race in ('neighbor','foreground','live_stem'):
            with self.subTest(race=race):
                reader,snapshot,target,_,kwargs,_,course,caret=self.adapter();front={'value':True}
                def keyboard(text,hwnd,*,focus_check):
                    self.assertTrue(focus_check())
                    if race=='neighbor':caret['rect']=(1020,356,1022,380)
                    elif race=='foreground':front['value']=False
                    else:
                        stem=next(node for node in course.walk() if node.Name=='实际题干：请填写正文中的空白。')
                        stem.Name='另一题的实际题干'
                    self.assertFalse(focus_check());return False
                with patch('coursebot.windows.is_foreground',side_effect=lambda hwnd:front['value']),patch('coursebot.windows.native_caret_snapshot',side_effect=lambda hwnd:dict(caret)),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs)
                typed.assert_called_once();self.assertTrue(reader.last_action_attempted)
                self.assertEqual(reader._controls,{})

    def test_active_textpattern2_range_must_belong_to_same_editor_and_fit_its_bounds(self):
        for scenario in ('valid','inactive','foreign_owner','outside','empty','wide'):
            with self.subTest(scenario=scenario):
                reader,snapshot,target,_,kwargs,state,_,_=self.adapter()
                owner=target if scenario!='foreign_owner' else UEControl(N(kind='DocumentControl',role='document',automation_id='ueditor_0'))
                rect=[] if scenario=='empty' else [1020,356,0,24] if scenario=='outside' else [316,356,24,24] if scenario=='wide' else [316,356,0,24]
                text_range=types.SimpleNamespace(GetEnclosingElement=lambda:owner,GetBoundingRectangles=lambda:rect)
                pattern2=types.SimpleNamespace(pattern=types.SimpleNamespace(GetCaretRange=lambda:(scenario!='inactive',text_range)))
                original=target.GetPattern
                target.GetPattern=lambda pid:pattern2 if pid==10024 else original(pid)
                def keyboard(text,hwnd,*,focus_check):
                    self.assertTrue(focus_check());state['value']=text;return True
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
                    if scenario=='valid':
                        self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs),'模型文字')
                        clicker.assert_not_called();typed.assert_called_once()
                        self.assertEqual(reader.last_text_diagnostic['focus_proof_source'],'textpattern2')
                    else:
                        with self.assertRaises(AccessibilityActionError):
                            reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'不应输入',expected_value='',**kwargs)
                        typed.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def visual_caret_adapter(self, rect=(316,356,318,380)):
        reader,_,target,focus,_,state,course,_=self.adapter()
        callback=Mock(return_value=rect)
        reader.set_text_caret_reader(callback)
        self.assertEqual(reader._exam_text_fields,{})
        snapshot=reader.read();q=snapshot.quiz_question_controls[0]
        kwargs=dict(page_key=snapshot.page_key,question_key=q['key'],question_number=q['number'],identity=q['identity'])
        reader._auto.ControlFromPoint=Mock(return_value=target)
        return reader,snapshot,target,focus,kwargs,state,course,callback

    def test_visual_caret_requires_this_click_and_fresh_same_editor_hit_each_check(self):
        reader,snapshot,target,_,kwargs,state,_,callback=self.visual_caret_adapter()
        def keyboard(text,hwnd,*,focus_check):
            self.assertTrue(focus_check());self.assertTrue(focus_check());state['value']=text;return True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
            clicker.return_value.click.return_value=None
            self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs),'模型文字')
        clicker.return_value.click.assert_called_once_with(316,356);typed.assert_called_once()
        self.assertGreaterEqual(callback.call_count,3)
        callback.assert_called_with((300.0,340.0,1000.0,420.0))
        self.assertGreaterEqual(reader._auto.ControlFromPoint.call_count,8)
        self.assertEqual(reader.last_text_diagnostic['focus_proof_source'],'visual_caret')
        self.assertNotIn('模型文字',json.dumps(reader.last_text_diagnostic['caret_proof'],ensure_ascii=False))

    def test_exact_coarse_root_needs_this_click_and_new_nearby_blink_then_tracks_input_caret(self):
        reader,snapshot,_,_,kwargs,state,course,callback=self.visual_caret_adapter()
        reader._auto.ControlFromPoint.return_value=course
        def keyboard(text,hwnd,*,focus_check):
            self.assertTrue(focus_check())
            callback.return_value=(450,356,452,380)  # Own typing moves the insertion caret.
            self.assertTrue(focus_check())
            state['value']=text;return True
        with patch('coursebot.windows.is_foreground',return_value=True), \
                patch('coursebot.windows.native_caret_snapshot',return_value=None), \
                patch('coursebot.windows.raw_native_caret_snapshot',return_value=None), \
                patch('coursebot.windows.Clicker'), \
                patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
            self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],
                '模型文字',expected_value='',**kwargs),'模型文字')
        typed.assert_called_once()
        self.assertEqual(reader.last_text_diagnostic['caret_proof']['visual']['hit_relation'],'course_root')
        self.assertGreaterEqual(callback.call_count,3)

    def test_coarse_root_without_independent_blink_or_matching_root_cannot_type(self):
        for attack in ('no_blink','distant_caret','foreign_root','root_viewport','overlay_under_root','hit_error'):
            with self.subTest(attack=attack):
                reader,snapshot,_,_,kwargs,_,course,callback=self.visual_caret_adapter()
                reader._auto.ControlFromPoint.return_value=course
                if attack=='no_blink':callback.return_value=None
                elif attack=='distant_caret':callback.return_value=(600,356,602,380)
                elif attack=='foreign_root':
                    reader._auto.ControlFromPoint.return_value=UEControl(N(kind='DocumentControl',
                        automation_id='RootWebArea',bounds=(0,0,1400,900)))
                elif attack=='root_viewport':
                    clone=UEControl(N(kind='DocumentControl',automation_id='RootWebArea',bounds=(0,0,1401,900)))
                    clone.GetRuntimeId=course.GetRuntimeId
                    reader._auto.ControlFromPoint.return_value=clone
                elif attack=='overlay_under_root':
                    overlay=UEControl(N(kind='ButtonControl',bounds=(300,340,1000,420)));overlay.parent=course
                    reader._auto.ControlFromPoint.return_value=overlay
                else:reader._auto.ControlFromPoint.side_effect=RuntimeError('unavailable')
                with patch('coursebot.windows.is_foreground',return_value=True), \
                        patch('coursebot.windows.native_caret_snapshot',return_value=None), \
                        patch('coursebot.windows.raw_native_caret_snapshot',return_value=None), \
                        patch('coursebot.windows.Clicker'),patch('coursebot.windows.replace_focused_text') as typed:
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],
                            '不应输入',expected_value='',**kwargs)
                typed.assert_not_called()

    def test_visual_caret_does_not_authorize_root_neighbor_overlay_or_unknown_click(self):
        for attack in ('before_root','after_neighbor','overlay','unknown_caret','outside','false_click'):
            with self.subTest(attack=attack):
                reader,snapshot,target,_,kwargs,_,course,callback=self.visual_caret_adapter()
                other=UEControl(N(kind='DocumentControl',automation_id='ueditor_0',bounds=(300,340,1000,420)))
                overlay=UEControl(N(kind='ButtonControl',bounds=(300,340,1000,420)));overlay.parent=target
                if attack=='before_root':reader._auto.ControlFromPoint.side_effect=[course,target]
                elif attack=='after_neighbor':reader._auto.ControlFromPoint.side_effect=[target,other]
                elif attack=='overlay':reader._auto.ControlFromPoint.return_value=overlay
                elif attack=='unknown_caret':callback.return_value=None
                elif attack=='outside':callback.return_value=(1020,356,1022,380)
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text') as typed:
                    clicker.return_value.click.return_value=False if attack=='false_click' else None
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'不应输入',expected_value='',**kwargs)
                typed.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_visual_caret_proof_is_rebuilt_after_each_input_chunk_and_never_reused(self):
        for race in ('hit','caret','foreground','viewport','stem'):
            with self.subTest(race=race):
                reader,snapshot,target,_,kwargs,_,course,callback=self.visual_caret_adapter();front={'value':True}
                def keyboard(text,hwnd,*,focus_check):
                    self.assertTrue(focus_check())
                    if race=='hit':reader._auto.ControlFromPoint.return_value=course
                    elif race=='caret':callback.return_value=None
                    elif race=='foreground':front['value']=False
                    elif race=='viewport':course.BoundingRectangle.bottom=901
                    else:next(node for node in course.walk() if node.Name=='实际题干：请填写正文中的空白。').Name='另一题干'
                    self.assertFalse(focus_check());return False
                with patch('coursebot.windows.is_foreground',side_effect=lambda hwnd:front['value']),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
                    clicker.return_value.click.return_value=None
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs)
                typed.assert_called_once();self.assertTrue(reader.last_action_attempted)
                self.assertEqual(reader._controls,{})

    def container_caret_adapter(self, kind='ListControl'):
        reader,_,target,focus,_,state,course,callback=self.visual_caret_adapter((434,1064,436,1090))
        reader.window=WindowInfo(1,'test','browser',0,0,2560,1528)
        course.BoundingRectangle=types.SimpleNamespace(left=113,top=159,right=2555,bottom=1523)
        target.BoundingRectangle=types.SimpleNamespace(left=430,top=1060,right=1661,bottom=1146)
        row=target.GetParentControl().GetParentControl().GetParentControl()
        container=row.GetParentControl();container.ControlTypeName=kind
        container.BoundingRectangle=types.SimpleNamespace(left=324,top=1041,right=1684,bottom=1162)
        label=next(node for node in row.walk() if node.Name=='第1空：')
        label.BoundingRectangle=types.SimpleNamespace(left=324,top=1060,right=420,bottom=1110)
        question=container.GetParentControl()
        question.BoundingRectangle=types.SimpleNamespace(left=100,top=80,right=1800,bottom=1200)
        snapshot=reader.read();q=snapshot.quiz_question_controls[0]
        kwargs=dict(page_key=snapshot.page_key,question_key=q['key'],question_number=q['number'],identity=q['identity'])
        reader._auto.ControlFromPoint=Mock(return_value=container)
        return reader,snapshot,target,kwargs,state,course,callback,container

    def test_actual_answer_container_requires_real_ancestry_unique_editor_and_independent_blink(self):
        for kind in ('ListControl','GroupControl','PaneControl','CustomControl'):
            with self.subTest(kind=kind):
                reader,snapshot,_,kwargs,state,_,callback,_=self.container_caret_adapter(kind)
                def keyboard(text,hwnd,*,focus_check):
                    self.assertTrue(focus_check());callback.return_value=(700,1064,702,1090)
                    self.assertTrue(focus_check());state['value']=text;return True
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
                    clicker.return_value.click.return_value=None
                    self.assertEqual(reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs),'模型文字')
                clicker.return_value.click.assert_called_once_with(446,1076);typed.assert_called_once()
                self.assertEqual(reader.last_text_diagnostic['caret_proof']['visual']['hit_relation'],'editor_container')
                self.assertGreaterEqual(callback.call_count,3)

    def test_container_rectangle_alone_multieditor_crossquestion_or_unknown_blink_never_types(self):
        attacks=('foreign','second_editor','other_input','question_root','partial_bounds','wrong_window','oversize_tree','no_blink','far_blink','overlay_sibling')
        for attack in attacks:
            with self.subTest(attack=attack):
                reader,snapshot,target,kwargs,_,_,callback,container=self.container_caret_adapter()
                if attack in ('foreign','overlay_sibling'):
                    foreign=UEControl(N(kind='ListControl',bounds=(324,1041,1684,1162)))
                    if attack=='overlay_sibling':foreign.parent=container.GetParentControl()
                    reader._auto.ControlFromPoint.return_value=foreign
                elif attack in ('second_editor','other_input'):
                    child=UEControl(N(kind='DocumentControl' if attack=='second_editor' else 'EditControl',
                        role='document' if attack=='second_editor' else 'textbox',automation_id='ueditor_99' if attack=='second_editor' else 'another-input',bounds=(430,1060,1661,1146)))
                    child.parent=container;container.children.append(child)
                elif attack=='question_root':
                    container.GetParentControl().ControlTypeName='GroupControl'
                    reader._auto.ControlFromPoint.return_value=container.GetParentControl()
                elif attack=='partial_bounds':container.BoundingRectangle.right=1650
                elif attack=='wrong_window':container.owner_hwnd=2
                elif attack=='oversize_tree':
                    for _ in range(301):
                        child=UEControl(N(kind='TextControl'));child.parent=container;container.children.append(child)
                elif attack=='no_blink':callback.return_value=None
                else:callback.return_value=(700,1064,702,1090)
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text') as typed:
                    clicker.return_value.click.return_value=None
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'不应输入',expected_value='',**kwargs)
                typed.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_container_identity_and_bounds_are_checked_after_click_and_every_keyboard_chunk(self):
        for phase in ('after_click','chunk_bounds','chunk_runtime','chunk_second_editor'):
            with self.subTest(phase=phase):
                reader,snapshot,_,kwargs,_,_,_,container=self.container_caret_adapter()
                def changed():
                    if phase=='chunk_runtime':container.GetRuntimeId=Mock(return_value=[42,900001])
                    elif phase=='chunk_second_editor':
                        extra=UEControl(N(kind='DocumentControl',role='document',automation_id='ueditor_99',bounds=(430,1060,1661,1146)))
                        extra.parent=container;container.children.append(extra)
                    else:container.BoundingRectangle.right+=1
                def keyboard(text,hwnd,*,focus_check):
                    self.assertTrue(focus_check());changed();self.assertFalse(focus_check());return False
                with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.native_caret_snapshot',return_value=None),patch('coursebot.windows.raw_native_caret_snapshot',return_value=None),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text',side_effect=keyboard) as typed:
                    clicker.return_value.click.side_effect=(lambda x,y:changed()) if phase=='after_click' else lambda x,y:None
                    with self.assertRaises(AccessibilityActionError):
                        reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'模型文字',expected_value='',**kwargs)
                if phase=='after_click':typed.assert_not_called();self.assertFalse(reader.last_action_attempted)
                else:typed.assert_called_once();self.assertTrue(reader.last_action_attempted)


class NativeTextFocusDiagnosticTests(unittest.TestCase):
    def test_probe_keeps_before_diagnostic_when_original_top_window_gate_fails(self):
        reader,snapshot,target,_,kwargs,_,_,_=visual_adapter()
        target.owner_hwnd=2
        token=snapshot.quiz_question_controls[0]['fields'][0]['token']
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text') as typed:
            data=reader.inspect_exam_text_focus(token,**kwargs)
        self.assertFalse(data['success']);self.assertFalse(data['keyboard_sent'])
        self.assertEqual(data['expected_hwnd'],1)
        self.assertEqual(data['stages'][0]['top']['native_hwnd'],2)
        self.assertEqual(data['error']['code'],'window_or_foreground_changed')
        self.assertEqual(data['phase'],'validate_window')
        target.SetFocus.assert_not_called();clicker.assert_not_called();typed.assert_not_called()

    def test_probe_verifies_focus_without_typing_or_counting_an_input(self):
        reader,snapshot,target,_,kwargs,_,_,_=visual_adapter()
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.replace_focused_text') as typed:
            data=reader.inspect_exam_text_focus(snapshot.quiz_question_controls[0]['fields'][0]['token'],**kwargs)
        self.assertTrue(data['success']);self.assertTrue(data['inspection_only'])
        self.assertFalse(data['keyboard_attempted']);self.assertFalse(data['keyboard_sent'])
        self.assertEqual([step['stage'] for step in data['stages']],['before','after_set_focus','focus_verified'])
        typed.assert_not_called();self.assertFalse(reader.last_action_attempted)
        self.assertEqual(reader._controls,{})

    def test_focused_pane_descendant_already_proves_target_document_through_parent_chain(self):
        reader,snapshot,target,focus,kwargs,_,_,_=visual_adapter()
        pane=UEControl(N(kind='PaneControl',automation_id='editor-body'));pane.parent=target
        target.SetFocus.side_effect=lambda:focus.update(target=pane) or True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.replace_focused_text') as typed:
            data=reader.inspect_exam_text_focus(snapshot.quiz_question_controls[0]['fields'][0]['token'],**kwargs)
        self.assertTrue(data['success']);typed.assert_not_called()
        self.assertEqual(data['stages'][-1]['focus_ancestors'][0]['kind'],'PaneControl')
        self.assertEqual(data['stages'][-1]['focus_ancestors'][1]['automation_id'],'ueditor_0')

    def test_click_exception_diagnostic_does_not_expose_arbitrary_error_text(self):
        reader,snapshot,target,_,kwargs,_,_,_=visual_adapter()
        target.SetFocus.side_effect=lambda:True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text') as typed:
            clicker.return_value.click.side_effect=RuntimeError('https://private.example/?token=hidden private-answer')
            clicker.return_value.last_error='https://private.example/?token=hidden'
            clicker.return_value.last_method='SetCursorPos+SendInput'
            data=reader.inspect_exam_text_focus(snapshot.quiz_question_controls[0]['fields'][0]['token'],**kwargs)
        self.assertFalse(data['success']);self.assertTrue(data['clicker']['attempted'])
        self.assertFalse(data['clicker']['returned_normally']);self.assertEqual(data['clicker']['error_type'],'RuntimeError')
        self.assertEqual(data['clicker']['last_error'],'present-unclassified')
        self.assertNotIn('private.example',json.dumps(data));self.assertNotIn('private-answer',json.dumps(data))
        typed.assert_not_called()

    def test_explicit_false_click_is_recorded_and_never_sends_keyboard(self):
        reader,snapshot,target,focus,kwargs,_,_,_=visual_adapter();target.SetFocus.side_effect=lambda:True
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows.Clicker') as clicker,patch('coursebot.windows.replace_focused_text') as typed:
            clicker.return_value.click.side_effect=lambda x,y:focus.update(target=target) or False
            data=reader.inspect_exam_text_focus(snapshot.quiz_question_controls[0]['fields'][0]['token'],**kwargs)
        self.assertFalse(data['success']);self.assertIs(data['clicker']['returned'],False)
        typed.assert_not_called();self.assertFalse(reader.last_action_attempted)

    def test_write_failure_attaches_serializable_nontext_diagnostic(self):
        reader,snapshot,target,_,kwargs,_,_,_=visual_adapter();target.owner_hwnd=2
        with patch('coursebot.windows.is_foreground',return_value=True):
            with self.assertRaises(AccessibilityActionError) as captured:
                reader.set_exam_text(snapshot.quiz_question_controls[0]['fields'][0]['token'],'私密答案不应导出',expected_value='',**kwargs)
        diagnostic=captured.exception.diagnostic
        self.assertEqual(diagnostic,reader.last_text_diagnostic)
        data=json.dumps(diagnostic,ensure_ascii=False)
        self.assertNotIn('私密答案',data);self.assertNotIn('private',data);self.assertNotIn('实际题干',data)
        self.assertNotIn('value',diagnostic['stages'][0]['target'])
        self.assertFalse(diagnostic['keyboard_sent'])


if __name__ == '__main__': unittest.main()
