"""Win32 caret 机械快照；所有 API 均模拟，不访问桌面或发送输入。"""
import ctypes
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from coursebot import windows


TARGET = 0x100001101 if ctypes.sizeof(ctypes.c_void_p) == 8 else 0x1101
CHILD = TARGET+1
OTHER = TARGET+10


class FakeUser32:
    def __init__(self):
        self.valid = {TARGET, CHILD, OTHER}
        self.hidden = set(); self.iconic = set()
        self.children = {CHILD}; self.roots = {TARGET: TARGET, CHILD: TARGET, OTHER: OTHER}
        self.ids = {TARGET: (70, 700), CHILD: (70, 700), OTHER: (80, 800)}
        self.origins = {TARGET: (100, 120), CHILD: (130, 170), OTHER: (2000, 200)}
        self.sizes = {TARGET: (1600, 1000), CHILD: (1000, 700), OTHER: (500, 500)}
        self.foregrounds = [TARGET]
        self.states = [dict(flags=1, hwndActive=TARGET, hwndFocus=CHILD, hwndCaret=CHILD,
                            hwndCapture=0, hwndMenuOwner=0, hwndMoveSize=0, rect=(40, 50, 41, 74))]
        self.gui_calls = []; self.convert_calls = []; self.identity_calls = []
        self.fail_gui = set(); self.fail_convert = set(); self.fail_client = set()
        self.bad_cbsize = False; self.identity_hook = None; self.convert_hook = None; self.gui_hook = None
        self.physical = False; self.context_entries = 0

    def SetThreadDpiAwarenessContext(self, context):
        value = getattr(context, 'value', context)
        if value in (-4, ctypes.c_void_p(-4).value):
            self.context_entries += 1; self.physical = True
            return 1234
        assert value == 1234
        self.physical = False
        return ctypes.c_void_p(-4).value

    def GetSystemMetrics(self, index):
        assert self.physical
        return {76:-1920,77:-120,78:6400,79:2400}[index]

    def IsWindow(self, hwnd): return hwnd in self.valid
    def IsWindowVisible(self, hwnd): return hwnd not in self.hidden
    def IsIconic(self, hwnd): return hwnd in self.iconic
    def IsChild(self, parent, child): return parent == TARGET and child in self.children
    def GetAncestor(self, hwnd, flag):
        assert flag == windows.GA_ROOT
        return self.roots.get(hwnd, 0)

    def GetForegroundWindow(self):
        return self.foregrounds.pop(0) if len(self.foregrounds) > 1 else self.foregrounds[0]

    def GetWindowThreadProcessId(self, hwnd, output):
        self.identity_calls.append(hwnd)
        if self.identity_hook: self.identity_hook(self, len(self.identity_calls), hwnd)
        thread, process = self.ids.get(hwnd, (0, 0))
        ctypes.cast(output, ctypes.POINTER(windows.wintypes.DWORD)).contents.value = process
        return thread

    def GetGUIThreadInfo(self, thread, output):
        assert self.physical
        self.gui_calls.append(thread)
        if self.gui_hook: self.gui_hook(self, len(self.gui_calls))
        if len(self.gui_calls) in self.fail_gui: return 0
        info = ctypes.cast(output, ctypes.POINTER(windows.GUITHREADINFO)).contents
        assert info.cbSize == ctypes.sizeof(windows.GUITHREADINFO)
        state = self.states[min(len(self.gui_calls)-1, len(self.states)-1)]
        for name, value in state.items():
            if name == 'rect':
                for key, number in zip(('left','top','right','bottom'), value):
                    setattr(info.rcCaret, key, number)
            else: setattr(info, name, value)
        if self.bad_cbsize: info.cbSize = 0
        return 1

    def GetClientRect(self, hwnd, output):
        assert self.physical
        if hwnd in self.fail_client: return 0
        rect = ctypes.cast(output, ctypes.POINTER(windows.wintypes.RECT)).contents
        rect.left = rect.top = 0; rect.right, rect.bottom = self.sizes[hwnd]
        return 1

    def ClientToScreen(self, hwnd, output):
        assert self.physical
        point = ctypes.cast(output, ctypes.POINTER(windows.wintypes.POINT)).contents
        self.convert_calls.append((hwnd, point.x, point.y))
        if self.convert_hook: self.convert_hook(self, len(self.convert_calls), hwnd)
        if len(self.convert_calls) in self.fail_convert: return 0
        x, y = self.origins[hwnd]; point.x += x; point.y += y
        return 1


class NativeCaretTests(unittest.TestCase):
    def setUp(self):
        self.native_api = windows._caret_user32
        self.api = FakeUser32()
        self.patches = [patch.object(windows, '_caret_user32', self.api)]
        for mocked in self.patches: mocked.start()
        self.addCleanup(lambda: [mocked.stop() for mocked in reversed(self.patches)])

    def snapshot(self, raw=False):
        return (windows.raw_native_caret_snapshot if raw else windows.native_caret_snapshot)(TARGET)

    def test_structure_layout_matches_both_win32_and_win64_abis(self):
        for pointer, size, caret_offset, rect_offset in [(ctypes.c_uint32,48,28,32),
                                                        (ctypes.c_uint64,72,48,56)]:
            class Layout(ctypes.Structure):
                _fields_ = [(name, pointer if name.startswith('hwnd') else kind)
                            for name, kind in windows.GUITHREADINFO._fields_]
            self.assertEqual(ctypes.sizeof(Layout), size)
            self.assertEqual(Layout.hwndCaret.offset, caret_offset)
            self.assertEqual(Layout.rcCaret.offset, rect_offset)
        self.assertEqual(ctypes.sizeof(windows.GUITHREADINFO),
                         72 if ctypes.sizeof(ctypes.c_void_p) == 8 else 48)

    def test_native_declarations_preserve_handle_width_and_output_pointer_types(self):
        self.assertIsNot(self.native_api, windows.user32)
        self.assertIsNot(self.native_api.GetAncestor, windows.user32.GetAncestor)
        self.assertIs(self.native_api.GetForegroundWindow.restype, windows.wintypes.HWND)
        self.assertIs(self.native_api.GetAncestor.restype, windows.wintypes.HWND)
        self.assertEqual(self.native_api.GetGUIThreadInfo.argtypes,
                         [windows.wintypes.DWORD, ctypes.POINTER(windows.GUITHREADINFO)])
        self.assertEqual(self.native_api.ClientToScreen.argtypes,
                         [windows.wintypes.HWND, ctypes.POINTER(windows.wintypes.POINT)])

    def test_stable_visible_child_caret_returns_only_mechanical_data_in_physical_space(self):
        result = self.snapshot()
        self.assertEqual(result['rect'], (170,220,171,244))
        self.assertEqual(result['client_rect'], (40,50,41,74))
        self.assertEqual(result['hwnd_focus'], CHILD); self.assertEqual(result['hwnd_caret'], CHILD)
        self.assertEqual(result['hwnd_active'], TARGET)
        self.assertEqual([result[name] for name in ('hwnd','focus_root','active_root','caret_root')], [TARGET]*4)
        self.assertEqual(result['flags'], 1); self.assertEqual(result['thread_id'],70)
        self.assertEqual(self.api.gui_calls, [70,70])
        self.assertEqual(self.api.convert_calls[:2], [(CHILD,40,50),(CHILD,41,74)])
        self.assertEqual(self.api.context_entries, 1); self.assertFalse(self.api.physical)
        self.assertTrue(all(isinstance(v, (int, tuple)) for v in result.values()))

    def test_target_itself_can_own_focus_and_caret(self):
        self.api.states[0].update(hwndFocus=TARGET, hwndCaret=TARGET)
        self.assertEqual(self.snapshot()['rect'], (140,170,141,194))

    def test_actual_foreground_child_thread_is_queried_without_guessing_parent_thread(self):
        self.api.foregrounds = [CHILD]; self.api.ids[CHILD] = (71,700)
        result = self.snapshot()
        self.assertEqual(result['foreground_hwnd'],CHILD)
        self.assertEqual(result['thread_id'],71)
        self.assertEqual(self.api.gui_calls,[71,71])

    def test_zero_width_is_one_pixel_and_negative_physical_desktop_coordinates_are_valid(self):
        self.api.states[0]['rect'] = (40,50,40,74)
        self.api.origins[TARGET] = (-1500,-60); self.api.origins[CHILD] = (-1470,-10)
        result = self.snapshot()
        self.assertEqual(result['rect'], (-1430,40,-1429,64))
        self.assertEqual(result['client_rect'], (40,50,40,74))

    def test_hidden_caret_is_diagnostic_only_never_strict_focus(self):
        self.api.states[0]['flags'] = 0
        self.assertIsNone(self.snapshot())
        result = self.snapshot(raw=True)
        self.assertIsNotNone(result); self.assertEqual(result['flags'],0)
        self.assertEqual(result['caret_root'],TARGET)

    def test_menu_move_capture_and_unknown_flags_are_rejected_in_both_interfaces(self):
        for changes in [dict(flags=3),dict(flags=5),dict(flags=9),dict(flags=17),dict(flags=0x8000),
                        dict(hwndCapture=CHILD),dict(hwndMenuOwner=CHILD),dict(hwndMoveSize=TARGET)]:
            original = self.api.states[0].copy(); self.api.states[0].update(changes)
            with self.subTest(changes=changes):
                self.assertIsNone(self.snapshot()); self.assertIsNone(self.snapshot(raw=True))
            self.api.states[0] = original

    def test_invalid_or_foreign_active_focus_and_caret_handles_are_not_borrowed(self):
        for name in ('hwndActive','hwndFocus','hwndCaret'):
            original = self.api.states[0][name]
            for value in (0, OTHER, TARGET+100):
                self.api.states[0][name] = value
                with self.subTest(name=name,value=value): self.assertIsNone(self.snapshot())
            self.api.states[0][name] = original

    def test_same_process_or_fake_root_does_not_replace_real_win32_child_relationship(self):
        self.api.ids[OTHER] = self.api.ids[TARGET]; self.api.roots[OTHER] = TARGET
        self.api.states[0]['hwndCaret'] = OTHER
        self.assertIsNone(self.snapshot())
        self.api.states[0]['hwndCaret'] = CHILD; self.api.roots[CHILD] = OTHER
        self.assertIsNone(self.snapshot())

    def test_target_must_be_the_visible_nonminimized_foreground_root(self):
        for changes in ('hidden_target','hidden_child','minimized_target','minimized_child','wrong_foreground','not_root'):
            with self.subTest(changes=changes):
                if changes == 'hidden_target': self.api.hidden.add(TARGET)
                elif changes == 'hidden_child': self.api.hidden.add(CHILD)
                elif changes == 'minimized_target': self.api.iconic.add(TARGET)
                elif changes == 'minimized_child': self.api.iconic.add(CHILD)
                elif changes == 'wrong_foreground': self.api.foregrounds = [OTHER]
                else: self.api.roots[TARGET] = OTHER
                self.assertIsNone(self.snapshot())
                self.api.hidden.clear(); self.api.iconic.clear(); self.api.foregrounds = [TARGET]
                self.api.roots[TARGET] = TARGET

    def test_invalid_input_process_thread_struct_and_api_failures_are_unknown(self):
        for target in (0,-1,None,True,'123',1 << (ctypes.sizeof(ctypes.c_void_p)*8)):
            self.assertIsNone(windows.native_caret_snapshot(target))
        self.api.ids[TARGET] = (0,700); self.assertIsNone(self.snapshot())
        self.api.ids[TARGET] = (70,0); self.assertIsNone(self.snapshot())
        self.api.ids[TARGET] = (70,700); self.api.bad_cbsize = True
        self.assertIsNone(self.snapshot()); self.api.bad_cbsize = False
        for failure in (1,2):
            self.api.gui_calls.clear(); self.api.fail_gui = {failure}
            self.assertIsNone(self.snapshot())
        self.api.fail_gui.clear()
        with patch.object(self.api,'GetGUIThreadInfo',side_effect=OSError('API unavailable')):
            self.assertIsNone(self.snapshot())
        self.assertFalse(self.api.physical)

    def test_invalid_or_outside_client_and_desktop_rectangles_are_rejected(self):
        for rect in [(40,50,39,74),(40,50,41,50),(-1,50,0,74),(999,50,1001,74),(40,699,41,701)]:
            self.api.states[0]['rect'] = rect
            with self.subTest(rect=rect): self.assertIsNone(self.snapshot())
        self.api.states[0]['rect'] = (40,50,41,74); self.api.origins[CHILD] = (2000,170)
        self.assertIsNone(self.snapshot())
        self.api.origins[CHILD] = (7000,170)
        self.assertIsNone(self.snapshot())

    def test_conversion_or_client_api_failure_at_every_stage_is_unknown(self):
        for call in range(1,7):
            self.api.convert_calls.clear(); self.api.fail_convert = {call}
            with self.subTest(call=call): self.assertIsNone(self.snapshot())
        self.api.fail_convert.clear()
        for handle in (CHILD,TARGET):
            self.api.fail_client = {handle}; self.assertIsNone(self.snapshot())

    def test_foreground_loss_before_or_after_second_gui_read_is_rejected(self):
        for sequence in ([TARGET,OTHER],[TARGET,TARGET,OTHER]):
            self.api.foregrounds = list(sequence)
            with self.subTest(sequence=sequence): self.assertIsNone(self.snapshot())

    def test_focus_caret_flags_or_rect_change_between_gui_snapshots_is_rejected(self):
        for change in [dict(hwndFocus=TARGET),dict(hwndCaret=TARGET),dict(flags=0),dict(rect=(41,50,42,74))]:
            self.api.gui_calls.clear(); self.api.states = [self.api.states[0], {**self.api.states[0], **change}]
            with self.subTest(change=change): self.assertIsNone(self.snapshot())

    def test_thread_process_or_handle_identity_change_is_rejected(self):
        def change_ids(api, count, hwnd):
            if count >= 6: api.ids[TARGET] = (71,701)
        self.api.identity_hook = change_ids
        self.assertIsNone(self.snapshot())

    def test_owner_disappears_during_second_gui_read_is_rejected(self):
        self.api.gui_hook = lambda api,count: api.valid.discard(CHILD) if count == 2 else None
        self.assertIsNone(self.snapshot())

    def test_owner_movement_during_conversion_or_final_geometry_read_is_rejected(self):
        for trigger in (2,3,5):
            self.api.convert_calls.clear(); self.api.origins[CHILD] = (130,170)
            def move(api,count,hwnd):
                if count == trigger: api.origins[CHILD] = (140,170)
            self.api.convert_hook = move
            with self.subTest(trigger=trigger): self.assertIsNone(self.snapshot())

    def test_private_factory_does_not_change_third_party_shared_abi(self):
        names = ('GetGUIThreadInfo','GetWindowThreadProcessId','GetForegroundWindow','GetAncestor',
                 'IsWindow','IsWindowVisible','IsIconic','IsChild','GetClientRect','ClientToScreen',
                 'SetThreadDpiAwarenessContext','GetSystemMetrics')
        shared = SimpleNamespace(**{name:Mock(argtypes=[ctypes.c_void_p],restype=ctypes.c_longlong)
                                   for name in names})
        # 精确复现 uiautomation 的 signed c_int flag；纯内存 callback，不调用 Win32。
        callback = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
        shared.GetAncestor = callback(lambda handle, flag: handle)
        before = {name:(getattr(shared,name).argtypes,getattr(shared,name).restype) for name in names}
        private = SimpleNamespace(**{name:Mock() for name in names})
        with patch.object(windows,'user32',shared), \
                patch.object(windows.ctypes,'windll',SimpleNamespace(user32=shared)), \
                patch.object(windows.ctypes,'WinDLL',return_value=private) as loader:
            self.assertIs(windows._load_native_caret_api(),private)
        loader.assert_called_once_with('user32',use_last_error=True)
        for name in names:
            self.assertEqual((getattr(shared,name).argtypes,getattr(shared,name).restype),before[name])
        self.assertEqual(shared.GetAncestor(ctypes.c_void_p(TARGET),ctypes.c_int(2)),TARGET)
        self.assertEqual(private.GetAncestor.argtypes,[windows.wintypes.HWND,windows.wintypes.UINT])
        self.assertEqual(private.GetGUIThreadInfo.argtypes,
                         [windows.wintypes.DWORD,ctypes.POINTER(windows.GUITHREADINFO)])

    def test_snapshots_never_use_shared_dll_or_legacy_coordinate_helpers(self):
        class ForbiddenShared:
            def __getattr__(self, name): raise AssertionError('shared API '+name)
        with patch.object(windows,'user32',ForbiddenShared()), \
                patch.object(windows,'physical_coordinates',side_effect=AssertionError('legacy DPI')) as dpi, \
                patch.object(windows,'_client_rect_physical',side_effect=AssertionError('legacy rect')) as rect, \
                patch.object(windows,'virtual_screen',side_effect=AssertionError('legacy desktop')) as desktop:
            self.assertIsNotNone(self.snapshot())
            self.api.states[0]['flags'] = 0
            self.assertIsNotNone(self.snapshot(raw=True))
            dpi.assert_not_called(); rect.assert_not_called(); desktop.assert_not_called()

    def test_private_dll_or_dpi_failure_has_no_shared_fallback(self):
        with patch.object(windows.ctypes,'WinDLL',side_effect=OSError('unavailable')):
            self.assertIsNone(windows._load_native_caret_api())
        with patch.object(windows,'_caret_user32',None):
            self.assertIsNone(self.snapshot())
        with patch.object(self.api,'SetThreadDpiAwarenessContext',return_value=None):
            self.assertIsNone(self.snapshot())
        self.assertEqual(self.api.gui_calls,[])

    def test_private_dpi_context_is_restored_after_success_or_api_failure(self):
        original = self.api.SetThreadDpiAwarenessContext
        with patch.object(self.api,'SetThreadDpiAwarenessContext',side_effect=original) as setter:
            self.assertIsNotNone(self.snapshot())
            self.assertEqual(setter.call_count,2)
            self.assertEqual(setter.call_args.args,(1234,))
            self.api.fail_gui.add(3)
            self.assertIsNone(self.snapshot())
            self.assertEqual(setter.call_count,4)
        self.assertFalse(self.api.physical)

    def test_private_dpi_restore_failure_returns_unknown(self):
        original = self.api.SetThreadDpiAwarenessContext
        def fail_restore(context):
            return 0 if context == 1234 else original(context)
        with patch.object(self.api,'SetThreadDpiAwarenessContext',side_effect=fail_restore):
            self.assertIsNone(self.snapshot())


if __name__ == '__main__':
    unittest.main()
