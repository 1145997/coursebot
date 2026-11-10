"""键盘输入仅向持续确认的焦点发送Unicode，不借剪贴板或快捷键正文。"""
import unittest
from unittest.mock import patch

from coursebot.windows import replace_focused_text


class UnicodeEditorInputTests(unittest.TestCase):
    def test_unconfirmed_focus_sends_nothing(self):
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows._send_mouse_inputs') as send:
            self.assertFalse(replace_focused_text('正文',1,focus_check=lambda:False))
        send.assert_not_called()

    def test_chinese_and_supplementary_character_are_unicode_pairs_without_enter(self):
        batches=[]
        def send(items):batches.append(items);return len(items)
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows._send_mouse_inputs',side_effect=send):
            self.assertTrue(replace_focused_text('正文😀',1,focus_check=lambda:True))
        self.assertEqual([item.ki.wVk for item in batches[0]],[0x11,0x41,0x41,0x11])
        units=[item.ki.wScan for batch in batches[1:] for item in batch if not item.ki.dwFlags&2]
        self.assertEqual(bytes().join(int(unit).to_bytes(2,'little') for unit in units).decode('utf-16-le'),'正文😀')
        self.assertTrue(all(item.ki.wVk==0 and item.ki.dwFlags&4 for batch in batches[1:] for item in batch))

    def test_focus_loss_after_select_all_never_types_text(self):
        calls=[True,False]
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows._send_mouse_inputs',side_effect=lambda items:len(items)) as send:
            self.assertFalse(replace_focused_text('正文',1,focus_check=lambda:calls.pop(0)))
        self.assertEqual(send.call_count,1)

    def test_partial_control_chord_releases_modifiers_without_retyping(self):
        with patch('coursebot.windows.is_foreground',return_value=True),patch('coursebot.windows._send_mouse_inputs',side_effect=[1,2]) as send:
            self.assertFalse(replace_focused_text('正文',1,focus_check=lambda:True))
        self.assertEqual(send.call_count,2)
        self.assertTrue(all(item.ki.dwFlags&2 for item in send.call_args.args[0]))


if __name__=='__main__':unittest.main()
