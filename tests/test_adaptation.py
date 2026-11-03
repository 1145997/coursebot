"""跨分辨率/缩放/多屏/远程输入回归；用替身隔离真实桌面和模型。"""
from contextlib import nullcontext
import queue
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from coursebot import windows
from coursebot.automation import AutomationWorker, ForegroundRecheck, StopAutomation
from coursebot.config import Settings
from coursebot.ocr import OcrLine, OcrError, TextOCR
from coursebot.vision import _build_exam_questions, selected_exam_options, QuizView, QuizOption
from coursebot.windows import Clicker, MouseInputError, WindowInfo

_absolute_move = windows._send_absolute_move


def detected(text='普通文字', x=50, y=50, w=150, h=24, score=.95):
    return [[[x,y],[x+w,y],[x+w,y+h],[x,y+h]], text, score]


def fake_ocr():
    ocr = TextOCR.__new__(TextOCR)
    ocr._ensure = Mock()
    ocr._lock = threading.RLock()
    ocr.max_width = 2400
    ocr.last_diagnostics = {}
    return ocr


def worker():
    w = AutomationWorker(Settings(preview_enabled=False),
        WindowInfo(1,'test','browser',0,0,1400,1000), queue.Queue(), threading.Event())
    w._log = Mock(); w._status = Mock(); w._sleep = Mock()
    w._ensure_foreground = Mock(return_value=True)
    w._refresh_geometry = Mock(return_value=False)
    w.clicker = Mock()
    return w


class OCRAdaptationTests(unittest.TestCase):
    def test_2880_native_tiles_keep_size_and_restore_offsets(self):
        ocr = fake_ocr()
        image = np.zeros((1918,2880,3),np.uint8)
        ocr._full = Mock(side_effect=[([detected(str(i))],None) for i in range(4)])
        lines = ocr.full(image)
        self.assertEqual(len(lines),4)
        self.assertEqual({(l.x0,l.y0) for l in lines},{(50,50),(530,50),(50,368),(530,368)})
        self.assertTrue(all(c.args[0].shape == (1600,2400,3) for c in ocr._full.call_args_list))
        self.assertEqual(ocr.last_diagnostics['tiles'],4)

    def test_overlap_dedup_preserves_same_word_at_different_locations(self):
        a = OcrLine('提交',.95,100,100,160,125)
        b = OcrLine('提交',.90,101,100,161,125)
        c = OcrLine('提交',.95,500,100,560,125)
        self.assertEqual(len(TextOCR._merge_lines([a,b,c])),2)

    def test_partial_seam_text_does_not_replace_complete_line(self):
        a = OcrLine('普通文字的完整内容',.93,100,100,500,125)
        b = OcrLine('完整内容',.97,300,100,500,125)
        merged = TextOCR._merge_lines([a,b])
        self.assertEqual(len(merged),1)
        self.assertEqual(merged[0].text,a.text)

    def test_conflicting_same_box_is_not_returned_twice(self):
        a = OcrLine('普通文字',.95,100,100,260,125)
        b = OcrLine('不同识别',.80,101,100,261,125)
        self.assertEqual(TextOCR._merge_lines([a,b]),[a])

    def test_small_text_enhancement_preserves_original_image_and_coordinates(self):
        ocr = fake_ocr()
        image = np.full((300,600,3),240,np.uint8)
        cv2.putText(image,'small text',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.5,(70,70,70),1)
        image[40:80,10:150] = 80
        original = image.copy()
        ocr._full = Mock(side_effect=[([detected(x=10,y=10,w=100,h=12,score=.8)],None),
                                      ([detected(x=20,y=20,w=200,h=24,score=.95)],None)])
        lines = ocr.full(image)
        self.assertEqual(len(lines),1)
        self.assertEqual((lines[0].x0,lines[0].y0,lines[0].x1),(10,10,110))
        self.assertEqual(ocr.last_diagnostics['enhanced_tiles'],1)
        np.testing.assert_array_equal(image,original)

    def test_engine_failure_is_reported_not_returned_as_empty_page(self):
        ocr = fake_ocr(); ocr._full = Mock(side_effect=RuntimeError('model failed'))
        with self.assertRaises(OcrError): ocr.full(np.zeros((400,600,3),np.uint8))

    def test_enhancement_failure_keeps_valid_original_recognition(self):
        ocr=fake_ocr()
        image=np.zeros((300,600,3),np.uint8); image[:100]=240
        ocr._full=Mock(side_effect=[([detected(h=12)],None),RuntimeError('enhancement failed')])
        lines=ocr.full(image)
        self.assertEqual(len(lines),1)
        self.assertEqual(ocr.last_diagnostics['enhancement_errors'],1)

    def test_stop_between_tiles_cancels_remaining_inference(self):
        ocr=fake_ocr(); ocr._full=Mock(return_value=([detected()],None))
        ocr.check_stop=Mock(side_effect=[None,StopAutomation()])
        with self.assertRaises(StopAutomation): ocr.full(np.zeros((1918,2880,3),np.uint8))
        ocr._full.assert_called_once()

    def test_line_uses_enhanced_candidate_only_after_weak_read(self):
        ocr = fake_ocr()
        image = np.full((40,200,3),240,np.uint8)
        cv2.putText(image,'text',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.6,(120,120,120),1)
        ocr._line = Mock(side_effect=[([[[], '漏字', .4]],None),([[[], '普通选项', .95]],None)])
        self.assertEqual(ocr.line(image),'普通选项')
        self.assertEqual(ocr._line.call_count,2)

    def test_high_confidence_line_does_not_add_enhancement_cost(self):
        ocr = fake_ocr(); ocr._line = Mock(return_value=([[[], '普通选项', .95]],None))
        self.assertEqual(ocr.line(np.zeros((40,200,3),np.uint8)),'普通选项')
        ocr._line.assert_called_once()

    def test_tiling_covers_1080p_1440p_2880_and_4k_without_gaps(self):
        for width,height in [(1920,1080),(2560,1440),(2880,1918),(3840,2160)]:
            with self.subTest(size=(width,height)):
                for length,limit in [(width,2400),(height,1600)]:
                    starts = TextOCR._starts(length,limit)
                    self.assertEqual(starts[0],0)
                    self.assertGreaterEqual(starts[-1]+limit,length)
                    self.assertTrue(all(b-a < limit for a,b in zip(starts,starts[1:])))


class ExamScaleTests(unittest.TestCase):
    def test_wrapped_question_header_does_not_enlarge_option_controls(self):
        image=np.full((1000,1400,3),255,np.uint8)
        lines=[OcrLine('1【单选题】换行的较长题干',.99,100,200,900,284)]
        for cy,text in zip([340,420,500,580],['7','8','9','6']):
            cv2.circle(image,(127,cy),20,(220,220,220),2)
            cv2.putText(image,text,(180,cy+8),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),1)
            lines.append(OcrLine(text,.99,180,cy-10,195,cy+12))
        q=_build_exam_questions(image,lines,1400,1000,None)[0]
        self.assertEqual([o.letter for o in q.options],list('ABCD'))
        self.assertTrue(q.complete)

    def test_popup_controls_across_scales_without_using_background_blue(self):
        for scale in [.5,.75,1,1.5,2,2.5]:
            with self.subTest(scale=scale):
                image=np.zeros((round(1000*scale),round(1400*scale),3),np.uint8)
                options=[]
                for letter,cy in [('A',310),('B',390)]:
                    cv2.circle(image,(round(127*scale),round(cy*scale)),max(3,round(12*scale)),
                               (255,160,50) if letter=='B' else (255,255,255),-1)
                    row=OcrLine(letter,.99,round(169*scale),round((cy-12)*scale),round(235*scale),round((cy+12)*scale))
                    options.append(QuizOption(letter,'普通选项',row))
                q=QuizView(detected=True,kind='判断题',options=options)
                from coursebot.capture import Frame
                controls=worker()._popup_radio_controls(Frame(image,0,0,0),q)
                self.assertEqual(set(controls),{'A','B'})
                self.assertEqual({k for k,v in controls.items() if v[1]},{'B'})

    def test_options_and_selected_circle_across_browser_scales(self):
        for scale in [.5,.75,1,1.25,1.5,2,2.5]:
            with self.subTest(scale=scale):
                image = np.full((round(1000*scale),round(1400*scale),3),255,np.uint8)
                def ln(text,x,y,w,h):
                    return OcrLine(text,.99,round(x*scale),round(y*scale),round((x+w)*scale),round((y+h)*scale))
                lines = [ln('1【单选题】普通问题',100,200,260,28)]
                for i,(cy,text) in enumerate(zip([310,390,470,550],['7','8','9','6'])):
                    cv2.circle(image,(round(127*scale),round(cy*scale)),round(20*scale),
                               (255,160,50) if i==1 else (225,225,225),-1 if i==1 else max(1,round(2*scale)))
                    cv2.putText(image,text,(round(180*scale),round((cy+8)*scale)),
                                cv2.FONT_HERSHEY_SIMPLEX,.7*scale,(20,20,20),max(1,round(scale)))
                    lines.append(ln(text,180,cy-10,15,22))
                found = _build_exam_questions(image,lines,image.shape[1],image.shape[0],None)
                self.assertEqual(len(found),1)
                self.assertEqual([o.letter for o in found[0].options],list('ABCD'))
                self.assertTrue(found[0].complete)
                self.assertEqual(selected_exam_options(image,found[0]),{'B'})


class InputAdaptationTests(unittest.TestCase):
    def setUp(self):
        for name,value in [('physical_coordinates',nullcontext),('virtual_screen',lambda:(-1920,0,5760,2160)),
                           ('user32',Mock()),('time.sleep',Mock()),('_send_absolute_move',Mock(return_value=False))]:
            p=patch('coursebot.windows.'+name,value); p.start(); self.addCleanup(p.stop)

    def test_physical_fallback_recovers_transient_wrong_cursor(self):
        with patch('coursebot.windows.cursor_position',side_effect=[(500,600),(100,200),(100,200)]):
            c=Clicker(); self.assertTrue(c.move(100,200))
        self.assertEqual(c.last_method,'SetPhysicalCursorPos')

    def test_offscreen_point_never_sends_input(self):
        c=Clicker(); self.assertFalse(c.move(-2000,100))
        windows.user32.SetCursorPos.assert_not_called()

    def test_unstable_cursor_never_clicks_or_scrolls(self):
        with patch('coursebot.windows.cursor_position',return_value=(500,600)), patch('coursebot.windows._send_mouse_inputs') as send:
            for method in ['click','scroll']:
                with self.subTest(method=method), self.assertRaises(MouseInputError):
                    getattr(Clicker(),method)(100,200,*([1] if method=='scroll' else []))
            send.assert_not_called()

    def test_cursor_takeover_immediately_before_press_cancels_press(self):
        c=Clicker(); c.move=Mock(return_value=True)
        with patch('coursebot.windows.cursor_position',return_value=(500,600)), patch('coursebot.windows._send_mouse_inputs') as send:
            with self.assertRaises(MouseInputError): c.click(100,200)
            send.assert_not_called()

    def test_absolute_input_handles_negative_monitor_origin(self):
        with patch('coursebot.windows._send_mouse_inputs',return_value=1) as send:
            self.assertTrue(_absolute_move(-1920,0))
            mouse=send.call_args.args[0][0].mi
            self.assertEqual((mouse.dx,mouse.dy),(0,0))
            self.assertTrue(mouse.dwFlags & windows.MOUSEEVENTF_VIRTUALDESK)
            self.assertTrue(_absolute_move(3839,2159))
            mouse=send.call_args.args[0][0].mi
            self.assertEqual((mouse.dx,mouse.dy),(65535,65535))


class InputRecoveryTests(unittest.TestCase):
    def test_scroll_failure_preserves_session_and_discards_stale_action(self):
        w=worker(); w.clicker.scroll.side_effect=MouseInputError('remote pointer moved')
        with self.assertRaises(ForegroundRecheck): w._scroll_exam(up=False)
        self.assertFalse(w.stop_event.is_set())
        self.assertEqual(w._focus_generation,1)
        self.assertIsNone(w.view)
        w.clicker.click.assert_not_called()

    def test_stop_interrupts_pointer_wait(self):
        w=worker(); w._sleep.side_effect=StopAutomation()
        with self.assertRaises(StopAutomation): w._recover_pointer(MouseInputError('busy'))
        self.assertEqual(w._focus_generation,0)

    def test_geometry_change_before_click_forces_fresh_scan(self):
        w=worker(); w._refresh_geometry=Mock(return_value=True)
        with self.assertRaises(ForegroundRecheck): w._click_screen(200,300,'old point')
        w.clicker.click.assert_not_called()

    def test_dpi_change_invalidates_geometry_even_when_rectangle_is_unchanged(self):
        w=worker(); del w._refresh_geometry
        w._window_dpi=96
        with patch('coursebot.automation.get_window_info',return_value=w.window), patch('coursebot.automation.window_dpi',return_value=192):
            self.assertTrue(w._refresh_geometry(force=True))
            self.assertFalse(w._refresh_geometry(force=True))


class CaptureDpiTests(unittest.TestCase):
    def test_thread_context_is_restored_after_exception(self):
        api=Mock(side_effect=[123,None])
        with patch('coursebot.windows.user32',Mock(SetThreadDpiAwarenessContext=api)):
            with self.assertRaises(ValueError):
                with windows.physical_coordinates():
                    raise ValueError('capture failed')
        self.assertEqual(api.call_args_list[-1].args,(123,))

    def test_capture_mismatch_is_rejected_and_negative_origin_is_preserved(self):
        from coursebot.capture import ScreenCapture
        cap=ScreenCapture(WindowInfo(1,'test','browser',-1400,-100,1400,900))
        cap._sct=Mock()
        with patch('coursebot.capture.physical_coordinates',nullcontext), patch('coursebot.capture.exclude_capture_overlays',nullcontext):
            cap._sct.grab.return_value=np.zeros((600,1000,4),np.uint8)
            with self.assertRaisesRegex(RuntimeError,'截图尺寸'): cap.grab()
            cap._sct.grab.return_value=np.zeros((900,1400,4),np.uint8)
            frame=cap.grab()
            self.assertEqual((frame.left,frame.top,frame.width,frame.height),(-1400,-100,1400,900))
