"""闪烁光标只读像素时序；合成帧/模拟前台上下文，不访问真实 UI。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from coursebot.editor_caret import read_editor_caret


def blank():
    return np.full((100, 600, 3), 255, np.uint8)


def caret(x=125, y=30, width=2, height=20, shade=20):
    crop = blank(); crop[y:y+height, x:x+width] = shade
    return crop


class EditorCaretTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0; self.wall_base = 1900000000.0
        self.context = (123, -500, 80, 800, 400, 144)
        self.bounds = (-400, 180, 200, 280)
        self.context_provider = Mock(side_effect=lambda:self.context)
        self.crops = [blank()]; self.captures = 0; self.frame_hook = None; self.stamp = None
        self.report = {}
        self.wall_patch = patch('coursebot.editor_caret.time.time', side_effect=lambda:self.wall_base+self.now)
        self.wall_patch.start(); self.addCleanup(self.wall_patch.stop)

    def sleep(self, seconds):
        self.now += seconds

    def frame(self):
        index = self.captures; self.captures += 1
        crop = self.crops[min(index, len(self.crops)-1)]
        image = np.full((400,800,*crop.shape[2:]),255,np.uint8)
        image[100:200,100:700] = crop
        frame = SimpleNamespace(left=-500,top=80,width=800,height=400,image=image,
            timestamp=self.stamp(index) if self.stamp else self.wall_base+self.now)
        if self.frame_hook:self.frame_hook(frame,index)
        return frame

    def read(self, crops=None, **kwargs):
        if crops is not None:self.crops = crops
        return read_editor_caret(self.bounds, frame_provider=self.frame,
            context_provider=self.context_provider, sleep=kwargs.pop('sleep',self.sleep),
            clock=kwargs.pop('clock',lambda:self.now), diagnostic=self.report, **kwargs)

    def test_both_blink_phases_require_a_full_return_and_exact_physical_coordinates(self):
        for sequence in ([blank(),caret(),blank()],[caret(),blank(),caret()]):
            self.captures = 0
            self.assertEqual(self.read(sequence),(-275,210,-273,230))
            self.assertEqual(self.report['transitions'],2)
            self.assertEqual(self.report['samples'],3)
            self.assertEqual(self.report['reason'],'blink_confirmed')
            self.assertEqual(self.report['crop_shape'],(100,600))

    def test_repeated_same_state_samples_are_allowed_but_static_lines_are_not_proof(self):
        self.assertEqual(self.read([blank(),blank(),caret(),caret(),blank()]),(-275,210,-273,230))
        self.captures = 0
        self.assertIsNone(self.read([caret()]))
        self.assertEqual(self.report['transitions'],0)
        self.assertLessEqual(self.captures,16)

    def test_only_one_transition_never_authorizes_and_sampling_is_bounded(self):
        start = self.now
        self.assertIsNone(self.read([blank(),caret()]))
        self.assertEqual(self.report['transitions'],1)
        self.assertLessEqual(self.now-start,1.20001)
        self.assertLessEqual(self.captures,16)

    def test_size_limits_and_positions_are_not_hardcoded_to_first_line(self):
        for x,y,width,height in [(200,60,1,4),(400,10,4,80),(70,45,3,12)]:
            self.captures = 0
            shape = caret(x,y,width,height)
            self.assertEqual(self.read([blank(),shape,blank()]),
                             (-400+x,180+y,-400+x+width,180+y+height))

    def test_rgb_bgr_and_grayscale_inputs_produce_same_geometry(self):
        for gray in (False,True):
            self.captures = 0
            base = blank();base[60:62,300:320] = (250,252,248)
            visible = base.copy();visible[30:50,125:127] = (20,20,20)
            sequence = [base,visible[:,:,::-1].copy(),base]
            if gray:sequence = [np.rint(c.astype(float).mean(axis=2)).astype(np.uint8) for c in sequence]
            self.assertEqual(self.read(sequence),(-275,210,-273,230))

    def test_static_text_is_allowed_when_the_other_side_of_caret_is_white(self):
        base=blank();cv2.putText(base,'VALUE',(70,48),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
        visible=base.copy();visible[30:50,125:127] = 20
        self.assertEqual(self.read([base,visible,base]),(-275,210,-273,230))

    def test_two_carets_or_other_changed_pixels_are_rejected(self):
        for extra in ('second','speck','animation'):
            self.captures=0; visible=caret()
            if extra=='second':visible[30:50,200:202]=20
            elif extra=='speck':visible[70,400]=20
            else:visible[10:30,200:400]=80
            self.assertIsNone(self.read([blank(),visible,blank()]))
            self.assertNotEqual(self.report['reason'],'blink_confirmed')

    def test_moving_caret_or_different_brightness_is_not_the_same_blink(self):
        for changed in (caret(x=126),caret(shade=120),caret(height=21)):
            self.captures=0
            self.assertIsNone(self.read([blank(),caret(),changed,blank()]))
            self.assertEqual(self.report['reason'],'caret_or_other_pixels_changed')

    def test_clipped_wide_short_tall_or_nonsolid_changes_are_rejected(self):
        shapes=[caret(x=0),caret(y=0),caret(x=598),caret(y=80,height=20),
                caret(width=5),caret(height=3),caret(y=5,height=81),caret(width=4,height=4)]
        hollow=caret(width=3);hollow[35:40,126]=255;shapes.append(hollow)
        for visible in shapes:
            self.captures=0
            self.assertIsNone(self.read([blank(),visible,blank()]))

    def test_fuzzy_changes_nonwhite_background_and_no_blank_flank_are_rejected(self):
        self.assertIsNone(self.read([blank(),caret(shade=230),blank()]))
        self.assertEqual(self.report['reason'],'ambiguous_change')
        self.captures=0;dark=np.full_like(blank(),120)
        self.assertIsNone(self.read([dark,caret(),dark]))
        self.assertEqual(self.report['reason'],'not_white_background')
        self.captures=0;base=blank();base[30:50,122:125]=base[30:50,127:130]=0
        visible=base.copy();visible[30:50,125:127]=20
        self.assertIsNone(self.read([base,visible,base]))
        self.assertEqual(self.report['reason'],'no_blank_side')

    def test_foreground_hwnd_geometry_dpi_or_final_context_change_refuses(self):
        changes=[None,(124,-500,80,800,400,144),(123,-499,80,800,400,144),
                 (123,-500,80,801,400,144),(123,-500,80,800,400,192)]
        for changed in changes:
            for at in (2,3,5,8,10):
                self.captures=0;calls=[0]
                def context():
                    calls[0]+=1
                    return changed if calls[0]>=at else self.context
                self.context_provider.side_effect=context
                self.assertIsNone(self.read([blank(),caret(),blank()]))
                self.assertEqual(self.report['reason'],'context_changed')

    def test_invalid_context_and_clipped_fractional_or_malformed_bounds_never_capture(self):
        self.context_provider.return_value=None;self.context_provider.side_effect=None
        self.assertIsNone(self.read());self.assertEqual(self.captures,0)
        self.context_provider.return_value=self.context
        for bounds in [(-501,180,200,280),(-400,180,301,280),(-400.5,180,200,280),
                       (True,0,1,2),(0,0,float('nan'),3),(),(3,2,1,4)]:
            self.bounds=bounds
            self.assertIsNone(self.read());self.assertEqual(self.captures,0)

    def test_timestamp_must_be_fresh_monotonic_and_have_consistent_presence(self):
        for mode in ('frozen','old','future','reversed','missing','nan'):
            self.captures=0;first=self.wall_base+self.now
            def stamp(index):
                if mode=='frozen':return first
                if mode=='old':return self.wall_base+self.now-.5
                if mode=='future':return self.wall_base+self.now+.1
                if mode=='reversed':return first-index*.1
                if mode=='missing':return None if index==1 else self.wall_base+self.now
                return float('nan')
            self.stamp=stamp
            self.assertIsNone(self.read([blank(),caret(),blank()]))
        self.stamp=lambda index:self.wall_base+self.now-.2;self.captures=0
        self.assertEqual(self.read([blank(),caret(),blank()]),(-275,210,-273,230))

    def test_frame_geometry_array_shape_and_pixel_type_are_rechecked(self):
        for mode in ('left','width','shape','dtype','channels'):
            self.captures=0
            def hook(frame,index):
                if mode=='left':frame.left+=1
                elif mode=='width':frame.width-=1
                elif mode=='shape':frame.image=frame.image[:-1]
                elif mode=='dtype':frame.image=frame.image.astype(float)
                else:frame.image=np.zeros((400,800,4),np.uint8)
            self.frame_hook=hook
            self.assertIsNone(self.read([blank(),caret(),blank()]))

    def test_budget_and_monotonic_clock_are_checked_before_return(self):
        def slow_context():
            if self.captures>=3:self.now+=2
            return self.context
        self.context_provider.side_effect=slow_context
        self.assertIsNone(self.read([blank(),caret(),blank()]))
        self.assertEqual(self.report['reason'],'sampling_timeout')
        self.captures=0;self.context_provider.side_effect=lambda:self.context
        self.assertIsNone(self.read([blank(),caret(),blank()],sleep=lambda seconds:setattr(self,'now',self.now-.1)))
        self.assertEqual(self.report['reason'],'clock_changed')

    def test_capture_errors_are_unknown_and_cancellation_is_not_swallowed(self):
        with patch.object(self,'frame',side_effect=OSError('capture failed')):
            self.assertIsNone(self.read())
        class Cancel(Exception):pass
        with self.assertRaises(Cancel):
            self.read(sleep=Mock(side_effect=Cancel()))

    def test_diagnostic_contains_mechanical_values_only(self):
        self.assertIsNotNone(self.read([blank(),caret(),blank()]))
        self.assertEqual(set(self.report),{'samples','transitions','reason','crop_shape','caret_rect'})
        self.assertFalse(any(isinstance(value,np.ndarray) for value in self.report.values()))


if __name__=='__main__':unittest.main()
