from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

from coursebot.editor_capture import read_editor_frame_value


class EditorCaptureTests(unittest.TestCase):
    def setUp(self):
        self.context = (123, -500, 80, 1000, 600, 144)
        self.frame = SimpleNamespace(left=-500, top=80, width=1000, height=600,
            image=np.full((600,1000,3),255,dtype=np.uint8))
        self.frame_provider = Mock(return_value=self.frame)
        self.context_provider = Mock(return_value=self.context)
        self.reader = Mock(return_value='')

    def read(self, bounds=(-400,180,400,260)):
        return read_editor_frame_value(bounds,frame_provider=self.frame_provider,
            context_provider=self.context_provider,value_reader=self.reader)

    def test_known_empty_is_distinct_from_unknown_and_pixels_match_physical_rect(self):
        self.assertEqual(self.read(),'')
        self.assertEqual(self.reader.call_args.args[0].shape,(80,800,3))
        self.reader.return_value=None
        self.assertIsNone(self.read())

    def test_background_never_captures(self):
        self.context_provider.return_value=None
        self.assertIsNone(self.read())
        self.frame_provider.assert_not_called(); self.reader.assert_not_called()

    def test_clipped_noninteger_and_malformed_rectangles_never_read_pixels(self):
        for bounds in [(-501,180,400,260),(-400,80,501,260),(-400,180,400,681),
                       (-400.5,180,400,260),(float('nan'),0,1,2),(True,0,1,2),(),(3,2,1,4)]:
            self.assertIsNone(self.read(bounds))
        self.frame_provider.assert_not_called(); self.reader.assert_not_called()

    def test_changed_geometry_or_focus_generation_or_dpi_refuses_value(self):
        for changed in [(123,-499,80,1000,600,144),(124,-500,80,1000,600,144),
                        (123,-500,80,1000,600,192),None]:
            self.context_provider.side_effect=[self.context,self.context,changed]
            self.assertIsNone(self.read())

    def test_mismatched_capture_dimensions_and_change_before_ocr_refuse(self):
        self.frame.width=999
        self.assertIsNone(self.read());self.reader.assert_not_called()
        self.frame.width=1000
        self.context_provider.side_effect=[self.context,None]
        self.assertIsNone(self.read());self.reader.assert_not_called()


if __name__=='__main__':unittest.main()
