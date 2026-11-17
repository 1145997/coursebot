"""保留原生内存类型经过生产完整扫描；不序列化题控件，不使用桌面或模型。"""
from unittest.mock import Mock
import unittest

from coursebot.accessibility import snapshot_from_tree
from coursebot.ocr import OcrLine
from test_accessible_compound_questions import case_group, tree
from test_exam_recovery import page, worker


class CompoundNativeScanPipelineTests(unittest.TestCase):
    def test_native_tree_to_worker_scan_keeps_tuple_path_and_recovers_visible_leaf(self):
        snapshot = snapshot_from_tree(tree(case_group(kinds=('多选题',))))
        self.assertEqual(snapshot.page_kind, 'quiz')
        self.assertTrue(snapshot.diagnostics['exam_structure_complete'])
        self.assertIs(type(snapshot.quiz_question_controls[0]['question_path']), tuple)
        w, frame = worker(page([], total=1))
        w.exam_active = True
        w._browser_reader = Mock(); w._browser_reader.read.return_value = snapshot
        w._course_controller.page_key = snapshot.page_key
        w.ocr = Mock()
        w.ocr.full.return_value = [
            OcrLine('题量:1', .99, 100, 50, 220, 75),
            OcrLine('(1) [多选题]', .99, 105, 200, 235, 224),
            OcrLine('实际像素中的子题正文', .99, 120, 240, 700, 270),
            *[OcrLine('像素选项'+letter, .99, 160, 295+i*60, 650, 320+i*60)
              for i, letter in enumerate('ABC')],
        ]
        w.ocr.line.return_value = ''
        w._emit_preview = Mock()
        # 使用类上的生产方法，避开 test worker 的 _scan Mock。
        view = type(w)._scan_frame(w, frame, track_time=False)
        self.assertEqual(view.exam.expected_question_keys, ('1.1',))
        self.assertEqual([(q.key, q.complete) for q in view.exam.questions], [('1.1', True)])
        self.assertEqual(view.exam.questions[0].text, '实际像素中的子题正文')
        self.assertEqual([o.text for o in view.exam.questions[0].options],
                         ['像素选项A', '像素选项B', '像素选项C'])
        w._browser_reader.read.assert_called_once()
        w.llm.solve.assert_not_called()


if __name__ == '__main__': unittest.main()
