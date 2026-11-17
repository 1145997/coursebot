"""保留原生内存类型经过生产完整扫描；不序列化题控件，不使用桌面或模型。"""
from unittest.mock import Mock
import unittest

import cv2

from coursebot.accessibility import snapshot_from_tree
from coursebot.ocr import OcrLine
from test_accessible_compound_questions import all_leaf_reviews, case_group, tree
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

    def test_native_review_tree_to_complete_scan_keeps_label_region_and_merged_answer_separate(self):
        snapshot = snapshot_from_tree(tree(all_leaf_reviews(case_group())))
        group = snapshot.quiz_question_controls[0]
        self.assertIs(type(group['question_path']), tuple)
        self.assertIs(type(group['review_bounds']), tuple)
        self.assertIs(type(group['review_region_bounds']), tuple)
        self.assertEqual(group['review_bounds'], (120, 462, 220, 473))
        self.assertEqual(group['review_region_bounds'], (100, 461, 1000, 490))
        w, frame = worker(page([], total=1))
        cv2.rectangle(frame.image, (820, 464), (835, 479), (0, 190, 0), -1)
        w.exam_active = True
        w._browser_reader = Mock(); w._browser_reader.read.return_value = snapshot
        w._course_controller.page_key = snapshot.page_key
        w.ocr = Mock()
        w.ocr.full.return_value = [
            OcrLine('题量:1', .99, 100, 50, 220, 75),
            OcrLine('(1) [多选题]', .99, 105, 200, 235, 224),
            OcrLine('实际渲染子题正文', .99, 120, 240, 700, 270),
            *[OcrLine('实际选项'+letter, .99, 160, 295+i*60, 650, 320+i*60)
              for i, letter in enumerate('ABC')],
            OcrLine('我的答案:ABC', .99, 120, 462, 350, 473),
        ]
        w.ocr.line.return_value = ''
        w._emit_preview = Mock()
        view = type(w)._scan_frame(w, frame, track_time=False)
        self.assertEqual([(item.question.key, item.answer, item.verdict) for item in view.exam.feedback],
                         [('1.1', ['A', 'B', 'C'], 'correct')])
        self.assertEqual(view.exam.questions[0].case_review_bounds, (120, 462, 220, 473))
        self.assertEqual(view.exam.questions[0].case_review_region_bounds, (100, 461, 1000, 490))
        w._browser_reader.read.assert_called_once()
        w.llm.solve.assert_not_called()


if __name__ == '__main__': unittest.main()
