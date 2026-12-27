"""通过后的批改页即使没有结果横幅，也须凭目录完成标记和整页批改结束重做。"""
from unittest.mock import Mock
import unittest

from coursebot.automation import ExamProgress
from coursebot.course_state import CourseSnapshot
from coursebot.exam_retry import question_identity, text_identity
from coursebot.vision import ExamFeedback, QuizOption, SectionRow
from test_exam_recovery import line, page, question, worker


def choice(number, selected='B'):
    q = question(str(number), selected)
    q.native_key = f'question{number}'
    q.options = [
        QuizOption('A', f'第{number}题选项甲', line(f'第{number}题选项甲', 160, 300), selected == 'A'),
        QuizOption('B', f'第{number}题选项乙', line(f'第{number}题选项乙', 160, 380), selected == 'B'),
        QuizOption('C', f'第{number}题选项丙', line(f'第{number}题选项丙', 160, 460), selected == 'C'),
        QuizOption('D', f'第{number}题选项丁', line(f'第{number}题选项丁', 160, 540), selected == 'D'),
    ]
    return q


def current_section():
    return [SectionRow('1.11.2', '气象灾害', line('1.11.2 气象灾害', 2123, 545), 3,
                       completed=True, pending_tasks=0)]


def reviewed_view(questions, entries, *, total=None, result=False, sections=None):
    view = page(questions, total=total, result=result)
    view.exam.review = True
    view.exam.passed = False
    view.exam.submit = None
    view.exam.feedback = [
        ExamFeedback(q, list(answer), verdict, 'green-mark' if verdict == 'correct' else 'actual-mark')
        for q, (_number, answer, verdict) in zip(questions, entries)
    ]
    if sections is not None:
        view.sections = sections
        view.current_idx = 0
        view.current_evidence = 'highlight:0.92'
    return view


def completed_review_without_result_pages():
    # 模拟截图：题面完整、选项可见且已选，但没有“已完成/结果”横幅或提交按钮；
    # 右侧目录当前行高亮且带完成勾。
    sections = current_section()
    q1 = choice(1, 'C')
    q2 = choice(2, 'B')
    q3 = choice(3, 'B')
    q4 = choice(4, 'B')
    q5 = choice(5, 'B')
    feedback = [
        ('1', ['C'], 'correct'), ('2', ['B'], 'correct'), ('3', ['B'], 'correct'),
        ('4', ['B'], 'correct'), ('5', ['B'], 'correct'),
    ]
    top = reviewed_view([q1], feedback[:1], total=5, sections=sections)
    middle = reviewed_view([q2, q3], feedback[1:3], sections=sections)
    bottom = reviewed_view([q4, q5], feedback[3:], sections=sections)
    return top, middle, bottom


class CompletedReviewRecoveryTests(unittest.TestCase):
    def test_retry_completed_review_without_result_marker_confirms_before_stale_plan(self):
        top, middle, bottom = completed_review_without_result_pages()
        w, frame = worker(bottom)
        w.settings.exam_enumerate_wrong = True
        w._browser_reader = Mock()
        snapshot = CourseSnapshot(
            page_key='course:chapter@1', complete=True, page_kind='quiz',
            quiz_completed=None,
            diagnostics=dict(exam_compound_detected=False, exam_structure_complete=False,
                             quiz_submit_candidates=0),
        )
        w._browser_reader.read.return_value = snapshot
        w._course_controller.page_key = 'course:chapter@1'
        # 首屏与故障截图一致：只可见第 2、3 题（第 1 题标题已滚出视口）。
        w._scan.side_effect = [middle, top, bottom] * 6
        w._select_exam_options = Mock()
        progress = ExamProgress(scope='course:chapter', initialized=True, total=5,
                                in_retry=True, retry_attempts=1)
        # 上一轮失败盘点产生的枚举计划和旧身份；当前通过后的批改页题面 OCR 有漂移。
        for number, answer in (('2', 'A'), ('3', 'A')):
            old = choice(number, answer)
            old.native_key = f'question-old-{number}'
            old.options[1].text = '旧题面选项乙'
            identity = question_identity(old)
            progress.review_items[number] = ExamFeedback(old, [answer], 'wrong')
            progress.review_feedback[number] = ((answer,), 'wrong')
            progress.enumeration_plan[identity] = (text_identity(f'第{number}题选项乙'),)
            progress.enumeration_targets[identity] = number
        self.assertTrue(w._handle_exam(bottom, frame, _progress=progress))
        self.assertTrue(w._chapter_quiz_done)
        self.assertTrue(bottom.exam.passed)
        self.assertEqual(bottom.exam.result_evidence, 'completed-section-full-review')
        w._select_exam_options.assert_not_called()
        w._submit_exam.assert_not_called()
        w.llm.solve.assert_not_called()


if __name__ == '__main__':
    unittest.main()
