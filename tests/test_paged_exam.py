import threading
import unittest
from dataclasses import replace

from coursebot.paged_exam import PagedExamError, PagedExamPage, PagedQuestion, run_paged_exam


class ExamFixture:
    def __init__(self, first=1, last=3):
        self.active = first
        self.last = last
        self.paper = "test-paper"
        self.questions = {
            number: PagedQuestion(number, "单选题", f"题目 {number}", {"A": "甲", "B": "乙"},
                                  selected=(), native_id=f"q{number}")
            for number in range(first, last + 1)
        }
        self.batches = []
        self.clicks = []
        self.ocr = []

    def read_page(self):
        question = self.questions[self.active]
        return PagedExamPage(question, self.active < self.last, self.paper,
                             image=self.active if question.needs_ocr else None)

    def complete_text(self, page):
        number = page.image
        self.ocr.append(number)
        return replace(page.question, prompt=f"题目 {number}", options={"A": "甲", "B": "乙"})

    def resolve(self, questions):
        self.batches.append([(question.number, question.prompt) for question in questions])
        return {question.number: ("B",) for question in questions}

    def go_next(self, page):
        self.clicks.append(("next", page.question.number))
        self.active += 1
        return self.read_page()

    def go_to(self, page, number):
        self.clicks.append(("goto", number))
        self.active = number
        return self.read_page()

    def apply(self, page, answer):
        number = page.question.number
        self.clicks.append(("write", number))
        field = "text_values" if page.question.kind == "填空题" else "selected"
        self.questions[number] = replace(self.questions[number], **{field: answer})

    def run(self, *, batch_size=30, ocr_workers=2):
        return run_paged_exam(self.read_page, self.complete_text, self.resolve, self.go_next,
                              self.go_to, self.apply, lambda: None,
                              batch_size=batch_size, ocr_workers=ocr_workers)


class PagedExamTests(unittest.TestCase):
    def test_two_batches_from_current_preserve_existing_and_finish_on_last_page(self):
        exam = ExamFixture(first=13, last=44)
        exam.questions[14] = replace(exam.questions[14], selected=("A",))
        self.assertEqual(exam.run(), 31)
        self.assertEqual([n for n, _ in exam.batches[0]], [13, *range(15, 43)])
        self.assertEqual([n for n, _ in exam.batches[1]], [43, 44])
        self.assertEqual(exam.questions[14].selected, ("A",))
        self.assertNotIn(("write", 14), exam.clicks)
        actions = [number for action, number in exam.clicks if action == "write"]
        self.assertEqual(actions, [13, *range(15, 45)])
        self.assertEqual(exam.active, 44)

    def test_screenshot_jobs_overlap_and_merge_by_number_instead_of_completion_order(self):
        exam = ExamFixture()
        for number in (1, 2):
            exam.questions[number] = replace(exam.questions[number], prompt="", options={}, needs_ocr=True)
        read_screenshot = exam.complete_text
        seen_second = threading.Event()

        def out_of_order(page):
            if page.image == 1:
                assert seen_second.wait(2), "OCR was not scheduled concurrently with page capture"
            answer = read_screenshot(page)
            if page.image == 2:
                seen_second.set()
            return answer

        exam.complete_text = out_of_order
        self.assertEqual(exam.run(), 3)
        self.assertEqual(exam.ocr[:2], [2, 1])
        self.assertEqual(exam.batches[0], [(1, "题目 1"), (2, "题目 2"), (3, "题目 3")])
        self.assertNotIn(3, exam.ocr)

    def test_model_response_must_cover_exact_unanswered_questions_before_any_write(self):
        exam = ExamFixture()
        exam.resolve = lambda _: {1: ("A",), 3: ("B",), 4: ("B",)}
        with self.assertRaisesRegex(PagedExamError, "批量答案题号"):
            exam.run()
        self.assertFalse(any(action in {"goto", "write"} for action, _ in exam.clicks))

    def test_unknown_next_or_misnavigation_never_starts_refill(self):
        exam = ExamFixture()
        read = exam.read_page
        exam.read_page = lambda: replace(read(), has_next=None)
        with self.assertRaisesRegex(PagedExamError, "翻页状态未确认"):
            exam.run()
        self.assertEqual(exam.clicks, [])

        exam.read_page = read
        exam.go_next = lambda _: replace(exam.read_page(), paper_key="other-paper")
        with self.assertRaisesRegex(PagedExamError, "切换未确认"):
            exam.run()
        self.assertFalse(exam.batches)

    def test_refill_rechecks_prompt_and_selected_state_after_solver_returns(self):
        for field, value in (("prompt", "题目已换"), ("selected", ("A",))):
            with self.subTest(field=field):
                exam = ExamFixture()
                resolve = exam.resolve

                def changed(questions):
                    exam.questions[1] = replace(exam.questions[1], **{field: value})
                    return resolve(questions)

                exam.resolve = changed
                with self.assertRaisesRegex(PagedExamError, "身份或已有答案"):
                    exam.run()
                self.assertFalse(any(action == "write" for action, _ in exam.clicks))

    def test_text_fields_validate_blank_count_and_preserve_partial_entries(self):
        exam = ExamFixture(last=1)
        exam.questions[1] = replace(exam.questions[1], kind="填空题", options={}, text_values=("", ""))
        exam.resolve = lambda _: {1: ("第一空", "第二空")}
        self.assertEqual(exam.run(), 1)
        self.assertEqual(exam.questions[1].text_values, ("第一空", "第二空"))
        exam.questions[1] = replace(exam.questions[1], text_values=("保留", ""))
        with self.assertRaisesRegex(PagedExamError, "部分文本"):
            exam.run()
        self.assertEqual(exam.questions[1].text_values, ("保留", ""))

    def test_only_one_write_attempt_when_selection_readback_fails(self):
        exam = ExamFixture()
        exam.apply = lambda page, _: exam.clicks.append(("write", page.question.number))
        with self.assertRaisesRegex(PagedExamError, "未读到一致结果"):
            exam.run()
        self.assertEqual([n for action, n in exam.clicks if action == "write"], [1])
