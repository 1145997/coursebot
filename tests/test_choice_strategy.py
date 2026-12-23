import json
import tempfile
import unittest
from itertools import chain, repeat
from pathlib import Path
from unittest.mock import Mock

from coursebot.automation import ExamModelResponseWait, ExamProgress
from coursebot.capture import Frame
from coursebot.choice_strategy import ChoiceQuestion, LocalAnswerBank
from coursebot.vision import ExamFeedback
from test_exam_recovery import page, question, worker


def selected(target, letters):
    for option in target.options:
        option.selected = option.letter in letters
    return True


class ChoiceStrategyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.bank_path = Path(directory.name) / "bank.json"

    def bank_file(self, *, kind="单选题", answers=(("选项甲",),)):
        entries = [dict(kind=kind, question="普通选择题", options=["选项甲", "选项乙"],
                        answer=list(answer)) for answer in answers]
        self.bank_path.write_text(json.dumps(dict(version=1, questions=entries)), encoding="utf-8")

    def fixture(self, q):
        view = page([q], total=1)
        bot, frame = worker(view)
        bot.settings.answer_bank_path = str(self.bank_path)
        bot._select_exam_options = Mock(side_effect=selected)
        return bot, frame, view

    def test_bank_hit_in_worker_maps_answer_text_to_the_current_letter(self):
        self.bank_file()
        q = question()
        q.options[0].text, q.options[1].text = q.options[1].text, q.options[0].text
        bot, frame, view = self.fixture(q)
        self.assertTrue(bot._handle_exam(view, frame))
        bot.llm.solve.assert_not_called()
        bot._select_exam_options.assert_called_once_with(q, ["B"])
        self.assertTrue(any("本地题库精确匹配" in args[0] for args, _ in bot._log.call_args_list))

    def test_bank_conflict_and_changed_or_ambiguous_option_text_are_misses(self):
        self.bank_file(answers=(("选项甲",), ("选项乙",), ("选项甲",)))
        q = question()
        bank = LocalAnswerBank.load(self.bank_path)
        self.assertEqual(bank.match(ChoiceQuestion.from_exam(q)), ())
        self.bank_file()
        bank = LocalAnswerBank.load(self.bank_path)
        self.assertEqual(bank.match(ChoiceQuestion.from_exam(q)), ("A",))
        for kind, stem, option, case in (
            ("判断题", q.text, "选项乙", ""),
            (q.kind, q.text + "？", "选项乙", ""),
            (q.kind, q.text, "选项乙。", ""),
            (q.kind, q.text, "选项甲", ""),
            (q.kind, q.text, "选项乙", "case-context"),
        ):
            altered = question()
            altered.kind, altered.text, altered.options[1].text, altered.case_identity = kind, stem, option, case
            with self.subTest(kind=kind, stem=stem, option=option, case=case):
                self.assertEqual(bank.match(ChoiceQuestion.from_exam(altered)), ())

    def test_known_correct_precedes_bank(self):
        self.bank_file()
        q = question()
        bot, frame, view = self.fixture(q)
        progress = ExamProgress(initialized=True)
        progress.memory.observe(ExamFeedback(q, ["B"], "correct"))
        self.assertTrue(bot._handle_exam(view, frame, _progress=progress))
        bot._select_exam_options.assert_called_once_with(q, ["B"])
        bot.llm.solve.assert_not_called()

    def test_failed_group_is_remapped_after_option_reorder_and_vetoes_bank(self):
        self.bank_file(kind="多选题")
        previous = question()
        previous.kind = "多选题"
        current = question()
        current.kind = "多选题"
        current.options[0].text, current.options[1].text = "选项乙", "选项甲"
        bot, frame, view = self.fixture(current)
        progress = ExamProgress(initialized=True, in_retry=True)
        failed = ExamFeedback(previous, ["A"], "partial")
        progress.memory.observe(failed)
        progress.review_items["1"] = failed
        self.assertTrue(bot._handle_exam(view, frame, _progress=progress))
        self.assertEqual(bot.llm.solve.call_args.kwargs["rejected_answers"], [["B"]])
        bot._select_exam_options.assert_called_once_with(current, ["A"])

    def test_invalid_source_falls_through_and_repeated_failed_model_group_cannot_click(self):
        self.bank_path.write_text('{"version":1,"questions":[null]}', encoding="utf-8")
        q = question()
        q.kind = "多选题"
        bot, frame, view = self.fixture(q)
        progress = ExamProgress(initialized=True, in_retry=True)
        progress.memory.observe(ExamFeedback(q, ["A"], "partial"))
        with self.assertRaises(ExamModelResponseWait):
            bot._handle_exam(view, frame, _progress=progress)
        bot.llm.solve.assert_called_once()
        bot._select_exam_options.assert_not_called()
        bot._submit_exam.assert_not_called()

    def test_changed_pixels_after_answer_trigger_rescan_and_do_not_use_old_answer(self):
        self.bank_file()
        old = question()
        bot, before, first_view = self.fixture(old)
        now = Frame(before.image.copy(), before.left, before.top, before.timestamp + 1)
        now.image[old.options[0].line.y0, old.options[0].line.x0] = 0
        replacement = question()
        replacement.text = "内容已经切换"
        bot._grab.return_value = now
        bot._scan.side_effect = chain([first_view], repeat(page([replacement], total=1)))
        bot.llm.solve.return_value.letters = ["B"]
        self.assertTrue(bot._handle_exam(first_view, before))
        bot._select_exam_options.assert_called_once_with(replacement, ["B"])
        self.assertEqual(bot.llm.solve.call_args.args[0], replacement.text)

    def test_control_only_change_and_missing_letter_are_rejected_at_perception_boundary(self):
        q = question()
        bot, before, _ = self.fixture(q)
        now = Frame(before.image.copy(), before.left, before.top, before.timestamp + 1)
        for center in (q.options[0].control_center, None):
            q.options[0].control_center = center
            x, y = bot._exam_option_point(q, q.options[0])
            now.image[y, x] = 0
            self.assertFalse(bot._same_exam_choice_view(q, before, now))
            now.image[y, x] = before.image[y, x]
        q.options[0].letter = "C"
        self.assertIsNone(ChoiceQuestion.from_exam(q))
