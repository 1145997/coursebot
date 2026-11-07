"""Local-only timing evidence, lifecycle boundaries and report privacy."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_run_performance.py"
SPEC = importlib.util.spec_from_file_location("analyze_run_performance", SCRIPT)
performance = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = performance
SPEC.loader.exec_module(performance)


def log(second, message, level="INFO"):
    # Synthetic time only. No live browser, model, personal config or old log is needed.
    minute, second = divmod(second, 60)
    return f"2026-11-07 12:{int(minute):02d}:{second:06.3f} [{level}] {message}"


def model_question(second, history=3, options="A.甲 | B.乙", text="测试题"):
    return [log(second, f"章节测验第 4 题【多选题】：{text}"),
            log(second, f"选项：{options}"),
            log(second, f"第 4 题匹配本题历次 {history} 组未通过反馈，交原模型复核；不排除单个选项")]


FAILURE = "LLM 答题失败：模型再次返回平台未通过的多选整组，未改选或提交；等待模型修正"


class RunPerformanceTests(unittest.TestCase):
    def test_recovery_cycle_separates_model_scan_and_wait_and_counts_repeated_context(self):
        lines = [log(0, "章节测验开始：识别到题量 4"),
                 log(1, "滚动页面（下）"), log(7, "滚动页面（下）"),
                 *model_question(13), log(15, FAILURE, "ERROR"),
                 log(15.1, "测验等待恢复：保留选择和批改", "WARNING"),
                 log(39, "章节测验已滚动到顶部"),
                 log(45, "章节测验开始：识别到题量 4"),
                 log(46, "滚动页面（下）"), log(52, "滚动页面（下）"),
                 *model_question(58), log(60, FAILURE, "ERROR")]
        report = performance.analyze_text("\n".join(lines))
        self.assertEqual(report["model"]["solve_attempt_count"], 2)
        self.assertEqual(report["model"]["same_logged_context_repeats"], 1)
        self.assertEqual(report["model"]["solve_elapsed_seconds"]["total_seconds"], 4)
        self.assertEqual(report["counts"]["previously_rejected_answer_events"], 2)
        self.assertEqual(report["counts"]["recovery_wait_messages"], 1)
        first, second = report["recovery"]["rounds"]
        self.assertEqual(first["active_seconds"], 15)
        self.assertEqual(first["model_seconds"], 2)
        self.assertEqual(first["non_model_active_seconds"], 13)
        self.assertEqual(first["next_round_start_gap_seconds"], 30)
        self.assertEqual(first["start_to_next_start_seconds"], 45)
        self.assertEqual(second["active_seconds"], 15)
        self.assertEqual(report["scroll"]["scan_cadence_seconds"]["sample_count"], 2)
        self.assertEqual(report["scroll"]["scan_cadence_seconds"]["mean_seconds"], 6)
        self.assertEqual(report["scroll"]["top_marker_to_exam_start_seconds"]["total_seconds"], 6)
        self.assertEqual(report["submission"]["total_submit_actions"], 0)

    def test_new_question_options_or_feedback_count_does_not_claim_same_context(self):
        lines = []
        for i, kwargs in enumerate(({}, {}, {"history": 4}, {"options": "A.新甲 | B.乙"},
                                    {"text": "同号另一题"})):
            lines += model_question(i * 10, **kwargs) + [log(i * 10 + 1, FAILURE, "ERROR")]
        report = performance.analyze_text("\n".join(lines))
        self.assertEqual(report["model"]["solve_attempt_count"], 5)
        self.assertEqual(report["model"]["same_logged_context_repeats"], 1)
        self.assertEqual(len({row["context_id"] for row in report["model"]["attempts"]}), 4)

    def test_truncated_request_context_and_failures_without_request_markers_are_explicit(self):
        marker = "第 4 题匹配本题历次 3 组未通过反馈，交原模型复核"
        report = performance.analyze_text("\n".join([
            log(0, marker), log(2, FAILURE, "ERROR"),
            log(3, "LLM 答题失败：未配置模型名称", "ERROR"),
            log(4, marker)]))
        self.assertEqual(report["model"]["solve_attempt_count"], 2)
        self.assertEqual(report["model"]["unverifiable_context_count"], 2)
        self.assertEqual(report["model"]["incomplete_attempt_count"], 1)
        self.assertEqual(report["counts"]["unattributed_model_failure_events"], 1)
        self.assertEqual(report["model"]["solve_elapsed_seconds"]["sample_count"], 1)

    def test_only_dispatch_evidence_counts_as_submit_and_confirmation_is_separate(self):
        lines = [log(0, "批改第 1 题：提交 A；wrong；题面完整"),
                 log(1, "已到页面底部，共答 4 题，点击提交"),
                 log(2, "第 4 题未确认选中，未提交"),
                 log(3, "点击：取消提交-还有未做题 @ (1, 2)"),
                 log(4, "[试运行] 将点击：提交章节测验 @ (1, 2)", "DRY"),
                 log(5, "点击：提交章节测验 @ (1, 2)；鼠标 (0,0)->(1,2)"),
                 log(6, "点击：确认提交章节测验 @ (1, 2)"),
                 log(7, "控件操作：UIA Invoke"),
                 log(7, "已触发当前正文原生提交入口，等待平台确认"),
                 log(8, "点击：提交弹题答案 @ (1, 2)"),
                 log(9, "点击：提交答案（提交） @ (1, 2)"),
                 log(10, "章节测验提交成功：100")]
        report = performance.analyze_text("\n".join(lines))
        self.assertEqual(report["submission"], {"initial_exam_actions": 2,
                         "confirmation_actions": 1, "popup_actions": 2,
                         "completion_messages": 1, "total_submit_actions": 5})

    def test_focus_pauses_break_scan_cadence_and_preserve_open_pause(self):
        lines = [log(0, "滚动页面（下）"),
                 log(1, "目标窗口不在前台，已暂停", "WARNING"),
                 log(3, "目标窗口不在前台，仍暂停", "WARNING"),
                 log(6, "目标窗口已回到前台，重新识别后继续"),
                 log(7, "滚动页面（下）"), log(9, "滚动页面（下）"),
                 log(10, "目标窗口不在前台，已暂停", "WARNING"),
                 log(13, "仍在等待")]
        report = performance.analyze_text("\n".join(lines))
        self.assertEqual(report["scroll"]["scan_cadence_seconds"]["sample_count"], 1)
        self.assertEqual(report["scroll"]["scan_cadence_seconds"]["total_seconds"], 2)
        self.assertEqual(report["foreground"]["completed_pause_seconds"]["total_seconds"], 5)
        self.assertTrue(report["foreground"]["open_pause_at_log_end"])
        self.assertEqual(report["foreground"]["open_pause_observed_seconds"], 3)

    def test_reported_latency_ignores_reused_zero_latency_answer(self):
        report = performance.analyze_text("\n".join([
            log(0, "第 1 题选择 A（0.0s）；沿用已确认的选择"),
            log(1, "第 2 题选择 B（1.7s）；模型说明"),
            log(2, "LLM 选择：A（置信度 0.90，0.0s）说明")]))
        self.assertEqual(report["model"]["solve_attempt_count"], 2)
        self.assertEqual(report["model"]["solve_elapsed_seconds"]["total_seconds"], 1.7)

    def test_matched_success_is_not_counted_twice_and_reused_answer_keeps_scan_cadence(self):
        lines = [log(0, "章节测验开始：识别到题量 4"),
                 log(1, "滚动页面（下）"),
                 log(4, "第 1 题选择 A（0.0s）；沿用已确认的选择"),
                 log(7, "滚动页面（下）"), *model_question(8),
                 log(10, "第 4 题选择 A,B（1.8s）；模型说明"),
                 log(12, "章节测验提交成功：100")]
        report = performance.analyze_text("\n".join(lines))
        self.assertEqual(report["model"]["solve_attempt_count"], 1)
        attempt = report["model"]["attempts"][0]
        self.assertEqual(attempt["elapsed_seconds"], 2)
        self.assertEqual(attempt["reported_latency_seconds"], 1.8)
        self.assertEqual(attempt["outcome"], "answered")
        self.assertEqual(report["scroll"]["scan_cadence_seconds"]["total_seconds"], 6)

    def test_partial_round_and_timestamp_regression_are_not_complete_timings(self):
        lines = ["not a timestamp", "2026-99-07 12:00:00,000 [INFO] bad date",
                 log(0, "章节测验开始：识别到题量 4"), *model_question(10),
                 log(9, FAILURE, "ERROR"),
                 log(20, "章节测验开始：识别到题量 4"), *model_question(21),
                 log(22, "仍在等待")]
        report = performance.analyze_text("\n".join(lines))
        self.assertEqual(report["coverage"]["ignored_line_count"], 2)
        self.assertEqual(report["coverage"]["timestamp_regressions"], 1)
        self.assertIsNone(report["model"]["attempts"][0]["elapsed_seconds"])
        self.assertEqual(report["model"]["incomplete_attempt_count"], 1)
        self.assertEqual(report["recovery"]["active_seconds"]["sample_count"], 1)
        self.assertEqual(report["recovery"]["rounds"][-1]["outcome"], "incomplete_at_log_end")

    def test_reports_do_not_echo_messages_paths_config_values_or_question_text(self):
        secret = "synthetic_private_value"
        raw = "\n".join([log(0, f"LLM：本地模式 {secret} @ https://example.invalid/course?key={secret}"),
                         log(0, "章节测验开始：识别到题量 4"),
                         *model_question(1, text=secret, options=f"A.{secret} | B.乙"),
                         log(2, FAILURE, "ERROR")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"{secret}.log"
            path.write_text(raw, encoding="utf-8-sig")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(performance.main([str(path)]), 0)
            rendered = output.getvalue()
            report = json.loads(rendered)["logs"][0]
            self.assertNotIn(secret, rendered)
            self.assertNotIn("https://", rendered)
            self.assertNotIn(directory, rendered)
            self.assertEqual(len(report["source_sha256"]), 64)

    def test_empty_log_and_missing_file_are_safe(self):
        report = performance.analyze_text("")
        self.assertEqual(report["coverage"]["parsed_line_count"], 0)
        self.assertIsNone(report["coverage"]["observed_seconds"])
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(performance.main(["does-not-exist-private-path.log"]), 2)
        self.assertNotIn("private-path", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
