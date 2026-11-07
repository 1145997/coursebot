"""Read existing CourseBot logs and print timing/count evidence as JSON.

Usage: python scripts/analyze_run_performance.py path/to/run.log
Only the supplied files are read. No CourseBot modules, configuration, UI,
browser, model, or network clients are loaded. Log messages and file paths are
never copied to the report.

The old logs do not time individual OCR calls or HTTP requests. Scroll cadence
includes recognition, settling and other work between scrolls. A model request
marker times one ``solve`` operation, which can contain internal chat retries.
Repeated context means the same *logged* question, options and feedback count;
it does not prove that the complete model payload was identical.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Iterable


LOG_LINE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[,.]\d{3,6}) "
    r"\[([A-Z]+)\] (.*)$"
)
QUESTION = re.compile(r"^章节测验第 (\S+) 题【([^】]+)】：(.*)$")
MODEL_START = re.compile(r"^第 (\S+) 题匹配本题历次 (\d+) 组未通过反馈，交原模型复核")
ANSWER_LATENCY = re.compile(r"^第 \S+ 题选择 .*?[（(](\d+(?:\.\d+)?)s[）)]")
POPUP_LATENCY = re.compile(r"^LLM 选择：.*?，(\d+(?:\.\d+)?)s[）)]")
SUBMIT_CLICK = re.compile(
    r"^点击：(提交章节测验|确认提交章节测验|提交弹题答案|提交答案（[^）]*）|确认提交) @ \("
)
SCAN_BOUNDARIES = (
    "章节测验开始：", "章节测验已滚动到顶部", "测验未达到及格线：",
    "整页批改已核验 ", "测验等待恢复：", "LLM 答题失败：",
    "目标窗口不在前台，", "目标窗口已回到前台，", "自动化已停止",
)
SUCCESS_MARKERS = ("章节测验提交成功", "章节测验已提交完成", "已确认当前章节测验通过：")


@dataclass(frozen=True)
class Record:
    line: int
    time: datetime
    level: str
    message: str


def seconds(start: datetime, end: datetime) -> float | None:
    """Do not turn a timestamp regression into a plausible positive duration."""
    value = (end - start).total_seconds()
    return round(value, 3) if value >= 0 else None


def timing_summary(values: Iterable[float | None]) -> dict:
    samples = sorted(value for value in values if value is not None)
    if not samples:
        return {"sample_count": 0, "total_seconds": 0.0,
                "min_seconds": None, "median_seconds": None, "mean_seconds": None,
                "p95_seconds": None, "max_seconds": None}
    return {"sample_count": len(samples), "total_seconds": round(sum(samples), 3),
            "min_seconds": min(samples), "median_seconds": round(statistics.median(samples), 3),
            "mean_seconds": round(statistics.mean(samples), 3),
            "p95_seconds": samples[math.ceil(len(samples) * .95) - 1],
            "max_seconds": max(samples)}


def parse_records(text: str) -> tuple[list[Record], int]:
    records = []
    ignored = 0
    for line_number, line in enumerate(text.splitlines(), 1):
        match = LOG_LINE.match(line.lstrip("\ufeff"))
        if not match:
            ignored += 1
            continue
        try:
            timestamp = datetime.strptime(match[1].replace(".", ","), "%Y-%m-%d %H:%M:%S,%f")
        except ValueError:
            ignored += 1
            continue
        records.append(Record(line_number, timestamp, match[2], match[3]))
    return records, ignored


def analyze_text(text: str) -> dict:
    """Return a report whose fields contain no original log message text."""
    records, ignored = parse_records(text)
    rounds: list[dict] = []
    attempts: list[dict] = []
    scroll_intervals: list[dict] = []
    scroll_observations: list[dict] = []
    top_intervals: list[float | None] = []
    focus_intervals: list[float | None] = []
    current_round = None
    pending_model = None
    previous_scroll = None
    pending_scroll = None
    last_top = None
    focus_start = None
    question = None
    options = None
    seen_contexts: dict[tuple, int] = {}
    context_ids: dict[tuple, int] = {}
    submit = {"initial_exam_actions": 0, "confirmation_actions": 0,
              "popup_actions": 0, "completion_messages": 0}
    counts = {"scroll_down": 0, "scroll_up": 0, "model_failure_events": 0,
              "unattributed_model_failure_events": 0, "previously_rejected_answer_events": 0,
              "recovery_wait_messages": 0, "foreground_pause_events": 0}

    def close_round(record: Record, outcome: str) -> None:
        nonlocal current_round
        if current_round is None or current_round["outcome"] != "open":
            return
        current_round.update(end_line=record.line, end_time=record.time.isoformat(timespec="milliseconds"),
                             active_seconds=seconds(current_round["_start"], record.time),
                             outcome=outcome, _end=record.time)

    def finish_model(record: Record, outcome: str, reported: float | None = None) -> bool:
        nonlocal pending_model
        if pending_model is None:
            return False
        pending_model.update(end_line=record.line, outcome=outcome,
                             elapsed_seconds=seconds(pending_model["_start"], record.time),
                             reported_latency_seconds=reported)
        pending_model = None
        return True

    for record in records:
        message = record.message
        if record.level == "DRY" or message.startswith("[试运行]"):
            continue
        if pending_scroll is not None:
            scroll_observations.append({"scroll_line": pending_scroll.line,
                                        "next_event_line": record.line,
                                        "seconds": seconds(pending_scroll.time, record.time)})
            pending_scroll = None
        if message.startswith("自动化启动；"):
            seen_contexts.clear()
            question = options = None
            previous_scroll = last_top = None
        if message.startswith("目标窗口不在前台，"):
            counts["foreground_pause_events"] += 1
            if focus_start is None:
                focus_start = record.time
        elif message.startswith("目标窗口已回到前台，") and focus_start is not None:
            focus_intervals.append(seconds(focus_start, record.time))
            focus_start = None

        if message == "章节测验已滚动到顶部":
            last_top = record
        if message.startswith("章节测验开始："):
            if current_round is not None:
                close_round(record, "superseded_by_next_round")
                current_round["next_round_start_gap_seconds"] = seconds(current_round["_end"], record.time)
                current_round["start_to_next_start_seconds"] = seconds(current_round["_start"], record.time)
            if last_top is not None:
                top_intervals.append(seconds(last_top.time, record.time))
                last_top = None
            current_round = {"round_index": len(rounds) + 1, "start_line": record.line,
                             "start_time": record.time.isoformat(timespec="milliseconds"),
                             "end_line": None, "end_time": None, "outcome": "open",
                             "active_seconds": None, "start_to_next_start_seconds": None,
                             "next_round_start_gap_seconds": None, "scroll_count": 0,
                             "_start": record.time, "_end": None}
            rounds.append(current_round)
            question = options = None
        elif re.match(r"^章节测验第 \d+ 次重做：", message):
            close_round(record, "retry_started")

        question_match = QUESTION.match(message)
        if question_match:
            question = tuple(re.sub(r"\s+", " ", part).strip() for part in question_match.groups())
            options = None
        elif message.startswith("选项：") and question is not None:
            options = re.sub(r"\s+", " ", message[3:]).strip()
        model_match = MODEL_START.match(message)
        if model_match:
            # Missing/truncated question evidence cannot establish an identical context.
            context = ((question, options, int(model_match[2]))
                       if question and question[0] == model_match[1] and options else None)
            repeated = None
            signature_id = None
            if context is not None:
                repeated = context in seen_contexts
                seen_contexts[context] = seen_contexts.get(context, 0) + 1
                signature_id = context_ids.setdefault(context, len(context_ids) + 1)
            pending_model = {"start_line": record.line, "end_line": None,
                             "round_index": current_round["round_index"] if current_round else None,
                             "context_id": signature_id, "same_logged_context_repeat": repeated,
                             "outcome": "incomplete", "elapsed_seconds": None,
                             "reported_latency_seconds": None, "timing_source": "solve_marker_to_outcome",
                             "_start": record.time}
            attempts.append(pending_model)
        if message.startswith("LLM 答题失败："):
            counts["model_failure_events"] += 1
            if "模型再次返回平台未通过的多选整组" in message:
                counts["previously_rejected_answer_events"] += 1
            if not finish_model(record, "failed"):
                counts["unattributed_model_failure_events"] += 1
            close_round(record, "model_failed")
        latency_match = ANSWER_LATENCY.match(message) or POPUP_LATENCY.match(message)
        actual_model_outcome = False
        if latency_match:
            latency = float(latency_match[1])
            matched = finish_model(record, "answered", latency)
            actual_model_outcome = matched or latency > 0 or message.startswith("LLM 选择：")
            # A positive latency distinguishes an unmarked solve from reused answers.
            # The explicit popup LLM marker establishes a solve even when rounded to 0.0s.
            if not matched and (latency > 0 or message.startswith("LLM 选择：")):
                attempts.append({"start_line": None, "end_line": record.line,
                                 "round_index": current_round["round_index"] if current_round else None,
                                 "context_id": None, "same_logged_context_repeat": None,
                                 "outcome": "answered", "elapsed_seconds": latency,
                                 "reported_latency_seconds": latency, "timing_source": "reported_latency"})
        if message.startswith("测验等待恢复："):
            counts["recovery_wait_messages"] += 1
            close_round(record, "recovery_wait")
        if message.startswith(SUCCESS_MARKERS):
            submit["completion_messages"] += 1
            close_round(record, "completed")
        action = SUBMIT_CLICK.match(message)
        if message == "已触发当前正文原生提交入口，等待平台确认":
            submit["initial_exam_actions"] += 1
        elif action:
            description = action[1]
            key = ("initial_exam_actions" if description == "提交章节测验" else
                   "confirmation_actions" if description.startswith("确认提交") else "popup_actions")
            submit[key] += 1

        if (message.startswith(SCAN_BOUNDARIES) or re.match(r"^章节测验第 \d+ 次重做：", message)
                or model_match or actual_model_outcome
                or message.startswith(SUCCESS_MARKERS)):
            previous_scroll = None
        if message in {"滚动页面（下）", "滚动页面（上）"}:
            direction = "down" if "下" in message else "up"
            counts[f"scroll_{direction}"] += 1
            if current_round is not None and current_round["outcome"] == "open":
                current_round["scroll_count"] += 1
            if previous_scroll is not None and previous_scroll.message == message:
                scroll_intervals.append({"start_line": previous_scroll.line, "end_line": record.line,
                                         "direction": direction,
                                         "seconds": seconds(previous_scroll.time, record.time)})
            previous_scroll = pending_scroll = record

    if records:
        close_round(records[-1], "incomplete_at_log_end")
    for row in rounds:
        row_attempts = [attempt for attempt in attempts if attempt["round_index"] == row["round_index"]]
        measured = [attempt["elapsed_seconds"] for attempt in row_attempts
                    if attempt["elapsed_seconds"] is not None]
        row["model_solve_attempt_count"] = len(row_attempts)
        row["same_logged_context_repeats"] = sum(attempt["same_logged_context_repeat"] is True
                                                for attempt in row_attempts)
        row["model_seconds"] = round(sum(measured), 3) if len(measured) == len(row_attempts) else None
        row["non_model_active_seconds"] = (round(row["active_seconds"] - row["model_seconds"], 3)
                                           if row["active_seconds"] is not None and row["model_seconds"] is not None
                                           and row["active_seconds"] >= row["model_seconds"] else None)
    model_rounds = [row for row in rounds if row["model_solve_attempt_count"]]
    for row in [*rounds, *attempts]:
        for key in list(row):
            if key.startswith("_"):
                del row[key]
    submit["total_submit_actions"] = sum(submit[key] for key in
                                        ("initial_exam_actions", "confirmation_actions", "popup_actions"))
    return {
        "schema_version": 1,
        "coverage": {"line_count": len(text.splitlines()), "parsed_line_count": len(records),
                     "ignored_line_count": ignored,
                     "timestamp_regressions": sum(b.time < a.time for a, b in zip(records, records[1:])),
                     "first_time": records[0].time.isoformat(timespec="milliseconds") if records else None,
                     "last_time": records[-1].time.isoformat(timespec="milliseconds") if records else None,
                     "observed_seconds": seconds(records[0].time, records[-1].time) if records else None},
        "counts": counts,
        "scroll": {"scan_cadence_seconds": timing_summary(row["seconds"] for row in scroll_intervals),
                   "to_next_logged_event_seconds": timing_summary(row["seconds"] for row in scroll_observations),
                   "top_marker_to_exam_start_seconds": timing_summary(top_intervals),
                   "cadence_intervals": scroll_intervals,
                   "next_event_intervals": scroll_observations,
                   "unobserved_final_scroll": pending_scroll is not None},
        "model": {"solve_attempt_count": len(attempts),
                  "incomplete_attempt_count": sum(row["outcome"] == "incomplete" for row in attempts),
                  "same_logged_context_repeats": sum(row["same_logged_context_repeat"] is True for row in attempts),
                  "unverifiable_context_count": sum(row["same_logged_context_repeat"] is None for row in attempts),
                  "solve_elapsed_seconds": timing_summary(row["elapsed_seconds"] for row in attempts),
                  "attempts": attempts},
        "recovery": {"model_round_count": len(model_rounds),
                     "active_seconds": timing_summary(row["active_seconds"] for row in model_rounds
                                                      if row["outcome"] != "incomplete_at_log_end"),
                     "start_to_next_start_seconds": timing_summary(row["start_to_next_start_seconds"] for row in model_rounds),
                     "outcome_to_next_start_seconds": timing_summary(row["next_round_start_gap_seconds"] for row in model_rounds),
                     "rounds": rounds},
        "foreground": {"completed_pause_seconds": timing_summary(focus_intervals),
                       "open_pause_at_log_end": focus_start is not None,
                       "open_pause_observed_seconds": seconds(focus_start, records[-1].time)
                       if focus_start is not None and records else None},
        "submission": submit,
        "definitions": {
            "scan_cadence_seconds": "Consecutive same-direction scroll markers; reset at round/model/review/focus boundaries. Includes recognition and settling; not pure OCR time.",
            "to_next_logged_event_seconds": "Scroll to the next non-dry log event; a partial observation, not pure OCR time.",
            "active_seconds": "Exam-start marker to first retry/model-failure/wait/completion marker, or last observed event if incomplete.",
            "start_to_next_start_seconds": "Full observed round cycle including recovery delay and re-entry work; may include foreground pauses.",
            "solve_attempt_count": "Explicit solve markers plus positive reported answer latencies and explicit popup LLM outcomes. Internal chat/HTTP retries are not separately logged.",
            "same_logged_context_repeats": "Additional solve markers with identical logged question/options/feedback-count evidence within one automation session. Full request equality is unproven.",
            "total_submit_actions": "Logged submit dispatches, counting initial submits and confirmation actions separately; excludes intent, grading text, completion messages and dry runs. Does not prove server acceptance.",
            "p95_seconds": "Nearest-rank percentile; incomplete or negative durations are excluded from timing summaries.",
        },
    }


def analyze_file(path: Path) -> dict:
    raw = path.read_bytes()
    report = analyze_text(raw.decode("utf-8-sig", errors="replace"))
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="Existing local UTF-8 run logs")
    parser.add_argument("--compact", action="store_true", help="Print JSON without indentation")
    args = parser.parse_args(argv)
    try:
        reports = [analyze_file(path) for path in args.logs]
    except OSError:
        print("Unable to read a supplied local log file.", file=sys.stderr)
        return 2
    print(json.dumps({"logs": reports}, ensure_ascii=True, indent=None if args.compact else 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
