"""选择题的完整题面、答案来源及本地精确题库。"""
from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .exam_retry import SINGLE_KINDS
from .ocr import normalize_text

if TYPE_CHECKING:
    from .vision import ExamQuestion

CHOICE_KINDS = SINGLE_KINDS | {"多选题"}
BankKey = tuple[str, str, tuple[str, ...]]


@dataclass(frozen=True)
class ChoiceQuestion:
    kind: str
    stem: str
    options: tuple[tuple[str, str], ...]
    native_key: str = ""
    case_identity: str = ""

    @classmethod
    def from_exam(cls, question: ExamQuestion) -> ChoiceQuestion | None:
        options = tuple(sorted((option.letter, normalize_text(option.text)) for option in question.options))
        stem = normalize_text(question.text)
        if (not question.complete or question.kind not in CHOICE_KINDS or not stem
                or not 2 <= len(options) <= 8
                or tuple(letter for letter, _ in options) != tuple("ABCDEFGH"[:len(options)])
                or any(not content for _, content in options)):
            return None
        return cls(question.kind, stem, options, question.native_key, question.case_identity)

    def bank_key(self) -> BankKey | None:
        contents = tuple(sorted(content for _, content in self.options))
        if self.case_identity or len(set(contents)) != len(contents):
            return None
        return self.kind, self.stem, contents

    def accepts(self, letters: Collection[str], allowed: Collection[str],
                rejected: Collection[frozenset[str]]) -> bool:
        return (bool(letters) and len(set(letters)) == len(letters)
                and set(letters).issubset(allowed)
                and (self.kind not in SINGLE_KINDS or len(letters) == 1)
                and frozenset(letters) not in rejected)


@dataclass(frozen=True)
class ChoiceDecision:
    letters: tuple[str, ...]
    source: str


class LocalAnswerBank:
    def __init__(self, entries: dict[BankKey, tuple[str, ...] | None]):
        self._entries = entries

    @classmethod
    def load(cls, path: Path) -> LocalAnswerBank:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1
                or not isinstance(data.get("questions"), list)):
            raise ValueError("题库需要 version=1 和 questions 数组")
        entries: dict[BankKey, tuple[str, ...] | None] = {}
        for index, row in enumerate(data["questions"], 1):
            if not isinstance(row, dict):
                raise ValueError(f"题库第 {index} 条需要题型、题干、选项和答案")
            kind, stem, options, answer = (row.get(key) for key in ("kind", "question", "options", "answer"))
            if (not isinstance(kind, str) or kind not in CHOICE_KINDS or not isinstance(stem, str)
                    or not normalize_text(stem) or not isinstance(options, list) or not 2 <= len(options) <= 8
                    or not isinstance(answer, list) or not answer
                    or any(not isinstance(content, str) or not normalize_text(content)
                           for content in options + answer)):
                raise ValueError(f"题库第 {index} 条题型或正文无效")
            contents = tuple(sorted(map(normalize_text, options)))
            chosen = tuple(sorted(map(normalize_text, answer)))
            if (len(set(contents)) != len(contents) or len(set(chosen)) != len(chosen)
                    or not set(chosen).issubset(contents) or (kind in SINGLE_KINDS and len(chosen) != 1)):
                raise ValueError(f"题库第 {index} 条答案无法唯一映射到选项")
            key = kind, normalize_text(stem), contents
            entries[key] = chosen if entries.get(key, chosen) == chosen else None
        return cls(entries)

    def match(self, question: ChoiceQuestion) -> tuple[str, ...]:
        key = question.bank_key()
        answer = self._entries.get(key) if key is not None else None
        return tuple(letter for letter, content in question.options if content in answer) if answer else ()


def choose_before_model(
    question: ChoiceQuestion, *, allowed: set[str], rejected: Collection[frozenset[str]],
    planned: Collection[str] | None, confirmed: Collection[str],
    cached: Collection[str], bank: LocalAnswerBank | None,
) -> ChoiceDecision | None:
    verified = confirmed or planned
    if verified is not None:
        if not question.accepts(verified, allowed, rejected):
            raise ValueError("已核验的答案或重做计划与当前题面冲突")
        return ChoiceDecision(tuple(verified), "confirmed" if confirmed else "retry_plan")
    if question.accepts(cached, allowed, rejected):
        return ChoiceDecision(tuple(cached), "current_run")
    if question.kind in SINGLE_KINDS and len(allowed) == 1:
        return ChoiceDecision(tuple(allowed), "single_remaining")
    if bank:
        letters = bank.match(question)
        if question.accepts(letters, allowed, rejected):
            return ChoiceDecision(letters, "local_bank")
    return None
