"""章节测验的反馈记忆；选项按文本关联，单选/判断才排除，绝不推断多选成员。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .ocr import normalize_text


SINGLE_KINDS={'单选题','判断题'}


def text_identity(text: str) -> str:
    # 保留减号等有语义的标点，不能把不同题目或选项合并。
    return ''.join(normalize_text(text).casefold().split())


def question_identity(question) -> str:
    if not question.complete or not question.text or len(question.options)<2:
        return ''
    texts=[text_identity(o.text) for o in question.options]
    if not all(texts) or len(set(texts))!=len(texts):
        return ''
    native_key = getattr(question, 'native_key', '')
    identity = ['native', native_key] if native_key else text_identity(question.text)
    raw=json.dumps([question.kind,identity,sorted(texts)],ensure_ascii=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


@dataclass
class RetryRecord:
    kind: str
    wrong: set[str] = field(default_factory=set)
    correct: tuple[str,...] = ()


@dataclass
class WrongAnswerRetryPlan:
    targets: dict[str, str]
    answers: dict[str, tuple[str, ...]]


@dataclass
class ExamRetryMemory:
    records: dict[str,RetryRecord] = field(default_factory=dict)
    redo_multi: set[str] = field(default_factory=set)

    def observe(self, feedback) -> bool:
        q=feedback.question
        key=question_identity(q)
        options={o.letter:text_identity(o.text) for o in q.options}
        if not key or not feedback.answer or any(a not in options for a in feedback.answer):
            return False
        if feedback.verdict not in {'wrong','correct','partial'}:
            return False
        if q.kind not in SINGLE_KINDS and feedback.verdict!='correct':
            if q.kind=='多选题': self.redo_multi.add(key)
            return False
        if q.kind in SINGLE_KINDS and len(feedback.answer)!=1:
            return False
        record=self.records.setdefault(key,RetryRecord(q.kind))
        chosen={options[a] for a in feedback.answer}
        if feedback.verdict=='wrong' and q.kind in SINGLE_KINDS:
            if chosen.intersection(record.correct):
                raise ValueError('同一选项的正确和错误反馈冲突，停止排除')
            record.wrong.update(chosen)
            return True
        if feedback.verdict=='correct':
            if chosen.intersection(record.wrong):
                raise ValueError('同一选项的错误和正确反馈冲突，停止排除')
            if record.correct and set(record.correct) != chosen:
                raise ValueError('同一题目两次正确答案不同，停止复用')
            record.correct=tuple(sorted(chosen))
            self.redo_multi.discard(key)
        return False

    def excluded(self, question) -> set[str]:
        if question.kind not in SINGLE_KINDS:
            return set()
        record=self.records.get(question_identity(question))
        return {o.letter for o in question.options if record and text_identity(o.text) in record.wrong}

    def confirmed(self, question) -> list[str]:
        record=self.records.get(question_identity(question))
        if not record or not record.correct:
            return []
        return [o.letter for o in question.options if text_identity(o.text) in record.correct]

    def wrong_answer_plan(self, feedback) -> WrongAnswerRetryPlan | None:
        """各道错题独立排除自己的错误选项，同一轮同时推进；正确题固定。"""
        answers = {}
        targets = {}
        for item in sorted(feedback, key=lambda f: int(f.question.number)):
            q = item.question
            key = question_identity(q)
            options = {o.letter: text_identity(o.text) for o in q.options}
            if not key or not item.answer or any(a not in options for a in item.answer):
                raise ValueError('批改与完整题目未绑定，等待重新盘点')
            if q.kind not in SINGLE_KINDS:
                continue
            if item.verdict not in {'correct', 'wrong'} or len(item.answer) != 1:
                raise ValueError('单选/判断批改不明确，等待重新盘点')
            answers[key] = tuple(options[a] for a in item.answer)
            if item.verdict == 'wrong':
                remaining = [o for o in q.options if o.letter not in self.excluded(q)]
                if not remaining:
                    raise ValueError(f'第 {q.number} 题全部选项均被判错，等待核验批改或题目变化')
                targets[key] = q.number
                answers[key] = (text_identity(remaining[0].text),)
        return WrongAnswerRetryPlan(targets, answers) if targets else None

    def load(self, path: Path, scope: str) -> None:
        if not scope:
            return
        try:
            stored=json.loads(path.read_text(encoding='utf-8')).get(scope,{})
            for key,item in stored.items():
                if not isinstance(item,dict) or item.get('kind') not in SINGLE_KINDS:
                    continue
                wrong,correct=item.get('wrong',[]),item.get('correct',[])
                if (not isinstance(key,str) or len(key)!=64 or
                    not isinstance(wrong,list) or not isinstance(correct,list) or
                    len(correct)>1 or not all(isinstance(x,str) and x for x in wrong+correct) or
                    set(wrong).intersection(correct)):
                    continue
                self.records[key]=RetryRecord(item['kind'],set(wrong),tuple(correct))
        except (OSError,ValueError,TypeError,AttributeError):
            return

    def save(self, path: Path, scope: str) -> None:
        if not scope:
            return
        try:
            data=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            if not isinstance(data,dict): data={}
            data[scope]={k:dict(kind=r.kind,wrong=sorted(r.wrong),correct=list(r.correct))
                         for k,r in self.records.items() if r.kind in SINGLE_KINDS}
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(path)
        except (OSError,ValueError,TypeError):
            return
