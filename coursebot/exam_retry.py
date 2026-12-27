"""章节测验的反馈记忆；选项按文本关联，单选/判断才排除，绝不推断多选成员。"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from .ocr import normalize_text


SINGLE_KINDS={'单选题','判断题'}
TEXT_KINDS={'填空题','简答题'}


def _text_answer(answer, count: int) -> tuple[str, ...] | None:
    """文本答案按实际空序保留；空格、逗号及重复值都不是分隔符。"""
    if (not isinstance(answer, (list, tuple)) or len(answer) != count
            or any(not isinstance(value, str) or not value.strip() for value in answer)):
        return None
    return tuple(value.strip() for value in answer)


class MultiAnswersExhausted(ValueError):
    """真实批改已覆盖本题全部非空整组，须等待新证据，不再重复候选。"""


_TRAILING_PUNCTUATION = '.。．,，;；:：、!！?？…'


def text_identity(text: str) -> str:
    # 保留减号等有语义的标点，不能把不同题目或选项合并；只忽略末尾句读标点，
    # 避免 OCR 在滚屏/裁切时漏掉末尾句号，把同一题判成题面变化。
    return ''.join(normalize_text(text).casefold().split()).rstrip(_TRAILING_PUNCTUATION)


def question_identity(question) -> str:
    if question.kind in TEXT_KINDS:
        fields = getattr(question, 'text_fields', None)
        identity = getattr(question, 'text_identity', '')
        if (not question.complete or not isinstance(question.text, str) or not question.text.strip()
                or not isinstance(fields, list) or not fields
                or any(not isinstance(item, dict) or type(item.get('index')) is not int for item in fields)
                or [item['index'] for item in fields] != list(range(1, len(fields)+1))
                or not isinstance(identity, str) or re.fullmatch(r'[0-9a-fA-F]{64}', identity) is None):
            return ''
        return identity.lower()
    if not question.complete or not question.text or len(question.options)<2:
        return ''
    texts=[text_identity(o.text) for o in question.options]
    if not all(texts) or len(set(texts))!=len(texts):
        return ''
    native_key = getattr(question, 'native_key', '')
    identity = ['native', native_key] if native_key else text_identity(question.text)
    if getattr(question, 'parent_number', '') or getattr(question, 'child_number', ''):
        case_identity = getattr(question, 'case_identity', '')
        if (not native_key or not isinstance(case_identity, str) or not re.fullmatch(r'[0-9a-f]{64}', case_identity)
                or question.number != f'{question.parent_number}.{question.child_number}'):
            return ''
        identity = ['case', case_identity, native_key, question.number, text_identity(question.text)]
    raw=json.dumps([question.kind,identity,sorted(texts)],ensure_ascii=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


@dataclass
class RetryRecord:
    kind: str
    wrong: set[str] = field(default_factory=set)
    correct: tuple[str,...] = ()
    text_correct: tuple[str, ...] = ()
    text_field_count: int = 0


@dataclass
class WrongAnswerRetryPlan:
    targets: dict[str, str]
    answers: dict[str, tuple[str, ...]]


@dataclass
class ExamRetryMemory:
    records: dict[str,RetryRecord] = field(default_factory=dict)
    redo_multi: set[str] = field(default_factory=set)
    multi_feedback: dict[str, dict[tuple[str, ...], str]] = field(default_factory=dict)
    text_feedback: dict[str, dict[tuple[str, ...], str]] = field(default_factory=dict)

    def observe(self, feedback) -> bool:
        q=feedback.question
        key=question_identity(q)
        if q.kind in TEXT_KINDS:
            if (not key or not isinstance(feedback.verdict, str)
                    or feedback.verdict not in {'wrong', 'correct', 'partial'}):
                return False
            count = len(q.text_fields)
            chosen = _text_answer(feedback.answer, count)
            if chosen is None:
                return False
            record = self.records.get(key)
            if record and (record.kind != q.kind or record.text_field_count != count):
                raise ValueError('文本题身份与题型或空数不一致，等待核验')
            failed = self.text_feedback.get(key, {})
            correct = record.text_correct if record else ()
            if feedback.verdict == 'correct':
                if chosen in failed:
                    raise ValueError('同一文本整组的未通过和正确反馈冲突，等待核验')
                if correct and correct != chosen:
                    raise ValueError('同一文本题两次正确答案不同，停止复用')
            elif correct == chosen:
                raise ValueError('同一文本整组的正确和未通过反馈冲突，等待核验')
            record = self.records.setdefault(key, RetryRecord(q.kind, text_field_count=count))
            if feedback.verdict == 'correct':
                record.text_correct = chosen
            else:
                self.text_feedback.setdefault(key, {})[chosen] = feedback.verdict
            return False
        options={o.letter:text_identity(o.text) for o in q.options}
        if not key or not feedback.answer or any(a not in options for a in feedback.answer):
            return False
        if feedback.verdict not in {'wrong','correct','partial'}:
            return False
        chosen={options[a] for a in feedback.answer}
        if q.kind not in SINGLE_KINDS and feedback.verdict!='correct':
            if q.kind=='多选题':
                record = self.records.get(key)
                if record and set(record.correct) == chosen:
                    raise ValueError('同一多选整组的正确和未通过反馈冲突，等待核验')
                self.redo_multi.add(key)
                self.multi_feedback.setdefault(key, {})[tuple(sorted(chosen))] = feedback.verdict
            return False
        if q.kind in SINGLE_KINDS and len(feedback.answer)!=1:
            return False
        record=self.records.setdefault(key,RetryRecord(q.kind))
        if feedback.verdict=='wrong' and q.kind in SINGLE_KINDS:
            if chosen.intersection(record.correct):
                raise ValueError('同一选项的正确和错误反馈冲突，停止排除')
            record.wrong.update(chosen)
            return True
        if feedback.verdict=='correct':
            if q.kind=='多选题' and tuple(sorted(chosen)) in self.multi_feedback.get(key, {}):
                raise ValueError('同一多选整组的未通过和正确反馈冲突，等待核验')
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
        if not record or record.kind != question.kind or not record.correct:
            return []
        available = {text_identity(o.text) for o in question.options}
        # 持久化文本必须完整映射，不能把一组正确答案截断成当前选项的交集。
        if not set(record.correct).issubset(available):
            return []
        return [o.letter for o in question.options if text_identity(o.text) in record.correct]

    def confirmed_text(self, question) -> list[str]:
        if question.kind not in TEXT_KINDS:
            return []
        record = self.records.get(question_identity(question))
        if (not record or record.kind != question.kind
                or record.text_field_count != len(question.text_fields)
                or _text_answer(record.text_correct, len(question.text_fields)) is None):
            return []
        return list(record.text_correct)

    def failed_text_groups(self, question) -> list[tuple[list[str], str]]:
        """仅返回平台真实未通过的有序整组，不排除字符或生成文本候选。"""
        if question.kind not in TEXT_KINDS:
            return []
        key = question_identity(question)
        record = self.records.get(key)
        if not key or not record or record.kind != question.kind or record.text_field_count != len(question.text_fields):
            return []
        return [(list(answer), verdict) for answer, verdict in sorted(self.text_feedback.get(key, {}).items())
                if verdict in {'wrong', 'partial'} and _text_answer(answer, record.text_field_count) is not None]

    def next_multi_answer(self, question, *, force: bool = False, after: int = 2) -> list[str] | None:
        """多选按实际顺序从大整组到单项推进，只跳过真实判错/部分正确整组。"""
        if question.kind != '多选题':
            return None
        key = question_identity(question)
        if not key:
            return None
        letters = [o.letter for o in question.options]
        texts = [text_identity(o.text) for o in question.options]
        if (len(set(letters)) != len(letters) or
                any(not isinstance(letter, str) or letter not in 'ABCDEFGH' or len(letter) != 1
                    for letter in letters)):
            return None
        correct = self.confirmed(question)
        if correct:
            return correct
        if not 2 <= len(letters) <= 8:
            return None
        failed = {answer for answer, verdict in self.multi_feedback.get(key, {}).items()
                  if verdict in {'wrong', 'partial'} and set(answer).issubset(texts)}
        if not force and len(failed) < max(1, int(after)):
            return None
        for size in range(len(letters), 0, -1):
            for indices in combinations(range(len(letters)), size):
                if tuple(sorted(texts[index] for index in indices)) not in failed:
                    return [letters[index] for index in indices]
        raise MultiAnswersExhausted(f'第 {question.number} 题全部非空多选整组均已实际未通过，保留批改等待核验')

    def failed_multi_groups(self, question) -> list[tuple[list[str], str]]:
        """只重映射实际批改过的整组；不生成候选、不推断或排除成员。"""
        if question.kind != '多选题':
            return []
        groups = self.multi_feedback.get(question_identity(question), {})
        options = {text_identity(o.text): o.letter for o in question.options}
        return sorted([(sorted(options[text] for text in texts), verdict)
                       for texts, verdict in groups.items() if set(texts).issubset(options)], key=lambda item: item[0])

    def wrong_answer_plan(self, feedback, *, enable_multi: bool = False,
                          multi_after: int = 2, force_multi: set[str] | None = None) -> WrongAnswerRetryPlan | None:
        """单选排除错项、多选跳过失败整组；各题同轮推进，正确题固定。"""
        answers = {}
        targets = {}
        def order(item):
            number = item.question.number
            if not isinstance(number, str) or not re.fullmatch(r'[1-9]\d*(?:\.[1-9]\d*)?', number):
                raise ValueError('批改题号或案例子题路径无效，等待重新盘点')
            return tuple(map(int, number.split('.')))
        for item in sorted(feedback, key=order):
            q = item.question
            key = question_identity(q)
            if q.kind in TEXT_KINDS:
                if (not key or not isinstance(item.verdict, str)
                        or item.verdict not in {'correct', 'wrong', 'partial'}
                        or _text_answer(item.answer, len(q.text_fields)) is None):
                    raise ValueError('文本题批改与完整空序未绑定，等待重新盘点')
                self.observe(item)
                continue
            options = {o.letter: text_identity(o.text) for o in q.options}
            if not key or not item.answer or any(a not in options for a in item.answer):
                raise ValueError('批改与完整题目未绑定，等待重新盘点')
            if q.kind == '多选题' and enable_multi:
                if item.verdict not in {'correct', 'wrong', 'partial'}:
                    raise ValueError('多选整组批改不明确，等待重新盘点')
                # feedback 参数本身也是实际批改证据；即使调用方尚未盘入记忆，
                # 也不能再次选中这一已失败整组。重复盘点同组保持幂等。
                self.observe(item)
                chosen = tuple(sorted({options[a] for a in item.answer}))
                record = self.records.get(key)
                correct = self.confirmed(q)
                if item.verdict == 'correct':
                    if chosen in self.multi_feedback.get(key, {}):
                        raise ValueError('同一多选整组的未通过和正确反馈冲突，等待核验')
                    if record and record.correct and set(record.correct) != set(chosen):
                        raise ValueError('同一题目两次正确答案不同，停止复用')
                    answers[key] = chosen
                elif correct:
                    if record and set(record.correct) == set(chosen):
                        raise ValueError('同一多选整组的正确和未通过反馈冲突，等待核验')
                    answers[key] = tuple(options[a] for a in correct)
                else:
                    candidate = self.next_multi_answer(q, force=key in (force_multi or ()), after=multi_after)
                    if candidate:
                        targets[key] = q.number
                        answers[key] = tuple(options[a] for a in candidate)
                continue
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
                if isinstance(item, dict) and item.get('kind') in TEXT_KINDS:
                    count = item.get('text_field_count')
                    correct = item.get('text_correct', [])
                    feedback = item.get('text_feedback', [])
                    if (not isinstance(key, str) or re.fullmatch(r'[0-9a-f]{64}', key) is None
                            or type(count) is not int or count < 1
                            or not isinstance(correct, list) or not isinstance(feedback, list)
                            or (correct and _text_answer(correct, count) is None)
                            or not correct and not feedback):
                        continue
                    parsed = {}
                    for entry in feedback:
                        if not isinstance(entry, dict):
                            break
                        answer = _text_answer(entry.get('answer'), count)
                        if (answer is None or not isinstance(entry.get('verdict'), str)
                                or entry['verdict'] not in {'wrong', 'partial'}):
                            break
                        parsed[answer] = entry['verdict']
                    else:
                        known = self.records.get(key)
                        loaded_correct = _text_answer(correct, count) if correct else ()
                        if (known and (known.kind != item['kind'] or known.text_field_count != count
                                or known.text_correct and loaded_correct and known.text_correct != loaded_correct)):
                            continue
                        confirmed = loaded_correct or (known.text_correct if known else ())
                        combined = {**self.text_feedback.get(key, {}), **parsed}
                        if confirmed and confirmed in combined:
                            continue
                        self.records[key] = RetryRecord(item['kind'], text_correct=confirmed, text_field_count=count)
                        if combined:
                            self.text_feedback[key] = combined
                    continue
                if (isinstance(key,str) and len(key)==64 and isinstance(item,dict)
                        and item.get('kind')=='多选题'):
                    feedback = item.get('whole_feedback', [])
                    correct = item.get('correct', [])
                    if (not isinstance(feedback,list) or len(feedback)>255
                            or not isinstance(correct,list) or len(correct)>8
                            or not all(isinstance(t,str) and text_identity(t) for t in correct)
                            or len({text_identity(t) for t in correct}) != len(correct)
                            or (not feedback and not correct)):
                        continue
                    parsed = {}
                    for entry in feedback:
                        if not isinstance(entry,dict):
                            break
                        answer, verdict = entry.get('answer'), entry.get('verdict')
                        if (not isinstance(answer,list) or not 1 <= len(answer) <= 8
                                or not all(isinstance(t,str) and text_identity(t) for t in answer)
                                or len({text_identity(t) for t in answer}) != len(answer)
                                or verdict not in {'wrong','partial'}):
                            break
                        parsed[tuple(sorted(text_identity(t) for t in answer))] = verdict
                    else:
                        known = self.records.get(key)
                        loaded_correct = tuple(sorted(text_identity(t) for t in correct))
                        if (known and known.correct and loaded_correct
                                and set(known.correct) != set(loaded_correct)):
                            continue
                        confirmed = loaded_correct or (known.correct if known else ())
                        combined = {**self.multi_feedback.get(key, {}), **parsed}
                        if confirmed and confirmed in combined:
                            continue
                        if combined:
                            self.multi_feedback[key] = combined
                        if confirmed:
                            self.records[key] = RetryRecord('多选题', correct=confirmed)
                            self.redo_multi.discard(key)
                        elif combined:
                            self.redo_multi.add(key)
                    continue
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
            multi_keys = set(self.multi_feedback) | {key for key, record in self.records.items()
                if record.kind == '多选题' and record.correct}
            for key in sorted(multi_keys):
                groups = self.multi_feedback.get(key, {})
                record = self.records.get(key)
                correct = record.correct if record and record.kind == '多选题' else ()
                if groups or correct:
                    data[scope][key] = dict(kind='多选题', correct=list(correct), whole_feedback=[
                        dict(answer=list(answer), verdict=verdict) for answer, verdict in sorted(groups.items())])
            for key, record in sorted(self.records.items()):
                if record.kind in TEXT_KINDS and (record.text_correct or self.text_feedback.get(key)):
                    data[scope][key] = dict(kind=record.kind, text_field_count=record.text_field_count,
                        text_correct=list(record.text_correct), text_feedback=[
                            dict(answer=list(answer), verdict=verdict)
                            for answer, verdict in sorted(self.text_feedback.get(key, {}).items())])
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.tmp')
            temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(path)
        except (OSError,ValueError,TypeError):
            return
