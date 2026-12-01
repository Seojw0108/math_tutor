"""B 평가 하네스용 코드 학생 (tutor/students.py 의 학생 인터페이스에 맞춘 것).

    python scripts/run_eval.py ... --student code --student_module tutor_data.harness_student:HarnessStudent

인터페이스 (B의 tutor/students.py 맨 위 주석)
    understood: bool
    reset(setting, seed)                 setting = dialogues.jsonl 한 줄(test)의 설정 부분
    respond(messages) -> {"content", "response_type", "expected_answer", "understood"}
    answer_post_check(question) -> str
    is_diagnostic(question) -> bool | None   (선택: 사후 문제가 오개념을 가려내는가)

아이 말과 "알겠다" 판정은 tutor_data.student.CodeStudent 가 그대로 한다 (데이터 생성 때와 같은 학생).
"""
from __future__ import annotations

from .misconceptions import RULES, correct_answer, same_value, wrong_answer
from .student import STYLES, CodeStudent, parse_problem


class HarnessStudent:
    def __init__(self):
        self.understood = False
        self.student: CodeStudent | None = None

    def reset(self, setting: dict, seed: int = 0) -> None:
        persona = setting.get("student_persona") or {}
        style = persona.get("style")
        self.mid = setting["misconception_id"]
        self.op = RULES[self.mid][0]
        self.student = CodeStudent(
            self.mid,
            style=style if style in STYLES else "짧게 대답",
            slang=bool(persona.get("slang")),
            seed=seed,
            split=setting.get("split") or "test",
        )
        self.understood = False

    def respond(self, messages: list[dict]) -> dict:
        teacher = messages[-1]["content"]
        if "</think>" in teacher:  # thinking 이 본문에 섞여 온 경우
            teacher = teacher.split("</think>", 1)[1]
        out = self.student.respond(teacher.strip())
        self.understood = self.student.corrected
        expected = None
        if self.student.last_answer is not None and self.student.last_problem is not None:
            expected = correct_answer(self.op, self.student.last_problem)  # 이번 턴에 푼 문제의 정답
        return {"content": out["content"], "response_type": out["response_type"],
                "expected_answer": expected, "understood": self.understood}

    def _problem(self, question: str):
        p = parse_problem(self.op, question)
        if p is None:
            return None
        try:
            correct_answer(self.op, p)
            wrong_answer(self.mid, p)
        except (ValueError, ZeroDivisionError, IndexError):
            return None
        return p

    def answer_post_check(self, question: str) -> str:
        p = self._problem(question)
        if p is None:
            return "모르겠어요"
        return correct_answer(self.op, p) if self.understood else wrong_answer(self.mid, p)

    def is_diagnostic(self, question: str) -> bool | None:
        p = self._problem(question)
        if p is None:
            return None
        return not same_value(correct_answer(self.op, p), wrong_answer(self.mid, p))
