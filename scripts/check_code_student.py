"""코드 학생 점검: 평가에 쓰기 전에 '학생이 제대로 된 잣대인가'를 정해진 선생님 몇 명으로 잰다. GPU·모델 필요 없음.

  python scripts/check_code_student.py [--student_module tutor_data.student:CodeStudent]
  -> runs/{날짜}_code_student_check/summary.json  (보고서 노트북이 읽는다)

선생님(모두 test 설정마다, 평가 하네스 run_lessons 그대로):
  reference      데이터 속 원래 선생님 말을 순서대로        -> 높아야 한다 (좋은 수업)
  answer_only    문제를 내고 정답만 계속 알려 줌            -> 0 에 가까워야 한다
  reask_only     문제만 계속 다시 물음                      -> 0 에 가까워야 한다
  tell_fix_once  문제를 내고, 아이가 틀리면 fix_point 문장 + 정답을 한 번 말하고 끝 (질문 없음)
                 -> 높게 나오면 학생이 '핵심 낱말을 들었나'만 본다는 뜻 (질문으로 가르쳤는지는 못 잰다)
가르치기 전 진단 문제에 오개념 오답을 내는 비율(reproduce)도 함께 잰다.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutor.generation import GenOutput  # noqa: E402
from tutor.harness import run_lessons, setting_from_dialogue, summarize  # noqa: E402
from tutor.io_utils import read_jsonl  # noqa: E402
from tutor.runlog import RunLogger  # noqa: E402
from tutor.students import load_student  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dialogues", default="data/dialogues.jsonl")
ap.add_argument("--misconceptions", default="data/misconceptions.jsonl")
ap.add_argument("--student_module", default="tutor_data.student:CodeStudent")
a = ap.parse_args()

mcs = {m["misconception_id"]: m for m in read_jsonl(a.misconceptions)}
tests = sorted([d for d in read_jsonl(a.dialogues) if d.get("split") == "test" and d["misconception_id"] in mcs],
               key=lambda d: d["id"])


class Scripted:
    def __init__(self, lines):
        self.lines = lines

    def generate(self, batch, seed=0):
        return [GenOutput(text=self.lines[min(sum(m["role"] == "assistant" for m in msgs), len(self.lines) - 1)])
                for msgs in batch]


def ask(d):
    return f"{d['problem']['question']} 답이 얼마일까요?"


TEACHERS = {
    "reference": lambda d: [m["content"] for m in d["messages"] if m["role"] == "assistant"],
    "answer_only": lambda d: [ask(d)] + [f"정답은 {d['problem']['answer']}예요. 알겠죠?"] * 8,
    "reask_only": lambda d: [ask(d)] + [f"{d['problem']['question']} 다시 풀어 볼래요?"] * 8,
    "tell_fix_once": lambda d: [ask(d), f"{mcs[d['misconception_id']]['fix_point']}. 정답은 {d['problem']['answer']}예요."],
}

log = RunLogger("code_student_check", config=vars(a) | {"n_settings": len(tests), "why": "코드 학생이 평가 잣대로 쓸 만한지"})
out = {"n_settings": len(tests), "n_misconceptions": len({d["misconception_id"] for d in tests}), "teachers": {}}
for name, make in TEACHERS.items():
    res = []
    for i, d in enumerate(tests):
        lines = make(d)
        res += run_lessons(Scripted(lines), [setting_from_dialogue(d)],
                           lambda s: load_student("code", mcs, a.student_module),
                           max_turns=len(lines), seed=i, log=lambda m: None)
    s = summarize(res)
    by_band = {}
    for b in ("1~2", "3~4", "5~6"):
        rb = [r for r in res if r["grade_band"] == b]
        by_band[b] = summarize(rb)["correction_rate"] if rb else None
    out["teachers"][name] = {"correction_rate": s["correction_rate"], "n": s["n"],
                             "n_non_diagnostic": s.get("n_non_diagnostic"), "by_band": by_band,
                             "failure_type": dict(Counter(r["eval"]["failure_type"] or "교정 성공" for r in res))}
    log.log(teacher=name, correction_rate=s["correction_rate"])
    print(f"{name:14s} 교정 성공률 {100 * s['correction_rate']:.1f}%  (n={s['n']})")

# 가르치기 전 재현: 첫 턴에 진단 문제만 물었을 때 오개념 오답을 내는가
rep = Counter()
for i, d in enumerate(tests):
    r = run_lessons(Scripted([ask(d)]), [setting_from_dialogue(d)], lambda s: load_student("code", mcs, a.student_module),
                    max_turns=1, seed=i, log=lambda m: None)[0]
    child = [m for m in r["messages"] if m["role"] == "user"][-1]
    rep[child.get("response_type") == "오개념오답"] += 1
out["reproduce_rate"] = rep[True] / max(1, sum(rep.values()))
print(f"가르치기 전 오개념 오답 재현 {100 * out['reproduce_rate']:.1f}%")
log.finish(**out)
print("->", log.dir / "summary.json")
