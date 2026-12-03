"""데모 웹페이지(index.html)가 재생할 수업 기록을 뽑아 페이지 안(DEMO_DATA 표시 사이)에 넣는다.

원본(Base+프롬프트)과 우리 모델(Qwen3.5-4B + LoRA r64 SFT)이 같은 test 수업(같은 오개념·학생 성격·시드)을
각자 진행한 기록을 수업 id로 짝짓는다. 두 수업은 따로 진행됐으므로 아이 대답은 양쪽이 다를 수 있다.

  python 발표자료/demo/make_demo_data.py                 # 기본: 데모_테스트질문.md 의 문제 중 우리 모델이 고친 6개
  python 발표자료/demo/make_demo_data.py --ids 2수01-06_0011 6수01-13_0034
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "기본실험/원본_서버/QwenLearn/external/math_tutor/runs/20261202_eval_base_prompt_code_code84/dialogues.jsonl"
OURS = ROOT / "QwenLearn/external/math_tutor/runs/20261203_eval_sft_code_code84_r64/dialogues.jsonl"

# 기본실험/데모_테스트질문.md 의 9문제 (test 수업 id). 앞의 6개는 우리 모델이 고친 수업.
DEMO_IDS = ["2수01-04_0024", "2수01-06_0011", "4수01-03_0092", "4수01-13_0001", "6수01-13_0034", "6수01-08_0060",
            "2수01-03_0019", "4수01-05_0037", "6수01-04_0001"]
# 직접 입력 모드에서 아이가 처음 할 말 (같은 9문제)
CHILD_LINES = {
    "2수01-04_0024": "13은 10과 23으로 가를 수 있어요.",
    "2수01-03_0019": "7971보다 100 큰 수는 71071이에요.",
    "2수01-06_0011": "67 + 25는 812예요.",
    "4수01-03_0092": "565 − 487은 122예요.",
    "4수01-13_0001": "6.537에서 3은 3을 나타내요.",
    "4수01-05_0037": "72 ÷ 9는 7이에요.",
    "6수01-13_0034": "7.3 × 5는 365예요.",
    "6수01-04_0001": "63과 90의 최대공약수는 3이에요.",
    "6수01-08_0060": "1/11 + 4/7은 5/18이에요.",
}


def load(p):
    return {d["id"]: d for d in map(json.loads, open(p, encoding="utf-8"))}


def side(d):
    msgs = [{"role": m["role"], "content": m["content"], "type": m.get("response_type")}
            for m in d["messages"] if m["role"] != "system"]
    e, pc = d["eval"], d["post_check"]
    return {"messages": msgs, "corrected": e["corrected"], "understood_turn": e.get("understood_turn"),
            "failure": e.get("failure_type"),
            "post": {"question": pc["question"], "answer": pc["answer"], "child": pc.get("student_answer")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=DEMO_IDS[:6])
    ap.add_argument("--out", default=str(Path(__file__).with_name("index.html")), help="데이터를 채울 페이지")
    a = ap.parse_args()
    try:
        from tutor_data.catalog import CATALOG
        mis = {m["misconception_id"]: m for m in CATALOG}
    except Exception as ex:  # 카탈로그 없이도 동작
        print("오개념 설명 없이 진행:", ex)
        mis = {}
    # 예전 8개 오개념(뺄셈·분수 덧셈 등)은 CATALOG 에 이름이 없어서 data/misconceptions.jsonl 로 채운다
    jl = ROOT / "data/misconceptions.jsonl"
    if jl.exists():
        for m in map(json.loads, open(jl, encoding="utf-8")):
            if not mis.get(m["misconception_id"], {}).get("rule"):
                mis[m["misconception_id"]] = m
    base, ours = load(BASE), load(OURS)
    lessons = []
    for i in a.ids:
        b, o = base[i], ours[i]
        m = mis.get(o["misconception_id"], {})
        lessons.append({
            "id": i, "grade_band": o["grade_band"], "standard_name": o["standard_name"],
            "problem": o["problem"]["question"], "answer": o["problem"]["answer"],
            "wrong": o["problem"]["wrong_answer"],
            "misconception": m.get("name", o["misconception_id"]), "rule": m.get("rule", ""),
            "persona": o["student_persona"]["style"],
            "base": side(b), "ours": side(o),
        })
    presets = [{"id": i, "grade_band": ours[i]["grade_band"], "standard_name": ours[i]["standard_name"],
                "child": CHILD_LINES[i]} for i in DEMO_IDS]
    def dump(x):  # </script> 가 글 속에 있어도 안전하게
        return json.dumps(x, ensure_ascii=False).replace("</", "<\\/")
    src = {"base": BASE.relative_to(ROOT).as_posix(), "ours": OURS.relative_to(ROOT).as_posix()}
    block = ("<!-- DEMO_DATA_START: make_demo_data.py 가 이 사이를 채운다 -->\n<script>\n"
             f"window.DEMO_SOURCE = {dump(src)};\nwindow.DEMO_LESSONS = {dump(lessons)};\n"
             f"window.DEMO_PRESETS = {dump(presets)};\n</script>\n<!-- DEMO_DATA_END -->")
    page = Path(a.out).read_text(encoding="utf-8")
    page, n = re.subn(r"<!-- DEMO_DATA_START.*?<!-- DEMO_DATA_END -->", lambda _: block, page, flags=re.S)
    assert n == 1, "index.html 에서 DEMO_DATA 표시를 못 찾았어요"
    Path(a.out).write_text(page, encoding="utf-8")
    for l in lessons:
        print(l["id"], l["problem"], "| 원본", l["base"]["corrected"], len(l["base"]["messages"]) // 2,
              "턴 | 우리", l["ours"]["corrected"], len(l["ours"]["messages"]) // 2, "턴")
    print("->", a.out)


if __name__ == "__main__":
    main()
