"""AI 심사 견적: API 키 없이 Claude Code 세션(에이전트)이 블라인드로 채점할 표본 묶음을 만들고, 점수를 모은다.

정식 AI 심사(tutor/judge.py, JUDGE_* 환경 변수)를 못 쓸 때 쓰는 견적용이다.
채점자는 데이터 생성 모델(Opus)과 같은 Claude 계열이라 점수가 후할 수 있다 -> 모델 간 '상대 비교'로만 본다.

  python scripts/blind_judge_pack.py make --evals "runs/*_eval_*_code_code84" --per_model 8 --out results/blind_judge
    -> pack.md (채점자에게 줄 섞인 대화, 모델 이름 없음), key.json (번호 -> 모델, 채점자에게 주지 않음)
  (채점자가 results/blind_judge/scores.json 에 {"번호": {"empathy":n, ..., "math_error": bool, "reason": ".."}} 저장)
  python scripts/blind_judge_pack.py score --out results/blind_judge
    -> report.md (모델별 6항목 평균, 수학 내용 오류 비율)
"""
import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutor.io_utils import read_jsonl  # noqa: E402
from tutor.prompts import RUBRIC, RUBRIC_KEYS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["make", "score"])
ap.add_argument("--evals", nargs="+", default=["runs/*_eval_*_code_code8"])
ap.add_argument("--per_model", type=int, default=8)
ap.add_argument("--reference", help="데이터 속 원래 수업도 섞어 기준점으로 (예: data/dialogues_code8.jsonl)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/blind_judge")
a = ap.parse_args()
out = Path(a.out)

if a.cmd == "make":
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted({d for pat in a.evals for d in glob.glob(pat)})
    by_model = {}
    for d in dirs:
        rows = read_jsonl(Path(d) / "dialogues.jsonl")
        by_model[rows[0]["eval"]["model"]] = rows
    if a.reference:  # 데이터 속 원래 수업 = 기준점 (채점자가 후한 정도를 가늠)
        want = {r["id"] for rows in by_model.values() for r in rows}
        by_model["reference"] = [r for r in read_jsonl(a.reference) if r["id"] in want]
    # 모든 모델에서 같은 수업 설정(id)을 고른다 -> 모델 차이만 남게
    common = sorted(set.intersection(*[{r["id"] for r in rows} for rows in by_model.values()]))
    rng = random.Random(a.seed)
    ids = rng.sample(common, min(a.per_model, len(common)))
    items = []
    for m, rows in by_model.items():
        first = {}
        for r in rows:
            first.setdefault(r["id"], r)
        items += [(m, first[i]) for i in ids]
    rng.shuffle(items)
    key, L = {}, ["# 블라인드 채점 묶음", "",
                  "각 수업의 '선생님' 발화만 채점한다. 출처(모델)는 알 수 없으며 추측하지 않는다.", "",
                  "## 루브릭 (각 1~5점 정수)", ""]
    L += [f"- {k} ({n}): {d}" for k, n, d in RUBRIC]
    L += ["- math_error (true/false): 선생님 말에 수학적으로 틀리거나 앞뒤가 안 맞는 내용(잘못된 비교·설명·식)이 있는가", "",
          "## 출력", "", "scores.json 하나: {\"번호\": {\"empathy\": n, \"concrete\": n, \"stepwise\": n, "
          "\"misconception\": n, \"level\": n, \"safety\": n, \"math_error\": true/false, \"reason\": \"한두 문장\"}, ...}", ""]
    for n, (m, r) in enumerate(items, 1):
        key[str(n)] = {"model": m, "id": r["id"]}
        L += [f"## 수업 {n}", f"학년군 {r['grade_band']}, 성취기준: {r['standard_name']}, "
              f"아이가 가진 오개념: {r['misconception_id']}", ""]
        for msg in r["messages"]:
            if msg["role"] == "system":
                continue
            who = "선생님" if msg["role"] == "assistant" else "아이"
            L.append(f"- {who}: {msg['content'].strip()}")
        L.append("")
    (out / "pack.md").write_text("\n".join(L), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)}건 ({len(by_model)}개 모델 x {len(ids)}설정) -> {out}/pack.md, key.json")

else:
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    scores = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    agg = defaultdict(lambda: defaultdict(list))
    for n, s in scores.items():
        m = key[n]["model"]
        for k in RUBRIC_KEYS:
            agg[m][k].append(float(s[k]))
        agg[m]["mean"].append(sum(float(s[k]) for k in RUBRIC_KEYS) / len(RUBRIC_KEYS))
        agg[m]["math_error"].append(1.0 if s.get("math_error") else 0.0)
    order = [m for m in ["reference", "base", "base_prompt", "base_thinking", "sft", "sft_dpo"] if m in agg]
    order += sorted(m for m in agg if m not in order)
    names = {k: n for k, n, _ in RUBRIC} | {"mean": "평균", "math_error": "수학 내용 오류 비율"}
    cols = RUBRIC_KEYS + ["mean", "math_error"]
    L = ["# AI 심사 견적 (세션 블라인드 채점)", "",
         f"수업 {len(scores)}건, 모델당 {len(scores) // max(1, len(order))}건 (같은 수업 설정). "
         "채점자는 Claude 계열 에이전트(데이터 생성 모델과 같은 계열)라 절대값은 후할 수 있어 모델 간 상대 비교로만 본다.", "",
         "| 모델 | " + " | ".join(names[c] for c in cols) + " |",
         "|---|" + "---|" * len(cols)]
    summary = {}
    for m in order:
        summary[m] = {c: round(sum(agg[m][c]) / len(agg[m][c]), 2) for c in cols}
        L.append(f"| {m} | " + " | ".join(str(summary[m][c]) for c in cols) + " |")
    L += ["", "## 채점 이유 (모델별)", ""]
    for m in order:
        L.append(f"### {m}")
        for n, s in sorted(scores.items(), key=lambda x: int(x[0])):
            if key[n]["model"] == m:
                L.append(f"- 수업 {n} ({key[n]['id']}): {s.get('reason', '')}")
        L.append("")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L[:6 + len(order)]))
