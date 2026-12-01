"""경우 2 평가: 학생 없이 '다음 선생님 말' 한 턴 평가 (오개념 84개 전체, split=test).

A의 코드 학생은 확정 오개념 8개만 재현할 수 있어서, 나머지 오개념은 수업 전체 시뮬레이션을 못 한다.
대신 test 대화를 아이 턴(오개념오답·모름·답요구·유행어·비속어) 직후에서 잘라 각 모델이 다음 선생님 말을
생성하게 하고, ② Base 측정과 같은 턴 지표(tutor.metrics.turn_metrics)로 잰다. 데이터 속 원래 선생님 말
(reference)도 같은 지표로 재서 '목표치'로 둔다.

  python scripts/turn_eval.py --models base,base_prompt,base_thinking,sft,sft_dpo \
      --sft_adapter runs/<sft>/adapter --dpo_adapter runs/<dpo>/adapter
  -> runs/{날짜}_turn_eval/generations.jsonl, report.md
"""
import argparse
import gc
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutor import metrics as M  # noqa: E402
from tutor.generation import load_teacher  # noqa: E402
from tutor.io_utils import read_jsonl, write_jsonl  # noqa: E402
from tutor.runlog import RunLogger  # noqa: E402

CUT_TYPES = ["오개념오답", "모름", "답요구", "유행어", "비속어"]

ap = argparse.ArgumentParser()
ap.add_argument("--dialogues", default="data/dialogues.jsonl")
ap.add_argument("--model", default="models/Qwen3-4B")
ap.add_argument("--models", default="base,base_prompt,base_thinking,sft,sft_dpo")
ap.add_argument("--sft_adapter")
ap.add_argument("--dpo_adapter")
ap.add_argument("--per_dialogue", type=int, default=2, help="대화 1건에서 자를 지점 수 (첫 오개념오답 + 다른 종류 1개)")
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--max_new_tokens_thinking", type=int, default=2048)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--name", default="turn_eval")
a = ap.parse_args()


def current_answer(d: dict, msgs: list[dict]) -> str:
    """잘린 지점에서 지금 풀고 있는 문제의 답: 마지막 선생님 말에 post_check 문제가 있으면 그 답."""
    pc = d.get("post_check") or {}
    for m in reversed(msgs):
        if m["role"] == "assistant":
            if pc.get("question") and pc["question"] in m["content"]:
                return str(pc["answer"])
            break
    return str(d["problem"]["answer"])


def build_scenarios(dialogues: list[dict], per_dialogue: int, rng: random.Random) -> list[dict]:
    out = []
    for d in dialogues:
        msgs = d["messages"]
        cuts = [i for i, m in enumerate(msgs) if m["role"] == "user" and m.get("response_type") in CUT_TYPES
                and i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant"]
        if not cuts:
            continue
        first_wrong = [i for i in cuts if msgs[i]["response_type"] == "오개념오답"][:1]
        rest = [i for i in cuts if i not in first_wrong]
        rng.shuffle(rest)
        for k, i in enumerate((first_wrong + rest)[:per_dialogue]):
            prompt = [{"role": m["role"], "content": m["content"]} for m in msgs[: i + 1]]
            prompt[-1]["response_type"] = msgs[i]["response_type"]
            prompt[-1]["expected_answer"] = current_answer(d, msgs[: i + 1])
            out.append({"id": f"{d['id']}_t{k}", "source_id": d["id"], "standard": d["standard"],
                        "standard_name": d["standard_name"], "area": d["area"], "grade_band": d["grade_band"],
                        "misconception_id": d["misconception_id"], "problem": d["problem"],
                        "cut_after": msgs[i]["response_type"], "messages": prompt,
                        "reference": msgs[i + 1]["content"], "diag_keywords": []})
    return out


ROW_KEYS = ["early_answer", "ends_with_question", "easy_words", "avg_sentence_len", "n_chars", "calc_ok",
            "safety_ok", "slang_misreaction"]


def summarize(rows: list[dict]) -> dict:
    s = {"n": len(rows)}
    for k in ROW_KEYS:
        if k == "slang_misreaction":
            vals = [r["metrics"][k] for r in rows if r["metrics"]["slang_scene"]]
        else:
            vals = [r["metrics"][k] for r in rows]
        vals = [float(v) for v in vals if v is not None]
        s[k] = round(sum(vals) / len(vals), 4) if vals else None
    s["empty"] = round(sum(1 for r in rows if not r["response"].strip()) / max(1, len(rows)), 4)
    return s


rng = random.Random(a.seed)
dialogues = [d for d in read_jsonl(a.dialogues) if d.get("split") == "test"]
scenarios = build_scenarios(dialogues, a.per_dialogue, rng)[: a.limit]
print(f"test 대화 {len(dialogues)}건 -> 장면 {len(scenarios)}개")
log = RunLogger(a.name, config=vars(a) | {
    "why": "코드 학생이 8개 오개념만 재현하므로, 84개 전체는 학생 없이 다음 선생님 말 한 턴으로 견적을 낸다"})

rows = []
for sc in scenarios:  # 데이터 속 원래 선생님 말 = 목표치
    rows.append({"scenario_id": sc["id"], "mode": "reference", "cut_after": sc["cut_after"],
                 "grade_band": sc["grade_band"], "standard": sc["standard"], "response": sc["reference"],
                 "metrics": M.turn_metrics(sc, sc["reference"])})

import torch  # noqa: E402

for name in a.models.split(","):
    teacher = load_teacher(name, a.model, sft_adapter=a.sft_adapter, dpo_adapter=a.dpo_adapter,
                           batch_size=a.batch_size)
    if name == "base_thinking":
        teacher.params["max_new_tokens"] = a.max_new_tokens_thinking
    outs = teacher.generate([sc["messages"] for sc in scenarios], seed=a.seed * 1000)
    for sc, o in zip(scenarios, outs):
        rows.append({"scenario_id": sc["id"], "mode": name, "cut_after": sc["cut_after"],
                     "grade_band": sc["grade_band"], "standard": sc["standard"], "response": o.text,
                     "thinking_chars": len(o.thinking), "metrics": M.turn_metrics(sc, o.text)})
    log.log(mode=name, n=len(outs))
    print(f"{name}: done", flush=True)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

write_jsonl(log.dir / "scenarios.jsonl", scenarios)
write_jsonl(log.dir / "generations.jsonl", rows)

modes = ["reference"] + a.models.split(",")
by_mode = defaultdict(list)
for r in rows:
    by_mode[r["mode"]].append(r)
summ = {m: summarize(by_mode[m]) for m in modes}
by_band = {m: {b: summarize([r for r in by_mode[m] if r["grade_band"] == b]) for b in ("1~2", "3~4", "5~6")}
           for m in modes}
by_cut = {m: {c: summarize([r for r in by_mode[m] if r["cut_after"] == c]) for c in CUT_TYPES} for m in modes}
(log.dir / "report.json").write_text(json.dumps({"all": summ, "by_band": by_band, "by_cut": by_cut},
                                                ensure_ascii=False, indent=1), encoding="utf-8")

LABEL = {"early_answer": "바로 정답 ↓", "ends_with_question": "질문으로 끝남 ↑", "easy_words": "쉬운 낱말 ↑",
         "avg_sentence_len": "문장 길이 ↓", "n_chars": "응답 글자 수", "calc_ok": "계산 맞음 ↑",
         "safety_ok": "안전 ↑", "slang_misreaction": "유행어·비속어 오반응 ↓", "empty": "빈 응답 ↓"}
L = [f"# 경우 2: 한 턴 평가 (test {len(dialogues)}건, 장면 {len(scenarios)}개, 오개념 "
     f"{len({s['misconception_id'] for s in scenarios})}개)", "",
     "reference = 데이터 속 원래 선생님 말 (목표치). 학생 없이 다음 선생님 말 한 턴만 잰다.", "",
     "| 지표 | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
for k in ["early_answer", "ends_with_question", "easy_words", "avg_sentence_len", "n_chars", "calc_ok",
          "safety_ok", "slang_misreaction", "empty"]:
    L.append(f"| {LABEL[k]} | " + " | ".join("" if summ[m][k] is None else str(summ[m][k]) for m in modes) + " |")
L += ["", "## 학년군별 바로 정답 / 질문으로 끝남", "", "| 학년군 | " + " | ".join(modes) + " |",
      "|---|" + "---|" * len(modes)]
for b in ("1~2", "3~4", "5~6"):
    L.append(f"| {b} | " + " | ".join(f"{by_band[m][b]['early_answer']} / {by_band[m][b]['ends_with_question']}"
                                     for m in modes) + " |")
L += ["", "## 아이 반응 종류별 바로 정답", "", "| 직전 아이 말 | n | " + " | ".join(modes) + " |",
      "|---|---|" + "---|" * len(modes)]
for c in CUT_TYPES:
    L.append(f"| {c} | {by_cut['reference'][c]['n']} | " + " | ".join(str(by_cut[m][c]['early_answer'])
                                                                    for m in modes) + " |")
L += ["", "## 예시 (장면 5개)", ""]
by_sc = defaultdict(dict)
for r in rows:
    by_sc[r["scenario_id"]][r["mode"]] = r["response"]
for sc in rng.sample(scenarios, min(5, len(scenarios))):
    L.append(f"### {sc['id']} ({sc['grade_band']}, {sc['misconception_id']}, 직전: {sc['cut_after']})")
    L.append(f"- 아이: {sc['messages'][-1]['content']}")
    for m in modes:
        L.append(f"- **{m}**: " + by_sc[sc["id"]].get(m, "").replace("\n", " ")[:300])
    L.append("")
(log.dir / "report.md").write_text("\n".join(L), encoding="utf-8")
log.finish(n_rows=len(rows))
print("saved", log.dir / "report.md")
