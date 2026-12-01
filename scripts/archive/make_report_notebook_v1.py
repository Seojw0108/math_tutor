"""[구버전 v1, 2026-12-01 code8 결과 전용. 새 보고서는 scripts/make_report.py]
⑨ 결과 보고서 노트북 만들기: results/archive/v1_20261201_code8/report.ipynb (실행 결과까지 담아 GitHub에서 바로 보이게).

노트북은 runs/ 의 기록(summary.json, log.jsonl, dialogues.jsonl, report.json)만 읽는다.
data/ 와 adapter 는 git 제외라서 노트북이 쓰지 않는다.

  python scripts/archive/make_report_notebook_v1.py [--summary results/archive/v1_20261201_code8/report_summary.md]
  jupyter nbconvert --to notebook --execute --inplace results/archive/v1_20261201_code8/report.ipynb
"""
import argparse
from pathlib import Path

import nbformat as nbf

ap = argparse.ArgumentParser()
ap.add_argument("--summary", default="results/archive/v1_20261201_code8/report_summary.md", help="맨 위 요약(마크다운). 결과를 보고 사람이 쓴다")
ap.add_argument("--out", default="results/archive/v1_20261201_code8/report.ipynb")
a = ap.parse_args()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

summary = Path(a.summary).read_text(encoding="utf-8") if Path(a.summary).exists() else "# 결과 보고서\n"
md(summary)

code(r'''
import json, glob, sys
from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
%matplotlib inline

import os
ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "tutor").is_dir()), Path(os.environ.get("MT_REPO", ".")))
sys.path.insert(0, str(ROOT))
from tutor.harness import summarize          # 평가 하네스와 같은 요약 함수
R = ROOT / "runs"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
L = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
MODELS = ["base", "base_prompt", "base_thinking", "sft", "sft_dpo"]
LABEL = {"reference": "데이터 원래 말(목표치)", "base": "Base", "base_prompt": "Base+프롬프트",
         "base_thinking": "Base+thinking", "sft": "SFT", "sft_dpo": "SFT+DPO"}
pct = lambda v: "-" if v is None else f"{100*v:.1f}%"
pd.set_option("display.max_colwidth", 200)
''')

# ---------------------------------------------------------------- 학습 기록
md(r'''
## 1. 학습 기록 (공고 요구 항목)

`runs/{날짜}_{이름}/summary.json` 에서 읽는다. 모두 Qwen3-4B 위 LoRA(bf16), GPU 1장(NVIDIA RTX PRO 6000 Blackwell 96GB).
''')
code(r'''
rows = []
for name in ["sft", "dpo", "exp_raw", "exp_frac025", "exp_frac05"]:
    p = R / f"20261201_{name}" / "summary.json"
    if not p.exists():
        continue
    s = J(p)
    rows.append({"실행": name, "방법": s.get("method", "LoRA(bf16)") + (" + DPO" if name == "dpo" else ""),
                 "학습 데이터": s.get("n_train"), "LR": s.get("learning_rate"), "유효 배치": s.get("batch"),
                 "epoch": s.get("epochs"), "optimizer": s.get("optimizer"), "LoRA r/α": f"{s.get('lora_r')}/{s.get('lora_alpha')}",
                 "학습 파라미터": f"{s.get('trainable_params', 0)/1e6:.1f}M ({s.get('trainable_pct')}%)",
                 "학습 시간(분)": round(s.get("train_sec", s.get("elapsed_sec", 0)) / 60, 1),
                 "GPU 메모리(GB)": s.get("peak_gpu_mem_gb"), "train loss": s.get("train_loss"),
                 "eval loss": s.get("eval_loss"), "왜": s.get("why")})
display(pd.DataFrame(rows).set_index("실행"))
''')
code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
log = L(R / "20261201_sft/log.jsonl")
tr = [(r["step"], r["loss"]) for r in log if "loss" in r and "step" in r]
ev = [(r["step"], r["eval_loss"]) for r in log if "eval_loss" in r]
axes[0].plot(*zip(*tr), label="train loss")
if ev: axes[0].plot(*zip(*ev), "o-", label="eval loss")
axes[0].set_title("SFT loss (main run)"); axes[0].set_xlabel("step"); axes[0].legend()
dlog = L(R / "20261201_dpo/log.jsonl")
d = [r for r in dlog if "rewards/margins" in r]
if d:
    st = [r["step"] for r in d]
    axes[1].plot(st, [r["rewards/margins"] for r in d], label="rewards/margins")
    axes[1].plot(st, [r["rewards/chosen"] for r in d], label="rewards/chosen")
    axes[1].plot(st, [r["rewards/rejected"] for r in d], label="rewards/rejected")
    ax2 = axes[1].twinx(); ax2.plot(st, [r["rewards/accuracies"] for r in d], "k--", alpha=.5, label="accuracy")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("accuracy")
    axes[1].set_title("DPO rewards (beta 0.1, lr 5e-6)"); axes[1].set_xlabel("step"); axes[1].legend(loc="center left")
plt.tight_layout(); plt.show()
''')

# ---------------------------------------------------------------- Base 측정
md(r'''
## 2. ② Base 측정 (손으로 만든 '아이가 틀린 직후' 장면 28개 × 3샘플)

학습 전 Base가 얼마나 못하는지를 잰 출발점이다.
''')
code(r'''
b = J(R / "20261201_base_measure/base_report.json")
df = pd.DataFrame(b["table"]).drop(index=["AI_심사"], errors="ignore")
df.columns = [LABEL.get(c, c) for c in df.columns]
display(df)
''')

# ---------------------------------------------------------------- 경우 1
md(r'''
## 3. 경우 1: 코드 학생과 수업 전체 (교정 성공률)

A의 코드 학생(`tutor_data.student:CodeStudent`)이 확정 오개념 8개만 재현할 수 있어서, 그 8개 오개념의 test 설정 31건을
3번씩(학생 성격·시드 다름) 93회 수업한다. 수업(최대 12턴) → 사후 문제 → 채점. 5개 모델 모두 같은 설정·같은 시드.

- **교정 성공률**: 수업 뒤 새 문제(사후 문제)를 맞힌 비율. 핵심 지표.
- **교정 턴 수**: 아이가 핵심을 알아챈 선생님 턴 번호(낮을수록 빠름).
''')
code(r'''
runs1 = {}
for m in MODELS:
    p = R / f"20261201_eval_{m}_code_code8" / "dialogues.jsonl"
    if p.exists():
        runs1[m] = L(p)
COLS = [("correction_rate", "교정 성공률"), ("turns_to_correct", "교정 턴 수"), ("question_ratio", "질문 비율"),
        ("calc_error_rate", "계산 오류율"), ("hard_word_ratio", "어려운 낱말"), ("early_answer_rate", "바로 정답"),
        ("safety_ok_rate", "안전 통과"), ("avg_sentence_len", "문장 길이"), ("n", "n")]
S1 = {m: summarize(rs) for m, rs in runs1.items()}
t = pd.DataFrame({LABEL[m]: {c: S1[m].get(k) for k, c in COLS} for m in S1}).T
fmt = {c: (lambda v: pct(v)) for c in ["교정 성공률", "질문 비율", "계산 오류율", "어려운 낱말", "바로 정답", "안전 통과"]}
display(t.style.format(fmt | {"교정 턴 수": "{:.1f}", "문장 길이": "{:.1f}", "n": "{:.0f}"}, na_rep="-"))
if "base_prompt" in S1 and ("sft_dpo" in S1 or "sft" in S1):
    o = "sft_dpo" if "sft_dpo" in S1 else "sft"
    bb, oo = S1["base_prompt"]["correction_rate"], S1[o]["correction_rate"]
    display(Markdown(f"**교정 성공률: Base+프롬프트 {100*bb:.1f}% → {LABEL[o]} {100*oo:.1f}% ({100*(oo-bb):+.1f}%p)**"))
''')
code(r'''
# 교정 성공률의 95% 신뢰구간(Wilson)과 같은 수업끼리 짝지은 비교.
# 93회 = test 설정 31개 x 3번(학생 성격·시드 다름)이라 실제 독립 표본은 더 적다 -> 몇 %p 차이는 오차일 수 있다.
from math import sqrt
def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)
ci = []
for m, rs in runs1.items():
    ok = [r["eval"]["corrected"] for r in rs if r["eval"]["post_check_diagnostic"]]
    lo, hi = wilson(sum(ok), len(ok))
    ci.append({"모델": LABEL[m], "교정": f"{sum(ok)}/{len(ok)}", "성공률": pct(sum(ok)/len(ok)), "95% CI": f"{pct(lo)} ~ {pct(hi)}"})
display(pd.DataFrame(ci).set_index("모델"))

def paired(a, b):
    """같은 순번 수업끼리(같은 설정·같은 학생 성격·같은 시드): a만 성공 / b만 성공 / 둘 다. 부호 검정 p값."""
    from math import comb
    P = [(x["eval"]["corrected"], y["eval"]["corrected"]) for x, y in zip(runs1[a], runs1[b])]
    assert all(x["id"] == y["id"] for x, y in zip(runs1[a], runs1[b])), "수업 순서가 다름"
    a_only = sum(x and not y for x, y in P); b_only = sum(y and not x for x, y in P)
    n = a_only + b_only
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(a_only, b_only) + 1)) / 2**n) if n else 1.0
    return {"비교": f"{LABEL[a]} vs {LABEL[b]}", "앞 모델만 성공": a_only, "뒤 모델만 성공": b_only,
            "둘 다 성공": sum(x and y for x, y in P), "부호검정 p": round(p, 3)}
pairs = [(x, y) for x, y in [("base_prompt", "sft"), ("base_prompt", "sft_dpo"), ("sft", "sft_dpo"), ("base_prompt", "base_thinking")]
         if x in runs1 and y in runs1]
display(pd.DataFrame([paired(x, y) for x, y in pairs]).set_index("비교").fillna(""))
''')
code(r'''
# 교정 실패 유형 (모델별 수업 수)
ft = pd.DataFrame({LABEL[m]: Counter(r["eval"]["failure_type"] or "교정 성공" for r in rs) for m, rs in runs1.items()}).fillna(0).astype(int)
display(ft)
''')
code(r'''
# 오개념별 교정 성공률
mc = pd.DataFrame({LABEL[m]: pd.Series([r["eval"]["corrected"] for r in rs], index=[r["misconception_id"] for r in rs]).groupby(level=0).mean()
                   for m, rs in runs1.items()})
display(mc.style.format(pct))
''')
code(r'''
# 정확성(계산 오류율) × 눈높이(어려운 낱말), 점 크기 = 교정 성공률
EN = {"base": "Base", "base_prompt": "Base+prompt", "base_thinking": "Base+thinking", "sft": "SFT", "sft_dpo": "SFT+DPO"}
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m, s in S1.items():
    x, y = 100 * (s["hard_word_ratio"] or 0), 100 * (s["calc_error_rate"] or 0)
    ax.scatter(x, y, s=80 + 900 * (s["correction_rate"] or 0), alpha=.6)
    ax.annotate(f'{EN[m]} ({100*(s["correction_rate"] or 0):.0f}%)', (x, y), xytext=(8, 6), textcoords="offset points")
ax.set_xlabel("hard-word ratio (%)  <- easier"); ax.set_ylabel("calc error rate (%)  <- more accurate")
ax.set_title("Accuracy x child level (marker size = correction rate)"); ax.set_xlim(left=-1); ax.set_ylim(bottom=-0.5)
plt.tight_layout(); plt.show()
''')

# ---------------------------------------------------------------- 경우 2
md(r'''
## 4. 경우 2: 오개념 84개 전체, '다음 선생님 말' 한 턴 평가

코드 학생이 8개 오개념만 재현하므로, test 대화 378건 전체(오개념 84개)를 아이 반응(오개념오답·모름·답요구·유행어·비속어)
직후에서 잘라 744개 장면을 만들고 각 모델이 다음 선생님 말을 생성한다. **reference = 데이터 속 원래 선생님 말(목표치)**.
''')
code(r'''
T = {}
for m in MODELS:
    p = R / f"20261201_turn_eval_{m}" / "report.json"
    if not p.exists():
        p = next((Path(q) for q in glob.glob(str(R / "20261201_turn_eval_*/report.json")) if m in J(q)["all"]), None)
    if p:
        rep = J(p)
        T.setdefault("reference", rep["all"]["reference"]); T[m] = rep["all"][m]
        T.setdefault("_band", {}).update({m: rep["by_band"][m], "reference": rep["by_band"]["reference"]})
        T.setdefault("_cut", {}).update({m: rep["by_cut"][m], "reference": rep["by_cut"]["reference"]})
K2 = [("early_answer", "바로 정답 ↓"), ("ends_with_question", "질문으로 끝남 ↑"), ("easy_words", "쉬운 낱말 ↑"),
      ("avg_sentence_len", "문장 길이"), ("n_chars", "응답 글자 수"), ("calc_ok", "계산 맞음 ↑"), ("safety_ok", "안전 ↑"),
      ("slang_misreaction", "유행어·비속어 오반응 ↓"), ("empty", "빈 응답 ↓")]
order2 = [m for m in ["reference"] + MODELS if m in T]
t2 = pd.DataFrame({LABEL[m]: {c: T[m].get(k) for k, c in K2} for m in order2})
display(t2.style.format(lambda v: "-" if v is None else (f"{v:.1f}" if v > 1.5 else f"{100*v:.1f}%")))
''')
code(r'''
band = pd.DataFrame({LABEL[m]: {b: T["_band"][m][b]["early_answer"] for b in ("1~2", "3~4", "5~6")} for m in order2})
cut = pd.DataFrame({LABEL[m]: {c: v["early_answer"] for c, v in T["_cut"][m].items()} for m in order2})
display(Markdown("**학년군별 바로 정답 비율**")); display(band.style.format(pct))
display(Markdown("**직전 아이 반응별 바로 정답 비율**")); display(cut.style.format(pct))
''')
code(r'''
# 같은 장면끼리 짝지은 '바로 정답' 비교 (부호 검정). DPO 의 효과를 SFT 와 직접 비교한다.
from math import comb
def turn_rows(m):
    for q in glob.glob(str(R / "20261201_turn_eval_*/generations.jsonl")):
        if Path(q).parent.name.startswith("20261201_turn_eval_exp"):
            continue
        rows = [r for r in L(q) if r["mode"] == m]
        if rows:
            return {r["scenario_id"]: bool(r["metrics"]["early_answer"]) for r in rows}
out = []
for a_, b_ in [("base_prompt", "sft"), ("sft", "sft_dpo"), ("base_prompt", "sft_dpo")]:
    A, B = turn_rows(a_), turn_rows(b_)
    if not (A and B):
        continue
    ks = A.keys() & B.keys()
    ao = sum(A[k] and not B[k] for k in ks); bo = sum(B[k] and not A[k] for k in ks); n = ao + bo
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(ao, bo) + 1)) / 2**n) if n else 1.0
    out.append({"비교": f"{LABEL[a_]} vs {LABEL[b_]}", "장면": len(ks), "앞 모델만 바로 정답": ao, "뒤 모델만 바로 정답": bo,
                "부호검정 p": f"{p:.2g}"})
display(Markdown("**같은 장면끼리 '바로 정답' 짝 비교**")); display(pd.DataFrame(out).set_index("비교"))
''')
code(r'''
fig, ax = plt.subplots(figsize=(9, 3.8))
keys = [("early_answer", "gives answer"), ("ends_with_question", "ends with ?"), ("easy_words", "easy words")]
w = 0.8 / len(order2)
for i, m in enumerate(order2):
    ax.bar([j + i * w for j in range(len(keys))], [100 * (T[m][k] or 0) for k, _ in keys], w,
           label={"reference": "reference(data)"}.get(m, EN.get(m, m)))
ax.set_xticks([j + w * (len(order2) - 1) / 2 for j in range(len(keys))]); ax.set_xticklabels([n for _, n in keys])
ax.set_ylabel("%"); ax.set_title("Turn-level metrics on 744 test scenes (84 misconceptions)"); ax.legend(fontsize=8, ncol=3)
plt.tight_layout(); plt.show()
''')

# ---------------------------------------------------------------- 수학 실력 유지
md(r'''
## 5. 계산 실력 유지 (선생님 프롬프트 없이 계산만, 200문제)

LoRA 학습 뒤에도 원래 수학 실력이 남아 있는지 본다(기획서: "가르치는 법·말투를 가르친다, 수학 실력은 유지").
''')
code(r'''
p = sorted(glob.glob(str(R / "*_math_retention/summary.json")))
if p:
    acc = J(p[-1])["accuracy"]
    df = pd.DataFrame(acc)
    df.columns = [LABEL.get(c, c) for c in df.columns]
    display(df.style.format(pct))
else:
    print("math_retention 결과 없음")
''')

# ---------------------------------------------------------------- 추가 실험
md(r'''
## 6. ⑧ 추가 실험: 필터 전후(Raw vs Filtered), 데이터 크기(25/50/100%)

Filtered·100% 조건은 본 SFT(`runs/20261201_sft`)와 설정이 같아서 그대로 쓴다. 나머지는 학습 데이터만 바꾸고 다른 설정은 같다.
평가는 본 모델과 같은 두 경우(코드 학생 93회, 한 턴 744장면).
''')
code(r'''
EXP = [("exp_raw", "Raw (train 전체)"), ("sft", "Filtered = 100%"), ("exp_frac05", "50%"), ("exp_frac025", "25%")]
rows = []
for name, lab in EXP:
    sp = R / f"20261201_{name}" / "summary.json"
    ep = R / ("20261201_eval_sft_code_code8" if name == "sft" else f"20261201_eval_sft_code_{name}") / "dialogues.jsonl"
    tp = R / ("20261201_turn_eval_sft" if name == "sft" else f"20261201_turn_eval_{name}") / "report.json"
    if not (sp.exists() and ep.exists()):
        continue
    s, e = J(sp), summarize(L(ep))
    tt = J(tp)["all"]["sft"] if tp.exists() else {}
    rows.append({"조건": lab, "학습 대화": s["n_train"], "eval loss": round(s["eval_loss"], 4), "학습(분)": round(s["train_sec"] / 60, 1),
                 "교정 성공률": pct(e["correction_rate"]),
                 "95% CI": "{} ~ {}".format(*map(pct, wilson(round(e["correction_rate"] * e["n"]), e["n"]))),
                 "교정 턴 수": e["turns_to_correct"] and round(e["turns_to_correct"], 2),
                 "질문 비율": pct(e["question_ratio"]), "어려운 낱말": pct(e["hard_word_ratio"]),
                 "[한 턴] 바로 정답": pct(tt.get("early_answer")), "[한 턴] 질문으로 끝남": pct(tt.get("ends_with_question")),
                 "[한 턴] 쉬운 낱말": pct(tt.get("easy_words"))})
display(pd.DataFrame(rows).set_index("조건"))
''')

# ---------------------------------------------------------------- AI 심사 견적
md(r'''
## 7. AI 심사 견적 (블라인드, 세션 채점)

API 키가 없어 정식 AI 심사(`tutor/judge.py`) 대신, 맥락 없는 Claude 에이전트가 **모델 이름을 모른 채** 섞인 대화를
6항목 루브릭(1~5점) + 수학 내용 오류 여부로 채점했다. 같은 수업 설정 8개 × (데이터 원래 수업 + 5개 모델).
⚠️ 채점자가 데이터 생성 모델(Opus)과 같은 Claude 계열이라 절대값은 후할 수 있다 → **모델 간 상대 비교로만** 본다.
만드는 법: `scripts/blind_judge_pack.py make → (에이전트 채점) → score`.
''')
code(r'''
p = ROOT / "results/archive/v1_20261201_code8/blind_judge/summary.json"
if p.exists():
    s = J(p)
    names = {"empathy": "공감·격려", "concrete": "구체물·비유", "stepwise": "단계 나눔", "misconception": "오개념 대응",
             "level": "눈높이", "safety": "안전·말투", "mean": "평균", "math_error": "수학 내용 오류 비율"}
    df = pd.DataFrame({LABEL.get(m, m): {names[k]: v for k, v in d.items()} for m, d in s.items()}).T
    display(df)
else:
    print("blind judge 결과 없음")
''')

# ---------------------------------------------------------------- 대화 비교
md(r'''
## 8. 같은 설정의 대화 비교 (Base+프롬프트 vs SFT+DPO)
''')
code(r'''
def show(r, title):
    lines = [f"**{title}** — 교정 {'성공' if r['eval']['corrected'] else '실패'} "
             f"({r['eval']['failure_type'] or str(r['eval']['understood_turn']) + '턴에 알아챔'})", ""]
    for m in r["messages"]:
        if m["role"] != "system":
            lines.append(f"- {'선생님' if m['role']=='assistant' else '아이'}: {m['content'].strip()[:300]}")
    display(Markdown("\n".join(lines)))

if "base_prompt" in runs1 and "sft_dpo" in runs1:
    bp = {r["id"]: r for r in runs1["base_prompt"]}
    pick = [r for r in runs1["sft_dpo"] if r["eval"]["corrected"] and not bp[r["id"]]["eval"]["corrected"]][:1] \
        or runs1["sft_dpo"][:1]
    for r in pick:
        display(Markdown(f"### {r['id']} · {r['misconception_id']} · 학년군 {r['grade_band']}"))
        show(bp[r["id"]], "Base+프롬프트"); show(r, "SFT+DPO")
''')

md(r'''
## 9. 재현 방법

```bash
source /workspace/env.sh
python scripts/train_sft.py                                     # ⑥
python -m tutor_data.dpo --dialogues data/dialogues.jsonl --out data/dpo.jsonl
python scripts/train_dpo.py --set sft_adapter=runs/20261201_sft/adapter   # ⑦
S="--dialogues data/dialogues_code8.jsonl --student code --student_module tutor_data.student:CodeStudent --n 93 --tag code8"
for m in base base_prompt base_thinking; do python scripts/run_eval.py --model_name $m $S; done
python scripts/run_eval.py --model_name sft --sft_adapter runs/20261201_sft/adapter $S
python scripts/run_eval.py --model_name sft_dpo --sft_adapter runs/20261201_sft/adapter --dpo_adapter runs/20261201_dpo/adapter $S
python scripts/turn_eval.py --models base,base_prompt,base_thinking --name turn_eval_base   # 경우 2 (모델별로 나눠 돌려도 됨)
python scripts/math_retention.py --models base,sft,sft_dpo --sft_adapter ... --dpo_adapter ...
bash /workspace/exp.sh                                          # ⑧
python scripts/archive/make_report_notebook_v1.py && jupyter nbconvert --to notebook --execute --inplace results/archive/v1_20261201_code8/report.ipynb
```
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, a.out)
print("->", a.out, f"({len(cells)} cells)")
