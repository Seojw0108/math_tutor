"""⑨ 결과 보고서 노트북 (v2, 2026-12-02~): results/report.ipynb

v1(`scripts/archive/make_report_notebook_v1.py`)은 2026-12-01 실행 이름(`runs/20261201_*`)과 옛 코드 학생(8개, code8)에
묶여 있었다. v2는 실행 이름을 고정하지 않고 **날짜(--since) 이후 + 평가 tag(--tag)** 로 runs/ 를 찾아 읽는다.
같은 이름이 여러 날짜에 있으면 가장 최근 것을 쓴다. 없는 실행은 그 칸을 건너뛴다(부분 결과로도 노트북이 만들어진다).

  python scripts/make_report.py --since 20261204 --tag code84
  jupyter nbconvert --to notebook --execute --inplace results/report.ipynb

찾는 실행 (runs/{날짜}_{이름}/):
  학습          sft, dpo, exp_*                       summary.json, log.jsonl
  경우 1        eval_{모델}_code_{tag}                  dialogues.jsonl  (run_eval.py --tag {tag})
  추가 실험     eval_{모델}_code_{tag}_{실험}          dialogues.jsonl  (+ 같은 이름의 학습 {실험}/summary.json 이 있으면 함께)
  경우 2        turn_eval*  (이름에 exp_ 없는 것)        report.json, generations.jsonl
  실험 한 턴    turn_eval_{실험}                       report.json
  계산 실력     math_retention                         summary.json
  코드 학생 점검 code_student_check                     summary.json  (scripts/check_code_student.py)
  Base 측정     base_measure (날짜 무관, 최근)          base_report.json
  블라인드 심사  results/blind_judge/summary.json
"""
import argparse
from pathlib import Path

import nbformat as nbf

ap = argparse.ArgumentParser()
ap.add_argument("--since", default="20261202", help="이 날짜(YYYYMMDD) 이후 실행만 읽는다")
ap.add_argument("--tag", default="code84", help="경우 1 평가 tag (run_eval.py --tag)")
ap.add_argument("--summary", default="results/report_summary.md", help="맨 위 요약(마크다운). 결과를 보고 사람이 쓴다")
ap.add_argument("--blind_judge", default="results/blind_judge/summary.json")
ap.add_argument("--out", default="results/report.ipynb")
a = ap.parse_args()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

summary = Path(a.summary).read_text(encoding="utf-8") if Path(a.summary).exists() else (
    "# 결과 보고서 (v2)\n\n"
    f"> 요약은 결과를 보고 `{a.summary}`에 쓴 뒤 `scripts/make_report.py`를 다시 돌린다. "
    "지난 보고서(v1, 옛 코드 학생 8개)는 `results/archive/`.\n")
md(summary)

code(rf'''
SINCE, TAG, BLIND = "{a.since}", "{a.tag}", "{a.blind_judge}"
import json, glob, sys, os, re
from pathlib import Path
from collections import Counter
from math import comb, sqrt
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
%matplotlib inline

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "tutor").is_dir()), Path(os.environ.get("MT_REPO", ".")))
sys.path.insert(0, str(ROOT))
from tutor.harness import summarize          # 평가 하네스와 같은 요약 함수
R = ROOT / "runs"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
L = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
MODELS = ["base", "base_prompt", "base_thinking", "sft", "sft_dpo"]
LABEL = {{"reference": "데이터 원래 말(목표치)", "base": "Base", "base_prompt": "Base+프롬프트",
         "base_thinking": "Base+thinking", "sft": "SFT", "sft_dpo": "SFT+DPO"}}
EN = {{"reference": "reference(data)", "base": "Base", "base_prompt": "Base+prompt", "base_thinking": "Base+thinking",
      "sft": "SFT", "sft_dpo": "SFT+DPO"}}
pct = lambda v: "-" if v is None or v != v else f"{{100*v:.1f}}%"
pd.set_option("display.max_colwidth", 200)

def runs(name_re, since=SINCE):
    """runs/{{날짜}}_{{이름}} 중 이름이 name_re 에 맞고 날짜 >= since 인 것. 이름마다 가장 최근 날짜 하나."""
    best = {{}}
    for d in sorted(R.iterdir()) if R.exists() else []:
        m = re.match(r"(\d{{8}})_(.+)$", d.name)
        if d.is_dir() and m and (since is None or m.group(1) >= since) and re.fullmatch(name_re, m.group(2)):
            best[m.group(2)] = d                      # 정렬돼 있으므로 마지막이 최근
    return best

def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)

def sign_p(x, y):
    n = x + y
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1.0

# 추가 실험 이름: 경우 1 tag 뒤에 붙은 것 (eval_{{모델}}_code_{{TAG}}_{{실험}})
EXPNAMES = {{re.fullmatch(rf"eval_.+_code_{{re.escape(TAG)}}_(.+)", k).group(1) for k in runs(rf"eval_.+_code_{{re.escape(TAG)}}_.+")}}
print("읽는 실행: 날짜 >=", SINCE, "/ 경우 1 tag =", TAG, "/ 추가 실험 =", sorted(EXPNAMES) or "-")
for k, v in sorted(runs(r".+").items()):
    print(" ", v.name)
''')

# ---------------------------------------------------------------- 코드 학생 점검
md(r'''
## 0. 평가 잣대 점검: 코드 학생

경우 1의 아이 역할은 A의 코드 학생(`tutor_data`, 2026-12-02 판, 오개념 84개)이다. 모델을 재기 전에 **정해진 선생님**으로
학생부터 잰다(`scripts/check_code_student.py`, test 설정 전체).

- 좋은 수업(데이터 원래 말)은 높고, 정답만 알려 주거나 다시 묻기만 하는 선생님은 0에 가까워야 잣대로 쓸 수 있다.
- **핵심 한 번 말하고 끝**(질문 없이 fix_point 문장 + 정답)이 높게 나오면, 교정 성공률은 "핵심을 짚었나"만 잰다는 뜻이다.
  질문으로 가르치는지는 경우 2(한 턴 평가)의 질문 비율·바로 정답으로 따로 본다.
''')
code(r'''
c = runs(r"code_student_check", since=None)
if c:
    s = J(c["code_student_check"] / "summary.json")
    NAME = {"reference": "데이터 원래 선생님 말", "answer_only": "정답만 알려 줌", "reask_only": "문제만 다시 물음",
            "tell_fix_once": "핵심 한 번 말하고 끝(질문 없음)"}
    rows = {NAME.get(k, k): {"교정 성공률": pct(v["correction_rate"]), **{f"{b}학년": pct(x) for b, x in v["by_band"].items()}}
            for k, v in s["teachers"].items()}
    display(pd.DataFrame(rows).T)
    display(Markdown(f"설정 {s['n_settings']}개(오개념 {s['n_misconceptions']}개) · 가르치기 전 오개념 오답 재현 "
                     f"**{pct(s['reproduce_rate'])}** · 실행 `{c['code_student_check'].name}`"))
else:
    print("code_student_check 없음: python scripts/check_code_student.py")
''')

# ---------------------------------------------------------------- 학습 기록
md(r'''
## 1. 학습 기록 (공고 요구 항목)

`runs/{날짜}_{이름}/summary.json`. 모두 Qwen3-4B 위 LoRA(bf16).
''')
code(r'''
TR = {k: v for k, v in runs(r".+").items() if k in {"sft", "dpo"} or k.startswith("exp_") or k in EXPNAMES}
rows = []
for name, d in TR.items():
    p = d / "summary.json"
    if not p.exists():
        continue
    s = J(p)
    rows.append({"실행": d.name, "방법": s.get("method", "LoRA(bf16)"), "학습 데이터": s.get("n_train", s.get("n_pairs")),
                 "LR": s.get("learning_rate"), "유효 배치": s.get("batch"), "epoch": s.get("epochs"),
                 "β": s.get("beta"), "LoRA r/α": f"{s.get('lora_r')}/{s.get('lora_alpha')}",
                 "학습 파라미터": f"{s.get('trainable_params', 0)/1e6:.1f}M ({s.get('trainable_pct')}%)",
                 "학습 시간(분)": round(s.get("train_sec", s.get("elapsed_sec", 0)) / 60, 1),
                 "GPU 메모리(GB)": s.get("peak_gpu_mem_gb"), "train loss": s.get("train_loss"),
                 "eval loss": s.get("eval_loss"), "왜": s.get("why")})
display(pd.DataFrame(rows).set_index("실행") if rows else Markdown("학습 실행 없음"))
''')
code(r'''
if "sft" in TR or "dpo" in TR:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    if "sft" in TR and (TR["sft"] / "log.jsonl").exists():
        log = L(TR["sft"] / "log.jsonl")
        tr = [(r["step"], r["loss"]) for r in log if "loss" in r and "step" in r]
        ev = [(r["step"], r["eval_loss"]) for r in log if "eval_loss" in r]
        if tr: axes[0].plot(*zip(*tr), label="train loss")
        if ev: axes[0].plot(*zip(*ev), "o-", label="eval loss")
        axes[0].set_title(f"SFT loss ({TR['sft'].name})"); axes[0].set_xlabel("step"); axes[0].legend()
    if "dpo" in TR and (TR["dpo"] / "log.jsonl").exists():
        d = [r for r in L(TR["dpo"] / "log.jsonl") if "rewards/margins" in r]
        if d:
            st = [r["step"] for r in d]
            for k in ("rewards/margins", "rewards/chosen", "rewards/rejected"):
                axes[1].plot(st, [r[k] for r in d], label=k)
            ax2 = axes[1].twinx(); ax2.plot(st, [r["rewards/accuracies"] for r in d], "k--", alpha=.5)
            ax2.set_ylim(0, 1.05); ax2.set_ylabel("accuracy (dashed)")
            axes[1].set_title(f"DPO rewards ({TR['dpo'].name})"); axes[1].set_xlabel("step"); axes[1].legend(loc="center left")
    plt.tight_layout(); plt.show()
''')

# ---------------------------------------------------------------- Base 측정
md(r'''
## 2. ② Base 측정 (손으로 만든 '아이가 틀린 직후' 장면 28개 × 3샘플)

학습 전 출발점. 코드 학생과 상관없으므로 날짜와 관계없이 가장 최근 실행을 쓴다.
''')
code(r'''
b = runs(r"base_measure", since=None)
if b and (b["base_measure"] / "base_report.json").exists():
    df = pd.DataFrame(J(b["base_measure"] / "base_report.json")["table"]).drop(index=["AI_심사"], errors="ignore")
    df.columns = [LABEL.get(c, c) for c in df.columns]
    display(Markdown(f"실행 `{b['base_measure'].name}`")); display(df)
else:
    print("base_measure 없음")
''')

# ---------------------------------------------------------------- 경우 1
md(rf'''
## 3. 경우 1: 코드 학생과 수업 전체 (교정 성공률)

`run_eval.py --student code --student_module tutor_data.student:CodeStudent --tag {a.tag}`. 모든 모델이 같은 설정·같은 순서·같은 시드라
**같은 순번끼리 짝지어** 비교한다(부호 검정). 수업(최대 12턴) → 사후 문제 → 채점.

- **교정 성공률**: 수업 뒤 새 문제(사후 문제)를 맞힌 비율. 사후 문제가 오개념으로도 맞힐 수 있으면 뺀다.
- **교정 턴 수**: 아이가 핵심을 알아챈 선생님 턴 번호(낮을수록 빠름).
''')
code(r'''
E1 = {}
for name, d in runs(rf"eval_(.+)_code_{re.escape(TAG)}").items():
    m = re.fullmatch(rf"eval_(.+)_code_{re.escape(TAG)}", name).group(1)
    if (d / "dialogues.jsonl").exists():
        E1[m] = L(d / "dialogues.jsonl")
order1 = [m for m in MODELS if m in E1] + sorted(set(E1) - set(MODELS))
COLS = [("correction_rate", "교정 성공률"), ("turns_to_correct", "교정 턴 수"), ("question_ratio", "질문 비율"),
        ("calc_error_rate", "계산 오류율"), ("hard_word_ratio", "어려운 낱말"), ("early_answer_rate", "바로 정답"),
        ("safety_ok_rate", "안전 통과"), ("avg_sentence_len", "문장 길이"), ("n", "n"), ("n_non_diagnostic", "제외(비진단)")]
S1 = {m: summarize(E1[m]) for m in order1}
if S1:
    t = pd.DataFrame({LABEL.get(m, m): {c: S1[m].get(k) for k, c in COLS} for m in order1}).T
    P = ["교정 성공률", "질문 비율", "계산 오류율", "어려운 낱말", "바로 정답", "안전 통과"]
    display(t.style.format({c: pct for c in P} | {"교정 턴 수": "{:.1f}", "문장 길이": "{:.1f}", "n": "{:.0f}", "제외(비진단)": "{:.0f}"},
                           na_rep="-"))
else:
    print(f"경우 1 실행 없음 (runs/*_eval_*_code_{TAG})")
''')
code(r'''
# 95% 신뢰구간(Wilson). 같은 설정을 여러 번 돌리면 실제 독립 표본은 n 보다 적다 -> 몇 %p 차이는 오차일 수 있다.
ci = []
for m in order1:
    ok = [r["eval"]["corrected"] for r in E1[m] if r["eval"].get("post_check_diagnostic") is not False]
    lo, hi = wilson(sum(ok), len(ok))
    ci.append({"모델": LABEL.get(m, m), "교정": f"{sum(ok)}/{len(ok)}", "성공률": pct(sum(ok)/max(1, len(ok))), "95% CI": f"{pct(lo)} ~ {pct(hi)}"})
if ci: display(pd.DataFrame(ci).set_index("모델"))

def paired(x, y):
    """같은 순번 수업끼리(같은 설정·학생 성격·시드): x만 성공 / y만 성공 / 둘 다. 부호 검정 p값."""
    A, B = E1[x], E1[y]
    if len(A) != len(B) or any(p["id"] != q["id"] for p, q in zip(A, B)):
        return {"비교": f"{LABEL.get(x, x)} vs {LABEL.get(y, y)}", "앞 모델만 성공": "순서 다름"}
    Pp = [(p["eval"]["corrected"], q["eval"]["corrected"]) for p, q in zip(A, B)]
    xo = sum(p and not q for p, q in Pp); yo = sum(q and not p for p, q in Pp)
    return {"비교": f"{LABEL.get(x, x)} vs {LABEL.get(y, y)}", "앞 모델만 성공": xo, "뒤 모델만 성공": yo,
            "둘 다 성공": sum(p and q for p, q in Pp), "부호검정 p": round(sign_p(xo, yo), 3)}
pairs = [(x, y) for x, y in [("base_prompt", "sft"), ("base_prompt", "sft_dpo"), ("sft", "sft_dpo"), ("base_prompt", "base_thinking")]
         if x in E1 and y in E1]
if pairs: display(pd.DataFrame([paired(x, y) for x, y in pairs]).set_index("비교").fillna(""))
''')
code(r'''
if E1:
    ft = pd.DataFrame({LABEL.get(m, m): Counter(r["eval"]["failure_type"] or "교정 성공" for r in E1[m]) for m in order1}).fillna(0).astype(int)
    display(Markdown("**교정 실패 유형 (수업 수)**")); display(ft)
    by = lambda key: pd.DataFrame({LABEL.get(m, m): pd.Series([r["eval"]["corrected"] for r in E1[m]],
                                                             index=[r[key] for r in E1[m]]).groupby(level=0).mean() for m in order1})
    display(Markdown("**학년군별 교정 성공률**")); display(by("grade_band").style.format(pct))
    display(Markdown("**성취기준별 교정 성공률**")); display(by("standard").style.format(pct))
''')
code(r'''
# 오개념별: 오개념이 84개라 전부 대신, 가장 좋은 모델 기준 낮은 15개
if E1:
    mc = pd.DataFrame({LABEL.get(m, m): pd.Series([r["eval"]["corrected"] for r in E1[m]],
                                                index=[r["misconception_id"] for r in E1[m]]).groupby(level=0).mean() for m in order1})
    top = LABEL.get("sft_dpo" if "sft_dpo" in E1 else ("sft" if "sft" in E1 else order1[-1]))
    display(Markdown(f"**{top} 기준 교정 성공률이 낮은 오개념 15개** (전체 {len(mc)}개)"))
    display(mc.sort_values(top).head(15).style.format(pct))
''')
code(r'''
if S1:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in order1:
        s = S1[m]; x, y = 100 * (s["hard_word_ratio"] or 0), 100 * (s["calc_error_rate"] or 0)
        ax.scatter(x, y, s=80 + 900 * (s["correction_rate"] or 0), alpha=.6)
        ax.annotate(f'{EN.get(m, m)} ({100*(s["correction_rate"] or 0):.0f}%)', (x, y), xytext=(8, 6), textcoords="offset points")
    ax.set_xlabel("hard-word ratio (%)  <- easier"); ax.set_ylabel("calc error rate (%)  <- more accurate")
    ax.set_title("Accuracy x child level (marker size = correction rate)"); ax.set_xlim(left=-1); ax.set_ylim(bottom=-0.5)
    plt.tight_layout(); plt.show()
''')

# ---------------------------------------------------------------- 경우 2
md(r'''
## 4. 경우 2: '다음 선생님 말' 한 턴 평가 (오개념 84개, test 대화의 아이 반응 직후 장면)

`scripts/turn_eval.py`. **reference = 데이터 속 원래 선생님 말(목표치)**. 코드 학생과 상관없다.
''')
code(r'''
TE = {k: v for k, v in runs(r"turn_eval.*").items() if "exp_" not in k and k[len("turn_eval_"):] not in EXPNAMES}
T, BAND, CUT, GEN = {}, {}, {}, {}
for name, d in sorted(TE.items(), key=lambda kv: kv[1].name):      # 오래된 것부터 -> 최근 것이 덮어씀
    if not (d / "report.json").exists():
        continue
    rep = J(d / "report.json")
    for m, v in rep["all"].items():
        T[m] = v; BAND[m] = rep["by_band"][m]; CUT[m] = rep["by_cut"][m]
        if m != "reference": GEN[m] = d / "generations.jsonl"
order2 = [m for m in ["reference"] + MODELS if m in T] + sorted(set(T) - set(MODELS) - {"reference"})
K2 = [("early_answer", "바로 정답 ↓"), ("ends_with_question", "질문으로 끝남 ↑"), ("easy_words", "쉬운 낱말 ↑"),
      ("avg_sentence_len", "문장 길이"), ("n_chars", "응답 글자 수"), ("calc_ok", "계산 맞음 ↑"), ("safety_ok", "안전 ↑"),
      ("slang_misreaction", "유행어·비속어 오반응 ↓"), ("empty", "빈 응답 ↓"), ("n", "장면 수")]
if T:
    t2 = pd.DataFrame({LABEL.get(m, m): {c: T[m].get(k) for k, c in K2} for m in order2})
    display(t2.style.format(lambda v: "-" if v is None else (f"{v:.1f}" if v > 1.5 else f"{100*v:.1f}%")))
    band = pd.DataFrame({LABEL.get(m, m): {b: BAND[m][b]["early_answer"] for b in ("1~2", "3~4", "5~6") if b in BAND[m]} for m in order2})
    cut = pd.DataFrame({LABEL.get(m, m): {c: v["early_answer"] for c, v in CUT[m].items()} for m in order2})
    display(Markdown("**학년군별 바로 정답 비율**")); display(band.style.format(pct))
    display(Markdown("**직전 아이 반응별 바로 정답 비율**")); display(cut.style.format(pct))
else:
    print("turn_eval 실행 없음")
''')
code(r'''
# 같은 장면끼리 짝지은 '바로 정답' 비교 (부호 검정)
def turn_rows(m):
    if m not in GEN or not GEN[m].exists(): return None
    return {r["scenario_id"]: bool(r["metrics"]["early_answer"]) for r in L(GEN[m]) if r["mode"] == m}
out = []
for x, y in [("base_prompt", "sft"), ("sft", "sft_dpo"), ("base_prompt", "sft_dpo")]:
    A, B = turn_rows(x), turn_rows(y)
    if not (A and B): continue
    ks = A.keys() & B.keys(); xo = sum(A[k] and not B[k] for k in ks); yo = sum(B[k] and not A[k] for k in ks)
    out.append({"비교": f"{LABEL[x]} vs {LABEL[y]}", "장면": len(ks), "앞 모델만 바로 정답": xo, "뒤 모델만 바로 정답": yo,
                "부호검정 p": f"{sign_p(xo, yo):.2g}"})
if out: display(Markdown("**같은 장면끼리 '바로 정답' 짝 비교**")); display(pd.DataFrame(out).set_index("비교"))
''')
code(r'''
if T:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    keys = [("early_answer", "gives answer"), ("ends_with_question", "ends with ?"), ("easy_words", "easy words")]
    w = 0.8 / len(order2)
    for i, m in enumerate(order2):
        ax.bar([j + i * w for j in range(len(keys))], [100 * (T[m][k] or 0) for k, _ in keys], w, label=EN.get(m, m))
    ax.set_xticks([j + w * (len(order2) - 1) / 2 for j in range(len(keys))]); ax.set_xticklabels([n for _, n in keys])
    ax.set_ylabel("%"); ax.set_title(f"Turn-level metrics on {T[order2[0]].get('n')} test scenes"); ax.legend(fontsize=8, ncol=3)
    plt.tight_layout(); plt.show()
''')

# ---------------------------------------------------------------- 계산 실력
md(r'''
## 5. 계산 실력 유지 (선생님 프롬프트 없이 계산만)

`scripts/math_retention.py`. SFT 모델은 프롬프트가 없어도 답 대신 되묻기 때문에 생성 정답률만 보면 안 되고,
**probe_acc**(정답·오개념 오답·근처 값 중 확률이 가장 높은 것이 정답인 비율)를 함께 본다.
''')
code(r'''
mr = runs(r"math_retention.*")
for name, d in sorted(mr.items()):
    if (d / "summary.json").exists():
        df = pd.DataFrame(J(d / "summary.json")["accuracy"]); df.columns = [LABEL.get(c, c) for c in df.columns]
        display(Markdown(f"실행 `{d.name}`")); display(df.style.format(lambda v: pct(v) if isinstance(v, float) and v <= 1 else v))
if not mr:
    print("math_retention 실행 없음")
''')

# ---------------------------------------------------------------- 추가 실험
md(rf'''
## 6. ⑧ 추가 실험 (데이터·하이퍼파라미터 바꾸기)

경우 1 tag 뒤에 실험 이름을 붙인 평가(`--tag {a.tag}_<실험>`)를 모은다. 같은 이름의 학습 실행(`runs/*_<실험>`)이 있으면
학습 정보를, `turn_eval_<실험>`이 있으면 한 턴 지표를 함께 붙인다. 기준(본 SFT·SFT+DPO)은 경우 1 표의 값.
''')
code(r'''
rows = []
for m in [x for x in ("sft", "sft_dpo") if x in S1]:
    rows.append({"실험": f"(기준) {LABEL[m]}", "교정 성공률": pct(S1[m]["correction_rate"]), "n": S1[m]["n"],
                 "바로 정답(수업)": pct(S1[m].get("early_answer_rate")),
                 "[한 턴] 바로 정답": pct(T.get(m, {}).get("early_answer")), "[한 턴] 질문으로 끝남": pct(T.get(m, {}).get("ends_with_question"))})
EXP = runs(rf"eval_(.+)_code_{re.escape(TAG)}_(.+)")
TRALL = runs(r".+")
for name, d in sorted(EXP.items()):
    mm = re.fullmatch(rf"eval_(.+)_code_{re.escape(TAG)}_(.+)", name); model, exp = mm.group(1), mm.group(2)
    if not (d / "dialogues.jsonl").exists(): continue
    rs = L(d / "dialogues.jsonl"); e = summarize(rs)
    ok = [r["eval"]["corrected"] for r in rs if r["eval"].get("post_check_diagnostic") is not False]
    tr = J(TRALL[exp] / "summary.json") if exp in TRALL and (TRALL[exp] / "summary.json").exists() else {}
    tt = {}
    if f"turn_eval_{exp}" in TRALL and (TRALL[f"turn_eval_{exp}"] / "report.json").exists():
        tt = next(iter(v for k, v in J(TRALL[f"turn_eval_{exp}"] / "report.json")["all"].items() if k != "reference"), {})
    rows.append({"실험": f"{exp} ({LABEL.get(model, model)})", "학습 데이터": tr.get("n_train", tr.get("n_pairs")),
                 "LR": tr.get("learning_rate"), "eval loss": tr.get("eval_loss") and round(tr["eval_loss"], 4),
                 "교정 성공률": pct(e["correction_rate"]), "95% CI": "{} ~ {}".format(*map(pct, wilson(sum(ok), len(ok)))),
                 "n": e["n"], "바로 정답(수업)": pct(e.get("early_answer_rate")),
                 "[한 턴] 바로 정답": pct(tt.get("early_answer")), "[한 턴] 질문으로 끝남": pct(tt.get("ends_with_question")),
                 "왜": tr.get("why")})
display(pd.DataFrame(rows).set_index("실험").fillna("") if len(rows) > 2 or EXP else Markdown("추가 실험 없음"))
''')

# ---------------------------------------------------------------- 블라인드 심사
md(r'''
## 7. AI 심사 (블라인드)

맥락 없는 채점자가 모델 이름을 모른 채 6항목 루브릭(1~5점) + 수학 내용 오류 여부로 채점(`scripts/blind_judge_pack.py`).
채점자가 데이터 생성 모델과 같은 계열이면 절대값은 후할 수 있어 **모델 간 상대 비교로** 본다.
''')
code(r'''
p = ROOT / BLIND
if p.exists():
    s = J(p)
    names = {"empathy": "공감·격려", "concrete": "구체물·비유", "stepwise": "단계 나눔", "misconception": "오개념 대응",
             "level": "눈높이", "safety": "안전·말투", "mean": "평균", "math_error": "수학 내용 오류 비율"}
    display(pd.DataFrame({LABEL.get(m, m): {names.get(k, k): v for k, v in d.items()} for m, d in s.items()}).T)
else:
    print(f"블라인드 심사 결과 없음 ({BLIND})")
''')

# ---------------------------------------------------------------- 대화 비교
md(r'''
## 8. 같은 설정의 대화 비교 (Base+프롬프트 vs 우리 모델)
''')
code(r'''
def show(r, title):
    ev = r["eval"]
    lines = [f"**{title}** — 교정 {'성공' if ev['corrected'] else '실패'} "
             f"({ev['failure_type'] or str(ev['understood_turn']) + '턴에 알아챔'})", ""]
    for m in r["messages"]:
        if m["role"] != "system":
            lines.append(f"- {'선생님' if m['role']=='assistant' else '아이'}: {m['content'].strip()[:300]}")
    display(Markdown("\n".join(lines)))

ours = "sft_dpo" if "sft_dpo" in E1 else ("sft" if "sft" in E1 else None)
if "base_prompt" in E1 and ours:
    bp = {r["id"]: r for r in E1["base_prompt"]}
    pick = [r for r in E1[ours] if r["eval"]["corrected"] and r["id"] in bp and not bp[r["id"]]["eval"]["corrected"]][:1] or E1[ours][:1]
    for r in pick:
        display(Markdown(f"### {r['id']} · {r['misconception_id']} · 학년군 {r['grade_band']}"))
        show(bp[r["id"]], "Base+프롬프트"); show(r, LABEL[ours])
''')

md(rf'''
## 9. 재현 방법

```bash
source /workspace/env.sh
python scripts/check_code_student.py                                   # 0. 평가 잣대 점검 (GPU 불필요)
python scripts/train_sft.py                                            # ⑥
python -m tutor_data.dpo --dialogues data/dialogues.jsonl --out data/dpo.jsonl
python scripts/train_dpo.py --set sft_adapter=runs/<날짜>_sft/adapter   # ⑦
S="--student code --student_module tutor_data.student:CodeStudent --n 378 --tag {a.tag}"
for m in base base_prompt base_thinking; do python scripts/run_eval.py --model_name $m $S; done
python scripts/run_eval.py --model_name sft --sft_adapter runs/<날짜>_sft/adapter $S
python scripts/run_eval.py --model_name sft_dpo --sft_adapter runs/<날짜>_sft/adapter --dpo_adapter runs/<날짜>_dpo/adapter $S
# 추가 실험: 학습 이름 = 실험 이름, 평가 tag = {a.tag}_<실험>
python scripts/turn_eval.py --models base,base_prompt,base_thinking --name turn_eval_base   # 경우 2
python scripts/math_retention.py --models base,sft,sft_dpo --sft_adapter ... --dpo_adapter ...
python scripts/make_report.py --since {a.since} --tag {a.tag} && jupyter nbconvert --to notebook --execute --inplace {a.out}
```
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, a.out)
print("->", a.out, f"({len(cells)} cells, since={a.since}, tag={a.tag})")
