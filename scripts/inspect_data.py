"""A의 dialogues 파일이 오면 제일 먼저 돌리는 검사. 학습에 써도 되는지 판단할 근거를 한 장으로 만든다.

  python scripts/inspect_data.py --inp data/dialogues_pilot100.jsonl
  python scripts/inspect_data.py --inp data/dialogues.jsonl --target_per_standard 30 --out results/data_check.md

검사 5가지
  1. 형식    필수 칸, 중복 id, split 값
  2. 필터    B의 metrics.py 로 filters 를 다시 계산해 A 값과 같은지, 통과율, 떨어진 이유, 목록 밖 낱말
  3. 누수    train/test 사이에 같은 문제·사후 문제·숫자 조합·템플릿·소재·대화가 있는가
  4. 다양성  선생님/아이 말 중복, 단계 순서·턴 수·질문 비율이 얼마나 똑같은가, 교정 성공률
  5. 분포    영역·학년군·성취기준·오개념·성격별 개수, 성취기준별 통과 수 (--target_per_standard)
같은 오개념이 train/test 양쪽에 있는 것은 설계다 (새 숫자·새 소재로 같은 오개념을 고치는지 본다).
결과: 화면 + --out 마크다운 (기본: 입력 파일 옆 <이름>.check.md) + 같은 이름 .json
"""
import argparse
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutor import metrics as M  # noqa: E402
from tutor.io_utils import read_jsonl  # noqa: E402

REQUIRED = ["id", "standard", "standard_name", "area", "grade_band", "misconception_id", "student_persona",
            "problem", "post_check", "messages", "split"]

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--target_per_standard", type=int, default=0, help="성취기준별 통과(train) 목표 개수. 0 이면 생략")
ap.add_argument("--near_dup", type=float, default=0.5, help="test 대화가 train 대화와 이 값 이상 비슷하면 누수 의심")
ap.add_argument("--no_recompute", action="store_true", help="filters 다시 계산 생략 (빠르게)")
a = ap.parse_args()

rows = read_jsonl(a.inp)
lines: list[str] = []
verdict: list[tuple[str, str]] = []  # (OK|WARN|FAIL, 내용)
report: dict = {"file": a.inp, "n": len(rows)}


def out(s=""):
    lines.append(s)


def judge(level, msg):
    verdict.append((level, msg))


def pct(x, n):
    return f"{x}/{n} ({100 * x / max(n, 1):.0f}%)"


def teacher(r):
    return [m["content"] for m in r["messages"] if m["role"] == "assistant"]


def student(r):
    return [m["content"] for m in r["messages"] if m["role"] == "user" and m["content"] != "[수업 시작]"]


# ---------------------------------------------------------------- 1. 형식
out(f"# 데이터 검사: `{Path(a.inp).name}` ({len(rows)}건)")
out()
out("## 1. 형식")
missing = Counter(k for r in rows for k in REQUIRED if k not in r)
ids = Counter(r.get("id") for r in rows)
dup_ids = [i for i, c in ids.items() if c > 1]
splits = Counter(r.get("split") for r in rows)
out(f"- 빠진 칸: {dict(missing) or '없음'}")
out(f"- 중복 id: {len(dup_ids)}개 {dup_ids[:5]}")
out(f"- split: {dict(splits)}")
report["format"] = {"missing": dict(missing), "dup_ids": dup_ids, "split": dict(splits)}
if missing:
    judge("FAIL", f"필수 칸이 빠짐: {dict(missing)}")
if dup_ids:
    judge("FAIL", f"중복 id {len(dup_ids)}개")
bad_split = {k: v for k, v in splits.items() if k not in ("train", "test", "val")}
if bad_split:
    judge("WARN", f"split 값이 train/test 가 아님: {bad_split} (train_sft.py 는 split 이 없으면 모두 train 으로 본다)")
rows = [r for r in rows if not any(k not in r for k in ("messages", "split", "problem", "post_check"))]
if not rows:
    print("\n".join(lines))
    sys.exit("messages·split·problem·post_check 칸이 모두 있는 대화가 없어 검사를 멈춘다")
tr = [r for r in rows if r["split"] == "train"]
te = [r for r in rows if r["split"] == "test"]

# ---------------------------------------------------------------- 2. 필터
out()
out("## 2. 필터 (B의 metrics.py)")
if M._kiwi() is None:
    judge("FAIL", "kiwipiepy 가 없어 easy_words 값이 틀린다. `pip install kiwipiepy==0.25.1` 후 다시 돌릴 것")
B = {}
oov = Counter()
if not a.no_recompute:
    for r in rows:
        f = M.compute_filters(r, return_details=True)
        oov.update(f.pop("_details")["oov"])
        B[r["id"]] = f
    tmp = [{**r, "filters": B[r["id"]]} for r in rows]
    n_dup = M.mark_duplicates(tmp)
    B = {t["id"]: t["filters"] for t in tmp}
    mism = Counter()
    examples = []
    for r in rows:
        fa = r.get("filters") or {}
        for k, vb in B[r["id"]].items():
            if k not in fa or k in ("judge", "duplicate", "passed"):
                continue
            va = fa[k]
            same = abs(va - vb) < 1e-3 if isinstance(va, (int, float)) and isinstance(vb, (int, float)) \
                and not isinstance(va, bool) else va == vb
            if not same:
                mism[k] += 1
                if len(examples) < 5:
                    examples.append((r["id"], k, va, vb))
    has_a = sum(1 for r in rows if r.get("filters"))
    out(f"- A가 채운 filters: {pct(has_a, len(rows))}. A 값과 B 재계산이 다른 칸: {dict(mism) or '없음'}")
    for e in examples:
        out(f"  - {e[0]} {e[1]}: A={e[2]} B={e[3]}")
    if has_a and mism:
        judge("WARN", f"A와 B 필터 값이 다름 {dict(mism)} -> metrics.py·어휘 목록·kiwipiepy 버전이 같은지 확인 "
                      "(B가 고친 뒤라면 A도 새 버전으로 다시 계산해야 한다. 학습에는 B 재계산 값을 쓴다)")
    elif has_a:
        judge("OK", "A의 필터 값을 B 코드로 다시 계산해도 같다")
    fails = Counter()
    for r in rows:
        f, t = B[r["id"]], M.thresholds_for(r.get("grade_band"))
        fails["corrected"] += f["corrected"] is False
        fails["calc_ok"] += not f["calc_ok"]
        fails["easy_words"] += f["easy_words"] < t["easy_words_min"]
        fails["avg_sentence_len"] += f["avg_sentence_len"] > t["avg_sentence_len_max"]
        fails["question_ratio"] += f["question_ratio"] < t["question_ratio_min"]
        fails["early_answer"] += bool(f["early_answer"])
        fails["safety_ok"] += not f["safety_ok"]
    fails["duplicate"] = n_dup
    n_pass = sum(B[r["id"]]["passed"] for r in rows)
    judged = sum(1 for r in rows if (r.get("filters") or {}).get("judge") is not None)
    out(f"- 통과(심사 제외): {pct(n_pass, len(rows))} | train {sum(B[r['id']]['passed'] for r in tr)}/{len(tr)}"
        f" | test {sum(B[r['id']]['passed'] for r in te)}/{len(te)}")
    out(f"- 떨어진 이유(한 대화가 여러 개일 수 있음): {dict((k, v) for k, v in fails.items() if v) or '없음'}")
    out(f"- AI 심사 점수(judge)가 있는 대화: {pct(judged, len(rows))}")
    ew = sorted(B[r["id"]]["easy_words"] for r in rows)
    out(f"- easy_words 최소/중앙/최대: {ew[0]} / {ew[len(ew) // 2]} / {ew[-1]}")
    out("- 목록 밖 낱말 상위 30 (쉬운 말이면 basic_words.txt 에 추가): "
        + ", ".join(f"{w}({c})" for w, c in oov.most_common(30)))
    report["filters"] = {"passed": n_pass, "fail_counts": dict(fails), "mismatch": dict(mism), "judged": judged,
                         "top_oov": oov.most_common(60)}
    ratio = n_pass / max(len(rows), 1)
    if ratio < 0.6:
        judge("WARN", f"통과율 {ratio:.0%}. 기준이 너무 빡빡한지(목록 밖 낱말 확인) 데이터 문제인지 먼저 가린다")
    if fails["easy_words"] and fails["easy_words"] >= 0.5 * max(1, sum(fails.values())):
        judge("WARN", "떨어진 이유 대부분이 easy_words -> 목록 밖 낱말이 정말 어려운 말인지 먼저 본다 (목록 빈틈일 수 있음)")
    if judged < len(rows):
        judge("WARN", f"AI 심사 점수가 없는 대화 {len(rows) - judged}건 -> apply_filters.py --judge 필요")

# ---------------------------------------------------------------- 3. 누수
out()
out("## 3. train/test 누수")


def nums(q):
    return tuple(re.findall(r"\d+", q or ""))


keys = {
    "문제(problem.question)": lambda r: r["problem"].get("question"),
    "사후 문제(post_check.question)": lambda r: r["post_check"].get("question"),
    "문제 숫자 조합": lambda r: nums(r["problem"].get("question")),
    "template_id": lambda r: r["problem"].get("template_id"),
    "소재(context)": lambda r: r["problem"].get("context"),
    "gen.seed": lambda r: (r.get("gen") or {}).get("seed"),
}
leak = {}
for name, f in keys.items():
    s_tr = {f(r) for r in tr} - {None, ()}
    s_te = {f(r) for r in te} - {None, ()}
    inter = s_tr & s_te
    leak[name] = len(inter)
    out(f"- {name}: train {len(s_tr)}종 / test {len(s_te)}종 / 겹침 {len(inter)} {sorted(map(str, inter))[:6]}")
q_tr = {r["problem"].get("question") for r in tr} | {r["post_check"].get("question") for r in tr}
q_te = {r["problem"].get("question") for r in te} | {r["post_check"].get("question") for r in te}
cross = sorted(map(str, (q_tr & q_te) - {None}))
out(f"- 문제·사후 문제를 섞어서 본 겹침: {len(cross)} {cross[:6]}")


def grams(r, n=5):
    w = " ".join(teacher(r)).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


G = {id(r): grams(r) for r in rows}
by_std = defaultdict(list)
for r in tr:
    by_std[r.get("standard")].append(r)
near = []
for r in te:
    g = G[id(r)]
    best, best_id = 0.0, None
    for x in by_std.get(r.get("standard"), []):  # 같은 성취기준 안에서만 비교 (다른 기준은 내용이 달라 겹칠 일 없음)
        h = G[id(x)]
        j = len(g & h) / max(1, len(g | h))
        if j > best:
            best, best_id = j, x["id"]
    near.append((best, r["id"], best_id))
near.sort(reverse=True)
n_near = sum(1 for b, *_ in near if b >= a.near_dup)
if near:
    out(f"- test 대화와 가장 비슷한 train 대화(선생님 말 5-gram Jaccard): 최대 {near[0][0]:.2f}, "
        f"중앙 {near[len(near) // 2][0]:.2f}, {a.near_dup} 이상 {n_near}건")
    for b, i, j in near[:3]:
        out(f"  - {i} ~ {j}: {b:.2f}")
leak["near_dup"] = n_near
leak["cross_question"] = len(cross)
report["leak"] = leak
hard = leak["문제(problem.question)"] + leak["사후 문제(post_check.question)"] + len(cross) + n_near
if hard:
    judge("FAIL", f"train/test 누수: 같은 문제/사후 문제 {leak['문제(problem.question)']}/"
                  f"{leak['사후 문제(post_check.question)']}, 섞어서 {len(cross)}, 거의 같은 대화 {n_near} -> 다시 나눠야 함")
elif leak["문제 숫자 조합"] or leak["template_id"]:
    judge("WARN", f"숫자 조합 {leak['문제 숫자 조합']}, template {leak['template_id']} 이 겹침 (A 규칙: test 는 다른 숫자 범위·템플릿)")
else:
    judge("OK", "train/test 사이에 같은 문제·사후 문제·숫자·템플릿·비슷한 대화 없음")
if leak["소재(context)"]:
    out(f"  (소재 겹침 {leak['소재(context)']}개는 가벼운 문제. A 규칙상 test 소재는 따로 쓰기로 함)")

# ---------------------------------------------------------------- 4. 다양성
out()
out("## 4. 다양성 (모델이 틀에 박힌 수업을 배우지 않을까)")
T = [t for r in rows for t in teacher(r)]
S = [s for r in rows for s in student(r)]
out(f"- 선생님 말 {len(T)}개 중 고유 {pct(len(set(T)), len(T))}")
out(f"- 아이 말 {len(S)}개 중 고유 {pct(len(set(S)), len(S))}. 많이 나온 말: "
    + " / ".join(f"{s}({c})" for s, c in Counter(S).most_common(5)))
seqs = Counter(">".join(m.get("stage", "?") for m in r["messages"] if m["role"] == "assistant") for r in rows)
top_seq, top_n = seqs.most_common(1)[0] if seqs else ("", 0)
out(f"- 단계 순서 종류 {len(seqs)}개. 가장 흔한 순서가 {pct(top_n, len(rows))}: {top_seq}")
nt = [len(teacher(r)) for r in rows]
qr = [M.question_ratio(teacher(r)) for r in rows]
out(f"- 선생님 턴 수: 최소 {min(nt)} / 평균 {st.mean(nt):.1f} / 최대 {max(nt)}")
out(f"- 질문 비율: 최소 {min(qr):.2f} / 최대 {max(qr):.2f} / 표준편차 {st.pstdev(qr):.3f}")
corr = Counter(r.get("corrected") for r in rows)
pc_ok = sum(1 for r in rows if r["post_check"].get("student_answer") == r["post_check"].get("answer"))
out(f"- corrected: {dict(corr)} | 사후 문제를 맞힌 대화 {pct(pc_ok, len(rows))}")
rt = Counter(m.get("response_type") for r in rows for m in r["messages"] if m["role"] == "user")
out(f"- 아이 반응 종류: {dict(rt.most_common())}")
report["diversity"] = {"teacher_unique": len(set(T)) / max(1, len(T)), "student_unique": len(set(S)) / max(1, len(S)),
                       "top_stage_seq_share": top_n / max(1, len(rows)), "turns": [min(nt), max(nt)],
                       "corrected": dict(corr)}
if len(set(T)) < 0.95 * len(T):
    judge("WARN", f"선생님 말 중복이 많음 (고유 {len(set(T)) / len(T):.0%}) -> 같은 문장을 외우게 된다")
if top_n / max(1, len(rows)) > 0.2 or max(nt) - min(nt) <= 4:
    judge("WARN", f"수업 모양이 비슷함 (같은 단계 순서 {top_n / len(rows):.0%}, 턴 수 {min(nt)}~{max(nt)}) "
                  "-> 모델도 늘 같은 틀로 가르칠 것. 학습엔 써도 되지만 발표에서 한계로 적는다")
if len(set(S)) < 0.8 * len(S):
    judge("WARN", f"아이 말이 단조로움 (고유 {len(set(S)) / len(S):.0%}). 손실은 선생님 말에만 걸려 학습엔 괜찮지만, "
                  "같은 코드 학생으로 평가하면 점수가 좋게 나올 수 있다")
if corr.get(False, 0) == 0 and pc_ok == len(rows):
    judge("WARN", "실패한 수업이 하나도 없음 -> corrected 필터는 아무것도 거르지 않는다 (생성 때 이미 걸렀을 가능성)")

# ---------------------------------------------------------------- 5. 분포
out()
out("## 5. 분포")
for name, f in [("영역", lambda r: r.get("area")), ("학년군", lambda r: r.get("grade_band")),
                ("성격", lambda r: json.dumps(r.get("student_persona"), ensure_ascii=False))]:
    out(f"- {name}: {dict(Counter(f(r) for r in rows).most_common())}")
stds = Counter(r.get("standard") for r in rows)
mis = Counter(r.get("misconception_id") for r in rows)
out(f"- 성취기준 {len(stds)}개 (대화 수 최소 {min(stds.values())} / 최대 {max(stds.values())})")
out(f"- 오개념 {len(mis)}개 (대화 수 최소 {min(mis.values())} / 최대 {max(mis.values())})")
report["distribution"] = {"standards": len(stds), "misconceptions": len(mis)}
if a.target_per_standard and B:
    pass_tr = Counter(r.get("standard") for r in tr if B[r["id"]]["passed"])
    short = {s: pass_tr.get(s, 0) for s in stds if pass_tr.get(s, 0) < a.target_per_standard}
    out(f"- 성취기준별 train 통과 수가 목표 {a.target_per_standard}개보다 적은 기준: {len(short)}개 "
        + ", ".join(f"{s}={c}" for s, c in sorted(short.items(), key=lambda x: x[1])[:15]))
    report["distribution"]["short_standards"] = short
    if short:
        judge("WARN", f"통과 수가 목표에 못 미치는 성취기준 {len(short)}개 -> A에게 추가 생성 요청 또는 목표 조정")
    else:
        judge("OK", f"모든 성취기준이 train 통과 {a.target_per_standard}개 이상")

# ---------------------------------------------------------------- 판단
icon = {"OK": "✅", "WARN": "⚠️", "FAIL": "❌"}
head = ["## 판단", ""]
for lv in ("FAIL", "WARN", "OK"):
    head += [f"- {icon[lv]} {m}" for l2, m in verdict if l2 == lv]
fail = any(lv == "FAIL" for lv, _ in verdict)
head += ["", "**결론: " + ("고칠 것을 먼저 고친 뒤 학습" if fail else "학습에 써도 됨 (⚠️ 는 알고 쓰기)") + "**", ""]
lines[2:2] = head
report["verdict"] = [{"level": lv, "msg": m} for lv, m in verdict]

text = "\n".join(lines)
print(text)
dst = Path(a.out) if a.out else Path(a.inp).with_suffix(".check.md")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(text + "\n", encoding="utf-8")
dst.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(f"\n-> {dst}")
