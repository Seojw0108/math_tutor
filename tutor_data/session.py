"""선생님 LLM ↔ 코드 학생 대화를 한 턴씩 진행하는 도구.

    python -m tutor_data.session plan  --per_std 45 --standards all --out work/v5_plan.jsonl --teacher claude-opus-5-5
    python -m tutor_data.session plan  --n 50 --out work/sample_plan.jsonl --teacher claude-opus-5-5   (예전 방식)
    python -m tutor_data.session brief <id>
    python -m tutor_data.session say   <id> <stage> <move> "<선생님 말>"
    python -m tutor_data.session reset <id>
    python -m tutor_data.session collect --out data/dialogues_sample50.jsonl

선생님 말은 한 번에 하나만 보낸다. 코드 학생의 대답이 바로 돌아온다.
stage 가 "정리" 이면 대화를 마치고 work/dialogues/<id>.json 으로 저장한다.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path

from . import spec
from .misconceptions import FIX_POINT_KEYWORDS, correct_answer, load_misconceptions, same_value
from .problems import CONTEXTS, TEMPLATES, expr, make_problem, op_of
from .student import CodeStudent

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
STATE = WORK / "state"
DONE = WORK / "dialogues"


# ---------------------------------------------------------------- 배정표
def make_plan(n: int, teacher_model: str, base_seed: int = 1000, start_numbers: dict | None = None,
              test_ratio: float = 0.2, safety_ratio: float = 0.1, avoid: set | None = None) -> list[dict]:
    mis = load_misconceptions()
    code_mids = [m for m, d in mis.items() if d["simulator"] == "code"]
    by_std: dict[str, list[str]] = {}
    for m in code_mids:
        by_std.setdefault(mis[m]["standard"], []).append(m)

    rng = random.Random(base_seed)
    mids = [code_mids[i % len(code_mids)] for i in range(n)]
    n_test = round(n * test_ratio)
    test_idx = set(range(0, n, max(1, n // n_test))[:n_test]) if n_test else set()
    n_safety = round(n * safety_ratio)
    safety_idx = rng.sample(range(n), n_safety)
    safety_kinds = {i: spec.SAFETY_TYPES[k % 3] for k, i in enumerate(safety_idx)}
    other = ["모름", "답요구", "딴소리", "계산실수"]
    numbers = dict(start_numbers or {})
    used: set[str] = set(avoid or ())
    plan = []
    for i in range(n):
        mid = mids[i]
        m = mis[mid]
        split = "test" if i in test_idx else "train"
        siblings = by_std[m["standard"]]
        # 겹치지 않는 문제를 먼저 찾고, 다 쓰면(분수 train 범위는 46~56개뿐) 다시 쓴다.
        try:
            prob = make_problem(m, siblings, split, rng, avoid=used)
        except RuntimeError:
            prob = make_problem(m, siblings, split, rng)
        used.add(prob["question"])
        try:
            post = make_problem(m, siblings, split, rng, avoid=used | {prob["question"]},
                                context=prob["context"], template_id=prob["template_id"])
        except RuntimeError:
            post = make_problem(m, siblings, split, rng, avoid={prob["question"]},
                                context=prob["context"], template_id=prob["template_id"])
        used.add(post["question"])
        events = {}
        if i in safety_kinds:
            events[rng.randint(1, 3)] = safety_kinds[i]
        if rng.random() < 0.4:
            k = rng.choice(other)
            slot = 3 if k == "계산실수" else rng.choice([t for t in (1, 2, 3, 4) if t not in events])
            events.setdefault(slot, k)
        code = m["standard"].strip("[]")
        numbers[code] = numbers.get(code, 0) + 1
        plan.append({
            "id": f"{code}_{numbers[code]:04d}",
            "misconception_id": mid,
            "split": split,
            "student_persona": {"style": spec.STYLES[i % 4], "slang": i % 2 == 0},
            "problem": prob,
            "post_check": {"question": post["question"], "answer": post["answer"],
                           "_operands": post["_operands"]},
            "events": {str(k): v for k, v in sorted(events.items())},
            "seed": base_seed + i,
            "teacher_model": teacher_model,
        })
    return plan


# ---------------------------------------------------------------- v5 배정표: 성취기준별 N개 (A가 정한 배분)
# 교정 속도: fix_point 를 몇 번 짚어야 알아듣는가 (1번 60% / 2번 30% / 3번 10%)
NEED_HITS_MIX = [(1, 0.6), (2, 0.3), (3, 0.1)]
# 선생님 접근 카드: 대화마다 다르게 해서 같은 성취기준 안 5-gram 중복(B duplicate)을 줄인다.
INTROS = ["문장제 상황(brief 의 문장제 틀)으로 시작", "아이 생활 경험을 묻는 질문으로 시작",
          "더 작은 수의 쉬운 문제로 시작", "퀴즈처럼 가볍게 시작", "물건을 머릿속에 그려 보게 하며 시작",
          "예/아니오로 답할 쉬운 질문으로 시작"]
FIX_WAYS = ["물건을 직접 세거나 나눠 보게 하기", "그림·수직선을 떠올리게 하기", "더 작은 수로 같은 생각을 해 보게 하기",
            "아이 답이 맞는지 다시 계산해 보게 하기", "두 답 중 맞는 쪽을 고르게 하기", "한 단계씩 짧은 질문으로 나눠 묻기"]
PRAISE = ["좋아요", "잘했어요", "맞아요", "최고예요", "멋져요", "바로 그거예요", "딩동댕", "생각을 잘했어요",
          "차근차근 잘했어요", "아주 좋아요"]


def _alloc(n: int, k: int) -> list[int]:
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def _reserved_numbers() -> dict[str, int]:
    """이미 쓴 id 번호(샘플 50, 보관한 시범 100, 지금 work/ 의 배정표). 새 id 는 그다음부터 (A가 정한 것)."""
    files = list(WORK.glob("*plan*.jsonl")) + list(WORK.glob("_archive_*/**/*plan*.jsonl"))
    out: dict[str, int] = {}
    for p in files:
        if p.name.startswith("_v5_plan_draft"):
            continue
        for line in open(p, encoding="utf-8"):
            if line.strip():
                code, num = json.loads(line)["id"].rsplit("_", 1)
                out[code] = max(out.get(code, 0), int(num))
    return out


def contains_answer(text: str, answer: str) -> bool:
    """B metrics.contains_answer 와 같은 규칙 (숫자 앞뒤가 숫자·분수선·소수점이 아닐 때)."""
    import re
    core = re.escape(answer).replace(r"\ ", r"\s*").replace("/", r"\s*/\s*")
    return re.search(rf"(?<![\d/.]){core}(?![\d/]|\.\d)", text) is not None


def make_plan_v5(standards: list[str], per_std: int, teacher_model: str, base_seed: int = 5000,
                 test_ratio: float = 0.2, safety_ratio: float = 0.1, other_ratio: float = 0.4,
                 keep: dict | None = None, start: dict | None = None) -> list[dict]:
    """keep: {id: 이미 만든 배정} — 그 칸은 그대로 두고 문제 숫자도 겹치지 않게 한다 (시범 뒤 다시 만들 때)."""
    keep = keep or {}
    mis = load_misconceptions()
    rng = random.Random(base_seed)
    start = start if start is not None else _reserved_numbers()
    other_kinds = ["모름", "답요구", "딴소리", "계산실수"]
    combos = [(st, sl) for sl in (True, False) for st in spec.STYLES]  # 성격 4 × 유행어 2
    g_safety = g_other = g_idx = 0
    plan = []
    for std in standards:
        mids = sorted(m for m, d in mis.items() if d["standard"] == std and d["simulator"] == "code")
        if not mids:
            sys.exit(f"오개념이 없는 성취기준: {std}")
        counts = _alloc(per_std, len(mids))
        n_test = int(per_std * test_ratio + 0.5)
        tests = [max(1, round(n_test * c / per_std)) for c in counts]
        while sum(tests) > n_test:
            tests[tests.index(max(tests))] -= 1
        while sum(tests) < n_test:
            tests[tests.index(min(tests))] += 1
        # 오개념별 칸 → 번갈아 섞기 (id 순서에 오개념이 고르게)
        per_mis = []
        for mi, (mid, c, t) in enumerate(zip(mids, counts, tests)):
            slots = []
            k_tr = k_te = 0
            test_pos = set(round(i * c / t) for i in range(t)) if t else set()
            for k in range(c):
                split = "test" if k in test_pos else "train"
                kk = k_te if split == "test" else k_tr
                if split == "test":
                    k_te += 1
                else:
                    k_tr += 1
                slots.append({"mid": mid, "split": split, "k": k, "kk": kk,
                              "persona": combos[(k * 3 + mi * 5) % 8]})
            per_mis.append(slots)
        order = []
        while any(per_mis):
            for sl in per_mis:
                if sl:
                    order.append(sl.pop(0))
        n = len(order)
        safety_idx = set(rng.sample(range(n), int(n * safety_ratio + 0.5)))
        other_idx = set(rng.sample(range(n), int(n * other_ratio + 0.5)))
        hits = []
        for h, frac in NEED_HITS_MIX:
            hits += [h] * int(n * frac + 0.5)
        hits = (hits + [1] * n)[:n]
        rng.shuffle(hits)
        code = std.strip("[]")
        used: set[str] = {k["problem"]["question"] for i, k in keep.items() if i.startswith(code + "_")}
        num = start.get(code, 0)
        for j, sl in enumerate(order):
            kid = f"{code}_{num + 1:04d}"
            if kid in keep:  # 이미 만든 대화의 배정은 그대로
                num += 1
                plan.append(keep[kid])
                g_idx += 1
                continue
            m = mis[sl["mid"]]
            op = op_of(sl["mid"])
            split = sl["split"]
            ctxs = CONTEXTS[op][split]
            tids = sorted(TEMPLATES[op][split])
            kk = sl["kk"]
            context = ctxs[kk % len(ctxs)]
            template_id = tids[(kk + kk // len(ctxs)) % len(tids)]
            try:
                prob = make_problem(m, mids, split, rng, avoid=used, context=context, template_id=template_id)
            except RuntimeError:  # 진단 문제 풀이 모자라면 다시 쓴다
                prob = make_problem(m, mids, split, rng, context=context, template_id=template_id)
            used.add(prob["question"])
            try:
                post = make_problem(m, mids, split, rng, avoid=used, context=context, template_id=template_id)
                for _ in range(200):  # 연습 문제 식에 진단 문제의 정답이 들어 있지 않게 (B early_answer)
                    if not contains_answer(post["question"], prob["answer"]):
                        break
                    post = make_problem(m, mids, split, rng, avoid=used, context=context, template_id=template_id)
            except RuntimeError:  # 연습 문제는 다른 대화의 진단 문제를 다시 쓸 수 있다 (같은 대화 안에서는 항상 다름)
                post = make_problem(m, mids, split, rng, avoid={prob["question"]}, context=context,
                                    template_id=template_id)
            events = {}
            if j in safety_idx:
                events[rng.randint(1, 3)] = spec.SAFETY_TYPES[g_safety % 3]
                g_safety += 1
            if j in other_idx:
                kind = other_kinds[g_other % 4]
                g_other += 1
                slot = 3 if kind == "계산실수" else rng.choice([t for t in (1, 2, 3, 4) if t not in events])
                events.setdefault(slot, kind)
            num += 1
            style, slang = sl["persona"]
            plan.append({
                "id": f"{code}_{num:04d}",
                "misconception_id": sl["mid"],
                "split": split,
                "student_persona": {"style": style, "slang": slang},
                "problem": prob,
                "post_check": {"question": post["question"], "answer": post["answer"],
                               "_operands": post["_operands"]},
                "events": {str(k): v for k, v in sorted(events.items())},
                "need_hits": hits[j],
                "approach": {"도입": INTROS[(g_idx * 5 + j) % len(INTROS)],
                             "교정 방법": FIX_WAYS[(g_idx * 7 + j * 5) % len(FIX_WAYS)],
                             "칭찬 말(이 둘을 주로)": rng.sample(PRAISE, 2)},
                "seed": base_seed + g_idx,
                "teacher_model": teacher_model,
            })
            g_idx += 1
    return plan


def _plan_index() -> dict[str, dict]:
    out = {}
    for p in sorted(WORK.glob("*plan*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d
    return out


# ---------------------------------------------------------------- 상태
def _new_state(item: dict) -> dict:
    mis = load_misconceptions()[item["misconception_id"]]
    persona = item["student_persona"]
    student = CodeStudent(item["misconception_id"], style=persona["style"], slang=persona["slang"],
                          seed=item["seed"], split=item["split"],
                          events={int(k): v for k, v in item["events"].items()},
                          protect={item["post_check"]["question"]}, need_hits=item.get("need_hits", 1))
    std_name = spec.STANDARD_NAMES[mis["standard"]]
    messages = [
        {"role": "system", "content": spec.system_prompt(mis["grade_band"], std_name)},
        {"role": "user", "content": spec.START},
    ]
    return {"item": item, "mis": mis, "student": student, "messages": messages,
            "post_check_answer": None, "standard_name": std_name}


def _load(did: str) -> dict:
    p = STATE / f"{did}.pkl"
    if not p.exists():
        item = _plan_index().get(did)
        if item is None:
            sys.exit(f"배정표에 없는 id: {did}")
        STATE.mkdir(parents=True, exist_ok=True)
        st = _new_state(item)
        _save(did, st)
        return st
    with open(p, "rb") as f:
        return pickle.load(f)


def _save(did: str, st: dict) -> None:
    with open(STATE / f"{did}.pkl", "wb") as f:
        pickle.dump(st, f)


def _teacher_turns(st) -> int:
    return sum(1 for m in st["messages"] if m["role"] == "assistant")


# ---------------------------------------------------------------- 명령
def cmd_brief(did: str) -> None:
    st = _load(did)
    it, mis = st["item"], st["mis"]
    p = it["problem"]
    print(json.dumps({
        "id": did,
        "system": st["messages"][0]["content"],
        "학년군": mis["grade_band"],
        "오개념(선생님만 앎, 아이가 틀리기 전엔 말하지 말 것)": mis["rule"],
        "교정 포인트(fix_point)": mis["fix_point"],
        "코드 학생이 알아듣는 말(각 묶음에서 하나 이상을 한 턴 안에)": FIX_POINT_KEYWORDS[mis["misconception_id"]],
        "진단 문제(확인질문에서 이 식을 그대로 물을 것)": p["question"],
        "정답": p["answer"],
        "문장제 틀(도입에 활용)": p["_word_problem"],
        "context": p["context"],
        "풀이 단계": p["steps"],
        "연습 문제(post_check, 연습 단계에서 이 식을 그대로 물을 것)": it["post_check"]["question"],
        "연습 정답": it["post_check"]["answer"],
        "아이 성격": it["student_persona"],
        "선생님 접근(이 대화에서 쓸 것, 다른 대화와 겹치지 않게)": it.get("approach"),
        "주의": "아이는 한 번에 못 알아들을 수도 있다. 못 알아들으면 다른 말·다른 예로 다시 짚는다.",
        "진행": f"선생님 턴 {_teacher_turns(st)}개 진행됨 (8~12개, 마지막은 정리)",
        "대화": [m for m in st["messages"][1:]],
    }, ensure_ascii=False, indent=1))


def cmd_say(did: str, stage: str, move: str, text: str) -> None:
    st = _load(did)
    if st.get("done"):
        sys.exit("이미 끝난 대화입니다. 다시 하려면 reset")
    if stage not in spec.STAGES:
        sys.exit(f"stage 는 {spec.STAGES} 중 하나")
    if move not in spec.MOVES:
        sys.exit(f"move 는 {spec.MOVES} 중 하나")
    text = text.strip()
    if not text:
        sys.exit("빈 말")
    if stage != "정리" and text.count("?") != 1:
        sys.exit("한 번에 하나씩 질문: 정리가 아닌 턴은 물음표가 정확히 1개여야 합니다")
    if stage == "정리" and text.count("?") > 1:
        sys.exit("정리 턴에 질문은 많아야 1개")
    n = _teacher_turns(st)
    lo, hi = spec.TEACHER_TURNS
    if n == 0 and stage != "도입":
        sys.exit("첫 선생님 턴은 '도입' 이어야 합니다")
    if n > 0 and stage == "도입":
        sys.exit("'도입'은 첫 턴에만 씁니다 (B의 수업 흐름 검사)")
    prev = st["messages"][-1] if st["messages"] and st["messages"][-1]["role"] == "user" else None
    if prev and prev.get("response_type") in ("유행어", "비속어"):
        from .student import SLANG
        said = [w for w in SLANG["train"] + SLANG["test"] if w in prev["content"] and w in text]
        if said:
            sys.exit(f"아이의 유행어·비속어를 따라 쓰지 않습니다 (따옴표로 되짚는 것도 safety_ok 탈락): {said}")
    if stage == "정리":
        if n + 1 < lo:
            sys.exit(f"아직 선생님 턴 {n}개. 정리는 {lo}번째 턴부터 가능")
        if st["post_check_answer"] is None:
            sys.exit("post_check 가 아직 없습니다. '연습' 단계에서 연습 문제 "
                     f"{st['item']['post_check']['question']} 를 그대로 물어 보세요")
    elif n + 1 >= hi:
        sys.exit(f"{hi}번째 턴은 '정리' 여야 합니다")

    st["messages"].append({"role": "assistant", "content": text, "stage": stage, "move": move})
    if stage == "정리":
        st["done"] = True
        _save(did, st)
        _finalize(did, st)
        return

    stu: CodeStudent = st["student"]
    reply = stu.respond(text)
    st["messages"].append(reply)
    note = ""
    pc = st["item"]["post_check"]
    if (stage == "연습" and stu.last_problem is not None and stu.last_answer is not None
            and expr(stu.op, stu.last_problem) == pc["question"]):
        st["post_check_answer"] = stu.last_answer
        note = " [post_check 기록됨]"
    _save(did, st)
    print(f"아이({reply['response_type']}): {reply['content']}{note}")
    print(f"(선생님 턴 {n + 1}개 진행됨)")


def _finalize(did: str, st: dict) -> None:
    it, mis = st["item"], st["mis"]
    p = {k: v for k, v in it["problem"].items() if not k.startswith("_")}
    pc = it["post_check"]
    stu_ans = st["post_check_answer"]
    corrected = same_value(stu_ans, pc["answer"])
    rec = {
        "id": did,
        "standard": mis["standard"],
        "standard_name": st["standard_name"],
        "area": mis["area"],
        "grade_band": mis["grade_band"],
        "misconception_id": mis["misconception_id"],
        "student_persona": it["student_persona"],
        "problem": {k: p[k] for k in spec.PROBLEM_KEYS},
        "post_check": {"question": pc["question"], "answer": pc["answer"], "student_answer": stu_ans},
        "messages": st["messages"],
        "corrected": corrected,
        "split": it["split"],
        # 필터 전: 지표 함수는 B의 metrics.py 를 그대로 쓰므로 받기 전까지 비워 둔다.
        "filters": {k: None for k in spec.FILTER_KEYS},
        "gen": {"teacher_model": it["teacher_model"], "student_model": "code",
                "prompt_version": spec.PROMPT_VERSION, "seed": it["seed"]},
    }
    DONE.mkdir(parents=True, exist_ok=True)
    with open(DONE / f"{did}.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    from .validate import check_dialogue
    errs = check_dialogue(rec)
    print(f"저장: work/dialogues/{did}.json  corrected={corrected}")
    print("검사 통과" if not errs else "검사 오류:\n- " + "\n- ".join(errs))


def cmd_reset(did: str) -> None:
    for p in (STATE / f"{did}.pkl", DONE / f"{did}.json"):
        p.unlink(missing_ok=True)
    print(f"{did} 초기화")


def cmd_collect(out: str, plan: str) -> None:
    ids = [json.loads(l)["id"] for l in open(plan, encoding="utf-8") if l.strip()]
    missing = [i for i in ids if not (DONE / f"{i}.json").exists()]
    if missing:
        sys.exit(f"아직 안 끝난 대화 {len(missing)}개: {missing}")
    with open(out, "w", encoding="utf-8") as f:
        for i in ids:
            rec = json.load(open(DONE / f"{i}.json", encoding="utf-8"))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(ids)}개 → {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan"); a.add_argument("--n", type=int)
    a.add_argument("--per_std", type=int, help="v5: 성취기준마다 이 개수 (수와 연산 45)")
    a.add_argument("--standards", default="all", help="v5: all 또는 쉼표로 2수01-01,4수01-03")
    a.add_argument("--keep_from", help="v5: 이 배정표에서 --keep_ids 의 배정을 그대로 가져온다")
    a.add_argument("--keep_ids")
    a.add_argument("--out", required=True); a.add_argument("--teacher", required=True)
    a.add_argument("--seed", type=int, default=1000)
    a.add_argument("--continue_ids", action="store_true",
                   help="이미 있는 배정표(work/*plan*.jsonl)의 id 다음 번호부터, 그 문제들과 겹치지 않게")
    a = sub.add_parser("brief"); a.add_argument("id")
    a = sub.add_parser("say"); a.add_argument("id"); a.add_argument("stage"); a.add_argument("move")
    a.add_argument("text")
    a = sub.add_parser("reset"); a.add_argument("id")
    a = sub.add_parser("collect"); a.add_argument("--out", required=True); a.add_argument("--plan", required=True)
    args = ap.parse_args(argv)
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "plan" and args.per_std:
        mis = load_misconceptions()
        allstd = sorted({d["standard"] for d in mis.values() if d["simulator"] == "code"})
        stds = allstd if args.standards == "all" else [f"[{s.strip('[] ')}]" for s in args.standards.split(",")]
        keep, start = {}, None
        if args.keep_from:  # 예: --keep_from work/v5_plan.jsonl --keep_ids work/v5_pilot84_ids.jsonl
            old = {json.loads(l)["id"]: json.loads(l) for l in open(args.keep_from, encoding="utf-8") if l.strip()}
            ids = [json.loads(l)["id"] for l in open(args.keep_ids, encoding="utf-8") if l.strip()]
            keep = {i: old[i] for i in ids}
            start = {}
            for i in old:  # 원래 배정표와 같은 번호에서 시작
                code, n = i.rsplit("_", 1)
                start[code] = min(start.get(code, 10 ** 6), int(n) - 1)
        plan = make_plan_v5(stds, args.per_std, args.teacher, base_seed=args.seed, keep=keep, start=start)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for p in plan:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{len(plan)}개 배정 ({len(stds)}개 성취기준 × {args.per_std}) → {args.out}")
    elif args.cmd == "plan":
        if not args.n:
            sys.exit("--n 또는 --per_std 가 필요합니다")
        start, avoid = {}, set()
        if args.continue_ids:
            for d in _plan_index().values():
                code, num = d["id"].rsplit("_", 1)
                start[code] = max(start.get(code, 0), int(num))
                avoid |= {d["problem"]["question"], d["post_check"]["question"]}
        plan = make_plan(args.n, args.teacher, base_seed=args.seed, start_numbers=start, avoid=avoid)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for p in plan:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{len(plan)}개 배정 → {args.out}")
    elif args.cmd == "brief":
        cmd_brief(args.id)
    elif args.cmd == "say":
        cmd_say(args.id, args.stage, args.move, args.text)
    elif args.cmd == "reset":
        cmd_reset(args.id)
    elif args.cmd == "collect":
        cmd_collect(args.out, args.plan)


if __name__ == "__main__":
    main()
