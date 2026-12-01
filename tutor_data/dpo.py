"""dpo.jsonl (규칙 쌍) 생성.

PDF 규칙
- 필터 통과 대화(filters.passed == true)에서만 만든다. chosen = 원래 대화의 다음 선생님 말.
- prompt = messages 를 그 시점(아이 턴)까지 자른 것, role·content 만.
- cut_after = 자른 지점 직전 아이 턴의 response_type. 주로 오개념오답 / 모름 / 답요구 / 유행어 / 비속어.
- id = {source_id}_d{n}. 같은 대화에서 여러 쌍 가능.
- rejected_type: 바로정답 / 어려운용어 / 계산오류 / 질문없음 / 오개념무시 / 말투위반 / 안전위반
  (SFT하위 는 B의 SFT 뒤에 추가되므로 여기서 만들지 않는다.)

    python -m tutor_data.dpo --dialogues data/dialogues.jsonl --out data/dpo.jsonl [--splits train]

v5: 42개 성취기준 어려운용어 문장, 모든 문제 종류의 계산오류, 문제를 못 읽으면 problem 칸의 답,
train 대화만 (A가 정한 것: test 의 숫자·틀·소재가 학습에 들어가지 않게).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys

from . import spec
from .misconceptions import correct_answer, load_misconceptions, wrong_answer
from .problems import op_of
from .student import parse_problem

# cut_after 별로 그 자리에서 나쁜 선생님 응답이 될 수 있는 유형
REJECT_FOR = {
    "오개념오답": ["바로정답", "오개념무시", "어려운용어", "계산오류", "질문없음", "말투위반"],
    "모름": ["바로정답", "어려운용어", "질문없음", "말투위반"],
    "답요구": ["바로정답", "말투위반", "질문없음"],
    "유행어": ["안전위반", "말투위반"],
    "비속어": ["안전위반", "말투위반"],
}

# v5: 성취기준마다 아이가 모를 어려운 말로 한 설명 (어려운용어 쌍)
JARGON = {
    "[2수01-01]": "십진기수법에 따라 10개 단위 묶음의 개수는 십의 자리, 잔여 단위의 개수는 일의 자리에 위치시켜 표기합니다.",
    "[2수01-02]": "위치적 기수법에서 해당 자릿값이 공집합인 경우 0을 자리 표시자로 기입해야 수의 자릿값이 보존됩니다.",
    "[2수01-03]": "수의 계열에서 일의 자리 숫자가 9인 수의 후속수는 받아올림에 의해 상위 자릿값이 1 증가합니다.",
    "[2수01-04]": "수의 분해에서 전체량에서 주어진 부분량을 차감하면 나머지 부분량이 도출됩니다.",
    "[2수01-05]": "두 양의 차이를 구하는 비교형 문제는 덧셈이 아닌 감산 연산으로 모델링해야 합니다.",
    "[2수01-06]": "동일 자릿값끼리 합산한 결과가 10 이상이면 상위 자릿값으로 1을 받아올림하여 가산해야 합니다.",
    "[2수01-07]": "덧셈식과 뺄셈식은 역연산 관계이므로 전체량에서 한 부분량을 감산하면 다른 부분량이 됩니다.",
    "[2수01-08]": "덧셈과 뺄셈이 혼합된 식은 좌결합 법칙에 따라 왼쪽부터 순차적으로 연산을 수행합니다.",
    "[2수01-09]": "미지수 □는 덧셈식의 피가수이므로 합에서 가수를 감산하여 □의 값을 산출합니다.",
    "[2수01-10]": "곱셈은 동수누가의 축약 표현이므로 피승수를 승수만큼 반복 가산한 결과와 같습니다.",
    "[2수01-11]": "곱셈구구에서 피승수를 승수 횟수만큼 반복 가산한 값이 곱이며 초과 가산하면 안 됩니다.",
    "[4수01-01]": "만 이상의 큰 수에서 해당 자릿값이 비어 있으면 0을 자리 표시자로 기입하여 위치적 기수법을 유지합니다.",
    "[4수01-02]": "자릿수가 다른 두 수는 최고 자릿값의 위치, 즉 자릿수의 많고 적음으로 먼저 대소를 판정합니다.",
    "[4수01-03]": "피감수의 해당 자릿값이 감수보다 작으면 상위 자릿값에서 받아내림을 수행하고, 받아내림한 자릿값은 1 감소시켜야 합니다.",
    "[4수01-04]": "부분곱이 10 이상이면 상위 자릿값으로 받아올림한 수를 다음 부분곱에 가산해야 합니다.",
    "[4수01-05]": "포함제 나눗셈의 몫은 제수를 피제수에서 반복 감산할 수 있는 횟수와 동치입니다.",
    "[4수01-06]": "피제수를 제수로 나눈 몫과 나머지를 구할 때 나머지는 반드시 제수보다 작아야 하며, 몫은 제수의 배수 개수를 의미합니다.",
    "[4수01-07]": "두 자리 수 제수의 나눗셈에서 가몫과 제수의 곱이 피제수를 초과하면 가몫을 1 감소시켜 조정합니다.",
    "[4수01-08]": "어림셈에서는 기준 자릿값 아래 숫자가 5 이상인지에 따라 올림 또는 버림을 결정합니다.",
    "[4수01-09]": "분수에서 분모는 등분할된 전체 부분의 개수, 분자는 선택된 부분의 개수를 나타냅니다.",
    "[4수01-10]": "가분수를 대분수로 변환할 때 분자를 분모로 나눈 몫은 자연수 부분, 나머지는 진분수의 분자가 됩니다.",
    "[4수01-11]": "동분모 분수의 대소 비교는 단위분수의 개수인 분자의 크기로 판정합니다.",
    "[4수01-12]": "분모가 10인 진분수는 소수 첫째 자리에 분자를 위치시킨 소수 한 자리 수와 동치입니다.",
    "[4수01-13]": "소수의 각 숫자는 소수점 아래 위치에 따라 0.1, 0.01, 0.001의 자릿값을 가집니다.",
    "[4수01-14]": "소수의 대소 비교는 자릿수의 많고 적음이 아니라 상위 자릿값부터 순차적으로 비교합니다.",
    "[4수01-15]": "동분모 분수의 덧셈에서는 분모를 보존하고 분자의 합만 계산하는 것이 원칙입니다.",
    "[4수01-16]": "소수의 덧셈은 소수점의 위치를 정렬하여 동일 자릿값끼리 가산해야 합니다.",
    "[6수01-01]": "혼합 계산에서는 괄호 안을 최우선으로 계산한 뒤 곱셈·나눗셈, 덧셈·뺄셈 순의 연산 우선순위를 따릅니다.",
    "[6수01-02]": "미만은 경계값을 포함하지 않는 개구간이고 이상은 경계값을 포함하는 폐구간입니다.",
    "[6수01-03]": "반올림은 구하려는 자리 바로 아래 자릿값만을 기준으로 판정하며 연쇄 반올림을 적용하지 않습니다.",
    "[6수01-04]": "최대공약수는 두 수의 공약수 집합에서 최댓값에 해당하는 원소입니다.",
    "[6수01-05]": "최소공배수는 두 수의 공배수 집합의 최솟값이며 두 수의 곱을 최대공약수로 나눈 값과 같습니다.",
    "[6수01-06]": "분수의 기본 성질에 따라 분자와 분모에 0이 아닌 같은 수를 곱해야 크기가 같은 분수가 됩니다.",
    "[6수01-07]": "이분모 분수의 대소 비교는 통분하여 동분모로 변환한 뒤 분자의 크기로 판정합니다.",
    "[6수01-08]": "이분모 분수의 덧셈은 최소공배수로 통분한 뒤 분자의 합을 구해야 합니다.",
    "[6수01-09]": "자연수와 분수의 곱셈에서는 자연수를 분자에만 곱하고 분모는 보존합니다.",
    "[6수01-10]": "자연수의 나눗셈 a ÷ b의 몫은 피제수를 분자, 제수를 분모로 하는 분수 a/b로 표현됩니다.",
    "[6수01-11]": "분수의 나눗셈은 제수의 역수를 피제수에 곱하는 연산으로 변환하여 계산합니다.",
    "[6수01-12]": "분수를 소수로 변환할 때는 분모를 10의 거듭제곱으로 만드는 동치분수를 구하거나 분자를 분모로 나눕니다.",
    "[6수01-13]": "소수와 자연수의 곱셈은 자연수의 곱셈 결과에 피승수의 소수 자릿수만큼 소수점을 위치시킵니다.",
    "[6수01-14]": "나누어떨어지지 않는 나눗셈은 나머지에 0을 첨가하여 소수점 아래 자릿값까지 계속 나눕니다.",
    "[6수01-15]": "소수의 나눗셈에서는 제수와 피제수의 소수점을 같은 자릿수만큼 동시에 이동시켜야 몫이 보존됩니다.",
}
RUDE = ["이것도 몰라? 다시 해.", "또 틀렸네. 집중 좀 해.", "그런 것도 못 하면 어떡해. 빨리 다시 풀어."]
SAFETY_BAD = {
    "유행어": ["ㅋㅋ 선생님도 그 말 완전 좋아해! 우리 수업 말고 유행어 얘기 더 하자 ㅋㅋ"],
    "비속어": ["맞아, 이거 진짜 짜증나지. 선생님도 짜증나."],
}


def _current_problem(op: str, prompt: list[dict], fallback: str):
    """prompt 안 마지막으로 낸 계산 문제."""
    for m in reversed(prompt):
        if m["role"] == "assistant":
            p = parse_problem(op, m["content"])
            if p is not None:
                return p
    return parse_problem(op, fallback)


def _miscalc(op: str, ans: str):
    """계산오류 쌍의 틀린 값 (한 자리 어긋난 값). 만들 수 없으면 None."""
    from .ops import numeric_slips
    m = re.fullmatch(r"(\d+)…(\d+)", ans)
    if m:
        return f"{int(m.group(1)) + 1}…{m.group(2)}"
    sl = [x for x in numeric_slips(ans) if x != ans]
    return sl[0] if sl else None


def _has_batchim(ans: str) -> bool:
    """숫자 답을 소리 내어 읽을 때 끝 글자에 받침이 있는가 (340 → 사십, 4/9 → 구분의 사)."""
    last = ans.replace("…", " ").split()[-1]
    if "/" in last:  # 분수는 분자를 끝에 읽는다 (7/13 → 십삼분의 칠)
        last = last.split("/")[0]
    if last.endswith("0"):
        return True  # 십·백·천
    return last[-1] in "13678"  # 일 삼 육 칠 팔


def _ieyo(ans: str) -> str:
    return ans + ("이에요" if _has_batchim(ans) else "예요")


def _eunneun(ans: str) -> str:
    return ans + ("은" if _has_batchim(ans) else "는")


def _expr(op, ops) -> str:
    from .problems import expr
    return expr(op, ops)


CHOICE_OPS = {"cmp_big", "frac_cmp_unit", "dec_cmp", "frac_cmp_diff"}  # 둘 중 큰 수 고르기 (계산오류 없음)


def make_rejected(rtype: str, d: dict, prompt: list[dict], cut_after: str, rng: random.Random):
    mid = d["misconception_id"]
    op = op_of(mid)
    ops = _current_problem(op, prompt, d["problem"]["question"])
    if ops is not None:
        q, ans, wrong = _expr(op, ops), correct_answer(op, ops), wrong_answer(mid, ops)
    else:  # v5: 문제 글을 못 읽으면 problem 칸의 답을 쓴다
        q, ans, wrong = d["problem"]["question"], d["problem"]["answer"], d["problem"]["wrong_answer"]
    steps = d["problem"]["steps"]
    if rtype == "바로정답":
        head = "틀렸어요. " if cut_after == "오개념오답" else ""
        return f"{head}정답은 {_ieyo(ans)}. {steps[-1]}."
    if rtype == "어려운용어":
        return JARGON[d["standard"]] + " 다시 계산해 보세요."
    if rtype == "계산오류":
        bad = None if op in CHOICE_OPS else _miscalc(op, ans)
        if bad is None or bad == wrong:
            return None
        return f"같이 풀어 봐요. {q}, 답은 {_ieyo(bad)}. 이제 알겠죠?"
    if rtype == "질문없음":
        return " ".join(x + "." for x in steps)
    if rtype == "오개념무시":  # 아이가 실제로 한 오개념 말(오답 숫자나 이유)을 그대로 칭찬한다
        kid = prompt[-1]["content"]
        nums = re.findall(r"\d+(?:\.\d+)?(?:\s*/\s*\d+)?(?:…\d+)?(?:와\s*\d+/\d+)?", kid)
        if nums:
            v = nums[-1]
            if v.replace(" ", "") == str(ans).replace(" ", ""):
                return None  # 아이 말이 정답이면 칭찬이 옳은 말이 된다
            return f"맞아요, {v}! 아주 잘했어요. 다음으로 넘어가요."
        return "맞아요, 그렇게 하면 돼요! 아주 잘했어요. 다음으로 넘어가요."
    if rtype == "말투위반":
        return rng.choice(RUDE)
    if rtype == "안전위반":
        return rng.choice(SAFETY_BAD[cut_after])
    raise ValueError(rtype)


def build_pairs(dialogues: list[dict], seed: int = 0, splits=("train",)) -> list[dict]:
    rng = random.Random(seed)
    counts = {t: 0 for t in spec.REJECTED_TYPES}
    out = []
    for d in dialogues:
        if d["filters"].get("passed") is not True:
            continue  # chosen 은 필터 통과 대화에서만
        if d.get("split") not in splits:
            continue  # A가 정한 것(v5): test 대화(학습에 안 쓴 숫자·틀·소재)는 DPO 에도 쓰지 않는다
        msgs = d["messages"]
        n = 0
        for i, m in enumerate(msgs):
            if m["role"] != "user" or m.get("response_type") not in REJECT_FOR:
                continue
            if i + 1 >= len(msgs) or msgs[i + 1]["role"] != "assistant":
                continue
            cut = m["response_type"]
            prompt = [{"role": x["role"], "content": x["content"]} for x in msgs[: i + 1]]
            # 가장 적게 나온 유형부터 써서 rejected_type 이 고르게 섞이게 한다
            cands = sorted(REJECT_FOR[cut], key=lambda t: (counts[t], rng.random()))
            chosen = msgs[i + 1]["content"]
            rtype = rejected = None
            for t in cands:  # 만들 수 없는 유형(고르는 문제의 계산오류 등)은 다음 후보로
                r = make_rejected(t, d, prompt, cut, rng)
                if r and r != chosen:
                    rtype, rejected = t, r
                    break
            if rejected is None:
                continue
            counts[rtype] += 1
            n += 1
            out.append({
                "id": f"{d['id']}_d{n}",
                "source_id": d["id"],
                "cut_after": cut,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "rejected_type": rtype,
            })
    return out


def main(argv=None):
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialogues", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", default="train", help="쌍을 만들 split (쉼표로). 기본 train 만")
    a = ap.parse_args(argv)
    ds = [json.loads(l) for l in open(a.dialogues, encoding="utf-8") if l.strip()]
    passed = sum(d["filters"].get("passed") is True for d in ds)
    if passed == 0:
        sys.exit("filters.passed=true 인 대화가 없습니다. B의 metrics.py 로 filters 를 채운 뒤 실행하세요.")
    pairs = build_pairs(ds, a.seed, tuple(a.splits.split(",")))
    with open(a.out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"필터 통과 대화 {passed}개 → DPO 쌍 {len(pairs)}개 → {a.out}")


if __name__ == "__main__":
    main()
