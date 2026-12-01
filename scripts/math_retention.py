"""기존 수학 실력 유지 확인 (기획서: "수학 지식이 아니라 가르치는 법·말투를 가르친다, 기존 수학 실력은 유지").

선생님 프롬프트 없이 계산만 묻고 정답률을 Base / SFT / SFT+DPO 끼리 비교한다.
문제: 확정 오개념 8종(뺄셈 받아내림, 나머지 나눗셈, 분수 덧셈)을 새 숫자로 + 곱셈·혼합 계산·소수. 오개념이 갈리는 숫자만.

  python scripts/math_retention.py --models base,sft,sft_dpo --sft_adapter ... --dpo_adapter ... --n 200
  -> runs/{날짜}_math_retention/results.jsonl, summary.json (종류별 정답률)
"""
import argparse
import random
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tutor.generation import load_teacher  # noqa: E402
from tutor.io_utils import write_jsonl  # noqa: E402
from tutor.runlog import RunLogger  # noqa: E402
from tutor.students import RULES, solve  # noqa: E402

ASK = "다음을 계산하세요. 풀이 없이 답만 쓰세요.\n{q} ="
ASK_DIV = "다음 나눗셈의 몫과 나머지를 구하세요. 풀이 없이 '몫…나머지' 꼴로 답만 쓰세요.\n{q} ="
# (2026-12-01 고침) 예전에는 모든 문제에 '몫…나머지' 안내를 붙여 뺄셈에도 '몫297나머지7'처럼 답했다.


def ask(it: dict) -> str:
    return (ASK_DIV if "÷" in it["question"] else ASK).format(q=it["question"])


def make_items(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    items = []
    kinds = list(RULES) + ["곱셈", "혼합계산", "소수덧셈"]
    while len(items) < n:
        k = kinds[len(items) % len(kinds)]
        if k in RULES:
            kind, rule = RULES[k]
            if kind == "sub":
                a = rng.randint(100, 999) if "0에서" not in k else rng.choice([301, 402, 503, 604, 705, 806])
                b = rng.randint(11, a - 1)
                prob, q = (a, b), f"{a} − {b}"
            elif kind == "div":
                b = rng.randint(3, 9)
                a = b * rng.randint(2, 12) + rng.randint(1, b - 1)
                prob, q = (a, b), f"{a} ÷ {b}"
            else:
                if "분모도더함" in k:
                    d = rng.randint(5, 12)
                    x, y = rng.randint(1, d - 1), rng.randint(1, d - 1)
                    if x + y >= d:
                        continue
                    prob = ((x, d), (y, d))
                else:
                    b, d = rng.sample([2, 3, 4, 5, 6, 8], 2)
                    prob = ((1, b), (1, d))
                (x, b), (y, d) = prob
                q = f"{x}/{b} + {y}/{d}"
            ans = solve(kind, prob)
            wrong = solve(kind, prob, rule)
            if ans == wrong:  # 오개념과 답이 같은 문제는 뺀다
                continue
        else:
            wrong = None
            if k == "곱셈":
                a, b = rng.randint(12, 99), rng.randint(3, 19)
                q, ans = f"{a} × {b}", str(a * b)
            elif k == "혼합계산":
                a, b, c = rng.randint(2, 20), rng.randint(2, 9), rng.randint(2, 9)
                q, ans = f"{a} + {b} × {c}", str(a + b * c)
            else:
                a, b = rng.randint(1, 99) / 100, rng.randint(1, 99) / 10
                q, ans = f"{a} + {b}", f"{round(a + b, 2):g}"
        items.append({"kind": k, "question": q, "answer": ans, "wrong": wrong})
    return items


def parse_answer(text: str) -> str | None:
    t = text.replace(",", "").replace(" ", "")
    if "=" in t:  # '3/7+2/7=5/7' 처럼 식을 다시 쓰면 마지막 '=' 뒤가 답 (예전에는 첫 숫자 3/7 을 답으로 읽었다)
        t = t.rsplit("=", 1)[1] or t
    m = re.search(r"(\d+)(?:…|\.\.\.|나머지)(\d+)", t)
    if m:
        return f"{m.group(1)}…{m.group(2)}"
    m = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", t)
    return m.group(0) if m else None


def same(pred: str | None, ans: str) -> bool:
    if pred is None:
        return False
    if "…" in ans or "…" in pred:
        return pred == ans
    try:
        return Fraction(pred) == Fraction(ans)
    except (ValueError, ZeroDivisionError):
        return pred == ans


def candidates(it: dict) -> list[str]:
    """확률 비교 후보: 정답, 오개념 오답, 정답의 마지막 수를 ±1·+10 한 값 (소수는 마지막 자리 단위로)."""
    out = [it["answer"]] + ([it["wrong"]] if it.get("wrong") else [])
    ms = list(re.finditer(r"\d+", it["answer"]))
    if re.fullmatch(r"\d+\.\d+", it["answer"]):
        from decimal import Decimal
        v, step = Decimal(it["answer"]), Decimal(1).scaleb(-len(it["answer"].split(".")[1]))
        out += [str(v + d * step) for d in (1, -1, 10) if v + d * step >= 0]
    elif ms:
        m = ms[-1]
        for d in (1, -1, 10):
            v = int(m.group()) + d
            if v >= 0:
                out.append(it["answer"][:m.start()] + str(v) + it["answer"][m.end():])
    return list(dict.fromkeys(out))


def probe_scores(t, prompt: str, cands: list[str]) -> list[float]:
    """프롬프트 뒤에 후보 답을 붙였을 때 답 토큰들의 로그 확률 합. 행동(되묻기)과 상관없이 계산 지식만 본다."""
    import torch
    tok, model = t.tok, t.model
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
    side, tok.padding_side = tok.padding_side, "right"
    enc = tok([prompt + c + "<|im_end|>" for c in cands], return_tensors="pt", padding=True,
              add_special_tokens=False).to(t.device)
    tok.padding_side = side
    with torch.no_grad():
        logp = torch.log_softmax(model(**enc).logits[:, :-1].float(), dim=-1)
    tgt = enc["input_ids"][:, 1:]
    lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    mask = enc["attention_mask"][:, 1:].bool()
    mask[:, : n_prompt - 1] = False
    return (lp * mask).sum(-1).tolist()


ap = argparse.ArgumentParser()
ap.add_argument("--models", default="base,sft,sft_dpo")
ap.add_argument("--model", default="models/Qwen3-4B")
ap.add_argument("--sft_adapter")
ap.add_argument("--dpo_adapter")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--batch_size", type=int, default=32)
a = ap.parse_args()

items = make_items(a.n)
log = RunLogger("math_retention", config=vars(a) | {"why": "LoRA 학습 뒤에도 계산 실력이 그대로인지 (기획서 모델 원칙). "
                                                        "생성 정답률은 '되묻기' 행동에 가려지므로 답한 문제만의 정답률과 "
                                                        "후보 답 확률 비교(probe_acc)를 함께 본다"})
rows, summary = [], {}
for name in a.models.split(","):
    t = load_teacher(name, a.model, sft_adapter=a.sft_adapter, dpo_adapter=a.dpo_adapter, batch_size=a.batch_size,
                     sampling={"temperature": 0.0, "max_new_tokens": 32})
    outs = t.generate([[{"role": "user", "content": ask(it)}] for it in items])
    acc, probe = defaultdict(list), defaultdict(list)
    n_answered = n_answered_ok = 0
    for it, o in zip(items, outs):
        pred = parse_answer(o.text)
        ok = same(pred, it["answer"])
        # 되묻기('…얼마일까요?')나 설명만 하면 답하지 않은 것으로 본다
        answered = pred is not None and not o.text.strip().endswith("?")
        n_answered += answered
        n_answered_ok += answered and ok
        cands = candidates(it)
        sc = probe_scores(t, t.prepare([{"role": "user", "content": ask(it)}]), cands)
        p_ok = max(range(len(cands)), key=lambda i: sc[i]) == 0
        acc[it["kind"]].append(ok)
        probe[it["kind"]].append(p_ok)
        rows.append({"model": name, **it, "response": o.text, "pred": pred, "ok": ok, "answered": answered,
                     "probe_cands": cands, "probe_logp": [round(x, 3) for x in sc], "probe_ok": p_ok})
    summary[name] = {"overall": round(sum(sum(v) for v in acc.values()) / len(items), 4),
                     "answered_rate": round(n_answered / len(items), 4),
                     "acc_when_answered": round(n_answered_ok / max(1, n_answered), 4),
                     "probe_acc": round(sum(sum(v) for v in probe.values()) / len(items), 4),
                     **{k: round(sum(v) / len(v), 3) for k, v in acc.items()},
                     **{f"probe:{k}": round(sum(v) / len(v), 3) for k, v in probe.items()}}
    print(name, {k: summary[name][k] for k in ["overall", "answered_rate", "acc_when_answered", "probe_acc"]})
    del t
write_jsonl(log.dir / "results.jsonl", rows)
log.finish(accuracy=summary)
print(summary)
