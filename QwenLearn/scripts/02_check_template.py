"""02 템플릿·마스킹 점검 (토크나이저만 있으면 됨, GPU 불필요). 학습 전에 꼭 돌린다.

  python scripts/02_check_template.py --model Qwen/Qwen3.5-4B

확인하는 것
  A. 특수 토큰: <|im_start|>, <|im_end|> 가 한 토큰인가, <think>/</think> 가 있는가
  B. 생성 머리: 공식 템플릿(add_generation_prompt=True, enable_thinking=False) 결과가
     우리 render_prompt 와 같은 꼬리 '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' 로 끝나는가
  C. 첫 장면(system + 첫 user)에서 공식 템플릿 = 우리 렌더링 (글자까지 같음)
  D. 손실 마스킹: 손실이 걸린 토큰을 풀면 정확히 '선생님 말 + <|im_end|>' 들인가
  E. 조각별 토큰화 = 통째 토큰화 (학습·추론 토큰이 같은가)
하나라도 ❌ 면 학습하지 말고 qwenlearn/chat.py 를 고친다. 결과는 runs/template_check.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qwenlearn.chat import (EMPTY_THINK, IGNORE_INDEX, IM_END, IM_START, assistant_header, clean_messages,  # noqa: E402
                            render_prompt, tokenize_for_sft)
from qwenlearn.data import read_jsonl, resolve  # noqa: E402
from qwenlearn.model import load_tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--n", type=int, default=20, help="검사할 대화 수")
a = ap.parse_args()

tok = load_tokenizer(a.model)
res = {"model": a.model, "checks": {}}


def mark(name, ok, detail=""):
    res["checks"][name] = {"ok": bool(ok), "detail": detail}
    print(("✅" if ok else "❌"), name, detail)


# A
ids = {t: tok(t, add_special_tokens=False)["input_ids"] for t in (IM_START, IM_END, "<think>", "</think>")}
mark("A 특수 토큰", all(len(v) == 1 for v in ids.values()), str(ids))

dialogues = [d for d in read_jsonl(resolve("data/dialogues.jsonl")) if d["split"] == "train"][: a.n]


def official(msgs):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       chat_template_kwargs={"enable_thinking": False})


# B, C
tail_ok, first_ok, first_diff = 0, 0, None
for d in dialogues:
    msgs = clean_messages(d["messages"])
    cut = next(i for i, m in enumerate(msgs) if m["role"] == "user" and i > 1)  # 두 번째 user 턴 (history 에 선생님 턴 있음)
    off = official(msgs[: cut + 1])
    tail_ok += off.endswith(assistant_header())
    first = msgs[:2]  # system + "[수업 시작]"
    o1, r1 = official(first), render_prompt(first)
    if o1 == r1:
        first_ok += 1
    elif first_diff is None:
        first_diff = {"official": o1[-300:], "ours": r1[-300:]}
mark("B 생성 머리(생각 끔) 일치", tail_ok == len(dialogues), f"{tail_ok}/{len(dialogues)}")
mark("C 첫 장면 공식 템플릿 = 우리 렌더링", first_ok == len(dialogues), f"{first_ok}/{len(dialogues)}"
     + (f" 첫 차이: {first_diff}" if first_diff else ""))

# D, E
d_ok = e_ok = 0
for d in dialogues:
    msgs = clean_messages(d["messages"])
    enc = tokenize_for_sft(msgs, tok, max_length=10**6)
    ids_, labels = enc["input_ids"], enc["labels"]
    spans, cur = [], []
    for t, l in zip(ids_, labels):
        if l != IGNORE_INDEX:
            cur.append(t)
        elif cur:
            spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    got = [tok.decode(s) for s in spans]
    want = [m["content"].strip() + IM_END for m in msgs if m["role"] == "assistant"]
    d_ok += got == want
    full = "".join(
        (f"{IM_START}assistant\n{EMPTY_THINK}{m['content'].strip()}{IM_END}\n" if m["role"] == "assistant"
         else f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n") for m in msgs)
    e_ok += tok(full, add_special_tokens=False)["input_ids"] == ids_
mark("D 손실 = 선생님 말 + <|im_end|>", d_ok == len(dialogues), f"{d_ok}/{len(dialogues)}")
mark("E 조각별 토큰화 = 통째 토큰화", e_ok == len(dialogues), f"{e_ok}/{len(dialogues)}")

res["all_ok"] = all(c["ok"] for c in res["checks"].values())
out = ROOT / "runs" / "template_check.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("판정:", "✅ 학습해도 됨" if res["all_ok"] else "❌ 고칠 것 있음", "->", out)
