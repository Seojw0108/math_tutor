"""대화 렌더링 + 선생님 말에만 손실 마스킹. (B 레포 tutor/chat.py 방식을 그대로 따름)

왜 공식 chat template 을 그대로 안 쓰나
  * Qwen 공식 템플릿은 enable_thinking=False 일 때 '마지막' assistant 자리에만 빈 think 블록을 붙이고,
    앞의 assistant 턴들에서는 think 블록을 지운다. 대화 1건(선생님 턴 8~12개)을 한 시퀀스로 학습하면
    턴마다 모양이 달라져 추론 때와 어긋난다.
  -> 모든 assistant 턴을 `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{말}<|im_end|>\\n` 로 통일한다.
     생성 머리 `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` 은 공식 템플릿
     (add_generation_prompt=True, enable_thinking=False) 과 같아야 한다 -> scripts/02_check_template.py 가 검사.
  * SFT·DPO·샘플 생성 모두 이 파일의 함수로 프롬프트를 만든다.

손실: assistant 의 `{말}<|im_end|>` 토큰만 정답, 나머지(system, user, 'assistant\\n<think>…</think>\\n\\n' 머리, 줄바꿈)는 -100.
"""
from __future__ import annotations

from typing import Iterable

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
IGNORE_INDEX = -100

SYSTEM_TEMPLATE = "너는 초등학교 선생님이야. 학년군: {grade_band}. 성취기준: {standard_name}. 쉬운 말로, 한 번에 하나씩 질문하며 가르쳐."


def clean_messages(messages: Iterable[dict]) -> list[dict]:
    """모델 입력에는 role·content 만 (stage/move/response_type 같은 표시는 뺀다)."""
    out = []
    for m in messages:
        role = m["role"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"unknown role: {role}")
        out.append({"role": role, "content": m["content"]})
    return out


def strip_think(text: str) -> str:
    """생성 결과에서 <think>...</think> 를 떼고 답만 남긴다."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()


def _block(role: str, content: str) -> str:
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def assistant_header() -> str:
    return f"{IM_START}assistant\n{EMPTY_THINK}"


def render_prompt(messages: list[dict]) -> str:
    """history(마지막이 user = 아이) -> 다음 선생님 말을 생성할 프롬프트 문자열."""
    parts = []
    for m in clean_messages(messages):
        if m["role"] == "assistant":
            parts.append(f"{IM_START}assistant\n{EMPTY_THINK}{strip_think(m['content'])}{IM_END}\n")
        else:
            parts.append(_block(m["role"], m["content"]))
    return "".join(parts) + assistant_header()


def tokenize_for_sft(messages: list[dict], tokenizer, max_length: int = 3072) -> dict:
    """대화 1건 -> input_ids, labels, attention_mask. 선생님 말 + <|im_end|> 만 손실."""
    input_ids: list[int] = []
    labels: list[int] = []

    def add(text: str, train: bool):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids.extend(ids)
        labels.extend(ids if train else [IGNORE_INDEX] * len(ids))

    for m in clean_messages(messages):
        if m["role"] == "assistant":
            add(assistant_header(), train=False)
            add(f"{m['content'].strip()}{IM_END}", train=True)
            add("\n", train=False)
        else:
            add(_block(m["role"], m["content"]), train=False)

    input_ids, labels = input_ids[:max_length], labels[:max_length]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def dpo_example(prompt_messages: list[dict], chosen: str, rejected: str) -> dict:
    """dpo 한 줄 -> 문자열 형식 {prompt, chosen, rejected}. chosen/rejected 는 말만 (끝 토큰은 학습 코드가 붙임)."""
    if not prompt_messages or prompt_messages[-1]["role"] != "user":
        raise ValueError("DPO prompt 는 아이(user) 턴으로 끝나야 한다")
    return {"prompt": render_prompt(prompt_messages), "chosen": chosen.strip(), "rejected": rejected.strip()}


def transcript(messages: list[dict]) -> str:
    names = {"user": "아이", "assistant": "선생님", "system": "설정"}
    return "\n".join(f"{names[m['role']]}: {m['content']}" for m in messages if m["role"] != "system")
