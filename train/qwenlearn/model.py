"""모델 불러오기, LoRA 대상 고르기, 어댑터 붙이기.

Qwen/Qwen3.5-4B 는 비전 인코더가 붙은 모델이다(config: Qwen3_5ForConditionalGeneration, model_type qwen3_5).
우리는 글만 쓰므로
  1) AutoModelForCausalLM (텍스트 부분만) 으로 먼저 불러 보고,
  2) 안 되면 AutoModelForImageTextToText -> AutoModelForMultimodalLM 순서로 부른다.
어느 클래스로 불렀는지는 run summary 에 남기고, DPO·샘플 생성도 같은 클래스로 부른다(config model_class).
LoRA 는 언어 모델의 선형층에만 붙인다(비전·lm_head·MTP·임베딩 제외). 고른 이름은 로그에 남는다.
"""
from __future__ import annotations

import re

import torch

LOAD_ORDER = ["AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"]
# 이름에 이 말이 들어간 층은 LoRA 를 붙이지 않는다
SKIP_PATTERNS = ("visual", "vision", "lm_head", "mtp", "embed", "merger", "patch")


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        # Qwen 계열은 <|endoftext|> 가 있다. 없으면 eos 로.
        tok.pad_token = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
    return tok


def load_model(model_path: str, model_class: str = "auto", bf16: bool = True, qlora: bool = False):
    """(model, 쓴 클래스 이름) 을 돌려준다."""
    import transformers

    use_cuda = torch.cuda.is_available()
    kw = {"dtype": torch.bfloat16 if (bf16 and use_cuda) else torch.float32}
    if use_cuda:
        kw["device_map"] = {"": 0}
    if qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    order = LOAD_ORDER if model_class == "auto" else [model_class]
    errors = []
    for name in order:
        cls = getattr(transformers, name, None)
        if cls is None:
            errors.append(f"{name}: transformers 에 없음")
            continue
        try:
            model = cls.from_pretrained(model_path, **kw)
            return model, name
        except Exception as e:  # noqa: BLE001  다음 클래스로
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
    raise RuntimeError("모델을 불러오지 못했다:\n  " + "\n  ".join(errors))


def lora_targets(model) -> list[str]:
    """언어 모델의 선형층 전체 이름. (peft target_modules 로 그대로 넘긴다)"""
    names = []
    for name, mod in model.named_modules():
        if not name or any(p in name.lower() for p in SKIP_PATTERNS):
            continue
        cls = type(mod).__name__
        is_linear = isinstance(mod, torch.nn.Linear) or cls in ("Linear4bit", "Linear8bitLt")
        if is_linear and not list(mod.children()):
            names.append(name)
    if not names:
        raise RuntimeError("LoRA 를 붙일 선형층을 못 찾았다. SKIP_PATTERNS 를 확인하라.")
    return names


def summarize_targets(names: list[str]) -> dict:
    """로그용: 층 번호를 뺀 끝 이름별 개수."""
    out: dict[str, int] = {}
    for n in names:
        key = re.sub(r"\.\d+\.", ".N.", n)
        key = key.split(".")[-2] + "." + key.split(".")[-1] if key.count(".") >= 1 else key
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def lora_config(model, L: dict):
    from peft import LoraConfig
    targets = L.get("target_modules", "language_linear")
    if targets == "language_linear":
        targets = lora_targets(model)
    return LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"],
                      target_modules=targets, task_type="CAUSAL_LM")


def count_trainable(model) -> dict:
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return {"trainable_params": tr, "total_params": tot, "trainable_pct": round(100 * tr / max(tot, 1), 4)}


def load_teacher(model_path: str, model_class: str = "auto", sft_adapter: str | None = None,
                 dpo_adapter: str | None = None, bf16: bool = True):
    """Base / SFT / SFT+DPO 선생님 모델. DPO 는 'SFT 병합 뒤 새 LoRA' 로 학습했으므로 같은 순서로 붙인다."""
    model, cls = load_model(model_path, model_class, bf16=bf16)
    if sft_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()
    if dpo_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, dpo_adapter).merge_and_unload()
    model.eval()
    return model, cls
