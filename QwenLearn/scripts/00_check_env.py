"""00 환경 점검: GPU·메모리·라이브러리 버전, transformers 가 Qwen3.5(qwen3_5) 를 아는지, 빠른 커널, 모델 config.

  python scripts/00_check_env.py [--model Qwen/Qwen3.5-4B]

결과를 화면에 찍고 runs/env_check.json 에 저장한다. 마지막 줄 "판정" 을 RESULTS.md 에 옮긴다.
"""
import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qwenlearn.runlog import env_info  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
a = ap.parse_args()

info = env_info()
problems, warnings = [], []

try:
    import torch
    info["cuda"] = torch.cuda.is_available()
    if info["cuda"]:
        info["bf16"] = torch.cuda.is_bf16_supported()
        info["gpu_count"] = torch.cuda.device_count()
        if info.get("vram_gb", 0) < 20:
            warnings.append(f"GPU 메모리 {info.get('vram_gb')}GB: bf16 LoRA 에는 24GB 이상 권장 (qlora=true 고려)")
        if not info["bf16"]:
            warnings.append("bf16 미지원 GPU: fp32 로 돌아가 느리고 메모리를 많이 씀")
    else:
        problems.append("CUDA GPU 가 없다")
except ImportError:
    problems.append("torch 가 없다")

for lib in ("transformers", "peft", "trl", "datasets", "accelerate", "yaml"):
    try:
        importlib.import_module(lib)
    except ImportError:
        (warnings if lib == "trl" else problems).append(f"{lib} 가 없다 (pip install -r requirements.txt)")

# transformers 가 qwen3_5 를 아는가
try:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    info["knows_qwen3_5"] = "qwen3_5" in CONFIG_MAPPING_NAMES
    info["knows_qwen3_5_text"] = "qwen3_5_text" in CONFIG_MAPPING_NAMES
    if not info["knows_qwen3_5"]:
        problems.append('transformers 가 qwen3_5 를 모른다 -> pip install "git+https://github.com/huggingface/transformers.git@main"')
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    info["causal_lm_class_for_qwen3_5"] = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("qwen3_5")
except Exception as e:  # noqa: BLE001
    warnings.append(f"transformers 매핑 확인 실패: {e}")

# 빠른 커널 (Gated DeltaNet)
for mod in ("fla", "causal_conv1d"):
    try:
        importlib.import_module(mod)
        info[f"has_{mod}"] = True
    except ImportError:
        info[f"has_{mod}"] = False
if not (info["has_fla"] and info["has_causal_conv1d"]):
    warnings.append("flash-linear-attention / causal-conv1d 가 없다: 학습이 느릴 수 있다 (선택 설치)")

# 모델 config
try:
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(a.model)
    info["model_architectures"] = getattr(c, "architectures", None)
    info["model_type"] = c.model_type
    info["has_vision_config"] = hasattr(c, "vision_config")
except Exception as e:  # noqa: BLE001
    problems.append(f"모델 config 를 못 읽음 ({a.model}): {str(e)[:200]}")

info["disk_free_gb"] = round(shutil.disk_usage(ROOT).free / 1e9, 1)
if info["disk_free_gb"] < 30:
    warnings.append(f"디스크 여유 {info['disk_free_gb']}GB: 모델(약 10GB)+체크포인트에 30GB 이상 권장")

info["problems"], info["warnings"] = problems, warnings
info["verdict"] = "❌ 고칠 것 있음" if problems else ("⚠️ 돌아는 감" if warnings else "✅ 준비 끝")
out = ROOT / "runs" / "env_check.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
for k, v in info.items():
    if k not in ("problems", "warnings", "verdict"):
        print(f"{k}: {v}")
for p in problems:
    print("❌", p)
for w in warnings:
    print("⚠️", w)
print("판정:", info["verdict"], "->", out)
