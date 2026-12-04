"""설정 읽기(--set key=value 덮어쓰기)와 runs/{날짜시각}_{이름}/ 기록."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _cast(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def load_config(path: str, overrides: list[str]) -> dict:
    p = Path(path)
    cfg = yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, _, val = item.partition("=")
        cur = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            cur = cur.setdefault(k, {})
        cur[parts[-1]] = _cast(val)
    return cfg


def env_info() -> dict:
    info = {"python": platform.python_version(), "host": platform.node()}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:  # noqa: BLE001
        pass
    for lib in ("transformers", "peft", "trl", "datasets", "accelerate"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:  # noqa: BLE001
            info[lib] = None
    return info


class RunLogger:
    def __init__(self, name: str, config: dict):
        self.dir = ROOT / "runs" / f"{datetime.now():%Y%m%d_%H%M}_{name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.t0 = time.time()
        self.log(event="start", **env_info())

    def log(self, **kw):
        kw.setdefault("time", round(time.time() - self.t0, 1))
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")

    def finish(self, **kw) -> dict:
        try:
            import torch
            if torch.cuda.is_available():
                kw["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        except Exception:  # noqa: BLE001
            pass
        kw["elapsed_sec"] = round(time.time() - self.t0, 1)
        kw["env"] = env_info()
        (self.dir / "summary.json").write_text(json.dumps(kw, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return kw


def warmup_kwargs(args_cls, ratio: float) -> dict:
    """transformers 버전에 따라 warmup_ratio 가 없어질 수 있어 확인 뒤 넘긴다."""
    import inspect
    params = inspect.signature(args_cls.__init__).parameters
    if "warmup_ratio" in params:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}  # 최신판은 0~1 실수를 비율로 받음
