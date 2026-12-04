"""데이터 읽기·고르기. 고르는 규칙은 configs/*.yaml 의 data 절로 바꾼다."""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_exclude(path) -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.add(line.split("\t")[0])
    return out


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def sft_ok(d: dict, dc: dict, exclude: set[str]) -> bool:
    """SFT 에 쓸 대화인가. dc = config['data'].

    mode
      filtered : split=train & filters.passed (& judge>=judge_min)   <- 📄 파이프라인 PDF ⑥ 본 학습
      raw      : split=train 전체                                     <- 📄 ⑧ Raw vs Filtered 실험
    """
    mode = dc.get("mode", "filtered")
    if mode not in ("filtered", "raw"):
        raise ValueError(f"data.mode 는 filtered 또는 raw: {mode}")
    if d.get("split") != "train":
        return False
    if d["id"] in exclude:
        return False
    if mode == "raw":  # Raw 실험: train 전체
        return True
    f = d.get("filters") or {}
    if not f.get("passed"):
        return False
    jm = dc.get("judge_min")
    if jm is not None:
        j = f.get("judge")
        if j is None or j < jm:
            return False
    return True


def select_sft(dc: dict, seed: int = 42) -> list[dict]:
    dialogues = read_jsonl(resolve(dc["dialogues"]))
    exclude = read_exclude(resolve(dc["exclude_ids"])) if dc.get("exclude_ids") else set()
    rows = sorted((d for d in dialogues if sft_ok(d, dc, exclude)), key=lambda d: d["id"])
    random.Random(seed).shuffle(rows)
    frac = float(dc.get("fraction", 1.0))  # 같은 seed 면 25% ⊂ 50% ⊂ 100%
    k = max(1, int(round(len(rows) * frac))) if rows else 0
    return rows[:k]


def select_dpo(dc: dict, seed: int = 42) -> list[dict]:
    """DPO 쌍 고르기. same_as_sft=true 면 SFT 에 쓰는 대화에서 나온 쌍만 (chosen 품질을 SFT 와 맞춤)."""
    pairs = read_jsonl(resolve(dc["dpo"]))
    if dc.get("same_as_sft", True):
        ok = {d["id"] for d in select_sft({**dc, "fraction": 1.0}, seed)}
        pairs = [p for p in pairs if p["source_id"] in ok]
    else:
        dialogues = {d["id"]: d for d in read_jsonl(resolve(dc["dialogues"]))}
        pairs = [p for p in pairs if dialogues.get(p["source_id"], {}).get("split") == "train"]
    pairs = sorted(pairs, key=lambda p: p["id"])
    random.Random(seed).shuffle(pairs)
    return pairs


def test_scenes(dc: dict, n: int, seed: int = 0) -> list[dict]:
    """test 대화에서 '아이가 오개념 오답을 처음 말한 직후' 장면 n개. 05_sample.py 용."""
    dialogues = [d for d in read_jsonl(resolve(dc["dialogues"])) if d.get("split") == "test"]
    dialogues.sort(key=lambda d: d["id"])
    random.Random(seed).shuffle(dialogues)
    out = []
    for d in dialogues:
        msgs = d["messages"]
        cut = next((i for i, m in enumerate(msgs) if m.get("response_type") == "오개념오답"), None)
        if cut is None or cut + 1 >= len(msgs):
            continue
        out.append({"id": d["id"], "grade_band": d["grade_band"], "standard_name": d["standard_name"],
                    "problem": d["problem"]["question"], "answer": d["problem"]["answer"],
                    "prompt": msgs[:cut + 1], "child": msgs[cut]["content"], "reference": msgs[cut + 1]["content"]})
        if len(out) >= n:
            break
    return out
