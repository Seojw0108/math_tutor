"""01 데이터 준비: 설정대로 SFT 대화·DPO 쌍을 골라 개수를 보고하고 data/prepared/ 에 저장한다.

  python scripts/01_prepare_data.py                       # 기본 설정
  python scripts/01_prepare_data.py --tokenizer Qwen/Qwen3.5-4B   # 토큰 길이까지 (모델 토크나이저 필요)

학습 스크립트는 이 파일을 읽지 않고 같은 규칙(qwenlearn/data.py)으로 다시 고른다. 이 스크립트는 '확인용'이다.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qwenlearn.chat import dpo_example, tokenize_for_sft  # noqa: E402
from qwenlearn.data import read_jsonl, resolve, select_dpo, select_sft, write_jsonl  # noqa: E402
from qwenlearn.runlog import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sft_config", default="configs/sft.yaml")
ap.add_argument("--dpo_config", default="configs/dpo.yaml")
ap.add_argument("--set_sft", nargs="*", default=[])
ap.add_argument("--set_dpo", nargs="*", default=[])
ap.add_argument("--tokenizer", default=None, help="주면 토큰 길이·잘림 개수도 잰다")
a = ap.parse_args()
sc = load_config(a.sft_config, a.set_sft)
dc = load_config(a.dpo_config, a.set_dpo)

all_d = read_jsonl(resolve(sc["data"]["dialogues"]))
print(f"대화 전체 {len(all_d)}: {dict(Counter(d['split'] for d in all_d))}")
sft = select_sft(sc["data"], sc["seed"])
print(f"SFT 대화 {len(sft)}  (규칙: {sc['data']})")
print("  학년군:", dict(sorted(Counter(d['grade_band'] for d in sft).items())))
per_std = Counter(d["standard"] for d in sft)
print(f"  성취기준 {len(per_std)}개, 성취기준당 최소 {min(per_std.values())} / 최대 {max(per_std.values())}")
teacher_turns = sum(sum(m['role'] == 'assistant' for m in d['messages']) for d in sft)
print(f"  선생님 턴 {teacher_turns}")
leak = [d["id"] for d in sft if d["split"] != "train"]
assert not leak, f"test 가 섞임: {leak[:5]}"

dpo = select_dpo(dc["data"], dc["seed"])
print(f"DPO 쌍 {len(dpo)}  (파일 {dc['data']['dpo']})")
print("  종류:", dict(Counter(p['rejected_type'] for p in dpo).most_common()))
print("  자른 곳:", dict(Counter(p['cut_after'] for p in dpo).most_common()))
ids = {d["id"]: d for d in all_d}
assert all(ids[p["source_id"]]["split"] == "train" for p in dpo), "DPO 에 test 대화가 섞임"

if a.tokenizer:
    sys.path.insert(0, str(ROOT))
    from qwenlearn.model import load_tokenizer
    tok = load_tokenizer(a.tokenizer)
    lens = [len(tokenize_for_sft(d["messages"], tok, 10**6)["input_ids"]) for d in sft]
    over = sum(x > sc["max_length"] for x in lens)
    print(f"SFT 토큰: 평균 {sum(lens) / len(lens):.0f}, 최대 {max(lens)}, max_length({sc['max_length']}) 넘음 {over}")
    dl = []
    for p in dpo:
        ex = dpo_example(p["prompt"], p["chosen"], p["rejected"])
        dl.append(len(tok(ex["prompt"] + max(ex["chosen"], ex["rejected"], key=len), add_special_tokens=False)["input_ids"]) + 1)
    print(f"DPO 토큰: 평균 {sum(dl) / len(dl):.0f}, 최대 {max(dl)}, max_length 넘음 {sum(x > dc['max_length'] for x in dl)}")

out = ROOT / "data" / "prepared"
write_jsonl(out / "sft_dialogues.jsonl", sft)
write_jsonl(out / "dpo_pairs.jsonl", dpo)
print("저장 ->", out)
