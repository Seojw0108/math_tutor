"""05 샘플 비교: test 대화에서 '아이가 처음 오개념 오답을 말한 직후' 장면 n개에
Base / SFT / SFT+DPO 가 한 다음 선생님 말을 나란히 저장한다 (데이터 속 원래 선생님 말도 함께).

  python scripts/05_sample.py --sft runs/<..>_sft/adapter --dpo runs/<..>_dpo/adapter --n 40

결과: runs/{날짜시각}_sample/samples.jsonl, samples.md (사람이 읽는 표)
점수를 매기지는 않는다. 눈으로 보는 것:
  - 정답을 바로 말하지 않는가, 질문으로 끝나는가, 쉬운 말인가
  - 수학이 맞는가 (틀린 답에 "맞아요" 하지 않는가, 숫자·자리 이름이 맞는가)  <- v6 DPO 가 노린 것
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from qwenlearn.chat import IM_END, render_prompt, strip_think  # noqa: E402
from qwenlearn.data import test_scenes, write_jsonl  # noqa: E402
from qwenlearn.model import load_teacher, load_tokenizer  # noqa: E402
from qwenlearn.runlog import RunLogger, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/sft.yaml")
ap.add_argument("--sft", default=None, help="SFT adapter 폴더")
ap.add_argument("--dpo", default=None, help="DPO adapter 폴더 (--sft 도 필요)")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--models", default="base,sft,sft_dpo")
ap.add_argument("--max_new_tokens", type=int, default=160)
a = ap.parse_args()
cfg = load_config(a.config, [])
scenes = test_scenes(cfg["data"], a.n)
tok = load_tokenizer(cfg["model_path"])
eos = tok.convert_tokens_to_ids(IM_END)
log = RunLogger("sample", config={"args": vars(a), "model_path": cfg["model_path"]})

want = [m for m in a.models.split(",") if m]
plan = {"base": (None, None), "sft": (a.sft, None), "sft_dpo": (a.sft, a.dpo)}
for name in want:
    sft, dpo = plan[name]
    if (name != "base" and not sft) or (name == "sft_dpo" and not dpo):
        print(f"건너뜀: {name} (어댑터 경로 없음)")
        continue
    model, cls = load_teacher(cfg["model_path"], cfg.get("model_class", "auto"), sft_adapter=sft, dpo_adapter=dpo)
    for s in scenes:
        enc = tok(render_prompt(s["prompt"]), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos)
        s[name] = strip_think(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    print(f"{name} 끝 ({cls})")
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

write_jsonl(log.dir / "samples.jsonl", scenes)
lines = ["# 샘플 비교", "", f"test 장면 {len(scenes)}개. 아이가 처음 오개념 오답을 말한 직후의 다음 선생님 말.", ""]
for s in scenes:
    lines += [f"## {s['id']} ({s['grade_band']}, {s['standard_name']})",
              f"- 문제: {s['problem']} (정답 {s['answer']})", f"- 아이: {s['child']}",
              f"- **원래(데이터)**: {s['reference']}"]
    lines += [f"- **{m}**: {s[m]}" for m in want if m in s]
    lines.append("")
(log.dir / "samples.md").write_text("\n".join(lines), encoding="utf-8")
log.finish(stage="sample", n=len(scenes), models=[m for m in want if scenes and m in scenes[0]])
print("->", log.dir / "samples.md")
