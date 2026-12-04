"""04 DPO. SFT 어댑터를 병합한 모델(= SFT 모델)에서 시작해 새 LoRA 를 학습한다.

  python scripts/04_train_dpo.py --set sft_adapter=runs/<날짜시각>_sft/adapter --max_steps 5   # 첫 점검
  python scripts/04_train_dpo.py --set sft_adapter=runs/<날짜시각>_sft/adapter                 # 본 학습 (v6)
  python scripts/04_train_dpo.py --set sft_adapter=... name=dpo_v5 data.dpo=data/dpo_v5.jsonl  # v5 비교
  python scripts/04_train_dpo.py --set sft_adapter=... engine=simple                           # TRL 이 안 될 때

기준(reference) 모델 = 새 LoRA 를 끈 모델 = SFT 모델.
추론은 qwenlearn.model.load_teacher(sft_adapter=..., dpo_adapter=...) 가 같은 순서로 붙인다.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from qwenlearn.chat import dpo_example  # noqa: E402
from qwenlearn.data import resolve, select_dpo  # noqa: E402
from qwenlearn.model import count_trainable, load_model, load_tokenizer, lora_config, summarize_targets  # noqa: E402
from qwenlearn.runlog import RunLogger, load_config, warmup_kwargs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/dpo.yaml")
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--max_steps", type=int, default=-1)
a = ap.parse_args()
cfg = load_config(a.config, a.set)
T, L = cfg["train"], cfg["lora"]
if not cfg.get("sft_adapter"):
    sys.exit("--set sft_adapter=runs/<날짜시각>_sft/adapter 를 꼭 넣어라")
sft_adapter = str(resolve(cfg["sft_adapter"]))
random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

# SFT 때 쓴 모델 클래스를 따라간다
model_class = cfg.get("model_class", "auto")
sft_summary = Path(sft_adapter).parent / "summary.json"
if model_class == "auto" and sft_summary.exists():
    model_class = json.loads(sft_summary.read_text(encoding="utf-8")).get("model_class", "auto")

tok = load_tokenizer(cfg["model_path"])

# ---------------- 데이터 ----------------
pairs = select_dpo(cfg["data"], cfg["seed"])
rows, dropped = [], 0
for p in pairs:
    ex = dpo_example(p["prompt"], p["chosen"], p["rejected"])
    n = len(tok(ex["prompt"] + max(ex["chosen"], ex["rejected"], key=len), add_special_tokens=False)["input_ids"]) + 1
    if n > cfg["max_length"]:  # 답이 잘리면 안 되므로 미리 뺀다
        dropped += 1
        continue
    rows.append({**ex, "rejected_type": p.get("rejected_type", "")})
n_val = max(1, int(len(rows) * cfg["val_ratio"])) if len(rows) >= 50 else 0
val_rows, train_rows = rows[:n_val], rows[n_val:]
types = Counter(r["rejected_type"] for r in rows)

# ---------------- 모델: base + SFT 병합 -> 새 LoRA ----------------
use_cuda = torch.cuda.is_available()
bf16 = bool(T.get("bf16")) and use_cuda and torch.cuda.is_bf16_supported()
model, model_class = load_model(cfg["model_path"], model_class, bf16=bf16)
from peft import PeftModel, get_peft_model  # noqa: E402

model = PeftModel.from_pretrained(model, sft_adapter).merge_and_unload()
model.config.use_cache = False
lcfg = lora_config(model, L)

log = RunLogger(cfg["name"], config=cfg)
log.log(event="data", n_train=len(train_rows), n_val=n_val, dropped_too_long=dropped, rejected_types=dict(types),
        model_class=model_class, engine=cfg["engine"], lora_targets=summarize_targets(sorted(lcfg.target_modules)))
print(f"[모델] {model_class}  [엔진] {cfg['engine']}  [쌍] train {len(train_rows)} / val {n_val} / 너무 김 {dropped}")
print("[종류]", dict(types))

t0 = time.time()
if cfg["engine"] == "trl":
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer

    class LogCB(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **k):
            if logs:
                log.log(step=state.global_step, **{kk: v for kk, v in logs.items() if isinstance(v, (int, float))})

    args = DPOConfig(
        output_dir=str(log.dir / "ckpt"), beta=T["beta"], max_length=cfg["max_length"],
        num_train_epochs=T["epochs"], max_steps=a.max_steps,
        learning_rate=T["learning_rate"], lr_scheduler_type=T["lr_scheduler"], **warmup_kwargs(DPOConfig, T["warmup_ratio"]),
        per_device_train_batch_size=T["per_device_batch_size"], per_device_eval_batch_size=T["per_device_batch_size"],
        gradient_accumulation_steps=T["grad_accum"], optim=T["optimizer"] if use_cuda else "adamw_torch",
        bf16=bf16, gradient_checkpointing=T["gradient_checkpointing"] and use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if a.max_steps > 0 else T["logging_steps"], save_steps=T["save_steps"], save_total_limit=2,
        eval_strategy="steps" if n_val and a.max_steps < 0 else "no", eval_steps=T["eval_steps"],
        report_to="none", seed=cfg["seed"],
    )
    strip = lambda rs: [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rs]  # noqa: E731
    trainer = DPOTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(strip(train_rows)),
        eval_dataset=Dataset.from_list(strip(val_rows)) if n_val else None,
        processing_class=tok, peft_config=lcfg, callbacks=[LogCB()],
    )
    params = count_trainable(trainer.model)
    result = trainer.train()
    peft_model = trainer.model
    train_loss = round(result.training_loss, 4)
    last = {}
    for h in trainer.state.log_history:
        last.update({k: v for k, v in h.items() if k.startswith(("rewards/", "eval_rewards/", "logps/"))})
elif cfg["engine"] == "simple":
    from qwenlearn.simple_dpo import train as simple_train
    peft_model = get_peft_model(model, lcfg)
    params = count_trainable(peft_model)
    last, _ = simple_train(peft_model, tok, train_rows, val_rows, cfg, log, max_steps=a.max_steps)
    train_loss = round(last.get("loss", float("nan")), 4)
else:
    sys.exit(f"engine 은 trl 또는 simple: {cfg['engine']}")
train_sec = time.time() - t0

peft_model.save_pretrained(log.dir / "adapter")
tok.save_pretrained(log.dir / "adapter")
summary = log.finish(
    stage="dpo", model_path=cfg["model_path"], model_class=model_class, engine=cfg["engine"],
    beta=T["beta"], learning_rate=T["learning_rate"], batch=T["per_device_batch_size"] * T["grad_accum"],
    epochs=T["epochs"], max_steps=a.max_steps, lora_r=L["r"], lora_alpha=L["alpha"], **params,
    optimizer=(T["optimizer"] if (cfg["engine"] == "trl" and use_cuda) else "adamw_torch"),
    train_sec=round(train_sec, 1), train_loss=train_loss, final_reward_stats=last, sft_adapter=sft_adapter,
    n_pairs=len(train_rows), data=cfg["data"], why=cfg.get("why"),
)
print("요약:", {k: summary[k] for k in ("train_loss", "train_sec", "n_pairs")}, last)
acc = last.get("rewards/accuracies")
if last.get("rewards/margins", 1) <= 0.05:
    print("⚠ rewards/margins 가 거의 0: lr 을 5e-5 로 올려 다시 시도 권장 (configs/dpo.yaml why)")
if acc is not None and acc >= 0.99 and a.max_steps < 0:
    print("⚠ rewards/accuracies 가 1.0 근처: 쌍이 너무 쉬울 수 있다 (v5 때와 같은 증상)")
print("adapter ->", log.dir / "adapter")
