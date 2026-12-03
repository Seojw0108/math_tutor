"""03 SFT (LoRA). 선생님 말에만 손실 (qwenlearn/chat.py tokenize_for_sft).

  python scripts/03_train_sft.py --max_steps 5            # 첫 점검: 손실 숫자가 나오고 줄어드는지
  python scripts/03_train_sft.py                          # 본 학습
  python scripts/03_train_sft.py --set name=sft_raw data.mode=raw        # Raw 실험
  python scripts/03_train_sft.py --set name=sft_frac25 data.fraction=0.25

결과: runs/{날짜시각}_{name}/ 에 config.yaml, log.jsonl, summary.json, adapter/, samples.jsonl
"""
import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402

from qwenlearn.chat import IGNORE_INDEX, IM_END, render_prompt, strip_think, tokenize_for_sft  # noqa: E402
from qwenlearn.data import select_sft, write_jsonl  # noqa: E402
from qwenlearn.model import count_trainable, load_model, load_tokenizer, lora_config, summarize_targets  # noqa: E402
from qwenlearn.runlog import RunLogger, load_config, warmup_kwargs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/sft.yaml")
ap.add_argument("--set", nargs="*", default=[], help="key=value 덮어쓰기 (예: lora.r=8 train.epochs=1)")
ap.add_argument("--max_steps", type=int, default=-1, help="점검용")
a = ap.parse_args()
cfg = load_config(a.config, a.set)
T, L = cfg["train"], cfg["lora"]
random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

# ---------------- 데이터 ----------------
rows = select_sft(cfg["data"], cfg["seed"])
if not rows:
    sys.exit("학습할 대화가 없다 (configs/sft.yaml data 절 확인)")
n_val = max(1, int(len(rows) * cfg["val_ratio"])) if len(rows) >= 20 else 0
val_rows, train_rows = rows[:n_val], rows[n_val:]

tok = load_tokenizer(cfg["model_path"])
train_ds = [tokenize_for_sft(d["messages"], tok, cfg["max_length"]) for d in train_rows]
val_ds = [tokenize_for_sft(d["messages"], tok, cfg["max_length"]) for d in val_rows]
lens = [len(x["input_ids"]) for x in train_ds]
n_trunc = sum(1 for x in lens if x >= cfg["max_length"])
n_teacher = sum(sum(1 for m in d["messages"] if m["role"] == "assistant") for d in train_rows)


def collate(batch):
    m = max(len(x["input_ids"]) for x in batch)
    pad = tok.pad_token_id
    return {
        "input_ids": torch.tensor([x["input_ids"] + [pad] * (m - len(x["input_ids"])) for x in batch]),
        "labels": torch.tensor([x["labels"] + [IGNORE_INDEX] * (m - len(x["labels"])) for x in batch]),
        "attention_mask": torch.tensor([x["attention_mask"] + [0] * (m - len(x["attention_mask"])) for x in batch]),
    }


# ---------------- 모델 ----------------
use_cuda = torch.cuda.is_available()
bf16 = bool(T.get("bf16")) and use_cuda and torch.cuda.is_bf16_supported()
model, model_class = load_model(cfg["model_path"], cfg.get("model_class", "auto"), bf16=bf16, qlora=bool(cfg.get("qlora")))
model.config.use_cache = False
from peft import get_peft_model, prepare_model_for_kbit_training  # noqa: E402

if cfg.get("qlora"):
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=T["gradient_checkpointing"])
lcfg = lora_config(model, L)
model = get_peft_model(model, lcfg)
params = count_trainable(model)

log = RunLogger(cfg["name"], config=cfg)
log.log(event="data", n_train=len(train_ds), n_val=len(val_ds), teacher_turns=n_teacher,
        mean_tokens=round(sum(lens) / len(lens), 1), max_tokens=max(lens), truncated=n_trunc,
        model_class=model_class, lora_targets=summarize_targets(sorted(lcfg.target_modules)), **params)
print(f"[모델] {model_class}  [LoRA] {summarize_targets(sorted(lcfg.target_modules))}  {params}")
print(f"[데이터] train {len(train_ds)} 대화(선생님 턴 {n_teacher}), val {len(val_ds)}, "
      f"평균 {sum(lens) / len(lens):.0f} 토큰, 잘림 {n_trunc}")


class LogCB(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **k):
        if logs:
            log.log(step=state.global_step, **{kk: v for kk, v in logs.items() if isinstance(v, (int, float))})


args = TrainingArguments(
    output_dir=str(log.dir / "ckpt"),
    num_train_epochs=T["epochs"], max_steps=a.max_steps,
    learning_rate=T["learning_rate"], lr_scheduler_type=T["lr_scheduler"], **warmup_kwargs(TrainingArguments, T["warmup_ratio"]),
    per_device_train_batch_size=T["per_device_batch_size"], per_device_eval_batch_size=T["per_device_batch_size"],
    gradient_accumulation_steps=T["grad_accum"], weight_decay=T.get("weight_decay", 0.0),
    optim=T["optimizer"] if use_cuda else "adamw_torch",
    bf16=bf16, gradient_checkpointing=T["gradient_checkpointing"] and use_cuda,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=1 if a.max_steps > 0 else T["logging_steps"], save_steps=T["save_steps"], save_total_limit=2,
    eval_strategy="steps" if val_ds and a.max_steps < 0 else "no", eval_steps=T["eval_steps"],
    report_to="none", seed=cfg["seed"], remove_unused_columns=False, dataloader_num_workers=0,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds or None,
                  data_collator=collate, callbacks=[LogCB()])
t0 = time.time()
result = trainer.train()
train_sec = time.time() - t0
model.save_pretrained(log.dir / "adapter")
tok.save_pretrained(log.dir / "adapter")

# ---- 말투 확인용 샘플 (검증 대화에서 아이가 처음 틀린 직후) ----
model.eval()
model.config.use_cache = True
eos = tok.convert_tokens_to_ids(IM_END)
samples = []
for d in (val_rows or train_rows)[:4]:
    msgs = d["messages"]
    cut = next((i for i, m in enumerate(msgs) if m.get("response_type") in ("오개념오답", "계산실수")), 3)
    enc = tok(render_prompt(msgs[:cut + 1]), return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos)
    gen = strip_think(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    samples.append({"id": d["id"], "child": msgs[cut]["content"], "generated": gen,
                    "reference": msgs[cut + 1]["content"] if cut + 1 < len(msgs) else None})
write_jsonl(log.dir / "samples.jsonl", samples)
for s in samples:
    print(f"\n아이: {s['child']}\n모델: {s['generated']}\n원래: {s['reference']}")

eval_metrics = trainer.evaluate() if val_ds else {}
summary = log.finish(
    stage="sft", model_path=cfg["model_path"], model_class=model_class,
    method="QLoRA(4bit)" if cfg.get("qlora") else ("LoRA(bf16)" if bf16 else "LoRA(fp32)"),
    learning_rate=T["learning_rate"], batch=T["per_device_batch_size"] * T["grad_accum"], epochs=T["epochs"],
    optimizer=args.optim, lr_scheduler=T["lr_scheduler"], warmup_ratio=T["warmup_ratio"], max_length=cfg["max_length"],
    max_steps=a.max_steps, lora_r=L["r"], lora_alpha=L["alpha"], **params,
    train_sec=round(train_sec, 1), train_loss=round(result.training_loss, 4),
    eval_loss=eval_metrics.get("eval_loss"), n_train=len(train_ds), n_val=len(val_ds),
    data=cfg["data"], why=cfg.get("why"),
)
print("\n요약:", {k: summary[k] for k in ("train_loss", "eval_loss", "train_sec", "n_train") if k in summary})
print("adapter ->", log.dir / "adapter")
