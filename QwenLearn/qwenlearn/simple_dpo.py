"""예비 DPO 학습 루프 (TRL 이 Qwen3.5 를 못 다룰 때만 쓴다: configs/dpo.yaml engine: simple).

손실(DPO 논문 그대로):
  loss = -log σ( β · [ (log π(c|x) − log π_ref(c|x)) − (log π(r|x) − log π_ref(r|x)) ] )
  π = SFT 병합 모델 + 새 LoRA,  π_ref = 같은 모델에서 LoRA 를 끈 것 (= SFT 모델)
log π(y|x) 는 답 토큰(말 + <|im_end|>)의 로그확률 합. 프롬프트 토큰은 세지 않는다.
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F

from .chat import IM_END


def encode_pair(tok, ex: dict, max_length: int):
    """프롬프트 + 답 토큰. 답이 잘리면 None (B 와 같이 너무 긴 쌍은 뺀다)."""
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    out = {}
    for k in ("chosen", "rejected"):
        y = tok(ex[k] + IM_END, add_special_tokens=False)["input_ids"]
        if len(p) + len(y) > max_length:
            return None
        out[k] = (p + y, len(p))
    return out


def _batch_logps(model, seqs, prompt_lens, pad_id, device):
    m = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad_id] * (m - len(s)) for s in seqs], device=device)
    att = torch.tensor([[1] * len(s) + [0] * (m - len(s)) for s in seqs], device=device)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = ids[:, 1:]
    lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(lp)
    for i, (s, pl) in enumerate(zip(seqs, prompt_lens)):
        mask[i, pl - 1: len(s) - 1] = 1.0  # 답 토큰 위치만
    return (lp * mask).sum(-1)


def train(model, tok, train_rows, val_rows, cfg, log, max_steps=-1):
    """model 은 peft 모델(새 LoRA). 돌려주는 값: 마지막 통계 dict."""
    T = cfg["train"]
    beta, lr = T["beta"], T["learning_rate"]
    bs, ga = T["per_device_batch_size"], T["grad_accum"]
    device = next(model.parameters()).device
    enc = [e for e in (encode_pair(tok, r, cfg["max_length"]) for r in train_rows) if e]
    venc = [e for e in (encode_pair(tok, r, cfg["max_length"]) for r in val_rows) if e]
    steps_per_epoch = math.ceil(len(enc) / (bs * ga))
    total = steps_per_epoch * T["epochs"] if max_steps < 0 else max_steps
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    warm = max(1, int(total * T["warmup_ratio"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    if T.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    def run(batch, train_mode=True):
        seqs = [b["chosen"][0] for b in batch] + [b["rejected"][0] for b in batch]
        pls = [b["chosen"][1] for b in batch] + [b["rejected"][1] for b in batch]
        with torch.set_grad_enabled(train_mode):
            pol = _batch_logps(model, seqs, pls, tok.pad_token_id, device)
        with torch.no_grad(), model.disable_adapter():
            ref = _batch_logps(model, seqs, pls, tok.pad_token_id, device)
        n = len(batch)
        rc, rr = beta * (pol[:n] - ref[:n]), beta * (pol[n:] - ref[n:])
        loss = -F.logsigmoid(rc - rr).mean()
        return loss, {"loss": loss.item(), "rewards/chosen": rc.mean().item(), "rewards/rejected": rr.mean().item(),
                      "rewards/margins": (rc - rr).mean().item(), "rewards/accuracies": (rc > rr).float().mean().item()}

    step, last = 0, {}
    rng = random.Random(cfg["seed"])
    model.train()
    for _ in range(T["epochs"]):
        rng.shuffle(enc)
        acc = []
        for i in range(0, len(enc), bs):
            loss, st = run(enc[i:i + bs])
            (loss / ga).backward()
            acc.append(st)
            if len(acc) == ga:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                last = {k: sum(s[k] for s in acc) / len(acc) for k in acc[0]}
                acc = []
                if step % T["logging_steps"] == 0 or max_steps > 0:
                    log.log(step=step, lr=sched.get_last_lr()[0], **last)
                    print(step, {k: round(v, 4) for k, v in last.items()})
                if 0 < max_steps <= step:
                    break
        if 0 < max_steps <= step:
            break
    if venc:
        model.eval()
        vs = [run(venc[i:i + bs], train_mode=False)[1] for i in range(0, len(venc), bs)]
        last.update({"eval_" + k: sum(s[k] for s in vs) / len(vs) for k in vs[0]})
        log.log(step=step, **{k: v for k, v in last.items() if k.startswith("eval_")})
    return last, step
