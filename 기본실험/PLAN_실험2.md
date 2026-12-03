# 실험 2 계획 (내일 하기) — 랭크 4배 · 작은 모델

1차 결과(기준): Qwen3.5-4B, LoRA r16/α32 → 교정 성공률 SFT 57.7% · SFT+DPO 63.5%.
**바꾸는 것은 아래 한 가지씩만. 데이터·학습 설정·평가는 1차와 똑같이.**

## 실험 A — 4B, LoRA 랭크 4배
| 항목 | 1차 | 실험 A |
|---|---|---|
| 모델 | Qwen/Qwen3.5-4B | 같음 |
| LoRA r / α | 16 / 32 | **64 / 128** (α÷r = 2 그대로) |
| 나머지 | — | 1차와 같음 |

## 실험 B — 작은 Qwen 모델
| 항목 | 1차 | 실험 B |
|---|---|---|
| 모델 | Qwen/Qwen3.5-4B | **Qwen/Qwen3.5-2B** |
| LoRA r / α | 16 / 32 | 16 / 32 (같음) |
| 나머지 | — | 1차와 같음 |

> 참고: Qwen3.5 에는 **1.5B가 없다**(0.8B·2B·4B·9B). 가장 가까운 2B를 쓴다.
> Qwen2.5-1.5B 는 채팅 형식(think 블록)이 달라 공정한 비교가 어렵다.

## 똑같이 두는 것
- 데이터: SFT 1,238개(train + passed + judge≥3.5), DPO `dpo_v6.jsonl` 3,215쌍.
- SFT: epoch 2, lr 2e-4 cosine, warmup 3%, 유효 배치 16, max_length 3072, bf16, seed 42.
- DPO: SFT 병합 모델 위 새 LoRA, β 0.1, lr 5e-6, epoch 1, 유효 배치 16.
- 평가: B 레포 평가 도구 + 코드 학생 84개, **test 378개**, 1차와 같은 지표
  (교정 성공률 · 질문 비율 · 계산 오류 · 정답 먼저 말함 · 계산 실력 gen/probe).
- Base+프롬프트는 각 모델에서 1번씩(4B는 1차 값 재사용 가능, 2B는 새로 측정).

## 서버에서 돌리는 법 (GPU 2장 동시, 약 1시간)
```
# 실험 A (GPU 2)
CUDA_VISIBLE_DEVICES=2 python scripts/03_train_sft.py --set lora.r=64 lora.alpha=128
CUDA_VISIBLE_DEVICES=2 python scripts/04_train_dpo.py --set lora.r=64 lora.alpha=128 sft_adapter=runs/<A의 SFT>/adapter

# 실험 B (GPU 3)
huggingface-cli download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
CUDA_VISIBLE_DEVICES=3 python scripts/03_train_sft.py --set model_path=models/Qwen3.5-2B
CUDA_VISIBLE_DEVICES=3 python scripts/04_train_dpo.py --set model_path=models/Qwen3.5-2B sft_adapter=runs/<B의 SFT>/adapter
```
- 시작 전 `nvidia-smi` 로 빈 GPU 확인(서버는 4계정 공용).
- 각 run 의 `why` 에 "실험 A: 랭크 4배" / "실험 B: 2B 모델" 이라고 적는다.
- 2B 는 시작 전 `02_check_template.py --model models/Qwen3.5-2B` 로 템플릿 검사.

## 결과 정리 (results/ 에 1차와 같은 형식)
| 모델 | LoRA | 교정 성공률 | 질문 비율 | 계산 오류 | 정답 먼저 | 계산 실력 gen/probe |
|---|---|---|---|---|---|---|
| 4B Base+프롬프트 | — | | | | | 94.5% / 98.5% |
| 4B SFT (1차) | r16 | 57.7% | 97.2% | 0% | 1% | 81.5% / 97.5% |
| 4B SFT+DPO (1차) | r16 | 63.5% | 99.0% | 0% | 0% | 82.0% / 96.0% |
| 4B SFT (A) | r64 | | | | | |
| 4B SFT+DPO (A) | r64 | | | | | |
| 2B Base+프롬프트 (B) | — | | | | | |
| 2B SFT (B) | r16 | | | | | |
| 2B SFT+DPO (B) | r16 | | | | | |

볼 것: 랭크↑ → 교정률이 오르는지, 계산 실력이 떨어지는지(과적합) / 2B → 4B 대비 얼마나 떨어지는지.
