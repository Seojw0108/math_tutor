# QwenLearn

> **이 레포에서 (2026-12-04 정리):** 최종 모델 학습 코드다. 윤수님(A)이 만든 묶음을 코드 수정 없이 넣었다.
> - 명령은 **이 `train/` 폴더 안에서** 실행한다. 실험 스크립트 `exp1.sh`·`exp2.sh`는 서버 경로(`/workspace/QwenLearn`) 기준이다.
> - 데이터는 레포 맨 위 `QwenLearn_학습데이터.zip`에 있다. `1_전체생성대화_1890.jsonl` → `data/dialogues.jsonl`,
>   `3_DPO학습쌍_3215.jsonl` → `data/dpo_v6.jsonl` 로 풀어 넣는다(`2_SFT학습대화_1238.jsonl`은 확인용). `data/exclude_ids.txt`는 들어 있다.
> - 아래 "서버에서 Claude 로 돌리기"가 말하는 작업 지시서(`CLAUDE.md`)는 정리하며 뺐다(커밋 `5bd419d`에 `작업지시_CLAUDE.md`로 있음).
> - 평가는 레포 맨 위 `scripts/run_eval.py`(코드 학생 84개), 결과 기록은 `results/exp1_r16/`·`results/exp2_r64_2b/`.

초등 수학 오개념을 질문으로 고쳐 주는 선생님 대화(수와 연산, 역할 A 데이터)로
**Qwen/Qwen3.5-4B** 에 LoRA **SFT → DPO** 를 하는 묶음. (2026-12-02)

## 서버에서 Claude 로 돌리기
1. 이 폴더를 GPU 서버에 올린다(24GB 이상 GPU 권장).
2. 이 폴더에서 Claude Code 를 연다.
3. 이렇게 시킨다:
   > `CLAUDE.md` 를 읽고 순서대로 진행해. 단계마다 `RESULTS.md` 를 채워.
4. 끝나면 `RESULTS.md` 와 `runs/…/adapter` 가 결과다.

## 손으로 돌리기
```bash
pip install -r requirements.txt
python scripts/00_check_env.py
python scripts/01_prepare_data.py --tokenizer Qwen/Qwen3.5-4B
python scripts/02_check_template.py
python scripts/03_train_sft.py
python scripts/04_train_dpo.py --set sft_adapter=runs/<SFT폴더>/adapter
python scripts/05_sample.py --sft runs/<SFT폴더>/adapter --dpo runs/<DPO폴더>/adapter
```

## 데이터
| 학습 | 쓰는 것 | 개수 |
|---|---|---|
| SFT | 📄 split=train + passed (passed 에 심사 점수 judge 3.5 이상 포함) | 1,238 대화 |
| DPO | v6 어려운 쌍 (📄 약 3,000~5,000쌍) | 3,215쌍 |
| 비교 | test 378개 중 장면 몇십 개 (학습에 안 씀) | |

- 범위: 수와 연산만. 기준 문서는 `docs/` 의 PDF 2개이고, 설정값은 파이프라인 PDF ⑥·⑦ 초기값이다(`configs/`).
- 🅰 선택: 수학 오류가 나온 수업 29개 빼기 `--set data.exclude_ids=data/exclude_ids.txt` (기본은 안 뺌).
- 배경과 결정은 `PLAN.md` 에 있다.
