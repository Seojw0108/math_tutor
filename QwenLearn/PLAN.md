# QwenLearn — 진행 계획 (2026-12-02)

우리 데이터(수와 연산 대화 + DPO 쌍)만으로 **Qwen3.5-4B** 에 SFT → DPO(LoRA)를 하는 학습 묶음을 만든다.
B 레포(https://github.com/Seojw0108/math_tutor)의 학습 방식을 따른다.
그 레포에서 틀린 것(옛 tutor_data 8개 판)은 쓰지 않는다. 맞는 것(judge ≥ 3.5, 렌더링·마스킹, 초기 설정값)은 가져온다.

## 1. 결과물

```
QwenLearn/
  README.md                 순서대로 따라 하는 설명서 (한국어)
  requirements.txt
  data/
    dialogues.jsonl         대화 1,890개 (JUDGE 판: 심사 점수 judge 포함)
    dpo_v6.jsonl            어려운 쌍 3,215 (기본)
    dpo_v5.jsonl            v5 규칙 쌍 3,896 (비교용)
    exclude_ids.txt         수학 오류가 나온 수업 29개 (선생님 말 검산 결과)
  configs/  sft.yaml, dpo.yaml
  qwenlearn/                공용 코드: chat.py(렌더링·마스킹), data.py(고르기), model.py(불러오기·LoRA 대상)
  scripts/
    00_check_env.py         GPU·메모리·라이브러리 버전 점검
    01_prepare_data.py      SFT·DPO 학습 파일 만들기 + 개수 보고
    02_check_template.py    우리 렌더링 = Qwen3.5 공식 템플릿(생각 끔)인지 확인, 손실 마스킹 확인
    03_train_sft.py
    04_train_dpo.py
    05_sample.py            test 장면에서 Base / SFT / SFT+DPO 다음 선생님 말 뽑아 나란히 저장
  runs/                     학습 결과(어댑터·로그)가 쌓이는 곳
```
바탕화면에 `QwenLearn.zip` 으로도 묶는다.

## 2. 데이터 고르기 (📄 PDF 대로, 2026-12-02 사용자: "PDF 1·2 대로", "수와 연산만")
| 학습 | 고르는 규칙 | 개수 |
|---|---|---|
| SFT | 📄 ⑥ split=train + passed=true. passed 에 judge ≥ 3.5 포함(📄 ③ judge, B metrics judge_min 3.5) | **1,238개** |
| DPO | 📄 ⑦ dpo.jsonl 약 3,000~5,000쌍 → `dpo_v6.jsonl` 전체(train 쌍) | **3,215쌍** |
| DPO 비교 | `dpo_v5.jsonl` | 3,896쌍 |

- JUDGE 파일의 `passed` 는 judge 없이 계산된 값이라, judge 조건을 따로 건다.
- test 378개는 학습에 쓰지 않는다(05_sample 장면으로만).
- 🅰 선택(기본 꺼짐): 수학 오류 수업 29개 빼기 `data.exclude_ids=data/exclude_ids.txt` → SFT 1,222.
  DPO 를 SFT 대화에서 나온 쌍만으로 `data.same_as_sft=true` → 2,718.

## 3. 모델: Qwen/Qwen3.5-4B (모델 카드 확인 2026-12-02)
- `Qwen/Qwen3.5-4B` 는 후학습(대화) 모델이다. 기본은 이것을 쓴다(B 가 Qwen3-4B 대화 모델을 쓴 것과 같은 자리). `-Base` 도 설정으로 고를 수 있다.
- **비전 인코더가 붙은 모델이다.**
  - `Qwen3_5ForConditionalGeneration`, model_type `qwen3_5`.
  - 우리는 글만 쓴다. 모델은 텍스트용 클래스로 먼저 불러 보고, 안 되면 이미지·텍스트 클래스로 부른다.
- **transformers 최신판(main)이 필요하다**(카드: "The latest transformers is required"). 정확한 버전은 서버에서 00_check_env 로 기록한다.
- 구조는 Gated DeltaNet 3층 + Gated Attention 1층이 8번 반복된다.
  빠른 커널(flash-linear-attention, causal-conv1d)이 없으면 느릴 수 있다. 카드에는 없는 내용이라 서버에서 확인한다.
- **생각(think) 끔**: 카드에 따르면 기본은 생각 모드이고, `enable_thinking=False` 면 생성 머리가 `<think>\n\n</think>\n\n` 이다.
  - B 와 같게 모든 선생님 턴을 `<|im_start|>assistant\n<think>\n\n</think>\n\n{말}<|im_end|>` 로 통일한다.
  - SFT·DPO·추론이 모두 같은 함수로 렌더링한다.
  - 02_check_template 이 공식 템플릿 출력과 같은지 검사한다.
- **LoRA 대상**: 언어 모델의 선형층만. 비전 인코더·lm_head·MTP 층은 뺀다. 이름은 코드가 모델에서 자동으로 골라 로그에 적는다.

## 4. 학습 설정 (B configs 그대로, 근거는 파이프라인 PDF)
- SFT
  - LoRA r16 / α32 / dropout 0.05.
  - lr 2e-4 cosine, warmup 3%, epoch 2.
  - 유효 배치 16(2 × 8), bf16, gradient checkpointing, 최대 3,072 토큰.
  - 손실은 선생님 턴(말 + `<|im_end|>`)에만 준다.
- DPO
  - SFT 어댑터를 병합한 뒤 새 LoRA 를 붙인다. 기준 모델은 SFT 모델이다.
  - β 0.1, lr 5e-6, epoch 1, 유효 배치 16.
  - margin 이 안 오르면 5e-5 로 올려 보라고 경고한다(B 와 같음).
- 결과는 `runs/{날짜}_{이름}/` 에 config, log.jsonl, summary.json, adapter/, samples.jsonl 로 남긴다.

## 5. 확인하는 법
1. **코드 점검 (이 PC, CPU)**
   - 작은 무작위 Qwen 모델(층 2개)로 01 → 02 → 03 → 04 → 05 를 몇 스텝씩 돌려 오류가 없는지 본다.
   - ⚠️ 이 PC 에는 trl·peft·datasets·accelerate 가 없다. pip 설치가 필요해서 **설치 전에 묻는다.**
   - Qwen3.5 실제 가중치(약 10GB) 내려받기는 이 PC 에서 하지 않는다.
2. **서버 첫 실행 체크리스트 (README 에 넣음)**
   - 00_check_env → 02_check_template(공식 템플릿과 일치·마스킹) → SFT `--max_steps 5`(손실 숫자 나오는지) → 본 학습.
3. 학습 뒤 05_sample 로 test 장면 몇십 개에서 Base / SFT / SFT+DPO 답을 나란히 본다.
   교정 성공률 평가(코드 학생 하네스)는 B 레포 일이라 여기선 안 한다. README 에 84개 판 코드 학생 쓰는 법만 적는다.

## 6. 예상 시간·자원 (B 실측: RTX PRO 6000 96GB, Qwen3-4B)
- SFT 1,235건 × 2 epoch: 8분, GPU 12GB. DPO 3,309쌍: 18분, 13GB.
- Qwen3.5-4B 는 비전 부분과 큰 어휘(24.8만) 때문에 조금 더 든다.
- **24GB 이상 GPU 권장.** 이 노트북(RTX 5060 8GB)은 bf16 LoRA 로는 부족하다. 4bit(QLoRA) 옵션을 넣지만 되는지는 서버보다 불확실하다.

## 7. 위험과 대응
| 위험 | 대응 |
|---|---|
| transformers main 판에서 API 가 바뀜 | 스크립트에 버전을 적고, 텍스트 클래스 → 이미지·텍스트 클래스 순서로 불러 봄 |
| TRL DPOTrainer 가 비전 모델을 다르게 다룸 | tokenizer 만 넘기고 글 데이터만 씀. 안 되면 DPO 손실을 직접 계산하는 간단한 루프로 바꾸기(예비) |
| 빠른 커널 없음 → 느림 | 00_check_env 가 경고. 설치 명령을 README 에 적음 |
| 공식 템플릿이 Qwen3 와 다름 | 02_check_template 가 다르면 멈추고 차이를 보여 줌 |

## 8. 순서
1. (이 계획 확인)
2. 폴더·데이터 만들기, 01 로 개수 확인.
3. 공용 코드·스크립트 쓰기(B 코드를 바탕으로 Qwen3.5 에 맞게 고침).
4. (pip 설치 허락 뒤) 작은 무작위 모델로 전체 흐름 시험.
5. README 쓰고 zip 만들기.

🅰 = A 가 정한 것: A filters 값 그대로 사용(B 는 다시 계산해 1,273), 기본 DPO = v6. 오류 수업 빼기·SFT 대화 쌍만은 선택(기본 꺼짐).
