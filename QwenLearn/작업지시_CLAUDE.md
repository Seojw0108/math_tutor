# CLAUDE.md — QwenLearn (GPU 서버에서 Claude 가 읽는 작업 지시)

이 폴더를 연 Claude 는 이 파일을 처음부터 끝까지 읽고 **아래 "할 일 순서"대로** 진행한다.
답과 기록은 **한국어 쉬운 말로 짧게** 쓴다. 사용자는 팀 프로젝트의 데이터 담당(A)이다.

## 기준 문서 (📄 이대로 한다)
- `docs/파이프라인_역할.pdf` — 학습 방법. ⑥ SFT, ⑦ DPO 초기값과 "모든 실험에서 기록할 것".
- `docs/데이터_생성_역할.pdf` — 데이터 형식(dialogues·dpo·misconceptions).
- PDF 와 이 파일이 다르면 **PDF 가 우선**이다. PDF 에 없는 것을 정하면 RESULTS.md 에 🅰(정한 것)로 적는다.
- 범위는 **수와 연산만**이다(42개 성취기준, 오개념 84개).

## 목표
우리 데이터(초등 수학 오개념을 질문으로 고쳐 주는 선생님 대화)로 **Qwen/Qwen3.5-4B** 에 LoRA 로 **SFT → DPO** 를 한다.
그리고 Base / SFT / SFT+DPO 의 답을 test 장면에서 나란히 비교한다.

## 폴더
| 경로 | 내용 |
|---|---|
| `PLAN.md` | 왜 이렇게 하는지(배경·결정). 막히면 읽는다 |
| `README.md` | 사람용 짧은 설명 |
| `RESULTS.md` | **Claude 가 채우는 결과 기록장**. 단계마다 채운다 |
| `data/dialogues.jsonl` | 대화 1,890개(train 1,512 / test 378). `filters.judge` 에 심사 점수가 있음 |
| `data/dpo_v6.jsonl` | DPO 어려운 쌍 3,215 (기본) |
| `data/dpo_v5.jsonl` | DPO 규칙 쌍 3,896 (비교용, 너무 쉬움이 알려져 있음) |
| `data/exclude_ids.txt` | 선생님 말에 수학 오류가 나온 수업 29개 (🅰 선택: 기본은 안 뺌) |
| `docs/*.pdf` | 기준 문서 2개 |
| `data/misconceptions.jsonl` | 오개념 84개 (참고용) |
| `configs/sft.yaml`, `configs/dpo.yaml` | 학습 설정 (B 레포 초기값) |
| `qwenlearn/` | 공용 코드: `chat.py` 렌더링·마스킹, `data.py` 고르기, `model.py` 불러오기·LoRA 대상, `simple_dpo.py` 예비 DPO, `runlog.py` 기록 |
| `scripts/00~05_*.py` | 순서대로 돌리는 스크립트 |
| `runs/` | 실행 결과 (`{날짜시각}_{이름}/` 에 config·log·summary·adapter) |

## 지켜야 할 것
- **test 대화(split=test)는 학습에 절대 쓰지 않는다.** 05_sample 장면으로만 쓴다(코드가 막아 둠, 바꾸지 말 것).
- 데이터 파일(`data/*.jsonl`)은 고치지 않는다. 고르는 규칙은 config 의 `data` 절로만 바꾼다.
- 설정값을 바꾸면 `--set why="…"` 또는 RESULTS.md 에 **왜 바꿨는지** 적는다.
- 오류가 나면 코드를 고쳐도 된다. 고친 파일과 이유를 RESULTS.md "고친 것"에 적는다.
  `qwenlearn/chat.py` 의 렌더링 규칙(모든 선생님 턴에 빈 think 블록)은 02 검사가 ❌ 일 때만 바꾼다.
- 오래 걸리는 학습은 백그라운드로 돌리고 로그(`runs/.../log.jsonl`)로 진행을 본다.
- 공용 GPU 서버라면 쓰지 않는 체크포인트(`runs/*/ckpt`)는 끝나고 지워도 된다. adapter/ 는 남긴다.
- 모델을 허깅페이스에 올리거나 외부로 보내는 일은 **사용자에게 먼저 묻는다.**

## 할 일 순서

### 1. 환경
```bash
pip install -r requirements.txt          # torch 는 서버 CUDA 빌드를 그대로 씀
python scripts/00_check_env.py --model Qwen/Qwen3.5-4B
```
- 판정이 ❌ 면 고친다. 흔한 것: transformers 가 `qwen3_5` 를 모름
  → `pip install "git+https://github.com/huggingface/transformers.git@main"` (모델 카드: 최신 transformers 필요).
- ⚠️ 빠른 커널(flash-linear-attention, causal-conv1d)이 없다는 경고는 일단 무시해도 된다.
  다만 3단계의 SFT 5스텝이 너무 느리면(스텝당 1분 이상) 설치를 시도한다.
- 모델을 미리 받으려면: `huggingface-cli download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B`
  → 그 뒤 `--set model_path=models/Qwen3.5-4B` (또는 config 수정).
- RESULTS.md 1절에 버전·GPU·판정을 적는다.

### 2. 데이터·템플릿 점검 (GPU 불필요)
```bash
python scripts/01_prepare_data.py --tokenizer Qwen/Qwen3.5-4B
python scripts/02_check_template.py --model Qwen/Qwen3.5-4B
```
- 01 기대값: SFT 대화 **1,238** (📄 split=train + passed, passed 에 judge≥3.5 포함), DPO 쌍 **3,215** (v6, 📄 약 3,000~5,000쌍). 다르면 이유를 찾는다.
- 이 PC(Qwen3-1.7B 토크나이저)에서 미리 돌린 결과: 02 A~E 모두 ✅, SFT 토큰 평균 695·최대 1,094, DPO 평균 332·최대 780. Qwen3.5 토크나이저로 다시 확인한다.
- 02 는 A~E 모두 ✅ 여야 학습한다. ❌ 면 차이를 보고 `qwenlearn/chat.py` 를 고친 뒤 다시 돌린다.
  - C(첫 장면 공식 템플릿 = 우리 렌더링)만 ❌ 이고 차이가 기본 system 문장 같은 것이면 사용자에게 보여 주고 정한다.

### 3. SFT
```bash
python scripts/03_train_sft.py --max_steps 5          # 오류 점검만 (몇 분)
python scripts/03_train_sft.py                        # 본 학습: split=train + passed=true (≈155 스텝)
```
- 사용자 결정(2026-12-02): 샘플 50개 점검 학습은 하지 않고 바로 본 학습 → DPO 로 간다.
- `--max_steps 5` 에서 볼 것: `[모델]` 줄의 클래스, `[LoRA]` 대상에 비전 층이 없는지, 스텝당 시간, GPU 메모리.
- 모델 불러오기가 실패하면 `qwenlearn/model.py` 의 LOAD_ORDER·SKIP_PATTERNS 를 고친다(오류 글을 RESULTS 에).
- 메모리가 모자라면 순서대로: `train.per_device_batch_size=1 train.grad_accum=16` → `max_length=2048` → `qlora=true`.
- 끝나면 `samples.jsonl`(아이가 틀린 직후 모델 답 4개)을 읽고 선생님 말투가 되었는지 RESULTS 에 적는다.

### 4. DPO
```bash
python scripts/04_train_dpo.py --set sft_adapter=runs/<SFT폴더>/adapter --max_steps 5   # 점검
python scripts/04_train_dpo.py --set sft_adapter=runs/<SFT폴더>/adapter                 # 본 학습 (v6)
```
- TRL 에서 오류가 나면(비전 모델 처리, 인자 이름 바뀜 등) 먼저 인자만 고쳐 본다.
  그래도 안 되면 `--set engine=simple` (qwenlearn/simple_dpo.py, 같은 DPO 손실을 직접 계산).
- 보는 값: `rewards/margins` 는 올라야 하고, `rewards/accuracies` 는 **천천히** 올라야 정상이다.
  - v5 쌍은 정확도 1.0 이 바로 나왔다(너무 쉬움). v6 에서도 바로 1.0 이면 RESULTS 에 적는다.
  - margin 이 100스텝 넘게 0 근처면 lr 5e-5 로 다시: `--set train.learning_rate=5e-5 name=dpo_lr5e5`.
- 시간이 남으면 v5 비교: `--set name=dpo_v5 data.dpo=data/dpo_v5.jsonl`.

### 5. 샘플 비교
```bash
python scripts/05_sample.py --sft runs/<SFT>/adapter --dpo runs/<DPO>/adapter --n 40
```
- `samples.md` 를 읽고 Base / SFT / SFT+DPO 를 비교해 RESULTS 5절에 적는다. 볼 것은 아래.
  - 정답을 바로 말하는가.
  - 질문으로 끝나는가.
  - 쉬운 말인가.
  - **수학이 맞는가**: 틀린 답에 "맞아요", 숫자·자리 이름 오류, 엉뚱한 질문.
- 수학 오류 예(이전 B 실행에서 나온 것)
  - 틀린 답 5…4 에 "답을 잘 냈어요".
  - "빌려 준 십의 자리"(빌려 준 자리는 백의 자리).
  - "37은 400보다 클까요?".

### 6. 마무리
- RESULTS.md 를 다 채운다: 숫자 표, 시간·메모리, 샘플에서 본 것, 고친 것, 남은 문제.
- 사용자에게 3~5줄로 보고한다. 어댑터 위치(runs/…/adapter)를 알려 준다.

## 📄 기록할 것 (파이프라인 PDF "모든 실험에서 기록할 것")
학습 방법, LR, batch, epoch, optimizer, LoRA rank, trainable params, GPU, 학습 시간, GPU 메모리, 왜 그 값을 골랐는지.
→ 스크립트가 `runs/{날짜시각}_{이름}/summary.json` 에 자동으로 남긴다. RESULTS.md 표에 옮긴다.

## 📄 추가 실험 (⑧, 시간이 되면, ★ 먼저)
- ★ Raw vs Filtered: `03_train_sft.py --set name=sft_raw data.mode=raw`
- ★ 데이터 크기: `--set name=sft_frac25 data.fraction=0.25` / `0.5`
- LoRA rank 8/16/32: `--set name=sft_r8 lora.r=8 lora.alpha=16`
- LoRA vs QLoRA: `--set name=sft_qlora qlora=true` (bitsandbytes 필요)
- 비교는 05_sample 로 같은 장면에서 답을 본다(교정 성공률 평가는 B 레포 하네스).

## 하지 않는 것 (범위 밖)
- 교정 성공률 평가(코드 학생 하네스), AI 심사: B 레포 일이다.
  필요하면 B 레포 `scripts/run_eval.py` 에 이 어댑터를 넣는다. 코드 학생은 **84개 판**(A 묶음의 `tutor_data/`)을 써야 한다.
  B 레포에 들어 있는 tutor_data 는 옛 8개 판이다.
- 데이터 새로 만들기·고치기.

## 알아 둘 것 (모델 카드 확인 2026-12-02)
- `Qwen/Qwen3.5-4B` 는 후학습(대화) 모델이다. `Qwen/Qwen3.5-4B-Base` 도 있다.
  - config 는 `Qwen3_5ForConditionalGeneration`, model_type `qwen3_5`, **비전 인코더 포함**.
  - 카드의 불러오기 예는 `AutoModelForMultimodalLM`. 우리 코드는 CausalLM → ImageTextToText → MultimodalLM 순서로 시도한다.
- 구조: 32층 = 8 × (Gated DeltaNet 3층 + Gated Attention 1층). 어휘 248,320. tie_word_embeddings true.
- 채팅: ChatML(`<|im_start|>`/`<|im_end|>`, eos = `<|im_end|>`).
  - 기본은 생각 모드이고, `enable_thinking=False` 면 생성 머리가 `<think>\n\n</think>\n\n` 이다. 우리는 생각을 끄고 학습·추론한다.
- 이전 B 실행(Qwen3-4B, RTX PRO 6000 96GB)
  - SFT 1,235건 × 2 epoch: 8분, 12GB. DPO 3,309쌍: 18분, 13GB.
  - 교정 성공률 Base+프롬프트 38.7% → SFT 71.0% → SFT+DPO 65.6%.
  - SFT 뒤 계산 실력 92.5% → 80.5% 로 떨어짐.
