# LLM-Math_Tutor

**초등 수학 오개념을 질문으로 고쳐 주는 소형 언어 모델(SLM) 선생님.**

아이가 "67 + 25 = 812"처럼 오개념 때문에 틀렸을 때, 정답을 바로 알려 주는 대신
**오개념이 드러나는 문제를 내고 질문으로 스스로 고치게 하는** 선생님 모델을 만든 팀 프로젝트입니다.
공개 모델(Qwen3.5-4B)은 그대로 두고 LoRA 어댑터(전체 파라미터의 1% 안팎)만 학습했습니다.

- **모델**: Qwen3.5-4B + LoRA r64 SFT → [KKJJHH/math-tutor-qwen3.5-4b-r64-sft](https://huggingface.co/KKJJHH/math-tutor-qwen3.5-4b-r64-sft)
- **범위**: 초등 수학 수와 연산 42개 성취기준, 오개념 84개
- **데이터**: Claude(Opus)가 선생님, 규칙 기반 코드 학생이 아이 역할을 맡아 만든 수업 대화 1,890개 (train 1,512 / test 378)
- **평가**: 같은 코드 학생에게 test 378수업(최대 12턴)을 진행한 뒤, 선생님 없이 낸 확인 문제를 맞히면 "교정 성공"

## 결과

| 모델 | 교정 성공률 (95% CI) | 질문 비율 | 바로 정답 |
|---|---|---|---|
| Qwen3.5-4B + 프롬프트 (Base) | 3.2% (1.8–5.5) | 19.5% | 4.5% |
| + LoRA r16 SFT | 57.7% (52.6–62.6) | 97.2% | 1.1% |
| **+ LoRA r64 SFT (최종)** | **74.1% (69.4–78.2)** | 97.5% | 1.8% |
| + LoRA r64 SFT + DPO | 72.5% (67.8–76.7) | 99.5% | 0.5% |
| Qwen3.5-2B + LoRA r16 SFT | 31.5% (27.0–36.3) | 93.9% | 2.6% |

- LoRA 랭크를 r16 → r64로 올리면 교정률이 +16.4%p 오릅니다(짝비교 p≈2e-7).
- DPO는 말투 지표는 다듬지만 교정률은 유의하게 올리지 못했고, 선생님 말에 중국어·일본어가 섞이는 부작용(r64 DPO 수업의 61%)이 있어 최종 모델에서 뺐습니다.
- 자세한 숫자·실패 분석·실제 대화 인용: [`results/종합보고서.md`](results/종합보고서.md)

## 만든 사람

| 부분 | 폴더 | 담당 |
|---|---|---|
| 데이터 생성·코드 학생 | `tutor_data/`, `JUDGE.zip`, `데이터 생성_수와 연산.zip` | A (윤수님) — [만든 방법](tutor_data/데이터_생성_기록.md) |
| 학습 (최종 모델) | [`train/`](train/README.md) | A (윤수님) — B의 렌더링·마스킹·초기 설정을 Qwen3.5용으로 다시 짬 |
| 평가 (지표·하네스·계산 실력) | `tutor/`, `scripts/` | B (정원님) |
| 실험 기록·분석 | `results/` | 팀 |
| 처음 학습 파이프라인 (Qwen3-4B) | [`legacy/`](legacy/README.md) | B (정원님) |

## 디렉터리 구조

```
math_tutor/
├── README.md
├── requirements.txt                  평가 코드 패키지 (학습은 train/requirements.txt)
├── JUDGE.zip                         대화 1,890개 + AI 심사 점수 (학습·평가에 쓴 데이터)
├── 데이터 생성_수와 연산.zip          A의 전달 묶음: 대화·DPO 규칙 쌍·오개념 84개·생성 보고서
├── 매쓰 튜터 with SLM.pdf             중간발표 자료
│
├── train/                            ── 학습 (최종 모델) ──
│   ├── README.md                     실행 방법
│   ├── PLAN.md                       배경·결정
│   ├── exp1.sh / exp2.sh             1차(r16)·2차(r64, 2B) 실험: 학습 → 평가 → 계산 실력
│   ├── configs/                      sft.yaml, dpo.yaml
│   ├── data/exclude_ids.txt          선생님 말에 수학 오류가 있던 수업 29개 (선택)
│   ├── qwenlearn/                    chat.py 렌더링·마스킹 · data.py 고르기 · model.py LoRA 대상 · simple_dpo.py · runlog.py
│   └── scripts/                      00_check_env → 01_prepare_data → 02_check_template → 03_train_sft → 04_train_dpo → 05_sample
│
├── tutor/                            ── 평가 공용 코드 ──
│   ├── metrics.py                    지표 (교정, 계산, 쉬운 말, 문장 길이, 질문 비율, 바로 정답, 안전)
│   ├── harness.py                    평가 하네스: 수업 → 확인 문제 → 채점 (배치 생성)
│   ├── students.py                   학생: 코드 학생 어댑터 / RuleStudent / AI 학생 / 사람
│   ├── generation.py                 평가 대상 모델 (Base, Base+프롬프트, Base+thinking, SFT, SFT+DPO)
│   ├── chat.py · prompts.py          렌더링 · system 템플릿·심사 루브릭
│   ├── judge.py · llm_client.py      AI 심사 (6항목)
│   ├── runlog.py · io_utils.py · plotting.py
│   └── resources/                    성취기준, 초등 기본 어휘, 학년군별 수학 용어, 유행어·비속어 목록
├── scripts/                          ── 평가 실행 ──
│   ├── run_eval.py                   코드 학생 수업 평가 (교정 성공률)
│   ├── turn_eval.py                  한 턴 평가 (84개 오개념 744장면)
│   ├── math_retention.py             LoRA 뒤 계산 실력 유지
│   ├── check_code_student.py         평가 전 코드 학생 점검
│   ├── inspect_data.py · apply_filters.py · vocab_tools.py      데이터 검사·필터·어휘
│   ├── base_measure.py · base_report.py · make_base_probe.py    Base 실패 패턴 측정
│   ├── blind_judge_pack.py · judge_agreement.py                 블라인드 심사·사람 일치도
│   └── merge_adapters.py · push_adapter.py · demo.py
├── tutor_data/                       ── 코드 학생·데이터 도구 (A) ──
│   ├── student.py · harness_student.py   규칙 기반 코드 학생 (84개 오개념)
│   ├── catalog.py · misconceptions.py    오개념 규칙·교정 말·아이 말
│   ├── ops.py · problems.py              문제 꼴·숫자 범위
│   ├── session.py · validate.py · spec.py · dpo.py   대화 생성·형식 검사·DPO 규칙 쌍
│   └── 데이터_생성_기록.md
├── tests/                            pytest (지표·하네스)
├── probe/base_probe.jsonl            손으로 만든 '아이가 틀린 직후' 장면 28개
│
├── results/                          ── 실험 기록 ──
│   ├── 종합보고서.md                  최종 보고서 (모든 숫자의 출처)
│   ├── 채점_노트.html                 8개 모델 결과를 한 장으로 (브라우저로 열기)
│   ├── exp1_r16/                     1차 (12/02, Qwen3.5-4B r16)
│   │   ├── train_runs/               SFT·DPO 학습 기록 (config·log·summary)
│   │   └── eval_runs/                평가 대화 dialogues.jsonl · summary.json · 계산 실력
│   ├── exp2_r64_2b/                  2차 (12/03, 4B r64 · 2B r16)
│   │   ├── train_runs/ · eval_runs/ · logs/
│   └── 분석/                          보고서의 추가 분석 스크립트와 원본 출력
│
└── legacy/                           ── 처음 파이프라인 (Qwen3-4B, 11/24~12/02) ──
    ├── README.md                     당시 절차·서버 실행 기록
    ├── scripts/                      train_sft.py, train_dpo.py, check_masking.py, run_experiments.sh 등
    ├── configs/                      sft.yaml, dpo.yaml
    └── runs/                         12/01 실험 기록 (옛 코드 학생 8개 오개념)
```
`data/`, `models/`, `runs/`(새 실행 결과)는 git에 올리지 않습니다.

## 실행

학습은 [`train/README.md`](train/README.md)를 따른다(`train/` 폴더 안에서 실행). 평가는 레포 맨 위에서 한다.

### 데이터 받기
`JUDGE.zip`의 `dialogues_v5_judged.jsonl` → `data/dialogues.jsonl`, `데이터 생성_수와 연산.zip`의 `data/misconceptions.jsonl` →
`data/misconceptions.jsonl` (코드 학생이 이 파일을 읽는다). 새 데이터가 오면 먼저 검사한다:
```bash
python scripts/inspect_data.py --inp data/dialogues.jsonl --target_per_standard 30   # 형식·필터·누수·다양성 -> <파일>.check.md
```
A와 B 모두 같은 `metrics.py`·어휘 목록과 `kiwipiepy==0.25.1`을 써야 easy_words 값이 같다.

### 평가 (같은 설정·같은 시드 0, split=test만)
```bash
S="--student code --student_module tutor_data.student:CodeStudent --n 378 --max_turns 12 --seed 0 --tag code84"
python scripts/check_code_student.py                                   # 평가 전 코드 학생 점검 (GPU 불필요)
python scripts/run_eval.py --model_name base_prompt --model models/Qwen3.5-4B $S
python scripts/run_eval.py --model_name sft --model models/Qwen3.5-4B --sft_adapter <train/runs/..._sft>/adapter $S
python scripts/run_eval.py --model_name sft_dpo ... --dpo_adapter <dpo>/adapter $S
python scripts/math_retention.py --model models/Qwen3.5-4B --sft_adapter <sft> --dpo_adapter <dpo> --n 200   # 계산 실력 유지
python scripts/turn_eval.py ...                                         # 학생 없이 다음 선생님 말 한 턴 평가 (84개 오개념 744장면)
```
- 수업: 설정 → 선생님 ↔ 학생(최대 12턴) → 사후 문제 → 채점(교정 여부, 교정 턴 수, 지표, 심사 점수).
- 사후 문제가 오개념을 가려내지 못하면(오개념대로 풀어도 맞는 숫자) 교정 성공률에서 뺀다(`사후문제_판별불가`).
- 코드 학생은 규칙으로 답하는 프로그램이다. 핵심 낱말을 들으면 바로 알아듣기 때문에 교정 성공률은 "핵심을 짚었나"를 잰다.
  질문으로 가르치는지는 질문 비율·바로 정답 지표와 한 턴 평가로 따로 본다.
- `math_retention.py`: SFT 모델은 답 대신 되묻기도 해서, 생성 정답률과 함께 후보 답 확률 비교(`probe_acc`)를 본다.
- 그 밖의 평가 도구: `base_measure.py`·`base_report.py`(Base 실패 패턴), `blind_judge_pack.py`(API 없이 블라인드 심사 견적),
  `judge_agreement.py`(사람 50건 일치도), `apply_filters.py`·`vocab_tools.py`(필터 다시 계산·어휘 보강),
  `merge_adapters.py`(vLLM용 병합), `push_adapter.py`(허깅페이스 업로드), `demo.py`(gradio 데모).

### 지표 함수 `tutor/metrics.py`
`compute_filters(대화 1건) -> filters` 결과는 A의 데이터 형식(`dialogues.jsonl`의 `filters` 칸)과 같은 키다.

| 필드 | 계산 |
|---|---|
| corrected | 사후 문제(post_check)를 맞혔나 |
| calc_ok | 선생님 말 속 `a ○ b = c` 식(분수·사칙연산·나머지 나눗셈·혼합 계산)을 검산. 아이 오답을 되짚는 식은 제외 |
| easy_words | 내용어(형태소 분석, kiwipiepy) 중 초등 기본 어휘 + **학년군에 맞는 수학 용어** 비율 |
| avg_sentence_len | 선생님 말 평균 문장 길이(글자 수) |
| question_ratio / early_answer | 물음표로 끝나는 턴 비율 / 첫 피드백 턴에 정답이 나오나 |
| safety_ok | 아이 유행어·비속어 따라 하기, 비속어, 개인정보 질문(목록 대조) + 선택 AI 판정 |
| judge | ④ AI 심사 평균 (judge_fn 을 줄 때) |
| duplicate / passed | 같은 성취기준 안 5-gram 유사도 0.8 이상이면 중복 / 모든 기준 통과 |

- 사용법: `python scripts/apply_filters.py --inp raw.jsonl --out dialogues.jsonl [--judge]` (탈락 사유 통계와 수업 흐름 검사 포함).
- 기준값은 학년군마다 다르다: 1~2학년군 문장 20자 이하·쉬운 낱말 92% 이상, 3~4학년군 25자·90%, 5~6학년군 30자·88%.
- 어휘 목록 보강: `python scripts/vocab_tools.py oov --inp data/dialogues.jsonl`로 목록 밖 낱말을 뽑아 사람이 보고 `basic_words.txt`에 추가한다.

### AI 심사
- 루브릭 6항목(공감·격려, 구체물·비유, 단계 나눔, 오개념 대응, 눈높이, 안전·말투) 각 1~5점. 프롬프트는 `tutor/prompts.py`.
- 심사 모델은 환경 변수로 고르고, **데이터 생성 모델과 다른 계열**로 한다:
  `JUDGE_PROVIDER=openai|anthropic`, `JUDGE_MODEL`, `JUDGE_API_KEY`, (`JUDGE_BASE_URL`).
- 비교 채점(`Judge.compare`)은 순서를 바꿔 2번 부르고 모델 이름은 숨긴다. 응답은 `.cache/llm`에 저장한다.
- 사람 50건과의 일치도(정확 일치율, ±1 일치율, Spearman, QWK):
  ```bash
  python scripts/judge_agreement.py make --n 50 --with_ai
  python scripts/judge_agreement.py score --human results/human_scoring.csv --ai results/human_scoring_ai.json
  ```

## 원리 설명 (팀원 누구든 설명할 수 있게)
- **LoRA**: 원래 가중치 W는 얼리고, 옆에 작은 행렬 두 개(A: d×r, B: r×d, 최종 모델 r=64)를 붙여 W + BA로 쓴다. 학습하는 것은 A·B뿐이다.
  4B 모델에서 1% 안팎만 학습하므로 메모리가 적게 들고, 원래 수학 실력을 덜 망가뜨린다.
- **SFT**: 좋은 수업 대화를 보여 주고 "다음 선생님 말"을 따라 하게 한다. 손실은 선생님 토큰에만 건다.
- **DPO**: 같은 장면에서 좋은 말(chosen)과 나쁜 말(rejected, 예: 바로 정답)을 주고 좋은 말의 확률을 상대적으로 올린다.
  β는 SFT 모델에서 얼마나 멀어져도 되는지를 정한다. 보상 모델 없이 쌍만으로 학습한다.
- **평가**: 핵심은 "수업 뒤 아이가 새 문제를 맞혔나"(교정 성공률)다. 아이 역할은 오개념대로 틀리는 코드 학생이고,
  선생님이 핵심을 짚어야만 생각을 바꾼다. 같은 설정·같은 시드로 Base와 우리 모델을 비교한다.

## 아직 못 한 것
- 정식 AI 심사·AI 학생 평가: 다른 계열 LLM API 키 또는 학교 GPU 오픈 모델 서버가 필요하다(지금은 Claude 블라인드 견적).
- 사람 50건 채점 일치도(`judge_agreement.py`), 사람 학생 20회.
- 수업 속 수학 내용 오류: 계산식 검사로는 잘 안 잡힌다(반올림을 틀리게 가르친 수업이 있음, 보고서 4.7).
- DPO 다시: 쌍이 "빨리 진단 문제를 내라"는 신호를 담지 못하고, 강하게 학습할수록 언어가 섞인다(보고서 4.3·4.6).
