# LLM-Math_Tutor — B 파이프라인 (학습·평가)

`파이프라인_역할.pdf`의 B 담당 일 전체를 코드로 만든 것이다. A(데이터)가 만든 `dialogues.jsonl`·`dpo.jsonl`로
**Qwen3-4B에 LoRA를 붙여 학습(SFT → DPO)** 하고, **Base보다 나아졌는지 증명**한다.
모델을 처음부터 만들지 않는다. 공개된 Qwen3-4B는 그대로 두고 LoRA(전체의 1% 미만)만 학습한다.

- 범위: **수와 연산 42개 성취기준** (팀 결정 2026-11-29).
- 상태(2026-12-01): 학교 GPU 서버에서 A의 v5 심사 데이터(`JUDGE.zip`)로 ① ~ ⑨를 한 바퀴 돌렸다.
  첫 보고서(v1, 옛 코드 학생 8개): [`results/archive/v1_20261201_code8/report.ipynb`](results/archive/v1_20261201_code8/report.ipynb)
  (교정 성공률 Base+프롬프트 38.7% → SFT 71.0% / SFT+DPO 65.6%). 실행 기록과 바꾼 것은 아래 [서버 실행 기록](#서버-실행-기록-2026-12-01) 참고.
- 2026-12-02: A의 84개 오개념 코드 학생으로 교체. **새 보고서(v2): [`results/report.ipynb`](results/report.ipynb)**
  (`scripts/make_report.py`, 지금은 코드 학생 점검만 있고 서버 재실행 결과가 들어오면 채워진다). 지난 결과는 `results/archive/`.
- **최종(2026-12-03~04): Qwen3.5-4B + LoRA r64 SFT, 교정 성공률 Base+프롬프트 3.2% → 74.1%.**
  모든 숫자와 인용 대화는 [`QwenLearn_종합보고서.md`](QwenLearn_종합보고서.md)에 있다.
  모델: [KKJJHH/math-tutor-qwen3.5-4b-r64-sft](https://huggingface.co/KKJJHH/math-tutor-qwen3.5-4b-r64-sft).
  **학습 코드는 두 벌이다.** Qwen3-4B 실험(2026-12-01)은 이 레포 `scripts/train_sft.py`·`train_dpo.py`,
  최종 모델(Qwen3.5-4B 1·2차)은 이 레포 방식(렌더링·마스킹·초기 설정)을 Qwen3.5용으로 다시 짠 [`QwenLearn/`](QwenLearn/README.md)
  (`qwenlearn/`, `scripts/00~05_*.py`, 실행은 `exp1.sh`·`exp2.sh`). 평가는 둘 다 이 레포 `scripts/run_eval.py`.
  발표 데모(두 선생님 교실): [`발표자료/demo/`](발표자료/demo/README.md).

## 폴더

```
tutor/                 공용 코드
  metrics.py           ③ 지표 함수 (A에게 주는 파일. 필터 = 최종 평가 지표)
  chat.py              ① Qwen3 렌더링 + 선생님 말에만 손실 마스킹
  prompts.py           고정 system 템플릿, ④ AI 심사 루브릭, AI 학생 프롬프트
  judge.py             ④ AI 심사 (6항목, 비교 채점은 순서 바꿔 2번)
  students.py          ⑤ 학생: A 코드 학생 어댑터 / 코드 학생 대체(RuleStudent) / AI 학생 / 사람
  harness.py           ⑤ 평가 하네스 (수업 → 사후 문제 → 채점, 배치 생성)
  generation.py        평가 대상 5개 모델 불러오기 (Base, Base+프롬프트, Base+thinking, SFT, SFT+DPO)
  runlog.py            runs/{날짜}_{이름}/ 기록 (공고 요구 항목)
  resources/           성취기준, 초등 기본 어휘, 학년군별 수학 용어, 유행어·비속어·개인정보 목록
configs/sft.yaml, dpo.yaml   ⑥⑦ 초기값 + 왜 그 값인지(why)
probe/base_probe.jsonl       ② 손으로 만든 '아이가 틀린 직후' 장면 28개
scripts/                     실행 스크립트 (아래 순서)
tests/                       pytest
tutor_data/                  A의 코드(2026-12-02 수와 연산 묶음): 코드 학생 84개 오개념(student.py·harness_student.py),
                             오개념 원본(catalog.py), 문제 꼴(ops.py), 형식 검사(validate.py), DPO 규칙 쌍(dpo.py)
data/                        A의 데이터 (git 제외)

QwenLearn_종합보고서.md      최종 보고서: 1차(Qwen3.5-4B r16) + 2차(r64, 2B) 실험 결과·인용 대화 (발표 숫자의 출처)
QwenLearn 채점 노트.html     8개 모델 채점 결과를 한 장으로 본 웹페이지 (브라우저로 열기)
기본실험/                    1차 실험(2026-12-02, Qwen3.5-4B r16): 진행 기록·요약표·데모 test 문제 9개,
  원본_서버/                 서버에서 받아 온 원본 기록(평가 대화·학습 로그). 어댑터 폴더는 git 제외
QwenLearn/                   최종 모델 학습 코드(Qwen3.5-4B, 윤수님 작성, 2026-12-04 카톡 zip 그대로)와 2차 실험 기록
  qwenlearn/, scripts/       학습 코드: 00 환경 점검 → 01 데이터 → 02 템플릿 검사 → 03 SFT → 04 DPO → 05 답 비교
  exp1.sh, exp2.sh           1차(r16)·2차(r64, 2B) 실행 스크립트. 평가는 external/math_tutor(이 레포)로 돌림
  PLAN.md, 작업지시_CLAUDE.md   계획과 서버 작업 지시서. 데이터는 레포 JUDGE.zip, data/exclude_ids.txt만 포함
  configs/, logs/, runs/     설정, 2차 실험 로그, r64·2B 평가 대화
실험2_리포트/                2차 실험 결과 보고서와 추가 분석 스크립트(트리거 숫자·선생님 계산 오류 등)
발표자료/demo/               발표 데모: 원본 vs r64 SFT 수업 재생 웹페이지(index.html)와 GPU 직접 입력 서버
```

## 할 일 순서와 명령

GPU 서버에서 레포 루트 기준으로 실행한다.

### ① 환경 준비
학교 GPU 서버(도커)에서는 유지되는 폴더에 clone한 뒤 `bash scripts/server_setup.sh --download` 한 번이면
점검·`env.sh`·venv·패키지·모델 다운로드까지 끝난다(스크립트 첫 부분 주석 참고). 직접 할 때는:
```bash
pip install -r requirements.txt
python scripts/download_model.py                  # -> models/Qwen3-4B (git 제외)
python scripts/check_env.py                       # GPU, VRAM, bf16, 메모리 어림, 판정
python scripts/check_masking.py --model models/Qwen3-4B
pytest -q
```
Qwen3 템플릿에 `{% generation %}`이 없어 손실 마스킹은 `tutor/chat.py`에서 직접 한다.
모든 선생님 턴에 빈 think 블록을 넣는 렌더링으로 학습·DPO·평가를 통일했고, `check_masking.py`가 이를 검사한다.

### ② Base 측정 (데이터 없이 바로)
```bash
python scripts/base_measure.py --model models/Qwen3-4B --n_samples 3 [--judge]
python scripts/base_report.py --gen runs/<날짜>_base_measure/generations.jsonl
```
- 장면 28개의 실패 패턴 5개(바로 정답, 어려운 낱말·문장 길이, 오개념 언급, 질문으로 끝남, 유행어 오반응)를
  Base / Base+프롬프트 / Base+thinking으로 잰다.
- `base_report.md`의 **필터 기준값 제안(전체 + 학년군별)** 을 A와 확정해 `tutor/metrics.py`의 `THRESHOLDS`·`THRESHOLDS_BY_BAND`에 넣는다.

### ③ 지표 함수 `tutor/metrics.py` → A에게 전달
`compute_filters(대화 1건) -> filters` 결과는 `데이터_생성_역할.pdf`의 filters 칸과 같은 키다.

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

### ④ AI 심사
- 루브릭 6항목(공감·격려, 구체물·비유, 단계 나눔, 오개념 대응, 눈높이, 안전·말투) 각 1~5점. 프롬프트는 `tutor/prompts.py`.
- 심사 모델은 환경 변수로 고르고, **데이터 생성 모델과 다른 계열**로 한다:
  `JUDGE_PROVIDER=openai|anthropic`, `JUDGE_MODEL`, `JUDGE_API_KEY`, (`JUDGE_BASE_URL`).
- 비교 채점(`Judge.compare`)은 순서를 바꿔 2번 부르고 모델 이름은 숨긴다. 응답은 `.cache/llm`에 저장한다.
- 사람 50건과의 일치도(정확 일치율, ±1 일치율, Spearman, QWK):
  ```bash
  python scripts/judge_agreement.py make --n 50 --with_ai
  python scripts/judge_agreement.py score --human results/human_scoring.csv --ai results/human_scoring_ai.json
  ```

### ⑥ SFT
```bash
# 시범 데이터로 코드 점검 (손실이 내려가고 말투가 선생님이 되는지, runs/.../samples.jsonl 확인)
python scripts/train_sft.py --set name=sft_check data_path=data/dialogues_pilot100.jsonl data_mode=raw train.epochs=5
# 본 학습: split=train & passed=true
python scripts/train_sft.py
```
- 초기값: LoRA 전체 선형층, r16/α32, lr 2e-4 cosine, warmup 3%, epoch 2, bf16, 최대 3072 토큰. `--set key=value`로 바꾸고 이유는 `why`에 적는다.
- `runs/{날짜}_{이름}/`에 config.yaml, log.jsonl(손실), summary.json(학습 설정, GPU, 학습 시간, 메모리, why), adapter/가 남는다.

### ⑦ DPO
```bash
python scripts/train_dpo.py --set sft_adapter=runs/<날짜>_sft/adapter
python scripts/export_sft_responses.py --sft_adapter runs/<날짜>_sft/adapter   # A에게: SFT하위 쌍 재료
```
- base에 SFT를 병합한 뒤 새 LoRA를 붙인다(기준 모델 = SFT 모델). β 0.1, lr 5e-6.
- `rewards/margins`가 오르지 않으면 lr을 5e-5로 올리고 이유를 기록한다(스크립트가 경고함).

### ⑤ 평가 하네스 (같은 설정·같은 시드, split=test만)
```bash
S="--student code --student_module tutor_data.student:CodeStudent --n 300"
for m in base base_prompt base_thinking; do python scripts/run_eval.py --model_name $m $S; done
python scripts/run_eval.py --model_name sft     --sft_adapter <sft> $S
python scripts/run_eval.py --model_name sft_dpo --sft_adapter <sft> --dpo_adapter <dpo> $S
python scripts/run_eval.py --model_name sft_dpo ... --student llm --n 200 --judge     # AI 학생
python scripts/run_eval.py --model_name sft_dpo ... --student human --n 20           # 사람
python scripts/math_retention.py --models base,sft,sft_dpo --sft_adapter <sft> --dpo_adapter <dpo>
```
- 수업: 설정 → 선생님 ↔ 학생(최대 12턴) → 사후 문제 → 채점(교정 여부, 교정 턴 수, ③ 지표, ④ 점수).
- 사후 문제가 오개념을 가려내지 못하면(오개념대로 풀어도 맞는 숫자) 교정 성공률에서 뺀다(`사후문제_판별불가`).
- A의 `CodeStudent`는 `CodeStudentAdapter`가 자동으로 감싼다. `--student_module` 없이 `--student code`면 점검용 `RuleStudent`가 쓰인다.
- `math_retention.py`: LoRA 뒤에도 계산 실력이 유지되는지 본다.

### ⑧ 추가 실험 (최소 2개)
```bash
bash scripts/run_experiments.sh filter size     # ★ Raw vs Filtered, 데이터 25/50/100%
bash scripts/run_experiments.sh rank qlora      # 선택: LoRA rank 8/16/32, bf16 vs 4bit
```

### ⑨ 결과·데모
```bash
python scripts/check_code_student.py                       # 평가 전 코드 학생 점검 (GPU 불필요)
python scripts/make_results.py --evals "runs/*_eval_*_code_code84" --out results/code
python scripts/make_report.py --since <첫 실행 날짜> --tag code84   # 보고서 노트북 (results/report.ipynb)
jupyter nbconvert --to notebook --execute --inplace results/report.ipynb
python scripts/demo.py --sft_adapter <sft> --dpo_adapter <dpo> --compare_base [--share]
python scripts/push_adapter.py --adapter <dpo>/adapter --repo_id <계정>/<이름> --summary <dpo>/summary.json
```
- `make_results.py`: 맨 위 한 줄 **"교정 성공률 Base+프롬프트 → SFT+DPO (+%p)"**, 결과 표, 영역·학년군별 부록,
  정확성 × 눈높이 그래프, 교정 실패 유형, Base 대 SLM 대화 비교.
- `make_report.py`(v2): runs/ 를 **날짜(--since) 이후 + 평가 tag** 로 찾아 읽는다. 실행 이름이 바뀌어도, 일부만 있어도 만들어진다.
  추가 실험은 평가 tag 를 `code84_<실험>`, 학습 이름을 `<실험>`으로 두면 '추가 실험' 표에 모인다(`run_experiments.sh`가 그렇게 한다).
  맨 위 요약은 결과를 보고 `results/report_summary.md`에 써서 다시 돌린다.
- 데모: 청중이 아이 역할을 하고 학년군을 바꿀 수 있다. Hugging Face 업로드는 기본이 비공개다.



**A의 파일을 받으면 제일 먼저** 데이터 검사를 돌린다. 형식, 필터 재계산(A 값과 비교), train/test 누수,
다양성, 성취기준별 개수를 보고 ✅/⚠️/❌와 결론을 `<파일>.check.md`로 만든다.
```bash
python scripts/inspect_data.py --inp data/dialogues.jsonl --target_per_standard 30
```
A와 B 모두 같은 `metrics.py`·어휘 목록과 `kiwipiepy==0.25.1`을 써야 easy_words 값이 같다.

## 규모와 시간 (2026-12-01 실측, NVIDIA RTX PRO 6000 Blackwell 96GB 1장, HF generate)
- 데이터: 대화 1건 평균 695토큰(최대 1,094). SFT 1,235건(+검증 38건) × 2 epoch = 156스텝.
- SFT LoRA(bf16, grad checkpointing, 유효 배치 16): **8.1분, GPU 메모리 12.1GB**. Raw 1,467건 9.5분, 25%(309건) 2.0분.
- DPO(3,309쌍, 1 epoch, 207스텝): **17.6분, 13.3GB**. 같은 토큰 수 SFT의 약 2배.
- ② Base 측정(28장면 × 3샘플 × 3모드): 4.6분.
- 코드 학생 평가 93수업(최대 12턴): SFT·SFT+DPO 2~3.5분, Base·Base+프롬프트 약 10~15분(응답이 길다),
  **Base+thinking은 턴당 약 4.7분**(생각 최대 2,048토큰)이라 1시간 가까이 걸린다.
- 한 턴 평가 744장면: SFT 약 4분. Base+thinking 약 40분.
- 4B는 GPU 1장에 여러 작업을 같이 올려도 된다(학습 ~16GB, 평가 ~10~25GB). 더 빠르게 하려면 vLLM(미설치)을 쓴다.

## 원리 설명 (팀원 누구든 설명할 수 있게)
- **LoRA**: 원래 가중치 W는 얼리고, 옆에 작은 행렬 두 개(A: d×r, B: r×d, r=16)를 붙여 W + BA로 쓴다. 학습하는 것은 A·B뿐이다.
  4B 모델에서 약 3천만 개(1% 미만)만 학습하므로 메모리가 적게 들고, 원래 수학 실력을 덜 망가뜨린다.
- **SFT**: 좋은 수업 대화를 보여 주고 "다음 선생님 말"을 따라 하게 한다. 손실은 선생님 토큰에만 건다.
- **DPO**: 같은 장면에서 좋은 말(chosen)과 나쁜 말(rejected, 예: 바로 정답)을 주고 좋은 말의 확률을 상대적으로 올린다.
  β는 SFT 모델에서 얼마나 멀어져도 되는지를 정한다. 보상 모델 없이 쌍만으로 학습한다.
- **평가**: 핵심은 "수업 뒤 아이가 새 문제를 맞혔나"(교정 성공률)다. 아이 역할은 오개념대로 틀리는 코드 학생이고,
  선생님이 핵심을 짚어야만 생각을 바꾼다. 같은 설정·같은 시드로 Base와 우리 모델을 비교한다.

## 서버 실행 기록 (2026-12-01)

한 일 (모든 결과는 `runs/20261201_*` 에 config·log·summary 가 있고, 표·그래프는 `results/archive/v1_20261201_code8/report.ipynb`):
1. 환경: `server_setup.sh --download --persist /workspace` (venv·Qwen3-4B·env.sh). 테스트 16개 통과, `check_masking.py` OK.
2. 데이터: `JUDGE.zip`의 `dialogues_v5_judged.jsonl`(1,890건) → `data/dialogues.jsonl`. `inspect_data.py` 결과 누수 없음.
   filters 는 B의 `metrics.py`로 다시 계산했고(심사 기준 judge ≥ 3.5) A의 원래 값은 `filters_A` 칸에 남겼다.
   train 통과 1,273건(A 값으로는 1,458건), test 378건.
3. ② Base 측정 → `runs/20261201_base_measure/base_report.md`. Base+프롬프트도 아이가 틀린 직후 바로 정답 59.5%.
4. ⑥ SFT 본 학습(초기값 그대로) → `runs/20261201_sft`.
5. DPO 쌍: `python -m tutor_data.dpo` 가 확정 오개념 8개만 알아서 멈췄다 → **범용 규칙 추가**(나머지 76개는
   problem·post_check·steps 칸으로 rejected 생성), **test 대화는 쓰지 않게** 막음(원래 코드는 test 까지 써서 누수) → 3,411쌍.
6. ⑦ DPO(β 0.1, lr 5e-6) → `runs/20261201_dpo`. margin 이 바로 커져서(정확도 1.0) lr 5e-5 비교 실행은 중간에 멈췄다.
7. ⑤ 평가를 **두 경우**로 나눴다(A의 코드 학생이 오개념 8개만 재현하기 때문, 사용자 결정):
   - 경우 1: 코드 학생 수업 전체. 8개 오개념의 test 31건 × 3 = 93회 (`data/dialogues_code8.jsonl`, `--tag code8`).
   - 경우 2: `scripts/turn_eval.py`(새로 만듦) — 84개 오개념 test 378건을 아이 반응 직후에서 잘라 744장면, 다음 선생님 말 한 턴.
     데이터 속 원래 선생님 말(reference)을 목표치로 함께 잰다.
8. 계산 실력 유지(`math_retention.py`): 채점 버그 2개를 고치고(모든 문제에 '몫…나머지' 안내, 식을 다시 쓰면 첫 숫자를 답으로 읽음)
   **후보 답 확률 비교(probe_acc)** 와 답한 비율을 추가했다. SFT 모델은 프롬프트 없이도 답 대신 되묻기 때문이다.
9. ⑧ 실험: Raw / 데이터 25% / 50% (`/workspace/exp.sh`, 100%=Filtered=본 SFT 재사용).
10. ④ AI 심사: API 키가 없어 정식 심사 대신 `scripts/blind_judge_pack.py`로 블라인드 표본 32건을 Claude 에이전트가 채점(견적).
11. ⑨ 보고서: `scripts/archive/make_report_notebook_v1.py` → `results/archive/v1_20261201_code8/report.ipynb` (2026-12-02에 archive 로 옮김). `make_results.py`는 같은 tag 여러 모델일 때
    이름이 겹치던 것을 고쳤다(모델이 모두 다르면 모델 이름으로).

결과 요약은 `results/archive/v1_20261201_code8/report_summary.md`(노트북 맨 위와 같음).

학습한 어댑터와 원본 모델은 서버 `/workspace/trained_models/`(공용 공간이라 나머지는 지움)에 있다:
`Qwen3-4B/`, `sft/adapter`, `dpo/adapter`, `exp_raw/`, `exp_frac025/`, `exp_frac05/` (+ 각 summary.json·config.yaml).
다시 쓰려면 레포를 clone 하고 `models/Qwen3-4B` 와 `runs/20261201_sft/adapter` 등을 그 위치로 연결(symlink)하면 된다.

## A의 수와 연산 묶음 반영 (2026-12-02)

`데이터 생성_수와 연산.zip`(A, 파일 날짜 11/29)을 받아 `tutor_data/`를 통째로 바꿨다. 데이터 3개는 `data/`에 넣는다(git 제외).
서버에서도 zip을 풀어 `data/misconceptions.jsonl`을 꼭 넣는다(새 코드 학생이 이 파일을 읽는다).
- `dialogues.jsonl`: JUDGE 의 `dialogues_v5_judged.jsonl`과 id·대화·split·문제·사후 문제가 **모두 같다**(심사 점수만 `null`).
  서버에서 쓴 데이터와 같으므로 지금까지의 test 평가는 그대로 유효하다. 심사 점수로 거르려면 JUDGE 쪽 파일을 쓴다.
- `dpo.jsonl` 3,896쌍(train & A 필터 통과 1,458건에서, 84개 오개념). 서버의 3,411쌍과 같은 종류의 규칙 쌍이라
  **여전히 쉽다**: 질문없음·바로정답·오개념무시 rejected 에는 물음표가 없고(chosen 99~100%), 말투위반 rejected 는 문장 3개뿐.
- **코드 학생이 84개 오개념을 다룬다.** `--student_module tutor_data.student:CodeStudent`(B 어댑터)와
  `tutor_data.harness_student:HarnessStudent`(A 어댑터) 결과가 같다. test 378 설정 점검(하네스 `run_lessons`):

  | 선생님 | 교정 성공률 |
  |---|---|
  | 데이터 속 원래 선생님 말 | 100% |
  | 문제 내고 정답만 알려 줌 | 0% |
  | 문제 내고, 아이가 틀리면 fix_point 문장 + 정답 한 번 말하고 끝(질문 없음) | **87.0%** |

  가르치기 전 진단 문제에서 오개념 오답 재현 378/378. ⚠️ 아이가 한 번 틀린 뒤 핵심 낱말을 들으면 바로 '알겠다'가 되므로
  교정 성공률은 "핵심을 짚었나"만 잰다. 질문으로 가르치는지는 한 턴 평가(질문 비율·바로 정답)로 따로 본다.
- 형식 검사(`python -m tutor_data.validate ...`) 3개 모두 오류 0, pytest 16개 통과.
- 2026-12-01 code8 결과는 **옛 코드 학생**으로 잰 것이라, 새 학생으로 다시 재야 모델끼리 비교된다.
  84개 전체 평가: `--student code --student_module tutor_data.student:CodeStudent --n 378 --tag code84`.

## 아직 못 한 것
- 정식 AI 심사·AI 학생(경우 2를 수업 전체로): 다른 계열 LLM API 키 또는 학교 GPU 오픈 모델 서버가 필요하다.
- 사람 50건 채점 일치도(`judge_agreement.py`), 사람 학생 20회.
- SFT하위 DPO 쌍(`export_sft_responses.py`): 응답 고르기에 실제 AI 심사가 필요하다. 규칙 쌍만으로는 DPO 가 너무 쉽다.
- 경우 1(코드 학생 수업 전체)을 새 코드 학생으로 84개 오개념 전체 다시 평가(code84). 코드 학생은 2026-12-02에 받음.
- 계산 실력 손상 줄이기: SFT 데이터에 일반 계산 문답 섞기, LoRA rank/lr 낮추기, epoch 1 비교.
- `--engine vllm`, QLoRA(bitsandbytes), gradio 데모, Hugging Face 업로드.
