# CLAUDE.md — 새 세션 인수인계

Claude Code가 세션을 시작할 때 자동으로 읽는 파일이다. 이전 세션(2026-11-24~26, 개인 Windows PC)에서
정한 것과 아직 남은 것을 적었다. 명령과 원리 설명은 `README.md`에 있으니 먼저 README를 훑는다.

## 이 프로젝트와 사용자
- 팀 프로젝트 **LLM-Math_Tutor**: 초등 수학 오개념을 질문으로 고쳐 주는 선생님 모델.
  Qwen3-4B 위에 LoRA로 SFT → DPO 한다. **모델을 처음부터 만드는 것이 아니다.**
- 사용자는 **역할 B(학습·평가 파이프라인)** 담당이다. 역할 A는 데이터(대화·DPO 쌍) 생성과 코드 학생 담당.
- 기획 문서 3개가 레포 루트에 있다(2026-11-27부터 git에 포함, 공개 저장소).
  - `파이프라인_역할.pdf`: B가 할 일 원문. `데이터_생성_역할.pdf`: A의 일과 데이터 형식 원문.
    `매쓰 튜터 with SLM.pdf`: 중간발표 자료(보완 근거).
  - 한글 추출은 `pdftotext`가 깨지므로 `pypdf`로 읽는다.
- 답은 **한국어**로, 쉬운 말로 한다. 커밋·푸시는 사용자가 요청할 때만 한다.
- 저장소: https://github.com/Seojw0108/math_tutor (main)

## 최종 상황 (2026-12-04)
- 최종 모델은 **Qwen3.5-4B + LoRA r64 SFT**(교정 성공률 74.1%, HF `KKJJHH/math-tutor-qwen3.5-4b-r64-sft`).
  숫자·대화 인용은 `QwenLearn_종합보고서.md`가 기준이다. 1차 기록은 `기본실험/`, 2차는 `QwenLearn/`·`실험2_리포트/`.
- 팀 분담(12/4): 발표는 A, PPT는 다른 팀원, 사용자는 **데모** 담당. 데모는 `발표자료/demo/`(README 참고).
  발표 때는 기록 재생 1~2개(추천 7.3 × 5, 67 + 25)를 트는 쪽으로 생각 중. Claude가 만든 PPT·`기말프로젝트개요.txt`는 git에 안 올림.
- 아래 "지금 상황 (2026-12-01)"과 "다음 할 일"은 그 전 기록이다.

## 지금 상황 (2026-12-01)
- 학교 GPU 서버(도커, RTX PRO 6000 96GB × 4 중 3장 사용)에서 A의 v5 심사 데이터(`JUDGE.zip`, 1,890건, 오개념 84개)로
  ① ~ ⑨를 한 바퀴 돌렸다. **결과는 `results/archive/v1_20261201_code8/report.ipynb`**(v1), 실행 기록·바꾼 것은 README "서버 실행 기록 (2026-12-01)".
  2026-12-02부터 새 결과는 `results/` 바로 아래(v2 노트북 `scripts/make_report.py`), 지난 것은 `results/archive/`.
  - 교정 성공률(코드 학생 93회): Base 0% / Base+프롬프트 38.7% / SFT 71.0% / SFT+DPO 65.6% (SFT↔DPO 차이 유의하지 않음).
  - 한 턴 평가(84개 오개념 744장면) 바로 정답: SFT 4.7% → SFT+DPO 2.7% (목표치 2.4%).
  - ⚠️ 계산 실력 손상(확률 비교 92.5% → 80.5% → 77.0%), 틀릴 때 아이 오개념 오답 쪽으로 기움.
  - ⑧ Raw 73.1% ≈ Filtered 71.0%, 데이터 25%는 28.0%.
  - ⚠️ 블라인드 심사(견적): 원래 수업 3.85 / Base+프롬프트 1.63 / SFT 2.75 / SFT+DPO 2.83. **SFT 수업 8개 중 7개에 수학 내용 오류**
    (calc_ok 는 `a○b=c` 식만 봐서 못 잡음) → 가장 큰 약점. 내용 정확성 지표·데이터 보강이 다음 과제.
- 사용자 결정(2026-12-01): JUDGE 데이터(최신)를 tutor_data보다 우선. 코드 학생이 8개 오개념만 되므로 평가를 두 경우로 나눔
  (경우 1 코드 학생 수업 전체 code8, 경우 2 `turn_eval.py` 한 턴). AI 심사는 API 없이 세션(에이전트) 블라인드 견적으로.
- 2026-12-02: A의 `데이터 생성_수와 연산.zip`으로 `tutor_data/` 교체 → **코드 학생 84개 오개념**. 대화는 JUDGE와 같고
  dpo.jsonl(3,896쌍)도 같은 종류의 쉬운 규칙 쌍. 코드 학생은 핵심 낱말만 들어도 교정됨(질문 없는 2턴 수업 87%).
  자세한 점검은 README "A의 수와 연산 묶음 반영". code8 결과는 옛 학생 기준이라 금요일에 code84로 다시 잰다.
- **서버 `/workspace`는 공용이라 작업 뒤 비웠다.** 남긴 것: `/workspace/trained_models/`(Qwen3-4B, sft·dpo·exp_* 어댑터).
  다시 시작하면 `server_setup.sh`부터 다시 하고(venv·env.sh 없음), 어댑터는 그 폴더에서 연결한다. GitHub·Claude 로그아웃함.
- 일정: 3주차 12/5~12/8(발표). 남은 것은 README "아직 못 한 것".

## 다음 할 일 (순서대로)
0. 서버 재실행(금요일 12/4): 경우 1을 새 코드 학생으로 84개 전체(`--n 378 --tag code84`) 다시 평가 →
   `make_report.py --since <날짜> --tag code84` → `results/report_summary.md`(요약) 쓰고 노트북 다시 만들기.
1. 수업 속 수학 내용 오류 줄이기: 내용 검사 지표(LLM 판정 또는 규칙) 추가, 오류 수업 걸러 재학습.
   결과를 A와 공유: SFT 학습 데이터에 일반 계산 문답 섞기(계산 실력 손상 대응) 논의.
2. 다른 계열 LLM(API 키 또는 학교 GPU 오픈 모델 서버)을 정하면: 정식 AI 심사(`--judge`), AI 학생 평가, SFT하위 DPO 쌍.
3. DPO 다시: 규칙 쌍이 너무 쉬움(손실 0.01↓). SFT하위 쌍을 섞고 β·lr 비교.
4. 사람 50건 채점 일치도, 사람 학생 20회, gradio 데모, HF 업로드.
5. `base_report.md` 기준값 제안은 아직 `THRESHOLDS`에 안 넣었다(지금 값: 1~2 20자·92%, 3~4 25자·90%, 5~6 30자·88%).

## A의 파일이 오면 결정 순서
0. `python scripts/inspect_data.py --inp <파일> --target_per_standard 30` 로 한 장 판단(`<파일>.check.md`).
   - 시범 100개(`data/dialogues_pilot100.jsonl`, 2026-11-30) 결과: 학습에 써도 됨. 누수 없음.
     떨어진 17개는 어휘 목록 빈틈·숫자 뒤 조사 오분석 탓이라 metrics.py·basic_words.txt·math_terms.tsv를 고쳤고,
     고친 뒤 100/100 통과. ⚠️ 수업 모양이 거의 같음(턴 9~11), 아이 말 단조로움, 실패 수업 0건, 심사 점수 없음.
   - 이 수정 때문에 A의 easy_words 값과 B 값이 다르다. A도 새 metrics.py로 다시 계산해야 한다.
   - 팀 결정(2026-11-29): **범위는 수와 연산 42개 성취기준만**(기준당 45개 생성, 통과 30개 이상 목표, 약 1,890개).
     전체 zip에 train/test 겹침이 있다고 함 → inspect_data.py로 확인 후 다시 나누기. AI 심사(`apply_filters.py --judge`)는
     B가 돌린다. 심사 모델은 생성 모델(Opus 5.5)과 다른 계열(GPT/Gemini 또는 학교 GPU 오픈 모델)로.
1. 샘플 50개 / 시범 100개 → `apply_filters.py` 로 filters 채우고 `.stats.json` 확인
   (어느 필터에서 많이 떨어지는지, 목록 밖 낱말 상위 → `vocab_tools.py`로 어휘 목록 보강).
2. 기준값을 A와 확정(너무 많이 떨어지면 기준 완화 vs 데이터 프롬프트 수정 중 결정).
3. 시범 100개로 `train_sft.py` 코드 점검(손실 하강, samples.jsonl 말투) → 본 학습은 split=train & passed=true.
4. SFT 응답을 `export_sft_responses.py`로 A에게 → A가 dpo.jsonl 생성 → `train_dpo.py`.
5. `run_eval.py`로 5개 모드(base, base_prompt, base_thinking, sft, sft_dpo) 같은 시드 평가 → `make_results.py`.

## 데이터 형식 (요약, 원문은 레포 루트의 데이터_생성_역할.pdf)
- dialogues.jsonl 한 줄 = 수업 1건:
  `id, standard("[4수01-03]"), standard_name, area, grade_band("1~2"|"3~4"|"5~6"), misconception_id,
  student_persona, problem{question, answer, wrong_answer, context}, messages[{role, content, (stage, response_type ...)}],
  post_check{question, answer}, split("train"|"val"|"test"), filters{...}`
  - messages의 메타데이터 칸은 학습 입력에서 지운다(`tutor/chat.py: clean_messages`).
  - 첫 user 턴은 `[수업 시작]`, system은 `tutor/prompts.py`의 `SYSTEM_TEMPLATE`.
- dpo.jsonl 한 줄: `prompt(messages 목록), chosen, rejected, rejected_type`.
- 평가용 `data/misconceptions.jsonl`(오개념 목록)과 A의 코드 학생 모듈도 A에게서 받는다.
  A의 코드는 레포 루트 `tutor_data/`에 둔다(A 코드가 `레포/data/`를 기준으로 파일을 찾고, `data/`는 git 제외라서).
  평가: `run_eval.py --student code --student_module tutor_data.student:CodeStudent` → `CodeStudentAdapter`가 감싼다.
- 예시는 `probe/base_probe.jsonl`.

## 고치기 전에 알아야 할 설계 결정 (코드만 봐서는 이유가 안 보이는 것)
- **마스킹을 직접 한다.** Qwen3 템플릿에 `{% generation %}`이 없어 TRL `assistant_only_loss`를 못 쓴다.
  모든 선생님 턴을 `<|im_start|>assistant\n<think>\n\n</think>\n\n{내용}<|im_end|>` 로 렌더링하고
  손실은 내용+`<|im_end|>`에만 건다. SFT·DPO·평가 추론이 **같은 렌더링**(`render_prompt`)을 써야 한다.
- **DPO**(TRL 1.14): 문자열 prompt/chosen/rejected를 받고 EOS는 TRL이 붙인다. base+SFT 병합 모델에
  새 LoRA를 붙이므로 기준 모델 = SFT 모델. `max_length`는 앞쪽을 남기고 자르므로 긴 쌍은 미리 걸러 낸다.
  margin이 안 오르면 lr 5e-6 → 5e-5 시도(configs/dpo.yaml 주석).
- **transformers 5.x**: `warmup_ratio`가 없어져 `runlog.warmup_kwargs`로 처리, `torch_dtype` 대신 `dtype=`.
- **easy_words**는 kiwipiepy 형태소 분석 기준. A도 `kiwipiepy==0.25.1`을 써야 값이 같다.
- **교정 성공률**: 사후 문제가 오개념으로도 맞힐 수 있는 문제면(`post_check_diagnostic=False`) 계산에서 뺀다.
  안 빼면 엉터리 선생님도 성공률이 나왔다.
- **AI 심사**는 6항목 루브릭, 둘 비교는 순서를 바꿔 두 번 묻는다. API는 환경 변수 `JUDGE_*`/`STUDENT_*`
  (openai 호환 / anthropic / dummy), 응답은 `.cache/llm`에 저장.
- `RuleStudent`는 A의 코드 학생 대신 쓰는 흉내다. 발표용 평가는 A의 모듈(`--student_module tutor_data.student:CodeStudent`)로 한다.
- 성취기준은 코드가 121개(고시 원문), 중간발표 자료는 125개(출판사본). 발표에서 하나로 맞춰야 한다.
- 실험 결과는 `eval.tag`로 구분한다(`run_eval.py --tag`). 같은 모드 여러 실험이 섞이지 않게.
- **DPO 쌍은 train 대화에서만** 만든다. 옛 A 코드는 test 대화도 써서 B가 막았고(2026-12-01), 2026-12-02 A의 새
  `tutor_data/dpo.py`는 기본이 `--splits train`이고 84개 오개념을 직접 다룬다(B의 `make_rejected_generic`은 없어짐).
- **계산 실력 유지는 생성 정답률만 보면 안 된다.** SFT 모델은 프롬프트가 없어도 답 대신 되묻는다. `math_retention.py`의
  `probe_acc`(정답·오개념 오답·근처 값 중 확률이 가장 높은 것이 정답인 비율)를 함께 본다.
- 코드 학생 평가의 93회는 같은 순서·같은 학생 성격·같은 시드라 모델끼리 **순번으로 짝지어 비교**할 수 있다(보고서의 부호 검정).
