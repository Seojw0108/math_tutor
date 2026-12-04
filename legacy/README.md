# legacy — Qwen3-4B 학습 파이프라인 (2026-11-24 ~ 12-02, B)

처음 기획(`파이프라인_역할.pdf`)대로 **Qwen3-4B**에 LoRA SFT → DPO 를 하던 B의 학습 코드와 그때 실험 기록이다.
최종 모델(Qwen3.5-4B)은 이 방식(렌더링·마스킹·초기 설정)을 Qwen3.5용으로 다시 짠 [`train/`](../train/README.md)으로 학습했다.
평가 코드(`tutor/`, `scripts/run_eval.py` 등)는 지금도 레포 맨 위의 것을 그대로 쓴다.

| 폴더 | 내용 |
|---|---|
| `scripts/` | `train_sft.py`, `train_dpo.py`, `check_masking.py`, `export_sft_responses.py`, `run_experiments.sh`, `make_results.py`, `download_model.py`, `check_env.py`, `server_setup.sh`, `smoke/` |
| `configs/` | `sft.yaml`, `dpo.yaml` (초기값 + 왜 그 값인지) |
| `runs/` | 2026-12-01 서버 실행 기록(옛 코드 학생 8개 판, Qwen3-4B): Base 측정, SFT·DPO, 평가, ⑧ 실험, 계산 실력 |

명령은 모두 **레포 맨 위에서** 실행한다(`python legacy/scripts/train_sft.py`). 학습 결과는 맨 위 `runs/`에 새로 쌓인다.

### ① 환경 준비
학교 GPU 서버(도커)에서는 유지되는 폴더에 clone한 뒤 `bash legacy/scripts/server_setup.sh --download` 한 번이면
점검·`env.sh`·venv·패키지·모델 다운로드까지 끝난다(스크립트 첫 부분 주석 참고). 직접 할 때는:
```bash
pip install -r requirements.txt
python legacy/scripts/download_model.py                  # -> models/Qwen3-4B (git 제외)
python legacy/scripts/check_env.py                       # GPU, VRAM, bf16, 메모리 어림, 판정
python legacy/scripts/check_masking.py --model models/Qwen3-4B
pytest -q
```
Qwen3 템플릿에 `{% generation %}`이 없어 손실 마스킹은 `tutor/chat.py`에서 직접 한다.
모든 선생님 턴에 빈 think 블록을 넣는 렌더링으로 학습·DPO·평가를 통일했고, `legacy/scripts/check_masking.py`가 이를 검사한다.

### ② Base 측정 (데이터 없이 바로)
```bash
python scripts/base_measure.py --model models/Qwen3-4B --n_samples 3 [--judge]
python scripts/base_report.py --gen runs/<날짜>_base_measure/generations.jsonl
```
- 장면 28개의 실패 패턴 5개(바로 정답, 어려운 낱말·문장 길이, 오개념 언급, 질문으로 끝남, 유행어 오반응)를
  Base / Base+프롬프트 / Base+thinking으로 잰다.
- `base_report.md`의 **필터 기준값 제안(전체 + 학년군별)** 을 A와 확정해 `tutor/metrics.py`의 `THRESHOLDS`·`THRESHOLDS_BY_BAND`에 넣는다.


### ⑥ SFT
```bash
# 시범 데이터로 코드 점검 (손실이 내려가고 말투가 선생님이 되는지, runs/.../samples.jsonl 확인)
python legacy/scripts/train_sft.py --set name=sft_check data_path=data/dialogues_pilot100.jsonl data_mode=raw train.epochs=5
# 본 학습: split=train & passed=true
python legacy/scripts/train_sft.py
```
- 초기값: LoRA 전체 선형층, r16/α32, lr 2e-4 cosine, warmup 3%, epoch 2, bf16, 최대 3072 토큰. `--set key=value`로 바꾸고 이유는 `why`에 적는다.
- `runs/{날짜}_{이름}/`에 config.yaml, log.jsonl(손실), summary.json(학습 설정, GPU, 학습 시간, 메모리, why), adapter/가 남는다.

### ⑦ DPO
```bash
python legacy/scripts/train_dpo.py --set sft_adapter=runs/<날짜>_sft/adapter
python legacy/scripts/export_sft_responses.py --sft_adapter runs/<날짜>_sft/adapter   # A에게: SFT하위 쌍 재료
```
- base에 SFT를 병합한 뒤 새 LoRA를 붙인다(기준 모델 = SFT 모델). β 0.1, lr 5e-6.
- `rewards/margins`가 오르지 않으면 lr을 5e-5로 올리고 이유를 기록한다(스크립트가 경고함).


### ⑧ 추가 실험 (최소 2개)
```bash
bash legacy/scripts/run_experiments.sh filter size     # ★ Raw vs Filtered, 데이터 25/50/100%
bash legacy/scripts/run_experiments.sh rank qlora      # 선택: LoRA rank 8/16/32, bf16 vs 4bit
```

### ⑨ 결과·데모
```bash
python scripts/check_code_student.py                       # 평가 전 코드 학생 점검 (GPU 불필요)
python legacy/scripts/make_results.py --evals "runs/*_eval_*_code_code84" --out results/code
python scripts/demo.py --sft_adapter <sft> --dpo_adapter <dpo> --compare_base [--share]
python scripts/push_adapter.py --adapter <dpo>/adapter --repo_id <계정>/<이름> --summary <dpo>/summary.json
```
- `make_results.py`: 맨 위 한 줄 **"교정 성공률 Base+프롬프트 → SFT+DPO (+%p)"**, 결과 표, 영역·학년군별 부록,
  정확성 × 눈높이 그래프, 교정 실패 유형, Base 대 SLM 대화 비교.
- 데모: 청중이 아이 역할을 하고 학년군을 바꿀 수 있다. Hugging Face 업로드는 기본이 비공개다.


## 규모와 시간 (2026-12-01 실측, NVIDIA RTX PRO 6000 Blackwell 96GB 1장, HF generate)
- 데이터: 대화 1건 평균 695토큰(최대 1,094). SFT 1,235건(+검증 38건) × 2 epoch = 156스텝.
- SFT LoRA(bf16, grad checkpointing, 유효 배치 16): **8.1분, GPU 메모리 12.1GB**. Raw 1,467건 9.5분, 25%(309건) 2.0분.
- DPO(3,309쌍, 1 epoch, 207스텝): **17.6분, 13.3GB**. 같은 토큰 수 SFT의 약 2배.
- ② Base 측정(28장면 × 3샘플 × 3모드): 4.6분.
- 코드 학생 평가 93수업(최대 12턴): SFT·SFT+DPO 2~3.5분, Base·Base+프롬프트 약 10~15분(응답이 길다),
  **Base+thinking은 턴당 약 4.7분**(생각 최대 2,048토큰)이라 1시간 가까이 걸린다.
- 한 턴 평가 744장면: SFT 약 4분. Base+thinking 약 40분.
- 4B는 GPU 1장에 여러 작업을 같이 올려도 된다(학습 ~16GB, 평가 ~10~25GB). 더 빠르게 하려면 vLLM(미설치)을 쓴다.


## 서버 실행 기록 (2026-12-01)

한 일 (모든 결과는 `legacy/runs/20261201_*` 에 config·log·summary 가 있고, 표·그래프 보고서(v1 노트북)는 정리하며 지웠다(커밋 `5bd419d`까지 있음)):
1. 환경: `legacy/scripts/server_setup.sh --download --persist /workspace` (venv·Qwen3-4B·env.sh). 테스트 16개 통과, `legacy/scripts/check_masking.py` OK.
2. 데이터: `JUDGE.zip`의 `dialogues_v5_judged.jsonl`(1,890건) → `data/dialogues.jsonl`. `inspect_data.py` 결과 누수 없음.
   filters 는 B의 `metrics.py`로 다시 계산했고(심사 기준 judge ≥ 3.5) A의 원래 값은 `filters_A` 칸에 남겼다.
   train 통과 1,273건(A 값으로는 1,458건), test 378건.
3. ② Base 측정 → `legacy/runs/20261201_base_measure/base_report.md`. Base+프롬프트도 아이가 틀린 직후 바로 정답 59.5%.
4. ⑥ SFT 본 학습(초기값 그대로) → `legacy/runs/20261201_sft`.
5. DPO 쌍: `python -m tutor_data.dpo` 가 확정 오개념 8개만 알아서 멈췄다 → **범용 규칙 추가**(나머지 76개는
   problem·post_check·steps 칸으로 rejected 생성), **test 대화는 쓰지 않게** 막음(원래 코드는 test 까지 써서 누수) → 3,411쌍.
6. ⑦ DPO(β 0.1, lr 5e-6) → `legacy/runs/20261201_dpo`. margin 이 바로 커져서(정확도 1.0) lr 5e-5 비교 실행은 중간에 멈췄다.
7. ⑤ 평가를 **두 경우**로 나눴다(A의 코드 학생이 오개념 8개만 재현하기 때문, 사용자 결정):
   - 경우 1: 코드 학생 수업 전체. 8개 오개념의 test 31건 × 3 = 93회 (`data/dialogues_code8.jsonl`, `--tag code8`).
   - 경우 2: `scripts/turn_eval.py`(새로 만듦) — 84개 오개념 test 378건을 아이 반응 직후에서 잘라 744장면, 다음 선생님 말 한 턴.
     데이터 속 원래 선생님 말(reference)을 목표치로 함께 잰다.
8. 계산 실력 유지(`math_retention.py`): 채점 버그 2개를 고치고(모든 문제에 '몫…나머지' 안내, 식을 다시 쓰면 첫 숫자를 답으로 읽음)
   **후보 답 확률 비교(probe_acc)** 와 답한 비율을 추가했다. SFT 모델은 프롬프트 없이도 답 대신 되묻기 때문이다.
9. ⑧ 실험: Raw / 데이터 25% / 50% (`/workspace/exp.sh`, 100%=Filtered=본 SFT 재사용).
10. ④ AI 심사: API 키가 없어 정식 심사 대신 `scripts/blind_judge_pack.py`로 블라인드 표본 32건을 Claude 에이전트가 채점(견적).
11. ⑨ 보고서: v1 노트북(정리하며 지움, 커밋 `5bd419d`까지 있음). `make_results.py`는 같은 tag 여러 모델일 때
    이름이 겹치던 것을 고쳤다(모델이 모두 다르면 모델 이름으로).

결과 요약: 교정 성공률(코드 학생 8개 오개념 93회) Base 0% / Base+프롬프트 38.7% / SFT 71.0% / SFT+DPO 65.6%. 블라인드 심사 견적에서 SFT 수업 8개 중 7개에 수학 내용 오류.

학습한 어댑터와 원본 모델은 서버 `/workspace/trained_models/`(공용 공간이라 나머지는 지움)에 있다:
`Qwen3-4B/`, `sft/adapter`, `dpo/adapter`, `exp_raw/`, `exp_frac025/`, `exp_frac05/` (+ 각 summary.json·config.yaml).
다시 쓰려면 레포를 clone 하고 `models/Qwen3-4B` 와 `legacy/runs/20261201_sft/adapter` 등을 그 위치로 연결(symlink)하면 된다.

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
