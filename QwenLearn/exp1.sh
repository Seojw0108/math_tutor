#!/bin/bash
# 실험 1 (1차, 2026-12-02): Qwen3.5-4B, LoRA r16/α32, SFT → DPO(v6) → 평가.
# 서버에서는 명령을 하나씩 손으로 돌렸다. 이 파일은 서버 runs/*/config.yaml 에 남은 값으로 다시 묶은 것이다.
set -e
cd /workspace/QwenLearn
export CUDA_VISIBLE_DEVICES=${1:-0}
M=models/Qwen3.5-4B
python scripts/00_check_env.py --model $M
python scripts/01_prepare_data.py --tokenizer $M
python scripts/02_check_template.py --model $M
python scripts/03_train_sft.py --set name=sft                       # → runs/20261202_1229_sft
SFT=$(ls -td runs/*_sft | head -1)/adapter
python scripts/04_train_dpo.py --set name=dpo sft_adapter=$SFT      # → runs/20261202_1306_dpo
DPO=$(ls -td runs/*_dpo | head -1)/adapter

cd external/math_tutor        # B 레포(평가 하네스) + A 의 tutor_data(코드 학생 84개 판)
W=/workspace/QwenLearn
C="--model $W/$M --student code --student_module tutor_data.student:CodeStudent --n 378 --max_turns 12 --seed 0 --batch_size 64 --tag code84"
python scripts/run_eval.py --model_name base_prompt $C
python scripts/run_eval.py --model_name sft --sft_adapter $W/$SFT $C
python scripts/run_eval.py --model_name sft_dpo --sft_adapter $W/$SFT --dpo_adapter $W/$DPO $C
python scripts/math_retention.py --model $W/$M --sft_adapter $W/$SFT --dpo_adapter $W/$DPO --n 200 --batch_size 32
