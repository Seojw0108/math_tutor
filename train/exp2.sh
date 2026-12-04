#!/bin/bash
# 실험 2: bash exp2.sh A <GPU> (4B, LoRA r64/a128) | bash exp2.sh B <GPU> (Qwen3.5-2B, r16/a32)
# 1차와 같은 데이터·학습 설정·평가(test 378, 코드 학생 84, seed 0, batch 64). 바꾸는 것은 한 가지뿐.
set -e
cd /workspace/QwenLearn
EXP=$1; export CUDA_VISIBLE_DEVICES=$2
if [ "$EXP" = A ]; then
  M=models/Qwen3.5-4B; SET="lora.r=64 lora.alpha=128"; TAG=r64; NAME=4b_r64; WHY="실험 A: 1차와 같고 LoRA 랭크만 4배(r64/a128)"
else
  M=models/Qwen3.5-2B; SET=""; TAG=2b; NAME=2b; WHY="실험 B: 1차와 같고 모델만 Qwen3.5-2B"
  [ -f $M/config.json ] || hf download Qwen/Qwen3.5-2B --local-dir $M
  python scripts/02_check_template.py --model $M
fi
echo "== $(date) SFT 시작 ($EXP, GPU $2)"
python scripts/03_train_sft.py --set name=sft_$NAME model_path=$M $SET "why=$WHY"
SFT=$(ls -td runs/*_sft_$NAME | head -1)/adapter
echo "== $(date) DPO 시작 (SFT=$SFT)"
python scripts/04_train_dpo.py --set name=dpo_$NAME model_path=$M $SET sft_adapter=$SFT "why=$WHY"
DPO=$(ls -td runs/*_dpo_$NAME | head -1)/adapter
cd external/math_tutor
W=/workspace/QwenLearn
C="--model $W/$M --student code --student_module tutor_data.student:CodeStudent --n 378 --max_turns 12 --seed 0 --batch_size 64 --tag code84_$TAG"
echo "== $(date) 평가 SFT"
python scripts/run_eval.py --model_name sft --sft_adapter $W/$SFT $C
echo "== $(date) 평가 SFT+DPO"
python scripts/run_eval.py --model_name sft_dpo --sft_adapter $W/$SFT --dpo_adapter $W/$DPO $C
echo "== $(date) 계산 실력"
flock /tmp/qwen_retention.lock bash -c "python scripts/math_retention.py --model $W/$M --sft_adapter $W/$SFT --dpo_adapter $W/$DPO --n 200 --batch_size 32 && d=\$(ls -td runs/*_math_retention | head -1) && mv \$d \${d}_$TAG"
if [ "$EXP" = B ]; then
  echo "== $(date) 평가 Base+프롬프트 (2B)"
  python scripts/run_eval.py --model_name base_prompt $C
fi
echo "== $(date) 끝 ($EXP)"
