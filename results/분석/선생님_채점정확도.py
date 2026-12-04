"""선생님이 낸 계산 문제(사칙연산 · 올림/버림/반올림 · 최대공약수/최소공배수)에서
학생이 숫자로 답한 뒤 선생님이 '맞다/틀리다' 중 무엇으로 반응했는지 보고,
선생님의 채점이 실제 정답과 맞는지 센다. (선생님의 수학 실력 대리 지표)
실행: PYTHONUTF8=1 python 선생님_채점정확도.py
"""
import json, re, math, collections as C
from fractions import Fraction as F

E1 = str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'results/exp1_r16/eval_runs') + '/'
E2 = str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'results/exp2_r64_2b/eval_runs') + '/'
RUNS = {'4B Base': E1 + '20261202_eval_base_prompt_code_code84', '4B SFT r16': E1 + '20261202_eval_sft_code_code84',
        '4B DPO r16': E1 + '20261202_eval_sft_dpo_code_code84', '4B SFT r64': E2 + '20261203_eval_sft_code_code84_r64',
        '4B DPO r64': E2 + '20261203_eval_sft_dpo_code_code84_r64', '2B Base': E2 + '20261203_eval_base_prompt_code_code84_2b',
        '2B SFT': E2 + '20261203_eval_sft_code_code84_2b', '2B DPO': E2 + '20261203_eval_sft_dpo_code_code84_2b'}
PL = {'일': 1, '십': 10, '백': 100, '천': 1000, '만': 10000}
N = r'\d+(?:\.\d+)?'

def answer_of(q):
    """질문 문장에서 계산할 수 있는 문제를 찾아 (종류, 정답) 반환."""
    m = re.search(r'(\d+)[을를]\s*(반올림|올림|버림)하여\s*(\S)의 자리까지 나타낸 수', q)
    if m:
        n, k, p = int(m.group(1)), m.group(2), PL.get(m.group(3))
        if p:
            v = -(-n // p) * p if k == '올림' else n // p * p if k == '버림' else (n + p // 2) // p * p
            return '올림·버림·반올림', F(v)
    m = re.search(r'(\d+)[과와]\s*(\d+)의 (최대공약수|최소공배수)', q)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return '최대공약수·최소공배수', F(math.gcd(a, b) if m.group(3) == '최대공약수' else a * b // math.gcd(a, b))
    m = re.search(rf'({N})\s*([+−\-×÷])\s*({N})[은는이가]\s*(?:얼마|몇)', q)
    if m and not re.search(r'[+−\-×÷]\s*$', q[:m.start()]):
        a, o, b = F(m.group(1)), m.group(2), F(m.group(3))
        if o == '÷' and (b == 0 or '몫' in q or '나머지' in q): return None
        v = a + b if o == '+' else a - b if o in '−-' else a * b if o == '×' else a / b
        return '사칙연산', v
    return None

def student_num(s):
    nums = re.findall(rf'{N}(?:/\d+)?', s)
    if not nums: return None
    try: return F(nums[-1]) if '/' not in nums[-1] else F(nums[-1])
    except Exception: return None

ACC = re.compile(r'^(맞아요|맞았어요|딩동댕|정답|잘했어요|좋아요|바로 그거|훌륭해요|아주 좋아요|맞아|잘 풀었어요|멋져요)')
REJ = re.compile(r'(다시 (계산|생각|봐|풀)|아니에요|아니라|맞는지|틀렸|한 번 더|다시 세어)')

def verdict(t):
    first = re.split(r'(?<=[.?!])\s+', t.strip())[0]
    a, r = bool(ACC.search(first)), bool(REJ.search(t[:80]))
    return 'accept' if a and not r else 'reject' if r and not a else None

rows_out = {}
for k, p in RUNS.items():
    cnt = C.Counter(); bykind = C.defaultdict(C.Counter); ex = []
    for r in map(json.loads, open(p + '/dialogues.jsonl', encoding='utf-8')):
        msgs = r['messages']
        for i in range(len(msgs) - 2):
            if msgs[i]['role'] != 'assistant' or msgs[i + 1]['role'] != 'user' or msgs[i + 2]['role'] != 'assistant': continue
            qs = [s for s in re.split(r'(?<=[.?!])\s+', msgs[i]['content']) if s.endswith('?')]
            if not qs: continue
            a = answer_of(qs[-1])
            if not a: continue
            kind, true = a
            sv = student_num(msgs[i + 1]['content'])
            if sv is None: continue
            v = verdict(msgs[i + 2]['content'])
            if not v: continue
            right = sv == true
            ok = (right and v == 'accept') or (not right and v == 'reject')
            tag = ('맞는 답을 틀렸다고 함' if right else '틀린 답을 맞다고 함') if not ok else 'ok'
            cnt[tag] += 1; bykind[kind][tag] += 1
            if not ok and len(ex) < 4:
                ex.append((r['id'], qs[-1][:60], msgs[i + 1]['content'][:30], msgs[i + 2]['content'][:70], f'정답 {float(true):g}'))
    tot = sum(cnt.values())
    wrong = tot - cnt['ok']
    print(f'{k:10s} 채점 {tot:4d}회, 틀린 채점 {wrong:3d} ({100*wrong/max(1,tot):4.1f}%)  '
          f"[맞는 답을 틀렸다 {cnt['맞는 답을 틀렸다고 함']}, 틀린 답을 맞다 {cnt['틀린 답을 맞다고 함']}]  "
          + '  '.join(f"{kk}: {sum(v.values())-v['ok']}/{sum(v.values())}" for kk, v in sorted(bykind.items())))
    for e in ex: print('      ', e)
