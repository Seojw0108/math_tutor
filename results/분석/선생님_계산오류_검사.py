"""선생님 발화 속 '단정한 계산'(예: '8 × 3은 24예요', '475를 반올림하여 백의 자리까지 나타내면 400')을
직접 계산해 틀린 것을 찾는다. 질문 문장(?로 끝남)은 뺀다.
실행: PYTHONUTF8=1 python 선생님_계산오류_검사.py [--show N]
"""
import json, re, sys, collections as C
from fractions import Fraction as F

E1 = str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'results/exp1_r16/eval_runs') + '/'
E2 = str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'results/exp2_r64_2b/eval_runs') + '/'
RUNS = {'r16 SFT': E1 + '20261202_eval_sft_code_code84', 'r16 DPO': E1 + '20261202_eval_sft_dpo_code_code84',
        'r64 SFT': E2 + '20261203_eval_sft_code_code84_r64', 'r64 DPO': E2 + '20261203_eval_sft_dpo_code_code84_r64'}
SHOW = int(sys.argv[sys.argv.index('--show') + 1]) if '--show' in sys.argv else 0
PLACE = {'일': 1, '십': 10, '백': 100, '천': 1000, '만': 10000}
N = r'\d+(?:\.\d+)?(?:/\d+)?'
ARITH = re.compile(rf'({N})\s*([+−\-×÷])\s*({N})\s*(?:은|는|=|이면|하면|를 하면|을 하면)\s*({N})(?![\d/.]|\s*[+−\-×÷]|\s*보다|\s*[과와]|\s*중|\s*씩)')
ROUND = re.compile(rf'(\d+)[을를]\s*(반올림|올림|버림)하여\s*(\S)의 자리까지\s*(?:나타내면|나타낸 수는)\s*(\d+)(?!\s*보다)')

def val(s): return F(s) if '/' in s else F(s)
def calc(a, o, b):
    a, b = val(a), val(b)
    return a + b if o == '+' else a - b if o in '−-' else a * b if o == '×' else (a / b if b else None)
def rnd(n, kind, p):
    if kind == '올림': return -(-n // p) * p
    if kind == '버림': return n // p * p
    return (n + p // 2) // p * p

def sentences(t): return [s for s in re.split(r'(?<=[.?!])\s+', t) if s and not s.rstrip().endswith('?')]

res = {}
for k, p in RUNS.items():
    rows = [json.loads(l) for l in open(p + '/dialogues.jsonl', encoding='utf-8')]
    n_claim = 0; errs = []
    for r in rows:
        for m in r['messages']:
            if m['role'] != 'assistant': continue
            for s in sentences(m['content']):
                if '아니라' in s or '라고 했' in s or '면 안' in s:  # 오답을 인용하거나 부정하는 문장은 뺌
                    continue
                for mt in ARITH.finditer(s):
                    st = mt.start()
                    if st > 0 and re.search(r'[+−\-×÷(]\s*$', s[:st]): continue  # 긴 식의 일부
                    a, o, b, c = mt.groups()
                    if o == '÷' and ('나머지' in s or '몫' in s): continue
                    v = calc(a, o, b)
                    if v is None: continue
                    n_claim += 1
                    if v != val(c): errs.append((r['id'], s.strip(), f'{a} {o} {b} = {float(v):g}'))
                for mt in ROUND.finditer(s):
                    n0, kind, pl, c = mt.groups(); pp = PLACE.get(pl)
                    if not pp: continue
                    n_claim += 1
                    v = rnd(int(n0), kind, pp)
                    if v != int(c): errs.append((r['id'], s.strip(), f'{kind} → {v}'))
    res[k] = (n_claim, errs)
    lessons = len({e[0] for e in errs})
    print(f'{k}: 단정한 계산 {n_claim}개 중 틀림 {len(errs)}개 ({100*len(errs)/max(1,n_claim):.1f}%), 틀린 말이 나온 수업 {lessons}/378')
    for e in errs[:SHOW]: print('    ', e[0], '|', e[1][:110], '| 실제:', e[2])
