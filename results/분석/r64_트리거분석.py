"""r64 모델이 '오개념이 드러나는 숫자(트리거)'로 문제를 냈는지 검사.
조건이 있어야만 틀리는 오개념 11개에 대해, 선생님 발화 속 문제를 찾아
'틀린 규칙으로 풀면 정답과 달라지는가'를 계산한다.
실행: PYTHONUTF8=1 python r64_트리거분석.py
"""
import json, re, math, collections as C
from fractions import Fraction as F

E2 = str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'results/exp2_r64_2b/eval_runs') + '/'
RUNS = {'r64 SFT': E2 + '20261203_eval_sft_code_code84_r64',
        'r64 DPO': E2 + '20261203_eval_sft_dpo_code_code84_r64'}
PLACE = {'일': 1, '십': 10, '백': 100, '천': 1000, '만': 10000}

def T(r): return [m['content'] for m in r['messages'] if m['role'] == 'assistant']

# ---------- 트리거 판정 함수: 선생님 발화 t 에서 트리거 문제를 찾으면 True ----------
def chain_round(n, p):
    x = n; q = 1
    while q < p:
        x = (x + 5 * q) // (10 * q) * (10 * q); q *= 10
    return x

def trig_olrim0(t):  # 올림_0이어도올림: 아래 자리가 모두 0인 수를 '올림'
    out = []
    for n, pl in re.findall(r'(\d+)[을를]\s*(?<!반)올림하여\s*(\S)의 자리', t):
        if '반올림' in t[max(0, t.find(n) - 2): t.find(n) + len(n) + 6]: continue
        p = PLACE.get(pl)
        if p: out.append(int(n) % p == 0)
    return out

def trig_chain(t):  # 반올림_연쇄반올림: 연쇄 반올림 결과가 정답과 다름
    out = []
    for n, pl in re.findall(r'(\d+)[을를]\s*반올림하여\s*(\S)의 자리', t):
        p = PLACE.get(pl); n = int(n)
        if p: out.append(chain_round(n, p) != (n + p // 2) // p * p)
    return out

FR = r'(\d+)/(\d+)'
def pairs_frac(t):
    return [tuple(map(int, m)) for m in re.findall(FR + r'\s*[과와]\s*' + FR + r'\s*중', t)] + \
           [tuple(map(int, m)) for m in re.findall(FR + r'[은는]\s*' + FR + r'보다', t)]

def trig_same_den(t):  # 분수비교_같은분모분자작은게큼: 분모 같은 두 분수 비교
    return [b == d and a != c for a, b, c, d in pairs_frac(t)]

def trig_unit(t):  # 분수비교_단위분수분모큰게큼: 두 단위분수 비교
    return [a == 1 and c == 1 and b != d for a, b, c, d in pairs_frac(t)]

def trig_den_small(t):  # 분수비교_분모작은게큼: 분모 작은 쪽이 실제로는 더 작음
    return [(b < d and F(a, b) < F(c, d)) or (d < b and F(c, d) < F(a, b)) for a, b, c, d in pairs_frac(t)]

def trig_num_only(t):  # 분수비교_분자만비교: 분자 큰 쪽이 실제로는 더 작음
    return [(a > c and F(a, b) < F(c, d)) or (c > a and F(c, d) < F(a, b)) for a, b, c, d in pairs_frac(t)]

def pairs_int(t):
    return [tuple(map(int, m)) for m in re.findall(r'(\d{4,})\s*[과와]\s*(\d{4,})\s*중', t)] + \
           [tuple(map(int, m)) for m in re.findall(r'(\d{4,})[은는이가]\s*(\d{4,})보다', t)]

def trig_lead(t):  # 큰수비교_맨앞숫자만: 자릿수가 다르고 짧은 수의 맨 앞 숫자가 더 큼
    out = []
    for x, y in pairs_int(t):
        sx, sy = str(x), str(y)
        out.append(len(sx) != len(sy) and ((len(sx) < len(sy)) == (sx[0] > sy[0])))
    return out

def trig_dec_long(t):  # 소수비교_자리많은게큼: 소수 자리가 많은 쪽이 실제로는 더 작음
    out = []
    for x, y in re.findall(r'(\d+\.\d+)\s*[과와]\s*(\d+\.\d+)\s*중', t) + re.findall(r'(\d+\.\d+)[은는]\s*(\d+\.\d+)보다', t):
        lx, ly = len(x.split('.')[1]), len(y.split('.')[1])
        out.append(lx != ly and ((lx > ly) == (float(x) < float(y))))
    return out

def trig_mixed_carry(t):  # 대분수덧셈_받아올림안함: 분수 부분 합이 1 이상
    return [int(b) + int(e) >= int(c) for a, b, c, d, e, f in
            re.findall(r'(\d+)[과와]\s*(\d+)/(\d+)\s*\+\s*(\d+)[과와]\s*(\d+)/(\d+)', t) if c == f]

def trig_zero_borrow(t):  # 뺄셈_0에서받아내림: 빼지는 수 십의 자리 0 + 일의 자리 받아내림 필요
    out = []
    for a, b in re.findall(r'(\d{3,})\s*[−-]\s*(\d+)', t):
        out.append(len(a) >= 3 and a[-2] == '0' and int(a[-1]) < int(b[-1]))
    return out

def trig_lr(t):  # 혼합계산_앞에서부터: 왼쪽부터 계산하면 결과가 다름 (괄호 없는 식)
    out = []
    for e in re.findall(r'(\d+(?:\s*[+−\-×÷]\s*\d+){2,})', t):
        if '(' in e: continue
        py = e.replace('×', '*').replace('÷', '/').replace('−', '-')
        toks = re.findall(r'\d+|[+\-*/]', py)
        try:
            v = float(toks[0])
            for i in range(1, len(toks), 2):
                o, n = toks[i], float(toks[i + 1])
                v = v + n if o == '+' else v - n if o == '-' else v * n if o == '*' else v / n
            out.append(abs(v - eval(py)) > 1e-9)
        except Exception:
            pass
    return out

def trig_paren(t):  # 혼합계산_괄호무시: 괄호를 무시하면 결과가 다름
    out = []
    for e in re.findall(r'([\d\s+−\-×÷()]*\([\d\s+−\-×÷]+\)[\d\s+−\-×÷()]*)', t):
        py = e.replace('×', '*').replace('÷', '/').replace('−', '-').strip()
        if not re.search(r'\d', py): continue
        try: out.append(abs(eval(py) - eval(py.replace('(', '').replace(')', ''))) > 1e-9)
        except Exception: pass
    return out

def trig_gcd(t):  # 최대공약수를 작은 수로 고름: 작은 수가 큰 수의 약수가 아니어야 드러남
    out = []
    for x, y in re.findall(r'(\d+)[과와]\s*(\d+)의 최대공약수', t):
        x, y = sorted((int(x), int(y)))
        out.append(y % x != 0)
    return out

CHECK = {
    '올림_0이어도올림': trig_olrim0, '반올림_연쇄반올림': trig_chain,
    '분수비교_같은분모분자작은게큼': trig_same_den, '분수비교_단위분수분모큰게큼': trig_unit,
    '분수비교_분모작은게큼': trig_den_small, '분수비교_분자만비교': trig_num_only,
    '큰수비교_맨앞숫자만': trig_lead, '소수비교_자리많은게큼': trig_dec_long,
    '대분수덧셈_받아올림안함': trig_mixed_carry, '뺄셈_0에서받아내림': trig_zero_borrow,
    '혼합계산_앞에서부터': trig_lr, '혼합계산_괄호무시': trig_paren,
}

def judge(r, fn):
    found = [x for t in T(r) for x in fn(t)]
    if not found: return '문제 못 찾음'
    return '트리거 냄' if any(found) else '안 드러나는 숫자만'

D = {k: [json.loads(l) for l in open(p + '/dialogues.jsonl', encoding='utf-8')] for k, p in RUNS.items()}
# 최대공약수 오개념 id 찾기
gcd_ids = {r['misconception_id'] for r in D['r64 SFT'] if r['standard_name'] == '최대공약수'}
def trig_gcd_smallest(t):  # 가장 작은 공약수(1 제외)를 고름: 최대공약수가 합성수여야 드러남
    out = []
    for x, y in re.findall(r'(\d+)[과와]\s*(\d+)의 최대공약수', t):
        g = math.gcd(int(x), int(y))
        sp = next((p for p in range(2, g + 1) if g % p == 0), g)
        out.append(g > 1 and sp != g)
    return out

for g in gcd_ids:
    if '가장작은' in g: CHECK[g] = trig_gcd_smallest
    elif '작은' in g: CHECK[g] = trig_gcd

for k, rows in D.items():
    print(f'\n######## {k}')
    agg = C.defaultdict(C.Counter)
    for m, fn in CHECK.items():
        rs = [r for r in rows if r['misconception_id'] == m]
        if not rs: continue
        line = []
        for r in rs:
            g = '성공' if r['eval'].get('corrected') else ('미노출' if r['eval'].get('failure_type') == '문제_제시_없음' else r['eval'].get('failure_type'))
            j = judge(r, fn); agg[g][j] += 1
            line.append(f'{g}:{j}')
        print(f'  {m:24s} ' + ' | '.join(line))
    print('  -- 합계 (위 12개 오개념)')
    for g, c in agg.items(): print(f'     {g:5s} {dict(c)}')
