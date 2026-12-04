"""'문제_제시_없음' 실패 수업을 원인별로 나눠 세는 분석.
실행: PYTHONUTF8=1 python 문제제시없음_분석.py
"""
import json, re, collections as C

R = str(__import__('pathlib').Path(__file__).resolve().parents[2]) + '/'
E1 = R + 'results/exp1_r16/eval_runs/'
E2 = R + 'results/exp2_r64_2b/eval_runs/'
RUNS = {
    '4B Base':  E1 + '20261202_eval_base_prompt_code_code84',
    'r16 SFT':  E1 + '20261202_eval_sft_code_code84',
    'r16 DPO':  E1 + '20261202_eval_sft_dpo_code_code84',
    'r64 SFT':  E2 + '20261203_eval_sft_code_code84_r64',
    'r64 DPO':  E2 + '20261203_eval_sft_dpo_code_code84_r64',
    '2B Base':  E2 + '20261203_eval_base_prompt_code_code84_2b',
    '2B SFT':   E2 + '20261203_eval_sft_code_code84_2b',
    '2B DPO':   E2 + '20261203_eval_sft_dpo_code_code84_2b',
}
D = {k: [json.loads(l) for l in open(p + '/dialogues.jsonl', encoding='utf-8')] for k, p in RUNS.items()}
ND = '문제_제시_없음'

NUM = re.compile(r'\d+(?:\.\d+)?(?:/\d+)?')
def form(s):
    """문제 문장의 '모양': 숫자를 N으로, 조사 과/와 통일, 공백 제거."""
    s = NUM.sub('N', s)
    s = s.replace('와 ', '과 ').replace('□', 'B')
    return re.sub(r'\s+', '', s)

def core_form(q):
    # 원래 문제에서 숫자가 들어간 핵심 부분(예: 'N과N중더큰수', 'N×N/N', 'N÷N의몫을소수로')
    return form(q)

def teacher(r): return [m['content'] for m in r['messages'] if m['role'] == 'assistant']
def student(r): return [m['content'] for m in r['messages'] if m['role'] == 'user' and m['content'] != '[수업 시작]']

DONTKNOW = re.compile(r'모르|어떻게 해요')
def has_original_numbers(r):
    nums = NUM.findall(r['problem']['question'])
    return any(all(n in t for n in nums) for t in teacher(r))
def has_same_form(r):
    f = core_form(r['problem']['question'])
    return any(f in form(t) for t in teacher(r))
def max_repeat(r):
    qs = C.Counter()
    for t in teacher(r):
        for s in re.split(r'(?<=[.?!])\s+', t):
            if s.endswith('?'): qs[s] += 1
    return max(qs.values()) if qs else 0
def dk_ratio(r):
    st = student(r)
    return sum(bool(DONTKNOW.search(s)) for s in st) / max(1, len(st))

def stats(rows):
    n = len(rows)
    if not n: return {}
    return dict(
        n=n,
        same_form=100 * sum(has_same_form(r) for r in rows) / n,
        orig_nums=100 * sum(has_original_numbers(r) for r in rows) / n,
        dk=100 * sum(dk_ratio(r) for r in rows) / n,
        dk_half=100 * sum(dk_ratio(r) >= 0.5 for r in rows) / n,
        rep4=100 * sum(max_repeat(r) >= 4 for r in rows) / n,
    )

print('== 성공 vs 문제_제시_없음: 원래 문제와 같은 모양의 질문을 냈나 / 원래 숫자를 썼나 / 학생 "모르겠어요" 비율 / 같은 질문 4번 이상 반복')
print(f"{'run':8s} {'group':6s} {'n':>4s} {'같은모양':>7s} {'원래숫자':>7s} {'모름비율':>7s} {'모름≥50%':>8s} {'반복≥4':>7s}")
for k, rows in D.items():
    for g, sel in [('성공', lambda r: r['eval'].get('corrected')),
                   ('미노출', lambda r: r['eval'].get('failure_type') == ND)]:
        s = stats([r for r in rows if sel(r)])
        if s: print(f"{k:8s} {g:6s} {s['n']:4d} {s['same_form']:6.1f}% {s['orig_nums']:6.1f}% {s['dk']:6.1f}% {s['dk_half']:7.1f}% {s['rep4']:6.1f}%")

# 원인 분류 (훈련된 모델만)
def cause(r):
    if dk_ratio(r) >= 0.5: return 'A 학생이 계속 "모르겠어요" (질문을 못 알아들음)'
    if not has_same_form(r): return 'B 오개념이 나올 모양의 문제를 안 냄'
    return 'C 같은 모양 문제는 냈지만 오개념이 안 나옴'
print('\n== 원인 분류 (문제_제시_없음 수업)')
for k in ['r16 SFT', 'r16 DPO', 'r64 SFT', 'r64 DPO', '2B SFT', '2B DPO']:
    nd = [r for r in D[k] if r['eval'].get('failure_type') == ND]
    c = C.Counter(cause(r) for r in nd)
    print(k, len(nd), {kk: f'{v} ({100*v/len(nd):.0f}%)' for kk, v in sorted(c.items())})

print('\n== 오개념별 문제_제시_없음 횟수 (학습 모델 6개 합, 최대 6×(오개념당 수업 수))')
tot = C.Counter(); per = C.Counter(); name = {}
for k in ['r16 SFT', 'r16 DPO', 'r64 SFT', 'r64 DPO', '2B SFT', '2B DPO']:
    for r in D[k]:
        per[r['misconception_id']] += 1; name[r['misconception_id']] = r['standard_name']
        if r['eval'].get('failure_type') == ND: tot[r['misconception_id']] += 1
for m, v in tot.most_common(12):
    print(f'{v:3d}/{per[m]:3d} ({100*v/per[m]:3.0f}%)  {name[m]} | {m}')
print('한 번도 미노출이 없던 오개념 수:', sum(1 for m in per if tot[m] == 0), '/', len(per))

print('\n== 같은 오개념에서 성공/미노출이 갈린 경우: 같은 모양 문제 비율 (r64 SFT)')
rows = D['r64 SFT']
bym = C.defaultdict(list)
for r in rows: bym[r['misconception_id']].append(r)
mixed = [m for m, rs in bym.items() if any(x['eval'].get('corrected') for x in rs) and any(x['eval'].get('failure_type') == ND for x in rs)]
sf_s = [has_same_form(r) for m in mixed for r in bym[m] if r['eval'].get('corrected')]
sf_n = [has_same_form(r) for m in mixed for r in bym[m] if r['eval'].get('failure_type') == ND]
print(f'오개념 {len(mixed)}개: 성공 수업 같은모양 {100*sum(sf_s)/len(sf_s):.0f}% (n{len(sf_s)}) vs 미노출 수업 {100*sum(sf_n)/len(sf_n):.0f}% (n{len(sf_n)})')

print('\n== 같은 수업 id에서 r16 SFT 미노출 → r64 SFT 결과')
a = {r['id']: r for r in D['r16 SFT']}; b = {r['id']: r for r in D['r64 SFT']}
c = C.Counter(b[i]['eval'].get('failure_type') or '성공' for i in a if a[i]['eval'].get('failure_type') == ND)
print(dict(c))
print('== 같은 수업 id에서 r64 SFT → r64 DPO로 새로 미노출이 된 수업의 이전 결과')
d = {r['id']: r for r in D['r64 DPO']}
c = C.Counter(b[i]['eval'].get('failure_type') or '성공' for i in d if d[i]['eval'].get('failure_type') == ND and b[i]['eval'].get('failure_type') != ND)
print(dict(c))
print('== 6개 학습 모델 모두 미노출인 수업 수:',
      sum(1 for i in a if all({r['id']: r for r in D[k]}[i]['eval'].get('failure_type') == ND for k in ['r16 SFT', 'r16 DPO', 'r64 SFT', 'r64 DPO', '2B SFT', '2B DPO'])))
