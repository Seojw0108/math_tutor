import json, os, collections as C, math, re
R = str(__import__('pathlib').Path(__file__).resolve().parents[2]) + '/'
E1 = R + 'results/exp1_r16/eval_runs/'
E2 = R + 'results/exp2_r64_2b/eval_runs/'
RUNS = {
    '4B Base+P':     E1 + '20261202_eval_base_prompt_code_code84',
    '4B SFT r16':    E1 + '20261202_eval_sft_code_code84',
    '4B DPO r16':    E1 + '20261202_eval_sft_dpo_code_code84',
    '4B SFT r64':    E2 + '20261203_eval_sft_code_code84_r64',
    '4B DPO r64':    E2 + '20261203_eval_sft_dpo_code_code84_r64',
    '2B Base+P':     E2 + '20261203_eval_base_prompt_code_code84_2b',
    '2B SFT r16':    E2 + '20261203_eval_sft_code_code84_2b',
    '2B DPO r16':    E2 + '20261203_eval_sft_dpo_code_code84_2b',
}
D = {}
for k, p in RUNS.items():
    D[k] = {r['id']: r for r in map(json.loads, open(p + '/dialogues.jsonl', encoding='utf-8'))}
ids = set(D['4B SFT r16'])
print('same id set across runs:', all(set(v) == ids for v in D.values()), len(ids))
# also same problem per id?
same_prob = all(D[k][i]['problem'] == D['4B SFT r16'][i]['problem'] for k in D for i in ids)
print('same problem per id:', same_prob)

def ok(k, i): return bool(D[k][i]['eval'].get('corrected'))

def mcnemar(a, b):
    b01 = sum(1 for i in ids if not ok(a, i) and ok(b, i))
    b10 = sum(1 for i in ids if ok(a, i) and not ok(b, i))
    n = b01 + b10
    # exact two-sided binomial
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return b01, b10, p

print('\n== paired comparisons (new success / new failure / exact McNemar p)')
for a, b in [('4B SFT r16', '4B SFT r64'), ('4B DPO r16', '4B DPO r64'),
             ('4B SFT r16', '4B DPO r16'), ('4B SFT r64', '4B DPO r64'),
             ('2B SFT r16', '2B DPO r16'), ('2B SFT r16', '4B SFT r16'),
             ('2B DPO r16', '4B DPO r16')]:
    b01, b10, p = mcnemar(a, b)
    ca = sum(ok(a, i) for i in ids); cb = sum(ok(b, i) for i in ids)
    print(f'{a:11s} -> {b:11s}: {ca}->{cb}  +{b01} -{b10}  p={p:.2g}')

# Wilson CI
def wilson(x, n, z=1.96):
    p = x / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return 100*(c-h)/d, 100*(c+h)/d
print('\n== correction rate 95% CI')
for k in D:
    x = sum(ok(k, i) for i in ids); lo, hi = wilson(x, len(ids))
    print(f'{k:11s} {100*x/len(ids):5.1f}%  [{lo:.1f}, {hi:.1f}]')

print('\n== per standard (successes /9), models: 4B SFT r16, 4B DPO r16, 4B SFT r64, 4B DPO r64, 2B SFT, 2B DPO')
cols = ['4B SFT r16', '4B DPO r16', '4B SFT r64', '4B DPO r64', '2B SFT r16', '2B DPO r16']
st = C.defaultdict(lambda: C.defaultdict(int)); nm = {}; cnt = C.Counter()
for i in ids:
    r = D['4B SFT r16'][i]; s = r['standard']; nm[s] = r['standard_name']; cnt[s] += 1
    for k in cols: st[s][k] += ok(k, i)
rows = sorted(st, key=lambda s: st[s]['4B DPO r64'])
for s in rows:
    print(f"{s:12s} {nm[s][:14]:14s} n{cnt[s]} " + ' '.join(f"{st[s][k]:2d}" for k in cols))
zero = [s for s in st if all(st[s][k] <= 1 for k in cols)]
print('always <=1/9 across all trained models:', [(s, nm[s]) for s in zero])

print('\n== failure detail for r64 non-diagnostic: teacher_turns dist')
for k in ['4B SFT r16', '4B DPO r16', '4B SFT r64', '4B DPO r64', '2B SFT r16', '2B DPO r16']:
    nd = [D[k][i] for i in ids if D[k][i]['eval'].get('failure_type') == '문제_제시_없음']
    tt = C.Counter(r['eval']['teacher_turns'] for r in nd)
    sm = C.Counter(r['eval'].get('showed_misconception') for r in nd)
    print(k, len(nd), 'turns', dict(sorted(tt.items())), 'showed_misc', dict(sm))

# Template question frequency in teacher turns
print('\n== generic "이유" questions share of teacher turns, and avg teacher chars')
PAT = re.compile(r'(이유|어떻게 생각|왜 그렇게)')
for k in D:
    tt = [m['content'] for i in ids for m in D[k][i].get('dialogue', D[k][i]['messages']) if m['role'] == 'assistant']
    gen = sum(1 for t in tt if PAT.search(t))
    print(f'{k:11s} turns {len(tt):5d}  generic {100*gen/len(tt):5.1f}%  avg chars {sum(map(len,tt))/len(tt):5.1f}  distinct-ratio {len(set(tt))/len(tt):.2f}')
