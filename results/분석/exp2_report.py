import json,glob,os,collections as C
R = str(__import__('pathlib').Path(__file__).resolve().parents[2]) + '/'
B = R + 'results/exp2_r64_2b/eval_runs/'
for d in sorted(glob.glob(B+'2026120[23]_eval_*')):
    if not os.path.exists(d+'/summary.json'): print(os.path.basename(d),'RUNNING'); continue
    s=json.load(open(d+'/summary.json'))
    rows=[json.loads(l) for l in open(d+'/dialogues.jsonl')]
    band=C.defaultdict(list)
    for r in rows: band[r['grade_band']].append(bool(r['eval'].get('corrected')))
    ft=C.Counter(r['eval'].get('failure_type') or 'OK' for r in rows)
    print(os.path.basename(d)[14:],'n%d cr %.1f q %.1f calc %.1f early %.1f hard %.1f len %.1f safe %.1f t2c %.2f sec %d mem %.1f'%(s['n'],100*s['correction_rate'],100*s['question_ratio'],100*s['calc_error_rate'],100*s['early_answer_rate'],100*s['hard_word_ratio'],s['avg_sentence_len'],100*s['safety_ok_rate'],s['turns_to_correct'] or 0,s['elapsed_sec'],s.get('peak_gpu_mem_gb',0)))
    print('   band',{k:round(100*sum(v)/len(v),1) for k,v in sorted(band.items())},dict(ft))
for d in sorted(glob.glob(B+'*math_retention*')):
    if not os.path.exists(d+'/summary.json'): continue
    a=json.load(open(d+'/summary.json'))['accuracy']
    for m,v in a.items(): print(os.path.basename(d)[9:],m,'gen %.1f probe %.1f'%(100*v['overall'],100*v['probe_acc']),{k:round(v[k]*100) for k in v if not k.startswith('probe') and k not in('overall','answered_rate','acc_when_answered') and v[k]<0.8})
for d in sorted(glob.glob(R + 'results/exp2_r64_2b/train_runs/20261203_*')):
    if not os.path.exists(d+'/summary.json'): print(os.path.basename(d),"RUNNING"); continue
    s=json.load(open(d+'/summary.json')); print(os.path.basename(d),{k:(round(v,3) if isinstance(v,float) else v) for k,v in s.items() if any(x in k for x in ('loss','sec','mem','reward','acc','trainable','steps'))})
