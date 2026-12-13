"""Paired group-bootstrap for the preregistered gated-minus-ungated final regret."""
import argparse, csv, json
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('runs'); p.add_argument('--bootstrap',type=int,default=10000); p.add_argument('--seed',type=int,default=2026); a=p.parse_args()
with open(a.runs,newline='') as f: rows=list(csv.DictReader(f))
tasks=sorted({r['task_id'] for r in rows}); differences=[]
for task in tasks:
    pair={}
    for method in ('sft_gated','sft_ungated'):
        selected=[r for r in rows if r['task_id']==task and r['method']==method]
        pair[method]={r['seed']:float(r['regret']) for r in selected}
        if len(pair[method])!=len(selected): raise ValueError('Duplicate seed within task/method')
    if not pair['sft_gated'] or pair['sft_gated'].keys()!=pair['sft_ungated'].keys(): raise ValueError('Missing paired seeds')
    differences.append(np.mean([pair['sft_gated'][s]-pair['sft_ungated'][s] for s in pair['sft_gated']]))
if not differences: raise ValueError('No tasks')
rng=np.random.default_rng(a.seed); boot=[np.mean(rng.choice(differences,len(differences),replace=True)) for _ in range(a.bootstrap)]
print(json.dumps({'contrast':'gated minus ungated final regret; negative favors gating','groups':len(tasks),'difference':float(np.mean(differences)),'group_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist()},indent=2))
