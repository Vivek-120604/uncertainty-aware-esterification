"""Finite-pool benchmark primitives. Synthetic values are not chemical measurements."""
from __future__ import annotations
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.neighbors import NearestNeighbors

FEATURES = ['temperature_c', 'molar_ratio', 'time_h', 'task_descriptor']
SCALES = np.array([100., 5., 10., 1.])
REQUIRED = ['source_id','source_uri','study_group','task_id','candidate_id','reaction_type', 'temperature_c','molar_ratio','time_h','task_descriptor','yield_fraction','split']

def read_rows(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))

def write_rows(path, rows, fields=None):
    rows = list(rows)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None: raise ValueError('No rows')
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def validate(rows):
    if not rows: raise ValueError('Empty data')
    group_splits, group_tasks, tasks, ids = {}, {}, {}, set()
    for row in rows:
        if any(not str(row.get(k, '')).strip() for k in REQUIRED): raise ValueError('Missing required field')
        if row['split'] not in ('train','validation','test'): raise ValueError('Invalid split')
        if row['reaction_type'] not in ('chemical','enzymatic'): raise ValueError('Invalid reaction type')
        if row['reaction_type'] == 'enzymatic' and not row.get('enzyme', '').strip(): raise ValueError('Enzymatic records require enzyme')
        group = row['study_group']; split = row['split']; task = row['task_id']
        if group in group_splits and group_splits[group] != split: raise ValueError('Study group leakage')
        group_splits[group] = split
        if group in group_tasks and group_tasks[group] != task: raise ValueError('Each study group must have exactly one task')
        group_tasks[group] = task
        ident = (group, split, row['reaction_type'], str(row['task_descriptor']))
        if task in tasks and tasks[task] != ident: raise ValueError('Inconsistent task metadata')
        tasks[task] = ident
        key = (task, row['candidate_id'])
        if key in ids: raise ValueError('Duplicate candidate ID in task')
        ids.add(key)
        vals = [float(row[k]) for k in FEATURES] + [float(row['yield_fraction'])]
        if not np.isfinite(vals).all() or not 0 <= vals[-1] <= 1: raise ValueError('Invalid numeric value or yield')
        if float(row['molar_ratio']) <= 0 or float(row['time_h']) <= 0: raise ValueError('Nonpositive ratio/time')
    return rows

def features(rows): return np.array([[float(r[k]) for k in FEATURES] for r in rows]) / SCALES

def generate(seed=42, n_per_split=8):
    rng = np.random.default_rng(seed); rows = []
    # The hidden optimum is an arbitrary mathematical function, not a kinetic model.
    for split in ('train','validation','test'):
        for i in range(n_per_split):
            descriptor = float(rng.uniform(.1,.9)); task = f'{split}-{i:02d}'
            temp_opt = 42 + 45 * descriptor + rng.normal(0, 3)
            ratio_opt = 1.5 + 2.2 * descriptor + rng.normal(0, .15)
            time_opt = 3 + 3 * (1-descriptor) + rng.normal(0, .25)
            for j, (t, ratio, hours) in enumerate(( (t,r,h) for t in (35,50,65,80) for r in (1,2,3,4) for h in (2,4,6,8) )):
                y = .12 + .8 * math.exp(-((t-temp_opt)/25)**2 - ((ratio-ratio_opt)/1.8)**2 - ((hours-time_opt)/4)**2)
                rows.append(dict(source_id='synthetic-v1',source_uri='generated:synthetic-v1',study_group=task,task_id=task,candidate_id=f'{j:03d}',reaction_type='chemical',enzyme='',temperature_c=t,molar_ratio=ratio,time_h=hours,task_descriptor=round(descriptor,6),yield_fraction=round(y,6),split=split))
    return validate(rows)

def dummy_predictions(rows, seed=123):
    # Deliberately imperfect demonstrator, uses no observed yields; never call this an LLM.
    rng = np.random.default_rng(seed); result=[]
    for r in rows:
        d = float(r['task_descriptor']); t=float(r['temperature_c']); a=float(r['molar_ratio']); h=float(r['time_h'])
        mu=.12+.72*math.exp(-((t-(42+45*d))/29)**2-((a-(1.5+2.2*d))/2)**2-((h-(6-3*d))/4.5)**2)
        samples = np.clip(rng.normal(mu, .04 + .03*abs(d-.5), 5),0,1)
        result.append(dict(task_id=r['task_id'],candidate_id=r['candidate_id'],mean=float(np.mean(samples)),spread=float(np.std(samples,ddof=1))))
    return result

def attach(rows, predictions):
    lookup={}
    for p in predictions:
        key=(p['task_id'],p['candidate_id'])
        if key in lookup: raise ValueError('Duplicate prediction')
        m,s=float(p['mean']),float(p['spread'])
        if not np.isfinite([m,s]).all() or not 0<=m<=1 or s<0: raise ValueError('Invalid prediction')
        lookup[key]=(m,s)
    missing=[(r['task_id'],r['candidate_id']) for r in rows if (r['task_id'],r['candidate_id']) not in lookup]
    if missing: raise ValueError(f'Missing predictions, e.g. {missing[0]}')
    return np.array([lookup[(r['task_id'],r['candidate_id'])] for r in rows])

def conformal_quantile(values, alpha):
    vals=np.sort(np.asarray(values,float)); n=len(vals)
    if not n or not 0<alpha<1: raise ValueError('Need validation samples and 0 < alpha < 1')
    k=math.ceil((n+1)*(1-alpha))
    return float(vals[k-1]) if k<=n else float('inf')

def calibrate(train, val, predictions, alpha=.1, ood_quantile=.95):
    # Group-level maximum normalized residual: conservative simultaneous calibration per task.
    p=attach(val,predictions); y=np.array([float(r['yield_fraction']) for r in val]); scale=np.maximum(p[:,1],.03)
    residual=np.abs(y-p[:,0])/scale
    task_scores=[max(residual[[i for i,r in enumerate(val) if r['task_id']==task]]) for task in sorted({r['task_id'] for r in val})]
    trainx=features(train); distances=NearestNeighbors(n_neighbors=1).fit(trainx).kneighbors(features(val))[0][:,0]
    return {'alpha':alpha,'residual_multiplier':conformal_quantile(task_scores,alpha),'ood_threshold':float(np.quantile(distances,ood_quantile)), 'ood_quantile':ood_quantile, 'validation_tasks':len(task_scores)}

def bo_scores(x, observed, values):
    kernel=ConstantKernel(1.0, constant_value_bounds='fixed')*Matern(length_scale=np.ones(x.shape[1])*.35, length_scale_bounds='fixed',nu=2.5)+WhiteKernel(noise_level=1e-5,noise_level_bounds='fixed')
    gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,optimizer=None,alpha=1e-6).fit(x[observed], values)
    mu,std=gp.predict(x,return_std=True); std=np.maximum(std,1e-12)
    delta=mu-max(values)-.01; z=delta/std
    return delta*norm.cdf(z)+std*norm.pdf(z)

def run_task(rows, preds, calibration, train, seed, method, initial, budget, max_width):
    n=len(rows)
    if not 1 <= initial < budget <= n: raise ValueError('Require 1 <= initial < budget <= candidate count')
    rng=np.random.default_rng(seed); x=features(rows); y=np.array([float(r['yield_fraction']) for r in rows]); p=attach(rows,preds)
    # All methods share identical initialization for this task/seed.
    observed=list(rng.choice(n,initial,replace=False)); values=list(y[observed]); trace=[]
    distances=NearestNeighbors(n_neighbors=1).fit(features(train)).kneighbors(x)[0][:,0]
    for step in range(initial,budget):
        available=np.ones(n,dtype=bool); available[observed]=False
        if method=='random': idx=int(rng.choice(np.flatnonzero(available))); accepted=False; reason='random'
        else:
            scores=bo_scores(x,observed,values); scores[~available]=-np.inf
            idx=int(np.argmax(scores)); accepted=False; reason='bo'
            if method in ('pretrained_ungated','sft_ungated','sft_gated'):
                # Rerank the top eight BO candidates using the static LLM predictions.
                shortlist=np.flatnonzero(available)[np.argsort(scores[available])[-min(8, int(available.sum())):]]
                candidate=int(shortlist[np.argmax(p[shortlist,0])])
                width=2*calibration['residual_multiplier']*max(p[candidate,1],.03)
                if method!='sft_gated' or (width<=max_width and distances[candidate]<=calibration['ood_threshold']):
                    idx=candidate; accepted=True; reason='proposal'
                else: reason='uncertainty' if width>max_width else 'ood'
        observed.append(idx); values.append(y[idx]); trace.append(dict(step=step+1,candidate_id=rows[idx]['candidate_id'],yield_fraction=y[idx],best=max(values),simple_regret=float(max(y)-max(values)),accepted=accepted,reason=reason))
    return {'initial_ids':[rows[i]['candidate_id'] for i in observed[:initial]], 'initial_values':[float(v) for v in values[:initial]],'trace':trace}

def file_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
