import argparse, json, sys, platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
from .core import *

def load(path): return json.loads(Path(path).read_text())
def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def dataset(path): return validate(read_rows(path))
def subsets(rows): return tuple([r for r in rows if r['split']==s] for s in ('train','validation','test'))
def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('generate'); s.add_argument('--out',required=True); s.add_argument('--tasks',type=int,default=12); s.add_argument('--seed',type=int,default=42)
    s=sub.add_parser('validate'); s.add_argument('--data',required=True)
    s=sub.add_parser('dummy-predict'); s.add_argument('--data',required=True); s.add_argument('--out',required=True); s.add_argument('--seed',type=int,default=123)
    s=sub.add_parser('calibrate'); s.add_argument('--data',required=True); s.add_argument('--predictions',required=True); s.add_argument('--out',required=True); s.add_argument('--alpha',type=float,default=.1); s.add_argument('--ood-quantile',type=float,default=.95)
    s=sub.add_parser('benchmark'); s.add_argument('--config',required=True); s.add_argument('--data',required=True); s.add_argument('--pretrained',required=True); s.add_argument('--sft',required=True); s.add_argument('--calibration',required=True); s.add_argument('--out',required=True)
    a=p.parse_args()
    if a.cmd=='generate': write_rows(a.out,generate(a.seed,a.tasks)); print('Generated synthetic data:',a.out)
    elif a.cmd=='validate':
        rows=dataset(a.data); print('Valid rows:',len(rows),'study groups:',len({r['study_group'] for r in rows}))
    elif a.cmd=='dummy-predict': write_rows(a.out,dummy_predictions(dataset(a.data),a.seed)); print('Generated MOCK predictions (not an LLM):',a.out)
    elif a.cmd=='calibrate':
        train,val,_=subsets(dataset(a.data)); cal=calibrate(train,val,read_rows(a.predictions),a.alpha,a.ood_quantile)
        if not np.isfinite(cal['residual_multiplier']): raise ValueError('Too few validation tasks for alpha; add tasks or increase alpha')
        cal.update(data_sha256=file_hash(a.data),predictions_sha256=file_hash(a.predictions)); save(a.out,cal); print('Calibrated:',a.out)
    elif a.cmd=='benchmark':
        cfg=load(a.config); rows=dataset(a.data); train,val,test=subsets(rows);
        if not train or not val or not test: raise ValueError('Train, validation and test must all be nonempty')
        pre=read_rows(a.pretrained); sft=read_rows(a.sft); cal=load(a.calibration)
        if cal['data_sha256']!=file_hash(a.data) or cal['predictions_sha256']!=file_hash(a.sft): raise ValueError('Calibration must match data and SFT prediction file')
        attach(test,pre); attach(test,sft)
        methods=['random','bo','pretrained_ungated','sft_ungated','sft_gated']; records=[]; curves=[]
        for task in sorted({r['task_id'] for r in test}):
            group=[r for r in test if r['task_id']==task]
            for seed in cfg['seeds']:
                for method in methods:
                    predictions=pre if method=='pretrained_ungated' else sft
                    res=run_task(group,predictions,cal,train,seed,method,cfg['initial'],cfg['budget'],cfg['max_interval_width'])
                    trace=res['trace']; best=max(res['initial_values']+ [t['yield_fraction'] for t in trace]); optimum=max(float(r['yield_fraction']) for r in group)
                    records.append(dict(task_id=task,seed=seed,method=method,initial_ids=json.dumps(res['initial_ids']),best=best,regret=optimum-best,auc_best=float(np.mean([max(res['initial_values'])]+[t['best'] for t in trace])),fallback_rate=sum(t['reason'] in ('uncertainty','ood') for t in trace)/len(trace),proposal_rate=sum(t['accepted'] for t in trace)/len(trace)))
                    for t in trace: curves.append(dict(task_id=task,seed=seed,method=method,**t))
        out=Path(a.out); out.mkdir(parents=True,exist_ok=True); write_rows(out/'runs.csv',records); write_rows(out/'trace.csv',curves)
        # Average seeds within each task; bootstrap task-level paired differences.
        rng=np.random.default_rng(cfg.get('bootstrap_seed',2026)); tasks=sorted({r['task_id'] for r in records}); summary={}
        taskmeans={m:np.array([np.mean([r['best'] for r in records if r['task_id']==t and r['method']==m]) for t in tasks]) for m in methods}
        for m in methods:
            diff=taskmeans[m]-taskmeans['bo']; boot=np.array([np.mean(rng.choice(diff,len(diff),replace=True)) for _ in range(cfg.get('bootstrap_samples',1000))])
            subset=[r for r in records if r['method']==m]
            summary[m]={'mean_best':float(np.mean(taskmeans[m])),'mean_regret':float(np.mean([r['regret'] for r in subset])),'mean_auc_best':float(np.mean([r['auc_best'] for r in subset])),'mean_fallback_rate':float(np.mean([r['fallback_rate'] for r in subset])),'paired_best_minus_bo':float(np.mean(diff)),'paired_task_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist()}
        testp=attach(test,sft); y=np.array([float(r['yield_fraction']) for r in test]); widths=cal['residual_multiplier']*np.maximum(testp[:,1],.03)
        covered=np.abs(y-testp[:,0])<=widths
        summary['calibration_diagnostics']={'point_coverage':float(np.mean(covered)),'simultaneous_task_coverage':float(np.mean([all(covered[[i for i,r in enumerate(test) if r['task_id']==t]]) for t in tasks])),'mean_interval_width':float(np.mean(2*widths))}
        save(out/'summary.json',summary); save(out/'manifest.json',{'config':cfg,'data_sha256':file_hash(a.data),'pretrained_sha256':file_hash(a.pretrained),'sft_sha256':file_hash(a.sft),'calibration_sha256':file_hash(a.calibration),'python':sys.version,'platform':platform.platform(),'packages':{name:version(name) for name in ('numpy','scipy','scikit-learn')},'note':'Simulation if synthetic input; prediction provenance must be recorded separately.'}); print('Wrote:',out)
if __name__=='__main__': main()
