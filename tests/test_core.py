import copy, unittest
import numpy as np
from esteropt.core import *

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=generate(seed=2,n_per_split=12); cls.train=[r for r in cls.rows if r['split']=='train']; cls.val=[r for r in cls.rows if r['split']=='validation']; cls.test=[r for r in cls.rows if r['split']=='test']; cls.pred=dummy_predictions(cls.rows)
    def test_split_leakage(self):
        rows=copy.deepcopy(self.rows); rows[-1]['study_group']=rows[0]['study_group']
        with self.assertRaisesRegex(ValueError,'leakage'): validate(rows)
    def test_duplicate_and_invalid_yield(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'): validate(self.rows+[self.rows[0]])
        row=copy.deepcopy(self.rows[0]); row['yield_fraction']=1.1
        with self.assertRaisesRegex(ValueError,'yield'): validate([row])
    def test_enzymatic_requires_enzyme(self):
        row=copy.deepcopy(self.rows[0]); row['reaction_type']='enzymatic'
        with self.assertRaisesRegex(ValueError,'enzyme'): validate([row])
    def test_calibration_uses_only_validation(self):
        c=calibrate(self.train,self.val,self.pred); changed=copy.deepcopy(self.test)
        for r in changed: r['yield_fraction']=0
        self.assertEqual(c,calibrate(self.train,self.val,self.pred)); self.assertTrue(np.isfinite(c['residual_multiplier']))
        self.assertEqual(conformal_quantile([1,2,3],.25),3)
        self.assertTrue(np.isinf(conformal_quantile([1,2,3],.1)))
    def test_budgets_initialization_and_gate_fallback(self):
        group=[r for r in self.test if r['task_id']==self.test[0]['task_id']]; c=calibrate(self.train,self.val,self.pred)
        runs={m:run_task(group,self.pred,c,self.train,7,m,4,9,0) for m in ('random','bo','sft_ungated','sft_gated')}
        for r in runs.values(): self.assertEqual(r['initial_ids'],runs['bo']['initial_ids']); self.assertEqual(len(r['trace']),5); self.assertEqual(len(set(r['initial_ids']+[t['candidate_id'] for t in r['trace']])),9)
        self.assertEqual([t['candidate_id'] for t in runs['sft_gated']['trace']],[t['candidate_id'] for t in runs['bo']['trace']])
        self.assertTrue(all(t['reason'] in ('uncertainty','ood') for t in runs['sft_gated']['trace']))
        self.assertTrue(all(t['accepted'] for t in runs['sft_ungated']['trace']))
    def test_ood_fallback(self):
        group=[r for r in self.test if r['task_id']==self.test[0]['task_id']]; c=calibrate(self.train,self.val,self.pred); c['ood_threshold']=-1
        result=run_task(group,self.pred,c,self.train,1,'sft_gated',4,6,100)
        self.assertTrue(all(t['reason']=='ood' for t in result['trace']))
    def test_missing_prediction(self):
        with self.assertRaisesRegex(ValueError,'Missing predictions'): attach(self.test,[])
    def test_deterministic(self): self.assertEqual(generate(seed=5,n_per_split=1),generate(seed=5,n_per_split=1))
if __name__=='__main__': unittest.main()
