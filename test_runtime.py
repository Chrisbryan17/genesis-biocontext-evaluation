import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from runtime import evaluate,load_parameters
def fixture():
 r=np.random.default_rng(42)
 w=lambda rows:r.normal(0,.05,(rows,5))
 return {'sequence_w':w(962),'sequence_bias':np.zeros(5),'expression_w':w(109),'expression_bias':np.zeros(5),'direct_fusion_w':w(1071),'direct_fusion_bias':np.zeros(5),'residual_w':w(109),'seq_chunk_mean':np.zeros(960),'seq_chunk_sd':np.ones(960),'length_count_mean':np.zeros(2),'length_count_sd':np.ones(2),'absolute_mean':np.zeros(54),'absolute_sd':np.ones(54),'relative_mean':np.zeros(54),'relative_sd':np.ones(54),'expression_columns':np.array([f'input_{i}' for i in range(54)]),'labels':np.array([f'class_{i}' for i in range(5)])}
class RuntimeTests(unittest.TestCase):
 def setUp(self):
  self.p=fixture(); self.x=np.zeros((2,960)); self.n=np.array([512,21])
 def test_default_exact_missing_fallback(self):
  a=evaluate(self.p,self.x,self.n)
  b=evaluate(self.p,self.x,self.n,mode='measured_residual',experimental=True)
  self.assertTrue(np.array_equal(a,b))
 def test_explicit_optin(self):
  for mode in ('expression','direct_fusion','measured_residual','unknown'):
   with self.assertRaises(ValueError):evaluate(self.p,self.x,self.n,mode=mode)
 def test_finite_synthetic_logits(self):
  for mode in ('sequence','expression','direct_fusion','measured_residual'):
   z=evaluate(self.p,self.x,self.n,np.arange(54),mode=mode,experimental=True)
   self.assertEqual(z.shape,(5,));self.assertTrue(np.isfinite(z).all())
 def test_wrong_chunk_layout(self):
  with self.assertRaises(ValueError):evaluate(self.p,self.x,[1,21])
 def test_nan(self):
  x=self.x.copy();x[0,0]=np.nan
  with self.assertRaises(ValueError):evaluate(self.p,x,self.n)
 def test_context_schema(self):
  for obs in ([0]*53,[-1]*54,{'wrong':1}):
   with self.assertRaises(ValueError):evaluate(self.p,self.x,self.n,obs,mode='expression',experimental=True)
 def test_hash_and_shape(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'synthetic.npz';np.savez(p,**self.p)
   sha=hashlib.sha256(p.read_bytes()).hexdigest()
   self.assertEqual(set(load_parameters(p,sha)),set(self.p))
   with self.assertRaises(ValueError):load_parameters(p,'0'*64)
   bad=self.p.copy();bad['sequence_w']=np.zeros((1,5));np.savez(p,**bad)
   with self.assertRaises(ValueError):load_parameters(p,hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':unittest.main()