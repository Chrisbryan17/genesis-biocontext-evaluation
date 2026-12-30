"""Standalone BioContext numeric evaluation contract (synthetic fixtures only).

Inputs are frozen chunk sums and existing observed aggregate expression records.
No sequence generation, online retrieval, or clinical use. Default sequence-only
because the experimental residual did not pass both retrospective diagnostic gates.
"""
from pathlib import Path
import hashlib
import numpy as np
def load_parameters(path, expected_sha256):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:raise ValueError('parameter digest mismatch')
    with np.load(path,allow_pickle=False) as a:p={k:a[k].copy() for k in a.files}
    shapes={'sequence_w':(962,5),'sequence_bias':(5,),'expression_w':(109,5),'expression_bias':(5,),'direct_fusion_w':(1071,5),'direct_fusion_bias':(5,),'residual_w':(109,5),'seq_chunk_mean':(960,),'seq_chunk_sd':(960,),'length_count_mean':(2,),'length_count_sd':(2,),'absolute_mean':(54,),'absolute_sd':(54,),'relative_mean':(54,),'relative_sd':(54,),'expression_columns':(54,),'labels':(5,)}
    if set(p)!=set(shapes):raise ValueError('parameter schema mismatch')
    for k,v in p.items():
        if v.shape!=shapes[k] or (v.dtype.kind in 'fc' and not np.isfinite(v).all()):raise ValueError('invalid parameter')
        if k.endswith('_sd') and np.any(v<=0):raise ValueError('nonpositive scale')
    if len(set(p['expression_columns']))!=54 or len(set(p['labels']))!=5:raise ValueError('duplicate labels')
    return p
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-100,100)))
def sequence_features(p,sums,lengths):
    x=np.asarray(sums,dtype=np.float64);n=np.asarray(lengths,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=960 or not len(x) or n.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(n).all() or np.any(n!=np.floor(n)) or np.any(n<1) or np.any(n>512):raise ValueError('invalid frozen chunk data')
    if len(n)>1 and not np.all(n[:-1]==512):raise ValueError('noncanonical window layout')
    z=(x/n[:,None]-p['seq_chunk_mean'])/p['seq_chunk_sd']
    mean=np.sum(z*n[:,None],axis=0)/n.sum()
    c=np.array([np.log1p(n.sum()),np.log1p(len(n))])
    c=np.clip((c-p['length_count_mean'])/p['length_count_sd'],-8,8)/np.sqrt(2)
    return np.r_[np.clip(mean,-8,8)/np.sqrt(960),c]
def expression_features(p,observed):
    if observed is None:return np.zeros(109),False
    if isinstance(observed,dict):
        if set(observed)!=set(p['expression_columns']):raise ValueError('expression schema mismatch')
        observed=[observed[k] for k in p['expression_columns']]
    x=np.asarray(observed,dtype=np.float64)
    if x.shape!=(54,) or not np.isfinite(x).all() or np.any(x<0):raise ValueError('invalid observed expression')
    a=np.log1p(x);b=np.log1p(54*x/max(x.sum(),1e-12))
    a=np.clip((a-p['absolute_mean'])/p['absolute_sd'],-8,8)/np.sqrt(54)
    b=np.clip((b-p['relative_mean'])/p['relative_sd'],-8,8)/np.sqrt(54)
    return np.r_[a,b,1.],True
def evaluate(p,sums,lengths,observed=None,*,mode='sequence',experimental=False):
    a=sequence_features(p,sums,lengths);base=a@p['sequence_w']+p['sequence_bias']
    if mode=='sequence':return base.copy()
    if mode not in ('expression','direct_fusion','measured_residual') or experimental is not True:raise ValueError('experimental mode requires explicit opt-in')
    b,has=expression_features(p,observed)
    if mode=='measured_residual':return base+b@p['residual_w'] if has else base.copy()
    if mode=='expression':return b@p['expression_w']+p['expression_bias']
    return np.r_[a,b]@p['direct_fusion_w']+p['direct_fusion_bias']
