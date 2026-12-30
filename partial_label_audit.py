import itertools,math,random,json,hashlib,sys
from pathlib import Path
B=Path(__file__).parent
S=json.loads((B/'spec.json').read_text())
def softplus(z): return max(z,0)+math.log1p(math.exp(-abs(z)))
def sigmoid(z): return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def terms(a,b,w,metric):
 if metric=='logloss': return w*(softplus(b)-softplus(a)),w*(b-a)
 p,q=sigmoid(a),sigmoid(b);return w*(q*q-p*p),2*w*(q-p)
def interval(z0,z1,labels,weights,metric,k=None):
 const=0.;unknown=[]
 for a,b,y,w in zip(z0,z1,labels,weights):
  c,d=terms(a,b,w,metric);const+=c
  if y is None:unknown.append(d)
  else:const-=y*d
 if k is None:
  lo=const-sum(max(d,0) for d in unknown);hi=const-sum(min(d,0) for d in unknown)
 else:
  if not 0<=k<=len(unknown):raise ValueError('invalid externally established count')
  ss=sorted(unknown);lo=const-sum(ss[len(ss)-k:]);hi=const-sum(ss[:k])
 den=sum(weights)
 return lo/den,hi/den
def direct(z0,z1,labels,weights,metric):
 if metric=='logloss':
  def loss(z,y): return softplus(-z) if y else softplus(z)
 else:
  def loss(z,y): return (sigmoid(z)-y)**2
 return sum(w*(loss(b,y)-loss(a,y)) for a,b,y,w in zip(z0,z1,labels,weights))/sum(weights)
def fixtures():
 rng=random.Random(S['seed'])
 for j in range(S['cases']):
  n=rng.randint(1,10);a=[rng.uniform(-6,6) for _ in range(n)];b=[x+rng.uniform(-3,3) for x in a];y=[None if rng.random()<.65 else rng.randint(0,1) for _ in a];w=[rng.uniform(.2,3) for _ in a]
  yield a,b,y,w
def audit():
 max_error=0.;cases=0;enumerations=0;strict=0;ambiguous=0
 for a,b,y,w in fixtures():
  idx=[i for i,q in enumerate(y) if q is None]
  for metric in ('logloss','brier'):
   values=[[] for _ in range(len(idx)+1)]
   for completion in itertools.product((0,1),repeat=len(idx)):
    yy=y.copy()
    for i,c in zip(idx,completion):yy[i]=c
    values[sum(completion)].append(direct(a,b,yy,w,metric));enumerations+=1
   allv=[q for v in values for q in v]
   for k,v in [(None,allv)]+list(enumerate(values)):
    lo,hi=interval(a,b,y,w,metric,k)
    err=max(abs(lo-min(v)),abs(hi-max(v)));max_error=max(max_error,err);assert err<1e-11
    cases+=1
    if hi<-1e-12:strict+=1
    if lo<=0<=hi:ambiguous+=1
 # adversarial missingness: known positive looks better, unknown label reverses guarantee
 v=interval([0,0],[2,2],[1,None],[1,1],'logloss');assert v[0]<0<v[1]
 # exact baseline equality under all completions
 assert interval([0,5],[0,5],[1,None],[1,1],'logloss')==(0.,0.)
 return {'scope':'Generic synthetic mathematical evaluation only; no existing records, labels, prediction, biological data or model changes.', 'random_seed':S['seed'],'fixture_count':S['cases'],'verified_intervals':cases,'enumerated_completions':enumerations,'max_abs_error':max_error,'strict_improvement_intervals':strict,'zero_crossing_intervals':ambiguous,'adversarial_missingness_abstains':True,'baseline_exact_equality':True,'no_empirical_model_claim':True}
def enc(r):return json.dumps(r,sort_keys=True,separators=(',',':')).encode()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=Path(S['work'])
r=audit()
if sys.argv[1]=='run':
 with (p/'summary.json').open('xb') as f:f.write(enc(r))
elif sys.argv[1]=='verify':
 assert (p/'summary.json').read_bytes()==enc(r)
 with (p/'independent-receipt.json').open('xb') as f:f.write(enc({'verdict':'EXHAUSTIVE_SYNTHETIC_PARTIAL_LABEL_INTERVALS_PASS','summary_sha256':sha(p/'summary.json'),'source_sha256':sha(B/'audit.py'),'spec_sha256':sha(B/'spec.json')}))
else:raise ValueError('mode')
print('generic interval verification passed')
