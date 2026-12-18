import csv,numpy as np
from itertools import product
from pathlib import Path
r=list(csv.DictReader((Path(__file__).parent/'labels.csv').open(encoding='utf-8-sig')))
for cat,rev in [('EO',True),('OE',False)]:
 rows=[a for a in r if a['category']==cat and a['parity'] in ('+','-')]
 x=np.array([[int(a['z']),int(a['n'])][::-1 if rev else 1] for a in rows]); y=np.array([1 if a['parity']=='+' else -1 for a in rows]); t=np.array([a['split']=='train' for a in rows])
 def families(q,x,y):
  dq=q[:,None,0]-x[None,:,0]; de=q[:,None,1]-x[None,:,1]
  boundaries=[2,8,20,40,50,62,82,114,126,154,180]
  major=[2,8,20,28,50,82,126]
  for shape,ratio,band,penalty,pweight in product(('normal','laplace','product'),(0,.06,.12,.24,.5,1),(1,2,3,4,5,7,10),(0,2,5,10), (0,.1,.3,.6,1)):
   shell = np.searchsorted(major,q[:,None,0]) != np.searchsorted(major,x[None,:,0])
   if shape=='normal': d=(dq**2+(de*ratio)**2)/band**2+penalty*shell
   elif shape=='laplace': d=(dq**2+(de*ratio)**2)**.5/band+penalty*shell
   else: d=(abs(dq)+abs(de*ratio))/band+penalty*shell
   loc=np.exp(-d)@y
   prior=np.where(np.searchsorted(boundaries,q[:,0])%2==0,1,-1)
   yield (shape,ratio,band,penalty,pweight), np.where(loc+pweight*prior>=0,1,-1)
 xx,yy=x[t],y[t]; scores={}
 for seed in (130,461,902,2300,83):
  f=np.random.default_rng(seed).permutation(len(xx))%5
  for k in range(5):
   v=f==k
   for key,p in families(xx[v],xx[~v],yy[~v]): scores[key]=scores.get(key,0)+sum(p==yy[v])
 rank=sorted(scores,key=lambda k:-scores[k])
 for key,p in families(x[~t],xx,yy):
  if key==rank[0]: print(cat,key,scores[key],5*len(xx),sum(p==y[~t]),len(p),[(a,int(sum((y[~t]==a)&(p==a))),int(sum(y[~t]==a))) for a in [-1,1]],flush=True)
