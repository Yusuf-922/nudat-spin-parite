import csv,numpy as np
from itertools import product
from pathlib import Path
ROOT=Path(__file__).parent
r=list(csv.DictReader((ROOT/'labels.csv').open(encoding='utf-8-sig')))
for cat,axis in [('EO',1),('OE',0)]:
 rows=[a for a in r if a['category']==cat and a['parity'] in '+-' and a['parity']]
 x=np.array([[int(a['z']),int(a['n'])][::1 if axis==0 else -1] for a in rows])
 y=np.array([1 if a['parity']=='+' else -1 for a in rows])
 t=np.array([a['split']=='train' for a in rows])
 def families(q,x,y):
  dq=np.abs(q[:,None,0]-x[None,:,0]); de=np.abs(q[:,None,1]-x[None,:,1])
  n=q[:,0]
  for e,f,g,h,i in product((36,40,44),(62,66,70,74),(108,114,120),(146,154,162),(172,180,188)):
   boundaries=[2,8,20,e,50,f,82,g,126,h,i]
   prior=np.where(np.searchsorted(boundaries,n)%2==0,1,-1)
   yield ('prior',e,f,g,h,i),prior
  for ratio,band,split in product((.08,.15,.3,.5,1,2),(1.1,2,3,5,8),(0,2,5,12,30)):
   z=np.searchsorted([2,8,20,28,50,82,126],q[:,0])
   zz=np.searchsorted([2,8,20,28,50,82,126],x[:,0])
   d=np.sqrt(dq**2+(de*ratio)**2)+split*(z[:,None]!=zz)
   w=np.exp(-d/band)
   local=(w*y).sum(axis=1)
   yield ('kernel',ratio,band,split),np.where(local>=0,1,-1)
   for cut in (62,66,70):
    p=np.where(np.searchsorted([2,8,20,40,50,cut,82,114,126,154,180],n)%2==0,1,-1)
    for pweight in (.15,.4,.8):
     yield ('hybrid',ratio,band,split,cut,pweight),np.where(local+pweight*p>=0,1,-1)
 xx,yy=x[t],y[t]
 scores={}
 for seed in (130,461,902,2300,83):
  f=np.random.default_rng(seed).permutation(len(xx))%5
  for k in range(5):
   v=f==k
   for key,p in families(xx[v],xx[~v],yy[~v]):
    scores[key]=scores.get(key,0)+sum(p==yy[v])
 chosen={label:max((k for k in scores if k[0]==label),key=scores.get) for label in ('prior','kernel','hybrid')}
 for key,p in families(x[~t],xx,yy):
  if key in chosen.values(): print(cat,key,scores[key],5*len(xx),sum(p==y[~t]),len(p), [(a,int(sum((y[~t]==a)&(p==a))),int(sum(y[~t]==a))) for a in [-1,1]],flush=True)
