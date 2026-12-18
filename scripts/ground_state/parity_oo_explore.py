import csv,numpy as np
from itertools import product
from pathlib import Path
rows=[a for a in csv.DictReader((Path(__file__).parent/'labels.csv').open(encoding='utf-8-sig')) if a['category']=='OO' and a['parity'] in ('+','-')]
x=np.array([[int(a['z']),int(a['n'])] for a in rows]); y=np.array([1 if a['parity']=='+' else -1 for a in rows]); t=np.array([a['split']=='train' for a in rows])
def families(q,x,y):
 d=q[:,None,:]-x[None,:,:]
 for shiftz,shiftn,band,ratio,weight in product((0,4),(0,4),(2,4,8,16),(.4,.75,1,1.5,2),(0,.25,.5,.75,1,2,4)):
  zb=[2,8,20,40+shiftz,50,62+shiftz,82]
  nb=[2,8,20,40+shiftn,50,66+shiftn,82,108+shiftn,126,150+shiftn,180]
  qp=1-2*((np.searchsorted(zb,q[:,0])+np.searchsorted(nb,q[:,1]))%2)
  xp=1-2*((np.searchsorted(zb,x[:,0])+np.searchsorted(nb,x[:,1]))%2)
  w=np.exp(-np.sqrt((d[:,:,0]*ratio)**2+d[:,:,1]**2)/band)
  for style in (0,1,2):
   local=w@y
   if style==0: pred=local+weight*qp
   elif style==1: pred=(w@(y*xp)+weight)*qp
   else: pred=local+weight*(qp-w@xp/np.maximum(w.sum(axis=1),1e-9))
   yield (shiftz,shiftn,band,ratio,weight,style), np.where(pred>=0,1,-1)
xx,yy=x[t],y[t]; scores={}
for seed in (130,461,902,2300,83):
 f=np.random.default_rng(seed).permutation(len(xx))%5
 for k in range(5):
  v=f==k
  for key,p in families(xx[v],xx[~v],yy[~v]): scores[key]=scores.get(key,0)+sum(p==yy[v])
rank=sorted(scores,key=lambda k:-scores[k])
for key,p in families(x[~t],xx,yy):
 if key==rank[0]: print(key,scores[key],5*len(xx),sum(p==y[~t]),len(p),[(a,int(sum((y[~t]==a)&(p==a))),int(sum(y[~t]==a))) for a in [-1,1]],flush=True)
