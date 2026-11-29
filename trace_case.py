from pathlib import Path
import numpy as np,sys
from scipy.interpolate import RegularGridInterpolator
# Integrate steady streamlines of the computed time-mean field, stopping at solid voxels.
case=sys.argv[1];d=np.load(case+'.npz');x,y,z=[d[k] for k in 'xyz'];u=np.moveaxis(d['u'],0,-1)
f=RegularGridInterpolator((x,y,z),u,bounds_error=False,fill_value=np.nan);s=RegularGridInterpolator((x,y,z),d['solid'],method='nearest',bounds_error=False,fill_value=1)
seeds=np.array([[a,1.5,h] for a in np.linspace(0.8,74,40) for h in [1.2,2.4,4.8,6.0]]+[[a,12,h] for a in np.linspace(1,16,26) for h in [1.2,2.4,3.6,4.8,6.0]])
p=seeds.copy();active=(s(p)<.5);tracks=[[a.copy()] for a in p]
for _ in range(390):
 ids=np.flatnonzero(active)
 if not len(ids):break
 a=p[ids];v=f(a);mag=np.linalg.norm(v,axis=1);mid=a+.09*v/np.maximum(mag[:,None],.05);v2=f(mid);q=a+.18*v2/np.maximum(np.linalg.norm(v2,axis=1)[:,None],.05);good=np.isfinite(q).all(1)&(mag>.055)&(s(q)<.5)&(s(mid)<.5)&(q[:,1]<43)&(q[:,2]>.45)&(q[:,2]<10.7)
 for i,b,g in zip(ids,q,good):
  if g:tracks[i].append(b.copy());p[i]=b
  else:active[i]=False
np.savez_compressed('tracks_'+case+'.npz',**{str(i):np.array(a) for i,a in enumerate(tracks) if len(a)>3})
print(case,'streamlines',sum(len(a)>3 for a in tracks))
