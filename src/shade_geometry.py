import numpy as np, trimesh
from scipy.spatial import cKDTree
import lbm_core as c
S=c.S; X,Y,Z=c.xx,c.yy,c.zz; dx=c.step
def bench(a,b,side):
 a=np.array(a)*S;b=np.array(b)*S;d=(b-a)/np.linalg.norm(b-a);n=np.array([-d[1],d[0]])*side;mid=(a+b)/2
 A=mid-d*7.3152/2;B=mid+d*7.3152/2;return dict(name='Bench cantilever',A=A,B=B,n=n,depth=2.7432,z0=2.77,z1=3.30,posts=3,kind='bench')
SHADES=[bench((306,330),(306,535),-1),bench((429,654),(639,705),-1)]
SHADES.append(dict(name='Playground full cantilever',A=np.array([965,422])*S,B=np.array([1215,422])*S,n=np.array([0.,1.]),depth=8.55,z0=4.88,z1=5.48,posts=2,kind='play'))
CAD=trimesh.load('vanes.glb',force='scene')
def roof_h(s,t):return s['z0']+(s['z1']-s['z0'])*t-.10*np.sin(np.pi*t)
def masks(vanes,shades):
 solid=c.solid.copy(); drag=c.alpha.copy()
 for xp,yp,rx,ry in [(807,686,54,48),(913,635,55,43),(942,747,57,45)]:
  r=((X-xp*S)/(rx*S))**2+((Y-yp*S)/(ry*S))**2
  drag=np.maximum(drag,((r<1)&(abs(Z-2.48)<dx*.53)).astype('f4')*.045)
  solid |= ((r<.009)&(Z<2.48)).astype('u1')
 if vanes:
  for m in CAD.geometry['vanes'].split(only_watertight=False):
   vv=m.vertices[:,:2];pts=np.c_[X[:,:,0].ravel(),Y[:,:,0].ravel()];dist=cKDTree(vv).query(pts)[0].reshape(X.shape[:2]);solid |= ((dist[:,:,None]<dx*.60)&(Z>=.25)&(Z<=3.6)).astype('u1')
  for m in CAD.geometry['posts'].split(only_watertight=False):
   ctr=m.bounds.mean(0);solid |= (((X-ctr[0])**2+(Y-ctr[1])**2<(dx*.47)**2)&(Z<=m.bounds[1,2])).astype('u1')
  drag=np.maximum(drag,((X>=15.0)&(X<=15.65)&(Y>=18.93)&(Y<=25.13)&(Z>=.35)&(Z<=3.51)).astype('f4')*.12)
 if shades:
  for s in SHADES:
   A,B,n=s['A'],s['B'],s['n'];d=(B-A)/np.linalg.norm(B-A);L=np.linalg.norm(B-A)
   a=(X-A[0])*d[0]+(Y-A[1])*d[1];b=(X-A[0])*n[0]+(Y-A[1])*n[1]
   mask=(a>=0)&(a<=L)&(b>=0)&(b<=s['depth'])&(abs(Z-roof_h(s,b/s['depth']))<=dx*.52)
   drag=np.maximum(drag,mask.astype('f4')*.085)
   for f in ([0,.5,1] if s['posts']==3 else [.268,.90]):
    p=A+(B-A)*f;solid |= (((X-p[0])**2+(Y-p[1])**2<(dx*.48)**2)&(Z< s['z0'])).astype('u1')
 return solid,drag
