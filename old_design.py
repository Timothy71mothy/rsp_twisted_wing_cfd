import numpy as np
import trimesh
import lbm_core as c
from shade_geometry import masks,SHADES
DESIGNS={
 'shaded_baseline': [],
 'single': [([[8.5,20.0],[9.0,22.5],[12.4,23.2],[14.65,25.0]],4.8,3.1,.25)],
 'tall_curl': [([[11.8,15.8],[11.9,20.8],[11.6,25.3],[14.55,26.5]],5.8,3.65,.25)],
 'edge_tabs': [([[11.8,15.8],[11.9,20.8],[11.6,25.3],[14.55,26.5]],5.8,3.65,.25)]}
# Macro-scale edge tabs, not boundary-layer-resolved vortex generators.
def tabs(case):
 if case!='edge_tabs':return []
 p,h0,h1,lo=DESIGNS[case][0];out=[]
 for t in [.64,.82]:
  q=curve(p,t);h=h0+(h1-h0)*t
  out.append((q,q+np.array([-.75,.45]),h-1.4,h-.2))
 return out
def curve(p,t):
 p=np.asarray(p);t=np.asarray(t)[...,None];return (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
def geometry(case):
 solid,drag=masks(False,True);X,Y,Z=c.xx,c.yy,c.zz;dx=c.step
 for p,h0,h1,lo in DESIGNS[case]:
  P=curve(p,np.linspace(0,1,100));best=np.full(X.shape[:2],1e6);T=np.zeros(X.shape[:2])
  for j,(a,b) in enumerate(zip(P[:-1],P[1:])):
   v=b-a;t=np.clip(((X[:,:,0]-a[0])*v[0]+(Y[:,:,0]-a[1])*v[1])/(v@v),0,1);dd=(X[:,:,0]-a[0]-t*v[0])**2+(Y[:,:,0]-a[1]-t*v[1])**2;m=dd<best;best[m]=dd[m];T[m]=(j+t[m])/(len(P)-1)
  solid |= ((best[:,:,None]<(dx*.58)**2)&(Z>=lo)&(Z<=(h0+(h1-h0)*T)[:,:,None])).astype('u1')
  for t in [.18,.50,.82]:
   q=curve(p,t);solid |= (((X-q[0])**2+(Y-q[1])**2<(dx*.42)**2)&(Z<lo+.15)).astype('u1')
 for a,b,zlo,zhi in tabs(case):
  v=b-a;t=np.clip(((X-a[0])*v[0]+(Y-a[1])*v[1])/(v@v),0,1);dd=(X-a[0]-t*v[0])**2+(Y-a[1]-t*v[1])**2
  solid |= ((dd<(dx*.55)**2)&(Z>=zlo)&(Z<=zhi)).astype('u1')
 return solid,drag

def meshes(case):
 out=[]
 for n,(p,h0,h1,lo) in enumerate(DESIGNS[case]):
  t=np.linspace(0,1,91);P=curve(p,t);d=np.gradient(P,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];normal=np.c_[-d[:,1],d[:,0]];th=.055+.22*np.sin(np.pi*t)**.75;N=len(t);v=[];f=[]
  for side in [-1,1]:
   for top in [0,1]:
    for i in range(N):v.append([*(P[i]+side*normal[i]*th[i]/2), h0+(h1-h0)*t[i] if top else lo])
  for a,b in [(0,N),(2*N,3*N),(0,2*N),(N,3*N)]:
   for i in range(N-1):f.extend([[a+i,b+i,a+i+1],[a+i+1,b+i,b+i+1]])
  for i in [0,N-1]:f.extend([[i,i+N,i+2*N],[i+N,i+3*N,i+2*N]])
  m=trimesh.Trimesh(vertices=v,faces=f,process=True);m.fix_normals();out.append((f'wing_{n+1}',m,'#c0c9ce'))
  for j,t0 in enumerate([.18,.50,.82]):
   q=curve(p,t0);m=trimesh.creation.box(extents=[.16,.16,lo+.15]);m.apply_translation([*q,(lo+.15)/2]);out.append((f'post_{n}_{j}',m,'#394c55'));m=trimesh.creation.box(extents=[.42,.42,.025]);m.apply_translation([*q,.0125]);out.append((f'base_{n}_{j}',m,'#394c55'))
   for a in [-.14,.14]:
    for b in [-.14,.14]:
     m=trimesh.creation.cylinder(radius=.021,height=.033,sections=6);m.apply_translation([q[0]+a,q[1]+b,.040]);out.append((f'bolt_{n}_{j}_{a}_{b}',m,'#76868b'))
 for i,(a,b,zlo,zhi) in enumerate(tabs(case)):
  d=b-a;L=np.linalg.norm(d);m=trimesh.creation.box(extents=[L,.08,zhi-zlo]);m.apply_transform(trimesh.transformations.rotation_matrix(np.arctan2(d[1],d[0]),[0,0,1]));m.apply_translation([*((a+b)/2),(zlo+zhi)/2]);out.append((f'edge_tab_{i}',m,'#c99a50'))
 return out
