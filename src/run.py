import numpy as np, time, sys
from numba import njit,prange,set_num_threads
import lbm_core as c
set_num_threads(4)
x,y,z=c.x,c.y,c.z; X,Y,Z=c.xx,c.yy,c.zz; nx,ny,nz=X.shape; dx=c.step; S=c.S
# photo horizontal = into park, vertical = along Sussex eastward.
CASES={'baseline':[], 'swept':[([[8.4,12.5],[8.8,15.5],[11.6,18.1],[14.7,19.7]],5.4),([[8.4,20.1],[8.8,23.0],[11.5,25.1],[14.5,26.4]],5.0)],'capture':[([[7.5,12.4],[9.6,14.2],[13.2,15.9],[14.2,19.5]],5.6),([[7.6,20.2],[9.8,22.0],[13.2,23.5],[14.6,26.4]],5.2)],'cascade':[([[8.1,12.4],[8.2,15.3],[10.8,17.0],[13.8,18.6]],5.3),([[8.0,17.9],[8.3,20.8],[11.0,22.5],[14.2,24.0]],5.3),([[8.1,23.3],[8.4,25.3],[11.0,27.1],[13.8,28.4]],4.8)]}
CASES['single']=[([[8.0,22.1],[9.3,23.7],[12.4,24.6],[14.7,26.0]],5.5)]

def curve(p,t):
 p=np.array(p);t=np.asarray(t)[...,None];return (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
def geometry(case):
 solid=c.solid.copy();drag=c.alpha.copy()
 for p,h in CASES[case]:
  P=curve(p,np.linspace(0,1,101));best=np.full((nx,ny),1e6);T=np.zeros((nx,ny))
  for j in range(len(P)-1):
   a,b=P[j:j+2];v=b-a;tt=np.clip(((X[:,:,0]-a[0])*v[0]+(Y[:,:,0]-a[1])*v[1])/(v@v),0,1);dd=(X[:,:,0]-a[0]-tt*v[0])**2+(Y[:,:,0]-a[1]-tt*v[1])**2;m=dd<best;best[m]=dd[m];T[m]=(j+tt[m])/(len(P)-1)
  solid |= ((best[:,:,None]<(dx*.60)**2)&(Z>=.55)&(Z<=(h-1.55*T)[:,:,None])).astype('u1')
  for f in [.16,.82]:
   pp=curve(p,f);solid |= (((X-pp[0])**2+(Y-pp[1])**2<(dx*.43)**2)&(Z<1.2)).astype('u1')
 return solid,drag
@njit(cache=True,parallel=True,fastmath=True)
def bc(f,solid,c,w,ref,nx,ny,nz,gust):
 for p in prange(solid.size):
  if solid[p]:continue
  i=p//(ny*nz);j=p//nz%ny;k=p%nz
  if not (i==0 or i==nx-1 or j==0 or j==ny-1 or k==nz-1):continue
  a=min(max(i,1),nx-2);b=min(max(j,1),ny-2);d=min(k,nz-2);n=(a*ny+b)*nz+d
  rho=0.;u=0.;v=0.;s=0.
  for q in range(19):
   ff=f[q,n];rho+=ff;u+=ff*c[q,0];v+=ff*c[q,1];s+=ff*c[q,2]
  if rho<.2:rho=1.
  u/=rho;v/=rho;s/=rho
  if j==0 or i==0 or i==nx-1: u=0.;v=ref[p]*gust;s=0.
  elif k==nz-1:s=0.
  us=u*u+v*v+s*s
  for q in range(19):
   cu=3*(c[q,0]*u+c[q,1]*v+c[q,2]*s);f[q,p]=w[q]*(1+cu+.5*cu*cu-1.5*us)

def solve(case,steps):
 from design import geometry
 solid,drag=geometry(case)
 sf=np.ascontiguousarray(solid.ravel());da=np.ascontiguousarray(drag.ravel());n=sf.size
 f=np.empty((19,n),np.float32);post=np.empty_like(f);g=np.empty_like(f);v=np.zeros((3,n),np.float32)
 ref=np.ascontiguousarray(((1.5+6.5/(1+np.exp((X-11.)/2.7)))*(np.maximum(Z,.15)/5.)**.14*.075/8).ravel().astype('f4'))
 for q in range(19):
  cu=3*c.c[q,1]*ref; f[q]=c.wt[q]*(1+cu+.5*cu*cu-1.5*ref*ref)
 g[:]=f;post[:]=f;dt=dx*.075/8
 samples=[];t0=time.time()
 for it in range(steps):
  c.collide(f,post,sf,da,1/.61,c.c,c.wt);c.stream(post,g,sf,c.c,c.opp,nx,ny,nz)
  bc(g,sf,c.c,c.wt,ref,nx,ny,nz,1+.13*np.sin(2*np.pi*it*dt/3));f,g=g,f
  if it%300==0: print(case,it,round(time.time()-t0,1),flush=True)
  if it>=steps-1080 and it%30==0:
   c.moment(f,sf,c.c,v);samples.append(v.reshape(3,nx,ny,nz).copy()*8/.075)
 a=np.stack(samples);u=a.mean(0);rms=a.std(0);print(case,'finished',time.time()-t0,'finite',np.isfinite(u).all(),flush=True)
 np.savez_compressed(case+'.npz',u=u,rms=rms,solid=solid,x=x,y=y,z=z,dt=dt,snapshot=a[-1],steps=steps,early=a[:len(a)//2].mean(0),late=a[len(a)//2:].mean(0))
if __name__=='__main__':
 for case in sys.argv[1:]:solve(case,2400)
