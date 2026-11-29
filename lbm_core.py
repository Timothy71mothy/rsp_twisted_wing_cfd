"""Exploratory 3D transient D3Q19 BGK LBM of photo-derived Robert Street Park.
Source aerial is visual reference, no geodetic survey. THIS IS NOT VALIDATED CFD.
"""
import numpy as np, os, time, json
from numba import njit, prange
from matplotlib.path import Path

OUT=os.path.dirname(__file__)
S=0.0524
step=.60
x=np.arange(-2.0,77.0,step,dtype=np.float32)  # photo horizontal (north)
y=np.arange(-3.,46.,step,dtype=np.float32)  # photo vertical (east)
z=np.arange(.0,11.4,step,dtype=np.float32)
NX,NY,NZ=len(x),len(y),len(z)
Q=19
# D3Q19
c=np.array([(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),
 (1,1,0),(-1,-1,0),(1,-1,0),(-1,1,0),(1,0,1),(-1,0,-1),(1,0,-1),(-1,0,1),(0,1,1),(0,-1,-1),(0,1,-1),(0,-1,1)],np.int32)
wt=np.array([1/3]+[1/18]*6+[1/36]*12,np.float32)
opp=np.array([0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17],np.int32)
# xx north, yy east
xx,yy,zz=np.meshgrid(x,y,z,indexing='ij')
# wall existing, approximated at bottom of photo y>780 px and x 300..1225 px
solid=np.zeros((NX,NY,NZ),np.uint8)
solid[:,:,0]=1
solid |= (((xx/S>300)&(xx/S<1225)&(yy/S>779)&(yy/S<809)&(zz<3.30))).astype(np.uint8)
# tree canopy drag ellipsoids, photo-derived xpx,ypx,rpx, height_m
TREES=[(104,334,83,10),(108,484,92,11),(93,640,94,12),(389,40,83,11),(505,38,68,10),(622,35,68,10),(750,39,63,10),(869,42,57,9),(978,43,55,9),(1306,46,115,13)]
alpha=np.zeros((NX,NY,NZ),np.float32)
for xp,yp,rp,h in TREES:
 cx=xp*S;cy=yp*S;r=rp*S
 crown=( ((xx-cx)/(r*.90))**2 + ((yy-cy)/(r*.90))**2+((zz-h*.72)/(h*.31))**2 <1.)
 # distributed foliage resistance (lattice effective damping)
 alpha=np.maximum(alpha,crown.astype(np.float32)*.004)
 trunks=((xx-cx)**2+(yy-cy)**2 < (.32)**2)&(zz<h*.58)
 solid|=trunks.astype(np.uint8)

# device physical footprints defined as (photo coords), extruded with numerical minimum grid width
DESIGNS={
 'baseline':[],
 'turning_fins':[
  {'type':'solid','p0':(205,339),'p1':(261,372),'width':.38,'height':3.6},
  {'type':'solid','p0':(205,397),'p1':(261,426),'width':.38,'height':3.6},
  {'type':'solid','p0':(207,459),'p1':(262,490),'width':.38,'height':3.6},
 ],
 'breeze_relay':[
  {'type':'solid','p0':(205,339),'p1':(261,372),'width':.38,'height':3.6},
  {'type':'solid','p0':(205,397),'p1':(261,426),'width':.38,'height':3.6},
  {'type':'solid','p0':(207,459),'p1':(262,490),'width':.38,'height':3.6},
  {'type':'porous','p0':(432,709),'p1':(550,713),'width':.32,'height':2.1},
  {'type':'porous','p0':(571,712),'p1':(657,713),'width':.32,'height':2.1},
 ],
 'bottom_diffusers':[
  {'type':'porous','p0':(432,709),'p1':(550,713),'width':.32,'height':2.1},
  {'type':'porous','p0':(571,712),'p1':(657,713),'width':.32,'height':2.1},
 ]
}

def obstacle(case):
 s=solid.copy(); a=alpha.copy()
 for d in DESIGNS[case]:
  a0=np.array(d['p0'],float)*S;b0=np.array(d['p1'],float)*S
  ab=b0-a0
  u=np.clip(((xx-a0[0])*ab[0]+(yy-a0[1])*ab[1])/(ab@ab),0,1)
  dist=((xx-a0[0]-u*ab[0])**2+(yy-a0[1]-u*ab[1])**2)**.5
  footprint=dist< max(d['width']/2,step*.48)
  shape=footprint & (zz<d['height'])
  if d['type']=='solid':s |=shape.astype(np.uint8)
  else:a=np.maximum(a,shape.astype(np.float32)*.11)
 return s,a

@njit(cache=True,fastmath=True,parallel=True)
def collide(f,post,solidflat,drag,omega,c,wt):
 n=solidflat.size
 for n0 in prange(n):
  if solidflat[n0]:
   for q in range(19):post[q,n0]=f[q,n0]
   continue
  rho=0.;ux=0.;uy=0.;uz=0.
  for q in range(19):
   fq=f[q,n0];rho+=fq
   ux+=fq*c[q,0];uy+=fq*c[q,1];uz+=fq*c[q,2]
  if rho<=0.001:rho=1.
  damp=1. / (1.+drag[n0]);ux=ux/rho*damp;uy=uy/rho*damp;uz=uz/rho*damp
  u2=ux*ux+uy*uy+uz*uz
  for q in range(19):
   cu=3.*(c[q,0]*ux+c[q,1]*uy+c[q,2]*uz)
   eq=wt[q]*rho*(1.+cu+.5*cu*cu-1.5*u2)
   post[q,n0]=f[q,n0]+omega*(eq-f[q,n0])

@njit(cache=True,fastmath=True,parallel=True)
def stream(post,fnext,solidflat,c,opp,nx,ny,nz):
 n=nx*ny*nz
 zy=ny*nz
 for pos in prange(n):
  if solidflat[pos]:continue
  i=pos//zy;j=(pos-i*zy)//nz;k=pos%nz
  for q in range(19):
   ii=i-c[q,0];jj=j-c[q,1];kk=k-c[q,2]
   if ii<0 or ii>=nx or jj<0 or jj>=ny or kk<0 or kk>=nz:
    fnext[q,pos]=post[opp[q],pos]
   else:
    neighbor=ii*zy+jj*nz+kk
    if solidflat[neighbor]:fnext[q,pos]=post[opp[q],pos]
    else:fnext[q,pos]=post[q,neighbor]

@njit(cache=True,fastmath=True,parallel=True)
def boundary(f,solidflat,nx,ny,nz,c,wt,wind):
 zy=ny*nz
 for i in prange(nx):
  for j in range(ny):
   for k in range(1,nz):
    if (j!=0 and j!=ny-1 and i!=0 and i!=nx-1 and k!=nz-1):continue
    p=i*zy+j*nz+k
    if solidflat[p]:continue
    vy=wind
    # open-region fast equilibrium approx; ties physical time to a lattice example
    v2=vy*vy
    for q in range(19):
     cu=3*c[q,1]*vy
     f[q,p]=wt[q]*(1+cu+.5*cu*cu-1.5*v2)

@njit(cache=True,fastmath=True,parallel=True)
def moment(f,solidflat,c,out):
 for p in prange(solidflat.size):
  if solidflat[p]:
   for q in range(3):out[q,p]=0.
   continue
  rho=0.;ux=0.;uy=0.;uz=0.
  for q in range(19):
   ff=f[q,p];rho+=ff
   ux+=ff*c[q,0];uy+=ff*c[q,1];uz+=ff*c[q,2]
  if rho<0.1:rho=1.
  out[0,p]=ux/rho;out[1,p]=uy/rho;out[2,p]=uz/rho

@njit(cache=True,fastmath=True)
def initialize(f,c,wt,u):
 n=f.shape[1]
 for q in range(19):
  cu=3*c[q,1]*u
  v=wt[q]*(1+cu+.5*cu*cu-1.5*u*u)
  for p in range(n):f[q,p]=v

def simulate(case,steps=1000,save_every=25,base_u=.055,scale_ms=4/.055):
 s,a=obstacle(case)
 sf=np.ascontiguousarray(s.ravel());da=np.ascontiguousarray(a.ravel())
 n=sf.size
 f=np.empty((Q,n),np.float32)
 post=np.empty_like(f);fnext=np.empty_like(f)
 initialize(f,c,wt,base_u)
 vel=np.empty((3,n),np.float32)
 accum=np.zeros((3,n),np.float64);accum2=np.zeros((3,n),np.float64)
 ns=0;last=None
 t0=time.time()
 for t in range(steps):
  # small time-dependent inlet gust: physical response is computed, not merely animated
  target=base_u*(1+.15*np.sin(2*np.pi*t/220))
  collide(f,post,sf,da,1/.69,c,wt)
  stream(post,fnext,sf,c,opp,NX,NY,NZ)
  boundary(fnext,sf,NX,NY,NZ,c,wt,np.float32(target))
  f,fnext=fnext,f
  if t>=steps-250 and t%save_every==0:
   moment(f,sf,c,vel)
   accum+=vel;accum2+=vel.astype(np.float64)**2;ns+=1
   last=vel.copy()
  if t%250==0:print(case,t,'elapsed',round(time.time()-t0,2),flush=True)
 if ns<1: raise RuntimeError('no snapshots')
 mean=accum/ns*scale_ms
 rms=np.sqrt(np.maximum(accum2/ns-(accum/ns)**2,0))*scale_ms
 mean=mean.reshape(3,NX,NY,NZ).astype('float32')
 rms=rms.reshape(3,NX,NY,NZ).astype('float32')
 last=(last*scale_ms).reshape(3,NX,NY,NZ).astype('float32')
 speed=np.linalg.norm(mean,axis=0)
 meta=dict(case=case,steps=steps,grid=[NX,NY,NZ],spacing_m=step,wind_inlet_ms=4.,applied_gust_percent=15,comments='Low-Re BGK LBM demonstrator. RMS contains imposed gust and unresolved unsteadiness, not calibrated atmospheric turbulence.')
 np.savez_compressed(os.path.join(OUT,f'lbm_{case}.npz'),u=mean,rms=rms,last=last,x=x,y=y,z=z,solid=s,drag=a,metadata=json.dumps(meta))
 print(case,'done',time.time()-t0,'speed',np.percentile(speed,[5,25,50,75,95,99]),'rms',float(np.median(np.linalg.norm(rms,axis=0))),flush=True)
 return meta

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--case',choices=list(DESIGNS),default='baseline');p.add_argument('--steps',type=int,default=1000)
 arg=p.parse_args();simulate(arg.case,arg.steps)
