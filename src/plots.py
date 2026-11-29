from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as Patch
from PIL import Image
from design import CASES,parts,grid,allowed,SHADES,S
import json
M=json.load(open('metrics.json'));cases=list(M);b=np.load('shaded_baseline.npz');x,y,z=[np.linspace(float(b[k][0]),float(b[k][-1]),len(b[k])) for k in 'xyz'];k=np.argmin(abs(z-1.2));photo=np.asarray(Image.open('park.jpg'));H,W=photo.shape[:2];X,Y=np.meshgrid(x,y,indexing='xy');ext=[x[0],x[-1],y[-1],y[0]];names={'shaded_baseline':'Cantilevers only','twist':'Original v25 twisted wing','high_twist':'Taller twisted wing','curl_twist':'Curved-tip twisted wing','open_twist':'Raised twisted wing','reverse_twist':'Reverse-swept twisted wing'};rois={'Sussex bench':(355,432),'Lower bench':(540,655),'Shaded seating':(866,698),'Playground':(1090,510)}
def base(ax):
 ax.imshow(photo,extent=[0,W*S,H*S,0]);ax.set_xlim(0,W*S);ax.set_ylim(H*S,0);ax.set_xticks([]);ax.set_yticks([])
def geo(ax,case):
 for kind in parts(case):
  p=grid(kind);ax.plot(p[:,0,0],p[:,0,1],color='#ffd363',lw=2);ax.plot(p[:,-1,0],p[:,-1,1],color='#ffd363',lw=2)
  if kind != 'raised':ax.add_patch(Patch(np.r_[p[:,0,:2],p[::-1,-1,:2]],facecolor='#ffd363',edgecolor='#ffd363',alpha=.32))
 for sh in SHADES:
  A,B,n,dep=sh['A'],sh['B'],sh['n'],sh['depth'];ax.add_patch(Patch([A,B,B+n*dep,A+n*dep],facecolor='white',edgecolor='white',alpha=.24,lw=1))
def field(ax,c,typ):
 d=np.load(c+'.npz');u=d['u'];mask=d['solid'][:,:,k].T.astype(bool);base(ax)
 if typ=='speed': val=np.linalg.norm(u,axis=0)[:,:,k].T;cm='turbo';lo,hi=0,3;label='Mean speed (m/s)'
 elif typ=='inward':val=(u[0]-b['u'][0])[:,:,k].T;cm='RdBu_r';lo,hi=-.4,.4;label='Inward component change (m/s)'
 elif typ=='diff':val=(np.linalg.norm(u,axis=0)-np.linalg.norm(b['u'],axis=0))[:,:,k].T;cm='RdBu_r';lo,hi=-.4,.4;label='Speed change (m/s)'
 elif typ=='rms':val=np.linalg.norm(d['rms'],axis=0)[:,:,k].T;cm='magma';lo,hi=0,.5;label='Velocity variability RMS (m/s)'
 elif typ=='curl':val=(np.gradient(u[1],x,axis=0)-np.gradient(u[0],y,axis=1))[:,:,k].T;cm='RdBu_r';lo,hi=-1,1;label='Vertical vorticity (1/s)'
 im=ax.imshow(np.ma.masked_where(mask,val),extent=ext,cmap=cm,vmin=lo,vmax=hi,alpha=.65);geo(ax,c)
 if typ=='speed':ax.streamplot(x,y,np.ma.masked_where(mask,u[0,:,:,k].T),np.ma.masked_where(mask,u[1,:,:,k].T),density=1.4,color='white',linewidth=.55,arrowsize=.65)
 return im,label
fig,axs=plt.subplots((len(cases)+1)//2,2,figsize=(14,4.3*((len(cases)+1)//2)),layout='constrained');
for ax in axs.flat: ax.axis('off')
for ax,c in zip(axs.flat,cases):
 im,label=field(ax,c,'speed');ax.set_title(names[c]+f"  |  local inward {M[c]['local']:.2f} m³/s",loc='left',fontsize=12,fontweight='bold');ax.text(1,2.2,'W → E ↓  |  N →',color='white',fontsize=10,bbox=dict(fc='#183548',ec='none',alpha=.85))
fig.colorbar(im,ax=axs,location='bottom',shrink=.75,aspect=55,label=label);fig.suptitle('RSP | Matched-duration aerodynamic screening',fontsize=22,weight='bold');fig.savefig('01_comparison.png',dpi=150);plt.close(fig)
for c in [q for q in cases[1:] if q in cases]:
 fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
 for ax,typ,ttl in zip(axs.flat,['diff','inward','rms','curl'],['Speed change from shaded baseline','Inward velocity change','Prescribed-gust response','Vertical vorticity / shear indicator']):
  im,lab=field(ax,c,typ);ax.set_title(ttl,loc='left',fontsize=12,weight='bold');fig.colorbar(im,ax=ax,location='bottom',fraction=.05,pad=.025,label=lab)
 fig.suptitle(names[c]+' | Calculated flow diagnostics at 1.2 m',fontsize=20,weight='bold');fig.savefig('02_'+c+'_diagnostics.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
for ax,c in zip(axs.flat,cases[2:]):
 base(ax);geo(ax,c)
 for p in allowed.geoms if allowed.geom_type=='MultiPolygon' else [allowed]:ax.plot(*p.exterior.xy,color='#5de4ce',lw=1.6,ls='--')
 for name,(px,py) in rois.items(): ax.plot(px*S,py*S,'o',ms=4,color='#ffdf86');ax.text(px*S,py*S-1.2,name,color='white',fontsize=8,bbox=dict(fc='#183548',alpha=.8,ec='none',pad=2))
 ax.set_title(names[c],loc='left',weight='bold')
fig.suptitle('Grass-only placement | all three cantilever footprints retained',fontsize=19,weight='bold');fig.savefig('00_placement.png',dpi=160);plt.close(fig)
