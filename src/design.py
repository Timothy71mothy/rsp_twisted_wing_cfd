import numpy as np, trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
import lbm_core as c
from shade_geometry import masks,SHADES
S=c.S
CASES=['shaded_baseline','twist','high_twist','curl_twist','open_twist','reverse_twist']
allowed=unary_union([Polygon(np.array([(183,254),(239,254),(286,285),(306,330),(316,390),(318,461),(309,515),(292,548),(254,568),(176,570),(171,498),(170,410),(171,340)])*S),Polygon(np.array([(395,705),(470,722),(560,735),(660,730),(715,699),(725,768),(395,768)])*S)])
shade=unary_union([Polygon([s['A'],s['B'],s['B']+s['n']*s['depth'],s['A']+s['n']*s['depth']]) for s in SHADES])
def curve(P,t):
 t=np.asarray(t)[...,None];P=np.array(P);return (1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3]
def surf(kind,t,v):
 if kind=='relay':
  p=curve([[22,38.6],[25.2,39.2],[30,39.4],[35.7,38.9]],t);return np.stack([p[...,0],p[...,1],.45+v*(2.6-.6*t)],-1)
 if kind in ['raised','twist']:
  p=curve([[9.65,20],[9.85,22],[12.2,23],[14.55,24.9]],t)
  if kind=='raised':return np.stack([p[...,0],p[...,1],1.65+v*(5.1-1.4*t-1.65)],-1)
  return np.stack([p[...,0]+.65*v*np.sin(np.pi*t),p[...,1]-3.1*v*(1-.35*t),1.35+v*(5.9-1.8*t-1.35)],-1)
 if kind in ['high_twist','curl_twist','open_twist','reverse_twist']:
  # Shape sweep: same basic blade, varied tip sweep, taper and clearance.
  P,h0,h1,b,sw,dy,curl={
    'high_twist':([[9.65,19.5],[9.85,21.8],[12.1,23.1],[14.55,25.1]],6.35,4.25,1.4,.85,3.7,.15),
    'curl_twist':([[9.65,20],[9.8,22.15],[12.6,23.7],[14.6,23.85]],6.25,4.25,1.35,.65,3.45,.30),
    'open_twist':([[9.65,19.65],[9.85,21.8],[12.3,23.1],[14.55,24.9]],6.45,4.5,2.0,.85,3.5,.15),
    'reverse_twist':([[9.65,20],[9.85,22],[12.2,23],[14.55,24.9]],6.25,4.3,1.35,.6,-1.7,.20),
  }[kind]
  p=curve(P,t)
  return np.stack([p[...,0]+sw*v*np.sin(np.pi*t),p[...,1]-dy*v*(1-.35*t)-curl*t**4*v,b+v*(h0+(h1-h0)*t-b)],-1)
 if kind=='downwash':return np.stack([10+4.35*v+.3*t,15.8+8.1*t+.9*v,5.65-2.8*t+.95*v+.40*np.sin(np.pi*t)],-1)
 if kind=='smallroof':return np.stack([10.2+3.4*v+.25*t,14.5+4.8*t+.55*v,5.35-1.6*t+.85*v+.25*np.sin(np.pi*t)],-1)
 raise ValueError(kind)
def parts(case):return [] if case=='shaded_baseline' else [case]
def grid(kind,n=70,m=30):
 t,v=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,m),indexing='ij');return surf(kind,t,v)
def posts(kind):
 pairs=[(.10,.15),(.10,.85),(.88,.15),(.88,.85)] if kind in ['downwash','smallroof'] else [(.14,0),(.50,0),(.86,0)]
 return [surf(kind,np.array(t),np.array(v)) for t,v in pairs]
def geometry(case):
 solid,drag=masks(False,True);X,Y,Z=c.xx,c.yy,c.zz;xyz=np.c_[X.ravel(),Y.ravel(),Z.ravel()]
 # v24 reference geometry exactly as originally run
 if case=='raised':
  import old_design
  old_design.DESIGNS['raised']=[([[9.65,20.0],[9.85,22.0],[12.2,23.0],[14.55,24.9]],5.1,3.7,1.65)]
  return old_design.geometry(case)
 for kind in parts(case):
  if kind=='raised':
   import old_design
   old_design.DESIGNS['raised']=[([[9.65,20.0],[9.85,22.0],[12.2,23.0],[14.55,24.9]],5.1,3.7,1.65)]
   s,d=old_design.geometry('raised');solid|=s;drag=np.maximum(drag,d);continue
  P=grid(kind,100,65).reshape(-1,3);dist=cKDTree(P).query(xyz,workers=2)[0].reshape(X.shape)
  solid|=(dist<c.step*.58).astype('u1')
  for q in posts(kind):solid|=(((X-q[0])**2+(Y-q[1])**2<(c.step*.42)**2)&(Z<=q[2])).astype('u1')
 return solid,drag
def meshes(case):
 out=[]
 for j,kind in enumerate(parts(case)):
  P=grid(kind);n,m=P.shape[:2];normal=np.cross(np.gradient(P,axis=0),np.gradient(P,axis=1));normal/=np.maximum(np.linalg.norm(normal,axis=-1)[...,None],1e-8)
  thick=.16 if kind in ['downwash','smallroof'] else .20
  V=np.concatenate([(P+normal*thick/2).reshape(-1,3),(P-normal*thick/2).reshape(-1,3)]);N=n*m;f=[]
  for i in range(n-1):
   for k in range(m-1):
    a=i*m+k;b=a+m;f.extend([[a,b,a+1],[b,b+1,a+1],[a+N,a+1+N,b+N],[b+N,a+1+N,b+1+N]])
  edges=list(range(m))+[i*m+m-1 for i in range(1,n)]+list(range(n*m-2,(n-1)*m-1,-1))+[i*m for i in range(n-2,0,-1)]
  for a,b in zip(edges,edges[1:]+edges[:1]):f.extend([[a,a+N,b],[b,a+N,b+N]])
  mesh=trimesh.Trimesh(V,f,process=True);mesh.fix_normals();out.append((f'wing_{j}_{kind}',mesh,'#b6c5cc'))
  for k,q in enumerate(posts(kind)):
   for tag,extent,center in [('post',[.18,.18,q[2]],[q[0],q[1],q[2]/2]),('base',[.44,.44,.035],[q[0],q[1],.0175])]:
    mesh=trimesh.creation.box(extents=extent);mesh.apply_translation(center);out.append((f'{tag}_{j}_{k}',mesh,'#425562'))
   for a in [-.15,.15]:
    for b in [-.15,.15]:
     mesh=trimesh.creation.cylinder(radius=.022,height=.04,sections=6);mesh.apply_translation([q[0]+a,q[1]+b,.055]);out.append((f'bolt_{j}_{k}_{a}_{b}',mesh,'#8b9aa1'))
 return out
def checks(case):
 ms=meshes(case);foot=unary_union([Polygon(m.vertices[:,:2]).convex_hull for n,m,col in ms]);r=1e8
 for kind in parts(case):
  P=grid(kind).reshape(-1,3)
  for xp,yp,rp,h in c.TREES:
   val=((P[:,0]-xp*S)/(rp*S*.9))**2+((P[:,1]-yp*S)/(rp*S*.9))**2+((P[:,2]-h*.72)/(h*.31))**2;r=min(r,float(val.min()))
 return dict(outside_m2=foot.difference(allowed).area,shade_distance_m=foot.distance(shade),tree_ellipsoid_min=r,watertight=all(m.is_watertight for _,m,_ in ms))
if __name__=='__main__':
 for k in CASES[1:]:
  print(k,checks(k));sc=trimesh.Scene()
  for name,m,col in meshes(k):sc.add_geometry(m,node_name=name,geom_name=name)
  sc.export(k+'.glb')
