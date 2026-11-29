from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,to_rgb
from scipy.interpolate import RegularGridInterpolator
from PIL import Image
import vtk,trimesh
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
R=Path(__file__).parent; S=.0524;photo=str(R/'park.jpg');W,H=Image.open(photo).size
import design
from design import meshes
import sys
selected=sys.argv[1] if len(sys.argv)>1 else (R/'selected.txt').read_text().strip()
cad=trimesh.load(R/(selected+'.glb'),force='scene');tracks=np.load(R/('tracks_'+selected+'.npz'));cm=plt.get_cmap('turbo')
renderer=vtk.vtkRenderer();renderer.SetBackground(.9,.94,.96);win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.AddRenderer(renderer);win.SetSize(1550,1050);win.SetMultiSamples(4)
plane=vtk.vtkPlaneSource();plane.SetOrigin(0,-H*S,0);plane.SetPoint1(W*S,-H*S,0);plane.SetPoint2(0,0,0);mp=vtk.vtkPolyDataMapper();mp.SetInputConnection(plane.GetOutputPort());ac=vtk.vtkActor();ac.SetMapper(mp);read=vtk.vtkJPEGReader();read.SetFileName(photo);tex=vtk.vtkTexture();tex.SetInputConnection(read.GetOutputPort());tex.InterpolateOn();ac.SetTexture(tex);ac.GetProperty().LightingOff();renderer.AddActor(ac)
def actor_mesh(m,color,opacity):
 vv=m.vertices.copy();vv[:,1]*=-1;faces=m.faces[:,::-1];pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(vv.astype('f4'),deep=True));polys=vtk.vtkCellArray();polys.SetCells(len(faces),numpy_to_vtkIdTypeArray(np.c_[np.full(len(faces),3),faces].astype('int64').ravel(),deep=True));p=vtk.vtkPolyData();p.SetPoints(pts);p.SetPolys(polys);norm=vtk.vtkPolyDataNormals();norm.SetInputData(p);norm.ConsistencyOn();norm.SplittingOff();mp=vtk.vtkPolyDataMapper();mp.SetInputConnection(norm.GetOutputPort());a=vtk.vtkActor();a.SetMapper(mp);a.GetProperty().SetColor(*to_rgb(color));a.GetProperty().SetAmbient(.45);a.GetProperty().SetDiffuse(.75);a.GetProperty().SetSpecular(.25);a.GetProperty().SetOpacity(opacity);renderer.AddActor(a);return a

for n,m in cad.geometry.items():actor_mesh(m,'#dba85c' if n.startswith('wing') else ('#db8a45' if n.startswith('edge_tab') else '#697b88'),1.)
from shade_geometry import SHADES,roof_h
# Cloth membranes generated from the same parametric surface used for numerical drag.
def beam(a,b,r):
 return trimesh.creation.cylinder(radius=r,segment=[a,b],sections=12)
for s in SHADES:
 A,B,n=s['A'],s['B'],s['n'];dep=s['depth'];vv=[];ff=[];N=16
 for i in range(N+1):
  for j in range(N+1):
   t=j/N;q=A+(B-A)*i/N+n*dep*t;vv.append([*q,roof_h(s,t)])
 for i in range(N):
  for j in range(N):
   a=i*(N+1)+j;ff.extend([[a,a+1,a+N+1],[a+1,a+N+2,a+N+1]])
 actor_mesh(trimesh.Trimesh(vertices=vv,faces=ff,process=False),'#f5e5c5',.79)
 for f in ([0,.5,1] if s['posts']==3 else [.268,.90]):
  p=A+(B-A)*f;q=p+n*dep;actor_mesh(beam([*p,0],[*p,s['z0']],.12),'#536772',1.);actor_mesh(beam([*p,s['z0']],[*q,s['z1']],.095),'#536772',1.)
 for a,b in [(A,B),(A+n*dep,B+n*dep)]:
  h=s['z0'] if np.allclose(a,A) else s['z1'];actor_mesh(beam([*a,h],[*b,h],.035),'#536772',1.)
# Existing wall and canopy surfaces from same nominal plan.
m=trimesh.creation.box(extents=[(1225-300)*S,30*S,3.3]);m.apply_translation([(1225+300)*S/2,794*S,1.65]);actor_mesh(m,'#9a958a',.85)
for xp,yp,rx,ry in [(807,686,54,48),(913,635,55,43),(942,747,57,45)]:
 m=trimesh.creation.icosphere(subdivisions=2);m.apply_scale([rx*S,ry*S,.12]);m.apply_translation([xp*S,yp*S,2.48]);actor_mesh(m,'#80a875',.75)
 actor_mesh(beam([xp*S,yp*S,0],[xp*S,yp*S,2.48],.08),'#677d68',1.)

lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256);lut.SetRange(0,8);lut.Build()
for i in range(256):lut.SetTableValue(i,*cm(i/255))
flow=[]
def add_lines(paths,radius,opacity):
 pts=vtk.vtkPoints();lines=vtk.vtkCellArray();vals=vtk.vtkFloatArray();n=0
 for p,v in paths:
  if len(p)<2:continue
  lines.InsertNextCell(len(p))
  for q,a in zip(p,v):pts.InsertNextPoint(float(q[0]),float(-q[1]),float(q[2]));vals.InsertNextValue(float(a));lines.InsertCellPoint(n);n+=1
 if n==0:return
 p=vtk.vtkPolyData();p.SetPoints(pts);p.SetLines(lines);p.GetPointData().SetScalars(vals);tube=vtk.vtkTubeFilter();tube.SetInputData(p);tube.SetRadius(radius);tube.SetNumberOfSides(8);mp=vtk.vtkPolyDataMapper();mp.SetInputConnection(tube.GetOutputPort());mp.SetLookupTable(lut);mp.SetScalarRange(0,8);a=vtk.vtkActor();a.SetMapper(mp);a.GetProperty().LightingOff();a.GetProperty().SetOpacity(opacity);renderer.AddActor(a);flow.append(a)

dd=np.load(R/(selected+'.npz'));x,y,z=[dd[v] for v in 'xyz'];f=RegularGridInterpolator((x,y,z),np.moveaxis(dd['u'],0,-1),bounds_error=False,fill_value=np.nan)
import lbm_core as C
for xp,yp,r,h in C.TREES:
 m=trimesh.creation.icosphere(subdivisions=2);m.apply_scale([r*S*.9,r*S*.9,h*.31]);m.apply_translation([xp*S,yp*S,h*.72]);actor_mesh(m,'#397d56',.23)
paths=[(tracks[k],np.linalg.norm(f(tracks[k]),axis=1)) for k in tracks.files]
add_lines(paths,.026,.87)
cam=renderer.GetActiveCamera();cam.ParallelProjectionOn();cam.SetViewUp(0,0,1)
for typ,pos,focus,scale in [('wide',(76,-73,84),(37,-22,1.5),43),('detail',(34,-8,24),(14,-21,2.2),13.5)]:
 cam.SetPosition(*pos);cam.SetFocalPoint(*focus);cam.SetParallelScale(scale);renderer.ResetCameraClippingRange();win.Render();cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.Update();wr=vtk.vtkPNGWriter();wr.SetFileName(str(R/('raw_'+selected+'_'+typ+'.png')));wr.SetInputConnection(cap.GetOutputPort());wr.Write()
 fig,ax=plt.subplots(figsize=(12,8));ax.imshow(Image.open(R/('raw_'+selected+'_'+typ+'.png')));ax.axis('off');fig.subplots_adjust(left=.02,right=.98,top=.87,bottom=.15);fig.text(.035,.94,({'twist':'Original v25 twisted wing','high_twist':'Taller twisted wing','curl_twist':'Curved-tip twisted wing','open_twist':'Raised twisted wing','reverse_twist':'Reverse-swept twisted wing'}.get(selected,selected.replace('_',' ').title())+' | 3D airflow') if typ=='wide' else 'Sussex seating | local airflow',fontsize=22,weight='bold',color='#163347');fig.text(.035,.895,'8 m/s corridor scenario • calculated streamlines • gold wing / ivory fabric roofs',fontsize=11,color='#526b79');fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,8),cmap='turbo'),ax=ax,location='bottom',fraction=.045,pad=.04,aspect=60,label='Mean velocity magnitude (m/s)');fig.text(.035,.035,'Photo-estimated site. Transient 3D LBM, assumed fabric resistance. Not validated atmospheric CFD.',fontsize=9,color='#526b79');fig.savefig(R/('03_3d_'+selected+'_'+typ+'.png'),dpi=160);plt.close(fig)
