from pathlib import Path
import numpy as np, vtk, trimesh
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).parent
F='/usr/share/fonts/truetype/dejavu/'
def font(n,b=False):return ImageFont.truetype(F+('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'),n)
def poly(m):
 v=m.vertices.copy();v[:,1]*=-1;f=m.faces[:,::-1].copy();p=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(v,deep=True));p.SetPoints(pts);cells=vtk.vtkCellArray();cells.SetCells(len(f),numpy_to_vtkIdTypeArray(np.c_[np.full(len(f),3),f].astype('int64').ravel(),deep=True));p.SetPolys(cells);return p

def render(case):
 sc=trimesh.load(R/(case+'.glb'),force='scene'); ren=vtk.vtkRenderer();ren.SetBackground(.95,.965,.98);ren.SetBackground2(.84,.88,.93);ren.GradientBackgroundOn();win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.AddRenderer(ren);win.SetSize(1600,1100);win.SetMultiSamples(8)
 for name,m in sc.geometry.items():
  p=poly(m);norm=vtk.vtkPolyDataNormals();norm.SetInputData(p);norm.ComputePointNormalsOn();norm.ConsistencyOn();norm.SplittingOn();norm.SetFeatureAngle(28);mp=vtk.vtkPolyDataMapper();mp.SetInputConnection(norm.GetOutputPort());a=vtk.vtkActor();a.SetMapper(mp);pr=a.GetProperty();pr.SetColor(*((.73,.77,.82) if name.startswith('wing') else (.24,.30,.35) if name.startswith(('post','base')) else (.72,.60,.37)));pr.SetInterpolationToPhong();pr.SetAmbient(.28);pr.SetDiffuse(.75);pr.SetSpecular(.38);pr.SetSpecularPower(38);ren.AddActor(a)
  edge=vtk.vtkFeatureEdges();edge.SetInputData(p);edge.BoundaryEdgesOn();edge.FeatureEdgesOn();edge.SetFeatureAngle(24);edge.NonManifoldEdgesOff();edge.ManifoldEdgesOff();edge.ColoringOff();em=vtk.vtkPolyDataMapper();em.SetInputConnection(edge.GetOutputPort());em.ScalarVisibilityOff();ea=vtk.vtkActor();ea.SetMapper(em);ea.GetProperty().SetColor(.18,.23,.29);ea.GetProperty().SetLineWidth(1.25);ea.GetProperty().LightingOff();ren.AddActor(ea)
 # camera fit to projected geometry; keep identical scale in different orthographic views where possible
 b=np.array(ren.ComputeVisiblePropBounds()).reshape(3,2);focus=b.mean(1);span=b[:,1]-b[:,0];cam=ren.GetActiveCamera();cam.ParallelProjectionOn();ren.AutomaticLightCreationOff()
 for pos,intensity in [((1,1,2),.95),((-1,-.4,1),.55),((.3,-1,.7),.35)]:
  light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*(focus+np.array(pos)*20));light.SetFocalPoint(*focus);light.SetIntensity(intensity);ren.AddLight(light)
 views=[('iso',(1,1,.72),(0,0,1)),('reverse',(-1,-1,.65),(0,0,1)),('front',(1,0,0),(0,0,1)),('side',(0,-1,0),(0,0,1)),('top',(0,0,1),(0,1,0))]
 for tag,direction,up in views:
  d=np.array(direction,float);d/=np.linalg.norm(d);r=np.cross(up,d);r/=np.linalg.norm(r);v=np.cross(d,r);corn=np.array([[i,j,k] for i in b[0] for j in b[1] for k in b[2]])-focus;scale=max(np.max(abs(corn@v)),np.max(abs(corn@r))/(1600/1100))*1.13;cam.SetPosition(*(focus+d*35));cam.SetFocalPoint(*focus);cam.SetViewUp(*up);cam.SetParallelScale(scale);ren.ResetCameraClippingRange();win.Render();cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.Update();wr=vtk.vtkPNGWriter();wr.SetFileName(str(R/f'{case}_{tag}.png'));wr.SetInputConnection(cap.GetOutputPort());wr.Write()
 # close-up actual mounting geometry, no invented foundation
 post=[(n,m) for n,m in sc.geometry.items() if n.startswith('base')][0][1];q=post.centroid.copy();q[1]*=-1;focus=q+np.array([0,0,.20]);cam.SetPosition(*(focus+np.array([1,1,.9])*5));cam.SetFocalPoint(*focus);cam.SetViewUp(0,0,1);cam.SetParallelScale(.43);ren.ResetCameraClippingRange();win.Render();cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.Update();wr=vtk.vtkPNGWriter();wr.SetFileName(str(R/f'{case}_mount.png'));wr.SetInputConnection(cap.GetOutputPort());wr.Write();win.Finalize()
 # multi-view sheet
 title={'open_twist':'Elevated twisted wing','reverse_twist':'Reverse-swept twisted wing'}[case];im=Image.new('RGB',(2400,1900),'white');dr=ImageDraw.Draw(im);ink='#19354b';muted='#526779';dr.text((55,40),title,font=font(54,True),fill=ink);dr.text((58,112),'V26 geometry  /  shaded with edges  /  orthographic projection',font=font(25),fill=muted);dr.line((55,160,2345,160),fill='#c4d0dc',width=3)
 for tag,label,box in [('iso','ISOMETRIC',(55,200,1170,940)),('reverse','REVERSE ISOMETRIC',(1230,200,2345,940)),('front','PARK-FACING ELEVATION',(55,1000,795,1550)),('side','SIDE ELEVATION',(830,1000,1570,1550)),('top','TOP / PLAN',(1605,1000,2345,1550))]:
  x,y,x2,y2=box;dr.text((x,y-28),label,font=font(22,True),fill=ink);p=Image.open(R/f'{case}_{tag}.png').convert('RGB');p.thumbnail((x2-x,y2-y));im.paste(p,(x+(x2-x-p.width)//2,y+(y2-y-p.height)//2));
 dr.line((55,1590,2345,1590),fill='#c4d0dc',width=3);dr.text((55,1620),f'Envelope (photo coordinates): {span[0]:.2f} m × {span[1]:.2f} m × {span[2]:.2f} m',font=font(30,True),fill=ink);dr.text((55,1670),'200 mm blade shell envelope  •  three 180 mm square posts  •  440 mm base plates',font=font(25),fill=muted);dr.text((55,1730),'Direct render of the existing triangulated GLB geometry; not a native SolidWorks model.',font=font(23),fill=muted);dr.text((55,1770),'Supports and anchors are preliminary. No structural or foundation approval.',font=font(23),fill=muted);im.save(R/f'{case}_CAD_sheet.png')
for k in ['reverse_twist','open_twist']:render(k)
