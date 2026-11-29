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
cm=plt.get_cmap('turbo')
renderer=vtk.vtkRenderer();renderer.SetBackground(.94,.95,.96);win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.AddRenderer(renderer);win.SetSize(1450,1000);win.SetMultiSamples(8)
def actor_mesh(m,color,opacity):
 vv=m.vertices.copy();vv[:,1]*=-1;faces=m.faces[:,::-1];pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(vv.astype('f4'),deep=True));polys=vtk.vtkCellArray();polys.SetCells(len(faces),numpy_to_vtkIdTypeArray(np.c_[np.full(len(faces),3),faces].astype('int64').ravel(),deep=True));p=vtk.vtkPolyData();p.SetPoints(pts);p.SetPolys(polys);norm=vtk.vtkPolyDataNormals();norm.SetInputData(p);norm.ConsistencyOn();norm.SplittingOff();mp=vtk.vtkPolyDataMapper();mp.SetInputConnection(norm.GetOutputPort());a=vtk.vtkActor();a.SetMapper(mp);a.GetProperty().SetColor(*to_rgb(color));a.GetProperty().SetAmbient(.45);a.GetProperty().SetDiffuse(.75);a.GetProperty().SetSpecular(.25);a.GetProperty().SetOpacity(opacity);renderer.AddActor(a);return a


import design
from design import meshes,curve
for n,m,col in meshes(selected):actor_mesh(m,col,1.)
cam=renderer.GetActiveCamera();cam.ParallelProjectionOn();cam.SetViewUp(0,0,1)
renderer.ComputeVisiblePropBounds();b=renderer.ComputeVisiblePropBounds();focus=np.array([(b[0]+b[1])/2,(b[2]+b[3])/2,(b[4]+b[5])/2]);span=np.array([b[1]-b[0],b[3]-b[2],b[5]-b[4]]);scale=max(span)*.65
for tag,direction in [('iso',(1,1,.7)),('reverse',(-1,-1,.65)),('top',(0,0,1))]:
 cam.SetPosition(*(focus+np.array(direction)*30));cam.SetFocalPoint(*focus);cam.SetViewUp(0,1,0) if tag=='top' else cam.SetViewUp(0,0,1);cam.SetParallelScale(scale);renderer.ResetCameraClippingRange();win.Render();cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.Update();wr=vtk.vtkPNGWriter();wr.SetFileName(str(R/('cad_'+selected+'_'+tag+'.png')));wr.SetInputConnection(cap.GetOutputPort());wr.Write()
fig,axs=plt.subplots(1,2,figsize=(15,7),facecolor='white');
for ax,tag,title in zip(axs,['iso','reverse'],['Isometric · park-facing side','Reverse · street-facing side']):
 ax.imshow(Image.open(R/('cad_'+selected+'_'+tag+'.png')));ax.axis('off');ax.set_title(title,loc='left',fontsize=13,color='#496476')
fig.subplots_adjust(left=.025,right=.975,top=.83,bottom=.10,wspace=.025);fig.text(.035,.94,selected.replace('_',' ').title()+' | 3D geometry',fontsize=23,weight='bold',color='#173548');fig.text(.035,.885,'Parametric curved surfaces · preliminary steel posts and bolted base plates',fontsize=12,color='#496476');fig.text(.035,.047,'Parametric surfaces used to create the numerical obstacle masks; supports are preliminary. Not construction approval.',fontsize=10,color='#496476');fig.savefig(R/('04_cad_'+selected+'.png'),dpi=150);plt.close(fig)
