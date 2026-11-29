import numpy as np,json,csv
from pathlib import Path
from design import CASES,checks
ROIS={'Sussex bench':(355,432),'Lower bench':(540,655),'Existing shaded seating':(866,698),'Playground':(1090,510)}
S=.0524
fields={k:dict(np.load(k+'.npz')) for k in CASES if Path(k+'.npz').exists()}
b=fields['shaded_baseline'];X,Y,Z=np.meshgrid(*[b[a] for a in 'xyz'],indexing='ij');dx=float(b['x'][1]-b['x'][0]);common=np.logical_and.reduce([f['solid']==0 for f in fields.values()]);M={}
for k,d in fields.items():
 u=d['u'];speed=np.linalg.norm(u,axis=0);rms=np.linalg.norm(d['rms'],axis=0);m={'steps':int(d['steps'])}
 for nm,xx,lo,hi in [('local',16.6,14,29),('wide',16.6,3,39),('mid',30,3,39),('deep',43,3,39),('play',55,3,39)]:
  i=np.argmin(abs(b['x']-xx));g=(Y[i]>=lo)&(Y[i]<=hi)&(Z[i]>=.6)&(Z[i]<=3)&common[i];m[nm]=float(u[0,i][g].sum()*dx**2);m[nm+'_gross']=float(np.maximum(u[0,i][g],0).sum()*dx**2);m[nm+'_early']=float(d['early'][0,i][g].sum()*dx**2);m[nm+'_late']=float(d['late'][0,i][g].sum()*dx**2)
 for name,(px,py) in ROIS.items():
  g=((X-px*S)**2+(Y-py*S)**2<=2.2**2)&(Z>=.6)&(Z<=1.8)&common
  m[name]=float(speed[g].mean());m[name+'_early']=float(np.linalg.norm(d['early'],axis=0)[g].mean());m[name+'_late']=float(np.linalg.norm(d['late'],axis=0)[g].mean());m[name+'_rms']=float(rms[g].mean());m[name+'_inward']=float(u[0][g].mean())
 g=(X>=0)&(X<=5)&(Y>=10)&(Y<=34)&(Z>=.6)&(Z<=1.8)&common;m['road_mean']=float(speed[g].mean());m['road_p95']=float(np.percentile(speed[g],95));m['occupied_mean']=float(np.mean([m[n] for n in ROIS]));M[k]=m
base=M['shaded_baseline']
for k,m in M.items():
 # equal weighting each target's relative speed and local flux, not a validated comfort index
 m['score']=.5*(m['local']/base['local']-1)+.5*np.mean([m[n]/base[n]-1 for n in ROIS]);print(k, 'local',round(m['local'],3),'mid',round(m['mid'],3),'deep',round(m['deep'],3),'play',round(m['play'],3),'bench',round(m['Sussex bench'],3),'mean',round(m['occupied_mean'],3),'score',round(m['score'],4))
Path('metrics.json').write_text(json.dumps(M,indent=2));keys=list(base.keys())+['score'] if 'score' not in base else list(base.keys());
with open('metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=['case']+keys);w.writeheader();w.writerows([dict(case=k,**m) for k,m in M.items()])
Path('geometry_checks.json').write_text(json.dumps({k:checks(k) for k in CASES[1:]},indent=2))
