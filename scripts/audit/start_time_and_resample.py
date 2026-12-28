import time,torch,numpy as np,json
from pathlib import Path
from nopde.utils.config import load_config; from nopde.data.generate import generate_all; from nopde.train import train
from nopde.data.dataset import *; from nopde.evaluate import *; from nopde.models.operator import build_model; from nopde.losses import *
torch.set_num_threads(3)
R="configs/"
cfg=load_config(R+"burgers_fno.yaml",["data.dir=data/audit","data.n_fine=512","data.dt=0.002","data.n_train=200","data.n_val=20","data.n_test=40","train.n_train=200","train.epochs=30","train.lr=4e-3"])
generate_all(cfg); t=time.time(); r=train(cfg,"runs/audit",run_test=False); print("BEST",r["best_val"],"train s", time.time()-t)
m=build_model(cfg); m.load_state_dict(torch.load("runs/audit/best.pt")); m.eval()
u,nu=load_split("data/audit","test"); x=subsample(u,64,1)
with torch.no_grad():
  print("(a) lag: mean over all starts | start 0 only | common starts (0 only possible for lag20)")
  for lag in (1,5,10,15,20):
    e=torch.stack([relative_l2(m(x[:,s],nu,torch.full((40,),lag*.1)),x[:,s+lag]) for s in range(21-lag)])
    p=torch.stack([relative_l2(x[:,s],x[:,s+lag]) for s in range(21-lag)])
    print(" lag",lag,"all",round(e.mean().item(),4),"s=0",round(e[0].mean().item(),4),"s=last",round(e[-1].mean().item(),4),"persist all",round(p.mean().item(),3),"s=0",round(p[0].mean().item(),3))
  for sp in ("test","test_nu_low"):
    u,nu=load_split("data/audit",sp)
    for s in (0,10):
      f=u[:,s]; d=torch.ones(40); T=u[:,s+10]
      a=spectral_resample(f,64,1); b=subsample(f,64,1)
      pa,pb=m(a,nu,d),m(b,nu,d)
      print("(c)",sp,"s",s,"input trunc vs subsample max rel",relative_l2(a,b).max().item(),"err trunc",relative_l2(spectral_resample(pa,256,1),T).mean().item(),"err subsample-in",relative_l2(spectral_resample(pb,256,1),T).mean().item(),"native64",relative_l2(pb,subsample(T,64,1)).mean().item(),"interp floor",relative_l2(spectral_resample(subsample(T,64,1),256,1),T).mean().item())
