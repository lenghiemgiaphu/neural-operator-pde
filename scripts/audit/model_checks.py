import torch,math,numpy as np
from nopde.models.operator import *; from nopde.models.spectral_conv import *; from nopde.utils.config import load_config
from nopde.losses import *; from nopde.solvers.initial_conditions import *
R="configs/"
for c in ("burgers_fno","burgers_cnn","burgers_unet","ns_fno"):
    cfg=load_config(R+c+".yaml"); m=build_model(cfg); print(c,"params",count_parameters(m))
for w in (16,64): print("width",w,count_parameters(build_model(load_config(R+"burgers_fno.yaml",[f"model.width={w}"]))))
for w in (8,24): print("modes",w,count_parameters(build_model(load_config(R+"burgers_fno.yaml",[f"model.modes={w}"]))))
for nm in ("cnn","unet"):
    cfg=load_config(R+"ns_fno.yaml",[f"model.name={nm}","model.match_params=1000000"]); print("ns",nm,count_parameters(build_model(cfg)))
# receptive field via gradient, n=64, delta ignored
for c in ("burgers_fno","burgers_cnn","burgers_unet"):
    m=build_model(load_config(R+c+".yaml")).double(); u=torch.randn(1,64,dtype=torch.double,requires_grad=True)
    m(u,torch.tensor([.1]).double(),torch.ones(1).double())[0,32].backward(); g=u.grad[0].abs()
    nz=(g>0).nonzero().flatten()-32; print(c,"RF offsets",nz.min().item(),nz.max().item(),"count",len(nz))
# receptive field needed: max characteristic displacement |int u dt| over delta=1
u=random_field_1d(np.random.default_rng(0),2000,256,8,2.,1.); mx=abs(u).max(1)
print("max|u| median/p95/max",np.median(mx),np.percentile(mx,95),mx.max(),"CNN RF rad",16*2*math.pi/64)
# translation equivariance: exact shift, all models, 1D+2D ; axis asymmetry
for pde,nd in(("burgers",1),("navier_stokes",2)):
  for nm in("fno","cnn","unet"):
    torch.manual_seed(0); m=build_model(load_config(None,[f"pde={pde}",f"model.name={nm}","model.width=8","model.modes=6","model.depth=2"])).double()
    x=torch.randn(2,*[32]*nd).double(); a=(torch.full((2,),.1).double(),torch.ones(2).double())
    out=[]
    for s in (4,1): 
        d=tuple(range(1,nd+1)); sh=tuple([s,2*s][:nd]); out.append((m(x.roll(sh,d),*a)-m(x,*a).roll(sh,d)).abs().max().item())
    print(pde,nm,"equivariance err shift4, shift1",out)
# Hermitian redundancy at ky=0 column
l=SpectralConv2d(1,1,4).double(); x=torch.randn(1,1,16,16).double(); l(x).pow(2).sum().backward()
print("ky=0 kx=-4 unmatched mode; output real, grads norm",l.weight_neg.grad[0,0,:,0].norm().item())
# init scale of spectral vs local
f=build_model(load_config(R+"burgers_fno.yaml")).backbone; x=torch.randn(4,32,64)
print("init spectral std",f.spectral[0](x).std().item(),"local std",f.local[0](x).std().item(),"weight mean",f.spectral[0].weight.mean().item())
# resample vs subsample
for nu in ("nyq",):
    x=random_field_1d(np.random.default_rng(0),4,256,8,2.,1.); t=torch.from_numpy(x)
    print("resample=subsample when bandlimited",(spectral_resample(t,64,1)-t[:,::4]).abs().max().item())
