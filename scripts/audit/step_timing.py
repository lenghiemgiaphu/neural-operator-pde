import torch,time
from nopde.utils.config import load_config; from nopde.models.operator import *; from nopde.losses import *
import sys; torch.set_num_threads(int(sys.argv[1])); R="configs/"
def t(c,o,g,b,phys=0):
    m=build_model(load_config(R+c,o)); x=torch.randn(b,*g); nu=torch.full((b,),.1); d=torch.ones(b)
    opt=torch.optim.AdamW(m.parameters()); T=[]
    for i in range(8):
        q=time.perf_counter(); l=relative_l2(m(x,nu,d),x*.9).mean()
        if phys: l=l+physics_loss(m,spectral_resample(x,phys,1),nu,d,pde="burgers",length=6.283185)
        opt.zero_grad(); l.backward(); opt.step(); T.append(time.perf_counter()-q)
    with torch.no_grad(): q=time.perf_counter(); m(x,nu,d); e=time.perf_counter()-q
    print(sys.argv[1],"thr",c,o,g,"train step ms",round(1e3*sorted(T)[3],1),"infer ms/batch",round(1e3*e,1),flush=True)
t("burgers_fno.yaml",[],(64,),32); t("burgers_cnn.yaml",[],(64,),32); t("burgers_unet.yaml",[],(64,),32); t("burgers_fno.yaml",[],(64,),32,128); t("burgers_fno.yaml",[],(64,),32,256)
t("ns_fno.yaml",[],(64,64),16); t("ns_fno.yaml",[],(128,128),16)
