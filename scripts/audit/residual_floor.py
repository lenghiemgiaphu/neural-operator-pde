import numpy as np,torch
from nopde.solvers.burgers import *; from nopde.solvers.initial_conditions import *; from nopde.losses import *
torch.set_num_threads(1); L=2*np.pi
def proj(r,n):
    h=torch.fft.rfft(r); return torch.fft.irfft(h*(torch.arange(n//2+1)<=(n-1)//3),n=n)
for nu in (.02,.05,.1,.2):
    u0=random_field_1d(np.random.default_rng(3),32,1024,8,2.,1.)
    s=solve_burgers(u0,nu,length=L,dt=1e-3,dt_save=.2,n_snapshots=6)[:,1:]; s=s.reshape(-1,1024); ut=burgers_rhs(s,nu,L)
    # independent residual check on the fine grid with a spectral derivative written here
    k=np.arange(513); ux=np.fft.irfft(1j*k*np.fft.rfft(s),1024); uxx=np.fft.irfft(-k**2*np.fft.rfft(s),1024)
    print("nu",nu,"fine-grid pointwise residual/ut",((ut+s*ux-nu*uxx)**2).mean()/(ut**2).mean())
    for n in (64,128,256,512):
        a=torch.from_numpy(s[:,::1024//n].copy()); b=torch.from_numpy(ut[:,::1024//n].copy()); r=burgers_residual(a,b,torch.full((len(a),),nu).double(),L)
        per=lambda q:(q**2).mean(1)/(b**2).mean(1)
        f=per(r); g=per(proj(r,n)); print("  n",n,"abs mse %.2e"%(r**2).mean(),"rel mean %.2e median %.2e"%(f.mean(),f.median()),"| residual projected to kept band mean %.2e median %.2e"%(g.mean(),g.median()))
