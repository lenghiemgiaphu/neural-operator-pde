# Residual of the reference NS solution on coarse grids, relative to mean(w_t^2).
import numpy as np,torch
from nopde.solvers.navier_stokes import *; from nopde.solvers.initial_conditions import *; from nopde.losses import *
torch.set_num_threads(1); L=2*np.pi; f=standard_forcing(128,L,.1)
for nu in (2e-3,5e-3,2e-2):
    w0=random_field_2d(np.random.default_rng(3),4,128,6,2.,1.)
    s=solve_navier_stokes(w0,nu,length=L,dt=.0125,dt_save=1.25,n_snapshots=5,forcing=f)[:,1:].reshape(-1,128,128); wt=ns_rhs(s,nu,L,f)
    for n in (64,128):
        st=128//n; a,b=(torch.from_numpy(v[:,::st,::st].copy()) for v in (s,wt)); g=torch.from_numpy(f[::st,::st].copy())
        r=navier_stokes_residual(a,b,torch.full((len(a),),nu).double(),L,g); q=(r**2).mean((1,2))/(b**2).mean((1,2))
        print("ns nu",nu,"n",n,"rel mean %.2e max %.2e"%(q.mean(),q.max()),flush=True)
