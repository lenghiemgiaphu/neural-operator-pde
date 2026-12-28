# data error for the actual configs, worst viscosity end of every range
import numpy as np,sys,time
from nopde.solvers.burgers import solve_burgers
from nopde.solvers.navier_stokes import *
from nopde.solvers.initial_conditions import *
L=2*np.pi; rel=lambda a,b:np.sqrt(((a-b)**2).sum(tuple(range(2,a.ndim)))/(b**2).sum(tuple(range(2,b.ndim)))).max()
if sys.argv[1]=="b":
  for nu in (.02,.05,.2):
    ic=lambda n:random_field_1d(np.random.default_rng(77),32,n,8,2.,1.)
    kw=dict(length=L,dt_save=.1,n_snapshots=21); t=time.time()
    a=solve_burgers(ic(1024),nu,dt=1e-3,**kw); t=time.time()-t
    b=solve_burgers(ic(2048),nu,dt=5e-4,**kw)[...,::2]
    c=solve_burgers(ic(1024),nu,dt=5e-4,**kw)
    print("burgers nu",nu,"space+time",rel(a,b),"time only",rel(a,c),"sec/32traj",round(t,1),flush=True)
else:
  for nu in (2e-3,5e-3,2e-2):
    ic=lambda n:random_field_2d(np.random.default_rng(77),3,n,6,2.,1.); kw=dict(length=L,dt_save=.25,n_snapshots=21)
    t=time.time(); a=solve_navier_stokes(ic(128),nu,dt=.01,forcing=standard_forcing(128,L,.1),**kw); t=time.time()-t
    b=solve_navier_stokes(ic(256),nu,dt=.01,forcing=standard_forcing(256,L,.1),**kw)[...,::2,::2]
    c=solve_navier_stokes(ic(128),nu,dt=.005,forcing=standard_forcing(128,L,.1),**kw)
    print("ns nu",nu,"space",rel(a,b),"time",rel(a,c),"sec/3traj",round(t,1),flush=True)
