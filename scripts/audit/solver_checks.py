# Independent checks: references written from the PDEs, not from nopde helpers.
import numpy as np, sys
from nopde.solvers.burgers import solve_burgers, burgers_rhs
from nopde.solvers.cole_hopf import cole_hopf
from nopde.solvers.integrators import integrate
from nopde.solvers.navier_stokes import *
from nopde.solvers.initial_conditions import *
L=2*np.pi
# 1 scalar ODE v'=Lv+v^2 (Bernoulli) exact, order
lam=-3.0; v0=np.array([1.0]); T=1.0
exact=1/((1/v0+1/lam)*np.exp(-lam*T)-1/lam)
e=[abs(integrate(v0,np.array([lam]),lambda v,t:v*v,h,T,2)[-1]-exact)[0] for h in (.1,.05,.025,.0125)]
print("IFRK4 Bernoulli err",e,"order",np.log2(np.array(e[:-1])/e[1:]))
# time-dependent forcing: v'=-v+cos t => exact .5(cos+sin)+C e^-t
ex=.5*(np.cos(1)+np.sin(1))-.5*np.exp(-1)
e=[abs(integrate(np.array([0.]),np.array([-1.]),lambda v,t:np.cos(t)+0*v,h,1.,2)[-1]-ex)[0] for h in (.1,.05,.025)]
print("IFRK4 forced err",e,np.log2(np.array(e[:-1])/e[1:]))
# 2 Cole-Hopf by brute quadrature of heat kernel at a few x (independent of FFT)
u0f=lambda x:np.sin(x)+.5*np.cos(2*x); U=lambda x:-np.cos(x)+.25*np.sin(2*x)
nu,t=0.1,1.0; n=256; x=np.arange(n)*L/n
y=np.linspace(-12,12,48001)
def ch(xx):
    g=-U(xx-y)/(2*nu)-y*y/(4*nu*t); g=np.exp(g-g.max()); return np.sum(y/t*g)/np.sum(g)
ref=np.array([ch(a) for a in x[::16]])
print("ColeHopf vs heat kernel",abs(cole_hopf(u0f(x),nu,t,L)[::16]-ref).max(),
 "solver vs heat kernel",abs(solve_burgers(u0f(x),nu,length=L,dt=2e-3,dt_save=1.,n_snapshots=2)[0,1,::16]-ref).max())
# 3 NS rhs vs an O(h^4)-free check: high-order FD on analytic general field
n=64; x=np.arange(n)*L/n; X,Y=np.meshgrid(x,x,indexing="ij")
rng=np.random.default_rng(5); w=0*X; u=0*X; v=0*X; wx=0*X; wy=0*X; lap=0*X
for a in range(-4,5):
  for b in range(-4,5):
    if (a,b)==(0,0): continue
    A,p=rng.normal(),rng.uniform(0,L); th=a*X+b*Y+p; k2=a*a+b*b
    w+=A*np.cos(th); wx-=a*A*np.sin(th); wy-=b*A*np.sin(th); lap-=k2*A*np.cos(th)
    u-=b*A*np.sin(th)/k2; v+=a*A*np.sin(th)/k2   # psi=A cos/k2,u=psi_y,v=-psi_x
r=ns_rhs(w,.03,L); print("NS rhs vs analytic random field",abs(r-(-(u*wx+v*wy)+.03*lap)).max(),"scale",abs(r).max())
uu,vv=velocity(w,L); print("velocity",abs(uu-u).max(),abs(vv-v).max())
# curl check: v_x-u_y=w is implied by lap psi=-w ; circular check with asymmetry x/y covered by random field
# 4 conservation inviscid: enstrophy, energy, mean
w0=random_field_2d(np.random.default_rng(1),1,64,6,2.,1.)
s=solve_navier_stokes(w0,0.0,length=L,dt=.01,dt_save=1.,n_snapshots=3)[0]
def en(w): a,b=velocity(w,L); return (a*a+b*b).mean()/2
print("inviscid enstrophy drift",(s**2).mean((1,2))/(s[0]**2).mean()-1,"energy",[en(a)/en(s[0])-1 for a in s],"mean",abs(s.mean((1,2))).max())
u0=random_field_1d(np.random.default_rng(1),1,128,4,2.,.3)
s=solve_burgers(u0,0.0,length=L,dt=.002,dt_save=.2,n_snapshots=6)[0]
print("inviscid burgers energy drift",(s**2).mean(1)/(s[0]**2).mean()-1)
# 5 ICs
for f,nm in((random_field_1d,"1d"),(random_field_2d,"2d")):
    a=f(np.random.default_rng(0),4000 if nm=="1d" else 1500,32,8 if nm=="1d" else 6,2.,1.)
    print("IC",nm,"rms",np.sqrt((a**2).mean()),"max|.|",abs(a).max(), "p99 max",np.percentile(abs(a.reshape(len(a),-1)).max(1),99))
