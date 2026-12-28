import numpy as np,torch,time,os,tempfile
TMP=os.path.join(tempfile.mkdtemp(),"last.pt")
from nopde.solvers.burgers import *; from nopde.solvers.initial_conditions import *; from nopde.losses import *
torch.set_num_threads(1); L=2*np.pi
rng=np.random.default_rng(9); u0=random_field_1d(rng,300,256,8,2.,1.); nu=np.exp(rng.uniform(np.log(.05),np.log(.2),300))
s=solve_burgers(u0,nu,length=L,dt=5e-3,dt_save=.02,n_snapshots=51); x=np.arange(256)*L/256
p=np.tile(x,(300,1)); 
for i in range(50):
    f=lambda q,a:np.stack([np.interp(q[j]%L,np.r_[x,L],np.r_[a[j],a[j,0]]) for j in range(300)])
    v=f(p,s[:,i]); p=p+.02*f(p+.01*v,(s[:,i]+s[:,i+1])/2)
D=abs(p-x).max(1); print("(b) max characteristic displacement over Delta=1: median %.2f p95 %.2f, share>1.571rad %.2f"%(np.median(D),np.percentile(D,95),(D>1.571).mean()))
# benchmark bias: accurate n=256 solver, truncated vs subsampled to 64
ref=solve_burgers(random_field_1d(np.random.default_rng(9),40,1024,8,2.,1.),.05,length=L,dt=1e-3,dt_save=1.,n_snapshots=2)[:,1]
ic=random_field_1d(np.random.default_rng(9),40,256,8,2.,1.); sol=torch.from_numpy(solve_burgers(ic,.05,length=L,dt=2e-3,dt_save=1.,n_snapshots=2)[:,1]); T=torch.from_numpy(ref[:,::16].copy())
print("(c2) solver n=256 vs target@64: truncate",relative_l2(spectral_resample(sol,64,1),T).mean().item(),"subsample",relative_l2(sol[:,::4],T).mean().item())
import nopde.solvers.burgers as B, nopde.solvers.navier_stokes as N
for n in (64,256):
    for dt in (np.float64,np.float32):
        a=np.random.default_rng(0).standard_normal((20,n,n)).astype(dt); t=time.perf_counter()
        for _ in range(60): np.fft.irfft2(np.fft.rfft2(a),s=(n,n))
        print("(k) fft2 n",n,dt.__name__,round(time.perf_counter()-t,3))
torch.save({"a":torch.zeros(9999)},TMP); d=open(TMP,"rb").read(); open(TMP,"wb").write(d[:len(d)//2])
try: torch.load(TMP)
except Exception as e: print("(j) truncated last.pt:",type(e).__name__)
for n in(250,500,1000): print("(d) n_train",n,"steps",100*(-(-n*8//32)))
