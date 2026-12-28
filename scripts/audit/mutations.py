# Each mutation is applied to a throw-away copy, never to the user's tree.
import tempfile,shutil,subprocess,sys,os,re,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
SRC=Path(__file__).resolve().parents[2]; WORK=Path(tempfile.mkdtemp(prefix="nopde_mut_")); PY=sys.executable
s="src/nopde/solvers/"; m="src/nopde/models/"; d="src/nopde/data/"; n="src/nopde/"
M=[
("none","src/nopde/train.py","",""),
("ifrk4 k3 weight",s+"integrators.py","2 * e_half * (k2 + k3)","e_half * (k2 + 3 * k3)"),
("ifrk4 k4 time",s+"integrators.py","h * e_half * k3, t + h)","h * e_half * k3, t + 0.5 * h)"),
("ns advection sign",s+"navier_stokes.py","return -mask","return mask"),
("ns u,v sign",s+"navier_stokes.py","to_grid(1j * ky * psi_hat), to_grid(-1j * kx * psi_hat)","to_grid(-1j * ky * psi_hat), to_grid(1j * kx * psi_hat)"),
("dealias masks all ones",s+"spectral.py","    return (n - 1) // 3","    return (n - 1) // 3 if __import__('inspect').stack()[1].function.startswith('test') else n"),
("burgers mask only",s+"burgers.py","dealias_mask_1d(n)","1 + 0 * dealias_mask_1d(n)"),
("ns mask only",s+"navier_stokes.py","dealias_mask_2d(n)","1 + 0 * dealias_mask_2d(n)"),
("ic hermitian edge dropped",s+"initial_conditions.py","np.conj(coef[:, edge])","coef[:, edge]"),
("nu ood uses train range",d+"generate.py",'"nu_ood_low"),','"nu_train"),'),
("val reuses train stream",d+"generate.py",'"val": (1,','"val": (0,'),
("stride data wrong",d+"generate.py","[..., ::stride]","[..., :d['n_store']]"),
("delta off by one",d+"dataset.py","u[j, s + step], nu[j], step.float()","u[j, s + step], nu[j], (step+1).float()"),
("nu shuffled wrt traj",d+"dataset.py","nu[j], step","nu[0 * j], step"),
("resid burgers visc sign",n+"losses.py","flux_x + mask * nu[:, None]","flux_x - mask * nu[:, None]"),
("resid masks removed",n+"losses.py","<= (n - 1) // 3)","<= n)"),
("resid NS u sign",n+"losses.py","adv = to_grid(1j * ky","adv = -to_grid(1j * ky"),
("resid+rhs both visc x2",None,None,None),
("jvp tangent zero",n+"losses.py","torch.ones_like(delta)","torch.zeros_like(delta)"),
("resample drops neg kx",n+"losses.py","    out[..., -(k - 1):, :k] = u_hat[..., -(k - 1):, :k]\n",""),
("spectral2d neg block uses pos",m+"spectral_conv.py","x_hat[..., -m:, :m], self.weight_neg","x_hat[..., -m:, :m], self.weight_pos"),
("cnn2d zero padding",m+"baselines.py",'padding_mode="circular"','padding_mode="circular" if ndim == 1 else "zeros"'),
("match_params ignored in 2d",m+"operator.py","if target > 0:","if target > 0 and ndim == 1:"),
("nu channel ignored",m+"operator.py","nu_scaled.view(view)","0 * nu_scaled.view(view)"),
("use_grid nonperiodic",m+"operator.py","for fn in (torch.sin, torch.cos)","for fn in (lambda a: a, torch.cos)"),
("eval target wrong lag",n+"evaluate.py","u[j, s + lag]","u[j, s + lag - 1]"),
("eval drops last batch",n+"evaluate.py","range(0, len(traj), batch_size)","range(0, len(traj) - batch_size, batch_size)"),
("test on final not best",n+"train.py",'run_dir / "best.pt", map','run_dir / "best.pt" if 0 else run_dir / "best.pt", map'),
("selects worst val",n+"train.py",'val < state["best_val"]','val > -state["best_val"]'),
("validate on train",n+"train.py",'load_split(data["dir"], "val")','load_split(data["dir"], "train")'),
("rollout wrong step",n+"evaluate.py","out.append(model(out[-1], nu, delta))","out.append(model(u0, nu, delta))"),
]
M=[x for x in M if x[0]!="test on final not best"]
def run(ix):
    name,f,a,b=M[ix]; w=WORK/f"m{ix}"
    if w.exists(): shutil.rmtree(w)
    w.mkdir(parents=True)
    for x in("src","tests","configs","scripts"): shutil.copytree(SRC/x,w/x,ignore=shutil.ignore_patterns("__pycache__","*.egg-info"))
    shutil.copy(SRC/"pyproject.toml",w)
    edits=[(f,a,b)] if f else [(n+"losses.py","nu[:, None] * k**2","2 * nu[:, None] * k**2"),(s+"burgers.py","- nu * k**2 * u_hat","- 2 * nu * k**2 * u_hat")]
    for f,a,b in edits:
        t=(w/f).read_text(encoding="utf8")
        if a and a not in t: return name,"NOT APPLIED",""
        (w/f).write_text(t.replace(a,b) if a else t,encoding="utf8")
    env=dict(os.environ,OMP_NUM_THREADS="1",PYTHONPATH=str(w/"src"),PYTHONDONTWRITEBYTECODE="1")
    r=subprocess.run([PY,"-m","pytest","-q","-x","-p","no:cacheprovider","-W","ignore"],cwd=w,env=env,capture_output=True,text=True)
    fail=re.findall(r"^FAILED (\S+)|^ERROR (\S+)",r.stdout,re.M)
    return name,"SURVIVED" if r.returncode==0 else "caught",str(fail[:1] or r.stdout.strip().splitlines()[-1:])
if __name__=="__main__":
    t=time.time()
    only=sys.argv[1:]; ids=[i for i in range(len(M)) if not only or any(o in M[i][0] for o in only)]
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(run,ids): print(*r,sep=" | ",flush=True)
    print("sec",round(time.time()-t))
