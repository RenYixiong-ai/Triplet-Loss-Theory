"""Read-only audit of production data; writes only this workspace's review log.

Run: PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
     python3 fig/rs_robustness_alpha_0p3/scripts/review_checks.py
Does not overwrite production data, figures, or original validation logs.
"""
import os
import sys
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
for key, sub in [('TMPDIR', 'tmp'), ('MPLCONFIGDIR', 'tmp/matplotlib'),
                 ('XDG_CACHE_HOME', 'tmp/cache')]:
    os.environ[key] = str(ROOT / sub)
    (ROOT / sub).mkdir(parents=True, exist_ok=True)

import numpy as np
from scipy.special import ndtr, ndtri, erf, roots_hermitenorm
from scipy.integrate import quad
from rs_core import Params, RSCore, local_quantities

LOG = ROOT / 'logs/review_checks.log'
LOG.parent.mkdir(exist_ok=True)
fh = LOG.open('w')


def log(*args):
    line = ' '.join(str(a) for a in args)
    print(line, flush=True)
    fh.write(line + '\n')
    fh.flush()


def load(name):
    with np.load(ROOT / 'data' / name, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def moments(a, b, order=512):
    nodes, weights = roots_hermitenorm(order)
    weights /= np.sqrt(2*np.pi)
    t = np.tanh(np.asarray(a)[..., None] + np.asarray(b)[..., None] * nodes)
    mu, nu = t @ weights, (t*t) @ weights
    return mu, nu, 2*(nu+mu*mu), 2*(nu-mu*mu)


def attacks(M, Q, axis, kind):
    r = M / np.sqrt(Q)
    v = Q-M*M
    R1 = np.sqrt(2*v/np.pi)*np.exp(-M*M/(2*v)) + M*erf(M/np.sqrt(2*v))
    if kind == 'G':
        b = np.sqrt(Q)*np.sqrt(.6**2 + axis**2)
        a = M*np.ones_like(axis)
        acc = ndtr(r/np.sqrt(.6**2+axis**2))
    else:
        a = M - axis*R1
        b = .6*np.sqrt(Q)*np.ones_like(axis)
        acc = ndtr((r-axis*R1/np.sqrt(Q))/.6)
    mu, nu, dm, dp = moments(a, b)
    return acc, mu, nu, dm, dp


def thresholds(M, Q):
    r = M/np.sqrt(Q)
    v = Q-M*M
    R1 = np.sqrt(2*v/np.pi)*np.exp(-M*M/(2*v)) + M*erf(M/np.sqrt(2*v))
    gamma = R1/np.sqrt(Q)
    out = {'ec': r/gamma}
    for A in (.85, .75):
        z = ndtri(A)
        out['G'+str(A)] = np.sqrt((r/z)**2-.36) if r >= .6*z else np.nan
        out['F'+str(A)] = (r-.6*z)/gamma if r >= .6*z else np.nan
    return out


cfg = json.loads((ROOT/'config/robustness.json').read_text())
c = load('robustness_clean_delta0p6.npz')
g = load('robustness_gaussian_delta0p6.npz')
f = load('robustness_fgsm_delta0p6.npz')
log('AUDIT: local read-only production checks; no AT/global-branch proof implied.')
for p in sorted((ROOT/'data').glob('*.npz')):
    log('SHA256', p.name, hashlib.sha256(p.read_bytes()).hexdigest())
log('CONFIG', cfg)
log('SAVED CLEAN CONFIG', c['cfg'])
log('COUNTS', len(c['dF']), int(c['converged'].sum()), 'branch_values', np.unique(c['branch']))
for key in ('M', 'Q', 'q', 'A', 'residual', 'lamAT', 'KAT'):
    log('RANGE', key, float(c[key].min()), float(c[key].max()))
log('PHYSICAL', 'Q>0', bool(np.all(c['Q']>0)), 'Q>=q', bool(np.all(c['Q']>=c['q'])),
    'q>=M2', bool(np.all(c['q']>=c['M']**2)), 'M>=0', bool(np.all(c['M']>=0)))
log('GRID', 'dF', np.max(abs(c['dF']-np.linspace(0,4.5,91))),
    'G equals clean', np.array_equal(g['dF'],c['dF']), 'F equals clean', np.array_equal(f['dF'],c['dF']))

for d,kind,axiskey in ((g,'G','sigma'),(f,'F','eps')):
    errors = np.zeros(5)
    for i in range(len(c['dF'])):
        vals = attacks(c['M'][i], c['Q'][i], d[axiskey], kind)
        for j,key in enumerate(('Acc','mu','nu','Dm2','Dp2')):
            errors[j] = max(errors[j], np.max(abs(vals[j]-d[key][i])))
    log('ATTACK INDEPENDENT RECOMPUTE', kind, 'max_err_Acc_mu_nu_Dm2_Dp2', errors.tolist())
    log('ATTACK GRID',kind,'shape',d['Acc'].shape,'axis_err',np.max(abs(d[axiskey]-np.linspace(0,1.5,151))))
    log('MONOTONIC Acc',kind, bool(np.all(np.diff(d['Acc'],axis=1)<=1e-14)))
    log('GEOMETRY',kind,'Dm2 range',d['Dm2'].min(),d['Dm2'].max(),
        'Dp2 range',d['Dp2'].min(),d['Dp2'].max(),
        'gap identity max', np.max(abs(d['Dm2']-d['Dp2']-4*d['mu']**2)),
        'all mask true',bool(np.all(d['mask'])), 'all finite',all(np.all(np.isfinite(d[k])) for k in ('Acc','mu','nu','Dm2','Dp2')))
    for A,suffix in ((.85,'085'),(.75,'075')):
        th=d[axiskey+'_'+suffix]
        finite=np.isfinite(th)
        ref=[thresholds(M,Q)[kind+str(A)] for M,Q in zip(c['M'],c['Q'])]
        log('THRESHOLD',kind,A,'count',finite.sum(),'mask_equal',np.array_equal(finite,np.isfinite(ref)),
            'max_error', np.nanmax(abs(th-ref)))
        scored=ndtr(c['kappa'][finite]/np.sqrt(.36+th[finite]**2)) if kind=='G' else ndtr((c['kappa'][finite]-th[finite]*c['gamma1'][finite])/.6)
        log('THRESHOLD accuracy error',kind,A,np.max(abs(scored-A)))

for key in ('Acc','mu','nu','Dm2','Dp2'):
    log('ZERO ATTACK MATCH',key,np.max(abs(g[key][:,0]-f[key][:,0])))
ec=f['eps_c']
ec_acc=ndtr((c['M']-ec*c['R1'])/(.6*np.sqrt(c['Q'])))
mu,nu,dm,dp=moments(c['M']-ec*c['R1'], .6*np.sqrt(c['Q']))
log('EXACT REVERSAL', 'max Acc-0.5',np.max(abs(ec_acc-.5)),'max mu',np.max(abs(mu)), 'max gap',np.max(abs(dm-dp)))

# Adaptive quadrature uses a different integration method from production GH.
for i in (0,20,90):
    a=float(c['M'][i]); b=float(np.sqrt(c['Q'][i])*np.sqrt(.36+1.5**2))
    gaussian=lambda u: np.exp(-u*u/2)/np.sqrt(2*np.pi)
    mu=quad(lambda u: np.tanh(a+b*u)*gaussian(u),-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)[0]
    nu=quad(lambda u: np.tanh(a+b*u)**2*gaussian(u),-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)[0]
    log('ADAPTIVE G max sigma',c['dF'][i], 'distance errors',2*(nu+mu*mu)-g['Dm2'][i,-1],2*(nu-mu*mu)-g['Dp2'][i,-1])

# Finite-difference Hessian checks avoid simply duplicating analytic derivatives.
z=np.array([[.31,-.62,.27]])
_, grad,hess=local_quantities(z,1.,.25)
dh=np.zeros((3,3)); eps=1e-5
for j in range(3):
    dz=np.zeros((1,3));dz[0,j]=eps
    dh[:,j]=(local_quantities(z+dz,1.,.25)[1][0]-local_quantities(z-dz,1.,.25)[1][0])/(2*eps)
log('LOCAL HESSIAN finite-difference max err',np.max(abs(dh-hess[0])))

fixed=dict(m=1.,beta=20.,lam=.8,tau=.25,alpha=.3,delta=.6)
fresh=[]; at=[]; ast=[]
for i,df in enumerate(c['dF']):
    core=RSCore(Params(**fixed,dF=float(df),n_v=10,n_u=5))
    state=np.array([c['M'][i],c['Q'][i],c['q'][i]])
    fs, st=core.rs_map(state)
    rr=float(np.linalg.norm(fs-state)/(1+np.linalg.norm(state)))
    fresh.append(rr);at.append(st['lamAT']);ast.append(st['A'])
    if i%15==0 or rr>1e-10:
        log('FRESH',df,rr,'saved',c['residual'][i],'AT',st['lamAT'])
log('FRESH SUMMARY','max',max(fresh),'count_gt_1e-10',sum(x>1e-10 for x in fresh),
    'argmax dF',c['dF'][int(np.argmax(fresh))], 'AT range',min(at),max(at),
    'AT saved diff',np.max(abs(np.array(at)-c['lamAT'])))

# Same specified higher order as the original validation; no production overwrite.
for df in (0.,1.,4.5):
    i=int(np.argmin(abs(c['dF']-df)))
    core=RSCore(Params(**fixed,dF=df,n_v=12,n_u=6))
    out=core.solve(tol=1e-11,max_iter=500,multistart=False)
    state=np.array([out['M'],out['q'],out['Q']])
    cold=RSCore(core.p)
    fs,st=cold.rs_map(state)
    res=float(np.linalg.norm(fs-state)/(1+np.linalg.norm(state)))
    log('CROSS ORDER SOLUTION',df,out,'fresh residual',res,'fresh AT',st['lamAT'])
    for d,kind,axiskey in ((g,'G','sigma'),(f,'F','eps')):
        vals=attacks(out['M'],out['q'],d[axiskey],kind)
        err={key:float(np.max(abs(vals[j]-d[key][i]))) for j,key in enumerate(('Acc','mu','nu','Dm2','Dp2'))}
        log('CROSS ORDER ATTACK ERRORS',df,kind,err)
    obs=moments(out['M'],.6*np.sqrt(out['q']))
    log('CROSS ORDER CLEAN ERRORS',df,'Acc',abs(ndtr(out['M']/np.sqrt(out['q'])/.6)-g['Acc'][i,0]),
        'Dm2',abs(obs[2]-g['Dm2'][i,0]), 'Dp2',abs(obs[3]-g['Dp2'][i,0]))
    oldth=thresholds(c['M'][i],c['Q'][i]); newth=thresholds(out['M'],out['q'])
    log('CROSS ORDER THRESHOLD ERRORS',df,{k:abs(newth[k]-oldth[k]) for k in newth})

log('DONE: review checks completed; interpret tolerances in REVIEW.md.')
fh.close()
