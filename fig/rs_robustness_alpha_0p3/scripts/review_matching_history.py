"""Diagnose quadrature-centre history at fixed state; production remains read-only."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
for key, sub in [('TMPDIR','tmp'),('MPLCONFIGDIR','tmp/matplotlib'),('XDG_CACHE_HOME','tmp/cache')]:
    os.environ[key] = str(ROOT/sub)
import numpy as np
from rs_core import Params, RSCore

with (ROOT/'logs/review_matching_history.log').open('w') as fh:
    def log(*args):
        s=' '.join(map(str,args));print(s,flush=True);fh.write(s+'\n');fh.flush()
    p=Params(alpha=.3,delta=.6,dF=1.,n_v=12,n_u=6)
    warm=RSCore(p)
    out=warm.solve(tol=1e-11,max_iter=500,multistart=False)
    x=np.array([out['M'],out['q'],out['Q']])
    fw,sw=warm.rs_map(x)
    wc=warm._w_star.copy()
    cold=RSCore(p)
    fc,sc=cold.rs_map(x)
    cc=cold._w_star.copy()
    log('STATE',x,'reported',out['residual'])
    log('WARM residual',np.linalg.norm(fw-x)/(1+np.linalg.norm(x)),'AT',sw['lamAT'])
    log('COLD residual',np.linalg.norm(fc-x)/(1+np.linalg.norm(x)),'AT',sc['lamAT'])
    log('map discrepancy norm',np.linalg.norm(fw-fc)/(1+np.linalg.norm(x)))
    dist=np.linalg.norm(wc-cc,axis=1)
    log('center discrepancy max',dist.max(),'nodes_gt_1e-4',np.sum(dist>1e-4),'of',len(dist))
    chi=p.delta**2*(x[1]-x[2])
    zbar=p.m*warm.y[None,:]*x[0]+p.delta*np.sqrt(x[2])*warm.v
    psw=warm._psi(zbar,chi,wc);psc=cold._psi(zbar,chi,cc)
    j=int(np.argmax(dist))
    log('example v',warm.v[j],'wv',warm.wv[j], 'warm center',wc[j],'cold center',cc[j],
        'Psi warm',psw[j],'Psi cold',psc[j])
    # Same centres, higher inner order: examines path sensitivity, not an accepted solution.
    p8=Params(alpha=.3,delta=.6,dF=1.,n_v=12,n_u=8)
    highwarm=RSCore(p8);highwarm._w_star=wc.copy()
    highcold=RSCore(p8);highcold._w_star=cc.copy()
    fwh,swh=highwarm.rs_map(x);fch,sch=highcold.rs_map(x)
    log('INNER ORDER 8 fixed-state warm residual',np.linalg.norm(fwh-x)/(1+np.linalg.norm(x)),
        'cold residual',np.linalg.norm(fch-x)/(1+np.linalg.norm(x)),
        'map discrepancy',np.linalg.norm(fwh-fch)/(1+np.linalg.norm(x)),
        'AT warm/cold',swh['lamAT'],sch['lamAT'])
