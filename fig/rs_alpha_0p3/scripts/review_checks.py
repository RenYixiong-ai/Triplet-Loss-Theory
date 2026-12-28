"""Read-only audit of saved results; writes only its review log in this workspace."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
os.environ['TMPDIR'] = str(ROOT / 'tmp')
os.environ['MPLCONFIGDIR'] = str(ROOT / 'tmp/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(ROOT / 'tmp/cache')

import numpy as np
from scipy.optimize import brentq
from rs_solver import gh_grid_3d, rs_map, observables, local_fields_and_derivs

lines = []

def log(*args):
    line = ' '.join(map(str, args))
    print(line, flush=True)
    lines.append(line)

def evaluate(state, delta, df, nv, nu):
    v, vw = gh_grid_3d(nv)
    u, uw = gh_grid_3d(nu)
    out = rs_map(1., delta, .3, 20., .8, .25, df, *state, v, vw, u, uw)
    fs = np.array([out[k] for k in ('M', 'Q', 'q')])
    residual = np.linalg.norm(fs - state) / (1 + np.linalg.norm(state))
    return residual, out


d = np.load(ROOT / 'data/rs_alpha_0p3_scan.npz')
c = d['converged'].astype(bool)
log('Accepted / failed:', c.sum(), (~c).sum())
for i, j in np.argwhere(c & (d['M'] < 0)):
    log('NEGATIVE M:', 'Delta', d['Delta'][i], 'dF', d['dF'][j],
        {k: float(d[k][i, j]) for k in ('M', 'Q', 'q', 'Acc')})

v, vw = gh_grid_3d(8)
u, uw = gh_grid_3d(6)
fresh = []
for i, j in np.argwhere(c):
    state = np.array([d[k][i, j] for k in ('M', 'Q', 'q')])
    out = rs_map(1., d['Delta'][i], .3, 20., .8, .25, d['dF'][j],
                 *state, v, vw, u, uw)
    fs = np.array([out[k] for k in ('M', 'Q', 'q')])
    fresh.append(np.linalg.norm(fs - state) / (1 + np.linalg.norm(state)))
log('Fresh residual all accepted: max', max(fresh), '>1e-10', sum(x > 1e-10 for x in fresh))

for delta, df in [(.5, 1.), (.9, 1.5), (1.3, 3.), (1.5, 1.)]:
    i = np.argmin(abs(d['Delta'] - delta))
    j = np.argmin(abs(d['dF'] - df))
    state = np.array([d[k][i, j] for k in ('M', 'Q', 'q')])
    for nv, nu in [(8, 6), (10, 8), (12, 10), (14, 12)]:
        res, out = evaluate(state, delta, df, nv, nu)
        log('REFINED MAP:', delta, df, (nv, nu), 'residual', res, 'A', out['A'])
    if delta == 1.3:
        for n in (64, 128, 256):
            x, w = np.polynomial.hermite.hermgauss(n)
            z = state[0] + delta * np.sqrt(state[1]) * np.sqrt(2) * x
            t = np.tanh(z)
            mu, nu = np.sum(w*t)/np.sqrt(np.pi), np.sum(w*t*t)/np.sqrt(np.pi)
            log('OBSERVABLE REFINEMENT:', n, 'Dm2', 2*(nu+mu*mu), 'Dp2', 2*(nu-mu*mu))

# M=q=0 is a symmetry-invariant subspace. Solve Q*A(Q)=1 without
# iterating the potentially noncontracting fixed-point map or crossing its poles.
for delta, df in [(1.5, 2.), (2., 3.)]:
    for nu in (6, 12, 24, 40):
        v, vw = np.zeros((1, 3)), np.ones(1)
        u, uw = gh_grid_3d(nu)
        def result(Q):
            return rs_map(1., delta, .3, 20., .8, .25, df,
                          0., Q, 0., v, vw, u, uw)
        def equation(Q):
            return Q * result(Q)['A'] - 1
        grid = np.geomspace(.001, 4, 80)
        vals = [equation(Q) for Q in grid]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
            if fa * fb < 0:
                Q = brentq(equation, a, b, xtol=1e-14)
                out = result(Q)
                res = np.linalg.norm(np.array([out[k] for k in ('M', 'Q', 'q')])
                                     - [0., Q, 0.]) / (1 + Q)
                log('FAILED-POINT ROOT:', delta, df, 'nu', nu, 'M=0 q=0 Q', Q,
                    'A', out['A'], 'residual', res)
                break
        else:
            log('No bracket found:', delta, df, nu)

# Independent finite differences in physical fields check H_i and H_ii.
def h(z):
    t = np.tanh(z)
    g = (t[0]-t[2])**2 - (t[0]-t[1])**2 + 1.5
    return .25*np.logaddexp(0., g/.25)
z = np.array([.31, -.62, .27])
derivs = local_fields_and_derivs(1., 1., 0., 1., 1., z[None, :], np.zeros((1, 3)), 1.5, .25)
for k in range(3):
    shift = np.zeros(3)
    shift[k] = 1e-4
    first = (h(z+shift)-h(z-shift))/(2e-4)
    second = (h(z+shift)-2*h(z)+h(z-shift))/1e-8
    log('DERIVATIVE CHECK:', k+1, 'first_abs_error', abs(first-derivs[f'H{k+1}'][0, 0]),
        'second_abs_error', abs(second-derivs[f'H{k+1}{k+1}'][0, 0]))

(ROOT / 'logs/review_checks.log').write_text('\n'.join(lines)+'\n')
