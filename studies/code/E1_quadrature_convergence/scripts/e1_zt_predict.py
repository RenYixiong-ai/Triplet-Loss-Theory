"""Fast trial states for the high-noise continuation in Figure 6.

The node-wise Newton steps below follow zt_quad.envelope_fast (same starts,
backtracking and tolerances). Use ONLY to propose states. The unmodified
ZeroTSolver.saddle_map and e1_zt_at.at_replicon0 certify all reported values.
"""
import math
from functools import lru_cache

import numpy as np
from numba import njit

from zt_core import grad_g
from zt_quad import START_RADII, envelope_fast


@lru_cache(maxsize=4)
def _directions(n, n_random, seed):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_random, n, 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-12)
    for i, v in enumerate(directions):
        v *= START_RADII[i % len(START_RADII)]
    return directions


@njit(cache=True)
def _soft(x, tau):
    return max(x, 0.0) + tau * math.log1p(math.exp(-abs(x) / tau))


@njit(cache=True)
def _minima(z, starts, margin, c, tau):
    # Coordinates here follow code/common/zt_core.py (anchor, negative, positive).
    out = np.empty_like(z)
    values = np.full(len(z), np.inf)
    for i in range(len(z)):
        a, b, p = z[i]
        for j in range(len(starts)):
            x, y, u = starts[j, i]
            for step in range(26):
                t, v, w = math.tanh(a+x), math.tanh(b+y), math.tanh(p+u)
                h, k, l = 1-t*t, 1-v*v, 1-w*w
                g = (t-w)**2 - (t-v)**2 + margin
                f = 1/(1 + math.exp(-g/tau))
                r = f*(1-f)/tau
                gx, gy, gu = 2*h*(v-w), 2*k*(t-v), 2*l*(w-t)
                rx, ry, ru = f*gx+x/c, f*gy+y/c, f*gu+u/c
                aa = 1/c - 2*f*t*gx + r*gx*gx
                bb = 1/c - 2*f*(k*k+v*gy) + r*gy*gy
                pp = 1/c + 2*f*(l*l-w*gu) + r*gu*gu
                ab, ap, bp = 2*f*h*k+r*gx*gy, -2*f*h*l+r*gx*gu, r*gy*gu
                # Cofactors of the symmetric three-dimensional Hessian.
                m00, m01, m02 = bb*pp-bp*bp, ap*bp-ab*pp, ab*bp-ap*bb
                m11, m12, m22 = aa*pp-ap*ap, ab*ap-aa*bp, aa*bb-ab*ab
                det = aa*m00 + ab*m01 + ap*m02
                norm2 = x*x + y*y + u*u
                val = _soft(g, tau) + norm2/(2*c)
                rn = math.sqrt(rx*rx+ry*ry+ru*ru)/(1+math.sqrt(norm2))
                if rn < 1e-11 or step == 25:
                    if (rn < 3e-8 and aa > 0 and m22 > 0 and det > 0
                            and val <= values[i] + 1e-13*max(1.,abs(values[i]))):
                        values[i] = val
                        out[i, 0], out[i, 1], out[i, 2] = x, y, u
                    break
                if abs(det) < 1e-25:
                    break
                dx = -(m00*rx + m01*ry + m02*ru)/det
                dy = -(m01*rx + m11*ry + m12*ru)/det
                du = -(m02*rx + m12*ry + m22*ru)/det
                scale = 1.
                for trial in range(10):
                    xx, yy, uu = x+scale*dx, y+scale*dy, u+scale*du
                    tt = math.tanh(a+xx)
                    gg = (tt-math.tanh(p+uu))**2 - (tt-math.tanh(b+yy))**2 + margin
                    phi = _soft(gg, tau) + (xx*xx+yy*yy+uu*uu)/(2*c)
                    if phi <= val + 1e-13*max(1.,abs(val)):
                        x, y, u = xx, yy, uu
                        break
                    scale *= .5
                else:
                    x, y, u = x-.5*c*rx, y-.5*c*ry, u-.5*c*ru
    return out, values


def trial_envelope(z, margin, c, tau, seed=0, n_random=20):
    grad = grad_g(z)
    starts = np.empty((3+n_random, len(z), 3))
    starts[0], starts[1], starts[2] = 0, -c*grad, c*grad
    starts[3:] = c * _directions(len(z), n_random, seed)
    u, psi = _minima(z, starts, margin, c, tau)
    if not np.isfinite(psi).all():
        return envelope_fast(z, margin, c, tau, seed=seed, n_random=n_random)
    zstar = z + u
    t, v, w = np.tanh(zstar).T
    g = (t-w)**2 - (t-v)**2 + margin
    return dict(u=u, psi=psi, zstar=zstar, n_fail=0, n_fallback=0,
                ghat=grad_g(zstar)/(1 + np.exp(-g[:, None]/tau)))
