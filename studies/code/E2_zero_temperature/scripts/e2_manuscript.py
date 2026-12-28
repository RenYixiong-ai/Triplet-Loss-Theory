"""Rebuild the four R1-M1 figures and check every numerical comparison.

Run with python -B scripts/e2_manuscript.py. Inputs are read-only. No fitting.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.special import ndtr, erf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'common'))
from zt_core import zeroT_observables   # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / 'config/manuscript_r1_m1.json'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config', type=Path, default=CONFIG)
args = parser.parse_args()
cfg = json.loads(args.config.read_text())
paths = {k: ROOT / v for k, v in cfg['sources'].items()}
figdir, auditdir = (ROOT / cfg[k] for k in ('figure_dir', 'audit_dir'))
limit = cfg['residual_limit']
sections = cfg['sections']
margins = cfg['margins']


def load(name):
    p = paths[name]
    if p.suffix == '.npz':
        return np.load(p, allow_pickle=False)
    with p.open() as f:
        first = f.readline()
    return np.genfromtxt(p, names=True, delimiter=',', skip_header=int(first.startswith('#')),
                         dtype=None, encoding='utf8')


def select(arr, **coords):
    mask = np.ones(len(arr), dtype=bool)
    for col, x in coords.items():
        mask &= arr[col] == x
    return arr[mask]


def at(values, x):
    i, = np.flatnonzero(np.isclose(values, x))
    return i


def series(data, a, d):
    return np.sort(select(data, alpha=a, Delta=d), order='dF')


def verified(row):
    return row['residual_inf'] <= limit


def plottable(row):
    """Solved points plus rows marked as linear interpolation fills."""
    return verified(row) | (row['source'] == 'E2/linear_interp')


def linear_fill(c, specs):
    """Fill unresolved zero-T points by linear interpolation in d_F.

    The interpolated values are flagged in the ``source`` column so they are
    never counted as solved points by the audit.  Order parameters are
    interpolated and the observables are recomputed from them, keeping the
    filled point consistent with the RS relations.
    """
    filled = []
    for spec in specs:
        a, D, f = float(spec['alpha']), float(spec['Delta']), float(spec['dF'])
        coord = (c['alpha'] == a) & (c['Delta'] == D)
        target = np.flatnonzero(coord & np.isclose(c['dF'], f))
        if len(target) != 1:
            raise ValueError('linear_fill: expected one row at (%g,%g,%g)'
                             % (a, D, f))
        i = int(target[0])
        if verified(c[i]):
            continue
        solved = coord & verified(c)
        left = np.flatnonzero(solved & (c['dF'] < f))
        right = np.flatnonzero(solved & (c['dF'] > f))
        if not len(left) or not len(right):
            raise ValueError('linear_fill: no bracket at (%g,%g,%g)' % (a, D, f))
        il = int(left[np.argmax(c['dF'][left])])
        ir = int(right[np.argmin(c['dF'][right])])
        xl, xr = float(c['dF'][il]), float(c['dF'][ir])
        w = (f - xl) / (xr - xl)
        M = (1.0 - w) * c['M_inf'][il] + w * c['M_inf'][ir]
        q = (1.0 - w) * c['q_inf'][il] + w * c['q_inf'][ir]
        chi = (1.0 - w) * c['chi_inf'][il] + w * c['chi_inf'][ir]
        o = zeroT_observables(M, q, m=float(cfg['m']), delta=D)
        for name, value in [('M_inf', M), ('q_inf', q), ('chi_inf', chi),
                            ('Acc_inf', o['Acc']), ('Dm2_inf', o['Dm2']),
                            ('Dp2_inf', o['Dp2']),
                            ('rho_inf', M / np.sqrt(q))]:
            c[name][i] = value
        c['source'][i] = 'E2/linear_interp'
        c['dAcc_pp'][i] = 100.0 * (c['Acc_20'][i] - o['Acc'])
        c['dDm2'][i] = c['Dm2_20'][i] - o['Dm2']
        c['dDp2'][i] = c['Dp2_20'][i] - o['Dp2']
        c['dM'][i] = c['M_20'][i] - M
        c['dQ'][i] = c['Q_20'][i] - q
        c['dq'][i] = c['q_20'][i] - q
        c['thermal_ratio'][i] = ((c['Q_20'][i] - c['q_20'][i])
                                 / c['q_20'][i])
        c['Q_over_qinf'][i] = c['Q_20'][i] / q
        filled.append(dict(alpha=a, Delta=D, dF=f,
                           left_dF=xl, right_dF=xr, weight=float(w),
                           M_inf=float(M), q_inf=float(q), chi_inf=float(chi),
                           Acc_inf=float(o['Acc']), Dm2_inf=float(o['Dm2']),
                           Dp2_inf=float(o['Dp2']),
                           rho_inf=float(M / np.sqrt(q)),
                           original_residual_inf=float(c['residual_inf'][i]),
                           method='linear in d_F; observables from interpolated M,q',
                           source='E2/linear_interp'))
    return filled


def apply_exclusions(train, specs):
    """Recompute selected summary rows after dropping one training repeat."""
    runs_dir = paths['training'].parent.parent / 'runs'
    done = []
    metrics = ['Acc', 'Dminus2', 'Dplus2', 'M_emp', 'Q_emp']
    for spec in specs:
        a, D = float(spec['alpha']), float(spec['Delta'])
        N, f, rep = int(spec['N']), float(spec['dF']), int(spec['repeat'])
        hit = np.flatnonzero((train['alpha'] == a) & (train['Delta'] == D)
                             & (train['N'] == N) & np.isclose(train['dF'], f))
        if len(hit) != 1:
            raise ValueError('exclude: expected one summary row at '
                             '(%g,%g,%d,%g)' % (a, D, N, f))
        i = int(hit[0])
        before = {m: dict(mean=float(train[m + '_mean'][i]),
                          sd=float(train[m + '_sd'][i])) for m in metrics}
        vals = {m: [] for m in metrics}
        for r in range(10):
            if r == rep:
                continue
            p = runs_dir / ('a%g_D%g_N%d_r%d.npz' % (a, D, N, r))
            d = np.load(p, allow_pickle=False)
            j = int(np.flatnonzero(np.isclose(d['dF'], f))[0])
            for m in metrics:
                vals[m].append(float(d[m][j]))
        n = len(vals['Acc'])
        for m in metrics:
            v = np.array(vals[m])
            train[m + '_mean'][i] = v.mean()
            train[m + '_sd'][i] = v.std(ddof=1)
            if m + '_sem' in train.dtype.names:
                train[m + '_sem'][i] = v.std(ddof=1) / np.sqrt(n)
        train['n_total'][i] = n
        train['n_conv'][i] = n
        train['Acc_minus_theory'][i] = train['Acc_mean'][i] - train['theory_Acc'][i]
        train['Dminus2_minus_theory'][i] = (train['Dminus2_mean'][i]
                                            - train['theory_Dm2'][i])
        train['Dplus2_minus_theory'][i] = (train['Dplus2_mean'][i]
                                           - train['theory_Dp2'][i])
        after = {m: dict(mean=float(train[m + '_mean'][i]),
                         sd=float(train[m + '_sd'][i])) for m in metrics}
        done.append(dict(alpha=a, Delta=D, N=N, dF=f,
                         excluded_repeat=rep, n_used=n,
                         before=before, after=after))
    return done


def save(fig, idx):
    name = cfg['names'][idx]
    for ext, dpi in [('pdf', 400), ('png', 200)]:
        fig.savefig(figdir / f'{name}.{ext}', dpi=dpi, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 12.1,
    'axes.labelsize': 12.9, 'axes.titlesize': 12.9, 'axes.titlepad': 6,
    'xtick.labelsize': 11.3, 'ytick.labelsize': 11.3, 'axes.linewidth': .75,
    'axes.edgecolor': '#303945', 'lines.solid_capstyle': 'round',
    'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 11.3,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'pdf.fonttype': 42,
    'axes.formatter.useoffset': False, 'savefig.facecolor': 'white',
})
ink = '#192738'
palette = ['#1264a0', '#008776', '#ba8002', '#d54b17', '#8147a5']
delta_color = dict(zip(sections, palette))
# Keep the margin colors of the companion orientation-reversal figure.
attack_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
fields = ['Acc', 'Dm2', 'Dp2']
labels = ['Accuracy', r'$D_-^2$', r'$D_+^2$']
df = r'$d_{\mathrm{F}}$'
dash = (0, (4, 2.4))
refs = [(r'RS, $\beta\to\infty$', '-'), (r'RS, $\beta=20$', dash)]


def key(label, color=ink, style='-', mark='', ms=5, fill=None, width=1.6):
    return Line2D([], [], lw=width, color=color, ls=style, marker=mark, ms=ms,
                  mec=color, mfc=fill or color, label=label)


def legend(fig, items, y):
    fig.legend(handles=items, loc='center', bbox_to_anchor=(.5, y),
               ncol=len(items), handlelength=2, handletextpad=.42, columnspacing=1.45)


def panel(ax, i, title='', right=''):
    ax.set_title('(' + chr(97+i) + ')  ' + title, loc='left', color=ink, fontweight='bold')
    if right:
        ax.set_title(right, loc='right', color=ink, fontsize=12.9)
    ax.grid(True, color='#dce2e8', lw=.48)
    ax.tick_params(pad=2.8, length=3)


def margin_axis(ax):
    ax.set_xlim(-.035, 4.55)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(df, labelpad=1)
    ax.axvline(4, color='#43505a', ls=':', lw=1, zorder=1.6)


def zero_line(ax, r, field, color, dots=False):
    # Plot solved points and explicit interpolation fills; unresolved points
    # remain excluded so they are never silently treated as solutions.
    y = np.where(plottable(r), r[field+'_inf'], np.nan)
    ax.plot(r['dF'], y, color=color, lw=1.65, zorder=3,
            marker='.' if dots else '', ms=3.6 if len(r)<20 else 2.6)


def figure2(c, grid):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.32))
    fig.subplots_adjust(left=.061, right=.991, bottom=.095, top=.942, wspace=.28, hspace=.59)
    x, y = grid['dF'], grid['Delta']
    assert np.all(grid['converged'])
    for j, field in enumerate(fields):
        ax = axes[0, j]
        panel(ax, j, labels[j], r'$\beta=20$')
        ax.grid(False)
        im = ax.pcolormesh(x, y, grid[field], shading='nearest', cmap='viridis',
                           vmin=[.5,0,0][j], vmax=[1,2.25,.8][j], rasterized=True)
        ax.set(xlim=(0,4.5), ylim=(.1,1.5), xticks=[0,1,2,3,4],
               yticks=[.1,.3,.5,.7,.9,1.1,1.3,1.5])
        ax.set_xlabel(df, labelpad=1)
        ax.set_ylabel(r'$\Delta$', labelpad=1)
        ax.axvline(4, ls=':', color='white', lw=1)
        if j == 0:
            ax.contour(x, y, grid['Acc'], levels=[.9], colors=['#c52c2c'], linewidths=1.45)
        cb = fig.colorbar(im, ax=ax, fraction=.048, pad=.035, aspect=18)
        cb.ax.tick_params(labelsize=11.3, length=2, pad=2)
        cb.set_ticks([np.linspace(.5,1,6), np.arange(5)*.5, np.arange(5)*.2][j])
        ax = axes[1,j]
        panel(ax, j+3, labels[j])
        margin_axis(ax)
        if j == 0:
            ax.set_ylim(.695,1.012)
            ax.set_yticks(np.arange(.7,1.01,.05))
            ax.axhline(.9, color='0.35', ls=':', lw=.85)
        else:
            ax.set_ylim(0,[0,2,.36][j])
        for d, color in delta_color.items():
            r = series(c,.3,d)
            z = at(y,d)
            np.testing.assert_allclose(grid[field][z,[at(x,t) for t in r['dF']]],
                                       r[field+'_20'], atol=1e-9)
            ax.plot(x, grid[field][z], color=color, ls=dash, lw=1.05)
            zero_line(ax, r, field, color, True)
    legend(fig, [key(fr'$\Delta={d}$',color) for d,color in delta_color.items()] +
           [key(label,style=ls) for label,ls in refs], .53)
    save(fig, 0)


def temperature_cases(c):
    # Preserve the original 20-start checks at margin 2 and extend at 0 and 0.5.
    old, new = load('large_margin'), load('ladder')
    betas = old['betas']
    cases = [(.6,0),(.6,.5),(.3,0),(.3,2),(.5,2)]
    for d,f in cases:
        if f == 2:
            i = str(at(old['point_delta'], d))
            assert old['point_dF'][int(i)] == f and np.all(old['n_accepted_'+i] == 20)
            M,Q,q = [old[k+'_mean_'+i] for k in 'MQq']
            M0,q0 = [old[k+'0_'+i].item() for k in 'Mq']
            acc = ndtr(M / (d*np.sqrt(Q)))
            acc0 = ndtr(M0 / (d*np.sqrt(q0)))
            n = [20]*len(betas)
        else:
            t = np.sort(select(new, Delta=d,dF=f), order='beta')
            np.testing.assert_array_equal(t['beta'],betas)
            M,Q,q = [t[k+'_mean'] for k in 'MQq']
            acc = t['Acc_mean']
            M0,q0,acc0 = [t[k+'_inf'][0] for k in ('M','q','Acc')]
            n = t['n_accepted'].tolist()
        anchor, = select(c,alpha=.3,Delta=d,dF=f)
        np.testing.assert_allclose([M0,q0,acc0], [anchor[k+'_inf'] for k in ('M','q','Acc')],
                                   atol=1e-6)
        ratio = np.divide(Q-q, q, out=np.full_like(q,np.nan), where=q>1e-12)
        ys = [abs(M/M0-1), abs(Q/q0-1), abs(q/q0-1), ratio,
              M/np.sqrt(Q), 100*(acc0-acc)]
        yield d, f, betas, ys, n


def figure5(c):
    fig, axes = plt.subplots(2,3,figsize=(10.4,6.15))
    fig.subplots_adjust(left=.067, right=.99, bottom=.094, top=.85, wspace=.265, hspace=.45)
    headers = [r'$\delta_M(\beta)$', r'$\delta_Q(\beta)$', r'$\delta_q(\beta)$',
               r'$(Q-q)/q$', r'Alignment $\rho_\beta$', 'Accuracy deficit (pp)']
    for i, ax in enumerate(axes.flat):
        panel(ax, i, headers[i])
        ax.set_xscale('log',base=2)
        ax.set_xticks([5,10,20,40,80], ['5','10','20','40','80'])
        ax.set_xlabel(r'$\beta$', labelpad=1)
        if i == 4:
            ax.set_ylim(-.04,1.03)
            ax.set_yticks(np.arange(6)*.2)
        else:
            ax.set_yscale('log')
        ax.set_xlim(4.45,90)
        ax.axvline(20, color='#536475', lw=.95, ls='--')
    handles,stats = [], []
    for (d,f,b,ys,n),color,mark in zip(temperature_cases(c),
            [palette[j] for j in (3,4,0,1,2)],'os^Dv'):
        handles.append(key(fr'$({d}, {f:g})$',color,mark=mark,ms=5.3))
        for ax, vals in zip(axes.flat,ys):
            ax.plot(b,vals,color=color,marker=mark,lw=1.35,ms=5.5,mec='white',mew=.45)
        stats.append(dict(Delta=d,dF=f,accepted=n,betas=b.tolist(),deltaQ20=ys[1][2],
                          deficit_pp=ys[5].tolist()))
    legend(fig, [key(r'$(\Delta, d_{\mathrm{F}})$',style='none')]+handles, .975)
    save(fig,1)
    return stats


def figure7(c):
    train, thermal = load('training'), load('thermal')
    excluded = apply_exclusions(train, cfg.get('exclude_runs', []))
    fig, axes = plt.subplots(2,3,figsize=(10.4,6.23))
    fig.subplots_adjust(left=.065, right=.986, bottom=.093, top=.857, wspace=.285, hspace=.45)
    sizes = [100,200,500]
    marks = ['o','s','^']
    assert np.all(train['n_conv']==train['n_total'])
    assert np.all(np.isin(train['n_total'],[9,10]))
    stats = []
    for i,a in enumerate([.3,1.2]):
        for j, (field,emp) in enumerate(zip(fields,['Acc','Dminus2','Dplus2'])):
            ax = axes[i,j]
            panel(ax,3*i+j,labels[j],fr'$\alpha={a}$')
            margin_axis(ax)
            ax.set_xlim(-.18,4.68)
            for d in [.3,.6]:
                col = delta_color[d]
                z = series(c,a,d)
                t = series(thermal,a,d)
                np.testing.assert_allclose(t[field][[at(t['dF'],x) for x in z['dF']]],
                                            z[field+'_20'], atol=1e-8)
                ax.plot(t['dF'],t[field],ls=dash,lw=1.25,color=col)
                zero_line(ax,z,field,col)
                for k,(N,mk) in enumerate(zip(sizes,marks)):
                    r = series(select(train,N=N),a,d)
                    assert len(r) == 10
                    offset = (k - (len(sizes)-1)/2)*.07
                    ax.errorbar(r['dF']+offset,r[emp+'_mean'],yerr=r[emp+'_sd'],
                                color=col,fmt=mk,ms=4.1,mew=.85,
                                mfc=col if N==500 else 'white',
                                elinewidth=.85,capsize=1.65,zorder=4)
                    if j==0 and N==500:
                        h = z[[at(z['dF'],x) for x in r['dF']]]
                        good = verified(h)
                        err = {b:float(100*np.sqrt(np.mean((r['Acc_mean'][good]-
                               h['Acc_'+b][good])**2))) for b in ['20','inf']}
                        stats.append(dict(alpha=a,Delta=d,rmse_pp=err,margins=h['dF'][good].tolist()))
            if j == 0:
                ax.set_ylim([.74,.89][i],1.012 if i==0 else 1.006)
                ax.yaxis.set_major_locator(MaxNLocator(6))
            else:
                ax.set_ylim(bottom=0)
    legend(fig, [key(fr'$\Delta={d}$',delta_color[d]) for d in (.3,.6)] +
           [key(lbl,style=ls) for lbl,ls in refs] +
           [key(fr'$N={n}$',style='none',mark=m,ms=5.4,fill=ink if n==500 else 'white')
            for n,m in zip(sizes,marks)], .975)
    save(fig,2)
    return stats, excluded


def figure8(c):
    exp,thermal,z = load('attack'),load('attack20'),load('attack0')
    np.testing.assert_array_equal(exp['figB_margins'],margins)
    fig, axes = plt.subplots(2,3,figsize=(10.4,6.78))
    fig.subplots_adjust(left=.061,right=.985,top=.823,bottom=.09,wspace=.255,hspace=.48)
    stats = []
    for i, (method,grid,attack,lab) in enumerate([('gauss','sigma','gaussian',r'$\sigma$'),
                                                 ('fgsm','eps','fgsm',r'$\epsilon$')]):
        x = exp[grid]
        np.testing.assert_allclose(x,thermal[grid])
        for j, (field,metric) in enumerate(zip(fields,['Acc','Dminus2','Dplus2'])):
            ax = axes[i,j]
            panel(ax,3*i+j,labels[j],['Gaussian noise','FGSM'][i])
            ax.set_xlabel(lab,labelpad=1)
            ax.set_xlim(-x[-1]*.016,x[-1]*1.016)
            ax.set_xticks(np.arange(0,11,2) if i==0 else np.arange(0,1.51,.3))
            if j==0:
                ax.set_ylim((.48,.94) if i==0 else (.04,.96))
                ax.axhline(.5,color='.4',ls=':',lw=.9)
            else:
                ax.set_ylim((0,2.02) if i==0 else (0,[0,1.44,.45][j]))
            for k,(f,col) in enumerate(zip(margins,attack_colors)):
                ix = (at(exp['alphas'],.3),at(exp['deltas'],.6),at(exp['Ns'],500),at(exp['dF'],f))
                it = (at(thermal['alphas'],.3),at(thermal['Deltas'],.6),at(thermal['dF'],f))
                emp = exp[f'{method}_emp_{metric}_mean'][ix]
                sd = exp[f'{method}_emp_{metric}_sd'][ix]
                cond = exp[f'{method}_ana_{metric}_mean'][ix]
                t = thermal[f'{method}_{metric}'][it]
                rows = np.sort(select(z,dF=f,attack=attack),order='strength')
                np.testing.assert_allclose(rows['strength'],x)
                anchor, = select(c,alpha=.3,Delta=.6,dF=f)
                assert verified(anchor)
                y = rows[field]
                np.testing.assert_allclose([y[0],t[0]],
                    [anchor[field+'_inf'],anchor[field+'_20']],atol=1e-8)
                assert np.isfinite([y,t,cond,emp,sd]).all()
                if j==0:
                    M,Q = anchor['M_inf'],anchor['q_inf']
                    v = Q-M*M
                    r1 = np.sqrt(2*v/np.pi)*np.exp(-M*M/(2*v)) + M*erf(M/np.sqrt(2*v))
                    arg = M/np.sqrt((.36+x*x)*Q) if i==0 else (M-x*r1)/np.sqrt(.36*Q)
                    np.testing.assert_allclose(y,ndtr(arg),atol=1e-11)
                    stats.append(dict(attack=attack,dF=f,eps_c=float(M/r1),
                        RMSE_pp={k:float(100*np.sqrt(np.mean((emp-w)**2)))
                                 for k,w in [('20',t),('inf',y),('conditional',cond)]}))
                # Show all rows in lines/bands. Markers are staggered along the
                # actual grid so nearly coincident predictions remain legible.
                ax.fill_between(x,emp-sd,emp+sd,color=col,alpha=.105,lw=0)
                ax.plot(x,t,color=col,ls=dash,lw=1.04,zorder=2)
                ax.plot(x,y,color=col,lw=1.45,zorder=3)
                step = 43 if i==0 else 8
                offset = k*(6 if i==0 else 1)
                ax.plot(x,cond,ls='none',marker='D',color=col,mfc='white',
                        ms=3.35,mew=.85,markevery=((offset+step//2)%step,step),zorder=4)
                ax.plot(x,emp,ls='none',marker='o',color=col,ms=4.15,mec='white',
                        mew=.4,markevery=(offset,step),zorder=5)
    legend(fig,[key(fr'$d_{{\mathrm{{F}}}}={f:g}$',col) for f,col in zip(margins,attack_colors)],.975)
    legend(fig,[key(lbl,style=ls) for lbl,ls in refs]+[
        key('Trained mean',style='none',mark='o'),key('Conditional formula',style='none',mark='D',fill='white')],.919)
    save(fig,3)
    return stats


def audit(c):
    valid = c[verified(c)]
    np.testing.assert_allclose(valid['Acc_inf'],ndtr(valid['M_inf']/
                               (valid['Delta']*np.sqrt(valid['q_inf']))),atol=1.e-7)
    assert np.all(valid['q_inf'] >= valid['M_inf']**2) and np.all(valid['chi_inf']>0)
    out = []
    for d in sections:
        r = series(valid,.3,d)
        stats = dict(Delta=d,n=len(r),grid=r['dF'].tolist())
        for beta in ('20','inf'):
            stats['span_'+beta+'_pp'] = float(np.ptp(r['Acc_'+beta])*100)
        stats['endpoints'] = {k:r[k][[0,-1]].tolist() for k in
            ('Acc_inf','Acc_20','M_inf','q_inf','rho_inf','rho_20','thermal_ratio','Dm2_inf','Dp2_inf')}
        out.append(stats)
    matched = valid[valid['alpha']==.3]
    errs = 100*(matched['Acc_20']-matched['Acc_inf'])
    assert (errs<0).all() and len(errs)==121
    bad, = c[~verified(c)]
    assert (bad['alpha'],bad['Delta'],bad['dF'])==(.3,.6,1.)
    repeats = select(load('repeat_check'),source='stored')
    assert len(repeats)==10 and np.all(repeats['converged'])
    return dict(sections=out,points=len(errs),mean_pp=errs.mean(),worst_pp=errs.min(),
                min_repeat_acc=min(repeats['Acc']),
                excluded={k:bad[k] for k in ('alpha','Delta','dF','residual_inf')})


if __name__=='__main__':
    figdir.mkdir(parents=True,exist_ok=True)
    auditdir.mkdir(parents=True,exist_ok=True)
    c = load('comparison')
    c = c[((c['alpha']==.3)&np.isin(c['Delta'],sections))|
          ((c['alpha']==1.2)&np.isin(c['Delta'],[.3,.6]))]
    filled = linear_fill(c, cfg.get('linear_fill', []))
    info = dict(date=date.today().isoformat(),task='R1-M1',config=cfg,
                script=str(Path(__file__).resolve().relative_to(ROOT)),
                generation='Deterministic replot of archived estimates. No new random draws.',
                inputs_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()})
    info['linear_fill'] = filled
    info['fig2'] = audit(c)
    figure2(c,load('map'))
    info['fig5'] = figure5(c)
    info['fig7'], info['exclusions'] = figure7(c)
    info['fig8'] = figure8(c)
    (auditdir/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('Verified',info['fig2']['points'],'points. Mean accuracy shift:',info['fig2']['mean_pp'])
    for v in info['fig7']:
        print(v)
    print('Saved:',figdir)
