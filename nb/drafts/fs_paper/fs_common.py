"""
Shared helpers for the FS-paper figure scripts in nb/drafts/fs_paper/ (figs_mocks.py: plots 4-5, figs_dr1.py: plots 6-12).
Chains are read from status.json + .h5 (post-burn-in, thinned, one chain per walker) as in nb/fits/11par_v3/plot_final_chains_gd.py; nothing is fitted here. Model curves (fit-quality panels) are
evaluated at the chain's MAP with the fit layer (fits_apfix_11par_v3), imported on first use. sigma8 is not in the chains: it is computed once with CAMB for N_SIGMA8 random samples per chain and cached
in fs_cache/sigma8_cache_<chain root name>.h5 (one file per chain root; delete a group there to recompute it). Every figure prints one line with its file name and the chain(s) in it.

Baseline = the slopes-on model compact_v3 at s_min = 25 (raw chains: no de-biased fits, no QSO redshift-error treatment). Mock fits are to the mean of the mocks with the single-mock covariance,
so all error bars and residuals of the fit-quality panels use the single-mock sigma (DR1 and mocks alike); tables give chi2 with the fit covariance and chi2 x N_mocks (p-value from the latter).
"""
import glob
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import chi2 as chi2_dist
from getdist import MCSamples, loadMCSamples, plots

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
FIG_DIR, CACHE_DIR = HERE / 'figures', HERE / 'fs_cache'
FIG_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

USETEX = True
matplotlib.rcParams.update({'text.usetex': USETEX, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'], 'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
                            'axes.xmargin': 0,                          # x-margins zero everywhere
                            'figure.dpi': 200,                          # sharp on screen / when pasted into slides
                            'savefig.dpi': 300})
try:
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats('retina')
except ImportError:
    pass

CHAIN_ROOT = Path('/spiffball/cosweeney/data/chains/fits_11par_apfix_v2_v3_smax132')      # chains fit to s <= 132 (highest bin ~130 included); the earlier root '.../fits_11par_apfix_v2_v3' stopped at 130 with the highest bin excluded
SMAX_FIT = 132.0                  # upper limit of the fitted s range of the chains in CHAIN_ROOT; imposed on the fit layer (fits_apfix / common) so that the fit-quality panels use the same data vector as the chains
FITS_DIR = HERE.parents[1] / 'fits' / '11par_v3'              # nb/drafts/fs_paper -> nb/fits/11par_v3
DESI_FS = '/spiffball/cosweeney/DESI/DR1/full-shape-cosmo-params/v1.0/cobaya/base/desi-reptvelocileptors-fs-all_schoneberg2024-bbn_planck2018-ns10/'

SIGMA8_CACHE = CACHE_DIR / f'sigma8_cache_{CHAIN_ROOT.name}.h5'       # sigma8 values are per chain ROOT (a chain of the same name in another root is a different chain): never shared between roots

DPI = 600
WIDE = 10.0             # width (in) of the six-panel-row figures
W_NU = 0.0006442
SMOOTH = {'smooth_scale_1D': -1.25, 'smooth_scale_2D': -1.25}
N_SIGMA8, N_JOBS = 4000, 16                                      # samples per chain for which sigma8 is computed with CAMB, and worker processes

FITS = {'v3': 'compact_v3', 'v3ns': 'compact_v3_noslope', 'gauss': 'gauss', 'lowM': 'compact_lowM', 'highM': 'compact_highM'}     # key -> chain folder = chain-name prefix
SAMPLED = ['h', 'ombh2', 'omch2', 'logA', 'ns']
DATA_DRIVEN = ['h', 'omch2', 'logA']                       # flat priors in the fits; omega_b (BBN Gaussian) and n_s (DESI 'ns10' Gaussian) are prior dominated
PRIOR_SIGMA = {'ombh2': 0.00053, 'ns': 0.0422}              # widths of those Gaussian priors (OMBH2_PRIOR, NS_PRIOR in fits_apfix.py)
LABELS = {'h': r'h', 'omegam': r'\Omega_m', 'sigma8': r'\sigma_8', 'ombh2': r'\omega_b', 'omch2': r'\omega_{\rm cdm}', 'logA': r'\ln(10^{10}A_s)', 'ns': r'n_s'}
TRUTH = {'h': 0.6736, 'ombh2': 0.02237, 'omch2': 0.12, 'logA': float(np.log(1e10 * 2.0830e-9)), 'ns': 0.9649}      # AbacusSummit c000
TRACERS = [('BGS', 'BGS', 'yellowgreen'), ('LRG1', 'LRG_0.4', 'orange'), ('LRG2', 'LRG_0.6', 'orangered'), ('LRG3', 'LRG_0.8', 'firebrick'),
           ('ELG2', 'ELG', 'steelblue'), ('QSO', 'QSO', 'seagreen')]      # (short name, substring of the chain name, DESI colour)
BASE, PURPLE = 'tab:blue', '#D58BCB'


# ------------------------------------------------------------------ chains
def cname(key, rest):
    return f'{FITS[key]}_{rest}'


def fit_path(key, rest):
    return CHAIN_ROOT / FITS[key] / cname(key, rest)


def have(key, rest):
    return rest is not None and Path(f'{fit_path(key, rest)}.status.json').exists()


def joint_rest(tag, smin=25):
    return f'{tag}_joint_smin{smin}'


def indiv_rest(key, tag, kfrag, smin=25):
    """`rest` of the individual-tracer chain of `key` whose name contains `_indiv_<kfrag>`, or None."""
    files = glob.glob(str(CHAIN_ROOT / FITS[key] / f'{FITS[key]}_{tag}_indiv_*_smin{smin}.status.json'))
    match = [Path(f).name[:-len('.status.json')][len(FITS[key]) + 1:] for f in files if f'_indiv_{kfrag}' in Path(f).name]
    return match[0] if match else None


_cache = {}


def full3(key, rest):
    """(array (steps, walkers, n_params), parameter names): post-burn-in and thinned as saved in status.json."""
    if (key, rest) not in _cache:
        root = fit_path(key, rest)
        st = json.load(open(f'{root}.status.json'))
        with h5py.File(f'{root}.h5', 'r') as f:
            it = int(f['mcmc'].attrs['iteration'])
            arr = f['mcmc/chain'][st['discard']:it:st['thin'], :, :]
        _cache[(key, rest)] = (arr, st['param_names'])
    return _cache[(key, rest)]


def chain_smax(key, rest):
    """s_max recorded in the chain's status.json (top level or under 'spec'); None if there is no such entry."""
    st = json.load(open(f'{fit_path(key, rest)}.status.json'))
    for d in (st, st['spec'] if isinstance(st.get('spec'), dict) else {}):
        if 'smax' in d:
            return float(d['smax'])
    return None


def theta_map(key, rest):
    """Highest-posterior post-burn-in sample of the chain."""
    root = fit_path(key, rest)
    st = json.load(open(f'{root}.status.json'))
    with h5py.File(f'{root}.h5', 'r') as f:
        it = int(f['mcmc'].attrs['iteration'])
        lp = f['mcmc/log_prob'][st['discard']:it]
        t, w = np.unravel_index(np.nanargmax(np.where(np.isfinite(lp), lp, -np.inf)), lp.shape)
        return f['mcmc/chain'][st['discard'] + t, w, :]


def map_params(key, rest, params=SAMPLED):
    """MAP value (highest-posterior post-burn-in sample) of each of `params` for the chain."""
    names = full3(key, rest)[1]
    theta = theta_map(key, rest)
    return {p: float(theta[names.index(p)]) for p in params}


def mcs(key, rest, params=SAMPLED, label=None):
    """getdist MCSamples (one chain per walker) of the `params` the chain has."""
    arr, names = full3(key, rest)
    use = [p for p in params if p in names]
    stack = arr[..., [names.index(p) for p in use]]
    return MCSamples(samples=[stack[:, w] for w in range(stack.shape[1])], names=use, labels=[LABELS[p] for p in use], label=label or cname(key, rest), settings=SMOOTH)


def limits(smp, names):
    """{name: dict(mean, std, lower, upper)} with the 1-D marginalized 68% limits."""
    ms = smp.getMargeStats()
    out = {}
    for n in names:
        par = ms.parWithName(n)
        out[n] = dict(mean=par.mean, std=par.err, lower=par.limits[0].lower, upper=par.limits[0].upper)
    return out


def desi(path=DESI_FS, label='DESI DR1 FS-only'):
    """(MCSamples with h, omegam, ombh2, omch2, logA, ns, sigma8 where the chain has them, MAP dict from the lowest minuslogpost sample or None)."""
    try:
        s = loadMCSamples(path + 'chain', settings={'ignore_rows': 0.3})
    except Exception as e:
        print(f'DESI chain not found at {path}: {e}')
        return None, None
    n = s.getParamNames().list()
    has = lambda *a: any(x in n for x in a)
    col = lambda *a: s.samples[:, n.index(next(x for x in a if x in n))]
    h, ob = col('H0') / 100, col('ombh2', 'omegabh2')
    c = {'h': h, 'ombh2': ob}
    c['omch2'] = col('omch2') if has('omch2') else col('omegam') * h ** 2 - ob - W_NU
    c['omegam'] = col('omegam') if has('omegam') else (ob + c['omch2'] + W_NU) / h ** 2
    c.update({k: col(k) for k in ('logA', 'ns', 'sigma8') if has(k)})
    names = [p for p in ['h', 'omegam', 'ombh2', 'omch2', 'logA', 'ns', 'sigma8'] if p in c]
    smp = MCSamples(samples=np.column_stack([c[p] for p in names]), weights=s.weights, names=names, labels=[LABELS[p] for p in names], label=label, settings=SMOOTH)
    try:
        i = int(np.argmin(s.loglikes))
        return smp, {p: float(c[p][i]) for p in names}
    except Exception:
        return smp, None


# ------------------------------------------------------------------ sigma8 (CAMB, cached)
def _camb_sigma8(h, ombh2, omch2, logA, ns):
    import camb
    pars = camb.set_params(H0=100 * h, ombh2=ombh2, omch2=omch2, As=1e-10 * np.exp(logA), ns=ns, mnu=0.06, num_massive_neutrinos=1, nnu=3.044, tau=0.0544,
                           redshifts=[0.0], kmax=2.0)
    return float(camb.get_results(pars).get_sigma8_0())


def sigma8_truth():
    """sigma8 of the c000 cosmology (printed so it can be checked, ~0.81)."""
    with h5py.File(SIGMA8_CACHE, 'a') as f:
        if 'truth' not in f.attrs:
            f.attrs['truth'] = _camb_sigma8(TRUTH['h'], TRUTH['ombh2'], TRUTH['omch2'], TRUTH['logA'], TRUTH['ns'])
        print(f"c000 sigma8 = {f.attrs['truth']:.4f}")
        return float(f.attrs['truth'])


def truth_constraint():
    """c000 values of the parameters of the constraint panels."""
    return dict(h=TRUTH['h'], omegam=(TRUTH['ombh2'] + TRUTH['omch2'] + W_NU) / TRUTH['h'] ** 2, sigma8=sigma8_truth())


def sigma8_mcs(key, rest, label=None):
    """MCSamples of (h, omegam, sigma8) for N_SIGMA8 random samples of the chain (sigma8 from CAMB, computed once and cached)."""
    from joblib import Parallel, delayed
    name = cname(key, rest)
    arr, names = full3(key, rest)
    flat = arr.reshape(-1, arr.shape[-1])
    idx = np.random.default_rng(0).choice(len(flat), size=min(N_SIGMA8, len(flat)), replace=False)
    sub = flat[idx][:, [names.index(p) for p in SAMPLED]]
    with h5py.File(SIGMA8_CACHE, 'a') as f:
        if name in f and f[name].attrs.get('n') == len(sub):
            s8 = f[name][()]
        else:
            print(f'{name}: computing sigma8 for {len(sub)} samples with CAMB ({N_JOBS} jobs) ...', flush=True)
            s8 = np.array(Parallel(n_jobs=N_JOBS)(delayed(_camb_sigma8)(*row) for row in sub))
            if name in f:
                del f[name]
            f.create_dataset(name, data=s8).attrs['n'] = len(sub)
    h, ob, oc = sub[:, 0], sub[:, 1], sub[:, 2]
    cols = {'h': h, 'omegam': (ob + oc + W_NU) / h ** 2, 'sigma8': s8}
    return MCSamples(samples=np.column_stack(list(cols.values())), names=list(cols), labels=[LABELS[p] for p in cols], label=label or name, settings=SMOOTH)


# ------------------------------------------------------------------ fit layer (model curves, chi2)
fv = SPECS = None


def load_fv():
    """Import fits_apfix_11par_v3 (and through it fits_apfix.py, common.py) once; False if that fails."""
    global fv, SPECS
    if fv is None:
        try:
            sys.path.insert(0, str(FITS_DIR if FITS_DIR.exists() else Path('/home/cosweeney/code/compact_streaming/nb/fits/11par_v3')))
            import fits_apfix_11par_v3 as _fv
            old = getattr(_fv.fa, 'SMAX_FIT', None)
            for mod in (_fv.fa, sys.modules.get('common')):           # the cut is read from these module globals each time a FitProblem is built
                if mod is not None and hasattr(mod, 'SMAX_FIT'):
                    mod.SMAX_FIT = SMAX_FIT
            print(f'fit layer s_max cut: {old} -> {SMAX_FIT:g} (the chains of {CHAIN_ROOT.name})')
            fv, SPECS = _fv, {s['name']: s for s in _fv.build_specs_v3()}
        except Exception as e:
            print(f'fit layer not available ({type(e).__name__}: {e}); fit-quality panels and s_min labels need it')
            return False
    return True


def problem_for(key, rest):
    sm = chain_smax(key, rest)
    if sm is not None and sm != SMAX_FIT:
        print(f'WARNING: {cname(key, rest)} was fit to s <= {sm:g} but SMAX_FIT = {SMAX_FIT:g}')
    spec = dict(SPECS[cname(key, rest)])
    if 'smax' in spec:
        spec['smax'] = SMAX_FIT
    return fv.fa.FitProblem(spec)


def evaluate(problem, theta):
    """Per tracer-bin dict(s, data, model, sigma, chi2): all multipoles concatenated, sigma and chi2 from the fit covariance (single-mock for the mocks)."""
    full = problem._expand(theta) if hasattr(problem, '_expand') else theta
    biases = problem.unpack(full)[5]
    h, ombh2, omch2, lnAs, ns = problem.model_params(full)
    aps = fv.fa.ap_multi(h, ombh2, omch2, ns, problem.z_effs)
    out = []
    for d, (b1, b2), (q_perp, q_par) in zip(problem.data, biases, aps):
        mod = fv.fa.model_one(d['emus'], [b1, b2, ombh2, omch2, h, lnAs, ns], d['s_data'], d['W'], q_perp, q_par)
        r = mod - d['data_vec']
        out.append(dict(s=d['s_data'], data=d['data_vec'], model=mod, sigma=np.sqrt(np.diag(np.linalg.inv(d['cov_inv']))), chi2=float(r @ d['cov_inv'] @ r)))
    return out


def gof_row(base, problem, ev, tag):
    """Joint chi2 with the fit covariance, chi2 x N_mocks (the mean of mocks has covariance C / N_mocks), N_data, N_par and the p-value of the latter."""
    chi2 = sum(e['chi2'] for e in ev)
    n_data = sum(len(e['data']) for e in ev)
    scaled = (min(fv.fa.mock_counts().values()) if tag == 'mean' else 1) * chi2
    return {**base, 'chi2 (fit cov.)': chi2, 'chi2 x N_mocks': scaled, 'N_data': n_data, 'N_par': problem.ndim, 'p-value': float(chi2_dist.sf(scaled, n_data - problem.ndim))}


def actual_smin(key, tag, smin):
    """Smallest data point (h^-1 Mpc) actually fit at the nominal s_min, from the fit problem; cached in fs_cache/actual_smin.json."""
    path, name = CACHE_DIR / 'actual_smin.json', cname(key, joint_rest(tag, smin))
    cache = json.load(open(path)) if path.exists() else {}
    if name not in cache:
        if not load_fv():
            return float(smin)
        cache[name] = float(min(np.min(d['s_data']) for d in problem_for(key, joint_rest(tag, smin)).data))
        json.dump(cache, open(path, 'w'), indent=1)
    return cache[name]


# ------------------------------------------------------------------ output
def announce(fname, names):
    """One line per figure: its file name and the chain(s) it shows."""
    print(f'{fname}: ' + ' | '.join(n for n in names if n), flush=True)


def save_show(fig, fname, names, dpi=DPI):
    fig.savefig(FIG_DIR / f'{fname}.pdf', bbox_inches='tight')
    fig.savefig(FIG_DIR / f'{fname}.png', dpi=dpi, bbox_inches='tight')
    announce(fname, names)
    plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ triangle plots
def item(smp, color, filled=False, ls='-', name=None):
    return None if smp is None else (smp, color, filled, ls, name)


def triangle(fname, items, params=SAMPLED, width=7.2, fonts=(8, 10, 9), truth=None):
    """getdist triangle plot of the (non-None) items = (MCSamples, colour, filled, linestyle, chain name), the last drawn on top. fonts = (tick labels, axis labels, legend) in points; width in inches."""
    items = [i for i in items if i is not None]
    st = plots.GetDistPlotSettings()
    st.axes_fontsize, st.lab_fontsize, st.legend_fontsize = fonts
    st.legend_frame = False
    st.axis_tick_max_labels = 4
    g = plots.get_subplot_plotter(width_inch=width, scaling=False, settings=st)
    g.triangle_plot([i[0] for i in items], params, filled=[i[2] for i in items], contour_colors=[i[1] for i in items], contour_ls=[i[3] for i in items],
                    contour_lws=[1.2] * len(items), legend_labels=[i[0].getLabel() for i in items],
                    markers=None if truth is None else {p: truth[p] for p in params if p in truth})
    g.export(str(FIG_DIR / f'{fname}.pdf'))
    g.fig.savefig(FIG_DIR / f'{fname}.png', dpi=DPI, bbox_inches='tight')
    announce(fname, [i[4] for i in items])
    plt.show()
    plt.close(g.fig)


# ------------------------------------------------------------------ 2-D constraint panels
def draw_2d(ax, smp, px, py, color, filled=True, ls='-', alpha=1.0, a68=None, a95=None, lw=1.1):
    """68% / 95% contours of the posterior in (px, py) from getdist's smoothed 2-D density."""
    d = smp.get2DDensity(px, py)
    lo, hi = sorted(d.getContourLevels([0.68, 0.95]))          # lo = 95% level, hi = 68% level
    top = d.P.max() * 1.001
    if filled:
        ax.contourf(d.x, d.y, d.P, levels=[lo, top], colors=[color], alpha=0.45 * alpha if a95 is None else a95)      # 95% fill (a95, a68: explicit fill opacities of the two levels)
        ax.contourf(d.x, d.y, d.P, levels=[hi, top], colors=[color], alpha=alpha if a68 is None else a68)         # 68% fill drawn on top of it
    ax.contour(d.x, d.y, d.P, levels=[lo, hi], colors=[color], linestyles=ls, linewidths=lw)


def constraint_panels(axs, items, truth=None, legend_loc='upper right'):
    """Two panels, sigma8 vs Omega_m and h vs Omega_m. items: dicts(smp, color, filled, ls, alpha, label); truth: dict(omegam, sigma8, h) drawn as crosshairs."""
    for ax, (px, py) in zip(axs, (('omegam', 'sigma8'), ('omegam', 'h'))):
        for it in items:
            draw_2d(ax, it['smp'], px, py, it['color'], it.get('filled', True), it.get('ls', '-'), it.get('alpha', 1.0), it.get('a68'), it.get('a95'), it.get('lw', 1.1))
        for p, setter in ((px, ax.set_xlim), (py, ax.set_ylim)):
            lo = min(it['smp'].confidence(p, 0.002, upper=False) for it in items)
            hi = max(it['smp'].confidence(p, 0.002, upper=True) for it in items)
            setter(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        if truth:
            ax.axvline(truth[px], color='k', ls='--', lw=0.8)
            ax.axhline(truth[py], color='k', ls='--', lw=0.8)
        ax.set_xlabel(f'${LABELS[px]}$', fontsize=FS_LABEL)
        ax.set_ylabel(f'${LABELS[py]}$', fontsize=FS_LABEL)
        ax.tick_params(labelsize=FS_TICK)
        ax.locator_params(nbins=5)
    labelled = [it for it in items if it.get('label')]
    handles = [Patch(facecolor=it['color'], alpha=it.get('alpha', 1.0), label=it['label']) if it.get('filled', True)
               else Line2D([], [], color=it['color'], ls=it.get('ls', '-'), label=it['label']) for it in labelled]
    if handles and legend_loc:
        axs[0].legend(handles=handles, frameon=False, fontsize=FS_LEG, loc=legend_loc, labelspacing=0.3, handlelength=1.4, borderaxespad=0.2)
    return handles


# ------------------------------------------------------------------ fit quality
RES_FLOOR, RES_CAP = 3.0, 6.0          # residual panels (in units of sigma): y-limits at least +-3 and at most +-6
FS_LABEL, FS_TICK, FS_LEG, FS_TRACER = 24, 19, 19, 22       # axis-label, tick, legend and in-panel tracer-name font sizes of the fit-quality + constraint figures (4 and 6), for a figure of FQ_SIZE inches
FQ_SIZE = (12.0, 10.6)                                    # (width, height) in inches of the fit-quality + constraint figure
FQ_L, FQ_R = 0.108, 0.995                                 # left / right edge (figure fraction) shared by the six-panel rows and the two contour panels, so both rows have the same width


def residual_ylim(values):
    """Symmetric y-limits for a residual panel in units of sigma, from the residuals INSIDE the fitted range only: 1.2 x the largest |value| there, between RES_FLOOR and RES_CAP, so that a few badly
    fit scales (or points outside the fit) cannot squash the rest of the panel: they run off the axes instead."""
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    lim = float(np.clip(1.2 * (v.max() if v.size else 0.0), RES_FLOOR, RES_CAP))
    return -lim, lim


def fit_quality_row(fig, ev, gs):
    """Six tracer-bin columns on the 3 x 6 gridspec `gs` of `fig`: s^2 xi_ell (data points with the fit covariance's error bars, solid MAP model lines for both multipoles) over Delta_0 / sigma and Delta_2 / sigma.
    The y-axes are shared along each row (one scale for all tracers; both residual rows use the same scale), the tracer name sits inside the top panel, every column has its own x label."""
    axs = np.empty((3, len(TRACERS)), dtype=object)
    for r in range(3):
        for c in range(len(TRACERS)):
            axs[r, c] = fig.add_subplot(gs[r, c], sharex=axs[0, c] if r else None, sharey=axs[r, 0] if c else None)
    nb = [len(e['s']) for e in ev]
    top = np.concatenate([np.r_[e['s'] ** 2 * (e['data'][l * n:(l + 1) * n] - e['sigma'][l * n:(l + 1) * n]), e['s'] ** 2 * (e['data'][l * n:(l + 1) * n] + e['sigma'][l * n:(l + 1) * n]),
                                e['s'] ** 2 * e['model'][l * n:(l + 1) * n]] for e, n in zip(ev, nb) for l in range(2)])
    pad = 0.04 * (top.max() - top.min())
    lo, hi = residual_ylim(np.concatenate([(e['data'] - e['model']) / e['sigma'] for e in ev]))      # one limit for the whole figure, from the fitted points only
    t = 2 if hi <= 4 else 4
    s_lo, s_hi = min(e['s'].min() for e in ev), max(e['s'].max() for e in ev)
    pad_s = 0.04 * (s_hi - s_lo)                                   # the same margin beyond the first and the last data bin
    for k, ((short, _kf, color), e) in enumerate(zip(TRACERS, ev)):
        ax = axs[0, k]
        s, n = e['s'], len(e['s'])
        for l, (res, mark) in enumerate(((axs[1, k], 'o'), (axs[2, k], 's'))):
            sl = slice(l * n, (l + 1) * n)
            sig = e['sigma'][sl]
            mfc = color if l == 0 else 'white'
            ax.errorbar(s, s ** 2 * e['data'][sl], s ** 2 * sig, fmt=mark, ms=2.8, mew=0.8, color=color, mfc=mfc, elinewidth=0.6, capsize=0, zorder=2)
            ax.plot(s, s ** 2 * e['model'][sl], ls='-', color=color, lw=1.6, zorder=3)
            res.axhspan(-1, 1, color='0.85', lw=0)
            res.axhline(0, color='0.5', lw=0.6)
            res.plot(s, (e['data'][sl] - e['model'][sl]) / sig, mark, ls='none', ms=2.8, mew=0.8, color=color, mfc=mfc)
        ax.text(0.95, 0.94, short, transform=ax.transAxes, ha='right', va='top', color=color, fontsize=FS_TRACER)
        ax.set_xlim(s_lo - pad_s, s_hi + pad_s)
        ax.axhline(0, color='0.6', ls=':', lw=0.8, zorder=0)       # faint guide at s^2 xi_ell = 0
        axs[2, k].set_xticks([50, 100])
        axs[2, k].set_xlabel(r'$s\ [h^{-1}{\rm Mpc}]$', fontsize=FS_LABEL)
        for r in range(3):
            axs[r, k].tick_params(labelsize=FS_TICK, labelleft=(k == 0), labelbottom=(r == 2))
    axs[0, 0].set_ylim(top.min() - pad, top.max() + pad)
    axs[0, 0].locator_params(axis='y', nbins=5)
    for r in (1, 2):
        axs[r, 0].set_ylim(lo, hi)
        axs[r, 0].set_yticks([-t, 0, t])
    axs[0, 0].set_ylabel(r'$s^2\xi_\ell$', fontsize=FS_LABEL)
    axs[1, 0].set_ylabel(r'$\Delta_0/\sigma$', fontsize=FS_LABEL)
    axs[2, 0].set_ylabel(r'$\Delta_2/\sigma$', fontsize=FS_LABEL)
    return axs


def place_corner_label(ax, text, fontsize, avoid_x=None, avoid_y=None):
    """Put `text` in an upper corner of `ax` (right corner first, then left) such that its box lies inside the frame and crosses neither the vertical line at data x = avoid_x nor the horizontal line at
    y = avoid_y; the font is shrunk (up to three times by 10%) if neither corner fits. Returns the Text."""
    fig = ax.figure
    for _ in range(4):
        fig.canvas.draw()
        inv = ax.transData.inverted()
        for ha, x in (('right', 0.97), ('left', 0.03)):
            t = ax.text(x, 0.96, text, transform=ax.transAxes, ha=ha, va='top', fontsize=fontsize, linespacing=1.2)
            bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
            (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
            inside = bb.x0 >= x0 and bb.x1 <= x1 and bb.y0 >= y0 and bb.y1 <= y1
            crosses = (avoid_x is not None and bb.x0 <= avoid_x <= bb.x1) or (avoid_y is not None and bb.y0 <= avoid_y <= bb.y1)
            if inside and not crosses:
                return t
            t.remove()
        fontsize *= 0.9
    print('WARNING: the panel label does not fit without crossing a line; placed in the upper right anyway')
    return ax.text(0.97, 0.96, text, transform=ax.transAxes, ha='right', va='top', fontsize=fontsize, linespacing=1.2)


def fit_quality_with_constraints(fname, key, rest, tag, items, truth=None, panel_label=None, legend_headroom=0.0, legend_between=False):
    """Fit-quality row of the joint chain `key`/`rest` (model at the MAP) with the two constraint panels underneath; prints the chi2 table. items as in constraint_panels (each also has a 'name').
    panel_label: e.g. 'Mocks'; the left constraint panel then gets the two-line label '<panel_label>,' / 's_min = <lowest fitted data point, rounded>' in an upper corner where it crosses no line or frame (both
    panels get the same headroom above the contours for it)."""
    if not load_fv():
        return
    problem = problem_for(key, rest)
    ev = evaluate(problem, theta_map(key, rest))
    ds = np.unique(np.round(np.diff(ev[0]['s']), 3))
    print(f"data bins shown (the fit's own, none thinned): s = {ev[0]['s'][0]:g} ... {ev[0]['s'][-1]:g}, {len(ev[0]['s'])} bins, spacing {ds} h^-1 Mpc | chain root {CHAIN_ROOT.name}, chain s_max {chain_smax(key, rest)}, SMAX_FIT {SMAX_FIT:g}")
    fig = plt.figure(figsize=FQ_SIZE)
    gs_top = fig.add_gridspec(3, len(TRACERS), left=FQ_L, right=FQ_R, bottom=0.50, top=0.988, wspace=0.07, hspace=0.12, height_ratios=[2.2, 1, 1])
    gs_bot = fig.add_gridspec(1, 2, left=FQ_L, right=FQ_R, bottom=0.095, top=0.350 if legend_between else 0.385, wspace=0.28)                # same left / right edges as the top row
    fit_quality_row(fig, ev, gs_top)
    cax = [fig.add_subplot(gs_bot[0, 0]), fig.add_subplot(gs_bot[0, 1])]
    s_lab = int(round(min(e['s'].min() for e in ev)))                       # lowest data point actually fit (a bin centre), for the '{smin}' placeholder in item labels
    items = [dict(it, label=it['label'].replace('{smin}', str(s_lab))) if it.get('label') else it for it in items]
    handles = constraint_panels(cax, items, truth, legend_loc=None if legend_between else 'upper left')
    if legend_between and handles:                                             # one-row legend centred in the gap between the fit-quality row and the contour row, where a title would go
        fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5 * (FQ_L + FQ_R), 0.392), ncol=len(handles), frameon=False, fontsize=FS_LEG, handlelength=1.4, columnspacing=2.0)
    if legend_headroom:                                                        # empty band above the contours (both panels) so the legend crosses no contour
        for a in cax:
            y0, y1 = a.get_ylim()
            a.set_ylim(y0, y0 + (y1 - y0) / (1 - legend_headroom))
    if panel_label:
        for a in cax:
            y0, y1 = a.get_ylim()
            a.set_ylim(y0, y1 + 0.26 * (y1 - y0))
        s_first = int(round(min(e['s'].min() for e in ev)))                  # lowest data point actually fit (a bin centre), not the nominal s_min
        place_corner_label(cax[0], f'{panel_label},\n' + rf'$s_{{\rm min}}={s_first}\ h^{{-1}}$Mpc', FS_LEG - 2, avoid_x=truth['omegam'] if truth else None, avoid_y=truth['sigma8'] if truth else None)
    save_show(fig, fname, [cname(key, rest)] + [i['name'] for i in items if i['name'] != cname(key, rest)] + ['model at the MAP'])
    print(pd.DataFrame([gof_row({'chain': cname(key, rest), 'point': 'MAP'}, problem, ev, tag)]).to_string(float_format=lambda v: f'{v:.4g}', index=False))


# ------------------------------------------------------------------ s_min series
def smin_series(fname, tag, truth=None, smins=(20, 25, 30, 35, 40), key='v3', params=SAMPLED, show_map=False):
    """One panel per sampled cosmological parameter, side by side, all sharing the y-axis: s_min runs up the y-axis, labelled by the smallest data point actually fit (rounded to an integer h^-1 Mpc), and the
    x-axis of each panel is the parameter: posterior mean +- std of the joint fit at each s_min; truth (if given) as a vertical dashed line. show_map: the MAP of each chain as an empty point on the same error bar."""
    used = [(s, joint_rest(tag, s)) for s in smins if have(key, joint_rest(tag, s))]
    if not used:
        print(f'{fname}: no chains found, skipped')
        return
    fs_lab, fs_tick = 22, 16
    fig, axs = plt.subplots(1, len(params), sharey=True, figsize=(2.7 * len(params), 4.4), layout='constrained')
    axs = np.atleast_1d(axs)
    stats = [limits(mcs(key, rest), SAMPLED) for _s, rest in used]
    for p_, sig_prior in PRIOR_SIGMA.items():                   # for the record: posterior std / prior std (about 1 = prior dominated), whether or not the parameter is plotted
        print(f'   {p_}: posterior std / prior std at s_min = ' + ', '.join(f"{s_:g}: {st[p_]['std'] / sig_prior:.2f}" for (s_, _r), st in zip(used, stats)))
    ypos = np.arange(len(used))
    maps = [map_params(key, rest) for _s, rest in used] if show_map else None
    for ax, p in zip(axs, params):
        ax.errorbar([st[p]['mean'] for st in stats], ypos, xerr=[st[p]['std'] for st in stats], fmt='o', ms=7, color=BASE, elinewidth=1.6, capsize=4)
        if show_map:
            ax.plot([m[p] for m in maps], ypos, 'o', ms=7, mfc='white', mec=BASE, mew=1.6, zorder=4)
        if truth:
            ax.axvline(truth[p], color='k', ls='--', lw=1.2)
        ax.set_xlabel(f'${LABELS[p]}$', fontsize=fs_lab)
        ax.tick_params(axis='y', labelsize=fs_tick)
        ax.tick_params(axis='x', labelsize=13)
        ax.margins(x=0.1)                                           # room for the error bars and caps
        ax.locator_params(axis='x', nbins=3)
    firsts = [actual_smin(key, tag, s_) for s_, _r in used]                                    # smallest fitted data point at each nominal s_min (separation of the first bin)
    print(f'{fname}: chain root {CHAIN_ROOT.name} | ' + ' | '.join(f'nominal s_min {s_:g} -> first fitted point {f_:.4f} (label {int(round(f_))}), chain s_max {chain_smax(key, rest)}' for (s_, rest), f_ in zip(used, firsts)))
    if truth:                                                   # offsets from the truth in units of the posterior std
        for i, (s_, _r) in enumerate(used):
            print(f'   s_min {s_:g}: ' + '; '.join(f"{p} mean {(stats[i][p]['mean'] - truth[p]) / stats[i][p]['std']:+.2f}" + (f", MAP {(maps[i][p] - truth[p]) / stats[i][p]['std']:+.2f}" if show_map else '') + ' sigma' for p in params))
    if show_map:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker='o', ls='-', color=BASE, ms=7, lw=1.6, label=r'mean $\pm\,1\sigma$'), Line2D([], [], marker='o', ls='none', color=BASE, mfc='white', mew=1.6, ms=7, label='MAP')]
        fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False, fontsize=15)
    axs[0].set_yticks(ypos)
    axs[0].set_yticklabels([f'{int(round(f_))}' for f_ in firsts])
    axs[0].set_ylim(-0.5, len(used) - 0.5)
    axs[0].set_ylabel(r'$s_{\rm min}\ [h^{-1}{\rm Mpc}]$', fontsize=fs_lab)
    save_show(fig, fname, [cname(key, rest) for _s, rest in used])