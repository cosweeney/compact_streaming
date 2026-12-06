"""
Tracer-consistency (leave-one-out) tests of the DR1 baseline fits: slopes-on compact_v3, avg_M, s_min = 25, s_max = 130 (PROVISIONAL: the highest data bin is missing; redo with 132), raw chains.
N_sigma from the parameter-difference method (Lemos et al. 2021), as in cell 13 of plot_v2_chains_gd.py, for two comparisons:

  A. tracer alone (compact_v3_dr1_indiv_<bin>_smin25) vs the joint fit to the OTHER five tracers (compact_v3_dr1_joint_no<T>_smin25).
     Independent data (the QSO overlaps LRG3 and ELG2 on the sky; that cross-covariance is neglected), so the difference is the convolution of the two
     posteriors: N_sigma from KDE of sample pairs ('MC') and from the Gaussian formula with C_A + C_B.
  B. leave-one-out joint fit vs the joint fit to ALL tracers. The LOO data are a subset of the full data, so the posteriors are correlated and the
     independent-fits formula is conservative. Gaussian N_sigma with the nested-fit difference covariance C_loo - C_all (sharper; nested Gaussian fits,
     tracers independent) and, for reference, with C_loo + C_all. No KDE version: pairing independent samples would assume independence, i.e. give the
     conservative number again. nan = C_loo - C_all not positive definite (the dropped tracer adds almost no information, or MC noise in the covariances).

N_sigma: p = chi2_dof survival function of chi2 = dmu^T C^-1 dmu (dof = number of parameters tested), N_sigma = isf_N(p / 2) [Gaussian], or p_in = fraction of
the difference samples with KDE density above that at 0 (MC; saturates at ~4 sigma for N_PAIRS = 2e4, flagged). The multi-parameter test uses TESTED; the
single-parameter columns show which parameter drives it. ombh2, ns are prior-dominated and left out; prior-truncated posteriors (the single-tracer ones
in h, omch2) dilute tension. sigma8 is not included (it needs the CAMB cache of the fs_paper scripts).

Chains are read from status.json + .h5 (post-burn-in, thinned) as in plot_final_chains_gd.py; a chain is used only if it exists, converged and, if status.json records smax,
has s_max = SMAX. All chains (all-tracer, individual-tracer, leave-one-out) are in FOLDER = V3_CHAIN_ROOT/compact_v3, written by fits_apfix_11par_v3.py with one common SMAX_FIT.
Outputs in PLOT_DIR (vector PDF + PNG): loo_nsigma_summary, loo_vs_all_triangle, loo_tracer_vs_rest_<T>_triangle, and the CSV tables of both tests.
Compact environment (getdist, h5py). Run as a script or cell by cell.
"""
#%%
import glob
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import chi2 as chi2_dist, gaussian_kde, norm
from getdist import MCSamples, plots

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False})
plt.rcParams['figure.dpi'] = 200

CHAIN_ROOT = Path('/spiffball/cosweeney/data/chains/fits_11par_apfix_v2_v3')      # V3_CHAIN_ROOT of fits_apfix_11par_v3.py: the all-tracer, individual and leave-one-out fits are all here
FOLDER = CHAIN_ROOT / 'compact_v3'
PLOT_DIR = CHAIN_ROOT / 'plots_gd_loo_smax130'
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SMIN, SMAX = 25, 130             # these fits were run with common.SMAX_FIT = 130 (highest data bin missing); to be redone with 132
ALL = f'compact_v3_dr1_joint_smin{SMIN}'
TESTED = ['omch2', 'h', 'logA']                  # multi-parameter test and triangle plots
SINGLE = ['omch2', 'h', 'logA', 'omegam']        # single-parameter tests
N_PAIRS = 20000
DPI = 600
WIDTH = 5.0
W_NU = 0.0006442                                 # omega_nu of the fits (Omega_m = (ombh2 + omch2 + W_NU) / h^2), as in plot_final_chains_gd.py
SMOOTH = {'smooth_scale_1D': -1.25, 'smooth_scale_2D': -1.25}
LABELS = {'h': r'h', 'omch2': r'\omega_{\rm cdm}', 'logA': r'\ln(10^{10}A_s)', 'omegam': r'\Omega_m'}
TRACERS = [('BGS', 'BGS', 'yellowgreen'), ('LRG1', 'LRG_0.4', 'orange'), ('LRG2', 'LRG_0.6', 'orangered'), ('LRG3', 'LRG_0.8', 'firebrick'),
           ('ELG2', 'ELG', 'steelblue'), ('QSO', 'QSO', 'seagreen')]      # (short name in the LOO chain names, substring of the individual chain name, DESI colour)
COLOR = {s: c for s, _k, c in TRACERS}


#%% [markdown]
# ## Chains

#%%
def usable(name):
    """True if the chain exists, converged and (if status.json records smax) has s_max = SMAX; otherwise prints why not."""
    p = FOLDER / f'{name}.status.json'
    if not p.exists():
        print(f'{name}: no chain in {FOLDER}, skipped')
        return False
    st = json.load(open(p))
    smax = st.get('smax')
    if not st.get('converged') or (smax is not None and smax != SMAX):
        print(f"{name}: converged = {st.get('converged')}, smax = {smax} (need True and {SMAX} if recorded), skipped")
        return False
    if smax is None:
        print(f'{name}: status.json records no smax; used (fit with s_max = {SMAX})')
    return True


def indiv_name(frag):
    """Name of the individual-tracer DR1 chain whose name contains `_indiv_<frag>`, or None."""
    files = glob.glob(str(FOLDER / f'compact_v3_dr1_indiv_*_smin{SMIN}.status.json'))
    match = [Path(f).name[:-len('.status.json')] for f in files if f'_indiv_{frag}' in Path(f).name]
    return match[0] if match else None


_cache = {}


def columns(name):
    """dict parameter -> array (steps, walkers), post-burn-in and thinned as saved in status.json, with the derived Omega_m."""
    if name not in _cache:
        root = FOLDER / name
        st = json.load(open(f'{root}.status.json'))
        with h5py.File(f'{root}.h5', 'r') as f:
            it = int(f['mcmc'].attrs['iteration'])
            arr = f['mcmc/chain'][st['discard']:it:st['thin'], :, :]
        c = {n: arr[..., i] for i, n in enumerate(st['param_names'])}
        c['omegam'] = (c['ombh2'] + c['omch2'] + W_NU) / c['h'] ** 2
        _cache[name] = c
    return _cache[name]


def pooled(name, params):
    """All samples, array (steps x walkers, len(params))."""
    c = columns(name)
    return np.column_stack([c[p].ravel() for p in params])


def mcs(name, params, label):
    """getdist MCSamples with one chain per walker."""
    c = columns(name)
    stack = np.stack([c[p] for p in params], axis=-1)
    return MCSamples(samples=[stack[:, w] for w in range(stack.shape[1])], names=params, labels=[LABELS[p] for p in params], label=label, settings=SMOOTH)


#%% [markdown]
# ## N_sigma

#%%
def nsigma(chi2, dof):
    """Gaussian-equivalent significance of chi2 with dof degrees of freedom: p = survival function, N_sigma = isf_N(p / 2)."""
    return float(norm.isf(chi2_dist.sf(chi2, dof) / 2))


def gaussian_nsigma(dmu, C):
    q = float(dmu @ np.linalg.solve(C, dmu))
    return q, nsigma(q, len(dmu))


def tension_indep(a, b, n=N_PAIRS, seed=0):
    """Test A: independent posteriors a, b (samples (N, n_par)). Monte Carlo (KDE of sample-pair differences) and Gaussian (C_a + C_b) N_sigma."""
    rng = np.random.default_rng(seed)
    d = a[rng.integers(len(a), size=n)] - b[rng.integers(len(b), size=n)]
    kde = gaussian_kde(d.T, bw_method='silverman')
    p_in = min(float(np.mean(kde(d.T) > kde(np.zeros((d.shape[1], 1))))), 1 - 1 / n)
    chi2, n_g = gaussian_nsigma(a.mean(0) - b.mean(0), np.atleast_2d(np.cov(a.T)) + np.atleast_2d(np.cov(b.T)))
    return dict(nsig_mc=float(norm.isf((1 - p_in) / 2)), nsig_gauss=n_g, chi2=chi2, dof=a.shape[1], saturated=p_in >= 1 - 1.5 / n)


def tension_nested(loo, full):
    """Test B: leave-one-out vs full posterior (nested data). Gaussian N_sigma with C_loo - C_full (nested) and C_loo + C_full (conservative)."""
    dmu = loo.mean(0) - full.mean(0)
    C_l, C_f = np.atleast_2d(np.cov(loo.T)), np.atleast_2d(np.cov(full.T))
    out = dict(dof=len(dmu))
    out['chi2_cons'], out['nsig_cons'] = gaussian_nsigma(dmu, C_l + C_f)
    ok = np.linalg.eigvalsh(C_l - C_f).min() > 0
    out['chi2_nest'], out['nsig_nest'] = gaussian_nsigma(dmu, C_l - C_f) if ok else (np.nan, np.nan)
    return out


def compare(fn, a_name, b_name):
    """One table row: fn on the multi-parameter vector TESTED, then its N_sigma on each of SINGLE separately (columns '<param>: nsig_...')."""
    row = fn(pooled(a_name, TESTED), pooled(b_name, TESTED))
    a1, b1 = pooled(a_name, SINGLE), pooled(b_name, SINGLE)
    for k, p in enumerate(SINGLE):
        row.update({f'{p}: {key}': v for key, v in fn(a1[:, [k]], b1[:, [k]]).items() if key.startswith('nsig')})
    return row


def table(rows, stem):
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index('tracer')
    df.to_csv(PLOT_DIR / f'{stem}.csv')
    print(f'\n{stem}\n{df.round(2).to_string()}')
    return df


#%% [markdown]
# ## Plots

#%%
def summary_figure(A, B):
    """N_sigma per tracer: A (tracer alone vs the other five) and B (leave-one-out vs all tracers)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = [(axes[0], A, 'nsig_mc', 'nsig_gauss', list(A.index) if A is not None else [], 'KDE (Monte Carlo)', 'Gaussian'),
              (axes[1], B, 'nsig_nest', 'nsig_cons', [f'no {t}' for t in B.index] if B is not None else [],
               r'Gaussian, nested ($C_{\rm loo}-C_{\rm all}$)', r'Gaussian, conservative ($C_{\rm loo}+C_{\rm all}$)')]
    for ax, df, bar_col, dot_col, labels, bar_label, dot_label in panels:
        if df is None:
            ax.set_axis_off()
            continue
        x = np.arange(len(df))
        ax.bar(x, df[bar_col], color=[COLOR[t] for t in df.index], width=0.6)
        ax.plot(x, df[dot_col], 'ko', ms=4)
        if 'saturated' in df:                                         # KDE estimate cannot resolve beyond ~4 sigma: lower limit
            for xi, h, sat in zip(x, df[bar_col], df['saturated']):
                if sat:
                    ax.text(xi, h, r'$\uparrow$', ha='center', va='bottom')
        for v in (1, 2, 3):
            ax.axhline(v, color='0.6', ls=':', lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlim(-0.5, len(df) - 0.5)
        ax.margins(x=0)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(r'$N_\sigma$', fontsize=10)
        ax.tick_params(labelsize=8)
        ax.legend(handles=[Patch(color='0.7', label=bar_label), Line2D([], [], marker='o', color='k', ls='none', label=dot_label)], frameon=False, fontsize=7, loc='upper left')
    axes[0].set_xlabel('tracer alone vs the other five', fontsize=9)
    axes[1].set_xlabel('leave-one-out vs all tracers', fontsize=9)
    axes[1].text(0.99, 0.97, ', '.join(f'${LABELS[p]}$' for p in TESTED), transform=axes[1].transAxes, ha='right', va='top', fontsize=7.5)
    fig.tight_layout()
    for ext, kw in (('pdf', {}), ('png', {'dpi': DPI})):
        fig.savefig(PLOT_DIR / f'loo_nsigma_summary.{ext}', bbox_inches='tight', **kw)
    print('loo_nsigma_summary: tables A and B')
    plt.show()
    plt.close(fig)


def triangle(samples, colors, filled, stem):
    g = plots.get_subplot_plotter(width_inch=WIDTH)
    g.triangle_plot(samples, params=TESTED, filled=filled, contour_colors=colors, contour_lws=[1.4] * len(samples), legend_labels=[s.getLabel() for s in samples])
    g.export(str(PLOT_DIR / f'{stem}.pdf'))
    g.export(str(PLOT_DIR / f'{stem}.png'), dpi=DPI)
    print(f'{stem}: ' + ', '.join(s.getLabel() for s in samples))
    plt.show()
    plt.close('all')


#%%
def main():
    all_ok = usable(ALL)
    fits = []                                                         # (short, individual chain, leave-one-out chain) of the tracers that can be tested
    for short, frag, _c in TRACERS:
        loo, ind = f'compact_v3_dr1_joint_no{short}_smin{SMIN}', indiv_name(frag)
        if usable(loo):
            if ind is None:
                print(f'{short}: no individual-tracer chain in {FOLDER}, test A skipped for it')
            fits.append((short, ind if ind and usable(ind) else None, loo))
    if not fits:
        print(f'\nNothing to plot: none of the compact_v3_dr1_joint_no<T>_smin{SMIN} chains is usable in {FOLDER} (folder exists: {FOLDER.exists()}).')
        return
    A = table([dict(tracer=s, **compare(tension_indep, ind, loo)) for s, ind, loo in fits if ind], 'loo_tension_A_tracer_vs_rest')
    B = table([dict(tracer=s, **compare(tension_nested, loo, ALL)) for s, _i, loo in fits] if all_ok else [], 'loo_tension_B_loo_vs_all')
    if B is not None and B.isna().any().any():
        print('B: nan = C_loo - C_all not positive definite (nested N_sigma undefined); the conservative value is still given')
    summary_figure(A, B)
    if all_ok and fits:
        triangle([mcs(ALL, TESTED, 'all tracers')] + [mcs(loo, TESTED, f'no {s}') for s, _i, loo in fits], ['k'] + [COLOR[s] for s, _i, _l in fits],
                 [True] + [False] * len(fits), 'loo_vs_all_triangle')
    for s, ind, loo in fits:
        if ind and all_ok:
            triangle([mcs(ALL, TESTED, 'all tracers'), mcs(loo, TESTED, 'all other tracers'), mcs(ind, TESTED, f'{s} alone')], ['k', '0.55', COLOR[s]], [True, True, True],
                     f'loo_tracer_vs_rest_{s}_triangle')


if __name__ == '__main__':
    main()
#%% LOO table: each tracer alone vs the joint fit to the other five tracers, Gaussian N_sigma only
# Standalone: needs only the chains. The imports are for running it without the cells of plot_loo_tension.py.
import glob
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import chi2 as chi2_dist, norm

CHAIN_ROOT = Path('/spiffball/cosweeney/data/chains/fits_11par_apfix_v2_v3')       # V3_CHAIN_ROOT: individual and leave-one-out chains are both here
FOLDER = CHAIN_ROOT / 'compact_v3'
SMIN, SMAX = 25, 130                       # PROVISIONAL: these fits were run with s_max = 130 (highest data bin missing); redo with 132
W_NU = 0.0006442                           # omega_nu of the fits: Omega_m = (ombh2 + omch2 + W_NU) / h^2
TRACERS = [('BGS', 'BGS'), ('LRG1', 'LRG_0.4'), ('LRG2', 'LRG_0.6'), ('LRG3', 'LRG_0.8'), ('ELG2', 'ELG'), ('QSO', 'QSO')]    # (name in the LOO chain, substring of the individual chain name)
COLS = [('omegam', r'\Omega_m'), ('omch2', r'\omega_{\rm cdm}'), ('h', r'H_0'), ('logA', r'\ln(10^{10}A_s)')]       # one-parameter tests (N_sigma of h = that of H_0 = 100 h)
JOINT = ['omch2', 'h', 'logA']             # the last column tests these three together (omegam is derived from them and ombh2; ombh2, ns are prior-dominated)
OUT = CHAIN_ROOT / 'plots_gd_loo_smax130' / 'loo_tension_table_gaussian.tex'


def samples(name, params):
    """All post-burn-in, thinned samples of `params`, array (N, len(params)); None if the chain is missing, not converged or has a recorded smax != SMAX."""
    root = FOLDER / name
    if not Path(f'{root}.status.json').exists():
        print(f'{name}: no chain')
        return None
    st = json.load(open(f'{root}.status.json'))
    if not st.get('converged') or st.get('smax') not in (None, SMAX):
        print(f"{name}: converged = {st.get('converged')}, smax = {st.get('smax')}, skipped")
        return None
    with h5py.File(f'{root}.h5', 'r') as f:
        it = int(f['mcmc'].attrs['iteration'])
        arr = f['mcmc/chain'][st['discard']:it:st['thin']]
    c = {n: arr[..., i].ravel() for i, n in enumerate(st['param_names'])}
    c['omegam'] = (c['ombh2'] + c['omch2'] + W_NU) / c['h'] ** 2
    return np.column_stack([c[p] for p in params])


def nsigma_gauss(a, b):
    """Gaussian N_sigma of the difference of independent posteriors a, b (samples (N, n)): chi2 = dm^T (C_a + C_b)^-1 dm, p = chi2_n survival function, N_sigma = isf_N(p / 2)."""
    dm = a.mean(0) - b.mean(0)
    C = np.atleast_2d(np.cov(a.T)) + np.atleast_2d(np.cov(b.T))
    q = float(dm @ np.linalg.solve(C, dm))
    return float(norm.isf(chi2_dist.sf(q, a.shape[1]) / 2))


params = [p for p, _ in COLS]
joint_idx = [params.index(p) for p in JOINT]
rows = []
for short, frag in TRACERS:
    ind = [Path(f).name[:-len('.status.json')] for f in glob.glob(str(FOLDER / f'compact_v3_dr1_indiv_*_smin{SMIN}.status.json')) if f'_indiv_{frag}' in Path(f).name]
    if not ind:
        print(f'{short}: no individual-tracer chain')
    a = samples(ind[0], params) if ind else None
    b = samples(f'compact_v3_dr1_joint_no{short}_smin{SMIN}', params)
    ok = a is not None and b is not None
    rows.append((short, [nsigma_gauss(a[:, [k]], b[:, [k]]) for k in range(len(params))] + [nsigma_gauss(a[:, joint_idx], b[:, joint_idx])] if ok else [None] * (len(params) + 1)))


def entry(v):
    return '--' if v is None else f'${v:.1f}$'


head = ' & '.join(['Dataset'] + [f'${label}$' for _, label in COLS] + [r'$(\omega_{\rm cdm},H_0,\ln(10^{10}A_s))$']) + r' \\'
body = [f'{short} & ' + ' & '.join(entry(v) for v in vals) + r' \\' for short, vals in rows]
caption = (r'Gaussian-equivalent significance $N_\sigma$ of the difference between the fit to each tracer-bin alone and the joint fit to the other five tracer-bins (leave-one-out), '
           r'with $s_{\rm min}=26\,h^{-1}{\rm Mpc}$. For each parameter, $N_\sigma$ is the one-dimensional Gaussian significance of $\chi^2=\Delta\bar\theta^2/(\sigma_A^2+\sigma_B^2)$ '
           r'with one degree of freedom, where $\Delta\bar\theta$ is the difference of the posterior means and $\sigma_A$, $\sigma_B$ are the posterior standard deviations of the two fits. '
           r'The last column uses $\chi^2=\Delta\bar\theta^{T}(C_A+C_B)^{-1}\Delta\bar\theta$ with three degrees of freedom for the three parameters together. '
           r'The two fits are treated as independent.')
tex = '\n'.join([
    '% PROVISIONAL: chains fit with s_max = 130 (highest data bin missing); regenerate with the s_max = 132 chains',
    r'\begin{table*}', r'\centering', r'\renewcommand{\arraystretch}{1.2}',
    r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'c' * (len(COLS) + 1) + '}',
    r'\toprule', head, r'\midrule', *body, r'\bottomrule', r'\end{tabular*}',
    r'\caption{' + caption + '}', r'\label{tab:loo_tension}', r'\end{table*}'])
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(tex + '\n')
print(tex)
