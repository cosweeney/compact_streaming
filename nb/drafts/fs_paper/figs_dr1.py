"""
FS-paper figures from the DR1 fits (baseline = slopes-on compact_v3 at s_min = 25; raw chains). Chains that do not exist yet (the v2 Gaussian / low-M / high-M fits at s_min = 25, individual-tracer fits) are skipped with a message.
Run cell by cell or as a script.

  6. DR1 fit quality (monopole and quadrupole, single-mock error bars, model at the MAP) in a row of six panels, with the baseline and DESI DR1 FS-only constraints in sigma_8 vs Omega_m and h vs Omega_m underneath; chi2 table printed
  7. the same two constraint panels with the joint fit (filled black) and the six individual-tracer fits
  8. the five sampled cosmological parameters (posterior mean +- std) for every s_min of the DR1 joint fit, labelled by the smallest data point actually fit (no truth line)
  9. triangle plot: baseline vs the Gaussian model (v2 emulator)
 10. triangle plot: baseline vs the low-M and high-M models (v2 emulators)
 11. triangle plot: baseline vs the no-slope model (compact_v3_noslope)
 12. mean with the 1-D 68% limits (filled) and the MAP (open) of each sampled parameter for the joint fit, the six individual fits and DESI DR1 FS-only
"""
#%% setup
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()))
from fs_common import *

PLOTS_TO_RUN = set(range(6, 13))
SMIN = 25
REST = joint_rest('dr1', SMIN)
fs, fs_map = desi()


def individuals():
    """[(short name, colour, rest)] of the individual-tracer DR1 chains that exist."""
    out = []
    for short, kfrag, color in TRACERS:
        rest = indiv_rest('v3', 'dr1', kfrag, SMIN)
        if have('v3', rest):
            out.append((short, color, rest))
        else:
            print(f'no individual DR1 chain for {short} at s_min = {SMIN}')
    return out


#%% 6. DR1 fit quality and constraints
if 6 in PLOTS_TO_RUN:
    if have('v3', REST) and fs is not None:
        items = [dict(smp=fs, color=PURPLE, filled=True, a68=0.30, a95=0.45, label='DESI DR1 FS-only', name='DESI DR1 FS-only'),          # DESI: faint 68% fill, 95% fill stays visible
                 dict(smp=sigma8_mcs('v3', REST), color=BASE, filled=True, alpha=0.95, a95=0.60, label=r'$s_{\rm min}={smin}\ h^{-1}$Mpc', name=cname('v3', REST))]
        fit_quality_with_constraints('fig06_dr1_fit_quality', 'v3', REST, 'dr1', items, legend_between=True)
    else:
        print('plot 6: needs the baseline DR1 chain and the DESI chain')

#%% 6b. cosmology table of the fig 6 fit: the six individual-tracer fits and the joint fit, with chi2 / (N_data - N_par); LaTeX table
# All settings of the table live in this cell (nothing in fs_common.py), so the table can be changed here alone. The same table as cell 4b of figs_mocks.py, for the real DESI DR1 data:
# chi2 is with the fit covariance of the DR1 data (semi-analytic), at the MAP of each chain.
PRINT_TABLE = True
TABLE_NAMES = {'omegam': r'$\Omega_m$', 'h100': r'$H_0$', 'sigma8': r'$\sigma_8$', 'logA': r'$\ln(10^{10}A_s)$', 'ns': r'$n_s$'}      # column order and headers; drop a key to drop the column


def pm(mean, e_lo, e_hi):
    """LaTeX 'mean +- err' (errors within 15% of each other) or 'mean^{+up}_{-low}' (asymmetric); errors to two significant digits."""
    dec = max(0, 1 - int(np.floor(np.log10(min(e_lo, e_hi)))))
    if abs(e_hi - e_lo) <= 0.15 * max(e_hi, e_lo):
        return rf'${mean:.{dec}f} \pm {(e_lo + e_hi) / 2:.{dec}f}$'
    return rf'$' + f'{mean:.{dec}f}' + '^{+' + f'{e_hi:.{dec}f}' + '}_{-' + f'{e_lo:.{dec}f}' + '}$'


def fit_row(name, rest):
    """dict(name, cells {column: LaTeX}, chi2, n_data, n_par) of the chain `rest`; cells are '--' (and chi2 None) where the chain or its fit-layer problem is missing."""
    row = dict(name=name, cells={k: '--' for k in TABLE_NAMES}, chi2=None, n_data=None, n_par=None)
    if rest is None or not have('v3', rest):
        print(f'  no DR1 chain for {name}' + ('' if rest is None else f': {cname("v3", rest)}'))
        return row
    lim = {**limits(sigma8_mcs('v3', rest), ['omegam', 'h', 'sigma8']), **limits(mcs('v3', rest), ['logA', 'ns'])}
    lim['h100'] = {k: 100 * v for k, v in lim.pop('h').items()}
    for k in TABLE_NAMES:
        st = lim[k]
        row['cells'][k] = pm(st['mean'], st['mean'] - st['lower'], st['upper'] - st['mean'])
    try:
        problem = problem_for('v3', rest)
        ev = evaluate(problem, theta_map('v3', rest))
    except Exception as err:                                           # e.g. no fit-layer spec for this chain name
        print(f'  no chi2 for {cname("v3", rest)}: {type(err).__name__}: {err}')
        return row
    row.update(chi2=sum(e['chi2'] for e in ev), n_data=sum(len(e['data']) for e in ev), n_par=problem.ndim)
    return row


if PRINT_TABLE and load_fv():
    print(f"\ntable: DR1, s_min = {SMIN}; chains of {CHAIN_ROOT.name}")
    rows = [fit_row(short, indiv_rest('v3', 'dr1', kfrag, SMIN)) for short, kfrag, _c in TRACERS]
    rows.append(fit_row('All', REST))
    fmt_chi2 = lambda r: '--' if r['chi2'] is None else rf"${r['chi2']:.0f}\,/\,({r['n_data']}-{r['n_par']})$"
    cols = list(TABLE_NAMES)
    # ---- plain text
    print(f"{'':6s}" + ''.join(f'{TABLE_NAMES[k].replace(chr(36), ""):>26s}' for k in cols) + f"{'chi2 / (N_data - N_par)':>26s}")
    for r in rows:
        print(f"{r['name']:6s}" + ''.join(f"{r['cells'][k].replace(chr(36), ''):>26s}" for k in cols) + f"{fmt_chi2(r).replace(chr(36), ''):>26s}")
    # ---- LaTeX (needs \usepackage{booktabs})
    head = ' & '.join(['Dataset'] + [TABLE_NAMES[k] for k in cols] + [r'$\chi^2/{\rm ndof}$']) + r' \\'
    body = [' & '.join([r['name']] + [r['cells'][k] for k in cols] + [fmt_chi2(r)]) + r' \\' for r in rows[:-1]]
    last = ' & '.join([rows[-1]['name']] + [rows[-1]['cells'][k] for k in cols] + [fmt_chi2(rows[-1])]) + r' \\'
    first_bin = int(round(min(float(np.min(d['s_data'])) for d in problem_for('v3', REST).data))) if have('v3', REST) else SMIN
    caption = (r'\caption{Cosmological constraints (posterior mean and 68\% limits) from fitting DESI DR1 with the compact skew-$t$ model, for each of the six tracer-bins individually and for the joint fit (All), '
               rf'with $s_{{\rm min}}={first_bin}\,h^{{-1}}{{\rm Mpc}}$. The last column gives $\chi^2/({{\rm N_{{data}}}}-{{\rm N_{{par}}}})$ at the maximum a posteriori point.}}')
    lines = [r'\begin{table*}', r'\centering', r'\renewcommand{\arraystretch}{1.2}', r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'c' * (len(cols) + 1) + '}', r'\toprule', head, r'\midrule'] + body + [r'\midrule', last, r'\bottomrule', r'\end{tabular*}', caption, r'\label{tab:dr1_cosmo}', r'\end{table*}']      # table* spanning both REVTeX columns; tabular* stretched to the text width (spacing between the columns grows to fill it)
    latex = '\n'.join(lines)
    print('\n' + latex)
    (FIG_DIR / 'tab_dr1_cosmo.tex').write_text(latex + '\n')
    print(f"\nwritten to {FIG_DIR / 'tab_dr1_cosmo.tex'}")

#%% 7. DR1 joint and individual constraints
if 7 in PLOTS_TO_RUN:
    ind = individuals()
    if have('v3', REST) and ind:
        # the setup of nb/fits/11par_v3/plot_v3_chains_gd.py (v2: cell 14): getdist plots_2d, default filled contours in the DESI tracer colours (lws 1.0), the joint fit (black) last so it sits on top, small legend in the first panel
        roots = [sigma8_mcs('v3', rest) for _s, _c, rest in ind] + [sigma8_mcs('v3', REST)]
        cols = [c for _s, c, _r in ind] + ['k']
        labs = [s_ for s_, _c, _r in ind] + ['Joint']
        st = plots.GetDistPlotSettings()
        st.axes_fontsize, st.lab_fontsize, st.legend_fontsize = 14, 18, 16
        st.legend_frame = False
        st.axis_tick_max_labels = 4
        g = plots.get_subplot_plotter(width_inch=7.2, scaling=False, settings=st)
        g.plots_2d(roots, param_pairs=[['omegam', 'sigma8'], ['omegam', 'h']], nx=2, filled=True, colors=cols, lws=[1.0] * len(roots))
        for lg in list(g.fig.legends):
            lg.remove()
        g.fig.axes[1].legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, labs)], frameon=False, fontsize=10, loc='upper right')
        for ax, py in zip(g.fig.axes[:2], ('sigma8', 'h')):
            ax.set_xlabel(f'${LABELS["omegam"]}$')
            ax.set_ylabel(f'${LABELS[py]}$')
        save_show(g.fig, 'fig07_dr1_joint_vs_individual', [cname('v3', r) for r in [r_ for _s, _c, r_ in ind] + [REST]])

#%% 8. DR1 s_min series
if 8 in PLOTS_TO_RUN:
    smin_series('fig08_dr1_smin_series', 'dr1', params=DATA_DRIVEN, show_map=False)

#%% 9-11. triangle plots, baseline vs variants
TRI_FONTS = (12, 20, 20)       # (tick labels, axis labels, legend) in points
BASE_LABEL = r'Joint baseline'
VARIANTS = {9: [('gauss', 'Compact Gaussian', 'tab:orange', '--')],
            10: [('lowM', r'Low $M$', 'tab:purple', '--'), ('highM', r'High $M$', 'tab:red', '--')],
            11: [('v3ns', 'No slopes', 'tab:green', '--')]}
NAMES = {9: 'fig09_dr1_gaussian', 10: 'fig10_dr1_lowM_highM', 11: 'fig11_dr1_noslope'}

for n, variants in VARIANTS.items():
    if n not in PLOTS_TO_RUN:
        continue
    if not have('v3', REST):
        print(f'plot {n}: no baseline chain')
        continue
    items = [item(mcs('v3', REST, label=BASE_LABEL), BASE, True, name=cname('v3', REST))]
    for key, label, color, ls in variants:
        if have(key, REST):
            items.append(item(mcs(key, REST, label=label), color, False, ls, name=cname(key, REST)))
        else:
            print(f'plot {n}: no chain {cname(key, REST)} yet')
    if len(items) > 1:
        triangle(NAMES[n], items, width=8.0, fonts=TRI_FONTS)


#%% 10b. shift of the ln(10^10 A_s) posterior mean for the low-M and high-M fits, relative to the baseline
base = mcs('v3', REST)
mb, sb = base.mean('logA'), base.std('logA')
print(f'baseline {cname("v3", REST)}: ln(10^10 A_s) = {mb:.4f} +- {sb:.4f}')
for key in ('lowM', 'highM'):
    if not have(key, REST):
        print(f'no chain {cname(key, REST)} yet')
        continue
    v = mcs(key, REST)
    mv, sv = v.mean('logA'), v.std('logA')
    d = mv - mb
    print(f'{key:6s}: {mv:.4f} +- {sv:.4f} | shift {d:+.4f} = {d / sb:+.2f} sigma_baseline = {d / np.hypot(sb, sv):+.2f} sigma_quad')

#%% 11b. FoM of every 2-parameter plane of the triangle plot: baseline vs no slopes
from itertools import combinations

def fom_2d(smp, px, py):
    """FoM = 1 / sqrt(det C) of the two-parameter covariance, and the 68% contour area from getdist's smoothed 2-D density."""
    fom = 1.0 / np.sqrt(np.linalg.det(smp.cov([px, py])))
    d = smp.get2DDensity(px, py)
    lev = d.getContourLevels([0.68])[0]
    return fom, (d.P >= lev).sum() * (d.x[1] - d.x[0]) * (d.y[1] - d.y[0])

if have('v3', REST) and have('v3ns', REST):
    base, nosl = mcs('v3', REST), mcs('v3ns', REST)
    print(f'{"plane":18s} {"FoM base":>10s} {"FoM no slopes":>14s} {"FoM base / no slopes":>21s} {"area no slopes / base":>22s}')
    for px, py in combinations(SAMPLED, 2):
        f_b, a_b = fom_2d(base, px, py)
        f_n, a_n = fom_2d(nosl, px, py)
        print(f'{px + " - " + py:18s} {f_b:10.4g} {f_n:14.4g} {f_b / f_n:21.2f} {a_n / a_b:22.2f}')
else:
    print(f'plot 11b: needs {cname("v3", REST)} and {cname("v3ns", REST)}')

#%% 11a. loader for chains from a given root (the LOO and b1-only fits are in the old, s_max = 130 root; fs_common.mcs reads the smax132 root)
import json, h5py
CHAINS_130 = Path('/spiffball/cosweeney/data/chains/fits_11par_apfix_v2_v3')       # PROVISIONAL s_max = 130; point at ..._smax132 once the LOO / b1-only fits are re-run with s_max = 132

def usable_at(root, model, name):
    p = Path(root) / model / f'{name}.status.json'
    if not p.exists():
        print(f'{name}: no chain in {Path(root) / model}')
        return False
    st = json.load(open(p))
    print(f"{name}: converged = {st.get('converged')}, smax recorded = {st.get('smax')}")
    return bool(st.get('converged'))

def mcs_at(root, model, name, label):
    base = Path(root) / model / name
    st = json.load(open(f'{base}.status.json'))
    with h5py.File(f'{base}.h5', 'r') as f:
        it = int(f['mcmc'].attrs['iteration'])
        arr = f['mcmc/chain'][st['discard']:it:st['thin'], :, :]
    use = [p for p in SAMPLED if p in st['param_names']]
    stack = arr[..., [st['param_names'].index(p) for p in use]]
    return MCSamples(samples=[stack[:, w] for w in range(stack.shape[1])], names=use, labels=[LABELS[p] for p in use], label=label, settings=SMOOTH)


#%% 11b. triangle: baseline vs the joint fit without the QSO (s_min = 25), solid contours in the QSO colour
QSO_COLOR = next(c for short, _k, c in TRACERS if short == 'QSO')
ALL_NAME, NOQSO_NAME = 'compact_v3_dr1_joint_smin25', 'compact_v3_dr1_joint_noQSO_smin25'
if usable_at(CHAINS_130, 'compact_v3', ALL_NAME) and usable_at(CHAINS_130, 'compact_v3', NOQSO_NAME):
    triangle('fig11b_dr1_noQSO_smax130',
             [item(mcs_at(CHAINS_130, 'compact_v3', ALL_NAME, BASE_LABEL), BASE, True, name=ALL_NAME),
              item(mcs_at(CHAINS_130, 'compact_v3', NOQSO_NAME, 'No QSO'), QSO_COLOR, False, '-', name=NOQSO_NAME)],
             width=8.0, fonts=TRI_FONTS)


#%% 11c. triangle: baseline (b1+b2) vs the b1-only joint fit (s_min = 25), black dashed contours
B1_REF_MODEL = 'compact_v3'                        # b1+b2 reference: 'compact_v3' = slopes-on baseline; 'compact_v3_noslope' = the model the b1-only chains were run with
REF_NAME, B1_NAME = f'{B1_REF_MODEL}_dr1_joint_smin25', 'compact_v3_noslope_b1only_dr1_joint_smin25'
if usable_at(CHAINS_130, B1_REF_MODEL, REF_NAME) and usable_at(CHAINS_130, 'compact_v3_noslope', B1_NAME):
    triangle('fig11c_dr1_b1only_smax130',
             [item(mcs_at(CHAINS_130, B1_REF_MODEL, REF_NAME, r'Baseline, $b_1+b_2$'), BASE, True, name=REF_NAME),
              item(mcs_at(CHAINS_130, 'compact_v3_noslope', B1_NAME, r'$b_1$ only'), 'k', False, '--', name=B1_NAME)],
             width=8.0, fonts=TRI_FONTS)

#%% 12. mean +- 68% limits and MAP, joint / individual / DESI
if 12 in PLOTS_TO_RUN:
    def map_dict(key, rest):
        names = full3(key, rest)[1]
        theta = theta_map(key, rest)
        return {p: float(theta[names.index(p)]) for p in SAMPLED}

    entries = []                              # (label, colour, MCSamples, MAP dict, chain name)
    if have('v3', REST):
        entries.append(('Joint', 'k', mcs('v3', REST), map_dict('v3', REST), cname('v3', REST)))
    entries += [(short, color, mcs('v3', rest), map_dict('v3', rest), cname('v3', rest)) for short, color, rest in individuals()]
    if fs is not None:
        entries.append(('DESI', PURPLE, fs, fs_map, 'DESI DR1 FS-only'))
    if entries:
        fig, axs = plt.subplots(len(SAMPLED), 1, figsize=(6.0, 7.0), sharex=True, layout='constrained')
        for ax, p in zip(axs, SAMPLED):
            for i, (_lab, color, smp, mp, _name) in enumerate(entries):
                st = limits(smp, [p])[p]
                ax.errorbar(i, st['mean'], yerr=[[st['mean'] - st['lower']], [st['upper'] - st['mean']]], fmt='o', ms=4, color=color, elinewidth=2.0, capsize=4, zorder=2)
                if mp and p in mp:
                    ax.plot(i, mp[p], 'o', ms=6, mfc='white', mec=color, mew=1.0, zorder=3)
                    ax.annotate(rf'{(mp[p] - st["mean"]) / smp.std(p):+.2f}$\sigma$', xy=(i, st['upper']), xytext=(0, 3), textcoords='offset points',
                                ha='center', va='bottom', fontsize=7, color='k')           # (MAP - mean) / posterior std, centred above the bar
            ax.set_ylabel(f'${LABELS[p]}$', fontsize=16)
            ax.set_xlim(-0.5, len(entries) - 0.5)
            ax.margins(y=0.25)                                                             # room above the highest bar for the labels
            ax.tick_params(labelsize=8)
        axs[0].legend(handles=[Line2D([], [], marker='o', ls='none', color='k', ms=6, label=r'Mean, 68\% limits'),
                               Line2D([], [], marker='o', ls='none', color='k', mfc='white', ms=6, label='MAP')], frameon=False, fontsize=8, ncol=2, loc='upper right')
        axs[-1].set_xticks(range(len(entries)))
        axs[-1].set_xticklabels([e[0] for e in entries], fontsize=10)
        save_show(fig, 'fig12_dr1_mean_and_map', [e[4] for e in entries])

#%% 13. 100 theta_* of the baseline DR1 posterior vs DESI DR1 FS-only vs the AbacusSummit linear grid
# 100 theta_* from CAMB (flat LCDM, one 0.06 eV neutrino) for N_THETA posterior samples of each chain; histograms are peak-normalised.
import camb
from joblib import Parallel, delayed

N_THETA, N_JOBS = 5000, 8
GRID_NPZ = CHAIN_ROOT / 'plots' / 'theta_star' / 'cache' / 'abacus_grid_theta_c130-c181_n52.npz'     # written by theta_star_check.py; skipped if missing


def theta100(ombh2, omch2, h):
    """CAMB 100 theta_* (flat LCDM, mnu = 0.06 eV); NaN if CAMB fails."""
    try:
        cp = camb.set_params(H0=100 * h, ombh2=ombh2, omch2=omch2, mnu=0.06, WantTransfer=False, WantDerivedParameters=True)
        return camb.get_results(cp).get_derived_params()['thetastar']
    except Exception:
        return np.nan


def theta_of_chain(smp, seed=0):
    """100 theta_* for N_THETA weighted-resampled posterior samples of a getdist MCSamples (needs parameters ombh2, omch2, h)."""
    idx = {p: smp.paramNames.numberOfName(p) for p in ('ombh2', 'omch2', 'h')}
    if min(idx.values()) < 0:
        raise KeyError(f'missing {[p for p, i in idx.items() if i < 0]}; has {smp.getParamNames().list()}')
    w = smp.weights / smp.weights.sum()
    rows = np.random.default_rng(seed).choice(len(w), N_THETA, p=w)
    x = smp.samples[rows]
    t = Parallel(n_jobs=N_JOBS)(delayed(theta100)(x[i, idx['ombh2']], x[i, idx['omch2']], x[i, idx['h']]) for i in range(N_THETA))
    t = np.array(t)
    return t[np.isfinite(t)]


if have('v3', REST) and fs is not None:
    sets = [('DESI DR1 FS-only', PURPLE, theta_of_chain(fs)),
            ('Compact (baseline)', BASE, theta_of_chain(mcs('v3', REST)))]
    for lab, _c, t in sets:
        print(f'{lab}: 100 theta_* = {t.mean():.5f} +- {t.std():.5f}')

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    lo, hi = min(t.min() for *_, t in sets), max(t.max() for *_, t in sets)
    bins = np.linspace(lo, hi, 50)
    for lab, color, t in sets:
        c, e = np.histogram(t, bins=bins)
        ax.stairs(c / c.max(), e, color=color, lw=1.4, label=lab)
    if GRID_NPZ.exists():
        g = np.load(GRID_NPZ)['theta']
        c, e = np.histogram(g, bins=np.linspace(g.min(), g.max(), 13))
        ax.stairs(c / c.max(), e, color='0.4', fill=True, alpha=0.6, label=rf'AbacusSummit grid ($n={len(g)}$)')
    else:
        print(f'no cached Abacus grid theta_* at {GRID_NPZ}: grid histogram skipped')
    ax.set_xlabel(r'$100\,\theta_*$')
    ax.set_ylabel('normalized (peak = 1)')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_show(fig, 'fig13_dr1_thetastar', [cname('v3', REST)])
else:
    print('plot 13: needs the baseline DR1 chain and the DESI chain')