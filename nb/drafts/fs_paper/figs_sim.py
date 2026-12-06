"""
FS-paper figures from the AbacusSummit halos of fullrange_config.py bin K_FULL (now the central narrow bin 2, logM [13, 13.1], averaged over the 25 phases; bins 5+ are single-phase samples), c000 cosmology. Plot-only: reads fs_cache/fs_sim_cache.h5
(build_fs_cache.py, after measure_fullrange_vr.py and measure_fullrange_xi_s.py), no fits are run here. Model curves use the 11-parameter defaults (Config._MEAN_PARAMS) and compact.model only.

  1. r^2 xi_hh(r) and <v_r|r> (data points, band = the error: within-box jackknife of the one box, or the error on the 25-phase mean for a narrow bin) with the (b1, b2) fit with intrinsic scatter and the b1-only fit (b2 = B2_OF_B1(b1)) on the same axes (20 < r <= 130 h^-1 Mpc), and
     (model - data) / sigma underneath; fig01_xihh_vr uses the jackknife covariances as measured, fig01_xihh_vr_s25 fits and shows them divided by 25 (sigma^2 / 25, the error of a 25-phase mean); fit results printed
  2. P(v_los | r_perp, r_los) at r_perp = r_los = 15, 30, 60 h^-1 Mpc, the pair histograms of the same full-range sample and box as plots 1 and 3: skew-t model at the c000 cosmology with the (b1, b2) of the
     standard fit of plot 1, and the best-fit Gaussian (least squares to the histogram, free mean and standard deviation). If the full-range cache has no histograms yet (build_fs_cache.py section fig7),
     it falls back, with a message, to the EXISTING narrow-bin cache (paper_figs_cache.h5: bin 2, logM in [13, 13.1], 25 phases stacked) and that bin's own (b1, b2)
  3. redshift-space multipoles xi_0, xi_2, xi_4 of the box (band = its within-box jackknife error) with (solid) the simultaneous skew-t FIT of the compact-model parameters to all three (full jackknife
     covariance, (b1, b2) of the fig 1 b1 + b2 fit) and (dashed) the PREDICTION with those parameters from the calibrated emulator at the c000 cosmology; residuals in units of the jackknife error; chi2, N_data,
     N_modes, N_par and the p-value printed. Residual y-limits come from the fitted window only (fs_common.residual_ylim)
"""
#%% setup
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()))
from fs_common import *
import compact.model as cm
from compact.config import Config
import fullrange_config as cfg
from scipy.optimize import curve_fit
from scipy.interpolate import InterpolatedUnivariateSpline

PLOTS_TO_RUN = {1, 2, 3}
SIM_CACHE = CACHE_DIR / cfg.cache_name()                        # fs_sim_cache_bin<K>.h5
K = cfg.K_FULL                                                  # bin index of the full-range sample in the cache
PAPER_CACHE = HERE.parent / 'auto_update' / 'paper_figs_cache.h5'      # existing narrow-bin cache (nb/drafts/auto_update), plot 2's fallback
K_HIST, LOGM_HIST = 2, (13.0, 13.1)                             # its mass bin for the velocity histograms: bin 2 of build_paper_cache.LOG_MASS_EDGES
PARS = np.asarray(Config._MEAN_PARAMS, dtype=float)             # 11-parameter model defaults
R_MIN_FIT, R_MAX_FIT = 20.0, 130.0                              # fits to xi_hh and <v_r|r> use R_MIN_FIT < r <= R_MAX_FIT [h^-1 Mpc]; only that range is shown
SAMPLE_BASE = f"AbacusSummit c000{'' if cfg.PHASE_MODE else '_ph000'}, {cfg.sample_label()}"
SAMPLE = f'{SAMPLE_BASE}, {cfg.error_label()}'
r_p = r_l = np.linspace(5, 140, 136)[:-1] + 0.5                 # pair-histogram bin centres (R_perp, r_los)

matplotlib.rcParams['axes.labelsize'] = 10


def read_group(g):
    return {k: (read_group(v) if isinstance(v, h5py.Group) else v[()]) for k, v in g.items()}


C = {}
if SIM_CACHE.exists():
    with h5py.File(SIM_CACHE, 'r') as f:
        C = read_group(f['auto'])
print(f'full-range cache {SIM_CACHE}: ' + (f'sections {list(C)}' if SIM_CACHE.exists() else 'NOT FOUND (written by build_fs_cache.py after the measurements)'))


def missing(plot, need):
    """Say why a plot is skipped instead of silently drawing nothing."""
    print(f'plot {plot}: skipped, the cache has no {need}; run the measurements (measure_fullrange_vr.py, measure_fullrange_xi_s.py) and then build_fs_cache.py')
P = {}                                    # plot 2 data: the full-range cache if it has the histograms, else the existing narrow-bin cache
if 2 in PLOTS_TO_RUN:
    if 'fig7' in C and f'bin_{K}' in C.get('fig1', {}):
        P = {'fig7': C['fig7'], 'fig1': C['fig1'][f'bin_{K}'], 'sample': SAMPLE_BASE, 'source': 'standard fit of plot 1'}
    elif PAPER_CACHE.exists():
        print('plot 2: no full-range histograms in the cache yet (build_fs_cache.py fig7); using the existing narrow-bin cache')
        with h5py.File(PAPER_CACHE, 'r') as f:
            P = {'fig7': read_group(f['auto/fig7']), 'fig1': read_group(f[f'auto/fig1/bin_{K_HIST}'])}
        P['sample'] = f"AbacusSummit c000, {int(P['fig7']['bin']['n_phases'])} phases, logM in [{LOGM_HIST[0]:g}, {LOGM_HIST[1]:g}]"
        P['source'] = 'narrow-bin fit'


#%% 1. xi_hh and <v_r|r> with the b1 + b2 fit (the plot function for cells 1-1c)
RES_PERCENT = False      # used by frac=True of plot_fig1 (cell 1b)
FRAC_MASK = 0.05         # fractional residuals: bins with |data| below this fraction of the peak |data| are left out
FIG1_VARIANTS = {'': ('fig01_xihh_vr', f'errors: {cfg.error_label()}')}                  # suffix of the fig1 groups in the cache -> (file name, error description)
if not cfg.PHASE_MODE:                                                                   # a single box also gets the sigma^2 / 25 variant (a 25-phase bin already has errors on the mean)
    FIG1_VARIANTS['_s25'] = ('fig01_xihh_vr_s25', 'errors: jackknife sigma^2 / 25 (fits and bands)')


def plot_fig1(suffix, fname, err_label, frac=False, fits=None, r_min=R_MIN_FIT, note='fits: b1 + b2 and b1 only', err_keys=('xi_err', 'vr_err')):
    """frac=False: residuals in units of the plotted sigma; frac=True: the fractional difference (model - data) / data (times 100 if RES_PERCENT), leaving out the bins where |data| < sigma or |data| < FRAC_MASK x its peak (xi_hh near its zero crossing, where the ratio is meaningless)."""
    if fits is None:                                                    # default: the b1 + b2 and b1-only fits of the cache built by build_fs_cache.py
        fits = [(C[f'fig1{suffix}'][f'bin_{K}'], 'tab:blue', r'$b_1+b_2$'), (C[f'fig1_b1only{suffix}'][f'bin_{K}'], 'tab:red', r'$b_1$ only')]
    d = fits[0][0]                                                      # the data and their errors are taken from the first fit
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex='col', gridspec_kw={'height_ratios': [2, 1]}, layout='constrained')
    sx = d['r_xi'] <= R_MAX_FIT                                         # only r <= R_MAX_FIT is shown (a cache built before the cut is trimmed here)
    sv = np.isfinite(d['vr']) & (d['r_vr'] <= R_MAX_FIT)
    r_x, xi, xi_err = d['r_xi'][sx], d['xihh'][sx], d[err_keys[0]][sx]  # data and errors are the same for all fits (err_keys picks the errors: phase scatter or averaged jackknife)
    r_v, vr, vr_err = d['r_vr'][sv], d['vr'][sv], d[err_keys[1]][sv]
    panels = ((r_x, r_x ** 2 * xi, r_x ** 2 * xi_err, lambda dd: r_x ** 2 * dd['xi_model'][sx], r'$r^2\xi_{\rm hh}(r)$ [$(h^{-1}{\rm Mpc})^2$]'),
              (r_v, vr, vr_err, lambda dd: dd['vr_model'][sv], r'$\langle v_r|r\rangle$ [km/s]'))
    for a, ar, (r, y, e, model, ylab) in zip(ax[0], ax[1], panels):
        a.fill_between(r, y - e, y + e, color='k', alpha=0.25, lw=0)
        a.plot(r, y, 'o', ms=2.5, c='k', zorder=2)
        good = (np.abs(y) > e) & (np.abs(y) > FRAC_MASK * np.max(np.abs(y))) if frac else np.ones(len(y), bool)      # bins near a zero crossing of the data are left out
        scale = 100.0 if RES_PERCENT else 1.0
        if not frac:
            ar.axhspan(-2, 2, color='k', alpha=0.12, lw=0)            # residuals in units of the plotted sigma
            ar.axhspan(-1, 1, color='k', alpha=0.22, lw=0)
        ar.axhline(0, c='k', lw=0.6)
        res_fit = []
        for dd, color, label in fits:
            m = model(dd)
            a.plot(r, m, '-', c=color, lw=1.4, zorder=3, label=label)
            res = scale * (m - y) / np.where(good, y, np.nan) if frac else (m - y) / e
            ar.plot(r, res, 'o-', ms=2.5, lw=0.8, c=color)
            res_fit.append(res[r > r_min])
        if frac:                                                  # limits from the fitted range only (r > r_min)
            lim = 1.2 * np.nanmax(np.abs(np.concatenate(res_fit)))
            ar.set_ylim(-lim, lim)
        else:
            ar.set_ylim(*residual_ylim(np.concatenate(res_fit)))      # limits from the fitted range only (r > r_min)
        a.set_ylabel(ylab)
        ar.set_ylabel((r'(model $-$ data)$/$data' + (r' [\%]' if RES_PERCENT else '')) if frac else r'(model $-$ data)$/\sigma$')
        ar.set_xlabel(r'$r$ [$h^{-1}$ Mpc]')
        ar.set_xlim(r[0], R_MAX_FIT)
    ax[0, 1].axhline(0, c='k', ls='--', lw=0.6, zorder=0)
    ax[0, 0].axhline(0, c='k', ls='--', lw=0.6, zorder=0)           # y = 0 guide for r^2 xi_hh as well
    ax[0, 0].legend(frameon=False, fontsize=8, loc='upper right')
    for a in ax.flat:
        a.axvline(r_min, color='gray', ls=':', lw=0.8)
        a.tick_params(labelsize=8)
    for dd, _c, label in fits:
        if 'chi2' in dd:
            print(f"{fname}, {label.replace('$', '')}: b1 = {float(dd['b1']):.3f}, b2 = {float(dd['b2']):.3f}, eps_xi = {float(dd['eps_xi']):.3f}, eps_v = {float(dd['eps_v']):.3f}; "
                  f"chi2 = {float(dd['chi2']):.1f}, N_data = {int(dd['n_data'])}, N_modes = {int(dd['n_modes']) if 'n_modes' in dd else 'n/a (older cache)'}, N_par = {int(dd['n_par'])}, p-value = {float(dd['p_value']):.3g} "
                  f"(covariances x {float(dd.get('cov_scale', 1.0)):g}; {dd.get('error_kind', 'jackknife')}: {int(dd['n_jk_xi'])} for xi_hh, {int(dd['n_jk_vr'])} for v_r; {r_min:g} < r <= {R_MAX_FIT:g} in the fit; "
                  f"largest r in the cache: {d['r_xi'].max():g})")
        else:                                                           # e.g. the first paper's cache: only the fit parameters are stored
            print(f"{fname}, {label.replace('$', '')}: b1 = {float(dd['b1']):.4f}, b2 = {float(dd['b2']):.4f}, eps_xi = {float(dd['eps_xi']):.4f}, eps_v = {float(dd['eps_v']):.4f}; no chi2 stored in this cache; fit range r > {r_min:g}")
    save_show(fig, fname, [SAMPLE_BASE, note, err_label] + (['residuals: fractional difference (model - data) / data' + (' in per cent' if RES_PERCENT else '')] if frac else []))


if 1 in PLOTS_TO_RUN:
    for suffix, (fname, err_label) in FIG1_VARIANTS.items():
        if f'bin_{K}' in C.get(f'fig1{suffix}', {}):
            plot_fig1(suffix, fname + '_b1b2', err_label, fits=[(C[f'fig1{suffix}'][f'bin_{K}'], 'tab:blue', r'$b_1+b_2$')], note='fit: b1 + b2')
        else:
            missing(1, f"section 'fig1{suffix}' (build_fs_cache.py fig1)")


#%% 1b. the same with the b1-only fit
if 1 in PLOTS_TO_RUN:
    for suffix, (fname, err_label) in FIG1_VARIANTS.items():
        if f'bin_{K}' in C.get(f'fig1_b1only{suffix}', {}):
            plot_fig1(suffix, fname + '_b1only', err_label, fits=[(C[f'fig1_b1only{suffix}'][f'bin_{K}'], 'tab:red', r'$b_1$ only')], note='fit: b1 only')
        else:
            missing(1, f"section 'fig1_b1only{suffix}' (build_fs_cache.py fig1)")


#%% 1c. the b1 + b2 fit with the error bands (and the residual units) from the averaged within-box jackknife covariances
# The fit and the chi2 printed are those of the phase covariance; only the bands and the (model - data) / sigma panels use the jackknife errors: the 25 per-phase 64-region jackknife covariances averaged and divided by 25.
if 1 in PLOTS_TO_RUN and cfg.PHASE_MODE:
    d_jk = C.get('fig1', {}).get(f'bin_{K}')
    if d_jk is not None and 'xi_err_jk' in d_jk and 'vr_err_jk' in d_jk:
        sx, sv = (d_jk['r_xi'] > R_MIN_FIT) & (d_jk['r_xi'] <= R_MAX_FIT), (d_jk['r_vr'] > R_MIN_FIT) & (d_jk['r_vr'] <= R_MAX_FIT) & np.isfinite(d_jk['vr_err_jk']) & np.isfinite(d_jk['vr_err'])
        print(f"fig01 jackknife errors / phase errors over {R_MIN_FIT:g} < r <= {R_MAX_FIT:g}: xi_hh median {np.median(d_jk['xi_err_jk'][sx] / d_jk['xi_err'][sx]):.2f} "
              f"(range {np.min(d_jk['xi_err_jk'][sx] / d_jk['xi_err'][sx]):.2f}-{np.max(d_jk['xi_err_jk'][sx] / d_jk['xi_err'][sx]):.2f}), v_r median {np.median(d_jk['vr_err_jk'][sv] / d_jk['vr_err'][sv]):.2f} "
              f"(range {np.min(d_jk['vr_err_jk'][sv] / d_jk['vr_err'][sv]):.2f}-{np.max(d_jk['vr_err_jk'][sv] / d_jk['vr_err'][sv]):.2f})")
        plot_fig1('', 'fig01_xihh_vr_b1b2_jk', 'errors: average of the 25 within-box jackknife covariances / 25', fits=[(d_jk, 'tab:blue', r'$b_1+b_2$')], err_keys=('xi_err_jk', 'vr_err_jk'),
                  note='fit: b1 + b2 (fit and chi2: phase covariance)')
    else:
        print("plot 1c: the cache has no averaged jackknife errors; rebuild with 'python build_fs_cache.py fig1' (needs the per-phase xi_hh jackknife files and pair-histogram files)")

#%% 1d. the b1 + b2 and b1-only fits together, with the error bands (and the residual units) from the averaged within-box jackknife covariances
# As 1c: the fits and the chi2 printed are those of the phase covariance; only the bands and the (model - data) / sigma panels use the jackknife errors. Both fits are drawn against the b1 + b2 group's data and jackknife errors.
if 1 in PLOTS_TO_RUN and cfg.PHASE_MODE:
    d_jk = C.get('fig1', {}).get(f'bin_{K}')
    d_b1 = C.get('fig1_b1only', {}).get(f'bin_{K}')
    if d_jk is not None and d_b1 is not None and 'xi_err_jk' in d_jk and 'vr_err_jk' in d_jk:
        plot_fig1('', 'fig01_xihh_vr_b1b2_b1only_jk', 'errors: average of the 25 within-box jackknife covariances / 25',
                  fits=[(d_jk, 'tab:blue', r'$b_1+b_2$'), (d_b1, 'tab:red', r'$b_1$ only')], err_keys=('xi_err_jk', 'vr_err_jk'),
                  note='fits: b1 + b2 and b1 only (fits and chi2: phase covariance)')
    else:
        print("plot 1d: the cache needs the b1 + b2 group with the averaged jackknife errors and the b1-only group; rebuild with 'python build_fs_cache.py fig1'")
#%% 2. velocity distributions at r_perp = r_los = 15, 30, 60 (existing narrow bin 2)
V_LIM, V_PLOT, REBIN, MIN_COUNT = 2500.0, 2000.0, 5, 1


def gauss_pdf(v, mu, sd):
    return np.exp(-0.5 * ((v - mu) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)


FIG2_Y_FLOOR = 1e-5      # log-y lower limit as a fraction of the panel's peak (as in the first paper's Fig 7a)
R_INSET, RING_W = 85.0, 5.0   # inset: radius of the (r_perp, r_los) quarter disk and the schematic width of the ring at this bin's r [h^-1 Mpc]
r_edges = np.linspace(5, 140, 136)       # edges of the 1 h^-1 Mpc pair-histogram bins in r_perp and r_los
if 2 in PLOTS_TO_RUN and P:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Wedge, Rectangle
    S = P['fig7']
    g, v = S['bin'], S['v_centers']
    b1, b2 = float(P['fig1']['b1']), float(P['fig1']['b2'])
    sample2 = P['sample']
    vr_sp = InterpolatedUnivariateSpline(g['r_tab'], g['vr_model'], k=3, ext=3)       # velocileptors <v_r|r> at (b1, b2), c000 cosmology
    cent = v.reshape(-1, REBIN).mean(axis=1)
    dv = (v[1] - v[0]) * REBIN
    edges = np.r_[cent - dv / 2, cent[-1] + dv / 2]
    vv = np.linspace(-V_LIM, V_LIM, 600)
    n_ph = int(g['n_phases']) if 'n_phases' in g else 1
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), layout='constrained')
    print(f"fig02: {sample2}; model at the c000 cosmology with b1 = {b1:.3f}, b2 = {b2:.3f} ({P['source']}); Config._MEAN_PARAMS for the 11 velocity parameters")
    for n, (ax, rp_t) in enumerate(zip(axs, S['rp_sel'])):
        j, i = int(np.argmin(np.abs(r_p - rp_t))), int(np.argmin(np.abs(r_l - rp_t)))
        counts = g[f'cell_{j}_{i}']['counts'].reshape(-1, REBIN).sum(axis=1)
        hist = counts / (counts.sum() * dv)
        m = (counts >= MIN_COUNT) & (np.abs(cent) <= V_LIM)
        mu0 = np.sum(cent[m] * hist[m]) / np.sum(hist[m])
        sd0 = np.sqrt(np.sum((cent[m] - mu0) ** 2 * hist[m]) / np.sum(hist[m]))
        (mu_g, sd_g), _ = curve_fit(gauss_pdf, cent[m], hist[m], p0=[mu0, sd0])
        print(f'   r_perp = r_los = {np.floor(rp_t):g}: {counts.sum():.3g} pairs; histogram mean {mu0:.1f}, std {sd0:.1f} km/s; best-fit Gaussian mean {mu_g:.1f}, std {sd_g:.1f} km/s')
        ax.stairs(np.where(counts >= MIN_COUNT, hist, 1e-30), edges, color='k', lw=1.2)
        ax.plot(vv, gauss_pdf(vv, mu_g, sd_g), c='C1', lw=2)
        ax.plot(vv, cm.Pv_compact(vv, r_p[j], r_l[i], vr_sp, PARS), c='C0', lw=2)
        ax.axvline(0, c='gray', ls=':', lw=1)
        ax.set_xlim(-V_PLOT, V_PLOT)
        ax.set_yscale('log')
        peak = hist[m].max()
        ax.set_ylim(peak * FIG2_Y_FLOOR, peak * 2)
        ax.set_title(rf'$r_\perp\in[{r_edges[j]:.2f}, {r_edges[j + 1]:.2f}]$, $r_{{\rm los}}\in[{r_edges[i]:.2f}, {r_edges[i + 1]:.2f}]$ $h^{{-1}}$Mpc', fontsize=13)
        ax.set_xlabel(r'$v_{\rm los}$ [km/s]', fontsize=20)
        ax.tick_params(labelsize=14)
        ins = ax.inset_axes([0.78, 0.60, 0.20, 0.36])                 # where this bin sits on the (r_perp, r_los) quarter disk
        ins.set_box_aspect(1)
        ins.set_anchor('NE')
        lim = 1.1 * R_INSET
        ins.add_patch(Wedge((0, 0), R_INSET, 0, 90, fc='gray', ec='none', alpha=0.3))
        ins.add_patch(Wedge((0, 0), np.hypot(r_p[j], r_l[i]) + RING_W / 2, 0, 90, width=RING_W, fc='gray', ec='none', alpha=0.8))
        ins.set_xlim(0, lim)
        ins.set_ylim(0, lim)
        ins.spines[['top', 'right']].set_visible(False)
        ins.add_patch(Rectangle((r_edges[j], 0), r_edges[j + 1] - r_edges[j], r_l[i], fc='k', alpha=0.4, lw=0))
        ins.add_patch(Rectangle((0, r_edges[i]), r_p[j], r_edges[i + 1] - r_edges[i], fc='k', alpha=0.4, lw=0))
        ins.vlines(r_p[j], 0, r_l[i], colors='k', lw=1)
        ins.hlines(r_l[i], 0, r_p[j], colors='k', lw=1)
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_xlabel(r'$r_\perp$', fontsize=15, labelpad=1)
        ins.set_ylabel(r'$r_{\rm los}$', fontsize=15, labelpad=1)
    axs[0].legend(handles=[Line2D([], [], c='k', lw=1.5, label='AbacusSummit (stacked phases)' if n_ph > 1 else 'AbacusSummit'), Line2D([], [], c='C0', lw=2, label='Skew-t model'),
                           Line2D([], [], c='C1', lw=2, label='Gaussian (best fit)')], fontsize=12, loc='lower center')
    fig.supylabel(r'$P(v_{\rm los}\,|\,r_\perp, r_{\rm los})$', fontsize=28)
    save_show(fig, 'fig02_velocity_distributions', [sample2, f'model: b1 = {b1:.3f}, b2 = {b2:.3f} ({P["source"]})'])


#%% 3. multipoles with residuals: the skew-t model (fit of the compact-model velocity parameters)
ERR3 = 'single_jackknife'          # errors of the data band and residuals: 'phases' (error on the 25-phase mean), 'jackknife' (the same from the averaged within-box jackknife), 'single_phases' or 'single_jackknife' (one realization, 5x larger)
CURVES3 = [('multipoles_fit', 'xi_fit', 'C0', '-', 'Skew-t model')]
have3 = [c for c in CURVES3 if c[0] in C and (c[0] != 'multipoles_fit' or 'n_modes' in C[c[0]])]       # an older multipoles_fit (13 parameters, diagonal errors) has no 'n_modes'
if 3 in PLOTS_TO_RUN and 'multipoles_fit' in C and 'n_modes' not in C['multipoles_fit']:
    print("plot 3: the cache's multipoles_fit is from the old diagonal-error fit and is not drawn; rerun  python build_fs_cache.py fit_multipoles")
if 3 in PLOTS_TO_RUN and not ('multipoles' in C and have3):
    missing(3, "sections 'multipoles' and 'multipoles_fit' (build_fs_cache.py multipoles fit_multipoles)")
if 3 in PLOTS_TO_RUN and 'multipoles' in C and have3:
    dm = C['multipoles']
    n_ph3 = int(dm['n_phases']) if 'n_phases' in dm else 1
    if ERR3 in ('jackknife', 'single_jackknife') and 'xi_err_jk_single' not in dm:
        print(f"plot 3: the cache has no jackknife errors (measure_fullrange_xi_s.py, then python build_fs_cache.py multipoles); using ERR3 = 'phases'")
        ERR3 = 'phases'
    s, sim = dm['s'], dm['xi_sim']
    sig, err3 = {'phases': (dm['xi_sim_err'], cfg.error_label()),                                                               # the band and the residual units
                 'single_phases': (dm['xi_sim_err'] * np.sqrt(n_ph3), f'one realization: phase scatter'),
                 'jackknife': (dm.get('xi_err_jk_mean'), f'error on the {n_ph3}-phase mean from the averaged within-box jackknife'),
                 'single_jackknife': (dm.get('xi_err_jk_single'), 'one realization: averaged within-box jackknife')}[ERR3]
    win_min = float(C[have3[0][0]]['fit_s_min'])
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.4), sharex=True, sharey='row', gridspec_kw={'height_ratios': [3, 1.3]}, layout='constrained')
    top_vals, res_all = [], []                                             # for the shared y-limits, from the fitted window (s >= win_min) only
    in_win = s >= win_min
    for c, l in enumerate((0, 2, 4)):
        ax, axr = axs[0, c], axs[1, c]
        ax.fill_between(s, s ** 2 * (sim[c] - sig[c]), s ** 2 * (sim[c] + sig[c]), color='k', alpha=0.25, lw=0)
        ax.plot(s, s ** 2 * sim[c], c='k', lw=1.5, label='AbacusSummit')
        ax.axhline(0, c='k', ls='--', lw=0.6, zorder=0)                    # y = 0 guide, as in fig 1
        top_vals += [(s ** 2 * (sim[c] - sig[c]))[in_win], (s ** 2 * (sim[c] + sig[c]))[in_win]]
        axr.axhspan(-2, 2, color='k', alpha=0.12, lw=0)                    # +-2 sigma and +-1 sigma bands, as in the fig 1 residuals
        axr.axhspan(-1, 1, color='k', alpha=0.22, lw=0)
        axr.axhline(0, c='k', lw=0.6)
        res_win = []
        for group, key, color, ls, label in have3:
            r = (C[group][key][c] - sim[c]) / sig[c]
            ax.plot(s, s ** 2 * C[group][key][c], c=color, ls=ls, lw=2, label=label)
            axr.plot(s, r, c=color, ls=ls, lw=1.6)
            res_win.append(r[in_win])
            top_vals.append((s ** 2 * C[group][key][c])[in_win])
        res_all += res_win
        ax.set_title(rf'$\ell={l}$', fontsize=18)
        for a in (ax, axr):
            a.axvline(win_min, color='gray', ls=':', lw=1)
            a.tick_params(labelsize=14)
        axr.set_xlabel(r'$s$ [$h^{-1}$ Mpc]', fontsize=20)
        axr.set_xlim(s[0], s[-1])
        if c == 0:
            ax.set_ylabel(r'$s^2\xi_\ell$ [$(h^{-1}{\rm Mpc})^2$]', fontsize=22)
            axr.set_ylabel(r'$\Delta_\ell/\sigma$', fontsize=20)
            ax.legend(frameon=False, fontsize=14, loc='upper right')
    top = np.concatenate(top_vals)                                          # one y-range for the three data panels and one for the three residual panels
    pad = 0.04 * (top.max() - top.min())
    axs[0, 0].set_ylim(top.min() - pad, top.max() + pad)
    axs[1, 0].set_ylim(*residual_ylim(np.concatenate(res_all)))
    for group, key, color, ls, label in have3:
        g = C[group]
        what = (f"fit to xi_0, xi_2, xi_4 (full covariance of the data, {cfg.error_label()}; {'b1, b2 + 11' if bool(g['fit_bias']) else '11 compact-model'} parameters free; "
                f"start chi2 = {float(g['chi2_start']):.1f})")
        print(f"fig03, {label}: {dm['phase']}, plotted errors: {err3} (the fit and its chi2 use the phase covariance of the mean); {what}: chi2 = {float(g.get('chi2_out', g['chi2_fit'])):.1f}, "
              f"N_data = {int(g['n_data'])}, N_modes = {int(g['n_modes']) if 'n_modes' in g else 'n/a (older cache, diagonal errors)'}, N_par = {int(g['n_par'])}, p-value = {float(g['p_value']):.3g} (s >= {win_min:g})")
    save_show(fig, 'fig03_multipoles', [SAMPLE, 'skew-t model: fit of the 11 compact-model velocity parameters (b1, b2 of the fig 1 fit)'])
# %%
import sys
sys.path.insert(0, '/home/cosweeney/code/compact_streaming/nb/drafts/auto_update')
import os, h5py
import fullrange_config as cfg
import build_paper_cache as bpc
tmpl = bpc.XIS_DIRECT_TMPL.replace('xi_s_direct_mbin', 'xi_s_direct_jk_mbin')
found = [s for s in bpc.ALL_PLANNED_PHASES if os.path.exists(tmpl.format(sim=s, k=cfg.K_FULL))]
print(len(found), 'of', len(bpc.ALL_PLANNED_PHASES), 'phases have a jk file; template:', tmpl)
with h5py.File('fs_cache/fs_sim_cache_bin2.h5') as f:
    print(list(f['auto/multipoles']))