"""
PVD model paper figures -- PLOT ONLY (apart from the nine 4-parameter skew-t fits to single histograms in Fig 10).
Run from nb/drafts/pvd_paper/, after build_pvd_cache.py. Reads ../auto_update/paper_figs_cache.h5 and pvd_cache.h5.

Figure numbering (change NUM below when figures are inserted):
   1  joint fit of <v_r|r> and xi_hh in mass bins
   2  sigma_v^2(r) and sigma_v^2(x)
   3  Delta(r) and Delta(x)
   4  A_rho(r_perp), A_Delta(r_perp);  4b: both in one panel
   5  nu(r)
   6  the 11 velocity-model parameters vs mass
   7  cosmology dependence: dispersion, Delta and nu parameters
   8  A_sigma emulator intercept and slopes vs z
   9  PVD, linear and log
  10  PVD, 3x3
  11  PVD vs z for one grid cosmology (separate script, pvd_cosmo_z.py)

Parameterization shown in Figs 4, 6, 7:  A_sigma = sigma0^2 / sigma_v,lin^2  and  A_Delta -> A_Delta sigma_Delta^alpha.
The model evaluations themselves still use compact.model's (sigma0, A_Delta) form.

If pvd_cache.h5 lacks the /spiffball sections, the affected files get a suffix and are NOT final:
  _r15bias    bias from the old r > 15 fit (Figs 1, 9, 10)
  _approxerr  A_Delta error bars rescaled from the old ones with the first phase's sigma_Delta^alpha (Figs 4, 4b)
"""

#%% setup
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import h5py as h5
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge, Rectangle
from scipy.optimize import curve_fit
from scipy.interpolate import InterpolatedUnivariateSpline

import compact.model as cm
from compact.config import Config
from compact.predictions import CompactStreamingModel
sys.path.insert(0, '../../fits/11par_v3')
from config_11par_v3 import Config as ConfigV3

matplotlib.rcParams.update({'text.usetex': True,
                            'font.family': 'serif',
                            'font.serif': ['Computer Modern Roman'],
                            'mathtext.fontset': 'cm',
                            'axes.labelsize': 20,
                            'axes.xmargin': 0,
                            'figure.dpi': 200,
                            'savefig.dpi': 300})

AUTO_CACHE = '../auto_update/paper_figs_cache.h5'
CACHE = 'pvd_cache.h5'
V3_PARAMS = '../../fits/11par_v3/cosmo_emulator_params_11par_v3.h5'
GRID_FITS = '../../calibration/runs/cosmo_grid_fit_results.h5'     # the fits the 11par_v3 emulator was built from
FIGURES_DIR = os.environ.get('PVD_FIG_DIR', '/spiffball/cosweeney/data/plots_pvd_paper')
os.makedirs(FIGURES_DIR, exist_ok=True)

NUM = dict(joint='01', sigmav='02', delta='03', amps='04', amps_both='04b', nu='05', mass='06', cosmo='07', asigma_z='08',
           pvd='09', pvd_grid='10')

PARS = np.asarray(Config._MEAN_PARAMS, dtype=float)      # 11-parameter model defaults (mean over all masses)
LOG_MASS_EDGES = np.array([[12, 12.01], [12.5, 12.6], [13, 13.1], [13.5, 13.6], [13.9, 14.3]])
M_CENS = (10**LOG_MASS_EDGES[:, 0] * 10**LOG_MASS_EDGES[:, 1])**0.5
K_LOW, K_HIGH = 1, 3                                      # the cosmology emulator's low-M and high-M bins
Z6 = 0.2

LABELS = [r'$A_\sigma$', r'$A_{\rho,0}$', r'$A_{\rho,p}$ [$h^{-1}$ Mpc]', r'$\sigma_\rho$ [$h^{-1}$ Mpc]',
          r'$A_{\Delta,0}$', r'$r_\Delta$ [$h^{-1}$ Mpc]', r'$\sigma_\Delta$ [$h^{-1}$ Mpc]',
          r'$\beta_\Delta$', r'$\alpha_\Delta$', r'$\nu_0$', r'$r_\nu$ [$h^{-1}$ Mpc]']

# grid -- same as the accumulator's R / r_los edges
r_perp_edges = np.linspace(5, 140, 135 + 1)
r_los_edges = np.linspace(5, 140, 135 + 1)
r_p = 0.5 * (r_perp_edges[1:] + r_perp_edges[:-1])
r_l = 0.5 * (r_los_edges[1:] + r_los_edges[:-1])
r_p_2d, r_l_2d = np.meshgrid(r_p, r_l, indexing='ij')
r3_2d = np.sqrt(r_p_2d**2 + r_l_2d**2)
x_grid = r3_2d - r_p_2d
RP_MAX_PLOT, R3_MAX_PLOT = 30.0, 70.0                     # Figs 2, 3 display restriction
plot_rows = np.where(r_p <= RP_MAX_PLOT)[0]
SIG_FLOOR = 0.1


def read_group(g):
    out = {k: (read_group(v) if isinstance(v, h5.Group) else v[()]) for k, v in g.items()}
    out['_attrs'] = dict(g.attrs)
    return out


with h5.File(AUTO_CACHE, 'r') as f:
    C = read_group(f['auto'])
P = {}
if os.path.exists(CACHE):
    with h5.File(CACHE, 'r') as f:
        P = read_group(f)
print('pvd_cache sections:', [k for k in P if k != '_attrs'])


def save(fig, key, name):
    path = os.path.join(FIGURES_DIR, f'fig{NUM[key]}_{name}.png')
    fig.savefig(path)
    print(f'saved {path}')


def new_delta_amplitude(par):
    """Copy of an (..., 11) parameter array with A_Delta (column 4) replaced by A_Delta sigma_Delta^alpha."""
    out = np.array(par, dtype=float)
    out[..., 4] = out[..., 4] * out[..., 6]**out[..., 8]
    return out


def jackknife_mean_err(arr):
    n = arr.shape[0]
    total = arr.sum(axis=0)
    mean_vals = total / n
    loo_means = (total - arr) / (n - 1)
    return mean_vals, np.sqrt((n - 1) / n * np.sum((loo_means - mean_vals)**2, axis=0))


def row_colors(rows):
    cmap = plt.cm.viridis(np.linspace(0, 1, len(rows)))
    norm = plt.Normalize(vmin=r_p[rows[0]], vmax=r_p[rows[-1]])
    return cmap, plt.cm.ScalarMappable(cmap='viridis', norm=norm)


#%% Fig 1 -- joint (b1, b2) fit with intrinsic scatter: v_r and xi_hh, model / data
if 'auto' in P and 'fig1' in P['auto']:
    F1, r_min, tag = P['auto']['fig1'], P['auto']['fig1']['_attrs']['r_min'], ''
else:
    F1, r_min, tag = C['fig1'], 15.0, '_r15bias'
    print('Fig 1: WARNING -- no r > 20 fit in pvd_cache.h5; plotting the old r > 15 fit')

fig, ax = plt.subplots(2, 2, figsize=(12.5, 8), sharex='col', gridspec_kw={'height_ratios': [2, 1]})
offset_step = 0.5


def plot_ratio_bands(ax_, r, baseline, err, color):
    ax_.axhline(baseline, c=color, lw=0.7, alpha=0.5, zorder=0)
    ax_.fill_between(r, baseline - 2*err, baseline + 2*err, color=color, alpha=0.12, lw=0, zorder=0)
    ax_.fill_between(r, baseline - err, baseline + err, color=color, alpha=0.22, lw=0, zorder=0)


for n, k in enumerate(sorted(int(s[4:]) for s in F1 if s.startswith('bin_'))):
    d = F1[f'bin_{k}']
    lo, hi = LOG_MASS_EDGES[k]
    ax[0, 0].plot(d['r_vr'], d['vr'], 'o', ms=3, c=f'C{n}', zorder=2, label=rf'$\log_{{10}}(M/h^{{-1}}M_\odot) \in [{lo:.2f}, {hi:.2f}]$')
    ax[0, 0].fill_between(d['r_vr'], d['vr'] - d['vr_err'], d['vr'] + d['vr_err'], color=f'C{n}', alpha=0.25, lw=0)
    ax[0, 0].plot(d['r_vr'], d['vr_model'], '-', c=f'C{n}')

    xi_r2 = d['r_xi']**2 * d['xihh']
    ax[0, 1].plot(d['r_xi'], xi_r2, 'o', ms=3, c=f'C{n}', zorder=2)
    ax[0, 1].fill_between(d['r_xi'], xi_r2 - d['r_xi']**2 * d['xi_err'], xi_r2 + d['r_xi']**2 * d['xi_err'],
                          color=f'C{n}', alpha=0.25, lw=0)
    ax[0, 1].plot(d['r_xi'], d['r_xi']**2 * d['xi_model'], '-', c=f'C{n}')

    baseline = 1 + n * offset_step
    vr_ratio = d['vr_model'] / d['vr']
    plot_ratio_bands(ax[1, 0], d['r_vr'], baseline, np.abs(vr_ratio) * d['vr_err'] / np.abs(d['vr']), f'C{n}')
    ax[1, 0].plot(d['r_vr'], vr_ratio + n*offset_step, 'o-', ms=3, c=f'C{n}', zorder=2)

    xi_ratio = d['xi_model'] / d['xihh']
    good = np.abs(d['xihh']) > d['xi_err']
    plot_ratio_bands(ax[1, 1], d['r_xi'][good], baseline, (np.abs(xi_ratio) * d['xi_err'] / np.abs(d['xihh']))[good], f'C{n}')
    ax[1, 1].plot(d['r_xi'][good], xi_ratio[good] + n*offset_step, 'o-', ms=3, c=f'C{n}', zorder=2)

for ax_ in ax.flat:
    ax_.axvline(r_min, color='gray', ls=':', lw=1)
for ax_ in ax[0]:
    ax_.axhline(0, c='k', ls='--', lw=1, zorder=0)
ax[0, 0].set_ylabel(r'$\langle v_r|r\rangle$ [km/s]', fontsize=28)
ax[0, 1].set_ylabel(r'$r^2\,\xi_{\rm hh}(r|M)$ [$(h^{-1}\,{\rm Mpc})^2$]', fontsize=28)
ax[1, 0].set_ylabel('model / data\n(+ offset)', fontsize=24)
ax[1, 0].set_xlabel(r'$r$ [$h^{-1}$ Mpc]', fontsize=24)
ax[1, 1].set_xlabel(r'$r$ [$h^{-1}$ Mpc]', fontsize=24)
ax[0, 0].legend(fontsize=15)
ax[1, 0].set_ylim(0.7, 3.15)                 # fixed, so scales below the fit range don't squash the panel
ax[1, 1].sharey(ax[1, 0])
ax[1, 1].tick_params(labelleft=False)
fig.tight_layout(w_pad=6)
save(fig, 'joint', 'joint_fit' + tag)


#%% Figs 2 & 3 -- sigma_v^2 and Delta, vs r and vs x = r - r_perp
d23 = C['fig23']
sp, dp = d23['sig_params'], d23['del_params']      # sigma0, A_rho0, A_rho_p, sigma_rho  /  A_delta0, r_delta, sigma_delta, beta, alpha
cmap, sm = row_colors(plot_rows)

for key, name, data, model, labels, logy, figsize in (
        ('sigmav', 'sigmav', d23['sig']**2,
         lambda x, R: cm.sigma_mod(x, sp[0], cm.A_rho_mod(R, sp[1], sp[2]), sp[3])**2,
         (r'$\sigma_v^2(r|r_\perp)$ [(km/s)$^2$]', r'$\sigma_v^2(x|r_\perp)$ [(km/s)$^2$]'), True, (11, 5)),
        ('delta', 'delta', d23['Delta'],
         lambda x, R: cm.delta_mod_alpha(x, cm.A_delta_mod(R, dp[0], dp[1]), *dp[2:]),
         (r'$\Delta(r|r_\perp)$ [km/s]', r'$\Delta(x)$ [km/s]'), False, (12, 5))):
    fig, ax = plt.subplots(1, 2, figsize=figsize, layout='constrained')
    for c, j in zip(cmap, plot_rows):
        m = np.isfinite(data[j]) & (r3_2d[j] <= R3_MAX_PLOT)
        if key == 'sigmav':
            m &= d23['sig'][j] > SIG_FLOOR
        ax[0].plot(r3_2d[j][m], data[j][m], 'o', ms=3, c=c)
        ax[1].plot(x_grid[j][m], data[j][m], 'o', ms=3, c=c)
    x_lo, x_hi = ax[1].get_xlim()
    xs = np.linspace(x_lo, x_hi, 500)
    for c, j in zip(cmap, plot_rows):
        ax[1].plot(xs, model(xs, r_p[j]), '-', c=c, lw=1.0, alpha=0.4, zorder=1)
    ax[1].set_xlim(x_lo, x_hi)
    ax[0].set_xlabel(r'$r$ [$h^{-1}$ Mpc]')
    ax[1].set_xlabel(r'$x = r - r_\perp$ [$h^{-1}$ Mpc]')
    for a_, lab in zip(ax, labels):
        a_.set_ylabel(lab)
        if logy:
            a_.set_yscale('log')
    fig.colorbar(sm, ax=ax, location='right', pad=0.02, label=r'$r_\perp$ [$h^{-1}$ Mpc]')
    save(fig, key, name)


#%% Fig 4 / 4b -- A_rho(r_perp) and A_Delta(r_perp)
skip = 2
amp = dp[2]**dp[4]                                  # old A_Delta -> A_Delta sigma_Delta^alpha (first phase's shape)
if 'A_delta' in P:
    A_d, A_d_err, tag = P['A_delta']['A'], P['A_delta']['err'], ''
else:
    A_d, A_d_err, tag = d23['A_delta_R'] * amp, d23['A_delta_R_err'] * amp, '_approxerr'
    print('Fig 4: WARNING -- no A_delta section in pvd_cache.h5; error bars are rescaled old ones')

rho_label = rf'$A_{{\rho,0}}e^{{-(r_\perp-R_{{\rm p}})/A_{{\rho,p}}}}$'
del_label = r'$A_{\Delta,0}\,e^{-r_\perp/r_\Delta}$'
series = {'rho': (d23['A_rho_R'], d23['A_rho_R_err'], cm.A_rho_mod(r_p, sp[1], sp[2]), rho_label),
          'delta': (A_d, A_d_err, cm.A_delta_mod(r_p, dp[0], dp[1]) * amp, del_label)}


def plot_amplitude(ax_, which, c_pts, c_line, pts_label, unit=1.0):
    A, err, model, label = series[which]
    A, err, model = A / unit, err / unit, model / unit
    valid = np.isfinite(A)
    ax_.errorbar(r_p[valid][::skip], A[valid][::skip], err[valid][::skip], fmt='o', c=c_pts, ms=4, label=pts_label)
    ax_.plot(r_p, model, c=c_line, label=label)


for which, ylabel, fname in (('rho', r'$A_\rho(r_\perp)$', 'A_rho'),
                             ('delta', r'$A_\Delta(r_\perp)$ [km/s]', 'A_delta' + tag)):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    plot_amplitude(ax, which, 'k', 'C1', r'per-$r_\perp$ fit')
    ax.set_xlabel(r'$r_\perp$ [$h^{-1}$ Mpc]')
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=15)
    ax.tick_params(labelsize=15)
    fig.tight_layout()
    save(fig, 'amps', fname)

fig, ax = plt.subplots(figsize=(7.5, 6))
plot_amplitude(ax, 'rho', 'C1', 'C1', r'$A_\rho$, per-$r_\perp$ fit')
plot_amplitude(ax, 'delta', 'C2', 'C2', r'$A_\Delta$, per-$r_\perp$ fit', unit=100.0)      # 100 km/s
ax.set_yscale('log')
ax.set_ylim(0.1, 30)
ax.set_xlabel(r'$r_\perp$ [$h^{-1}$ Mpc]')
ax.set_ylabel(r'$A_\rho(r_\perp)$, $A_\Delta(r_\perp)/[100\,{\rm km/s}]$')
ax.legend(fontsize=12, ncol=2, loc='upper right')
ax.tick_params(labelsize=15)
fig.tight_layout()
save(fig, 'amps_both', 'A_rho_A_delta' + tag)


#%% Fig 5 -- free nu(r) per cell and the two-parameter form
NU_BOUNDS = (2.1, 1000.0)                  # cells pinned at a bound are censored values, not measurements
nu = d23['nu_free']
shown = np.isfinite(nu) & (nu > 1.01 * NU_BOUNDS[0]) & (nu < 0.99 * NU_BOUNDS[1])
fig, ax = plt.subplots(figsize=(8.5, 5.5), layout='constrained')
sc = ax.scatter(r3_2d[shown], nu[shown], s=3, c=np.broadcast_to(r_p[:, None], nu.shape)[shown], cmap='viridis',
                vmin=r_p.min(), vmax=r_p.max(), alpha=0.6, rasterized=True)
rr = np.linspace(r3_2d[shown].min(), r3_2d[shown].max(), 300)
ax.plot(rr, cm.nu_of_r(rr, *d23['nu_hill']), c='C1', lw=3, zorder=6,
        label=r'$\nu(r) = 2+\frac{r^2}{r^2+r_\nu^2}(\nu_0-2)$')
ax.set_yscale('log')
ax.set_ylim(2.0, 300.0)
ax.set_xlabel(r'$r$ [$h^{-1}$ Mpc]')
ax.set_ylabel(r'$\nu(r|r_\perp)$')
ax.legend(fontsize=15, loc='lower right')
fig.colorbar(sc, ax=ax, label=r'$r_\perp$ [$h^{-1}$ Mpc]')
save(fig, 'nu', 'nu_r')


#%% Fig 6 -- the 11 parameters vs mass (25 phases; jackknife mean)
if 'theory' not in P:
    print('Fig 6: needs the theory section of pvd_cache.h5 (sigma_v,lin) -- skipping')
else:
    sig_lin = P['theory']['sigma_lin']              # all phases are c000, so one number
    ks = sorted(int(s[4:]) for s in C['fig5'] if s.startswith('bin_'))
    P6, S6 = {}, {}
    for k in ks:
        par = new_delta_amplitude(C['fig5'][f'bin_{k}']['params'])
        par[:, 0] = par[:, 0]**2 / sig_lin**2       # sigma0 -> A_sigma
        P6[k] = par
        S6[k] = [s.decode() for s in C['fig5'][f'bin_{k}']['sims']]
    xs = M_CENS[ks]

    fig, axs = plt.subplots(3, 4, figsize=(20, 13), layout='constrained')
    axs = axs.ravel()
    all_sims = sorted(set(s for k in ks for s in S6[k]))
    for i, label in enumerate(LABELS):
        a_ = axs[i]
        for sim in all_sims:
            ks_s = [k for k in ks if sim in S6[k]]
            a_.plot(M_CENS[ks_s], [P6[k][S6[k].index(sim), i] for k in ks_s], marker='o', alpha=0.3)
        mean_, jack_ = np.array([jackknife_mean_err(P6[k][:, i]) for k in ks]).T
        a_.errorbar(xs, mean_, yerr=jack_, marker='o', color='k', ls='none', capsize=3, zorder=5,
                    label='jackknife mean' if i == 0 else None)
        sd = np.array([P6[k][:, i].std() for k in ks])
        a_.plot(xs, mean_ + sd, 'k--', lw=2, label=r'$\pm$ standard dev over phases' if i == 0 else None)
        a_.plot(xs, mean_ - sd, 'k--', lw=2)
        a_.axhline(np.concatenate([P6[k][:, i] for k in ks]).mean(), c='k', ls=':', lw=3,
                   label='mean over all phases, bins' if i == 0 else None)
        a_.set_xscale('log')
        a_.set_xlim(xs.min() / 1.5, xs.max() * 1.5)
        a_.set_ylabel(label)
        if i >= 7:
            a_.set_xlabel(r'$M\ [h^{-1} M_\odot]$')
        else:
            a_.tick_params(labelbottom=False)
    h_, l_ = axs[0].get_legend_handles_labels()
    axs[11].axis('off')
    axs[11].legend(h_, l_, fontsize=20, loc='center')
    save(fig, 'mass', 'params_vs_mass')


#%% Fig 7 -- cosmology dependence at z = 0.2: grid-sim fits (points) vs 11par_v3 emulator (lines)
emu = CompactStreamingModel(Z6, ConfigV3)
sims6, cos6 = C['fig6']['sims'], C['fig6']['cosmo']           # sim numbers, (N, 4) cosmologies
# per-sim fits come from GRID_FITS, not auto/fig6/params: those are from the older _numod file, whose high-M values differ
with h5.File(GRID_FITS, 'r') as f:
    g_sim, g_z, g_bin, g_par = (f[k][()] for k in ('sim', 'z', 'bin', 'params'))
par6 = np.array([[g_par[(g_sim == s) & (g_bin == k) & np.isclose(g_z, Z6)][0] for k in (0, 1)] for s in sims6])   # (N, 2, 11)
fid6 = np.asarray(ConfigV3.fiducial_cosmo, dtype=float)
H_DUMMY = 0.6736                                              # h is not used by the emulator

with h5.File(V3_PARAMS, 'r') as f:
    per = {k: f['per_sim'][k][()] for k in ('sim', 'z', 'bin', 'A_sigma')}
data6 = new_delta_amplitude(par6)
for n, s in enumerate(sims6):
    for k in (0, 1):
        row = (per['sim'] == s) & (per['bin'] == k) & np.isclose(per['z'], Z6)
        data6[n, k, 0] = per['A_sigma'][row][0]


def emu_pars(theta, scheme):
    """Emulated parameters (row 0 = A_sigma) at theta = [omega_b, omega_cdm, ln(1e10 A_s), n_s], in the new A_Delta."""
    cosmo = (H_DUMMY, theta[0], theta[1], np.exp(theta[2]) / 1e10, theta[3])
    return new_delta_amplitude(emu._compact_params_at_node(Z6, cosmo, scheme))


COSMO_SHOW = [2, 1]                                           # ln(1e10 A_s), omega_cdm
COSMO_LABELS = [r'$\omega_{\rm b}$', r'$\omega_{\rm cdm}$', r'$\log(10^{10}A_s)$', r'$n_s$']
schemes, colors = ('low_M', 'high_M', 'avg_M'), ('C0', 'C3', 'C4')
LEG6 = [r'low-M ($12.5<\log_{10}M<12.6$)', r'high-M ($13.5<\log_{10}M<13.6$)', 'average']
pred_avg = np.array([emu_pars(t, 'avg_M') for t in cos6])
data_avg = np.nanmean(data6, axis=1)


def cosmo_figure(p_idx, name):
    n_p, n_c = len(p_idx), len(COSMO_SHOW)
    fig = plt.figure(figsize=(3.5 * n_p + 0.5, 4.8 * n_c))
    outer = fig.add_gridspec(n_c, 1, hspace=0.28)
    for r_, c_col in enumerate(COSMO_SHOW):
        gs = outer[r_].subgridspec(2, n_p, height_ratios=[3, 1], hspace=0.08, wspace=0.45)
        xs = np.linspace(cos6[:, c_col].min(), cos6[:, c_col].max(), 100)
        lines = {}
        for s in schemes:
            th = np.tile(fid6, (len(xs), 1))
            th[:, c_col] = xs
            lines[s] = np.array([emu_pars(t, s) for t in th])
        for c, p in enumerate(p_idx):
            ax = fig.add_subplot(gs[0, c])
            axr = fig.add_subplot(gs[1, c], sharex=ax)
            for k, col in enumerate(colors[:2]):
                ax.plot(cos6[:, c_col], data6[:, k, p], 'o', ms=4, c=col, alpha=0.6, mec='none')
            for s, col, lab in zip(schemes, colors, LEG6):
                ax.plot(xs, lines[s][:, p], c=col, lw=1.8, label=lab)
            ax.set_ylabel(LABELS[p])
            ax.tick_params(labelbottom=False)

            axr.axhspan(-0.1, 0.1, color='gray', alpha=0.2, lw=0)
            axr.axhspan(-0.05, 0.05, color='gray', alpha=0.3, lw=0)
            axr.axhline(0, c='k', ls='--', lw=1)
            axr.plot(cos6[:, c_col], pred_avg[:, p] / data_avg[:, p] - 1, 'o', ms=3, c='C4')
            axr.set_ylim(-0.15, 0.15)
            axr.set_xlabel(COSMO_LABELS[c_col])
            if c == 0:
                axr.set_ylabel('perc. diff.')
            if r_ == 0 and c == 0:
                ax.legend(fontsize=7, loc='upper left')
    save(fig, 'cosmo', name)


cosmo_figure([0, 1, 2, 3], 'cosmo_sigma')
cosmo_figure([4, 5, 6, 7, 8], 'cosmo_delta')
cosmo_figure([9, 10], 'cosmo_nu')


#%% Fig 8 -- A_sigma emulator intercept and slopes vs z
if 'Asigma_z' not in P:
    print('Fig 8: needs the Asigma_z section of pvd_cache.h5 -- skipping')
else:
    d = P['Asigma_z']
    z = d['z']
    Z_ANCHOR = 0.5
    ia = int(np.argmin(np.abs(z - Z_ANCHOR)))
    ylabels = [r'$A_\sigma(\theta_{\rm fid})$', r'$\partial A_\sigma/\partial\Delta\omega_{\rm b}$',
               r'$\partial A_\sigma/\partial\Delta\omega_{\rm cdm}$', r'$\partial A_\sigma/\partial\Delta\ln A_s$',
               r'$\partial A_\sigma/\partial\Delta n_s$', r'rms error in $A_\sigma$']
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), sharex=True, layout='constrained')
    for i, (a_, ylab) in enumerate(zip(axs.ravel(), ylabels)):
        raw = {k: d['rms'][k] if i == 5 else d['beta'][k][:, i] for k in ('low', 'high', 'avg')}
        used = {k: d['rms'][f'{k}_used'] if i == 5 else d['beta_used'][k][:, i] for k in ('high', 'avg')}
        for k, c, lab in (('low', 'C0', 'low-M'), ('high', 'C3', 'high-M'), ('avg', 'C4', 'average')):
            a_.plot(z, raw[k], 'o-', c=c, lw=2, label=lab)
        for k, c, lab in (('high', 'C3', 'high-M, extrapolated'), ('avg', 'C4', 'average, extrapolated')):
            a_.plot(z[ia:], np.r_[raw[k][ia], used[k][ia + 1:]], 'o--', c=c, lw=1.2, mfc='none', label=lab)
        a_.axvline(Z_ANCHOR, c='gray', ls=':', alpha=0.5)
        a_.set_ylabel(ylab)
        if i >= 3:
            a_.set_xlabel(r'$z$')
    axs[1, 2].set_ylim(0, 0.075)
    axs[1, 2].legend(fontsize=11, loc='lower right')
    for a_ in axs.ravel():
        a_.set_xlim(z.min() - 0.075, z.max() + 0.075)
    save(fig, 'asigma_z', 'Asigma_vs_z')


#%% Figs 9, 10 setup -- PVD of mass bin 2: histogram vs models
V_LIM, V_PLOT = 2500.0, 2000.0
Y_FLOOR = 1e-5
R_INSET, RING_W = 85.0, 5.0
REBIN = 5
RATIO_LIM = (0.5, 1.5)
COL_GAUSS, COL_MODEL, COL_LOW, COL_HIGH = 'C1', 'C4', 'C0', 'C3'

if 'theory' not in P:
    print('Figs 9, 10: need the theory section of pvd_cache.h5 -- skipping')
else:
    T = P['theory']
    tag = '' if T['bias_r_min'] == 20.0 else '_r15bias'
    vr = {k: InterpolatedUnivariateSpline(T['r_tab'], T[f'vr_{k}'], k=3, ext=3) for k in (1, 2, 3)}
    PARS_BIN = {k: C['fig5'][f'bin_{k}']['params'].mean(axis=0) for k in (K_LOW, K_HIGH)}    # mean over phases
    S = C['fig7']
    v_fine = S['v_centers']
    cent = v_fine.reshape(-1, REBIN).mean(axis=1)
    dv = (v_fine[1] - v_fine[0]) * REBIN
    edges = np.r_[cent - dv / 2, cent[-1] + dv / 2]
    vv = np.linspace(-V_LIM, V_LIM, 600)
    theta_arc = np.linspace(0, np.pi / 2, 100)
    binned = lambda pdf: pdf(v_fine).reshape(-1, REBIN).mean(axis=1)       # model averaged over each histogram bin

    def cell(rp_t, rl_t):
        """(j, i, rebinned counts, histogram density, skew-t pdf(v), Gaussian pdf(v)) of one (r_perp, r_los) cell."""
        j, i = int(np.argmin(np.abs(r_p - rp_t))), int(np.argmin(np.abs(r_l - rl_t)))
        counts = S['bin'][f'cell_{j}_{i}']['counts'].reshape(-1, REBIN).sum(axis=1)
        hist = counts / (counts.sum() * dv)
        model = lambda v: cm.Pv_compact(v, r_p[j], r_l[i], vr[2], PARS)
        gauss = lambda v: cm.Pv_gaussian(v, r_p[j], r_l[i], vr[2], PARS)
        return j, i, counts, hist, model, gauss

    def pvd_panel(ax_, axr, j, i, hist, curves, logy):
        """Histogram and curves on ax_; on axr (if given) D / M_i for each curve M_i, D being the histogram."""
        ax_.stairs(np.where(hist > 0, hist, 1e-30), edges, color='k', lw=1.2)
        for pdf, c, ls in curves:
            ax_.plot(vv, pdf(vv), c=c, ls=ls, lw=2 if ls == '-' else 1.5)
        ax_.axvline(0, c='gray', ls=':', lw=1)
        ax_.set_xlim(-V_PLOT, V_PLOT)
        if logy:
            ax_.set_yscale('log')
            ax_.set_ylim(hist.max() * Y_FLOOR, hist.max() * 2)
        else:
            ax_.set_ylim(0, 1.1 * max(hist.max(), max(pdf(vv).max() for pdf, _, _ in curves)))
        ax_.set_title(rf'$r_\perp\in[{r_perp_edges[j]:.2f}, {r_perp_edges[j+1]:.2f}]$, '
                      rf'$r_{{\rm los}}\in[{r_los_edges[i]:.2f}, {r_los_edges[i+1]:.2f}]$ $h^{{-1}}$Mpc', fontsize=12)
        if axr is None:
            return
        axr.axhline(1, c='gray', lw=0.8, zorder=0)                       # data = model
        data = np.where(hist > 0, hist, np.nan)                          # leave empty bins out
        for pdf, c, ls in curves:
            axr.plot(cent, data / binned(pdf), c=c, ls=ls, lw=1.5)
        axr.axvline(0, c='gray', ls=':', lw=1)
        axr.set_xlim(-V_PLOT, V_PLOT)
        axr.set_ylim(*RATIO_LIM)

    def inset(ax_, j, i):
        ins = ax_.inset_axes([0.78, 0.60, 0.20, 0.36])
        ins.set_box_aspect(1)
        ins.set_anchor('NE')
        ins.add_patch(Wedge((0, 0), R_INSET, 0, 90, fc='gray', ec='none', alpha=0.3))
        ins.add_patch(Wedge((0, 0), np.hypot(r_p[j], r_l[i]) + RING_W / 2, 0, 90, width=RING_W, fc='gray', ec='none', alpha=0.8))
        ins.set_xlim(0, 1.1 * R_INSET)
        ins.set_ylim(0, 1.1 * R_INSET)
        ins.spines[['top', 'right']].set_visible(False)
        ins.add_patch(Rectangle((r_perp_edges[j], 0), r_perp_edges[j + 1] - r_perp_edges[j], r_l[i], fc='k', alpha=0.4, lw=0))
        ins.add_patch(Rectangle((0, r_los_edges[i]), r_p[j], r_los_edges[i + 1] - r_los_edges[i], fc='k', alpha=0.4, lw=0))
        ins.vlines(r_p[j], 0, r_l[i], colors='k', lw=1)
        ins.hlines(r_l[i], 0, r_p[j], colors='k', lw=1)
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_xlabel(r'$r_\perp$', fontsize=15, labelpad=1)
        ins.set_ylabel(r'$r_{\rm los}$', fontsize=15, labelpad=1)

    HIST_H = Line2D([], [], c='k', lw=1.5, label='AbacusSummit (stacked phases)')
    MODEL_H = Line2D([], [], c=COL_MODEL, lw=2, label='Skew-t model')
    GAUSS_H = Line2D([], [], c=COL_GAUSS, lw=2, label='Gaussian')


#%% Fig 9 -- r_perp = r_los diagonal: linear, log, data / model
if 'theory' in P:
    sel = S['rp_sel']
    fig, axs = plt.subplots(3, len(sel), figsize=(5 * len(sel), 10), layout='constrained', sharex=True,
                            gridspec_kw={'height_ratios': [3, 3, 1.5]})
    for n, rr_ in enumerate(sel):
        j, i, counts, hist, model, gauss = cell(rr_, rr_)
        curves = [(gauss, COL_GAUSS, '-'), (model, COL_MODEL, '-')]
        for k, c in ((K_LOW, COL_LOW), (K_HIGH, COL_HIGH)):
            curves.append((lambda v, k=k, j=j, i=i: cm.Pv_compact(v, r_p[j], r_l[i], vr[k], PARS_BIN[k]), c, '--'))
        pvd_panel(axs[0, n], None, j, i, hist, curves, False)
        pvd_panel(axs[1, n], axs[2, n], j, i, hist, curves, True)
        inset(axs[0, n], j, i)
        axs[2, n].set_xlabel(r'$v_{\rm los}$ [km/s]')
    axs[2, 0].set_ylabel('data / model', fontsize=16)
    axs[1, 0].legend(handles=[HIST_H, MODEL_H, GAUSS_H,
                              Line2D([], [], c=COL_LOW, ls='--', lw=1.5, label=r'low-M ($12.5<\log_{10}M<12.6$)'),
                              Line2D([], [], c=COL_HIGH, ls='--', lw=1.5, label=r'high-M ($13.5<\log_{10}M<13.6$)')],
                     fontsize=8, loc='lower center')
    fig.supylabel(r'$P(v_{\rm los}\,|\,r_\perp, r_{\rm los})$', fontsize=35)
    save(fig, 'pvd', 'pvd_lin_log' + tag)


#%% Fig 10 -- 3x3 grid, linear, with a best-fit skew-t per panel and data / model
if 'theory' in P:
    nr, nc = len(S['rl_sel']), len(S['rp_sel'])
    fig, axs = plt.subplots(2 * nr, nc, figsize=(5 * nc, 5 * nr), layout='constrained', sharex=True,
                            gridspec_kw={'height_ratios': [3, 1] * nr})
    for a, rl_t in enumerate(S['rl_sel']):
        for b_, rp_t in enumerate(S['rp_sel']):
            j, i, counts, hist, model, gauss = cell(rp_t, rl_t)
            mu = np.average(cent, weights=counts)
            width = np.sqrt(np.average((cent - mu)**2, weights=counts))
            use = np.abs(cent - mu) <= 2500                      # same range as the per-cell calibration fits
            best_p, _ = curve_fit(cm.skewed_t_pdf, cent[use], hist[use], p0=[mu, width, -0.1, 6.0],
                                  bounds=([-np.inf, 1e-3, -50.0, 2.1], [np.inf, np.inf, 50.0, 1000.0]))
            print(f'Fig 10: r_perp={r_p[j]}, r_los={r_l[i]}: best-fit xi={best_p[0]:.1f}, omega={best_p[1]:.1f}, '
                  f'alpha={best_p[2]:.3f}, nu={best_p[3]:.1f}')
            best = lambda v, p=best_p: cm.skewed_t_pdf(v, *p)
            ax_, axr = axs[2 * a, b_], axs[2 * a + 1, b_]
            pvd_panel(ax_, axr, j, i, hist, [(gauss, COL_GAUSS, '-'), (model, COL_MODEL, '-'), (best, COL_MODEL, '--')], False)
            inset(ax_, j, i)
            if a == nr - 1:
                axr.set_xlabel(r'$v_{\rm los}$ [km/s]')
            if b_ == 0:
                axr.set_ylabel('data / model', fontsize=13)
    fig.legend(handles=[HIST_H, MODEL_H, GAUSS_H, Line2D([], [], c=COL_MODEL, ls='--', lw=1.5, label='Best-fit skew-t')],
               fontsize=14, loc='outside upper center', ncol=4)
    fig.supylabel(r'$P(v_{\rm los}\,|\,r_\perp, r_{\rm los})$', fontsize=35)
    save(fig, 'pvd_grid', 'pvd_grid' + tag)