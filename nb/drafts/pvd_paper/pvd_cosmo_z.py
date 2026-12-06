"""
Figure 11: PVD of the low-M bin of one AbacusSummit grid cosmology in one
(r_perp, r_los) cell at z = 0.2, 0.8, 1.7. Columns: redshift.
  11   one cosmology (SIM); rows: linear, log, data / model
  11b  two cosmologies (SIM above SIM2); for each: log, data / model
Run from nb/drafts/pvd_paper/ on spiffball.

    python pvd_cosmo_z.py              # plot from the saved cache; builds it from /spiffball the first time
    python pvd_cosmo_z.py --rebuild

Histograms : the cosmology-grid pair histograms (single phase, ph000).
Mean v_r   : MEASURED, from the same histogram file (as in the grid calibration) -- not LPT.
Skew-t     : 11par_v3 low-M cosmology emulator, A_sigma -> sigma_0 with sigma_v,lin. LCDM only: omega_b, omega_cdm,
             ln A_s, n_s (any w0, wa, alpha_s, N_ur of the chosen sim is NOT in the model).
"""

#%% setup
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import h5py as h5
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import InterpolatedUnivariateSpline

import compact.model as cm
from compact.linear import camb_results, sigma_v_lin
from compact.predictions import CompactStreamingModel
sys.path.insert(0, '../../fits/11par_v3')
from config_11par_v3 import Config as ConfigV3

SIM = 180                      # circled in the sampling figure (Om = 0.260, s8 = 0.894); w0 = -1.11, wa = -0.27
SIM2 = 144                     # comparison cosmology for Fig 11b (LCDM; Om = 0.280, s8 = 0.891)
K = 0                          # grid mass bin 0 = low-M
ZS = [0.2, 0.8, 1.7]
R_SEL = 20.5                   # r_perp = r_los cell centre [h^-1 Mpc], i.e. the [20, 21] cell
REBIN = 5                      # 20 km/s fine bins -> 100 km/s
V_PLOT, Y_FLOOR = 2000.0, 1e-5
RATIO_LIM = (0.5, 1.5)

# font sizes
FS_TITLE = 20                  # z = ... column titles
FS_LEGEND = 13
FS_XLABEL = 20                 # v_los
FS_RATIOLABEL = 16             # data / model
FS_SUPLABEL = 22               # P(v_los | ...)
FS_TICK = 10                   # tick labels

PAIRHIST_TMPL = ('/spiffball/cosweeney/simulations/AbacusSummit_base/halos/'
                 'cosmo_grid/c{sim}_ph000/{zdir}/data/pairhist_auto_mbin{k}.h5')
COSMO_CSV = '../../calibration/runs/auto_runs/cosmologies.csv'
CACHE = 'pvd_cosmo_z_c{sim}_mbin{k}_r{r:g}.h5'
FIGURES_DIR = os.environ.get('PVD_FIG_DIR', '/spiffball/cosweeney/data/plots_pvd_paper')

matplotlib.rcParams.update({'text.usetex': True,
                            'font.family': 'serif',
                            'font.serif': ['Computer Modern Roman'],
                            'mathtext.fontset': 'cm',
                            'xtick.labelsize': FS_TICK,
                            'ytick.labelsize': FS_TICK,
                            'axes.xmargin': 0,
                            'figure.dpi': 200,
                            'savefig.dpi': 300})

table = pd.read_csv(COSMO_CSV, skipinitialspace=True)
table.columns = [c.strip() for c in table.columns]
table = table.set_index(table['root'].str.strip())


def cosmo(sim):
    return tuple(float(table.loc[f'abacus_cosm{sim:03d}', c]) for c in ('h', 'omega_b', 'omega_cdm', 'A_s', 'n_s'))


def cosmo_label(sim):
    c = table.loc[f'abacus_cosm{sim:03d}']
    om = sum(float(c[k]) for k in ('omega_b', 'omega_cdm', 'omega_ncdm')) / float(c['h'])**2
    return (f'AbacusSummit c{sim}\n' + rf'($\Omega_{{\rm m}} = {om:.3f}$, $\sigma_8 = {float(c["sigma8_m"]):.3f}$)')


#%% cache: one cell's histogram, the measured v_r and sigma_v,lin per redshift (one file per simulation)
def build_cache(sim, cache):
    sys.path.insert(0, '../auto_update')
    import build_paper_cache as bpc
    results = camb_results(*cosmo(sim), ZS)
    with h5.File(cache + '.tmp', 'w') as out:
        for z in ZS:
            path = PAIRHIST_TMPL.format(sim=sim, zdir=('z%.3f' % z).replace('.', 'p'), k=K)
            h = bpc.PairHist.load(path)
            j = np.searchsorted(h.R_edges, R_SEL) - 1
            i = np.searchsorted(h.rlos_edges, R_SEL) - 1
            _, (r_vr, vr, _, good) = bpc.good_vr_interp(h)
            with h5.File(path, 'r') as f:
                attrs = dict(f.attrs)
            g = out.create_group(f'z{z:g}')
            g['counts'] = h.counts[0, j, i]
            g['v_centers'] = h.v_centers
            g['r_vr'], g['vr'] = r_vr[good], vr[good]
            g['sigma_lin'] = sigma_v_lin(results, z, cosmo(sim)[0])
            g.attrs.update(rp_edges=h.R_edges[j:j + 2], rl_edges=h.rlos_edges[i:i + 2],
                           M_lo=attrs['M_lo'], M_hi=attrs['M_hi'], n_halos=attrs['n_halos'])
            print(f'z = {z}: {path}')
    os.replace(cache + '.tmp', cache)


def load(sim):
    """Per redshift: rebinned histogram and the two models of one simulation (cache built if absent or --rebuild)."""
    cache = CACHE.format(sim=sim, k=K, r=R_SEL)
    if '--rebuild' in sys.argv or not os.path.exists(cache):
        build_cache(sim, cache)
    out = []
    with h5.File(cache, 'r') as f:
        for z in ZS:
            g = f[f'z{z:g}']
            counts = g['counts'][()].reshape(-1, REBIN).sum(axis=1)
            v_fine = g['v_centers'][()]
            cent = v_fine.reshape(-1, REBIN).mean(axis=1)
            dv = (v_fine[1] - v_fine[0]) * REBIN
            rp, rl = g.attrs['rp_edges'].mean(), g.attrs['rl_edges'].mean()
            vr = InterpolatedUnivariateSpline(g['r_vr'][()], g['vr'][()], k=3, ext=3)

            pars = CompactStreamingModel(z, ConfigV3)._compact_params_at_node(z, cosmo(sim), 'low_M')
            pars[0] = np.sqrt(pars[0]) * g['sigma_lin'][()]              # row 0 is A_sigma

            curves = [(lambda v, p=pars, rp=rp, rl=rl, vr=vr: cm.Pv_gaussian(v, rp, rl, vr, p), 'C1'),
                      (lambda v, p=pars, rp=rp, rl=rl, vr=vr: cm.Pv_compact(v, rp, rl, vr, p), 'C4')]
            out.append(dict(hist=counts / (counts.sum() * dv), cent=cent, v_fine=v_fine,
                            edges=np.r_[cent - dv / 2, cent[-1] + dv / 2], curves=curves))
            print(f'c{sim}, z = {z}: log10 M in [{np.log10(g.attrs["M_lo"]):.3f}, {np.log10(g.attrs["M_hi"]):.3f}], '
                  f'{g.attrs["n_halos"]:,} halos, {counts.sum():,} pairs in the cell, '
                  f'{np.sum(counts[np.abs(cent) <= V_PLOT] < 25)} of {np.sum(np.abs(cent) <= V_PLOT)} velocity bins have < 25 pairs')
    return out


def panel(a_, d, logy):
    """Histogram and models."""
    vv = np.linspace(-V_PLOT, V_PLOT, 600)
    a_.stairs(np.where(d['hist'] > 0, d['hist'], 1e-30), d['edges'], color='k', lw=1.2)
    for pdf, c in d['curves']:
        a_.plot(vv, pdf(vv), c=c, lw=2)
    a_.axvline(0, c='gray', ls=':', lw=1)
    a_.set_xlim(-V_PLOT, V_PLOT)
    if logy:
        a_.set_yscale('log')
        a_.set_ylim(d['hist'].max() * Y_FLOOR, d['hist'].max() * 2)
    else:
        a_.set_ylim(0, 1.1 * max(d['hist'].max(), max(pdf(vv).max() for pdf, _ in d['curves'])))


def ratio_panel(axr, d):
    """D / M_i for each model M_i (averaged over each histogram bin), as in Fig 9."""
    axr.axhline(1, c='gray', lw=0.8, zorder=0)                       # data = model
    data = np.where(d['hist'] > 0, d['hist'], np.nan)                # leave empty bins out
    for pdf, c in d['curves']:
        axr.plot(d['cent'], data / pdf(d['v_fine']).reshape(-1, REBIN).mean(axis=1), c=c, lw=1.5)
    axr.axvline(0, c='gray', ls=':', lw=1)
    axr.set_xlim(-V_PLOT, V_PLOT)
    axr.set_ylim(*RATIO_LIM)


def legend(a_, sim):
    a_.legend(handles=[Line2D([], [], c='k', lw=1.5, label=cosmo_label(sim)),
                       Line2D([], [], c='C4', lw=2, label='Skew-t model'),
                       Line2D([], [], c='C1', lw=2, label='Gaussian')], fontsize=FS_LEGEND, loc='lower center')


def finish(fig, axs, name):
    for n, z in enumerate(ZS):
        axs[0, n].set_title(rf'$z = {z:g}$', fontsize=FS_TITLE)
        axs[-1, n].set_xlabel(r'$v_{\rm los}$ [km/s]', fontsize=FS_XLABEL)
    fig.supylabel(rf'$P(v_{{\rm los}}\,|\,r_\perp = r_{{\rm los}} = {R_SEL:g}\,h^{{-1}}{{\rm Mpc}})$', fontsize=FS_SUPLABEL)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path)
    print(f'saved {path}')


data1 = load(SIM)


#%% Fig 11 -- one cosmology: linear, log, data / model
fig, axs = plt.subplots(3, len(ZS), figsize=(5 * len(ZS), 10), layout='constrained', sharex=True,
                        gridspec_kw={'height_ratios': [3, 3, 1.5]})
for n, d in enumerate(data1):
    panel(axs[0, n], d, False)
    panel(axs[1, n], d, True)
    ratio_panel(axs[2, n], d)
axs[2, 0].set_ylabel('data / model', fontsize=FS_RATIOLABEL)
legend(axs[1, 0], SIM)
finish(fig, axs, f'fig11_pvd_cosmo_z_c{SIM}.png')


#%% Fig 11b -- two cosmologies, log only, each with data / model
data2 = load(SIM2)
fig, axs = plt.subplots(4, len(ZS), figsize=(5 * len(ZS), 11), layout='constrained', sharex=True,
                        gridspec_kw={'height_ratios': [3, 1.5, 3, 1.5]})
for row, (sim, data) in enumerate(((SIM, data1), (SIM2, data2))):
    for n, d in enumerate(data):
        panel(axs[2 * row, n], d, True)
        ratio_panel(axs[2 * row + 1, n], d)
    axs[2 * row + 1, 0].set_ylabel('data / model', fontsize=FS_RATIOLABEL)
    legend(axs[2 * row, 0], sim)
finish(fig, axs, f'fig11b_pvd_cosmo_z_c{SIM}_c{SIM2}.png')
# %%
