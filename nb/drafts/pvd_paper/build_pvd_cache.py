"""
Builds pvd_cache.h5: only what make_pvd_figs.py needs on top of ../auto_update/paper_figs_cache.h5 (which is only read).
Run from nb/drafts/pvd_paper/.

    python build_pvd_cache.py                      # all sections, in order
    python build_pvd_cache.py theory Asigma_z      # just these (these two need only repo files, not /spiffball)

Sections:
  fig1      (/spiffball) the auto_update fig1 fit repeated with R_MIN_FIT = 20 instead of 15
  A_delta   (/spiffball) per-phase A_Delta(r_perp) sigma_Delta^alpha for all phases, for the Fig 4 error bars. Repeats the
            per-phase analysis of auto_update's fig23 section, which did not save each phase's sigma_Delta and alpha
  theory    sigma_v,lin at c000, z = 0.2, and the LPT <v_r|r> of mass bins 1 (low-M), 2, 3 (high-M) from the fig1 (b1, b2)
  Asigma_z  A_sigma ridge coefficients and rms errors vs z (Fig 8), from the 11par_v3 calibration outputs
"""
import os
import sys

import numpy as np
import h5py as h5
import pandas as pd

sys.path.insert(0, '../auto_update')
import build_paper_cache as bpc                      # measurement / fit functions, unchanged
from compact.linear import camb_results, sigma_v_lin

CACHE = 'pvd_cache.h5'
AUTO_CACHE = '../auto_update/paper_figs_cache.h5'
V3_PARAMS = '../../fits/11par_v3/cosmo_emulator_params_11par_v3.h5'
GRID_FITS = '../../calibration/runs/cosmo_grid_fit_results.h5'
COSMO_CSV = '../../calibration/runs/auto_runs/cosmologies.csv'

R_MIN_FIT = 20.0
Z = 0.2


def build_fig1(f):
    bpc.R_MIN_FIT = R_MIN_FIT                        # read by bpc.fit_bias_intrinsic
    bpc.build_fig1(f)                                # writes f['auto/fig1/bin_k']
    f['auto/fig1'].attrs['r_min'] = R_MIN_FIT


def build_A_delta(f):
    sims = bpc.phases_for(bpc.K_SINGLE)
    A = np.full((len(sims), len(bpc.r_p)), np.nan)
    for n, s in enumerate(sims):
        res = bpc.analyse_phase(s, bpc.K_SINGLE)
        if res['dp'] is not None:
            A[n] = res['A_delta'] * res['dp'][2]**res['dp'][4]
        print(f'A_delta: phase {n + 1}/{len(sims)} ({s}) done')
    with h5.File(AUTO_CACHE, 'r') as a:              # the first phase must reproduce the auto_update cache
        dp = a['auto/fig23/del_params'][()]
        ref = a['auto/fig23/A_delta_R'][()] * dp[2]**dp[4]
    print(f'A_delta: max fractional difference from the auto_update cache (phase 0): {np.nanmax(np.abs(A[0] / ref - 1)):.2e}')
    err = np.where(np.sum(np.isfinite(A), axis=0) >= 3, np.nanstd(A, axis=0, ddof=1), np.nan)
    bpc.put(f, 'A_delta', dict(A=A[0], err=err, A_phases=A))


def build_theory(f):
    if 'auto/fig1' in f:
        src, r_min = f, f['auto/fig1'].attrs['r_min']
    else:
        print(f'theory: WARNING -- no fig1 section in {CACHE}; using the r_min = {bpc.R_MIN_FIT:g} bias of the auto_update cache')
        src, r_min = h5.File(AUTO_CACHE, 'r'), bpc.R_MIN_FIT
    r_tab = np.linspace(1.0, 200.0, 400)             # as in the auto_update fig7 section
    out = dict(r_tab=r_tab, bias_r_min=r_min)
    for k in (1, 2, 3):
        b1, b2 = src[f'auto/fig1/bin_{k}/b1'][()], src[f'auto/fig1/bin_{k}/b2'][()]
        out[f'vr_{k}'] = bpc.model_vr(r_tab, b1, b2)
        print(f'theory: bin {k}: b1 = {b1:.4f}, b2 = {b2:.4f} (fit r > {r_min:g})')
    h, ombh2, omch2, As, ns = bpc.FID_COSMO
    out['sigma_lin'] = sigma_v_lin(camb_results(h, ombh2, omch2, As, ns, [Z]), Z, h)
    print(f"theory: sigma_v,lin(c000, z={Z}) = {out['sigma_lin']:.3f} km/s")
    bpc.put(f, 'theory', out)


# ------------------------------------------------------------------ ridge, copied from fits/11par_v3/calibrate_A_sigma_11par_v3.py
FIDUCIAL_LCDM = np.array([0.02237, 0.1200, np.log(1e10 * 2.0830e-9), 0.9649])
ALPHA_GRID = np.logspace(-3, 3, 13)
MIN_SIMS_FOR_FIT = 4


def ridge_fit_beta(delta, y, alpha):
    n_sim, n_col = delta.shape
    scale = np.std(delta, axis=0)
    scale[scale == 0] = 1.0
    X = np.column_stack([np.ones(n_sim), delta / scale])
    Gamma = np.diag([0.0] + [alpha] * n_col)
    beta_s = np.linalg.solve(X.T @ X + Gamma, X.T @ y)
    return np.concatenate([[beta_s[0]], beta_s[1:] / scale])


def ridge_cv_alpha(delta, y):
    n_sim = len(y)
    if n_sim < 2 * MIN_SIMS_FOR_FIT:
        return ALPHA_GRID[len(ALPHA_GRID) // 2]
    best_alpha, best_err = ALPHA_GRID[0], np.inf
    for alpha in ALPHA_GRID:
        se = 0.0
        for m in range(n_sim):
            mask = np.ones(n_sim, dtype=bool)
            mask[m] = False
            beta = ridge_fit_beta(delta[mask], y[mask], alpha)
            se += (beta[0] + delta[m] @ beta[1:] - y[m])**2
        if se < best_err:
            best_err, best_alpha = se, alpha
    return best_alpha


def robust_outlier_mask(y, mad_k=6.0):
    med = np.median(y)
    mad = np.median(np.abs(y - med))
    return np.ones_like(y, dtype=bool) if mad == 0 else np.abs(y - med) <= mad_k * 1.4826 * mad


def ridge_emulator(theta, y):
    keep = robust_outlier_mask(y)
    if keep.sum() < MIN_SIMS_FOR_FIT:
        keep = np.ones_like(keep)
    delta = (FIDUCIAL_LCDM[None, :] - theta)[keep]
    return ridge_fit_beta(delta, y[keep], ridge_cv_alpha(delta, y[keep]))


def build_Asigma_z(f):
    """Per z: ridge coefficients of each bin's OWN fits (raw) and the ones the emulator uses (high-M extrapolated above z = 0.5),
    with the rms of (prediction / fit - 1) over the grid sims. 'avg' is compared with the mean of the two bins' fits per sim."""
    with h5.File(V3_PARAMS, 'r') as v:
        per = {k: v['per_sim'][k][()] for k in v['per_sim']}
        zs = v['redshifts'][()]
        used = {name: np.array([v[f'{grp}/param0_z{i}/beta'][()] for i in range(len(zs))])
                for name, grp in (('high', 'bin1'), ('avg', 'average'))}
    with h5.File(GRID_FITS, 'r') as g:
        assert np.array_equal(g['sim'][()], per['sim']) and np.array_equal(g['z'][()], per['z'])
        cos = g['cosmo'][()]
        names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs['cosmo_names']]
    table = pd.read_csv(COSMO_CSV, skipinitialspace=True)
    table.columns = [c.strip() for c in table.columns]
    A_s = table.set_index(table['root'].str.strip())['A_s']
    col = lambda n: cos[:, names.index(n)]
    theta = np.column_stack([col('omega_b'), col('omega_cdm'),
                             np.log(1e10 * A_s.loc[[f'abacus_cosm{n:03d}' for n in per['sim']]].values.astype(float)), col('n_s')])
    predict = lambda beta, th: beta[0] + (FIDUCIAL_LCDM - th) @ beta[1:]
    rms = lambda pred, true: np.sqrt(np.mean((pred / true - 1)**2))

    beta = {k: [] for k in ('low', 'high', 'avg')}
    err = {k: [] for k in ('low', 'high', 'avg', 'high_used', 'avg_used')}
    for i, z in enumerate(zs):
        rows = {}                                    # bin -> {sim: row index}, outliers removed
        for k, name in enumerate(('low', 'high')):
            s = np.where((per['z'] == z) & (per['bin'] == k) & np.isfinite(per['A_sigma']))[0]
            beta[name].append(ridge_emulator(theta[s], per['A_sigma'][s]))
            s = s[robust_outlier_mask(per['A_sigma'][s])]
            rows[k] = {int(per['sim'][n]): n for n in s}
        beta['avg'].append(0.5 * (beta['low'][i] + beta['high'][i]))
        i0 = np.array(list(rows[0].values()))
        i1 = np.array(list(rows[1].values()))
        err['low'].append(rms(predict(beta['low'][i], theta[i0]), per['A_sigma'][i0]))
        err['high'].append(rms(predict(beta['high'][i], theta[i1]), per['A_sigma'][i1]))
        err['high_used'].append(rms(predict(used['high'][i], theta[i1]), per['A_sigma'][i1]))
        common = sorted(set(rows[0]) & set(rows[1]))
        j0 = np.array([rows[0][n] for n in common])
        j1 = np.array([rows[1][n] for n in common])
        mean_fit = 0.5 * (per['A_sigma'][j0] + per['A_sigma'][j1])
        err['avg'].append(rms(predict(beta['avg'][i], theta[j0]), mean_fit))
        err['avg_used'].append(rms(predict(used['avg'][i], theta[j0]), mean_fit))
    bpc.put(f, 'Asigma_z', dict(z=zs, beta={k: np.array(v) for k, v in beta.items()},
                                beta_used=used, rms={k: np.array(v) for k, v in err.items()}))
    print(f'Asigma_z: {len(zs)} redshifts')


SECTIONS = dict(fig1=build_fig1, A_delta=build_A_delta, theory=build_theory, Asigma_z=build_Asigma_z)

if __name__ == '__main__':
    todo = sys.argv[1:] or list(SECTIONS)
    with h5.File(CACHE, 'a') as f:
        for s in todo:
            print(f'=== {s}')
            SECTIONS[s](f)
            f.flush()