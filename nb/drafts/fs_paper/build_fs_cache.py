"""
Builds fs_cache/fs_sim_cache_bin<K>.h5 for figs_sim.py (plots 1 and 3): the halos of ONE phase (fullrange_config.PHASES[0] = c000_ph000) with log10(M / h^-1 Msun) in the range of fullrange_config.py ([12, 14]) taken as ONE
sample (bin 5). RUN ON THE CLUSTER in the compact environment, AFTER measure_fullrange_vr.py (compact) and measure_fullrange_xi_s.py (pycorr) have finished. Not run by me (no access to /spiffball).

    python build_fs_cache.py                      # the default sections, in order (fig1 multipoles predict_multipoles fit_multipoles fig7)
    python build_fs_cache.py fig1                 # just one (each section overwrites only its own group)

PHASE MODE (fullrange_config.K_FULL in 0-4, an original narrow bin, default 2 = logM [13, 13.1]): nothing is measured. The 25 per-phase files and the paper cache are used instead: errors are the error on the
phase mean (covariance / (n (n - 1)), rank n - 2 for xi_hh and the multipoles; diagonal v_r variance / n), fig1 re-fits both models with the conventions below, multipoles are copied from paper_figs_cache.h5,
fig7 stacks the 25 phases. The next paragraph describes the single-box (bins 5+) case.

With one box there is no phase scatter, so every error is a within-box delete-one-region jackknife over the 4 x 4 x 4 = 64 sub-boxes, the covariance of the one-box estimate, (n - 1) / n * sum_k (x_k - mean)(x_k - mean)^T:
  * <v_r|r>: the vr_jk_cov that gather_auto_halo_stats.py wrote into pairhist_auto_mbin<K>.h5 (2 h^-1 Mpc bins, full matrix);
  * xi_hh(r) and the multipoles: the leave-one-region-out realizations of xi_s_direct_jk_mbin<K>.npz (pycorr), rebinned / projected per realization before the jackknife.
Reuses the functions and conventions of nb/drafts/auto_update/build_paper_cache.py (left untouched, imported as bpc): the (b1, b2, eps_xi, eps_v) fit with intrinsic scatter on r > R_MIN_FIT, with both
covariances truncated to rank n_jk - 2 (the leading eigenmodes of a jackknife covariance, as for the earlier jackknife xi_hh files), restricted to R_MIN_FIT < r <= R_MAX_FIT (20 < r <= 130; the
cache keeps only those bins). Sections:

  fig1            xi_hh(r) and <v_r|r> with the standard (b1, b2) fit  -> auto/fig1/bin_<K>, and the b1-only fit (b2 = B2_OF_B1(b1), same data and covariances) -> auto/fig1_b1only/bin_5;
                  the same two fits with both covariances divided by 25 (sigma^2 / 25) -> auto/fig1_s25/bin_<K>, auto/fig1_b1only_s25/bin_<K>. Only the unscaled standard fit feeds fig7 and the multipole fit.
                  xi_hh is the direct real-space measurement rebinned to the 2 h^-1 Mpc bins of the earlier jackknife files (r = 3 ... 141)
  multipoles      xi_ell(s), ell = 0, 2, 4 of the box and their jackknife errors                -> auto/multipoles
  predict_multipoles  skew-t xi_0, xi_2, xi_4 WITHOUT a fit to them: (b1, b2) of the fig1 b1 + b2 fit and the compact model's 11 velocity parameters from the calibrated emulator at the c000 cosmology
                  (CompactStreamingModel, 'avg_M', z = 0.2), plus its chi2 against the box -> auto/multipoles_pred (needs fig1 and multipoles)
  fit_multipoles  (alpha <= ALPHA_MAX, fit grid FIT_GRID, curves on OUT_GRID with a convergence report) simultaneous Gaussian fit of xi_0, xi_2, xi_4 on s >= FIT_S_MIN with the FULL jackknife covariance (leading n_jk - 2 modes): the 11 compact-model parameters, (b1, b2) fixed at the fig1 fit
                  unless FIT_BIAS, starting from the predict_multipoles point -> auto/multipoles_fit (needs fig1 and multipoles)
  fig7            the velocity histograms of plot 2 at r_perp = r_los = 15, 30, 60 from the same pairhist_auto_mbin<K>.h5 (build_paper_cache.build_fig7, which stacks the phases that exist: here one),
                  with the (b1, b2) of the standard fig1 fit for the model                -> auto/fig7 (needs fig1)
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
AUTO_DIR = '/home/cosweeney/code/compact_streaming/nb/drafts/auto_update'
sys.path.insert(0, AUTO_DIR)
sys.path.insert(0, str(HERE))

import numpy as np
import h5py as h5
from scipy.optimize import differential_evolution, least_squares
from scipy.stats import chi2 as chi2_dist

import build_paper_cache as bpc
from compact.config import Config
from compact.predictions import CompactStreamingModel
from compact.velocities.pairhist import PairHist
import fullrange_config as cfg

K, SIM = cfg.K_FULL, cfg.PHASES[0]                       # bin index of the sample and (single-box samples) the phase measured
PHASE_MODE = cfg.PHASE_MODE                              # original narrow bin: the 25 per-phase files and the paper cache are used, errors = error on the phase mean
PAPER_CACHE = Path(AUTO_DIR) / 'paper_figs_cache.h5'     # the existing cache of the narrow bins (its multipoles are copied, not recomputed)
ERR_KIND = 'phases' if PHASE_MODE else 'jackknife'
bpc.K_XIS = bpc.K_FIG7 = K                               # build_paper_cache's own helpers read these globals
CACHE_FILE = HERE / 'fs_cache' / cfg.cache_name()                  # one cache per bin (fs_sim_cache_bin<K>.h5), so samples never overwrite each other
XI_JK_PATH = bpc.XIS_DIRECT_TMPL.format(sim=SIM, k=K).replace('xi_s_direct_mbin', 'xi_s_direct_jk_mbin')       # written by measure_fullrange_xi_s.py
VR_PATH = bpc.VR_AUTO_TMPL.format(sim=SIM, k=K)                                                              # written by measure_fullrange_vr.py (PairHist + vr_jk_cov)
N_JK_VR = 64                                             # sub-boxes of the v_r jackknife (gather_auto_halo_stats: 4 x 4 x 4)
B2_OF_B1 = lambda b1: 0.0                                # b2 of the b1-only fit; keep equal to B2_OF_B1 in nb/fits/11par_v3/fits_apfix_11par_v3.py
FIT_S_MIN = bpc.FIT_S_MIN                                # multipole-fit window starts here [h^-1 Mpc] (build_paper_cache's 20); the end and the thinning are bpc.FIT_S_MAX / FIT_STRIDE
R_MIN_FIT, R_MAX_FIT = 20.0, 130.0                       # xi_hh and <v_r|r> are fit, and kept in the cache, only for R_MIN_FIT < r <= R_MAX_FIT [h^-1 Mpc]
bpc.R_MIN_FIT = R_MIN_FIT                                # build_paper_cache.fit_bias_intrinsic masks r > its module global R_MIN_FIT (15 there); the same limit applies to every fit here
Z_SIM, MASS_BIN = 0.2, ('avg_M' if (PHASE_MODE or cfg.LOGM_FULL[0] < 13) else 'high_M')                           # snapshot redshift and emulator mass scheme for predict_multipoles: 'avg_M' for the central narrow bin (it lies between the low_M and high_M calibration bins) and for the broad logM >= 12 mixture, 'high_M' for samples starting at logM 13
COSMO_C000 = [0.6736, 0.02237, 0.12, 2.0830e-9, 0.9649]  # h, omega_b, omega_cdm, A_s, n_s of AbacusSummit c000 (the order CompactStreamingModel._compact_params expects)
FIT_BIAS = False                                         # fit_multipoles: False = b1, b2 fixed at the fig1 fit and only the 11 compact-model parameters are fit; True = b1, b2 free too (13 parameters)
FIT_MAX_NFEV = 100                                       # fit_multipoles: maximum number of least-squares iterations
ALPHA_MAX = 0.6                                          # fit_multipoles: upper bound of the skewness-offset index alpha (emulator ~0.29; left free it ran to ~1.05, where the skew-t saturates over ~3% of the (r_p, r_los) domain)
FIT_GRID = (80, 300)                                     # (mu midpoints, y points per half-line) of the model while fitting (build_paper_cache: (40, 150))
OUT_GRID, CHECK_GRID = (480, 1200), (240, 600)           # the final curves are evaluated on OUT_GRID and compared with CHECK_GRID; for the fitted parameters (120, 300) was NOT converged (wiggles in xi_4)
QUAD_TOL = 0.05                                          # warn if OUT_GRID and CHECK_GRID differ by more than this fraction of a multipole's amplitude
PRED_FIT_SUFFIX = ''                                     # which fig1 fit gives (b1, b2) for predict_multipoles: '' = the standard b1 + b2 fit, '_s25' = the sigma^2 / 25 one
COV_SCALES = {'': 1.0} if PHASE_MODE else {'': 1.0, '_s25': 1.0 / 25}                 # fig1 variants (group suffix -> factor on BOTH covariances): the jackknife covariances as they are, and sigma^2 / 25, the error of a 25-phase mean
R_OUT = np.arange(3.0, 142.0, 2.0)                       # centres of the 2 h^-1 Mpc xi_hh bins of the earlier jackknife files (edges 2-142)


def jk_cov(samples):
    """Delete-one-region jackknife covariance of the estimate from its n leave-one-out realizations (n, ...) -> (n_bins, n_bins)."""
    n = len(samples)
    delta = samples.reshape(n, -1) - samples.reshape(n, -1).mean(axis=0)
    return (n - 1) / n * delta.T @ delta


# ------------------------------------------------------------------ fig1
def rebin_xi(r_cens, xi):
    """xi on 1 h^-1 Mpc bins (centres at integers 1, 2, ...) -> the 2 h^-1 Mpc bins [c - 1, c + 1) of R_OUT: the bin at c plus half of each neighbour; works on the last axis."""
    assert np.allclose(np.diff(r_cens), 1.0) and np.isclose(r_cens[0], 1.0), 'expected xi_r bins centred on 1, 2, 3, ...'
    i = np.rint(R_OUT - r_cens[0]).astype(int)
    return 0.25 * xi[..., i - 1] + 0.5 * xi[..., i] + 0.25 * xi[..., i + 1]


def fit_data():
    """The box's xi_hh and <v_r|r> with their jackknife covariances for r <= R_MAX_FIT: dict(r_xi, xi, cov_xi, rank_xi, r_vr, vr, cov_vr, good, rank_vr, n_jk_xi, n_jk_vr)."""
    d = np.load(XI_JK_PATH)
    keep_x = R_OUT <= R_MAX_FIT
    xi, xi_jk = rebin_xi(d['r_cens'], d['xi_r'])[..., keep_x], rebin_xi(d['r_cens'], d['xi_r_jk'])[..., keep_x]
    r_vr, mu, _, npairs = bpc.vr_profile(PairHist.load(VR_PATH), 0, bpc.VR_R_EDGES)
    with h5.File(VR_PATH, 'r') as f:
        cov_vr = np.nan_to_num(f['vr_jk_cov'][()])
    assert cov_vr.shape == (len(r_vr), len(r_vr)), f'vr_jk_cov {cov_vr.shape} does not match the {len(r_vr)} v_r bins'
    keep_v = np.isfinite(r_vr) & (r_vr <= R_MAX_FIT)                    # the covariance of the kept bins is the matching sub-block of the jackknife covariance
    r_vr, mu, npairs, cov_vr = r_vr[keep_v], mu[keep_v], npairs[keep_v], cov_vr[np.ix_(keep_v, keep_v)]
    var = np.diag(cov_vr)
    good = np.isfinite(mu) & (npairs > 1000) & (var > 0)
    cov_vr = np.where(good[:, None] & good[None, :], cov_vr, 0.0)
    bad = np.where(~good)[0]
    cov_vr[bad, bad] = 1e30                                              # bins without a usable estimate: no weight
    return dict(r_xi=R_OUT[keep_x], xi=xi, cov_xi=jk_cov(xi_jk), rank_xi=min(len(xi_jk) - 2, len(xi)), r_vr=r_vr, vr=np.where(good, mu, 0.0), cov_vr=cov_vr, good=good,
                rank_vr=min(N_JK_VR - 2, len(r_vr)), n_jk_xi=len(xi_jk), n_jk_vr=N_JK_VR)


def _jk_err_of_mean(covs, n, size):
    """Error on the mean of n independent boxes from their within-box jackknife covariances: sqrt(diag(mean of the covariances) / n). None if a phase lacks its covariance or a shape does not match."""
    if len(covs) != n or any(c.shape != (size, size) for c in covs):
        return None
    return np.sqrt(np.clip(np.diag(np.mean(covs, axis=0)) / n, 0.0, None))


def fit_data_phases():
    """The narrow bin's xi_hh and <v_r|r> from the per-phase files (as build_paper_cache.build_fig1), errors = error on the phase mean: cov_xi = sample covariance / (n (n - 1)) with rank n - 2, <v_r|r> variance
    (diagonal) = phase variance / n with every point kept. Same dict as fit_data, restricted to r <= R_MAX_FIT."""
    xi_l, vr_l, r_x, r_v = [], [], None, None
    cxi_jk, cvr_jk = [], []                                              # per-phase within-box jackknife covariances (64 sub-boxes) of xi_hh and <v_r|r>
    for sim in bpc.ALL_PLANNED_PHASES:
        if os.path.exists(bpc.XI_JK_TMPL.format(sim=sim)):
            d = np.load(bpc.XI_JK_TMPL.format(sim=sim))
            xi_l.append(d['xi_per_bin'][K])
            if 'cov_jk_per_bin' in d.files:
                cxi_jk.append(d['cov_jk_per_bin'][K])
            r_x = d['r_cens']
        if os.path.exists(bpc.VR_AUTO_TMPL.format(sim=sim, k=K)):
            r_eff, mu, _, npairs = bpc.vr_profile(PairHist.load(bpc.VR_AUTO_TMPL.format(sim=sim, k=K)), 0, bpc.VR_R_EDGES)
            vr_l.append(np.where(np.isfinite(mu) & (npairs > 1000), mu, np.nan))
            with h5.File(bpc.VR_AUTO_TMPL.format(sim=sim, k=K), 'r') as hf:
                if 'vr_jk_cov' in hf:
                    cvr_jk.append(np.nan_to_num(hf['vr_jk_cov'][()]))
            r_v = r_eff if r_v is None else r_v
    n_xi, n_vr = len(xi_l), len(vr_l)
    if n_xi < 2 or n_vr < 2:
        raise RuntimeError(f'bin {K}: {n_xi} xi_hh phase files, {n_vr} pair-histogram files -- need at least 2 of each')
    xi_arr, vr_arr = np.array(xi_l), np.array(vr_l)
    xi_mean = xi_arr.mean(axis=0)
    dxi = xi_arr - xi_mean
    cov_xi = (dxi.T @ dxi) / (n_xi * (n_xi - 1))
    vr_mean, vr_var = np.nanmean(vr_arr, axis=0), np.nanvar(vr_arr, axis=0, ddof=1) / n_vr
    good = np.isfinite(vr_mean) & (vr_var > 0)
    keep_x, keep_v = r_x <= R_MAX_FIT, np.isfinite(r_v) & (r_v <= R_MAX_FIT)
    cov_vr = np.diag(np.where(good, vr_var, 1e30))
    xi_jk = _jk_err_of_mean(cxi_jk, n_xi, len(r_x))
    vr_jk = _jk_err_of_mean(cvr_jk, n_vr, len(r_v))
    vr_jk = None if vr_jk is None else np.where(good & (vr_jk > 0), vr_jk, np.nan)
    print(f"bin {K}: {n_xi} xi_hh phases, {n_vr} v_r phases; averaged jackknife errors: xi_hh {'yes' if xi_jk is not None else 'NOT available'}, v_r {'yes' if vr_jk is not None else 'NOT available'}")
    return dict(r_xi=r_x[keep_x], xi=xi_mean[keep_x], cov_xi=cov_xi[np.ix_(keep_x, keep_x)], rank_xi=min(n_xi - 2, int(keep_x.sum())), r_vr=r_v[keep_v], vr=np.where(good, vr_mean, 0.0)[keep_v],
                cov_vr=cov_vr[np.ix_(keep_v, keep_v)], good=good[keep_v], rank_vr=int(keep_v.sum()), n_jk_xi=n_xi, n_jk_vr=n_vr,
                xi_err_jk=None if xi_jk is None else xi_jk[keep_x], vr_err_jk=None if vr_jk is None else vr_jk[keep_v])


def _terms(D, b1, b2, e_xi, e_v):
    """(loss, chi2, N_data) at (b1, b2, e_xi, e_v): the fit_bias_intrinsic loss, its quadratic part (xi_hh + v_r) and the number of points entering it (r > R_MIN_FIT, v_r bins with a usable estimate)."""
    m_xi, m_vr = D['r_xi'] > R_MIN_FIT, D['r_vr'] > R_MIN_FIT
    rx, xh = D['r_xi'][m_xi], D['xi'][m_xi]
    rv, vv = D['r_vr'][m_vr], D['vr'][m_vr]
    inv_x, ld_x = bpc.regularized_pinv_and_logdet(D['cov_xi'][np.ix_(m_xi, m_xi)] + np.diag(e_xi ** 2 * xh ** 2), D['rank_xi'])
    inv_v, ld_v = bpc.regularized_pinv_and_logdet(D['cov_vr'][np.ix_(m_vr, m_vr)] + np.diag(e_v ** 2 * vv ** 2), D['rank_vr'])
    r_x, r_v = bpc.model_xihh(rx, b1, b2) - xh, bpc.model_vr(rv, b1, b2) - vv
    quad = r_x @ inv_x @ r_x + r_v @ inv_v @ r_v
    n_modes = min(D['rank_xi'], int(m_xi.sum())) + min(D['rank_vr'], int((m_vr & D['good']).sum()))      # independent modes the truncated covariances keep: the p-value's degrees of freedom
    return quad + ld_x + ld_v, quad, int(m_xi.sum() + (m_vr & D['good']).sum()), n_modes


def fit_b1only(D, seed=0):
    """Like build_paper_cache.fit_bias_intrinsic with b2 = B2_OF_B1(b1) fixed: parameters (b1, eps_xi, eps_v)."""
    return differential_evolution(lambda p: (lambda t: t if np.isfinite(t) else np.inf)(_terms(D, p[0], B2_OF_B1(p[0]), p[1], p[2])[0]),
                                  [(-0.3, 5.0), (0.0, 2.0), (0.0, 2.0)], tol=1e-6, seed=seed, maxiter=200, popsize=15, polish=True)


def _store(f, group, D, b1, b2, e_xi, e_v, n_par, loss, success):
    chi2, n_data, n_modes = _terms(D, b1, b2, e_xi, e_v)[1:]
    dof = max(n_modes - n_par, 1)
    bpc.put(f, group, dict(**{k: D[k] for k in ('xi_err_jk', 'vr_err_jk') if D.get(k) is not None}, b1=b1, b2=b2, eps_xi=e_xi, eps_v=e_v, loss=loss, success=bool(success), n_jk_xi=D['n_jk_xi'], n_jk_vr=D['n_jk_vr'], cov_scale=D.get('cov_scale', 1.0), error_kind=ERR_KIND,
                           chi2=chi2, n_data=n_data, n_modes=n_modes, n_par=n_par, p_value=float(chi2_dist.sf(chi2, dof)),
                           r_xi=D['r_xi'], xihh=D['xi'], xi_err=np.sqrt(np.diag(D['cov_xi'])), xi_model=bpc.model_xihh(D['r_xi'], b1, b2),
                           r_vr=D['r_vr'], vr=np.where(D['good'], D['vr'], np.nan), vr_err=np.where(D['good'], np.sqrt(np.diag(D['cov_vr'])), np.nan), vr_model=bpc.model_vr(D['r_vr'], b1, b2)))
    print(f'  {group}: b1 = {b1:.4f}, b2 = {b2:.4f}, eps_xi = {e_xi:.4f}, eps_v = {e_v:.4f}; chi2 = {chi2:.1f}, N_data = {n_data}, N_modes = {n_modes}, N_par = {n_par}, p-value = {chi2_dist.sf(chi2, dof):.3g}')


def build_fig1(f):
    D0 = fit_data_phases() if PHASE_MODE else fit_data()
    print(f"fig1: {SIM if not PHASE_MODE else 'bin ' + str(K)}, {ERR_KIND}: {D0['n_jk_xi']} for xi_hh, {D0['n_jk_vr']} for <v_r|r>")
    for suffix, c in COV_SCALES.items():
        D = dict(D0, cov_xi=D0['cov_xi'] * c, cov_vr=D0['cov_vr'] * c, cov_scale=c)
        print(f' covariances x {c:g}')
        res = bpc.fit_bias_intrinsic(D['r_xi'], D['xi'], D['cov_xi'], D['rank_xi'], D['r_vr'], D['vr'], D['cov_vr'], D['rank_vr'])
        b1, b2, e_xi, e_v = res.x
        _store(f, f'auto/fig1{suffix}/bin_{K}', D, b1, b2, e_xi, e_v, 4, res.fun, res.success)
        res1 = fit_b1only(D)
        b1, e_xi, e_v = res1.x
        _store(f, f'auto/fig1_b1only{suffix}/bin_{K}', D, b1, B2_OF_B1(b1), e_xi, e_v, 3, res1.fun, res1.success)
        f[f'auto/fig1_b1only{suffix}/bin_{K}'].attrs['b2_of_b1'] = 'b2 = B2_OF_B1(b1), default 0'


# ------------------------------------------------------------------ multipoles
def build_multipoles(f):
    if PHASE_MODE:                                                       # already measured and projected for the 25 phases: copy the data (mean, error on the mean, per-phase multipoles)
        with h5.File(PAPER_CACHE, 'r') as src:
            g = src['auto/multipoles']
            assert int(g['mass_bin'][()]) == K, f'the paper cache holds the multipoles of bin {int(g["mass_bin"][()])}, not bin {K}'
            n_ph = int(g['n_phases'][()])
            jk = phase_jackknife_multipoles()
            extra = {}
            if jk is not None:                                           # within-box jackknife errors, if the jackknife measurement has been run
                n_s = len(g['s'][()])
                err_single = np.sqrt(np.diag(jk['cov_single'])).reshape(3, n_s)
                extra = dict(xi_err_jk_single=err_single, xi_err_jk_mean=err_single / np.sqrt(jk['n']), cov_jk_single=jk['cov_single'], xi_jk_phases=jk['mp'], n_jk_phases=jk['n'])
                sel = g['s'][()] >= FIT_S_MIN
                dev = np.abs(jk['mp'].mean(axis=0) - g['xi_sim'][()]) / g['xi_sim_err'][()]
                print(f"multipoles: jackknife from {jk['n']} phases; the new measurement's phase mean differs from the cached one by at most (in the error on the mean, s >= {FIT_S_MIN:g}): " + ', '.join(f'l={l_}: {dev[i][sel].max():.2f}' for i, l_ in enumerate((0, 2, 4))))
            else:
                print('multipoles: no jackknife files yet (measure_fullrange_xi_s.py, pycorr environment); only the phase-scatter errors are stored')
            bpc.put(f, 'auto/multipoles', dict(s=g['s'][()], ells=g['ells'][()], xi_sim=g['xi_sim'][()], xi_sim_err=g['xi_sim_err'][()], xi_sim_phases=g['xi_sim_phases'][()],
                                               n_phases=n_ph, n_jk=n_ph, mass_bin=K, phase=f'{n_ph} phases', error_kind='phases', **extra))
        print(f'multipoles: copied from {PAPER_CACHE.name} (bin {K}, {n_ph} phases)')
        return
    d = np.load(XI_JK_PATH)
    mp = bpc.multipoles_from_map(d['xi_rppi'], bpc.MP_S)                                           # (3, n_s)
    mp_jk = np.array([bpc.multipoles_from_map(m, bpc.MP_S) for m in d['xi_rppi_jk']])               # (n_jk, 3, n_s)
    n_jk = len(mp_jk)
    err = np.sqrt((n_jk - 1) / n_jk * ((mp_jk - mp_jk.mean(axis=0)) ** 2).sum(axis=0))             # jackknife sigma per (ell, s)
    print(f'multipoles: {SIM}, {int(d["n_halos"]):,} halos, {n_jk} jackknife regions')
    bpc.put(f, 'auto/multipoles', dict(s=bpc.MP_S, ells=np.array([0, 2, 4]), xi_sim=mp, xi_sim_err=err, xi_jk=mp_jk, n_jk=n_jk, n_halos=int(d['n_halos']), mass_bin=K, phase=SIM))


def phase_jackknife_multipoles():
    """Per-phase multipoles and within-box jackknife (64 sub-box) covariances of bin K from the xi_s_direct_jk_mbin<K>.npz files that measure_fullrange_xi_s.py writes for the phases. dict(mp (n, 3, n_s), cov_single
    (3 n_s, 3 n_s) = the average of the per-phase jackknife covariances, i.e. the covariance of ONE box, n) or None if fewer than 2 phases have the file."""
    tmpl = bpc.XIS_DIRECT_TMPL.replace('xi_s_direct_mbin', 'xi_s_direct_jk_mbin')
    mps, covs = [], []
    for sim in bpc.ALL_PLANNED_PHASES:
        path = tmpl.format(sim=sim, k=K)
        if not os.path.exists(path):
            continue
        d = np.load(path)
        mps.append(bpc.multipoles_from_map(d['xi_rppi'], bpc.MP_S))
        covs.append(jk_cov(np.array([bpc.multipoles_from_map(m_, bpc.MP_S) for m_ in d['xi_rppi_jk']])))
    if len(mps) < 2:
        return None
    return dict(mp=np.array(mps), cov_single=np.mean(covs, axis=0), n=len(mps))


def multipole_setup(f):
    """Everything the multipole chi2 needs: s grid, window indices, stacked data vector y (xi_0, xi_2, xi_4 on s >= FIT_S_MIN, thinned) and the LEADING eigenmodes (V, lam) of its jackknife covariance.
    The covariance is the full one (all three multipoles, all scales, correlations included) from the leave-one-region-out multipoles, truncated to rank n_jk - 2 as for xi_hh (a jackknife covariance of
    n_jk regions has at most n_jk - 1 non-zero eigenvalues, and the smallest are noise)."""
    s_all = f['auto/multipoles/s'][()]
    data = f['auto/multipoles/xi_sim'][()]
    sel = np.where((s_all >= FIT_S_MIN) & (s_all <= bpc.FIT_S_MAX))[0][::bpc.FIT_STRIDE]
    y = data[:, sel].ravel()                                          # ell-major, like jk_cov of the (n_jk, 3, n_sel) realizations
    if 'xi_jk' in f['auto/multipoles']:                               # one box: jackknife covariance of the box's multipoles
        jk = f['auto/multipoles/xi_jk'][()]
        cov, n_samples = jk_cov(jk[:, :, sel]), len(jk)
    else:                                                             # 25 phases: covariance of the PHASE MEAN = sum of squared deviations of the per-phase multipoles / (n (n - 1))
        ph = f['auto/multipoles/xi_sim_phases'][()][:, :, sel].reshape(len(f['auto/multipoles/xi_sim_phases']), -1)
        n_samples = len(ph)
        delta = ph - ph.mean(axis=0)
        cov = delta.T @ delta / (n_samples * (n_samples - 1))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1][:min(n_samples - 2, len(y))]
    order = order[vals[order] > 0]
    return s_all, sel, y, vecs[:, order], vals[order]


def whitened(model, y, V, lam):
    """Residuals (model - data) projected on the retained covariance eigenmodes and divided by their sigma: chi2 = sum of squares."""
    return (V.T @ (np.asarray(model).ravel() - y)) / np.sqrt(lam)


def converged_curves(theta, s_all, chunk=10):
    """s^2-independent multipoles xi_l(s) (3, n_s) on OUT_GRID, and the largest |s^2 (xi_l(OUT_GRID) - xi_l(CHECK_GRID))| over s >= FIT_S_MIN for each l. bpc.model_xi_ell takes its integration limit from max(s) of
    the array it is given, so s is processed in chunks that each carry the largest s: the grid is then identical to a single call, with a fraction of the memory."""
    s_max = float(np.max(s_all))

    def at(n_mu, n_y):
        return np.concatenate([bpc.model_xi_ell(theta, np.r_[s_all[i:i + chunk], s_max], 'skewt', n_mu, n_y, ells=(0, 2, 4))[:, :-1] for i in range(0, len(s_all), chunk)], axis=1)

    fine, coarse = at(*OUT_GRID), at(*CHECK_GRID)
    win = s_all >= FIT_S_MIN
    diff = np.max(np.abs((fine - coarse) * s_all ** 2)[:, win], axis=1)
    amp = np.max(np.abs(fine * s_all ** 2)[:, win], axis=1)
    print(f'   quadrature check, OUT_GRID {OUT_GRID} vs {CHECK_GRID}: max |d(s^2 xi_l)| = ' + ', '.join(f'{d:.3f}' for d in diff) + ' for l = 0, 2, 4 (curve amplitudes ' + ', '.join(f'{a:.1f}' for a in amp) + ')'
          + ('' if np.all(diff < QUAD_TOL * amp) else '   WARNING: not converged to ' + f'{QUAD_TOL:.0%}' + ' of the amplitude'))
    return fine, diff


def build_fit_multipoles(f):
    """Simultaneous fit of xi_0, xi_2, xi_4 (s >= FIT_S_MIN, thinned) with the full jackknife covariance (see multipole_setup), as a Gaussian likelihood. Free parameters: the 11 compact-model velocity parameters
    (plus b1, b2 if FIT_BIAS), within build_paper_cache's THETA_LB / THETA_UB. Start: the calibrated-emulator parameters at c000 and the (b1, b2) of the fig1 fit (the same point as predict_multipoles, so the
    fit can only improve on the prediction). N_par counts the free parameters, the dof are n_modes - N_par."""
    s_all, sel, y, V, lam = multipole_setup(f)
    s_fit = s_all[sel]
    g = f[f'auto/fig1{PRED_FIT_SUFFIX}/bin_{K}']
    theta0 = np.concatenate([[float(g['b1'][()]), float(g['b2'][()])], compact_params_c000()])
    free = slice(None) if FIT_BIAS else slice(2, None)
    lb, ub = np.asarray(bpc.THETA_LB, float), np.asarray(bpc.THETA_UB, float).copy()
    i_alpha = list(bpc.THETA_NAMES).index('alpha')
    ub[i_alpha] = min(ub[i_alpha], ALPHA_MAX)

    def theta_of(x):
        th = theta0.copy()
        th[free] = x
        return th

    def resid(x):
        m = bpc.model_xi_ell(theta_of(x), s_fit, 'skewt', FIT_GRID[0], FIT_GRID[1], ells=(0, 2, 4))
        return np.nan_to_num(whitened(m, y, V, lam), nan=1e3, posinf=1e3, neginf=-1e3)

    x0 = np.clip(theta0[free], lb[free] + 1e-6, ub[free] - 1e-6)
    n_par, n_modes = len(x0), len(lam)
    chi2_0 = float(np.sum(resid(x0) ** 2))
    print(f'fit_multipoles: {len(s_fit)} s points x 3 multipoles = {len(y)} data, {n_modes} covariance modes, {n_par} free parameters, alpha <= {ALPHA_MAX:g}, fit grid {FIT_GRID}; start chi2 = {chi2_0:.1f}')
    res = least_squares(resid, x0, bounds=(lb[free], ub[free]), x_scale='jac', diff_step=1e-3, max_nfev=FIT_MAX_NFEV, verbose=1)
    chi2_1 = float(np.sum(res.fun ** 2))
    p_value = float(chi2_dist.sf(chi2_1, max(n_modes - n_par, 1)))
    print(f'fit_multipoles: chi2 {chi2_0:.1f} -> {chi2_1:.1f}; N_data = {len(y)}, N_modes = {n_modes}, N_par = {n_par}, p-value = {p_value:.3g}; success = {res.success}, nfev = {res.nfev}')
    theta_fit = theta_of(res.x)
    for name, a0, a1 in zip(bpc.THETA_NAMES, theta0, theta_fit):
        print(f'   {name:12s} {a0:10.4f} -> {a1:10.4f}' + ('' if (FIT_BIAS or name not in ('b1', 'b2')) else '   (fixed)'))
    xi_fit, quad_diff = converged_curves(theta_fit, s_all)
    chi2_out = float(np.sum(whitened(xi_fit[:, sel], y, V, lam) ** 2))
    print(f'fit_multipoles: chi2 on the fit window with the converged curves ({OUT_GRID}) = {chi2_out:.2f} (fit grid {chi2_1:.2f})' + ('' if abs(chi2_out - chi2_1) < 1.0 else '   WARNING: the fit grid is not converged for these parameters'))
    bpc.put(f, 'auto/multipoles_fit', dict(s=s_all, theta_names=bpc.THETA_NAMES, theta_fit=theta_fit, theta_start=theta0, fit_bias=bool(FIT_BIAS), chi2_start=chi2_0, chi2_fit=chi2_1, chi2_out=chi2_out,
                                           n_data=len(y), n_modes=n_modes, n_par=n_par, p_value=float(chi2_dist.sf(chi2_out, max(n_modes - n_par, 1))), s_fit=s_fit, fit_s_min=FIT_S_MIN, success=bool(res.success),
                                           nfev=int(res.nfev), xi_fit=xi_fit, quad_diff=quad_diff, alpha_max=ALPHA_MAX, fit_grid=np.array(FIT_GRID), out_grid=np.array(OUT_GRID)))


def compact_params_c000():
    """The 11 compact-model velocity parameters at the c000 cosmology: the calibrated ridge emulator (compact.config.Config, scheme MASS_BIN) at redshift Z_SIM, evaluated at COSMO_C000."""
    return np.asarray(CompactStreamingModel(Z_SIM, Config)._compact_params(COSMO_C000, mass_bin=MASS_BIN), dtype=float)


def build_predict_multipoles(f):
    """Skew-t multipoles with NO fit to the multipoles: (b1, b2) of the fig1 fit (PRED_FIT_SUFFIX) and the 11 velocity parameters from the calibrated emulator at the c000 cosmology. Also the chi2 of that
    prediction against the box's multipoles in the same metric as fit_multipoles (s >= FIT_S_MIN, thinned; full jackknife covariance, leading modes); N_par = 0 since nothing is fit to these data."""
    g = f[f'auto/fig1{PRED_FIT_SUFFIX}/bin_{K}']
    b1, b2 = float(g['b1'][()]), float(g['b2'][()])
    pars = compact_params_c000()
    theta = np.concatenate([[b1, b2], pars])
    s_all, sel, y, V, lam = multipole_setup(f)
    xi_pred, quad_diff = converged_curves(theta, s_all)                                            # (3, n_s)
    chi2, n_data, n_modes = float(np.sum(whitened(xi_pred[:, sel], y, V, lam) ** 2)), len(y), len(lam)
    p_value = float(chi2_dist.sf(chi2, n_modes))
    print(f"predict_multipoles: b1 = {b1:.4f}, b2 = {b2:.4f} (fig1{PRED_FIT_SUFFIX} fit), velocity parameters from the {MASS_BIN} emulator at z = {Z_SIM:g}, c000")
    for name, v, v0 in zip(bpc.THETA_NAMES[2:], pars, bpc.PARS):
        print(f'   {name:12s} {v:10.4f}   (Config._MEAN_PARAMS {v0:10.4f})')
    print(f'   chi2 = {chi2:.1f}, N_data = {n_data}, N_modes = {n_modes}, N_par = 0, p-value = {p_value:.3g}  (s >= {FIT_S_MIN:g}, full jackknife covariance)')
    bpc.put(f, 'auto/multipoles_pred', dict(s=s_all, theta_names=bpc.THETA_NAMES, theta=theta, b1=b1, b2=b2, velocity_params=pars, mass_bin=MASS_BIN, z=Z_SIM, fig1_suffix=PRED_FIT_SUFFIX,
                                            xi_pred=xi_pred, chi2=chi2, n_data=n_data, n_modes=n_modes, n_par=0, p_value=p_value, s_fit=s_all[sel], fit_s_min=FIT_S_MIN, quad_diff=quad_diff, out_grid=np.array(OUT_GRID)))


SECTIONS = dict(fig1=build_fig1, multipoles=build_multipoles, predict_multipoles=build_predict_multipoles, fit_multipoles=build_fit_multipoles, fig7=bpc.build_fig7)
DEFAULT_SECTIONS = ['fig1', 'multipoles', 'predict_multipoles', 'fit_multipoles', 'fig7']

if __name__ == '__main__':
    CACHE_FILE.parent.mkdir(exist_ok=True)
    with h5.File(CACHE_FILE, 'a') as f:
        for name in (sys.argv[1:] or DEFAULT_SECTIONS):
            print(f'--- {name}', flush=True)
            SECTIONS[name](f)