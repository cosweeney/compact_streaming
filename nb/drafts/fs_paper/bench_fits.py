"""
Times the model evaluations that dominate the fits of build_fs_cache.py and turns them into run-time estimates. RUN IN THE compact ENVIRONMENT. It needs no halo catalogue and no measurement: only velocileptors
(through build_paper_cache's lpt()), the streaming integral and the existing bin-2 (b1, b2) of paper_figs_cache.h5 as realistic parameter values (defaults 1.0, 0.0 if that file is missing). Nothing is saved.
Not run by me (no cluster access).

    python benchmark_fits.py

  Fig 1 fits (build_fs_cache.build_fig1): one loss evaluation = LPT xi_real(r) + LPT <v_r>(r) + the two regularized pseudo-inverses (eigh) of the 2 h^-1 Mpc xi_hh / v_r covariances with r > R_MIN_FIT;
     differential_evolution does at most popsize * n_par * maxiter = 15 * 4 * 200 = 12000 (b1 + b2 fit) or 9000 (b1-only fit) evaluations, so that is the upper bound printed (it usually stops earlier).
  Fig 3 fit (build_fs_cache.build_fit_multipoles): the streaming xi_ell(s) for the 13 parameters on the fit grid; scipy's least_squares with a numerical Jacobian does, per iteration, one evaluation
     plus 13 for the Jacobian, of which 2 (b1, b2) rebuild the LPT splines and 11 (velocity parameters) do not; max_nfev = 40 iterations is the upper bound printed. The final prediction on the full s grid
     (N_MU_OUT, N_Y_OUT) is timed once.
"""
import sys
import time
from pathlib import Path
import numpy as np
import h5py

import build_fs_cache as bfc                          # imports build_paper_cache as bfc.bpc; runs nothing
bpc = bfc.bpc

PAPER_CACHE = Path(bfc.HERE).parent / 'auto_update' / 'paper_figs_cache.h5'
b1, b2 = 1.0, 0.0
if PAPER_CACHE.exists():
    with h5py.File(PAPER_CACHE, 'r') as f:
        b1, b2 = float(f['auto/fig1/bin_2/b1'][()]), float(f['auto/fig1/bin_2/b2'][()])
else:
    print(f'{PAPER_CACHE} not found: using b1 = {b1}, b2 = {b2}')
print(f'timing at b1 = {b1:.3f}, b2 = {b2:.3f}')


def timed(fn, n=3):
    fn()                                              # warm-up (builds the LPT inputs / splines)
    t0 = time.time()
    for i in range(n):
        fn(i + 1)
    return (time.time() - t0) / n


# ------------------------------------------------------------------ LPT setup
t0 = time.time()
bpc.lpt()
print(f'LPT setup (GetLPTInputs + linear power spectrum): {time.time() - t0:.1f} s')

# ------------------------------------------------------------------ fig 1 loss
r_xi = bfc.R_OUT[bfc.R_OUT > bpc.R_MIN_FIT]
r_vr = (0.5 * (bpc.VR_R_EDGES[1:] + bpc.VR_R_EDGES[:-1]))
r_vr = r_vr[r_vr > bpc.R_MIN_FIT]
t_xi = timed(lambda i=0: bpc.model_xihh(r_xi, b1 + 0.01 * i, b2))
t_vr = timed(lambda i=0: bpc.model_vr(r_vr, b1 + 0.01 * i, b2))
cov = lambda n: np.exp(-np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / 10.0) + np.eye(n)     # any dense positive-definite matrix of the right size, for the eigh timing
t0 = time.time()
for _ in range(20):
    bpc.regularized_pinv_and_logdet(cov(len(r_xi)), 23)
    bpc.regularized_pinv_and_logdet(cov(len(r_vr)), len(r_vr))
t_eig = (time.time() - t0) / 20
t_loss = t_xi + t_vr + t_eig
print(f'\nfig 1 loss evaluation ({len(r_xi)} xi_hh bins, {len(r_vr)} v_r bins, r > {bpc.R_MIN_FIT:g}): xi_hh {t_xi * 1e3:.1f} ms + v_r {t_vr * 1e3:.1f} ms + eigh {t_eig * 1e3:.1f} ms = {t_loss * 1e3:.1f} ms')
for name, n_eval in (('b1 + b2 fit (4 parameters)', 12000), ('b1-only fit (3 parameters)', 9000)):
    print(f'   {name}: at most {n_eval} evaluations -> {n_eval * t_loss / 60:.1f} min (one core)')

# ------------------------------------------------------------------ fig 3 fit
s_all = bpc.MP_S
s_fit = s_all[np.where((s_all >= bfc.FIT_S_MIN) & (s_all <= bpc.FIT_S_MAX))[0][::bpc.FIT_STRIDE]]
theta0 = np.concatenate([[b1, b2], bpc.PARS])


def model_fit(i=0, vary='velocity'):
    th = theta0.copy()
    if vary == 'bias':
        th[0] += 0.01 * i                             # new (b1, b2): the LPT splines are rebuilt
    else:
        th[2] *= 1.0 + 0.001 * i                      # a velocity parameter: splines reused
    return bpc.model_xi_ell(th, s_fit, 'skewt', bpc.N_MU_FIT, bpc.N_Y_FIT, ells=(0, 2, 4))


t_i = timed(lambda i=0: model_fit(i, 'velocity'))
t_ii = timed(lambda i=0: model_fit(i, 'bias'))
per_iter = 12 * t_i + 2 * t_ii
print(f'\nfig 3 fit: {len(s_fit)} s points x 3 multipoles, N_MU_FIT = {bpc.N_MU_FIT}, N_Y_FIT = {bpc.N_Y_FIT}')
print(f'   one model evaluation: {t_i:.2f} s (velocity parameter changed), {t_ii:.2f} s (b1 changed, LPT splines rebuilt)')
print(f'   per iteration (1 + 13 evaluations): {per_iter:.1f} s; at most 40 iterations -> {40 * per_iter / 60:.1f} min (one core, if the integral itself is not parallel)')
t0 = time.time()
bpc.model_xi_ell(theta0, s_all, 'skewt', bpc.N_MU_OUT, bpc.N_Y_OUT)
print(f'   final prediction on the full s grid ({len(s_all)} points, N_MU_OUT = {bpc.N_MU_OUT}, N_Y_OUT = {bpc.N_Y_OUT}): {time.time() - t0:.1f} s')