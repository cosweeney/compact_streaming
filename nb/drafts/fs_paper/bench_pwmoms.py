"""
Compares compact.velocities.pw_moments.pairwise_velocity_moments (the Cython port of PairVelocities.jl) with the PairHist pair search of measure_fullrange_vr.py on the SAME random subsamples of the full-range
halos of one phase. RUN IN THE compact ENVIRONMENT (the compiled pairvel extension must be built there). Nothing is saved. Informational only: the figures use the PairHist measurement.

    python benchmark_pwmoments.py [c000_ph000 [fraction fraction ...]]       # default fractions 0.02 0.04

For each fraction f it times (1) the PairHist search exactly as measure_fullrange_vr.py runs it (get_pairwise_hist_jk, n_jobs = gather's N_JOBS, jackknife step not timed) and (2) pw_moments on one thread
(as written the function is not parallel), then compares the two <v_r|r> profiles in the 2 h^-1 Mpc bins of gather's VR_R_EDGES (r > 15). Velocities are multiplied by gather's CONV (km/s) for pw_moments.
"""
import sys
import time
import numpy as np
import h5py

import measure_fullrange_vr as w                      # patches gather_auto_halo_stats with the full-range bin; runs nothing
from compact.velocities.pw_moments import pairwise_velocity_moments
g, K_FULL = w.g, w.K_FULL

sim = sys.argv[1] if len(sys.argv) > 1 else 'c000_ph000'
fracs = [float(x) for x in sys.argv[2:]] or [0.02, 0.04]

with h5py.File(g.HALO_TMPL.format(sim=sim, z=g.REDSHIFT), 'r') as hdf:
    hc = hdf['halos'].fields(['N_total', 'x', 'y', 'z', 'vx', 'vy', 'vz'])[:]
lo, hi = g.MASSBINS[K_FULL]
sel = (g.M_PART * hc['N_total'] >= lo) & (g.M_PART * hc['N_total'] <= hi)
pos = np.array([hc['x'][sel], hc['y'][sel], hc['z'][sel]]).T % g.box_length
vel = np.array([hc['vx'][sel], hc['vy'][sel], hc['vz'][sel]]).T
n_full = len(pos)
del hc
print(f'{sim}: {n_full:,} full-range halos; PairHist n_jobs = {g.N_JOBS}, r_max = {g.r_max:g}', flush=True)

rows = []
for f in fracs:
    idx = np.sort(np.random.default_rng(0).choice(n_full, size=int(round(f * n_full)), replace=False))
    pos_k, vel_k = np.ascontiguousarray(pos[idx]), np.ascontiguousarray(vel[idx])
    print(f'\nf = {f:g}: {len(idx):,} halos', flush=True)

    t0 = time.time()
    total, regions = g.get_pairwise_hist_jk(pos_k, vel_k, np.zeros(len(idx), dtype=np.int32), r_max=g.r_max, boxsize=g.box_length, subsize=g.subsize, path=None, n_M=1,
                                            R_edges=g.R_edges, rlos_edges=g.rlos_edges, v_lo=g.V_LO, v_hi=g.V_HI, n_v=g.N_V, conv=g.CONV, n_jobs=g.N_JOBS,
                                            tasks_per_sub_box=1, progress=False)
    t_ph = time.time() - t0
    r_ph, mu_ph, _, n_ph = g.vr_profile(total, 0, g.VR_R_EDGES)
    del total, regions

    t0 = time.time()
    out = pairwise_velocity_moments(pos_k, g.CONV * vel_k, g.VR_R_EDGES, g.box_length)
    t_pw = time.time() - t0
    mu_pw, n_pw = out['m10'], out['counts'].astype(float)

    ok = (g.VR_R_EDGES[:-1] > 15.0) & (n_pw > 0) & np.isfinite(mu_ph) & (n_ph > 1000)
    ratio = mu_pw[ok] / mu_ph[ok]
    rel = (mu_pw[ok] - mu_ph[ok]) / np.abs(mu_ph[ok])
    cnt = n_pw[ok] / n_ph[ok]
    print(f'   PairHist search ({g.N_JOBS} jobs): {t_ph / 60:6.2f} min   pw_moments (1 thread): {t_pw / 60:6.2f} min   '
          f'per-core speed-up of pw_moments: {t_ph * g.N_JOBS / t_pw:.0f}x')
    print(f'   <v_r>: median pw/PairHist = {np.median(ratio):+.3f}; relative difference median {np.median(rel):+.2%}, 16-84% [{np.percentile(rel, 16):+.2%}, {np.percentile(rel, 84):+.2%}], '
          f'max |.| {np.max(np.abs(rel)):.2%} (r > 15, {ok.sum()} bins)')
    print(f'   pair counts pw/PairHist: median {np.median(cnt):.2f}, at the smallest / largest r {cnt[0]:.2f} / {cnt[-1]:.2f}')
    rows.append((f, len(idx), t_ph / 60, t_pw / 60))

F, N, T_PH, T_PW = (np.array(c, float) for c in zip(*rows))
t_full_1 = T_PW[-1] * (n_full / N[-1]) ** 2 / 60
print(f'\nfull sample ({n_full:,} halos), pw_moments scaled as N^2 from f = {F[-1]:g}: {t_full_1:.1f} h on ONE thread')
print(f'(PairHist search for comparison, from the earlier benchmark: ~11 h per phase at {g.N_JOBS} jobs)')