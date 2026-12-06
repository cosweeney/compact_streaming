"""
Times the REAL pair search of measure_fullrange_vr.py on random subsamples of the full-range bin (fullrange_config.py) in one phase, and extrapolates to the full sample. RUN IN THE compact ENVIRONMENT, on the machine
(and under the load) you will use for the measurement. Nothing is saved: the PairHist is discarded, no output file is written. Not run by me (no cluster access).

    python benchmark_fullrange_vr.py [c000_ph000 [fraction fraction ...]]       # default fractions 0.02 0.04 0.08

For each fraction f it selects a random subset (fixed seed) of the full-range halos, then runs exactly what gather_auto_halo_stats.run_one_bin runs for a bin -- get_pairwise_hist_jk
(seeds and neighbours both from the subsample, same r_max, box, sub-boxes, grids, n_jobs) followed by the jackknife v_r covariance -- timing the two steps separately and counting the pairs that land in the
histogram. Random subsampling keeps pair-averaged statistics unbiased; the number of pairs, and so the search time, scales as f^2 (the tree and sub-box building as f).
Expected run time: from the rough estimate of ~23 h per full phase, the pair search alone is ~0.6 min at f = 0.02, ~2 min at 0.04 and ~9 min at 0.08, plus a few minutes of fixed cost per fraction
(sub-box setup, jackknife covariance), so the default takes of order 20-30 min.

Extrapolation to f = 1: (a) t_search = a + b f^2 fitted to the fractions, (b) pure f^-2 scaling of the largest fraction, (c) the log-log slope of t_search against f (should be ~2 once the pair search
dominates; much less means fixed costs still dominate at these f and the extrapolation is unreliable -- use a larger f). The jackknife step is taken at its largest-f time (assumed not to grow with the
number of halos). Peak memory: max resident set of this process and of the largest worker, a lower bound of the total (the workers add up).
"""
import resource
import sys
import time
import numpy as np
import h5py

import measure_fullrange_vr as w                      # patches gather_auto_halo_stats with the full-range bin; runs nothing
g, K_FULL = w.g, w.K_FULL

sim = sys.argv[1] if len(sys.argv) > 1 else 'c000_ph000'
fracs = [float(x) for x in sys.argv[2:]] or [0.02, 0.04, 0.08]

# ------------------------------------------------------------------ the full-range halos of one phase (only the fields needed)
t0 = time.time()
with h5py.File(g.HALO_TMPL.format(sim=sim, z=g.REDSHIFT), 'r') as hdf:
    hc = hdf['halos'].fields(['N_total', 'x', 'y', 'z', 'vx', 'vy', 'vz'])[:]
lo, hi = g.MASSBINS[K_FULL]
sel = (g.M_PART * hc['N_total'] >= lo) & (g.M_PART * hc['N_total'] <= hi)
pos = np.array([hc['x'][sel], hc['y'][sel], hc['z'][sel]]).T % g.box_length
vel = np.array([hc['vx'][sel], hc['vy'][sel], hc['vz'][sel]]).T
n_full = len(pos)
del hc
print(f'{sim}: {n_full:,} halos with logM in [{g.LOG_MASS_EDGES[K_FULL][0]:g}, {g.LOG_MASS_EDGES[K_FULL][1]:g}] (catalogue read {time.time() - t0:.0f} s); n_jobs = {g.N_JOBS}, r_max = {g.r_max:g}', flush=True)

# ------------------------------------------------------------------ time the pair search on subsamples
rows = []
for f in fracs:
    idx = np.sort(np.random.default_rng(0).choice(n_full, size=int(round(f * n_full)), replace=False))
    pos_k, vel_k = np.ascontiguousarray(pos[idx]), np.ascontiguousarray(vel[idx])
    print(f'\nf = {f:g}: {len(idx):,} halos, pair search ...', flush=True)
    t1 = time.time()
    total, regions = g.get_pairwise_hist_jk(pos_k, vel_k, np.zeros(len(idx), dtype=np.int32), r_max=g.r_max, boxsize=g.box_length, subsize=g.subsize, path=None, n_M=1,
                                            R_edges=g.R_edges, rlos_edges=g.rlos_edges, v_lo=g.V_LO, v_hi=g.V_HI, n_v=g.N_V, conv=g.CONV, n_jobs=g.N_JOBS,
                                            tasks_per_sub_box=1, progress=False)
    t_search = time.time() - t1
    pairs = float(np.sum(total.n[0]))
    t2 = time.time()
    g.vr_jackknife_covariance(regions, 0, g.VR_R_EDGES, g.vr_profile)
    t_jk = time.time() - t2
    rows.append((f, len(idx), t_search / 60, t_jk / 60, pairs))
    print(f'   pair search {t_search / 60:.2f} min, jackknife covariance {t_jk / 60:.2f} min, {pairs:.3g} pairs in the histogram '
          f'({t_search / pairs * 1e9 / 60:.3g} min per 1e9 pairs)', flush=True)
    del total, regions, pos_k, vel_k

# ------------------------------------------------------------------ extrapolate
F, N, TS, TJ, P = (np.array(c, float) for c in zip(*rows))
print(f'\n{"f":>7s} {"halos":>12s} {"search [min]":>13s} {"jackknife [min]":>16s} {"pairs":>10s}')
for r in rows:
    print(f'{r[0]:>7g} {r[1]:>12,d} {r[2]:>13.2f} {r[3]:>16.2f} {r[4]:>10.3g}')
t_jk = TJ[-1]
print(f'\nfull sample ({n_full:,} halos), f = 1:')
print(f'   pairs in the histogram (pairs ~ f^2): {P[-1] / F[-1] ** 2:.3g}')
est = {}
if len(F) >= 2:
    b, a = np.polyfit(F ** 2, TS, 1)
    est['(a) t = a + b f^2'] = a + b
    p = np.polyfit(np.log(F), np.log(TS), 1)[0]
    print(f'   log-log slope of the search time vs f: {p:.2f}' + ('  (< 1.5: fixed costs still matter at these f, the extrapolation is optimistic; use a larger f)' if p < 1.5 else ''))
est['(b) f^-2 from the largest f'] = TS[-1] / F[-1] ** 2
for name, t in est.items():
    print(f'   {name:30s}: search {t / 60:7.2f} h + jackknife {t_jk / 60:.2f} h = {(t + t_jk) / 60:7.2f} h per phase')
kb = 1024 if sys.platform != 'darwin' else 1
print(f'\npeak resident set at the largest f: this process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * kb / 1e9:.1f} GB, largest worker {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * kb / 1e9:.1f} GB')