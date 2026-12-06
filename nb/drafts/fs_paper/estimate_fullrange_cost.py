"""
Rough run-time and memory estimate for measure_fullrange_vr.py (the full-range bin of fullrange_config.py, bin 5) from the logs of the earlier gather_auto_halo_stats.py runs. RUN IN THE compact ENVIRONMENT (imports the
gather script through measure_fullrange_vr.py, so the bin edges, r_max, box, n_jobs and file templates are exactly the ones the measurement will use). Reads one halo catalogue (~minutes) and the logs; measures nothing.

    python estimate_fullrange_cost.py [c000_ph000]

What it does
  1. counts the halos of every bin, the full range included, in one phase's catalogue;
  2. reads every  "<sim> bin k: N halos, starting pair search (n_jobs=J)"  /  "<sim> bin k: done in X min"  pair in the gather logs of all phases (bins 0-4, the full range is skipped);
  3. extrapolates to the full range in two ways: (A) time per expected pair of the largest earlier bin x the expected pairs of the full range, with pairs = N^2 (4 pi r_max^3 / 3) / box^3 (ordered pairs of a uniform
     box: clustering makes the real count larger for the massive bins, which are most of the earlier ones); (B) a power law t ~ N^p fitted to the earlier (N, time) points. Both are scaled by n_jobs(log) / n_jobs(now);
  4. prints the memory of the halo arrays and of the per-worker pair buffers (a lower bound: the KD-trees and sub-box copies come on top).
The earlier bins are tiny compared with the full range (and carry fixed costs: sub-box setup, jackknife covariance), so treat the result as an order of magnitude, then time one real phase (see measure_fullrange_vr.py).
"""
import glob
import re
import sys
from pathlib import Path
import h5py
import numpy as np

import measure_fullrange_vr as w                                   # patches gather_auto_halo_stats with the full-range bin; does not run anything
g, K_FULL = w.g, w.K_FULL
sim = sys.argv[1] if len(sys.argv) > 1 else 'c000_ph000'

# ------------------------------------------------------------------ 1. halos per bin in one catalogue
with h5py.File(g.HALO_TMPL.format(sim=sim, z=g.REDSHIFT), 'r') as hdf:
    n_total = hdf['halos'].fields(['N_total'])[:]['N_total']
M = g.M_PART * n_total
N_BIN = [int(((M >= lo) & (M <= hi)).sum()) for lo, hi in g.MASSBINS]
print(f'{sim}: {len(M):,} halos in the catalogue')
for k, (lo, hi) in enumerate(g.LOG_MASS_EDGES):
    print(f'   bin {k}  logM in [{lo:g}, {hi:g}]: {N_BIN[k]:>12,} halos' + ('   <- full range' if k == K_FULL else ''))

# ------------------------------------------------------------------ 2. earlier timings
START = re.compile(r'(\S+) bin (\d+): ([\d,]+) halos, starting pair search \(n_jobs=(\d+)\)')
DONE = re.compile(r'(\S+) bin (\d+): done in ([\d.]+) min')
runs = {}                                                          # (sim, k) -> dict(N, jobs, minutes)
for path in sorted(glob.glob(g.LOG_TMPL.format(sim='*'))):
    for line in open(path):
        m = START.search(line)
        if m:
            runs[(m.group(1), int(m.group(2)))] = dict(N=int(m.group(3).replace(',', '')), jobs=int(m.group(4)))
        m = DONE.search(line)
        if m and (m.group(1), int(m.group(2))) in runs:
            runs[(m.group(1), int(m.group(2)))]['minutes'] = float(m.group(3))
runs = {key: r for key, r in runs.items() if 'minutes' in r and key[1] != K_FULL}
if not runs:
    sys.exit(f'no finished bins found in {g.LOG_TMPL.format(sim="*")}; nothing to extrapolate from')

pairs = lambda n: n ** 2 * (4 / 3 * np.pi * g.r_max ** 3) / g.box_length ** 3
print(f'\nearlier runs ({len(runs)} finished (phase, bin) pairs), scaled to n_jobs = {g.N_JOBS}:')
print('   bin   median N      median time [min]   expected pairs    min per 1e9 pairs')
rows = []
for k in sorted({key[1] for key in runs}):
    sel = [r for key, r in runs.items() if key[1] == k]
    n = np.median([r['N'] for r in sel])
    t = np.median([r['minutes'] * r['jobs'] / g.N_JOBS for r in sel])
    rows.append((k, n, t))
    print(f'   {k:>3d}   {n:>10,.0f}   {t:>14.1f}      {pairs(n):>12.3g}      {t / pairs(n) * 1e9:>10.3g}')

# ------------------------------------------------------------------ 3. extrapolation to the full range
n_full = N_BIN[K_FULL]
k_ref, n_ref, t_ref = max(rows, key=lambda r: r[1])
t_a = t_ref * pairs(n_full) / pairs(n_ref)
print(f'\nfull range: {n_full:,} halos, {pairs(n_full):.3g} expected pairs (bin {k_ref} has {pairs(n_ref):.3g})')
print(f'(A) pair scaling from bin {k_ref}:  {t_a / 60:7.1f} h per phase')
Ns = np.array([r['N'] for r in runs.values()], float)
ts = np.array([r['minutes'] * r['jobs'] / g.N_JOBS for r in runs.values()])
if len(set(Ns)) >= 3:
    p, a = np.polyfit(np.log(Ns), np.log(ts), 1)
    t_b = float(np.exp(a + p * np.log(n_full)))
    print(f'(B) power law t ~ N^{p:.2f} fitted to the earlier bins: {t_b / 60:7.1f} h per phase')
else:
    print('(B) power-law fit skipped: fewer than 3 distinct halo counts in the logs')

# ------------------------------------------------------------------ 4. memory
GB = 1e9
arrays = len(M) * (3 * 8 + 3 * 8 + 8 + 8) / GB                     # pos, vel (float64), Mvir, hid for the whole catalogue (gather_auto_halo_stats.run_phase)
subset = n_full * (3 * 8 + 3 * 8) / GB                             # contiguous copies pos_k, vel_k of the selected halos
buffers = g.N_JOBS * 2 * g.FLUSH * (4 * 5) / GB                    # per-worker FLUSH-pair buffers (5 float32/int32 columns) and their concatenation
print(f'\nmemory (lower bound): catalogue arrays {arrays:.1f} GB + selected copies {subset:.1f} GB + worker pair buffers ~{buffers:.1f} GB (n_jobs = {g.N_JOBS}); KD-trees and sub-box copies not included')