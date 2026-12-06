"""
Times the pycorr / Corrfunc measurement of measure_fullrange_xi_s.py -- redshift-space xi^s(s_perp, s_par) and real-space xi_hh(r), each WITH the 64-region jackknife realizations, i.e. exactly its
measure_halos() -- on random subsamples of the full-range halos of one phase, and extrapolates to the full sample. RUN IN THE pycorr ENVIRONMENT (not compact). Nothing is saved. Not run by me (no cluster access).

    python benchmark_xi_s.py [c000_ph000 [fraction fraction ...]]       # default fractions 0.02 0.04 0.08

The pair counts, and so most of the time, scale as f^2; the jackknife bookkeeping (counts per region pair, 64 realizations) is a cost that does not shrink with f, so the extrapolation fits t = a + b f^2
(a = fixed cost) and also scales the largest fraction as f^-2 (an upper bound). nthreads = measure_xi_s_direct.NTHREADS (all cores by default). Nothing here is the model fit or the multipole
extraction (benchmark_fits.py, compact environment).
"""
import sys
import time
import numpy as np
import h5py

import measure_fullrange_xi_s as w                    # imports measure_xi_s_direct as w.m; runs nothing
m, cfg = w.m, w.cfg

sim = sys.argv[1] if len(sys.argv) > 1 else 'c000_ph000'
fracs = [float(x) for x in sys.argv[2:]] or [0.02, 0.04, 0.08]

with h5py.File(m.HALO_TMPL.format(sim=sim), 'r') as hdf:
    hc = hdf['halos'].fields(['N_total', 'x', 'y', 'z', 'vz'])[:]
lo, hi = 10 ** np.array(cfg.LOGM_FULL)
sel = (m.M_PART * hc['N_total'] >= lo) & (m.M_PART * hc['N_total'] <= hi)
pos = np.array([hc['x'][sel], hc['y'][sel], hc['z'][sel]]).T % m.BOX
vz = hc['vz'][sel]
n_full = len(pos)
del hc
print(f'{sim}: {n_full:,} full-range halos; nthreads = {m.NTHREADS}, {cfg.N_JK_1D ** 3} jackknife regions', flush=True)

rows = []
for f in fracs:
    idx = np.sort(np.random.default_rng(0).choice(n_full, size=int(round(f * n_full)), replace=False))
    t0 = time.time()
    w.measure_halos(np.ascontiguousarray(pos[idx]), vz[idx])
    rows.append((f, len(idx), (time.time() - t0) / 60))
    print(f'f = {f:g}: {len(idx):,} halos: xi(rp, pi) + xi(r) with jackknife {rows[-1][2]:.2f} min', flush=True)

F, N, T = (np.array(c, float) for c in zip(*rows))
print(f'\nfull sample ({n_full:,} halos), f = 1:')
est = {'f^-2 from the largest f (upper bound)': T[-1] / F[-1] ** 2}
if len(F) >= 2:
    b, a = np.polyfit(F ** 2, T, 1)
    est[f't = a + b f^2 (fixed cost a = {a:.2f} min)'] = a + b
for k, t in est.items():
    print(f'   {k:48s}: {t:8.1f} min = {t / 60:.2f} h per phase')