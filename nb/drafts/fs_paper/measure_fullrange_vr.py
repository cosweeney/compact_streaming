"""
Pair-velocity statistics of ALL halos with log10(M / h^-1 Msun) in [12, 14.3] as one sample (not resolved by mass), per phase: RUN IN THE compact ENVIRONMENT.

A thin wrapper around nb/drafts/auto_update/gather_auto_halo_stats.py (left untouched): it appends the bin [12, 14.3] to that script's mass bins as bin 5 and runs only that bin, so the output is
.../AbacusSummit_base_{sim}/halos/z0.200/data/pairhist_auto_mbin5.h5 (PairHist + the jackknife v_r covariance, same format as bins 0-4) for every phase with a catalogue. Resumable: finished
phases are skipped. Seeds and neighbours are both restricted to the sample, as for the other bins (auto-statistic). Not run by me (no cluster access).

Cost: the sample is ~1e7-1e8 halos per box (the number density above 1e12 is a few 1e-3 h^3 Mpc^-3), far larger than the narrow bins, and the pair search scales roughly as N^2, so expect it to be much
slower and more memory hungry per phase than bins 0-4. Run one phase first to see the time and memory:

    python measure_fullrange_vr.py c000_ph000     # one phase
    python measure_fullrange_vr.py                # all 25 phases, one after the other
"""
import numpy as np

AUTO_DIR = '/home/cosweeney/code/compact_streaming/nb/drafts/auto_update'
import sys
sys.path.insert(0, AUTO_DIR)
import gather_auto_halo_stats as g

K_FULL = 5                                   # bin index of the full range; build_fs_cache.py and measure_fullrange_xi_s.py use the same number
assert len(g.LOG_MASS_EDGES) == K_FULL, 'gather_auto_halo_stats.py no longer has 5 mass bins; update K_FULL'
g.LOG_MASS_EDGES = np.vstack([g.LOG_MASS_EDGES, [[12.0, 14.3]]])
g.MASSBINS = 10 ** g.LOG_MASS_EDGES
g.N_MASS = len(g.MASSBINS)

_run_one_bin = g.run_one_bin
g.run_one_bin = lambda sim, k, *args: _run_one_bin(sim, k, *args) if k == K_FULL else True     # bins 0-4: untouched

if __name__ == '__main__':
    g.main()