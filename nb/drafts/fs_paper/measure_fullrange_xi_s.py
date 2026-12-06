"""
Direct redshift-space xi^s(s_perp, s_par) and real-space xi_hh(r) of ALL halos with log10(M / h^-1 Msun) in the range of fullrange_config.py (bin K_FULL, see FULL_BINS there) as one sample, with a within-box jackknife:
RUN IN THE pycorr ENVIRONMENT (not compact). The same measurement as nb/drafts/auto_update/measure_xi_s_direct.py (imported for its constants and paths, not modified: same edges, Corrfunc engine, periodic box,
analytic RR, LOS = z, halos moved to redshift space with z + vz * BOX, pi < 0 and pi > 0 folded), plus pycorr's jackknife as in compute_xihh_jk.py: data_samples1 = the N_JK_1D^3 sub-boxes
(64 by default, the grid of the v_r jackknife), and the leave-one-region-out realizations of both correlation functions are saved. Output, per phase (default: fullrange_config.phases_to_measure(): c000_ph000, or all 25 phases for an original narrow bin, K_FULL 0-4, whose own mass range is then used; the existing xi_s_direct_mbin<k>.npz are not touched):

    .../AbacusSummit_base_{sim}/halos/z0.200/data/xi_s_direct_jk_mbin<K_FULL>.npz
        xi_rppi (130, 130), xi_r (n_r), xi_rppi_jk (n_jk, 130, 130), xi_r_jk (n_jk, n_r), r_cens, s_edges, n_halos, n_jk_1d, mass_bin, log_m_range

build_fs_cache.py (compact environment) turns them into the xi_hh(r) data and covariance of plot 1 and the multipoles and errors of plot 3. Resumable (an existing file is skipped). Not run by me (no cluster
access). measure_halos() is also what benchmark_xi_s.py times.

    python measure_fullrange_xi_s.py [c000_ph000]
"""
import os
import sys
import time
import numpy as np
import h5py

NICE = 10        # priority on the shared machine (build_paper_cache.py uses 10, gather_auto_halo_stats.py 19); only ever raised, never lowered, and set BEFORE pycorr starts its OpenMP threads, which inherit it
if os.nice(0) < NICE:
    os.nice(NICE - os.nice(0))

from pycorr import TwoPointCorrelationFunction

AUTO_DIR = '/home/cosweeney/code/compact_streaming/nb/drafts/auto_update'
sys.path.insert(0, AUTO_DIR)
import measure_xi_s_direct as m
import fullrange_config as cfg

K_FULL = cfg.K_FULL
JK_OUT_TMPL = m.OUT_TMPL.replace('xi_s_direct_mbin', 'xi_s_direct_jk_mbin')


def _labels(pos, n):
    """Sub-box (jackknife region) of every halo, n x n x n regions, as compute_xihh_jk.py."""
    idx = np.clip((pos / m.BOX * n).astype(int), 0, n - 1)
    return idx[:, 0] + n * idx[:, 1] + n * n * idx[:, 2]


def _fold(corr):
    """Average pi < 0 and pi > 0 (equal bin volumes), as measure_xi_s_direct.measure."""
    return 0.5 * (corr[..., m.S_MAX:] + corr[..., :m.S_MAX][..., ::-1])


def measure_halos(pos, vz, nthreads=m.NTHREADS, n_jk_1d=cfg.N_JK_1D):
    """xi^s(rp, pi) and xi(r) of halos at pos (h^-1 Mpc, in [0, BOX)) with line-of-sight velocity vz (Abacus units), with the leave-one-region-out realizations of both."""
    pos_s = pos.copy()
    pos_s[:, 2] = (pos[:, 2] + vz * m.BOX) % m.BOX
    res_s = TwoPointCorrelationFunction('rppi', edges=(m.RP_EDGES, m.PI_EDGES), data_positions1=pos_s, data_samples1=_labels(pos_s, n_jk_1d), engine='corrfunc',
                                        boxsize=m.BOX, position_type='pos', los='z', nthreads=nthreads, compute_sepsavg=False)
    res_r = TwoPointCorrelationFunction('s', edges=m.R_EDGES, data_positions1=pos, data_samples1=_labels(pos, n_jk_1d), engine='corrfunc', boxsize=m.BOX,
                                        position_type='pos', nthreads=nthreads, compute_sepsavg=False)
    return dict(xi_rppi=_fold(np.asarray(res_s.corr)), xi_r=np.asarray(res_r.corr),
                xi_rppi_jk=np.array([_fold(np.asarray(res_s.realization(i).corr)) for i in res_s.realizations]),
                xi_r_jk=np.array([np.asarray(res_r.realization(i).corr) for i in res_r.realizations]),
                r_cens=0.5 * (m.R_EDGES[1:] + m.R_EDGES[:-1]), s_edges=m.RP_EDGES, n_halos=len(pos), n_jk_1d=n_jk_1d, mass_bin=K_FULL, log_m_range=np.array(cfg.LOGM_FULL))


def main():
    for sim in ([sys.argv[1]] if len(sys.argv) > 1 else cfg.phases_to_measure()):
        out = JK_OUT_TMPL.format(sim=sim, k=K_FULL)
        if os.path.exists(out):
            print(f'{sim}: already done, skipping')
            continue
        t0 = time.time()
        with h5py.File(m.HALO_TMPL.format(sim=sim), 'r') as hdf:
            hc = hdf['halos'].fields(['N_total', 'x', 'y', 'z', 'vz'])[:]
        lo, hi = 10 ** np.array(cfg.LOGM_FULL)
        sel = (m.M_PART * hc['N_total'] >= lo) & (m.M_PART * hc['N_total'] <= hi)
        pos = np.array([hc['x'][sel], hc['y'][sel], hc['z'][sel]]).T % m.BOX
        vz = hc['vz'][sel]
        del hc
        print(f'{sim}: {len(pos):,} halos with logM in {cfg.LOGM_FULL}', flush=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, **measure_halos(pos, vz))
        print(f'{sim}: saved {out} ({(time.time() - t0) / 60:.1f} min)')


if __name__ == '__main__':
    main()