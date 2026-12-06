"""
Single source for the full-range halo sample used by measure_fullrange_vr.py, measure_fullrange_xi_s.py, estimate_fullrange_cost.py, benchmark_fullrange_vr.py, build_fs_cache.py and figs_sim.py (plain python:
importable in the compact and in the pycorr environment). Each sample is a bin appended to the five mass bins of gather_auto_halo_stats.py / measure_xi_s_direct.py, which are untouched; K_FULL picks the
one that is built and plotted (and, for bins 5+, measured). Outputs carry the bin index (..._mbin5.*, ..._mbin7.*, fs_sim_cache_bin7.h5), so changing K_FULL never overwrites another sample's files.
"""
FULL_BINS = {5: (12.0, 14.0),       # the earlier broad sample, logM in [12, 14]
             6: (13.0, 16.0),       # threshold sample: logM >= 13 (M >= 1e13 h^-1 Msun); 16 = no upper cut (the most massive halo is ~1e15.5)
             7: (12.0, 16.0)}       # threshold sample: logM >= 12, no upper cut: the earlier [12, 14] halos plus the ~1e5 above 14
NARROW_BINS = {0: (12.0, 12.01), 1: (12.5, 12.6), 2: (13.0, 13.1), 3: (13.5, 13.6), 4: (13.9, 14.3)}     # the original narrow bins of gather_auto_halo_stats.py, already measured for all 25 phases
K_FULL = 2                          # bin index built / plotted: 0-4 = an original narrow bin (25 phases, nothing to measure; errors on the phase mean), 5+ = FULL_BINS (one phase, jackknife)
PHASE_MODE = K_FULL in NARROW_BINS
LOGM_FULL = NARROW_BINS[K_FULL] if PHASE_MODE else FULL_BINS[K_FULL]       # log10(M / h^-1 Msun) range, M = 2e9 * N_total
PHASES = ['c000_ph000']             # phases measured when no phase is given on the command line
ALL_PHASES = [f'c000_ph{i:03d}' for i in range(25)]      # the 25 phases of an original narrow bin
N_JK_1D = 4                         # jackknife regions per side for xi (4 x 4 x 4 = 64, the same sub-box grid as the v_r jackknife of gather_auto_halo_stats.py)


def phases_to_measure():
    """All 25 phases for an original narrow bin (PHASE_MODE), else PHASES."""
    return ALL_PHASES if PHASE_MODE else PHASES


def sample_label():
    """Short description of the sample for figure announcements."""
    lo, hi = LOGM_FULL
    return f'logM > {lo:g}' if hi >= 15.9 else f'logM in [{lo:g}, {hi:g}]'


def error_label():
    return 'error on the 25-phase mean' if PHASE_MODE else 'jackknife errors'


def cache_name():
    return f'fs_sim_cache_bin{K_FULL}.h5'