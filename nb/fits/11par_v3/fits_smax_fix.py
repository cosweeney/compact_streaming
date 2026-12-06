"""
Refit of the 26 chains behind the fs_paper figures 4-12 with the highest data bin (nominal centre 130 h^-1 Mpc) included.

The cut is `s <= SMAX_FIT` with SMAX_FIT = 130 in nb/fits/common.py, applied to the bin separations as stored (pair-weighted effective separations
for DR1, the rebinned separations for the mocks). A bin whose separation is at or just above 130 is dropped. Here SMAX_FIT = SMAX_NEW = 132, the upper
edge of the 128-132 bin: it keeps that bin and cannot reach the next one (132-136). Nothing else changes: this is a layer over fits_apfix_11par_v3.py
(which is imported, so all its patches apply), and the fit specs are copies of the baseline specs of fits_apfix.py.

Chains go to a NEW root (SMAX_CHAIN_ROOT), with the same <model>/<name> layout and the same names as the 20 chains of fits_in_plots.md, so the old chains are never
resumed or overwritten and the plot scripts only need the root swapped.

Groups (26 fits): mock_joint (5: compact_v3 mean-of-mocks joint, s_min 20-40), dr1_joint (5: compact_v3 DR1 joint, s_min 20-40), dr1_indiv (6: compact_v3 DR1
one tracer-bin each, s_min 25), mock_indiv (6: the same on the mean of the mocks), variant (4, DR1 joint s_min 25: gauss, compact_lowM, compact_highM, compact_v3_noslope).
The DESI DR1 FS-only chain is external and not refit.

Usage (run from this folder, in the compact environment):
    python fits_apfix_11par_v3_smax.py check                        # per tracer-bin: bins in the fit at s_min 25 with the old (130) and new (132) cut, DR1 and mocks
    python fits_apfix_11par_v3_smax.py list
    python fits_apfix_11par_v3_smax.py launch --cores 64 --dry-run
    python fits_apfix_11par_v3_smax.py launch --cores 64
    python fits_apfix_11par_v3_smax.py status
"""
import sys
from pathlib import Path

import fits_apfix_11par_v3 as v3          # keep first: imports fits_apfix (thread pinning) and applies the v3 layer
fa = v3.fa
common = sys.modules['common']

SMAX_OLD = 130.0
SMAX_NEW = 132.0
SMAX_CHAIN_ROOT = Path('/spiffball/cosweeney/data/chains/fits_11par_apfix_v2_v3_smax132')
SMINS = (20, 25, 30, 35, 40)
N_EXPECTED = 26


def set_smax(value):
    """common.load_tracer_arrays (mock data and covariance) reads common.SMAX_FIT; fits_apfix.load_dr1_fit_data reads its own imported copy."""
    common.SMAX_FIT = value
    fa.SMAX_FIT = value


def build_specs_smax():
    base = {s['name']: s for s in v3._baseline_build_specs()}
    specs = []

    def add(template, name, group, priority, model=None, smin=None):
        if template not in base:
            sys.exit(f'baseline spec {template} not found in fits_apfix.build_specs()')
        t = dict(base[template])
        t.update(name=name, group=group, priority=priority, smax=SMAX_NEW)          # smax: recorded in each chain's status.json
        if model:
            t['model'] = model
        if smin:
            t['smin'] = smin
        specs.append(t)

    for tag, group in (('mean', 'mock_joint'), ('dr1', 'dr1_joint')):
        for smin in SMINS:
            add(f'compact_{tag}_joint_smin{smin}', f'compact_v3_{tag}_joint_smin{smin}', group, 0 if smin == 25 else 1, model='compact_v3')
    for key in fa.FIT_KEYS:
        add(f'compact_dr1_indiv_{fa.kname(key)}_smin20', f'compact_v3_dr1_indiv_{fa.kname(key)}_smin25', 'dr1_indiv', 1, model='compact_v3', smin=25)
    for key in fa.FIT_KEYS:
        add(f'compact_mean_indiv_{fa.kname(key)}_smin20', f'compact_v3_mean_indiv_{fa.kname(key)}_smin25', 'mock_indiv', 1, model='compact_v3', smin=25)
    add('gauss_dr1_joint_smin20', 'gauss_dr1_joint_smin25', 'variant', 1, smin=25)
    add('compact_lowM_dr1_joint_smin20', 'compact_lowM_dr1_joint_smin25', 'variant', 1, smin=25)
    add('compact_highM_dr1_joint_smin20', 'compact_highM_dr1_joint_smin25', 'variant', 1, smin=25)
    add('compact_dr1_joint_smin25', 'compact_v3_noslope_dr1_joint_smin25', 'variant', 1, model='compact_v3_noslope')
    if len(specs) != N_EXPECTED:
        sys.exit(f'built {len(specs)} specs, expected {N_EXPECTED}')
    return specs


def check():
    """Bins in the s_min = 25 fit data of every tracer-bin with the old and the new cut (DR1 and mean of mocks)."""
    print(f'{"tracer-bin":28s} {"data":5s} {"N old":>5s} {"N new":>5s} {"s_max old":>9s} {"s_max new":>9s}')
    odd = []
    for key in fa.FIT_KEYS:
        for label, load in (('DR1', fa.load_dr1_fit_data), ('mock', fa.load_mock_fit_data)):
            res = {}
            for smax in (SMAX_OLD, SMAX_NEW):
                set_smax(smax)
                s = load(key, 25)[0]
                res[smax] = (len(s), float(s[-1]))
            (n0, s0), (n1, s1) = res[SMAX_OLD], res[SMAX_NEW]
            print(f'{fa.kname(key):28s} {label:5s} {n0:5d} {n1:5d} {s0:9.2f} {s1:9.2f}')
            if n1 - n0 != 1:
                odd.append((fa.kname(key), label, n1 - n0))
    set_smax(SMAX_NEW)
    print('OK: the new cut adds exactly one bin everywhere' if not odd else f'NOTE: (tracer-bin, data, bins added) != 1 for {odd}; look at the separations of those bins before launching')


set_smax(SMAX_NEW)
fa.CHAIN_ROOT = SMAX_CHAIN_ROOT
fa.GROUPS = fa.DEFAULT_GROUPS = ('mock_joint', 'dr1_joint', 'dr1_indiv', 'mock_indiv', 'variant')
fa.build_specs = build_specs_smax
fa.__file__ = str(Path(__file__).resolve())          # launch() starts "<this file> run NAME" in subprocesses, which must see this fit list and cut

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        check()
    else:
        fa.main()