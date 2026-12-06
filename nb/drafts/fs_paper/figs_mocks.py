"""
FS-paper figures from the fits to the mean of the cutsky mocks (slopes-on model compact_v3, joint fits of all six tracer-bins; needs the chains and, for plot 4, the fit layer). Run cell by cell or as a script.

  4. fit quality at s_min = 25 (monopole and quadrupole of the mean of the mocks, single-mock error bars, model at the MAP) in a row of six panels, with the constraints in
     sigma_8 vs Omega_m and h vs Omega_m underneath and the mock truth (c000) as crosshairs; the chi2 table is printed
  5. the five sampled cosmological parameters (posterior mean +- std) for every s_min, mock truth as a dashed line; each fit labelled by the smallest data point actually fit
"""
#%% setup
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()))
from fs_common import *

PLOTS_TO_RUN = {4, 5}
SMIN = 25
SHOW_MAP = False        # fig 5: also draw the MAP of each chain as an empty point on the mean +- std bar (with a legend)
REST = joint_rest('mean', SMIN)

#%% 4. fit quality and constraints, mean of mocks
if 4 in PLOTS_TO_RUN:
    if have('v3', REST):
        items = [dict(smp=sigma8_mcs('v3', REST), color=BASE, filled=True, name=cname('v3', REST))]
        fit_quality_with_constraints('fig04_mock_fit_quality', 'v3', REST, 'mean', items, truth=truth_constraint(), panel_label='Mocks')
    else:
        print(f'plot 4: no chain {cname("v3", REST)}')

#%% 4b. cosmology table of the fig 4 fit: the six individual-tracer fits and the joint fit, with chi2 / (N_data - N_par); LaTeX table
# All settings of the table live in this cell (nothing in fs_common.py), so the table can be changed here alone.
PRINT_TABLE = True
TABLE_TAG = 'mean'       # 'mean' = mean of the mocks (fig 4); 'dr1' gives the same table for DESI DR1
CHI2_KEY = 'chi2'        # 'chi2': with the fit covariance (the covariance of ONE mock); 'chi2_nm': times N_mocks of each tracer-bin (the covariance of the mean of the mocks; mocks only)
TABLE_NAMES = {'omegam': r'$\Omega_m$', 'h100': r'$H_0$', 'sigma8': r'$\sigma_8$', 'logA': r'$\ln(10^{10}A_s)$', 'ns': r'$n_s$'}      # column order and headers; drop a key to drop the column


def pm(mean, e_lo, e_hi):
    """LaTeX 'mean +- err' (errors within 15% of each other) or 'mean^{+up}_{-low}' (asymmetric); errors to two significant digits."""
    dec = max(0, 1 - int(np.floor(np.log10(min(e_lo, e_hi)))))
    if abs(e_hi - e_lo) <= 0.15 * max(e_hi, e_lo):
        return rf'${mean:.{dec}f} \pm {(e_lo + e_hi) / 2:.{dec}f}$'
    return rf'$' + f'{mean:.{dec}f}' + '^{+' + f'{e_hi:.{dec}f}' + '}_{-' + f'{e_lo:.{dec}f}' + '}$'


def fit_row(name, rest, nm=1):
    """dict(name, cells {column: LaTeX}, chi2, n_data, n_par) of the chain `rest`; cells are '--' (and chi2 None) where the chain or its fit-layer problem is missing."""
    row = dict(name=name, cells={k: '--' for k in TABLE_NAMES}, chi2=None, n_data=None, n_par=None)
    if rest is None or not have('v3', rest):
        print(f'  no {TABLE_TAG} chain for {name}' + ('' if rest is None else f': {cname("v3", rest)}'))
        return row
    lim = {**limits(sigma8_mcs('v3', rest), ['omegam', 'h', 'sigma8']), **limits(mcs('v3', rest), ['logA', 'ns'])}
    lim['h100'] = {k: 100 * v for k, v in lim.pop('h').items()}
    for k in TABLE_NAMES:
        st = lim[k]
        row['cells'][k] = pm(st['mean'], st['mean'] - st['lower'], st['upper'] - st['mean'])
    try:
        problem = problem_for('v3', rest)
        ev = evaluate(problem, theta_map('v3', rest))
    except Exception as err:                                           # e.g. no fit-layer spec for this chain name
        print(f'  no chi2 for {cname("v3", rest)}: {type(err).__name__}: {err}')
        return row
    row.update(chi2=nm * sum(e['chi2'] for e in ev), n_data=sum(len(e['data']) for e in ev), n_par=problem.ndim)
    return row


if PRINT_TABLE and load_fv():
    import fs_common as fsc
    n_mocks = list(fsc.fv.fa.mock_counts().values()) if (TABLE_TAG == 'mean' and CHI2_KEY == 'chi2_nm') else [1] * len(TRACERS)
    joint = joint_rest(TABLE_TAG, SMIN)
    print(f"\ntable: {TABLE_TAG}, s_min = {SMIN}, chi2 = {CHI2_KEY}; chains of {CHAIN_ROOT.name}")
    rows = [fit_row(short, indiv_rest('v3', TABLE_TAG, kfrag, SMIN), nm) for (short, kfrag, _c), nm in zip(TRACERS, n_mocks)]
    rows.append(fit_row('All', joint))
    if rows[-1]['chi2'] is not None and CHI2_KEY == 'chi2_nm' and TABLE_TAG == 'mean':        # joint chi2 x N_mocks: the sum over the tracer-bins of each tracer-bin's own N_mocks
        ev = evaluate(problem_for('v3', joint), theta_map('v3', joint))
        rows[-1]['chi2'] = sum(nm * e['chi2'] for nm, e in zip(n_mocks, ev))
    fmt_chi2 = lambda r: '--' if r['chi2'] is None else rf"${r['chi2']:.0f}\,/\,({r['n_data']}-{r['n_par']})$"
    cols = list(TABLE_NAMES)
    # ---- plain text
    print(f"{'':6s}" + ''.join(f'{TABLE_NAMES[k].replace(chr(36), ""):>26s}' for k in cols) + f"{'chi2 / (N_data - N_par)':>26s}")
    for r in rows:
        print(f"{r['name']:6s}" + ''.join(f"{r['cells'][k].replace(chr(36), ''):>26s}" for k in cols) + f"{fmt_chi2(r).replace(chr(36), ''):>26s}")
    # ---- LaTeX (needs \usepackage{booktabs})
    head = ' & '.join(['Dataset'] + [TABLE_NAMES[k] for k in cols] + [r'$\chi^2/{\rm ndof}$']) + r' \\'
    body = [' & '.join([r['name']] + [r['cells'][k] for k in cols] + [fmt_chi2(r)]) + r' \\' for r in rows[:-1]]
    first_bin = int(round(min(float(np.min(d['s_data'])) for d in problem_for('v3', joint).data))) if have('v3', joint) else SMIN
    what = 'the mean of the mocks' if TABLE_TAG == 'mean' else 'DESI DR1'
    lines = [r'\begin{table}', r'\centering', r'\begin{tabular}{l' + 'c' * (len(cols) + 1) + '}', r'\toprule', head, r'\midrule'] + body + [r'\midrule', ' & '.join([rows[-1]['name']] + [rows[-1]['cells'][k] for k in cols] + [fmt_chi2(rows[-1])]) + r' \\', r'\bottomrule', r'\end{tabular}',
             rf"\caption{{Cosmological constraints (posterior mean and 68\% limits) from fitting {what} with the compact skew-$t$ model, for each of the six tracer-bins individually and for the joint fit (All), with $s_{{\rm min}}={first_bin}\,h^{{-1}}{{\rm Mpc}}$. "
             rf"The last column gives $\chi^2/({{\rm N_{{data}}}}-{{\rm N_{{par}}}})$ at the maximum a posteriori point"
             + (r' with the covariance of one mock' if TABLE_TAG == 'mean' and CHI2_KEY == 'chi2' else (r', multiplied by the number of mocks' if TABLE_TAG == 'mean' else '')) + r'.}', r'\label{tab:mock_cosmo}', r'\end{table}']
    latex = '\n'.join(lines)
    print('\n' + latex)
    (FIG_DIR / f'tab_{TABLE_TAG}_cosmo.tex').write_text(latex + '\n')
    print(f"\nwritten to {FIG_DIR / f'tab_{TABLE_TAG}_cosmo.tex'}")

#%% 5. s_min series, mean of mocks
if 5 in PLOTS_TO_RUN:
    smin_series('fig05_mock_smin_series', 'mean', truth=TRUTH, params=DATA_DRIVEN, show_map=SHOW_MAP)

#%% 6a. which no-QSO and b1-only mock chains exist (current root and the earlier one)
ROOTS_TO_SEARCH = [CHAIN_ROOT, CHAIN_ROOT.parent / 'fits_11par_apfix_v2_v3']      # same as 5b; the smax132 root first
CANDIDATES = {'all (slopes)': ('v3', REST), 'all (no slopes)': ('v3ns', REST),
              'no QSO': ('v3', f'mean_joint_noQSO_smin{SMIN}'),
              'b1 only': ('v3ns', f'b1only_mean_joint_smin{SMIN}')}                 # label -> (key, rest); edit a name here if the printout below shows a different one
FOUND = {}                                                                          # label -> [roots where the chain has converged]
for label, (key, rest) in CANDIDATES.items():
    for root in ROOTS_TO_SEARCH:
        p = root / FITS[key] / f'{cname(key, rest)}.status.json'
        if p.exists():
            st = json.load(open(p))
            print(f"{label:16s} {root.name}: {cname(key, rest)}  converged = {st.get('converged')}, smax = {st.get('smax')}")
            if st.get('converged'):
                FOUND.setdefault(label, []).append(root)
    if label not in FOUND:
        print(f'{label:16s} no converged chain: {cname(key, rest)}')
print('\nany mock chain with noQSO or b1only in its name (in case the names differ from the candidates):')
for root in ROOTS_TO_SEARCH:
    for f in sorted(glob.glob(str(root / '*' / '*mean*.status.json'))):
        if 'noQSO' in f or 'b1only' in f:
            print('  ', root.name, Path(f).name[:-len('.status.json')])


#%% 6b. mock triangle: baseline vs the joint fit without the QSO (s_min = 25), solid contours in the QSO colour, c000 truth as markers
TRI_FONTS = globals().get('TRI_FONTS', (11, 16, 14))
QSO_COLOR = next(c for short, _k, c in TRACERS if short == 'QSO')

def pick_root(*labels):
    """First root in which every chain in `labels` has converged (same root for both so that s_max is the same), or None."""
    return next((r for r in ROOTS_TO_SEARCH if all(r in FOUND.get(l, []) for l in labels)), None)

def mcs_in(root, key, rest, label):
    """mcs() of a chain in `root` (fs_common reads fs_common.CHAIN_ROOT and caches by name only, so switch the root and clear the cache)."""
    fsc.CHAIN_ROOT = root
    fsc._cache.clear()
    try:
        return mcs(key, rest, label=label)
    finally:
        fsc.CHAIN_ROOT = CHAIN_ROOT
        fsc._cache.clear()

root = pick_root('all (slopes)', 'no QSO')
if root is None:
    print('6b: no root has both the all-tracer and the no-QSO mock chain converged; see 6a')
else:
    (k0, r0), (k1, r1) = CANDIDATES['all (slopes)'], CANDIDATES['no QSO']
    triangle(f'fig11b_mock_noQSO_{root.name.split("_")[-1]}',
             [item(mcs_in(root, k0, r0, BASE_LABEL if 'BASE_LABEL' in globals() else 'Baseline'), BASE, True, name=cname(k0, r0)),
              item(mcs_in(root, k1, r1, 'No QSO'), QSO_COLOR, False, '-', name=cname(k1, r1))],
             width=8.0, fonts=TRI_FONTS, truth=TRUTH)


#%% 6c. mock triangle: baseline (b1+b2) vs the b1-only joint fit (s_min = 25), black dashed contours, c000 truth as markers
import fs_common as fsc
def pick_root(*labels):
    """First root in which every chain in `labels` has converged (same root for both so that s_max is the same), or None."""
    return next((r for r in ROOTS_TO_SEARCH if all(r in FOUND.get(l, []) for l in labels)), None)

B1_REF = 'all (slopes)'  
               # 'all (slopes)' = compact_v3 baseline; 'all (no slopes)' = compact_v3_noslope, the model the b1-only fits use (like for like)
root = pick_root(B1_REF, 'b1 only')
if root is None:
    
    print('6c: no root has both the reference and the b1-only mock chain converged; see 6a')
else:
    (k0, r0), (k1, r1) = CANDIDATES[B1_REF], CANDIDATES['b1 only']
    triangle(f'fig11c_mock_b1only_{root.name.split("_")[-1]}',
             [item(mcs_in(root, k0, r0, r'Baseline, $b_1+b_2$'), BASE, True, name=cname(k0, r0)),
              item(mcs_in(root, k1, r1, r'$b_1$ only'), 'k', False, '--', name=cname(k1, r1))],
             width=8.0, fonts=TRI_FONTS, truth=TRUTH)
# %%
