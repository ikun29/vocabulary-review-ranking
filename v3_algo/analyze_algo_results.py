"""
v3_algo Stage 2: Exact 10,000-resample BCa Bootstrap & Holm Analysis for:
  - Algorithm A (Cross-Model Robust Intraday Ranking: EnsGain, MinimaxGain, GeoMeanGain, LCBGain)
    across 3x3 calibrated generators x scorers + worst-case gain & worst-case regret vs Earliest Due!
  - Algorithm B (Power-Damped Cost-Aware Ranking: g_i / c_i^gamma, gamma in {0, 0.25, 0.50, 0.75, 1.0})
    tracing the complete Quantity-Quality Pareto Frontier under Duan, M4_cal, and Static 60-s clocks!
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import bootstrap, wilcoxon

V3 = Path(__file__).resolve().parent
RES = V3 / 'results'

RNG = np.random.default_rng(20261218)

def bca_ci(arr):
    x = np.asarray(arr, dtype=float)
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    dz = mu / sd if sd > 1e-12 else 0.0
    if np.allclose(x, x[0]):
        lo = hi = mu
    else:
        res = bootstrap((x,), np.mean, n_resamples=10000, method='BCa', random_state=RNG)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    p_raw = 1.0 if np.allclose(x, 0.0) else float(wilcoxon(x, alternative='two-sided').pvalue)
    return {'mean': mu, 'lo': lo, 'hi': hi, 'sd': sd, 'dz': dz, 'p_raw': p_raw}

def holm_adjust(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, max(prev, p * (m - idx)))
        adj[k] = val
        prev = val
    return adj

def analyze_algoA(raw_list, label):
    pols = ['pureP', 'purePcal', 'pureL', 'pureMS', 'ens', 'minimax', 'geomean', 'lcb05', 'lcb10',
            'norm_ens', 'norm_minimax', 'norm_lcb05', 'rank_ens', 'rank_minimax', 'norm_pm']
    gens = ['P_cal', 'L', 'M_S']
    scorers = ['P_cal', 'L', 'M_S', 'E_cal']
    core3 = ['P_cal', 'L', 'M_S']

    out = {'n': len(raw_list), 'vs_due': {}, 'summary': {}, 'decomp_vs_due': {}}
    for pol in pols:
        out['vs_due'][pol] = {}
        for g in gens:
            out['vs_due'][pol][g] = {}
            for s in scorers:
                diffs = [u['scores'][g][pol][s] - u['scores'][g]['due'][s] for u in raw_list]
                out['vs_due'][pol][g][s] = bca_ci(diffs)

    # Worst-case metrics across the 3x3 core space (gens x core3 scorers = 9 environments)
    # and across the 3 self-consistent diagonal environments (P_cal/P_cal, L/L, M_S/M_S)
    # and across the 3 fixed-P_cal rescoring judges (P_cal/P_cal, P_cal/L, P_cal/M_S)
    best_by_cell = {}
    for g in gens:
        for s in core3:
            # best cohort mean among all policies including due (0.0)
            best_by_cell[(g, s)] = max(0.0, max(out['vs_due'][p][g][s]['mean'] for p in pols))

    for pol in pols + ['due']:
        cells9 = []
        diag3 = []
        pcal_rescore3 = []
        regrets9 = []
        for g in gens:
            for s in core3:
                val = 0.0 if pol == 'due' else out['vs_due'][pol][g][s]['mean']
                cells9.append((f'{g}/{s}', val))
                regrets9.append((f'{g}/{s}', best_by_cell[(g, s)] - val))
                if g == s:
                    diag3.append((f'{g}/{s}', val))
                if g == 'P_cal':
                    pcal_rescore3.append((f'{g}/{s}', val))
        worst_cell, worst_val = min(cells9, key=lambda kv: kv[1])
        mean9 = float(np.mean([v for _, v in cells9]))
        min_diag_cell, min_diag = min(diag3, key=lambda kv: kv[1])
        min_pcal_cell, min_pcal = min(pcal_rescore3, key=lambda kv: kv[1])
        max_reg_cell, max_reg = max(regrets9, key=lambda kv: kv[1])
        pos_count = sum(1 for _, v in cells9 if v > 0)
        out['summary'][pol] = {
            'mean_9env': mean9,
            'worst_9env': worst_val, 'worst_9env_cell': worst_cell,
            'min_diag3': min_diag, 'min_diag3_cell': min_diag_cell,
            'min_pcal3': min_pcal, 'min_pcal3_cell': min_pcal_cell,
            'max_regret_9env': max_reg, 'max_regret_cell': max_reg_cell,
            'pos_env_count': pos_count,
        }

    # Decomp vs due under P_cal/P_cal
    for pol in ('pureP', 'pureL', 'ens', 'minimax', 'lcb05', 'norm_ens', 'norm_minimax', 'rank_ens', 'rank_minimax', 'norm_pm'):
        if pol in raw_list[0]['decomp']:
            di = [u['decomp'][pol]['init'] - u['decomp']['due']['init'] for u in raw_list]
            dn = [u['decomp'][pol]['new'] - u['decomp']['due']['new'] for u in raw_list]
            out['decomp_vs_due'][pol] = {'init': bca_ci(di), 'new': bca_ci(dn)}

    # Print crisp summary table
    print(f'\n================ ALGORITHM A SUMMARY ({label}, n={len(raw_list)}) ================')
    hdr = f'{"Policy":<10} {"P/P":>7} {"P/L":>7} {"P/MS":>7} {"L/L":>7} {"MS/MS":>7} | {"Mean9":>6} {"Worst9":>7} {"MaxReg":>7} {"Pos/9":>5}'
    print(hdr)
    print('-' * len(hdr))
    for pol in ['due'] + pols:
        def gv(g, s): return 0.0 if pol == 'due' else out['vs_due'][pol][g][s]['mean']
        sm = out['summary'][pol]
        print(f'{pol:<10} {gv("P_cal","P_cal"):+7.2f} {gv("P_cal","L"):+7.2f} {gv("P_cal","M_S"):+7.2f} '
              f'{gv("L","L"):+7.2f} {gv("M_S","M_S"):+7.2f} | {sm["mean_9env"]:+6.2f} {sm["worst_9env"]:+7.2f} '
              f'{sm["max_regret_9env"]:7.2f} {sm["pos_env_count"]:>2}/9')
    return out

def analyze_algoB(raw_list):
    gammas = [0, 25, 50, 75, 100]
    centers = ['Duan', 'M4_cal', 'static']
    ests = ['M4', 'LogOLS']
    out = {'n': len(raw_list), 'pareto': {}}

    print(f'\n================ ALGORITHM B (DampedRate g_i/c_i^gamma, n={len(raw_list)}) ================')
    for cc in centers:
        out['pareto'][cc] = {}
        ref_revs = float(np.mean([u['free'][cc]['static_ref']['reviews'] for u in raw_list]))
        ref_d = float(np.mean([u['free'][cc]['static_ref']['meanD'] for u in raw_list]))
        for est in ests:
            out['pareto'][cc][est] = {}
            p_free_map, p_match_map = {}, {}
            for gi in gammas:
                gk = f'g{gi}'
                d_free = [u['free'][cc][est][gk]['score'] - u['free'][cc]['static_ref']['score'] for u in raw_list]
                d_match = [u['matched'][cc][est][gk]['est_score'] - u['matched'][cc][est][gk]['ref_score'] for u in raw_list]
                f_ci = bca_ci(d_free)
                m_ci = bca_ci(d_match)
                f_ci['reviews'] = float(np.mean([u['free'][cc][est][gk]['reviews'] for u in raw_list]))
                f_ci['delta_reviews'] = f_ci['reviews'] - ref_revs
                f_ci['meanD'] = float(np.mean([u['free'][cc][est][gk]['meanD'] for u in raw_list]))
                f_ci['delta_meanD'] = f_ci['meanD'] - ref_d
                m_ci['reviews'] = float(np.mean([u['matched'][cc][est][gk]['reviews'] for u in raw_list]))
                m_ci['delta_meanD'] = float(np.mean([u['matched'][cc][est][gk]['est_meanD'] - u['matched'][cc][est][gk]['ref_meanD'] for u in raw_list]))
                out['pareto'][cc][est][gk] = {'free': f_ci, 'matched': m_ci}
                p_free_map[gk] = f_ci['p_raw']
                p_match_map[gk] = m_ci['p_raw']
            pf_h = holm_adjust(p_free_map)
            pm_h = holm_adjust(p_match_map)
            for gi in gammas:
                gk = f'g{gi}'
                out['pareto'][cc][est][gk]['free']['p_holm'] = pf_h[gk]
                out['pareto'][cc][est][gk]['matched']['p_holm'] = pm_h[gk]

            print(f'\n--- Clock: {cc} | Estimator: {est} (Static ref rev={ref_revs:.1f}, meanD={ref_d:.2f}) ---')
            print(f'{"gamma":>5} | {"Free Diff [95% BCa CI]":>24} {"p_H":>7} {"dRev":>6} {"dD":>6} | {"Matched Diff [95% BCa CI]":>25} {"p_H":>7}')
            for gi in gammas:
                gk = f'g{gi}'
                f = out['pareto'][cc][est][gk]['free']
                m = out['pareto'][cc][est][gk]['matched']
                print(f'{gi/100:5.2f} | {f["mean"]:+6.2f} [{f["lo"]:+5.2f}, {f["hi"]:+5.2f}] {f["p_holm"]:7.4f} {f["delta_reviews"]:+6.1f} {f["delta_meanD"]:+6.2f} | '
                      f'{m["mean"]:+6.2f} [{m["lo"]:+5.2f}, {m["hi"]:+5.2f}] {m["p_holm"]:7.4f}')
    return out

if __name__ == '__main__':
    appA = json.loads((RES / 'algoA_app_100.json').read_text(encoding='utf-8'))
    maiA = json.loads((RES / 'algoA_mai_100.json').read_text(encoding='utf-8'))
    appB = json.loads((RES / 'algoB_damped_100.json').read_text(encoding='utf-8'))

    res = {
        'algoA_app': analyze_algoA(appA, 'Application'),
        'algoA_mai': analyze_algoA(maiA, 'MaiMemo'),
        'algoB_damped': analyze_algoB(appB),
    }
    (RES / 'algo_master_stats.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('\nSaved v3_algo/results/algo_master_stats.json successfully!')

