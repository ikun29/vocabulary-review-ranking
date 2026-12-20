"""
Stage 1D: Master Statistical Analysis & CSV Export for All 21 Review Items (P0-P3)
Computes BCa 95% CIs, paired d_z, family-wise Holm-adjusted Wilcoxon signed-rank p-values,
interaction J, P1-5 controlled subsampling & cutoff diagnostics, P1-6 new-card sensitivity
& gain decomposition, P2-4 prospective RCT power/sample-size calculation, P3-2 symmetric
PureGain(L) 2x2 closure, and P3-3 learner heterogeneity Spearman analysis.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
from scipy.stats import norm, wilcoxon, spearmanr, rankdata

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
RES = BASE / 'results'


def bca_ci(values: np.ndarray, seed: int = 20261206, B: int = 10000) -> list[float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    assert n >= 2
    theta_hat = float(arr.mean())
    if np.ptp(arr) < 1e-14:
        return [theta_hat, theta_hat, theta_hat]
    rng = np.random.default_rng(seed)
    idx = rng.integers(n, size=(B, n))
    boot = arr[idx].mean(axis=1)
    prop = np.clip(np.mean(boot < theta_hat), 1.0 / (2 * B), 1.0 - 1.0 / (2 * B))
    z0 = float(norm.ppf(prop))
    total = arr.sum()
    jack = (total - arr) / (n - 1)
    j_mean = jack.mean()
    diff = j_mean - jack
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    acc = float(np.sum(diff ** 3) / denom) if denom > 1e-18 else 0.0
    z_lo, z_hi = norm.ppf(0.025), norm.ppf(0.975)
    a1 = np.clip(float(norm.cdf(z0 + (z0 + z_lo) / max(1e-6, 1.0 - acc * (z0 + z_lo)))), 1e-4, 0.9999)
    a2 = np.clip(float(norm.cdf(z0 + (z0 + z_hi) / max(1e-6, 1.0 - acc * (z0 + z_hi)))), 1e-4, 0.9999)
    lo, hi = np.quantile(boot, [a1, a2])
    return [theta_hat, float(lo), float(hi)]


def wilcoxon_p(v: np.ndarray) -> float:
    arr = np.asarray(v, dtype=float)
    nz = arr[np.abs(arr) > 1e-14]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz, method='auto').pvalue)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def summarize_family(family_dict: dict[str, np.ndarray], seed: int = 20261206) -> dict:
    keys = list(family_dict.keys())
    raw_p = [wilcoxon_p(family_dict[k]) for k in keys]
    adj_p = holm_adjust(raw_p)
    out = {}
    for k, rp, hp in zip(keys, raw_p, adj_p):
        v = np.asarray(family_dict[k], dtype=float)
        mean_v, lo, hi = bca_ci(v, seed=seed)
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        dz = float(mean_v / sd) if sd > 1e-14 else 0.0
        out[k] = {
            'n': int(len(v)),
            'mean': mean_v,
            'lo': lo,
            'hi': hi,
            'sd': sd,
            'dz': dz,
            'p_raw': rp,
            'p_holm': hp,
            'pct_pos': float(100.0 * np.mean(v > 0)),
        }
    return out


def analyze_cohort(name: str, sim: dict, raw_data: dict) -> dict:
    b1, b2, b3, b4, b5 = sim['b1'], sim['b2'], sim['b3'], sim['b4'], sim['b5']
    out = {}

    # 1. Table IV: 7 Baselines (PureGain - Comparator) under P_def/P_def Q=20
    um = np.array(b1['userMeans'], dtype=float)  # [nU, 8]
    pols = b1['pols']
    base_fam = {pols[j]: um[:, 0] - um[:, j] for j in range(1, len(pols))}
    out['table4_baselines'] = summarize_family(base_fam)
    out['baseline_scores'] = {
        'pure_mean': float(um[:, 0].mean()),
        'due_mean': float(um[:, 1].mean()),
        'rel_pct_of_due': float(100.0 * (um[:, 0].mean() - um[:, 1].mean()) / um[:, 1].mean()),
        'rel_pct_of_520': float(100.0 * (um[:, 0].mean() - um[:, 1].mean()) / 520.0),
    }

    # Cross-seed Monte Carlo SD (100 seeds vs first 10 seeds, P1-4!)
    scm = np.array(b1['seedCohortMeans'], dtype=float)  # [100, 8]
    diff_due_seeds = scm[:, 0] - scm[:, 1]
    diff_mod_seeds = scm[:, 0] - scm[:, 2]
    out['mc_convergence'] = {
        'sd_due_10seeds': float(diff_due_seeds[:10].std(ddof=1)),
        'sd_due_100seeds': float(diff_due_seeds.std(ddof=1)),
        'se_due_10seeds': float(diff_due_seeds[:10].std(ddof=1) / math.sqrt(10)),
        'se_due_100seeds': float(diff_due_seeds.std(ddof=1) / math.sqrt(100)),
        'sd_mod_10seeds': float(diff_mod_seeds[:10].std(ddof=1)),
        'sd_mod_100seeds': float(diff_mod_seeds.std(ddof=1)),
        'se_mod_10seeds': float(diff_mod_seeds[:10].std(ddof=1) / math.sqrt(10)),
        'se_mod_100seeds': float(diff_mod_seeds.std(ddof=1) / math.sqrt(100)),
    }

    # Per-learner 100-seed BCa intervals (Fig. 4, P1-4!)
    pds = np.array(b1['pureMinusDueBySeed'], dtype=float)  # [nU, 100]
    per_learner = []
    for ui in range(pds.shape[0]):
        m, lo, hi = bca_ci(pds[ui], seed=20261206 + ui, B=5000)
        per_learner.append({'ui': ui, 'mean': m, 'lo': lo, 'hi': hi, 'pos_ci': lo > 0})
    out['fig4_per_learner'] = {
        'n': len(per_learner),
        'n_mean_pos': int(sum(1 for x in per_learner if x['mean'] > 0)),
        'n_ci_above_zero': int(sum(1 for x in per_learner if x['pos_ci'])),
        'learners_sorted': sorted(per_learner, key=lambda x: x['mean']),
    }

    # P1-6 Gain Decomposition (Initial 240 vs New 280 vs Active Pool)
    dec = b1['decomp']
    d_init = np.array([x['pI'] - x['dI'] for x in dec])
    d_new = np.array([x['pN'] - x['dN'] for x in dec])
    d_act = np.array([x['pA'] - x['dA'] for x in dec])
    base_init = float(np.mean([x['dI'] for x in dec]))
    base_new = float(np.mean([x['dN'] for x in dec]))
    base_act = float(np.mean([x['dA'] for x in dec]))
    n_act_mean = float(np.mean([0.5 * (x['nAP'] + x['nAD']) for x in dec]))
    out['p1_6_decomp'] = {
        'init240': {'diff': bca_ci(d_init), 'base_due': base_init, 'rel_pct': float(100.0 * d_init.mean() / base_init)},
        'new280': {'diff': bca_ci(d_new), 'base_due': base_new, 'rel_pct': float(100.0 * d_new.mean() / base_new)},
        'active_pool': {'diff': bca_ci(d_act), 'base_due': base_act, 'mean_n_active': n_act_mean, 'rel_pct': float(100.0 * d_act.mean() / base_act)},
    }

    # P1-7 & P2-7: 14-day Selection Audit & Negative Gain Clipping Rate
    sa = b1['selAudit']
    tot_raw = sum(x['rawTot'] for x in sa)
    neg_raw = sum(x['rawNeg'] for x in sa)
    out['selection_audit'] = {
        'day1_due_pool_mean': float(np.mean([x['d1Pool'] for x in sa])),
        'day1_jaccard_due': float(np.mean([x['jDue'] for x in sa])),
        'day1_jaccard_high': float(np.mean([x['jHigh'] for x in sa])),
        'd14_mean_S_pure': float(np.mean([x['pS14'] for x in sa])),
        'd14_mean_S_due': float(np.mean([x['dS14'] for x in sa])),
        'd14_mean_S_high': float(np.mean([x['hS14'] for x in sa])),
        'd14_mean_P_pure': float(np.mean([x['pP14'] for x in sa])),
        'd14_mean_P_due': float(np.mean([x['dP14'] for x in sa])),
        'd14_mean_P_high': float(np.mean([x['hP14'] for x in sa])),
        'neg_raw_gain_count': int(neg_raw),
        'total_raw_gain_evals': int(tot_raw),
        'neg_raw_gain_pct': float(100.0 * neg_raw / tot_raw) if tot_raw else 0.0,
    }

    # 2. Block 2: Full 6x6 Cross-Model Matrix + Interactions + P3-2 Symmetric PureGain(L)
    mods = b2['models']
    mat_sum = {}
    for g in mods:
        arr = np.array(b2['pureMinusDue'][g], dtype=float)  # [nU, 6]
        mat_sum[g] = {}
        for k_i, sc in enumerate(mods):
            v = arr[:, k_i]
            m, lo, hi = bca_ci(v)
            mat_sum[g][sc] = {'mean': m, 'lo': lo, 'hi': hi, 'pct_pos': float(100.0 * np.mean(v > 0)), 'p_raw': wilcoxon_p(v)}
    out['cross_model_6x6'] = mat_sum

    # High-R vs Pure under E_def/E_def and E_cal/E_cal
    out['e_highr_check'] = {}
    for eg in ('E_def', 'E_cal'):
        arr = np.array(b2['highRMinusPure'][eg], dtype=float)
        idx_e = mods.index(eg)
        out['e_highr_check'][eg] = bca_ci(arr[:, idx_e])

    # Key Switch & Interaction Contrasts (P_def vs L, P_cal vs L, P_cal vs M_S)
    def get_cell(g, s):
        return np.array(b2['pureMinusDue'][g], dtype=float)[:, mods.index(s)]

    sw_fam = {
        'Pdef_PL_minus_PP': get_cell('P_def', 'L') - get_cell('P_def', 'P_def'),
        'Pdef_LP_minus_PP': get_cell('L', 'P_def') - get_cell('P_def', 'P_def'),
        'J_Pdef_L': (get_cell('L', 'L') - get_cell('L', 'P_def')) - (get_cell('P_def', 'L') - get_cell('P_def', 'P_def')),
        'Pcal_PL_minus_PP': get_cell('P_cal', 'L') - get_cell('P_cal', 'P_cal'),
        'Pcal_LP_minus_PP': get_cell('L', 'P_cal') - get_cell('P_cal', 'P_cal'),
        'J_Pcal_L': (get_cell('L', 'L') - get_cell('L', 'P_cal')) - (get_cell('P_cal', 'L') - get_cell('P_cal', 'P_cal')),
        'Pcal_PMS_minus_PP': get_cell('P_cal', 'M_S') - get_cell('P_cal', 'P_cal'),
        'J_Pcal_MS': (get_cell('M_S', 'M_S') - get_cell('M_S', 'P_cal')) - (get_cell('P_cal', 'M_S') - get_cell('P_cal', 'P_cal')),
    }
    out['model_switches'] = summarize_family(sw_fam)

    # P3-2 Symmetric 2x2: PureGain(P), PureGain(P_cal), PureGain(L) vs Earliest Due
    sym_out = {}
    for g in ('P_def', 'P_cal', 'L', 'M_S'):
        sym_out[g] = {}
        arr_pl = np.array(b2['sym2x2'][g]['pureL_minus_due'], dtype=float)
        arr_ppc = np.array(b2['sym2x2'][g]['purePcal_minus_due'], dtype=float)
        arr_pp = np.array(b2['pureMinusDue'][g], dtype=float)
        for s in ('P_def', 'P_cal', 'L', 'M_S'):
            si = mods.index(s)
            sym_out[g][s] = {
                'PureGainP_vs_Due': bca_ci(arr_pp[:, si]),
                'PureGainPcal_vs_Due': bca_ci(arr_ppc[:, si]),
                'PureGainL_vs_Due': bca_ci(arr_pl[:, si]),
                'PureGainL_vs_PureGainP': bca_ci(arr_pl[:, si] - arr_pp[:, si]),
            }
    out['p3_2_symmetric'] = sym_out

    # 3. Block 3: Horizon x Pause 4x3 Matrix (Full BCa CIs + Holm p, P2-2!)
    hp_fam = {}
    for H in (1, 3, 7, 14):
        arr = np.array(b3['H' + str(H)], dtype=float)  # [nU, 3]
        for pi, pause in enumerate((3, 7, 14)):
            hp_fam[f'H{H}_p{pause}'] = arr[:, pi]
    out['table5_horizon_pause'] = summarize_family(hp_fam)

    h14_vs_h7 = {}
    arr14 = np.array(b3['H14'], dtype=float)
    arr7 = np.array(b3['H7'], dtype=float)
    for pi, pause in enumerate((3, 7, 14)):
        h14_vs_h7[f'p{pause}'] = arr14[:, pi] - arr7[:, pi]
    out['h14_minus_h7'] = summarize_family(h14_vs_h7)

    # 4. Block 4: Threshold-varying AND Controlled Fixed-Cohort Deck Subsampling (P1-5!)
    out['quota_threshold'] = {}
    for k, obj in b4['threshold'].items():
        v = np.array(obj['diffs'], dtype=float)
        out['quota_threshold'][k] = {
            'n': obj['n'], 'ci': bca_ci(v), 'p_raw': wilcoxon_p(v),
            'cleared_frac_pct': float(100.0 * np.mean(obj['clearedFrac'])),
        }
    out['quota_controlled'] = {}
    for k, obj in b4['controlled'].items():
        v = np.array(obj['diffs'], dtype=float)
        out['quota_controlled'][k] = {
            'n': obj['n'], 'ci': bca_ci(v), 'p_raw': wilcoxon_p(v),
            'cleared_frac_pct': float(100.0 * np.mean(obj['clearedFrac'])),
        }
    # Cutoff diagnostics across 100 / 200 / 240 thresholds (solving 200/60 > 240/60 paradox!)
    out['cutoff_diagnostics'] = {}
    for th in ('100', '200', '240'):
        rows = raw_data['cutoffStats'][th]
        out['cutoff_diagnostics'][th] = {
            'n': len(rows),
            'mean_active_days': float(np.mean([r['aDays'] for r in rows])),
            'mean_total_pool': float(np.mean([r['totalPool'] for r in rows])),
            'mean_due_day1': float(np.mean([r['dueDay1'] for r in rows])),
            'mean_S': float(np.mean([r['meanS'] for r in rows])),
            'mean_due_S': float(np.mean([r['meanDueS'] for r in rows if r['meanDueS'] is not None])),
            'mean_overdue': float(np.mean([r['meanOverdue'] for r in rows if r['meanOverdue'] is not None])),
            'mean_pre_acc': float(np.mean([r['preAcc'] for r in rows if r['preAcc'] is not None])),
        }

    # 5. Block 5: New-Card Injection Sensitivity (0 / 5 / 20, P1-6!)
    out['new_card_sensitivity'] = {}
    scs4 = ['P_def', 'P_cal', 'L', 'M_S']
    for nw in ('nw0', 'nw5', 'nw20'):
        out['new_card_sensitivity'][nw] = {}
        for gen in ('P_def', 'P_cal', 'L'):
            arr = np.array(b5[nw][gen], dtype=float)
            out['new_card_sensitivity'][nw][gen] = {
                sc: bca_ci(arr[:, idx]) for idx, sc in enumerate(scs4)
            }

    # 6. P3-3 Learner Heterogeneity & Beneficiary Profiling!
    y_gain = um[:, 0] - um[:, 1]  # learner-level PureGain - Earliest Due (P_def/P_def)
    cs240 = raw_data['cutoffStats']['240']
    feats = {
        'day1_due_backlog': np.array([r['dueDay1'] for r in cs240], dtype=float),
        'mean_init_S': np.array([r['meanS'] for r in cs240], dtype=float),
        'mean_due_S': np.array([r['meanDueS'] if r['meanDueS'] is not None else np.nan for r in cs240], dtype=float),
        'pre_accuracy': np.array([r['preAcc'] for r in cs240], dtype=float),
        'active_days_at_cut': np.array([r['aDays'] for r in cs240], dtype=float),
        'mean_overdue': np.array([r['meanOverdue'] if r['meanOverdue'] is not None else np.nan for r in cs240], dtype=float),
    }
    het_keys = list(feats.keys())
    het_p, het_res = [], {}
    for fk in het_keys:
        fv = feats[fk]
        mask = np.isfinite(fv) & np.isfinite(y_gain)
        rho, pv = spearmanr(fv[mask], y_gain[mask])
        het_p.append(float(pv))
        het_res[fk] = {'rho': float(rho), 'p_raw': float(pv), 'n': int(mask.sum())}
    for fk, hp in zip(het_keys, holm_adjust(het_p)):
        het_res[fk]['p_holm'] = hp

    # Stratified beneficiary tertiles by Day-1 due backlog & pre-accuracy
    backlog_v = feats['day1_due_backlog']
    acc_v = feats['pre_accuracy']
    b_q = np.quantile(backlog_v, [1 / 3, 2 / 3])
    a_q = np.quantile(acc_v, [1 / 3, 2 / 3])
    het_res['backlog_tertiles'] = {
        'cutoffs': [float(b_q[0]), float(b_q[1])],
        'low': bca_ci(y_gain[backlog_v <= b_q[0]]),
        'mid': bca_ci(y_gain[(backlog_v > b_q[0]) & (backlog_v <= b_q[1])]),
        'high': bca_ci(y_gain[backlog_v > b_q[1]]),
    }
    het_res['acc_tertiles'] = {
        'cutoffs': [float(a_q[0]), float(a_q[1])],
        'low': bca_ci(y_gain[acc_v <= a_q[0]]),
        'mid': bca_ci(y_gain[(acc_v > a_q[0]) & (acc_v <= a_q[1])]),
        'high': bca_ci(y_gain[acc_v > a_q[1]]),
    }
    out['p3_3_heterogeneity'] = het_res

    # 7. P2-4 Prospective Human RCT Power & Sample Size Analysis (alpha=0.05 two-sided, 80% power)
    # Using observed delta (~1.71 / 1.59 items) and learner SDs:
    # (a) Between-learner SD of baseline endpoint score V_PP(Due) for two-arm parallel RCT
    # (b) Within-learner paired SD of difference for crossover/within-learner design
    sd_between = float(um[:, 1].std(ddof=1))
    sd_paired = float(y_gain.std(ddof=1))
    delta_obs = float(y_gain.mean())
    z_a, z_b = norm.ppf(0.975), norm.ppf(0.80)
    # Two-arm parallel RCT per arm: n_arm = 2 * ((z_a + z_b) * sd_between / delta)^2
    n_parallel_arm = int(math.ceil(2.0 * (((z_a + z_b) * sd_between / delta_obs) ** 2)))
    # Paired / within-learner split-deck RCT: n_paired = ((z_a + z_b) * sd_paired / delta)^2
    n_paired_sim = int(math.ceil((((z_a + z_b) * sd_paired / delta_obs) ** 2)))
    # Realistic human delayed-test binary outcome noise on 520-card test: Var(Binomial sum) <= 520 * 0.18 * 0.82 = 76.75 -> SD_bin ~ 8.76 items!
    # For split-deck 260 vs 260 cards per learner: additional binary test SD = sqrt(2 * 260 * 0.15 * 0.85) ~ 8.15 items
    # For full 520-card parallel arms: total SD = sqrt(sd_between^2 + 520 * p*(1-p))
    p_bar = float(um[:, 1].mean() / 520.0)
    var_bin = 520.0 * p_bar * (1.0 - p_bar)
    sd_parallel_noisy = math.sqrt(sd_between ** 2 + var_bin)
    n_parallel_noisy_arm = int(math.ceil(2.0 * (((z_a + z_b) * sd_parallel_noisy / delta_obs) ** 2)))
    sd_paired_noisy = math.sqrt(sd_paired ** 2 + 2.0 * var_bin)
    n_paired_noisy = int(math.ceil((((z_a + z_b) * sd_paired_noisy / delta_obs) ** 2)))
    out['p2_4_rct_power'] = {
        'delta_items': delta_obs,
        'sd_between_expected': sd_between,
        'sd_paired_expected': sd_paired,
        'p_bar': p_bar,
        'sd_binary_test_noise': math.sqrt(var_bin),
        'n_parallel_per_arm_noiseless': n_parallel_arm,
        'n_parallel_total_noiseless': 2 * n_parallel_arm,
        'n_parallel_per_arm_with_binary_test': n_parallel_noisy_arm,
        'n_parallel_total_with_binary_test': 2 * n_parallel_noisy_arm,
        'n_paired_with_binary_test': n_paired_noisy,
    }
    return out


def analyze_timing_sim(tsim: dict) -> dict:
    b6, b7 = tsim['b6'], tsim['b7']
    out = {'fixed_budget': {}, 'stochastic_60s': {}, 'ablation_8rule': {}, 'nw60s': {}}

    # Block 6: Fixed-cost budgets 30..300 s/day
    pols6 = b6['pols']  # ['pure-sec', 'static-log', 'M4', 'LogOLS', 'pure', 'due']
    idx_sr, idx_due = pols6.index('pure-sec'), pols6.index('due')
    fix_fam = {}
    for lim in b6['limits']:
        arr = np.array(b6['data']['t' + str(lim)], dtype=float)  # [30, 6, 3]
        fix_fam['t' + str(lim)] = arr[:, idx_sr, 0] - arr[:, idx_due, 0]
    fix_tests = summarize_family(fix_fam)
    for lim in b6['limits']:
        arr = np.array(b6['data']['t' + str(lim)], dtype=float)
        out['fixed_budget']['t' + str(lim)] = {
            'sr_minus_due': fix_tests['t' + str(lim)],
            'sr_reviews_total': float(arr[:, idx_sr, 1].mean()),
            'due_reviews_total': float(arr[:, idx_due, 1].mean()),
            'sr_reviews_day': float(arr[:, idx_sr, 1].mean() / 14.0),
            'due_reviews_day': float(arr[:, idx_due, 1].mean() / 14.0),
            'sr_util_pct': float(100.0 * arr[:, idx_sr, 2].mean() / (14.0 * lim)),
            'due_util_pct': float(100.0 * arr[:, idx_due, 2].mean() / (14.0 * lim)),
            'm4_minus_sr': bca_ci(arr[:, pols6.index('M4'), 0] - arr[:, idx_sr, 0]),
            'logols_minus_sr': bca_ci(arr[:, pols6.index('LogOLS'), 0] - arr[:, idx_sr, 0]),
            'staticlog_minus_sr': bca_ci(arr[:, pols6.index('static-log'), 0] - arr[:, idx_sr, 0]),
        }

    # Block 7: Stochastic 60s stress tests (4 cost centers x M4 & LogOLS x free/4-rule/2-rule)
    for cc in b7['centers']:
        fam_m4 = {}
        fam_ols = {}
        raw_m4_free = np.array(b7['twoRuleM4'][cc]['free'], dtype=float)
        raw_m4_2 = np.array(b7['twoRuleM4'][cc]['matched'], dtype=float)
        raw_m4_4 = np.array(b7['fourRuleM4'][cc]['matched'], dtype=float)
        raw_ols_free = np.array(b7['twoRuleLogOLS'][cc]['free'], dtype=float)
        raw_ols_2 = np.array(b7['twoRuleLogOLS'][cc]['matched'], dtype=float)
        raw_ols_4 = np.array(b7['fourRuleLogOLS'][cc]['matched'], dtype=float)

        fam_m4['free'] = raw_m4_free[:, 0, 0] - raw_m4_free[:, 1, 0]
        fam_m4['four'] = raw_m4_4[:, 0, 0] - raw_m4_4[:, 1, 0]
        fam_m4['two'] = raw_m4_2[:, 0, 0] - raw_m4_2[:, 1, 0]

        fam_ols['free'] = raw_ols_free[:, 0, 0] - raw_ols_free[:, 1, 0]
        fam_ols['four'] = raw_ols_4[:, 0, 0] - raw_ols_4[:, 1, 0]
        fam_ols['two'] = raw_ols_2[:, 0, 0] - raw_ols_2[:, 1, 0]

        # Joint 6-contrast Holm family per center (3 M4 + 3 LogOLS) AND 3-contrast per estimator
        tm4 = summarize_family(fam_m4)
        tols = summarize_family(fam_ols)
        for lbl, raw_a, dst in [('free', raw_m4_free, tm4), ('four', raw_m4_4, tm4), ('two', raw_m4_2, tm4)]:
            dst[lbl]['state_reviews'] = float(raw_a[:, 0, 1].mean())
            dst[lbl]['static_reviews'] = float(raw_a[:, 1, 1].mean())
        for lbl, raw_a, dst in [('free', raw_ols_free, tols), ('four', raw_ols_4, tols), ('two', raw_ols_2, tols)]:
            dst[lbl]['state_reviews'] = float(raw_a[:, 0, 1].mean())
            dst[lbl]['static_reviews'] = float(raw_a[:, 1, 1].mean())

        out['stochastic_60s'][cc] = {'M4_vs_Static': tm4, 'LogOLS_vs_Static': tols}

        # 8-rule ablation (matched & unmatched) relative to Static Rate (index 0)
        pols8 = b7['eightRule'][cc]['pols']
        for mode in ('matched', 'free'):
            arr8 = np.array(b7['eightRule'][cc][mode], dtype=float)  # [30, 9, 2]
            fam8 = {pols8[j]: arr8[:, j, 0] - arr8[:, 0, 0] for j in range(1, len(pols8))}
            if mode == 'matched':
                fam8['M4_minus_M2'] = arr8[:, pols8.index('M4'), 0] - arr8[:, pols8.index('M2'), 0]
                fam8['M4_minus_M3'] = arr8[:, pols8.index('M4'), 0] - arr8[:, pols8.index('M3'), 0]
            res8 = summarize_family(fam8)
            out['ablation_8rule'][f'{cc}_{mode}'] = {
                'mean_reviews': {pols8[j]: float(arr8[:, j, 1].mean()) for j in range(len(pols8))},
                'contrasts': res8,
            }

    # 60s new-card sensitivity
    for nw in ('nw0', 'nw5'):
        rf = np.array(b7['nwSensitivity60s'][nw]['free'], dtype=float)
        rm = np.array(b7['nwSensitivity60s'][nw]['matched'], dtype=float)
        out['nw60s'][nw] = {
            'free': {**summarize_family({'d': rf[:, 0, 0] - rf[:, 1, 0]})['d'], 'st_rev': float(rf[:, 0, 1].mean()), 'eb_rev': float(rf[:, 1, 1].mean())},
            'matched': {**summarize_family({'d': rm[:, 0, 0] - rm[:, 1, 0]})['d'], 'rev': float(rm[:, 0, 1].mean())},
        }
    return out


if __name__ == '__main__':
    app_sim = json.loads((RES / 'sim_app_100.json').read_text(encoding='utf-8'))
    mai_sim = json.loads((RES / 'sim_mai_100.json').read_text(encoding='utf-8'))
    tim_sim = json.loads((RES / 'sim_timing_100.json').read_text(encoding='utf-8'))
    app_raw = json.loads((DATA / 'app_data.json').read_text(encoding='utf-8'))
    mai_raw = json.loads((DATA / 'mai_data.json').read_text(encoding='utf-8'))

    master = {
        'app': analyze_cohort('App', app_sim, app_raw),
        'mai': analyze_cohort('MaiMemo', mai_sim, mai_raw),
        'timing_sim': analyze_timing_sim(tim_sim),
    }
    (RES / 'master_stats.json').write_text(json.dumps(master, indent=2), encoding='utf-8')

    # Print crisp verification digest of ALL key findings
    for cname in ('app', 'mai'):
        c = master[cname]
        print(f'\n================ {cname.upper()} (100 SEEDS, BCa CI) ================')
        print('P/P Q=20 vs Due:', c['table4_baselines']['due'])
        print('All 7 baselines:', {k: f"{v['mean']:+.2f} [{v['lo']:.2f},{v['hi']:.2f}] dz={v['dz']:.2f} p={v['p_holm']:.4g}" for k, v in c['table4_baselines'].items()})
        print('MC SE reduction (10->100 seeds) Due:', round(c['mc_convergence']['se_due_10seeds'], 3), '->', round(c['mc_convergence']['se_due_100seeds'], 3),
              'Mod:', round(c['mc_convergence']['se_mod_10seeds'], 3), '->', round(c['mc_convergence']['se_mod_100seeds'], 3))
        print('Fig4 CI>0:', c['fig4_per_learner']['n_ci_above_zero'], '/', c['fig4_per_learner']['n'])
        print('Decomp:', {k: [round(x, 2) for x in v['diff']] for k, v in c['p1_6_decomp'].items()})
        print('Sel14 & G<0 clip%:', {k: round(v, 3) if isinstance(v, float) else v for k, v in c['selection_audit'].items()})
        print('Cross-Model Key Cells (PureGain(P) - Due):')
        for g in ('P_def', 'P_cal', 'L', 'E_def', 'E_cal', 'M_S'):
            row_s = '  '.join(f"{s}:{c['cross_model_6x6'][g][s]['mean']:+.2f}" for s in ('P_def', 'P_cal', 'L', 'E_def', 'E_cal', 'M_S'))
            print(f'  Gen {g:5s} | {row_s}')
        print('Symmetric P3-2 (PureGain(L) vs Due):',
              {f'{g}/{s}': round(c['p3_2_symmetric'][g][s]['PureGainL_vs_Due'][0], 2) for g in ('P_def', 'P_cal', 'L', 'M_S') for s in ('P_def', 'P_cal', 'L', 'M_S') if g in ('P_cal', 'L') and s in ('P_cal', 'L', 'M_S')})
        print('Controlled Fixed-Cohort Q=60:', {k: [round(x, 2) for x in v['ci']] for k, v in c['quota_controlled'].items() if k.endswith('_60')})
        print('Controlled Fixed-Cohort Q=20:', {k: [round(x, 2) for x in v['ci']] for k, v in c['quota_controlled'].items() if k.endswith('_20')})
        print('Threshold Q=60:', {k: ([round(x, 2) for x in v['ci']], round(v['cleared_frac_pct'], 1)) for k, v in c['quota_threshold'].items() if k.endswith('_60')})
        print('New-card 0/5/20 (P_cal/P_cal vs P_cal/L):', {nw: (round(c['new_card_sensitivity'][nw]['P_cal']['P_cal'][0], 2), round(c['new_card_sensitivity'][nw]['P_cal']['L'][0], 2)) for nw in ('nw0', 'nw5', 'nw20')})
        print('Heterogeneity P3-3:', {k: (round(v['rho'], 3), round(v['p_holm'], 4)) for k, v in c['p3_3_heterogeneity'].items() if isinstance(v, dict) and 'rho' in v})
        print('RCT Power P2-4:', c['p2_4_rct_power'])

    print('\n================ APP TIMING 60s (100 SEEDS, LOOCV) ================')
    ts = master['timing_sim']
    for cc in ('Duan', 'M4_cal', 'M4', 'static'):
        print(f'Center={cc}:')
        for mod in ('M4_vs_Static', 'LogOLS_vs_Static'):
            st = ts['stochastic_60s'][cc][mod]
            print(f"  {mod:16s} | free:{st['free']['mean']:+.2f} [{st['free']['lo']:.2f},{st['free']['hi']:.2f}] (p={st['free']['p_holm']:.4f}, rev {st['free']['state_reviews']:.1f}/{st['free']['static_reviews']:.1f}) | "
                  f"4-rule:{st['four']['mean']:+.2f} [{st['four']['lo']:.2f},{st['four']['hi']:.2f}] (p={st['four']['p_holm']:.4f}) | "
                  f"2-rule:{st['two']['mean']:+.2f} [{st['two']['lo']:.2f},{st['two']['hi']:.2f}] (p={st['two']['p_holm']:.4f})")
    print('Ablation Duan_matched (8-rule):')
    for k, v in ts['ablation_8rule']['Duan_matched']['contrasts'].items():
        print(f"  {k:12s}: {v['mean']:+.3f} [{v['lo']:.3f},{v['hi']:.3f}] p_holm={v['p_holm']:.4g}")
    print('Stage 1D Master Analysis COMPLETE!')

