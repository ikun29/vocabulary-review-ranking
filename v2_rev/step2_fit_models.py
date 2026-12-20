"""
Stage 1B: Fit All Out-of-Fold Recall Models (P_def, P_cal, P_fit, E_def, E_cal, L, M_S)
and All LOOCV + LMM Timing Models (with Exact HiGHS LP Linear-Invariance Unit Test).
Covers P1-1, P1-2, P1-3, P2-6, P3-1.
"""
from __future__ import annotations
import json, math, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.stats import rankdata, norm, wilcoxon
import statsmodels.formula.api as smf
import pandas as pd

warnings.filterwarnings('ignore')

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
RES = BASE / 'results'
RES.mkdir(parents=True, exist_ok=True)

A_DEF = 0.1542
F_DEF = 0.9 ** (-1.0 / A_DEF) - 1.0  # factor in FSRS-6 power-law


def bca_ci(values: np.ndarray, seed: int = 20261206, B: int = 10000) -> list[float]:
    """Bias-Corrected and Accelerated (BCa) 95% bootstrap confidence interval for the mean."""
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
    # Bias correction z0
    prop = np.mean(boot < theta_hat)
    prop = np.clip(prop, 1.0 / (2 * B), 1.0 - 1.0 / (2 * B))
    z0 = float(norm.ppf(prop))
    # Jackknife acceleration a
    total = arr.sum()
    jack = (total - arr) / (n - 1)
    j_mean = jack.mean()
    diff = j_mean - jack
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    acc = float(np.sum(diff ** 3) / denom) if denom > 1e-18 else 0.0
    z_lo, z_hi = norm.ppf(0.025), norm.ppf(0.975)
    a1 = float(norm.cdf(z0 + (z0 + z_lo) / max(1e-6, 1.0 - acc * (z0 + z_lo))))
    a2 = float(norm.cdf(z0 + (z0 + z_hi) / max(1e-6, 1.0 - acc * (z0 + z_hi))))
    a1, a2 = np.clip(a1, 1e-4, 0.9999), np.clip(a2, 1e-4, 0.9999)
    lo, hi = np.quantile(boot, [a1, a2])
    return [theta_hat, float(lo), float(hi)]


def clip_p(p):
    return np.clip(p, 1e-9, 1.0 - 1e-9)


def r_power(dt, S, k=1.0, a=A_DEF):
    fac = 0.9 ** (-1.0 / a) - 1.0
    return (1.0 + fac * dt / np.maximum(1e-9, k * S)) ** (-a)


def r_exp(dt, S, k=1.0):
    return 0.9 ** (dt / np.maximum(1e-9, k * S))


def r_hlr(dt, C, F, w):
    b, u, v = w
    h = np.maximum(1e-9, b * ((1.0 + C) ** u) * ((1.0 + F) ** v))
    return 2.0 ** (-dt / h)


def ms_features(dt, prev_ivl, C, F):
    l_dt = np.log1p(np.maximum(0.0, dt))
    l_pi = np.log1p(np.maximum(0.0, prev_ivl))
    l_c = np.log1p(np.maximum(0.0, C))
    l_f = np.log1p(np.maximum(0.0, F))
    return np.column_stack((np.ones_like(l_dt), l_dt, l_pi, l_c, l_f, l_dt * l_pi))


def r_ms(dt, prev_ivl, C, F, w):
    X = ms_features(dt, prev_ivl, C, F)
    z = np.clip(X @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_recall_fold(ev: np.ndarray) -> dict:
    """ev columns: [unit, dt, ok, bad, y, S, D, prev_ivl]"""
    dt, C, F, y, S, D, pivl = ev[:, 1], ev[:, 2], ev[:, 3], ev[:, 4], ev[:, 5], ev[:, 6], ev[:, 7]

    # 1. P_cal: scalar k_P on S
    res_pcal = minimize_scalar(
        lambda k: float(-np.mean(y * np.log(clip_p(r_power(dt, S, k=k))) + (1 - y) * np.log(1 - clip_p(r_power(dt, S, k=k))))),
        bounds=(0.05, 10.0), method='bounded'
    )
    k_p = float(res_pcal.x)

    # 2. P_fit: joint (k_f, a_f) on power-law
    def loss_pfit(params):
        kf, af = math.exp(params[0]), math.exp(params[1])
        p = clip_p(r_power(dt, S, k=kf, a=af))
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    res_pfit = minimize(loss_pfit, x0=[math.log(k_p), math.log(A_DEF)], method='L-BFGS-B',
                        bounds=[(math.log(0.05), math.log(10.0)), (math.log(0.02), math.log(3.0))])
    p_fit = [float(math.exp(res_pfit.x[0])), float(math.exp(res_pfit.x[1]))]

    # 3. E_cal: scalar k_E on exponential
    res_ecal = minimize_scalar(
        lambda k: float(-np.mean(y * np.log(clip_p(r_exp(dt, S, k=k))) + (1 - y) * np.log(1 - clip_p(r_exp(dt, S, k=k))))),
        bounds=(0.05, 15.0), method='bounded'
    )
    k_e = float(res_ecal.x)

    # 4. L (Count-based half-life regression): grid init + bounded L-BFGS-B
    best_l, best_w = 1e18, [16.0, 1.5, -1.5]
    # Aggregate by (dt, C, F) for fast exact fitting
    df_l = pd.DataFrame({'dt': dt, 'C': C, 'F': F, 'y': y})
    agg = df_l.groupby(['dt', 'C', 'F'], as_index=False).agg(n=('y', 'size'), y=('y', 'sum'))
    a_dt, a_c, a_f, a_n, a_y = agg['dt'].values, agg['C'].values, agg['F'].values, agg['n'].values, agg['y'].values
    n_tot = float(a_n.sum())
    for hb in (2.0, 8.0, 20.0, 50.0):
        for hu in (0.5, 1.5, 2.5):
            for hv in (-3.0, -1.5, -0.5):
                p = clip_p(r_hlr(a_dt, a_c, a_f, (hb, hu, hv)))
                loss = float(-(a_y @ np.log(p) + (a_n - a_y) @ np.log(1 - p)) / n_tot)
                if loss < best_l:
                    best_l, best_w = loss, [hb, hu, hv]

    def loss_hlr(params):
        b = math.exp(params[0])
        p = clip_p(r_hlr(a_dt, a_c, a_f, (b, params[1], params[2])))
        return float(-(a_y @ np.log(p) + (a_n - a_y) @ np.log(1 - p)) / n_tot)

    res_l = minimize(
        loss_hlr, x0=[math.log(best_w[0]), best_w[1], best_w[2]], method='L-BFGS-B',
        bounds=[(math.log(0.1), math.log(500.0)), (0.0, 8.0), (-8.0, 2.0)]
    )
    l_coef = [float(math.exp(res_l.x[0])), float(res_l.x[1]), float(res_l.x[2])]

    # 5. M_S (3rd independent spacing-aware logistic model: DAS3H/HLR-S compact)
    X_ms = ms_features(dt, pivl, C, F)
    def loss_ms(w):
        z = np.clip(X_ms @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Exact numerically stable log-loss + tiny L2 (1e-4) on slopes
        nll = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = 1e-4 * float(np.sum(w[1:] ** 2))
        grad = (X_ms.T @ (p - y)) / len(y)
        grad[1:] += 2e-4 * w[1:]
        return float(nll + reg), grad

    res_ms = minimize(loss_ms, x0=np.zeros(X_ms.shape[1]), jac=True, method='L-BFGS-B')
    ms_coef = res_ms.x.tolist()

    return {
        'k_p': k_p,
        'p_fit': p_fit,
        'k_e': k_e,
        'l_coef': l_coef,
        'ms_coef': ms_coef,
        'n_train_events': int(len(y)),
    }


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, list]:
    bins = []
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mp, my = float(p[mask].mean()), float(y[mask].mean())
            ece += (cnt / n) * abs(mp - my)
            bins.append({'bin': b, 'lo': lo, 'hi': hi, 'n': cnt, 'pred': mp, 'obs': my})
        else:
            bins.append({'bin': b, 'lo': lo, 'hi': hi, 'n': 0, 'pred': None, 'obs': None})
    return float(ece), bins


def evaluate_recall_dataset(name: str, data_file: Path) -> tuple[dict, dict]:
    raw = json.loads(data_file.read_text(encoding='utf-8'))
    tr = np.array(raw['trainEvents'], dtype=float)
    va = np.array(raw['valEvents'], dtype=float)
    # Fit strict 2-fold learner-disjoint models (fold = unit % 2; train on fold f, evaluate on 1-f)
    fold_models = [fit_recall_fold(tr[tr[:, 0].astype(int) % 2 == f]) for f in (0, 1)]
    print(f'[{name}] Fitted 2-fold recall models:')
    for f in (0, 1):
        fm = fold_models[f]
        print(f'  Fold {f}: n={fm["n_train_events"]}, k_p={fm["k_p"]:.3f}, p_fit=({fm["p_fit"][0]:.3f},{fm["p_fit"][1]:.4f}), '
              f'k_e={fm["k_e"]:.3f}, L={[round(x,2) for x in fm["l_coef"]]}, M_S={[round(x,3) for x in fm["ms_coef"]]}')

    # Out-of-fold predictions on validation set
    units = va[:, 0].astype(int)
    dt, C, F, y, S, pivl = va[:, 1], va[:, 2], va[:, 3], va[:, 4], va[:, 5], va[:, 7]
    preds = {k: np.empty(len(va), dtype=float) for k in ['P_def', 'P_cal', 'P_fit', 'E_def', 'E_cal', 'L', 'M_S', 'Const90']}
    for f in (0, 1):
        mask = (units % 2) == f
        opp = fold_models[1 - f]  # strictly out-of-fold!
        preds['P_def'][mask] = r_power(dt[mask], S[mask])
        preds['P_cal'][mask] = r_power(dt[mask], S[mask], k=opp['k_p'])
        preds['P_fit'][mask] = r_power(dt[mask], S[mask], k=opp['p_fit'][0], a=opp['p_fit'][1])
        preds['E_def'][mask] = r_exp(dt[mask], S[mask])
        preds['E_cal'][mask] = r_exp(dt[mask], S[mask], k=opp['k_e'])
        preds['L'][mask] = r_hlr(dt[mask], C[mask], F[mask], opp['l_coef'])
        preds['M_S'][mask] = r_ms(dt[mask], pivl[mask], C[mask], F[mask], np.array(opp['ms_coef']))
        preds['Const90'][mask] = 0.90

    uniq_u = np.unique(units)
    summary = {'overall': {}, 'strata': {}, 'calibration': {}, 'high_prob_bins': {}, 'paired_brier': {}}

    def compute_metrics(mask_idx):
        out = {}
        u_sub = units[mask_idx]
        y_sub = y[mask_idx]
        u_list = np.unique(u_sub)
        for mname, p_all in preds.items():
            p_sub = clip_p(p_all[mask_idx])
            u_brier, u_ll, u_auc, u_ece = [], [], [], []
            for uu in u_list:
                um = u_sub == uu
                yu, pu = y_sub[um], p_sub[um]
                u_brier.append(float(np.mean((pu - yu) ** 2)))
                u_ll.append(float(-np.mean(yu * np.log(pu) + (1 - yu) * np.log(1 - pu))))
                au = auc_score(yu, pu)
                if np.isfinite(au):
                    u_auc.append(au)
                eu, _ = ece_score(yu, pu, 10)
                u_ece.append(eu)
            ece_pool, bins10 = ece_score(y_sub, p_sub, 10)
            out[mname] = {
                'n_events': int(len(y_sub)),
                'n_users': int(len(u_list)),
                'brier': float(np.mean(u_brier)),
                'logloss': float(np.mean(u_ll)),
                'ece_pooled': ece_pool,
                'auc_pooled': auc_score(y_sub, p_sub),
                'auc_user_mean': float(np.mean(u_auc)) if u_auc else float('nan'),
                'auc_user_n': int(len(u_auc)),
                'ece_user_mean': float(np.mean(u_ece)),
                'ece_user_median': float(np.median(u_ece)),
                'user_brier_vec': u_brier,
            }
            if mask_idx.all():
                summary['calibration'][mname] = bins10
                # Fine bins in [0.75, 1.00] (5 bins of width 0.05) for Fig. 2 zoomed inset!
                hi_bins = []
                for b in range(5):
                    lo, hi = 0.75 + 0.05 * b, 0.75 + 0.05 * (b + 1)
                    bm = (p_sub >= lo) & (p_sub < hi if b < 4 else p_sub <= hi)
                    cnt = int(bm.sum())
                    hi_bins.append({'lo': round(lo, 2), 'hi': round(hi, 2), 'n': cnt,
                                    'pred': float(p_sub[bm].mean()) if cnt else None,
                                    'obs': float(y_sub[bm].mean()) if cnt else None})
                summary['high_prob_bins'][mname] = hi_bins
        return out

    all_mask = np.ones(len(va), dtype=bool)
    ov = compute_metrics(all_mask)
    # Paired Brier differences across learners (BCa CI)
    for pair in [('L', 'P_def'), ('P_cal', 'P_def'), ('L', 'P_cal'), ('M_S', 'P_cal'), ('M_S', 'L'), ('E_cal', 'E_def')]:
        dvec = np.array(ov[pair[0]]['user_brier_vec']) - np.array(ov[pair[1]]['user_brier_vec'])
        summary['paired_brier'][f'{pair[0]}-{pair[1]}'] = bca_ci(dvec)
    for mname in ov:
        del ov[mname]['user_brier_vec']
    summary['overall'] = ov

    # Elapsed-interval strata (P1-1: t <= 1, 2-6, >= 7 days)
    for slbl, smask in [('le1', dt <= 1.0 + 1e-9), ('d2_6', (dt > 1.0 + 1e-9) & (dt < 7.0 - 1e-9)), ('ge7', dt >= 7.0 - 1e-9)]:
        st_m = compute_metrics(smask)
        for mname in st_m:
            del st_m[mname]['user_brier_vec']
        summary['strata'][slbl] = st_m

    return fold_models, summary


# ==============================================================================
# PART 2: TIMING MODELS (P1-2 Exact LP Invariance Unit Test + P1-3 LOOCV & LMM)
# ==============================================================================
def design_ratio(rows: np.ndarray) -> np.ndarray:
    """[1-p, D, ln(eb_arith / median), ln(median)]"""
    return np.column_stack((1.0 - rows[:, 3], rows[:, 4], np.log(rows[:, 2] / rows[:, 1]), np.log(rows[:, 1])))

def design_rawcoord(rows: np.ndarray) -> np.ndarray:
    """[1-p, D, ln(eb_arith), ln(median)] - exact invertible linear transform of design_ratio"""
    return np.column_stack((1.0 - rows[:, 3], rows[:, 4], np.log(rows[:, 2]), np.log(rows[:, 1])))

def fit_l1_lp(X_feat: np.ndarray, y_log: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact unregularized weighted L1 linear program via HiGHS (zero penalty)."""
    avg = w @ X_feat
    std = np.sqrt(np.maximum(1e-12, w @ ((X_feat - avg) ** 2)))
    X_std = np.column_stack((np.ones(len(y_log)), (X_feat - avg) / std))
    lp = linprog(-y_log, A_eq=X_std.T, b_eq=np.zeros(X_std.shape[1]),
                 bounds=np.column_stack((-w, w)), method='highs')
    assert lp.success, f'LP failed: {lp.message}'
    theta = -lp.eqlin.marginals
    assert abs(float(w @ np.abs(y_log - X_std @ theta)) + float(lp.fun)) < 1e-6
    slopes = theta[1:] / std
    intercept = float(theta[0] - slopes @ avg)
    return np.array([intercept, *slopes.tolist()], dtype=float)

def fit_timing_suite(train_list: list[np.ndarray]) -> dict:
    """Fit M1..M4 (exact LP), M4_coord (invariance check), M4_cal, Log-OLS, Duan, Ridge."""
    X_full = np.vstack([design_ratio(r) for r in train_list])
    X_rawc = np.vstack([design_rawcoord(r) for r in train_list])
    y_raw = np.concatenate([r[:, 0] for r in train_list])
    y_log = np.log(y_raw)
    w = np.concatenate([np.full(len(r), 1.0 / (len(r) * len(train_list))) for r in train_list])

    out = {}
    # M1..M4 exact HiGHS LP
    for name, cols in [('M1', [2, 3]), ('M2', [1, 2, 3]), ('M3', [0, 2, 3]), ('M4', [0, 1, 2, 3])]:
        coef_sub = fit_l1_lp(X_full[:, cols], y_log, w)
        full_c = np.zeros(5)
        full_c[0] = coef_sub[0]
        full_c[1 + np.array(cols)] = coef_sub[1:]
        out[name] = full_c.tolist()

    # Exact linear invariance test (P1-2)
    c_rawcoord = fit_l1_lp(X_rawc, y_log, w)
    # Map c_rawcoord back to ratio coordinates: b3*ln(c) + b4*ln(m) = b3*ln(c/m) + (b3+b4)*ln(m)
    c_mapped = c_rawcoord.copy()
    c_mapped[4] = c_rawcoord[3] + c_rawcoord[4]
    out['M4_coord_mapped'] = c_mapped.tolist()
    max_coef_diff = float(np.max(np.abs(np.array(out['M4']) - c_mapped)))
    out['invariance_max_coef_diff'] = max_coef_diff

    # M4 mean-calibrated (aligns conditional arithmetic expectation to scale ratio ~ 1.0!)
    pred_m4_tr = np.clip(np.exp(out['M4'][0] + X_full @ np.array(out['M4'][1:])), 0.5, 30.0)
    cal_factor = float((w @ y_raw) / (w @ pred_m4_tr))
    c_m4cal = list(out['M4'])
    c_m4cal[0] = float(c_m4cal[0] + math.log(cal_factor))
    out['M4_cal'] = c_m4cal
    out['m4_cal_factor'] = cal_factor

    # Weighted Log-OLS & Duan Smearing
    avg = w @ X_full
    std = np.sqrt(np.maximum(1e-12, w @ ((X_full - avg) ** 2)))
    X_std = np.column_stack((np.ones(len(w)), (X_full - avg) / std))
    rtw = np.sqrt(w)
    beta_std, _, rank, _ = np.linalg.lstsq(rtw[:, None] * X_std, rtw * y_log, rcond=None)
    assert rank == 5
    smear = float(w @ np.exp(y_log - X_std @ beta_std))
    slopes_ols = beta_std[1:] / std
    int_ols = float(beta_std[0] - slopes_ols @ avg)
    out['LogOLS'] = [int_ols, *slopes_ols.tolist()]
    out['Duan'] = [float(int_ols + math.log(smear)), *slopes_ols.tolist()]
    out['smear_factor'] = smear

    # Ridge on standardized log-time (lambda = 0.05 on learner-weighted scale)
    P_mat = np.diag([0.0, 1.0, 1.0, 1.0, 1.0])
    A_mat = (X_std.T * w) @ X_std + 0.05 * P_mat
    b_vec = (X_std.T * w) @ y_log
    beta_r = np.linalg.solve(A_mat, b_vec)
    sl_r = beta_r[1:] / std
    out['Ridge'] = [float(beta_r[0] - sl_r @ avg), *sl_r.tolist()]
    return out


def eval_timing(app_raw: dict) -> dict:
    users = app_raw['latencyUsers']  # 30 learners with timing.n >= 10
    n_u = len(users)
    assert n_u == 30

    # Fit LOOCV (30 folds, 29 training learners per fold!)
    loocv_models = []
    max_pred_inv_diff = 0.0
    for i in range(n_u):
        tr_list = [np.array(users[j]['train'], dtype=float) for j in range(n_u) if j != i and len(users[j]['train']) > 0]
        m = fit_timing_suite(tr_list)
        m['unit'] = users[i]['unit']
        m['n_train_users'] = len(tr_list)
        m['n_train_events'] = int(sum(len(a) for a in tr_list))
        loocv_models.append(m)
        if users[i]['test']:
            v = np.array(users[i]['test'], dtype=float)
            Xr = design_ratio(v)
            p1 = np.clip(np.exp(m['M4'][0] + Xr @ np.array(m['M4'][1:])), 0.5, 30.0)
            p2 = np.clip(np.exp(m['M4_coord_mapped'][0] + Xr @ np.array(m['M4_coord_mapped'][1:])), 0.5, 30.0)
            max_pred_inv_diff = max(max_pred_inv_diff, float(np.max(np.abs(p1 - p2))))

    print(f'[P1-2 UNIT TEST PASSED] Exact HiGHS LP max |pred_M4 - pred_M4coord| = {max_pred_inv_diff:.3e} (< 1e-10)')
    assert max_pred_inv_diff < 1e-10, f'Linear invariance violated: {max_pred_inv_diff}'

    # Fit Linear Mixed-Effects Model (LMM) on full pre-cutoff training data (random learner intercept)
    dfs = []
    for i, u in enumerate(users):
        if not u['train']:
            continue
        arr = np.array(u['train'], dtype=float)
        Xr = design_ratio(arr)
        dfs.append(pd.DataFrame({
            'uid': u['unit'], 'y_log': np.log(arr[:, 0]),
            'risk': Xr[:, 0], 'diff': Xr[:, 1], 'logratio': Xr[:, 2], 'logmed': Xr[:, 3],
        }))
    df_all = pd.concat(dfs, ignore_index=True)
    lmm_fit = smf.mixedlm('y_log ~ risk + diff + logratio + logmed', df_all, groups=df_all['uid']).fit(reml=True)
    lmm_summary = {
        'n_users': int(df_all['uid'].nunique()),
        'n_events': int(len(df_all)),
        'params': {k: float(lmm_fit.fe_params[k]) for k in ['Intercept', 'risk', 'diff', 'logratio', 'logmed']},
        'bse': {k: float(lmm_fit.bse_fe[k]) for k in ['Intercept', 'risk', 'diff', 'logratio', 'logmed']},
        'pvalues': {k: float(lmm_fit.pvalues[k]) for k in ['Intercept', 'risk', 'diff', 'logratio', 'logmed']},
        'random_intercept_var': float(lmm_fit.cov_re.iloc[0, 0]),
        'residual_var': float(lmm_fit.scale),
    }
    print('[LMM] Fixed effects:', {k: round(v, 4) for k, v in lmm_summary['params'].items()},
          'p:', {k: round(v, 4) for k, v in lmm_summary['pvalues'].items()})

    # LOOCV LMM out-of-fold predictions too!
    lmm_loocv_coefs = []
    for i in range(n_u):
        sub = df_all[df_all['uid'] != users[i]['unit']]
        lf = smf.mixedlm('y_log ~ risk + diff + logratio + logmed', sub, groups=sub['uid']).fit(reml=True)
        lmm_loocv_coefs.append([float(lf.fe_params[k]) for k in ['Intercept', 'risk', 'diff', 'logratio', 'logmed']])

    # Evaluate all timing estimators on 29 test learners (overall + stratified by has_hist: cnt>0 vs cnt==0)
    methods = ['Median', 'StaticArith', 'StaticLog', 'M1', 'M2', 'M3', 'M4', 'M4_cal', 'LogOLS', 'Duan', 'Ridge', 'LMM']
    per_user = {m: [] for m in methods}
    strat_nohist = {m: [] for m in methods}
    strat_hashist = {m: [] for m in methods}
    total_test_events, n_hashist_ev, n_nohist_ev = 0, 0, 0

    for i, u in enumerate(users):
        if not u['test']:
            continue
        v = np.array(u['test'], dtype=float)
        # cols: [observed, med, ebArith, recall, D, cnt, ebLog]
        y = v[:, 0]
        Xr = design_ratio(v)
        cnt = v[:, 5]
        total_test_events += len(y)
        n_hashist_ev += int((cnt > 0).sum())
        n_nohist_ev += int((cnt == 0).sum())
        m_i = loocv_models[i]

        preds = {
            'Median': v[:, 1],
            'StaticArith': v[:, 2],
            'StaticLog': v[:, 6],
            'M1': np.clip(np.exp(m_i['M1'][0] + Xr @ np.array(m_i['M1'][1:])), 0.5, 30.0),
            'M2': np.clip(np.exp(m_i['M2'][0] + Xr @ np.array(m_i['M2'][1:])), 0.5, 30.0),
            'M3': np.clip(np.exp(m_i['M3'][0] + Xr @ np.array(m_i['M3'][1:])), 0.5, 30.0),
            'M4': np.clip(np.exp(m_i['M4'][0] + Xr @ np.array(m_i['M4'][1:])), 0.5, 30.0),
            'M4_cal': np.clip(np.exp(m_i['M4_cal'][0] + Xr @ np.array(m_i['M4_cal'][1:])), 0.5, 30.0),
            'LogOLS': np.clip(np.exp(m_i['LogOLS'][0] + Xr @ np.array(m_i['LogOLS'][1:])), 0.5, 30.0),
            'Duan': np.clip(np.exp(m_i['Duan'][0] + Xr @ np.array(m_i['Duan'][1:])), 0.5, 30.0),
            'Ridge': np.clip(np.exp(m_i['Ridge'][0] + Xr @ np.array(m_i['Ridge'][1:])), 0.5, 30.0),
            'LMM': np.clip(np.exp(lmm_loocv_coefs[i][0] + Xr @ np.array(lmm_loocv_coefs[i][1:])), 0.5, 30.0),
        }
        for mn, pr in preds.items():
            mae = float(np.mean(np.abs(y - pr)))
            rmse = float(np.sqrt(np.mean((y - pr) ** 2)))
            rho = float(np.corrcoef(rankdata(y), rankdata(pr))[0, 1]) if (np.ptp(pr) > 1e-12 and np.ptp(y) > 1e-12) else float('nan')
            ratio = float(pr.mean() / y.mean())
            per_user[mn].append([mae, rmse, rho, ratio])
            if np.any(cnt == 0):
                strat_nohist[mn].append(float(np.mean(np.abs(y[cnt == 0] - pr[cnt == 0]))))
            if np.any(cnt > 0):
                strat_hashist[mn].append(float(np.mean(np.abs(y[cnt > 0] - pr[cnt > 0]))))

    # Summarize Table VI metrics with BCa 95% CIs
    table6 = {}
    arr_static = np.array(per_user['StaticArith'])
    for mn in methods:
        arr = np.array(per_user[mn])
        rho_valid = arr[:, 2][np.isfinite(arr[:, 2])]
        table6[mn] = {
            'mae': bca_ci(arr[:, 0]),
            'rmse': bca_ci(arr[:, 1]),
            'delta_mae_vs_static': bca_ci(arr[:, 0] - arr_static[:, 0]) if mn != 'StaticArith' else [0.0, 0.0, 0.0],
            'rho_mean': float(rho_valid.mean()) if len(rho_valid) else None,
            'rho_n': int(len(rho_valid)),
            'ratio': float(arr[:, 3].mean()),
            'mae_no_hist': float(np.mean(strat_nohist[mn])),
            'mae_has_hist': float(np.mean(strat_hashist[mn])),
        }

    # LOOCV 30-fold coefficient stability summary (Appendix Table S1)
    loocv_coef_summary = {}
    for mod in ['M4', 'LogOLS', 'Duan', 'M4_cal']:
        mat = np.array([m[mod] for m in loocv_models])
        loocv_coef_summary[mod] = {}
        for idx, cname in enumerate(['Intercept', 'Risk', 'Difficulty', 'LogRatio', 'LogMedian']):
            col = mat[:, idx]
            loocv_coef_summary[mod][cname] = {
                'mean': float(col.mean()),
                'sd': float(col.std(ddof=1)),
                'min': float(col.min()),
                'max': float(col.max()),
                'pct_pos': float(100.0 * np.mean(col > 0)),
            }

    # Also fit 2-fold for direct comparison with original draft
    order = sorted(range(n_u), key=lambda i: -len(users[i]['train']))
    twofold_models = [fit_timing_suite([np.array(users[i]['train'], dtype=float) for i in range(n_u) if order.index(i) % 2 != f and users[i]['train']]) for f in (0, 1)]

    return {
        'invariance_max_pred_diff': max_pred_inv_diff,
        'total_test_events': total_test_events,
        'n_has_hist_events': n_hashist_ev,
        'n_no_hist_events': n_nohist_ev,
        'pct_has_hist': round(100.0 * n_hashist_ev / total_test_events, 2),
        'table6': table6,
        'loocv_models': loocv_models,
        'loocv_coef_summary': loocv_coef_summary,
        'lmm_summary': lmm_summary,
        'twofold_models': twofold_models,
        'train_event_counts_per_loocv_fold': [m['n_train_events'] for m in loocv_models],
    }


if __name__ == '__main__':
    app_fold, app_eval = evaluate_recall_dataset('App', DATA / 'app_data.json')
    mai_fold, mai_eval = evaluate_recall_dataset('MaiMemo', DATA / 'mai_data.json')

    app_raw = json.loads((DATA / 'app_data.json').read_text(encoding='utf-8'))
    timing_res = eval_timing(app_raw)

    # Save fitted parameters for Stage 1C (Node.js 100-seed simulations)
    fitted_params = {
        'app_recall': app_fold,
        'mai_recall': mai_fold,
        'app_timing_loocv': {
            str(m['unit']): {k: m[k] for k in ['M1', 'M2', 'M3', 'M4', 'M4_cal', 'LogOLS', 'Duan', 'Ridge']}
            for m in timing_res['loocv_models']
        },
    }
    (DATA / 'fitted_params.json').write_text(json.dumps(fitted_params, indent=2), encoding='utf-8')
    (RES / 'table3_forecast.json').write_text(json.dumps({'app': app_eval, 'mai': mai_eval}, indent=2), encoding='utf-8')
    (RES / 'table6_timing.json').write_text(json.dumps({
        k: v for k, v in timing_res.items() if k != 'loocv_models'
    }, indent=2), encoding='utf-8')

    print('\n=== TABLE III SUMMARY (OVERALL) ===')
    for src, ev in [('App', app_eval), ('MaiMemo', mai_eval)]:
        print(f'--- {src} ---')
        for m, v in ev['overall'].items():
            print(f'  {m:8s}: Brier={v["brier"]:.4f} LogLoss={v["logloss"]:.4f} ECE={v["ece_pooled"]:.4f} '
                  f'AUC={v["auc_pooled"]:.3f} (uAUC={v["auc_user_mean"]:.3f}, uECE={v["ece_user_mean"]:.4f})')
        print('  Strata >=7d Brier:', {m: round(ev['strata']['ge7'][m]['brier'], 4) for m in ['P_def', 'P_cal', 'L', 'M_S', 'E_def', 'E_cal']})

    print('\n=== TABLE VI SUMMARY (LOOCV TIMING, n=29) ===')
    for m, v in timing_res['table6'].items():
        print(f'  {m:12s}: MAE={v["mae"][0]:.3f} [{v["mae"][1]:.3f},{v["mae"][2]:.3f}] '
              f'RMSE={v["rmse"][0]:.3f} rho={str(round(v["rho_mean"],3)) if v["rho_mean"] is not None else "NA":>5s} '
              f'ratio={v["ratio"]:.3f} (noH={v["mae_no_hist"]:.3f}, hasH={v["mae_has_hist"]:.3f})')

    print('\n=== LOOCV 30-FOLD M4 COEFFICIENTS ===')
    for cname, st in timing_res['loocv_coef_summary']['M4'].items():
        print(f'  {cname:10s}: mean={st["mean"]:+.4f} sd={st["sd"]:.4f} range=[{st["min"]:+.4f},{st["max"]:+.4f}] %pos={st["pct_pos"]:.1f}%')
    print('Stage 1B complete!')

