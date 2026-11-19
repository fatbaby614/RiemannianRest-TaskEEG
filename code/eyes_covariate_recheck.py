"""corr-口径 eyes 分层再分析核验：个体内相对差异 + 每条件协变量检验 + 暴露平衡。

输出:
- results/revision_v2/eyes_within_rel_diff.csv
- results/revision_v2/eyes_covariate_recheck_seq{6,8}.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

BASE = 'd:/TanHuangWork/HBN2'
BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


rel_rows, test_frames = [], {}
for seq in ['seq6', 'seq8']:
    e = pd.read_csv(f'{BASE}/results/revision_v2/eyes_stratified_mss_{seq}.csv')
    m = pd.read_csv(f'{BASE}/results/analysis_v2/mss_per_subject_{seq}.csv',
                    usecols=['subject_id', 'age', 'sex']
                    + [f'mss_{b}' for b in BANDS])
    d = e.merge(m, on='subject_id', how='inner')
    n_inc = len(d)
    print(f'== {seq}: included {n_inc}, analysis sample {len(m)}, '
          f'excluded {len(m) - n_inc}')

    # -- pooled 列与主表一致性
    for b in BANDS:
        dev = np.abs(d[f'mss_pooled_{b}'] - d[f'mss_{b}']).max()
        assert dev < 1e-6, (seq, b, dev)

    # -- (a) 个体内 open-closed 相对差异
    for b in BANDS:
        o = d[f'mss_open_{b}'].to_numpy(float)
        c = d[f'mss_closed_{b}'].to_numpy(float)
        rel = 2 * np.abs(o - c) / (o + c)
        rel_rows.append(dict(cohort=seq, band=b,
                             rel_diff_median=np.median(rel),
                             rel_diff_iqr_lo=np.percentile(rel, 25),
                             rel_diff_iqr_hi=np.percentile(rel, 75),
                             pct_gt10=100 * np.mean(rel > 0.10),
                             pct_gt25=100 * np.mean(rel > 0.25)))
    pd.DataFrame(rel_rows).to_csv(
        f'{BASE}/results/revision_v2/eyes_within_rel_diff.csv', index=False)

    # -- 排除者 vs 纳入者年龄平衡
    inc_ids = set(d['subject_id'])
    exc = m[~m['subject_id'].isin(inc_ids)]
    t_age, p_age_exc = stats.ttest_ind(exc['age'], d['age'], equal_var=False)
    print(f'   age balance incl vs excl: '
          f'excl n={len(exc)}, mean_excl={exc["age"].mean():.2f}, '
          f'mean_inc={d["age"].mean():.2f}, Welch p={p_age_exc:.3f}')

    # -- 性别眼态暴露平衡（时长与块数）
    male = d['sex'].eq('M')
    for col in ['dur_open_s', 'dur_closed_s', 'n_open_blocks', 'n_closed_blocks']:
        u, p = stats.mannwhitneyu(d.loc[male, col], d.loc[~male, col])
        med_m, med_f = d.loc[male, col].median(), d.loc[~male, col].median()
        print(f'   exposure {col}: median M={med_m}, F={med_f}, MW p={p:.3f}')

    # -- (b) 每条件 sex / age 检验，家族 = 5 band x 3 condition = 15
    rows = []
    for b in BANDS:
        for cond in ['open', 'closed', 'pooled']:
            v = d[f'mss_{cond}_{b}'].to_numpy(float)
            vm, vf = v[male.to_numpy()], v[~male.to_numpy()]
            u, p_sex = stats.mannwhitneyu(vm, vf, alternative='two-sided')
            delta = 2 * u / (vm.size * vf.size) - 1  # >0 男性大
            rho, p_spr = stats.spearmanr(d['age'].to_numpy(float), v)
            rows.append(dict(cohort=seq, band=b, condition=cond, n=n_inc,
                             med_M=np.median(vm),
                             med_F=np.median(vf), cliffs_delta=delta,
                             p_sex=p_sex, rho_age=rho, p_age=p_spr))
    t = pd.DataFrame(rows)
    t['q_sex'] = bh(t['p_sex'])
    t['q_age'] = bh(t['p_age'])
    t.to_csv(f'{BASE}/results/revision_v2/eyes_covariate_recheck_{seq}.csv',
             index=False)
    test_frames[seq] = t

    cols = ['band', 'condition', 'cliffs_delta', 'p_sex', 'q_sex',
            'rho_age', 'p_age', 'q_age']
    print(t[cols].round(4).to_string(index=False))
    rd = pd.DataFrame([r for r in rel_rows if r['cohort'] == seq])
    print(rd.round(4).to_string(index=False))
