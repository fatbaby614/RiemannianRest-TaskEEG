# -*- coding: utf-8 -*-
r"""
step30_count_family_tests.py — 枚举全文多重比较族并计算全局 Bonferroni

审稿 P1「多重比较」：正文只说明"按预设族分别校正"，未给出全局校正下
最关键结果（seq8 α 性别差）的稳健性。本脚本从结果文件逐一清点每个族的
实际检验行数，得到可溯源的检验总数 N，并计算 Bonferroni 校正值。

分两层：
  primary  — 预设确证族（H1/H2/H3 + 主要性别差族）
  extended — 追加的稳健性、定位与描述性族（裁剪性别差、年龄交互、
             年龄分层、区域定位、眼态、多频带预测、MDC）

用法：
    python step30_count_family_tests.py
输出：
    results/revision_v3/family_test_counts.csv   每族清单（修订复算 2026-12-09）
    控制台：分层 N、seq8 α 性别差的 Bonferroni q
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd

RESULTS = Path(r"d:\TanHuangWork\HBN2\results")
# 修订复算（2026-12-09，执行清单 2.3）：输出改到 revision_v3；
# 旧 results/analysis 已归档至 archive_superseded_20261120/analysis。
OUT = RESULTS / "revision_v3"


def rows(p: Path, where=None) -> int:
    """统计检验行数；where 用于过滤非检验行（如 _info 辅助行）。"""
    if not p.is_file():
        return 0
    df = pd.read_csv(p)
    if where is not None:
        df = df[where(df)]
    return len(df)


def main() -> None:
    V = RESULTS / "analysis_v2"
    R2 = RESULTS / "revision_v2"
    R3 = RESULTS / "revision_v3"
    R9 = RESULTS / "revision0922"

    # (族名, 层级, 来源文件列表, 行过滤器, 每行检验数 mult)
    # 修订（2026-12-09，执行清单 2.3）：H2 全样本与多频带预测改指 revision_v3
    # 复算输出；眼态混合模型每行含 3 个检验（cond / sex / 交互），mult=3。
    fams: list[tuple[str, str, list[Path], object, int]] = [
        ("H1 age Spearman (5 bands x 2 cohorts)", "primary",
         [R2 / "table2_spearman_ci_seq6.csv", R2 / "table2_spearman_ci_seq8.csv"], None, 1),
        ("H1 age GAM smooth term (5 bands x 2 cohorts)", "primary",
         [V / "mss_age_gam_seq6.csv", V / "mss_age_gam_seq8.csv"], None, 1),
        ("H2 accuracy partial corr, full sample (5 bands x 2 cohorts)", "primary",
         [R3 / "mss_accuracy_partial_seq6.csv", R3 / "mss_accuracy_partial_seq8.csv"], None, 1),
        ("H2 accuracy partial corr, non-zero subsample (5 bands x 2 cohorts)", "primary",
         [R3 / "h2_nonzero_accuracy.csv"], lambda df: df["band"] != "_info", 1),
        ("H3 CBCL partial corr (4 factors x 5 bands x 2 cohorts)", "primary",
         [V / "mss_cbcl_partial_seq6.csv", V / "mss_cbcl_partial_seq8.csv"], None, 1),
        ("H3 ROC permutation (4 factors x 5 bands x 2 cohorts)", "primary",
         [V / "roc_perm_5000perm" / "roc_perm_seq6.csv",
          V / "roc_perm_5000perm" / "roc_perm_seq8.csv"], None, 1),
        ("Sex difference, primary (5 bands x 2 cohorts)", "primary",
         [R2 / "sex_robustness.csv"], None, 1),
        ("Sex difference, 1.5xIQR-trimmed (5 bands x 2 cohorts)", "extended",
         [R2 / "sex_robustness.csv"], None, 1),
        ("Sex x age interaction (5 bands x 2 cohorts)", "extended",
         [V / "sex_age_interaction_seq6.csv", V / "sex_age_interaction_seq8.csv"], None, 1),
        ("Sex difference by age group (seq8 4 groups + seq6 1 group)", "extended",
         [V / "sex_diff_by_agegroup_seq6.csv", V / "sex_diff_by_agegroup_seq8.csv"], None, 1),
        ("Regional MSS sex difference (14 ROIs x 5 bands x 2 cohorts)", "extended",
         [V / "regional_mss_sex_seq6.csv", R2 / "regional_mss_sex_seq8.csv"], None, 1),
        ("MDC permutation null, full cohort (5 bands x 2 cohorts)", "extended",
         [R2 / "mdc_cosine_revised.csv"], lambda df: df["stratum"] == "all", 1),
        ("Eye-state stratified offset, Wilcoxon (5 bands x 2 cohorts)", "extended",
         [R9 / "eyes_stratified_summary_seq6.csv", R9 / "eyes_stratified_summary_seq8.csv"], None, 1),
        ("Eye-state mixed model (5 bands x 2 cohorts; 3 tests per row)", "extended",
         [R9 / "eyes_interaction_mixedlm.csv"], None, 3),
        ("Multiband prediction (5 targets x 2 models x 2 cohorts)", "extended",
         [R3 / "multiband_prediction_seq6.csv", R3 / "multiband_prediction_seq8.csv"], None, 1),
    ]

    recs = []
    for name, tier, files, w, mult in fams:
        n, detail = 0, []
        for f in files:
            k = rows(f, w) * mult
            n += k
            detail.append(f"{f.name}={k}")
        recs.append({"tier": tier, "family": name, "n_tests": n,
                     "sources": "; ".join(detail)})

    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "family_test_counts.csv", index=False)
    print(df.to_string(index=False))

    n_primary = int(df[df.tier == "primary"].n_tests.sum())
    n_all = int(df.n_tests.sum())
    print(f"\nN_primary (pre-specified confirmatory families) = {n_primary}")
    print(f"N_all    (all reported families)                 = {n_all}")
    print(f"Largest single family                           = {int(df.n_tests.max())}")

    # seq8 alpha 性别差：权威源 revision_v2/sex_robustness.csv（正文表 5）
    sr = pd.read_csv(R2 / "sex_robustness.csv")
    row = sr[(sr.cohort == "seq8") & (sr.band == "alpha")].iloc[0]
    p = float(row.p_perm)
    n_perm = 5000
    floor = 1.0 / (n_perm + 1)
    print(f"\nseq8 alpha sex difference: p_perm = {p:.6f} "
          f"(permutation floor 1/{n_perm + 1} = {floor:.6f})")
    print(f"  q_Bonferroni over N_primary = {n_primary}: {p * n_primary:.4f}")
    print(f"  q_Bonferroni over N_all     = {n_all}: {p * n_all:.4f}")


if __name__ == "__main__":
    main()
