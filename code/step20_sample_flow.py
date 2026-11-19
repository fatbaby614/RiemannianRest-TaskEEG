# -*- coding: utf-8 -*-
"""step20_sample_flow.py — 意见8：样本筛选流程图数据重建（审稿修订）

对 seq6 / seq8（以及 RestingState）重建四层漏斗：
  L1 available   : participants.tsv 中任务列 == 'available'（R1–R10 全部 release）
  L2 with_files  : 在 L1 基础上，实际存在 *_eeg.set 与 *_events.tsv（复刻 step01
                   collect_subjects 白名单第 2 条）
  L3 features    : data/features/{task}_features_R{r}.npz 中 subject_ids（= 预处理
                   + 特征提取通过）；分析可用 = Rest ∩ Task 交集（step06 口径）
  L4 audit       : results/analysis/sample_audit_seq{6,8}.csv（最终分析样本）

排除明细：
  - stage = "no_data_files"      : L1 − L2
  - stage = "preprocessing_fail" : L2 − L3∪（任务或 rest 特征缺失，尽量细分）
  - stage = "analysis_drop"      : L3∩ − L4
  排除原因若能在本地 step01 日志（仅 R1 增量批次）中匹配到 EXCLUDED 行则标注，
  否则 reason = "see_workstation_logs"。

对比统计（意见8"排除者 vs 纳入者"）：
  - 年龄：Mann-Whitney U（excluded 合并组 vs included，源数据统一用 participants.tsv
    列 age，并输出 sample_audit 与 participants.tsv 年龄一致性核验）
  - 性别：Fisher 精确检验（M/F 计数）
  - 各频段比较做 BH-FDR 校正后报告 q 值

输出（results/revision0922/）：
  sample_funnel.csv            每任务×每 release 的 L1–L4 计数 + 排除分类计数
  sample_exclusions_seq6.csv   seq6 逐被试排除阶段与属性（age/sex/release）
  sample_exclusions_seq8.csv   seq8 同上
  sample_excl_vs_incl_stats.csv 排除 vs 纳入的年龄/性别对比统计
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    DATA_ROOT, ANALYSIS_DIR, RELEASES, ICA_MAX_VARIANCE_LOSS,
)
from utils import setup_logging  # noqa: E402

logger = setup_logging("step20_sample_flow")

FEATURE_DIR = Path(__file__).resolve().parent.parent / "data" / "features"
REV_DIR = ANALYSIS_DIR.parent / "revision0922"
LOG_DIR = ANALYSIS_DIR.parent / "logs"

REST_TASK = "RestingState"
SEQ6_TASK = "seqLearning6target"
SEQ8_TASK = "seqLearning8target"
ALL_TASKS = [REST_TASK, SEQ6_TASK, SEQ8_TASK]
Releases = list(RELEASES.keys())  # [1..10]  (统一用小写开头命名)


# ── L1/L2：participants.tsv 与文件存在性 ──────────────────────────────────
def load_participants() -> pd.DataFrame:
    """返回列: sid, release, sex, age, avail_rest, avail_seq6, avail_seq8。"""
    rows = []
    for r in Releases:
        rel = DATA_ROOT / f"HBN-Release{r}-{RELEASES[r]['dataset']}"
        pt = rel / "participants.tsv"
        if not pt.exists():
            logger.warning("R%d missing participants.tsv", r)
            continue
        df = pd.read_csv(pt, sep="\t")
        for _, row in df.iterrows():
            rows.append({
                "sid": row["participant_id"],
                "release": r,
                "sex": str(row.get("sex", "")).strip().upper()[:1],
                "age": pd.to_numeric(row.get("age"), errors="coerce")
                       if row.get("age") is not None else np.nan,
                "avail_rest": str(row.get(REST_TASK, "")).lower() == "available",
                "avail_seq6": str(row.get(SEQ6_TASK, "")).lower() == "available",
                "avail_seq8": str(row.get(SEQ8_TASK, "")).lower() == "available",
            })
    return pd.DataFrame(rows)


def has_data_files(rel_root: Path, sid: str, task: str) -> bool:
    """复刻 step01.find_data_files：.set 与 events.tsv 同时存在。"""
    eeg_dir = rel_root / sid / "eeg"
    if not eeg_dir.is_dir():
        return False
    pat = f"{sid}_task-{task}"
    set_ok = evt_ok = False
    for name in eeg_dir.iterdir():
        fn = name.name
        if not fn.startswith(pat):
            continue
        if not set_ok and fn.endswith("eeg.set"):
            set_ok = True
        if not evt_ok and fn.endswith("events.tsv"):
            evt_ok = True
        if set_ok and evt_ok:
            break
    return set_ok and evt_ok


# ── L3：features npz ───────────────────────────────────────────────────────
def load_feature_sids(task: str) -> dict[int, np.ndarray]:
    out = {}
    for r in Releases:
        p = FEATURE_DIR / f"{task}_features_R{r}.npz"
        if p.exists():
            with np.load(p, allow_pickle=True) as z:
                out[r] = np.asarray(z["subject_ids"]).astype(str)
        else:
            out[r] = np.array([], dtype=str)
    return out


def union_sids(by_rel: dict[int, np.ndarray]) -> set[str]:
    s: set[str] = set()
    for arr in by_rel.values():
        s.update(arr.tolist())
    return s


# ── step01 日志中的 EXCLUDED 原因（仅本地可用批次）──────────────────────────
def parse_excluded_reasons() -> dict[str, str]:
    reasons: dict[str, str] = {}
    for log in sorted(LOG_DIR.glob("step01_preprocess_*.log")):
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "EXCLUDED" not in line:
                continue
            if "ICA var loss" in line:
                try:
                    pct = float(line.split("ICA var loss")[1].split("%")[0]) / 100.0
                    reason = f"ICA variance loss {pct:.1%} > {ICA_MAX_VARIANCE_LOSS:.0%}"
                except (ValueError, IndexError):
                    reason = "ICA variance loss"
            elif "bad ratio" in line:
                reason = "bad channel ratio"
            else:
                reason = "excluded"
            sid = line.split("]   ")[-1].split(" —")[0].strip()
            if sid.startswith("sub-"):
                reasons.setdefault(sid, reason)
    return reasons


# ── 主流程 ─────────────────────────────────────────────────────────────────
def main() -> None:
    t0 = time.time()
    REV_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("L1/L2: scanning participants.tsv + data files ...")
    parts = load_participants()
    logger.info("  participants rows: %d", len(parts))

    rel_root = {r: DATA_ROOT / f"HBN-Release{r}-{RELEASES[r]['dataset']}"
                for r in Releases}

    # 对每个 (sid, task) 判断文件存在（仅对 available 者检查）
    col_of = {REST_TASK: "avail_rest", SEQ6_TASK: "avail_seq6", SEQ8_TASK: "avail_seq8"}
    for task in ALL_TASKS:
        flags = np.zeros(len(parts), dtype=bool)
        idx = np.flatnonzero(parts[col_of[task]].to_numpy())
        for k, i in enumerate(idx):
            row = parts.iloc[i]
            flags[i] = has_data_files(rel_root[int(row["release"])], row["sid"], task)
            if k % 200 == 0 and k:
                logger.info("  %s file-check %d/%d", task, k, len(idx))
        parts[f"files_{task}"] = flags
        logger.info("  %s: available=%d, with_files=%d",
                    task, int(idx.size), int(flags.sum()))

    logger.info("L3: loading feature npz subject_ids ...")
    feat = {task: load_feature_sids(task) for task in ALL_TASKS}
    feat_set = {task: union_sids(feat[task]) for task in ALL_TASKS}
    for task in ALL_TASKS:
        logger.info("  %s features union subjects: %d", task, len(feat_set[task]))

    rest_common = {"seq6": feat_set[REST_TASK] & feat_set[SEQ6_TASK],
                   "seq8": feat_set[REST_TASK] & feat_set[SEQ8_TASK]}
    for lab, s in rest_common.items():
        logger.info("  Rest ∩ %s features: %d", lab, len(s))

    audit = {"seq6": pd.read_csv(ANALYSIS_DIR / "sample_audit_seq6.csv"),
             "seq8": pd.read_csv(ANALYSIS_DIR / "sample_audit_seq8.csv")}
    audit_set = {k: set(v["subject_id"].astype(str)) for k, v in audit.items()}

    reasons = parse_excluded_reasons()
    logger.info("  local step01 EXCLUDED reason records: %d", len(reasons))

    # ── 逐被试排除明细 ──────────────────────────────────────────────────
    excl_rows = []
    funnel_rows = []
    for lab, task in (("seq6", SEQ6_TASK), ("seq8", SEQ8_TASK)):
        col = col_of[task]
        cand = parts[parts[col]].copy()
        cand["files_ok"] = cand[f"files_{task}"]
        avail = set(cand["sid"])
        with_files = set(cand.loc[cand["files_ok"], "sid"])
        common = rest_common[lab]
        included = audit_set[lab]

        # 漏斗总量
        funnel_rows.append({"seq": lab, "stage": "L1_available", "n": len(avail)})
        funnel_rows.append({"seq": lab, "stage": "L2_with_data_files", "n": len(with_files)})
        funnel_rows.append({"seq": lab, "stage": "L3_rest_and_task_features",
                            "n": len(common)})
        funnel_rows.append({"seq": lab, "stage": "L4_final_analysis_sample",
                            "n": len(included)})

        for _, row in cand.iterrows():
            sid = row["sid"]
            stage = reason = ""
            if sid not in with_files:
                stage = "no_data_files"
                reason = ".set or events.tsv absent"
            elif sid not in common:
                stage = "preprocessing_or_features"
                miss_t = sid not in feat_set[task]
                miss_r = sid not in feat_set[REST_TASK]
                what = ("task+rest" if (miss_t and miss_r)
                        else "task" if miss_t else "rest")
                reason = reasons.get(sid, "see_workstation_logs") + f" (missing {what} features)"
            elif sid not in included:
                stage = "analysis_drop"
                reason = "dropped at analysis stage (see sample_audit)"
            if stage:
                excl_rows.append({
                    "seq": lab, "sid": sid, "release": int(row["release"]),
                    "sex": row["sex"], "age": row["age"],
                    "stage": stage, "reason": reason,
                })

        # 一致性核验：audit 应 ⊆ common
        stray = included - common
        if stray:
            logger.warning("  %s: %d included subjects not in L3 common set: %s",
                           lab, len(stray), sorted(stray)[:5])

    # ── 按 release 的漏斗 ───────────────────────────────────────────────
    for lab, task in (("seq6", SEQ6_TASK), ("seq8", SEQ8_TASK)):
        col = col_of[task]
        cand = parts[parts[col]]
        for r in Releases:
            rc = cand[cand["release"] == r]
            n1 = len(rc)
            n2 = int(rc[f"files_{task}"].sum())
            if n1 == 0 and n2 == 0:
                continue
            funnel_rows.append({"seq": f"{lab}_R{r}", "stage": "L1_available", "n": n1})
            funnel_rows.append({"seq": f"{lab}_R{r}", "stage": "L2_with_data_files", "n": n2})
    # rest 漏斗（L1/L2 + features）
    for task, lab in ((REST_TASK, "rest"),):
        cand = parts[parts[col_of[task]]]
        funnel_rows.append({"seq": lab, "stage": "L1_available", "n": len(cand)})
        funnel_rows.append({"seq": lab, "stage": "L2_with_data_files",
                            "n": int(cand[f"files_{task}"].sum())})
        funnel_rows.append({"seq": lab, "stage": "L3_features_union",
                            "n": len(feat_set[task])})

    pd.DataFrame(funnel_rows).to_csv(REV_DIR / "sample_funnel.csv", index=False)

    excl_df = pd.DataFrame(excl_rows)
    for lab in ("seq6", "seq8"):
        excl_df[excl_df["seq"] == lab].to_csv(
            REV_DIR / f"sample_exclusions_{lab}.csv", index=False)

    # ── 排除 vs 纳入 统计对比 ───────────────────────────────────────────
    stats_rows = []
    for lab in ("seq6", "seq8"):
        inc = audit[lab].copy()
        inc_ids = set(inc["subject_id"].astype(str))
        inc_meta = parts[parts["sid"].isin(inc_ids)][["sid", "age", "sex"]]
        # 年龄口径一致性核验
        merged = inc.merge(parts[["sid", "age"]].rename(columns={"age": "age_pt"}),
                           left_on="subject_id", right_on="sid", how="inner")
        merged = merged.dropna(subset=["age", "age_pt"])
        dev = (merged["age"] - merged["age_pt"]).abs()
        logger.info("  %s audit.age vs participants.age: n=%d max|dev|=%.4f corr=%.4f",
                    lab, len(merged), float(dev.max()) if len(dev) else -1,
                    float(np.corrcoef(merged["age"], merged["age_pt"])[0, 1])
                    if len(merged) > 2 else float("nan"))

        exc_all = excl_df[excl_df["seq"] == lab]
        for group_name, gdf in (
            ("excluded_any", exc_all),
            ("excluded_preproc_or_features",
             exc_all[exc_all["stage"] == "preprocessing_or_features"]),
            ("excluded_no_files", exc_all[exc_all["stage"] == "no_data_files"]),
        ):
            if len(gdf) < 5:
                continue
            ea = gdf["age"].dropna().to_numpy()
            ia = inc_meta["age"].dropna().to_numpy()
            u, p_age = stats.mannwhitneyu(ea, ia, alternative="two-sided")
            # 效应量：公共语言有效性 CL = P(excl_age < incl_age)
            cl = u / (len(ea) * len(ia))
            ct = gdf["sex"].value_counts()
            ci = inc_meta["sex"].value_counts()
            tab = np.array([[int(ct.get("M", 0)), int(ct.get("F", 0))],
                            [int(ci.get("M", 0)), int(ci.get("F", 0))]])
            if tab.min() >= 0 and tab.sum() > 0:
                try:
                    _, p_sex = stats.fisher_exact(tab)
                except ValueError:
                    p_sex = np.nan
            else:
                p_sex = np.nan
            stats_rows.append({
                "seq": lab, "group": group_name,
                "n_excluded": len(gdf), "n_included": len(inc),
                "age_median_excl": round(float(np.median(ea)), 3),
                "age_median_incl": round(float(np.median(ia)), 3),
                "age_p_mwu": round(float(p_age), 6),
                "age_cl_v_excl_lt_incl": round(float(cl), 3),
                "sex_M_excl": int(tab[0, 0]), "sex_F_excl": int(tab[0, 1]),
                "sex_M_incl": int(tab[1, 0]), "sex_F_incl": int(tab[1, 1]),
                "sex_p_fisher": None if np.isnan(p_sex) else round(float(p_sex), 6),
            })
    sdf = pd.DataFrame(stats_rows)
    if len(sdf):
        from statsmodels.stats.multitest import multipletests
        for c in ("age_p_mwu", "sex_p_fisher"):
            pv = pd.to_numeric(sdf[c], errors="coerce")
            ok = pv.notna()
            q = np.full(len(sdf), np.nan)
            if ok.sum() > 1:
                q[ok.to_numpy()] = multipletests(pv[ok], method="fdr_bh")[1]
            sdf[c.replace("p_", "q_")] = np.round(q, 4)
    sdf.to_csv(REV_DIR / "sample_excl_vs_incl_stats.csv", index=False)

    logger.info("Outputs written to %s", REV_DIR)
    logger.info("Funnel preview:\n%s",
                pd.DataFrame(funnel_rows).to_string(index=False))
    logger.info("Stats preview:\n%s", sdf.to_string(index=False))
    logger.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
