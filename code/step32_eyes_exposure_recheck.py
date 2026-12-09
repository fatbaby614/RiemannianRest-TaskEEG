# -*- coding: utf-8 -*-
r"""
step32_eyes_exposure_recheck.py — 眼态暴露时长与单例复核（执行清单 2.7）

  (1) 暴露时长达标统计：以 revision0922/eyes_effective_duration_audit.csv 为源，
      按队列统计两条件有效时长均 ≥60 s 的人数/比例/范围，列出未达标者；
      → revision_v3/eyes_exposure_adequacy.csv（含逐被试 ok60 标记）
  (2) 单例剔除复核：seq6 唯一的 6 睁眼块被试 sub-NDARXG670HFE 剔除后，
      按 run_step23_all_releases.merge 的同一实现重算 seq6 眼态汇总
      → revision_v3/eyes_stratified_summary_seq6_excl_DARXG670HFE.csv
  (3) 该被试静息事件序列核查：逐块 onset/duration/类型，末块结束时刻 vs
      事件最大结束时刻（录音长度代理），打印序列并写
      → revision_v3/events_NDARXG670HFE_rest_blocks.csv

用法：python step32_eyes_exposure_recheck.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATA_ROOT, RELEASES
from utils import setup_logging

logger = setup_logging("step32_eyes_exposure")

RESULTS = Path(r"d:\TanHuangWork\HBN2\results")
R3 = RESULTS / "revision_v3"
R9 = RESULTS / "revision0922"

SID = "sub-NDARXG670HFE"


def adequacy() -> None:
    df = pd.read_csv(R9 / "eyes_effective_duration_audit.csv")
    df["ok60"] = (df["dur_open_effective_s"] >= 60) & (df["dur_closed_effective_s"] >= 60)
    summ = (df.groupby("seq")
              .agg(n=("subject_id", "size"), n_ok=("ok60", "sum"),
                   eff_open_min=("dur_open_effective_s", "min"),
                   eff_open_med=("dur_open_effective_s", "median"),
                   eff_open_max=("dur_open_effective_s", "max"),
                   eff_closed_min=("dur_closed_effective_s", "min"),
                   eff_closed_med=("dur_closed_effective_s", "median"),
                   eff_closed_max=("dur_closed_effective_s", "max")))
    summ["pct_ok"] = (100 * summ["n_ok"] / summ["n"]).round(1)
    R3.mkdir(parents=True, exist_ok=True)
    df.to_csv(R3 / "eyes_exposure_adequacy.csv", index=False)
    logger.info("[1] 暴露时长达标（两条件有效时长均 ≥60 s）:\n" + summ.to_string())
    bad = df[~df["ok60"]]
    logger.info("    未达标被试:\n" + (bad.to_string(index=False) if len(bad) else "    （无）"))
    one = df[df["subject_id"] == SID]
    logger.info("    目标单例:\n" + one.to_string(index=False))


def excl_subject_recheck() -> None:
    mss = pd.read_csv(R9 / "eyes_stratified_mss_seq6.csv")
    n0 = len(mss)
    mss2 = mss[mss["subject_id"] != SID].reset_index(drop=True)
    logger.info(f"[2] seq6 眼态剔除复核: n={n0} → n={len(mss2)}（剔除 {SID}）")
    from step23_eyes_open_closed import BAND_ORDER, paired_stats, rho_with_pooled, bh_fdr
    srows, pvals = [], []
    for band in BAND_ORDER:
        diff = mss2[f"mss_closed_{band}"] - mss2[f"mss_open_{band}"]
        st = paired_stats(diff.values)
        pvals.append(st["p_wilcoxon"])
        srows.append({"band": band,
                      "median_open": float(mss2[f"mss_open_{band}"].median()),
                      "median_closed": float(mss2[f"mss_closed_{band}"].median()),
                      **st,
                      "rho_open_pooled": rho_with_pooled(mss2, "open", band),
                      "rho_closed_pooled": rho_with_pooled(mss2, "closed", band)})
    for r, q in zip(srows, bh_fdr(pvals)):
        r["p_fdr"] = float(q)
    new = pd.DataFrame(srows)
    new.to_csv(R3 / "eyes_stratified_summary_seq6_excl_DARXG670HFE.csv", index=False)
    logger.info("    剔除后汇总:\n" + new.to_string(index=False))
    old = pd.read_csv(R9 / "eyes_stratified_summary_seq6.csv")
    logger.info("    原版对照（n=380）:\n" + old.to_string(index=False))


def events_check() -> None:
    aud = pd.read_csv(R9 / "eyes_effective_duration_audit.csv")
    rel = int(aud.loc[aud["subject_id"] == SID, "release"].iloc[0])
    ev = (DATA_ROOT / f"HBN-Release{rel}-{RELEASES[rel]['dataset']}" / SID / "eeg"
          / f"{SID}_task-RestingState_events.tsv")
    if not ev.is_file():
        logger.warning(f"[3] 未找到事件文件：{ev}")
        return
    df = pd.read_csv(ev, sep="\t")
    logger.info(f"[3] 事件文件: {ev}（release {rel}），columns={list(df.columns)}")
    # 修订（2026-12-09）：该 release 的 events.tsv 无 trial_type/duration 有效值，
    # 类型列用 value（instructed_toOpenEyes/instructed_toCloseEyes/resting_start/
    # boundary），块时长改用相邻 onset 差（末块终点 = boundary onset）。
    logger.info("    value 取值分布:\n" + df["value"].value_counts().to_string())
    lab = {"instructed_toOpenEyes": "open", "instructed_toCloseEyes": "closed"}
    bnd = df.loc[df["value"] == "boundary", "onset"]
    b_end = float(bnd.iloc[0]) if len(bnd) else float("nan")
    ends = list(df["onset"].values[1:]) + [b_end if pd.notna(b_end) else float("nan")]
    rows = []
    for i, r in df.iterrows():
        v = str(r["value"])
        end_i = float(ends[i])
        rows.append({"onset": float(r["onset"]), "event": v,
                     "type": lab.get(v, v),
                     "block_end_s": end_i if pd.notna(end_i) else float("nan"),
                     "block_dur_s": (end_i - float(r["onset"])) if pd.notna(end_i) else float("nan")})
    bd = pd.DataFrame(rows)
    bd.to_csv(R3 / "events_NDARXG670HFE_rest_blocks.csv", index=False)
    logger.info("    事件序列（块终点 = 下一事件 onset，末块 = boundary）:\n"
                + bd.to_string(index=False))
    n_open_rest = int(((bd["event"] == "instructed_toOpenEyes")
                       & (bd["onset"] > float(df.loc[df["value"] == "resting_start", "onset"].iloc[0]))).sum())
    n_open_all = int((bd["type"] == "open").sum())
    n_closed = int((bd["type"] == "closed").sum())
    last_eye = bd[bd["type"].isin(["open", "closed"])].iloc[-1]
    logger.info(f"    open 事件共 {n_open_all} 个（resting_start 后 {n_open_rest} 个，"
                f"含 onset=0 的初始指示），closed {n_closed} 个；"
                f"末眼态块: type={last_eye['type']}, onset={last_eye['onset']:.1f}s, "
                f"dur={last_eye['block_dur_s']:.1f}s（被 boundary 截断）；"
                f"boundary={b_end:.1f}s，审计表 dur_record_s="
                f"{float(aud.loc[aud['subject_id'] == SID, 'dur_record_s'].iloc[0]):.1f}s")


if __name__ == "__main__":
    adequacy()
    excl_subject_recheck()
    events_check()
