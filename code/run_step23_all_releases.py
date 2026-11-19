"""批量跑 step23 eyes open/closed：逐 release from-raw → 合并。

用法：
    python code/run_step23_all_releases.py seq8
    python code/run_step23_all_releases.py both
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# 路径与并发数可被环境变量覆盖：本机用默认值；工作站导出
# HBN_REVISION_DIR / HBN_JOBS 后同一脚本两端复用。
REV_DIR = Path(os.environ.get("HBN_REVISION_DIR",
                              r"d:\TanHuangWork\HBN2\results\revision0922"))
JOBS = int(os.environ.get("HBN_JOBS", "8"))

SEQ_MAP = {
    "seq6": ("seq6", "seqLearning6target", list(range(1, 10))),
    "seq8": ("seq8", "seqLearning8target", list(range(1, 10))),
}


def run_one_release(seq_label: str, release: int) -> bool:
    out_mss = REV_DIR / f"eyes_stratified_mss_{seq_label}_R{release}.csv"
    out_sum = REV_DIR / f"eyes_stratified_summary_{seq_label}_R{release}.csv"
    # 第二轮修订核验：旧 R*.csv 由 legacy data/features（绝对地板）算出，task 侧
    # 协方差退化 → open/closed 不可用；--force 时无条件重跑。
    if out_mss.exists() and out_sum.exists() and "--force" not in sys.argv:
        print(f"  R{release}  already done — skip")
        return True
    cmd = [
        sys.executable, "step23_eyes_open_closed.py",
        "--seq", seq_label, "--from-raw",
        "--release", str(release), "--jobs", str(JOBS),
    ]
    print(f"  R{release}  → {cmd}")
    proc = subprocess.run(cmd, cwd=str(Path(__file__).parent),
                          capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        print(f"  R{release}  FAILED (rc={proc.returncode})")
        print(proc.stderr[-2000:])
        return False
    # step23 默认输出到带 seq 的文件名（不带 release 后缀），我们需要 rename。
    # 用 replace（覆盖）而非 rename：Windows 上 rename 遇同名目标抛 FileExistsError，
    # 修订重算时旧 legacy _R*.csv 若未清会直接崩掉整个批量。
    default_mss = REV_DIR / f"eyes_stratified_mss_{seq_label}.csv"
    default_sum = REV_DIR / f"eyes_stratified_summary_{seq_label}.csv"
    if default_mss.exists():
        default_mss.replace(out_mss)
    if default_sum.exists():
        default_sum.replace(out_sum)
    return True


def merge(seq_label: str) -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    mss_parts, sum_parts = [], []
    for r in SEQ_MAP[seq_label][2]:
        m = REV_DIR / f"eyes_stratified_mss_{seq_label}_R{r}.csv"
        s = REV_DIR / f"eyes_stratified_summary_{seq_label}_R{r}.csv"
        if m.exists():
            mss_parts.append(pd.read_csv(m))
        if s.exists():
            sum_parts.append(pd.read_csv(s))
    if not mss_parts:
        print(f"[{seq_label}] nothing to merge")
        return
    mss_all = pd.concat(mss_parts, ignore_index=True)
    mss_all = mss_all.sort_values("subject_id").drop_duplicates("subject_id").reset_index(drop=True)
    mss_all.to_csv(REV_DIR / f"eyes_stratified_mss_{seq_label}.csv", index=False)

    # summary 需要重算（因为每 release 独立算的 median/p 值不能简单拼接）
    print(f"[{seq_label}] recomputing summary from merged mss (n={len(mss_all)})")
    from step23_eyes_open_closed import BAND_ORDER, paired_stats, rho_with_pooled, bh_fdr
    srows = []
    pvals = []
    for band in BAND_ORDER:
        diff = mss_all[f"mss_closed_{band}"] - mss_all[f"mss_open_{band}"]
        st = paired_stats(diff.values)
        pvals.append(st["p_wilcoxon"])
        srows.append({
            "band": band,
            "median_open": float(mss_all[f"mss_open_{band}"].median()),
            "median_closed": float(mss_all[f"mss_closed_{band}"].median()),
            **st,
            "rho_open_pooled": rho_with_pooled(mss_all, "open", band),
            "rho_closed_pooled": rho_with_pooled(mss_all, "closed", band),
        })
    pf = bh_fdr(pvals)
    for r, q in zip(srows, pf):
        r["p_fdr"] = float(q)
    summ = pd.DataFrame(srows)
    summ.to_csv(REV_DIR / f"eyes_stratified_summary_{seq_label}.csv", index=False)
    print(summ.to_string(index=False))


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "seq8"
    seq_labels = ["seq6", "seq8"] if which == "both" else [which]
    for seq_label in seq_labels:
        print(f"\n{'='*60}\nRunning {seq_label} across all releases\n{'='*60}")
        for rel in SEQ_MAP[seq_label][2]:
            run_one_release(seq_label, rel)
        merge(seq_label)


if __name__ == "__main__":
    main()
