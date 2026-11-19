#!/usr/bin/env bash
# run_all.sh — Linux 工作站一键启动整个管线
#
# 用法：
#   bash run_all.sh                   # 全流程
#   bash run_all.sh --only-step 1    # 只跑 step01（预处理）
#   bash run_all.sh --skip-preprocess # 跳过 step01
#   bash run_all.sh --skip-features  # 跳过 step12
#   bash run_all.sh --skip-figures   # 只跑统计
#   bash run_all.sh --jobs 12        # 预处理并发数
#   bash run_all.sh --force          # 强制重跑

set -e
cd "$(dirname "$0")"

# 默认参数
ONLY_STEP=0
SKIP_PREPROCESS=0
SKIP_FEATURES=0
SKIP_FIGURES=0
JOBS=1
FORCE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only-step)    ONLY_STEP=$2; shift 2 ;;
        --skip-preprocess) SKIP_PREPROCESS=1; shift ;;
        --skip-features) SKIP_FEATURES=1; shift ;;
        --skip-figures)  SKIP_FIGURES=1; shift ;;
        --jobs)          JOBS=$2; shift 2 ;;
        --force)         FORCE="--overwrite"; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PY=python3
if ! command -v $PY &>/dev/null; then
    PY=python
fi

should_run() {
    # should_run STEP_NUMBER  -> 0 表示运行，1 表示跳过
    if [ "$ONLY_STEP" -eq 0 ]; then return 0; fi
    if [ "$ONLY_STEP" -eq "$1" ]; then return 0; fi
    return 1
}

# ── Step 01: 预处理 ────────────────────────────────────────────────────────
if [ "$SKIP_PREPROCESS" -eq 0 ] && should_run 1; then
    echo "=== Step 01: Preprocessing (jobs=$JOBS) ==="
    $PY step01_preprocess.py --task all --jobs $JOBS $FORCE
fi

# ── Step 12: 新任务特征 ───────────────────────────────────────────────────
if [ "$SKIP_FEATURES" -eq 0 ] && should_run 12; then
    echo "=== Step 12: Extract new-task features ==="
    $PY step12_extract_newtask_features.py --task both
fi

# ── Step 06 ────────────────────────────────────────────────────────────────
if should_run 6; then
    echo "=== Step 06: MSS / MDC ==="
    $PY step06_mss_mdc.py --seq both
fi

# ── Step 07 ────────────────────────────────────────────────────────────────
if should_run 7; then
    echo "=== Step 07: MSS statistics ==="
    $PY step07_mss_statistics.py --seq both
fi

# ── Step 08 ────────────────────────────────────────────────────────────────
if should_run 8; then
    echo "=== Step 08: MDC descriptive ==="
    $PY step08_mdc_descriptive.py --seq both
fi

# ── Step 11 ────────────────────────────────────────────────────────────────
if should_run 11; then
    echo "=== Step 11: Sex × Age interaction ==="
    $PY step11_sex_age_interaction.py --seq both
fi

# ── Step 13 ────────────────────────────────────────────────────────────────
if should_run 13; then
    echo "=== Step 13: Task Gradient ==="
    $PY step13_task_gradient.py --seq both
fi

# ── Step 14 ────────────────────────────────────────────────────────────────
if should_run 14; then
    echo "=== Step 14: ICC stability ==="
    $PY step14_icc_stability.py
fi

# ── 出图 ──────────────────────────────────────────────────────────────────
if [ "$SKIP_FIGURES" -eq 0 ] && [ "$ONLY_STEP" -eq 0 ]; then
    echo "=== Step 09: Main figures ==="
    $PY step09_figures_mss_mdc.py
    echo "=== Step 10: Supplementary figures ==="
    $PY step10_figures_supplementary.py
fi

echo "✅ All steps done."