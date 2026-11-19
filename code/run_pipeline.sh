#!/bin/bash
# ============================================================
# HBN2 R1-R10 Full Pipeline - One-Click Runner
# ============================================================
set -euo pipefail

JOBS="${JOBS:-12}"
RELEASES="${RELEASES:-all}"
SKIP_PREPROCESS=false
SKIP_FEATURES=false        # 跳过 Phase 2 的全部步骤（含 step12 提取 + step06 主分析）
SKIP_NEW_TASK_FEATURES=false  # 只跳过 step12（symbolSearch/surroundSupp 特征提取）
SKIP_FIGURES=false
ONLY_STEP=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --r1-only) RELEASES="1" ;;
        --releases) RELEASES="$2"; shift ;;
        --jobs) JOBS="$2"; shift ;;
        --skip-preprocess) SKIP_PREPROCESS=true ;;
        --skip-features) SKIP_FEATURES=true ;;
        --skip-new-task-features) SKIP_NEW_TASK_FEATURES=true ;;
        --skip-figures) SKIP_FIGURES=true ;;
        --only-step) ONLY_STEP="$2"; shift ;;
        --dry-run) DRY_RUN=true ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
    shift
done

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$CODE_DIR/.." && pwd)"
cd "$CODE_DIR"
LOG_DIR="$PROJECT_ROOT/results/logs"
mkdir -p "$LOG_DIR"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(timestamp) [$*]"; }

check_errors() {
    local log_file="$1" step_name="$2"
    # 只检测真正致命的异常（Traceback + 异常类型）；logger 的 WARNING/ERROR 文案不算失败
    if grep -qE 'Traceback \(most recent call last\)' "$log_file" \
       && grep -qE '(RuntimeError|ValueError|TypeError|FileNotFoundError|ModuleNotFoundError|OSError|KeyError|IndexError|AttributeError|NameError|ImportError):' "$log_file"; then
        log "  FATAL error detected in $step_name"
        grep -E 'Traceback|Error:' "$log_file" | head -30
        return 1
    fi
    return 0
}

run_step() {
    local step_name="$1" script="$2" args="$3"
    local log_file="$LOG_DIR/${step_name}_$(date +%Y%m%d_%H%M%S).log"

    if $DRY_RUN; then
        log "  [DRY-RUN] $step_name: python $script $args"
        return 0
    fi

    log "  Running $step_name..."
    nohup python "$script" $args > "$log_file" 2>&1 &
    local pid=$!
    log "  PID=$pid  LOG=$log_file"

    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
    wait "$pid" 2>/dev/null && local rc=0 || local rc=$?
    if [[ $rc -eq 0 ]]; then
        log "  $step_name finished OK"
    else
        log "  $step_name exited with code $rc"
        return 1
    fi
    check_errors "$log_file" "$step_name" || return 1
}

echo ""
echo "=== HBN2 Pipeline ==="
echo "  Code: $CODE_DIR | Releases: $RELEASES | Jobs: $JOBS | Dry: $DRY_RUN"
echo ""

if $DRY_RUN; then
    if [[ "$ONLY_STEP" != "" ]]; then
        echo "  Run single: $ONLY_STEP"
    else
        echo "  Full pipeline:"
        echo "    1. step01  Preprocess (all releases)"
        echo "    2. step12  New-task features"
        echo "    3. step06  MSS/MDC (seq6+seq8)"
        echo "    4. step07  MSS statistics"
        echo "    5. step08  MDC descriptive"
        echo "    6. step11  Sex x Age interaction"
        echo "    7. step13  Task gradient"
        echo "    8. step14  ICC stability"
        echo "    9. step09  Figures (main)"
        echo "   10. step10  Figures (supplementary)"
    fi
    exit 0
fi

if [[ "$ONLY_STEP" != "" ]]; then
    case "$ONLY_STEP" in
        step01)  run_step "preprocess" step01_preprocess.py "--task all --releases $RELEASES --jobs $JOBS --overwrite" ;;
        step12)  run_step "newtask_features" step12_extract_newtask_features.py "--task both --releases $RELEASES" ;;
        step06)  run_step "mss_mdc" step06_mss_mdc.py "--seq both --releases $RELEASES" ;;
        step07)  run_step "mss_stats" step07_mss_statistics.py "--releases $RELEASES" ;;
        step08)  run_step "mdc_desc" step08_mdc_descriptive.py "--releases $RELEASES" ;;
        step09)  run_step "figures_main" step09_figures_mss_mdc.py "--releases $RELEASES" ;;
        step10)  run_step "figures_supp" step10_figures_supplementary.py "--releases $RELEASES" ;;
        step11)  run_step "sex_age" step11_sex_age_interaction.py "--releases $RELEASES" ;;
        step13)  run_step "task_gradient" step13_task_gradient.py "--releases $RELEASES" ;;
        step14)  run_step "icc" step14_icc_stability.py "--releases $RELEASES" ;;
        *) echo "Unknown: $ONLY_STEP"; exit 1 ;;
    esac
    exit $?
fi

FAILED=0

echo "[Phase 0] Preflight..."
PREFLIGHT_LOG="$LOG_DIR/preflight_$(date +%Y%m%d_%H%M%S).log"
# 前台直接显示预检查结果（不再丢到日志里）
python outputs/dry_run_r1.py 2>&1 | tee "$PREFLIGHT_LOG"
echo "  Preflight log → $PREFLIGHT_LOG"

if ! $SKIP_PREPROCESS; then
    echo "[Phase 1] Preprocess (all releases, all tasks)..."
    run_step "preprocess" step01_preprocess.py "--task all --releases $RELEASES --jobs $JOBS --overwrite" || FAILED=1
fi

if ! $SKIP_FEATURES; then
    echo "[Phase 2] Feature Extraction..."
    if ! $SKIP_NEW_TASK_FEATURES; then
        run_step "newtask_features" step12_extract_newtask_features.py "--task both --releases $RELEASES" || FAILED=1
    else
        log "  --skip-new-task-features: 跳过 step12（新任务特征提取）"
    fi
    # step06 是核心分析（MSS/MDC/切向量/C_ref），依赖 data/features/ 输入；
    # 它输出到 results/analysis/，是后续 step07-14 的输入，不能跳过
    run_step "mss_mdc" step06_mss_mdc.py "--seq both --releases $RELEASES" || FAILED=1
fi

echo "[Phase 3] Statistical Analysis..."
run_step "mss_stats" step07_mss_statistics.py "--releases $RELEASES" || FAILED=1
run_step "mdc_desc" step08_mdc_descriptive.py "--releases $RELEASES" || FAILED=1
run_step "sex_age" step11_sex_age_interaction.py "--releases $RELEASES" || FAILED=1
run_step "task_gradient" step13_task_gradient.py "--releases $RELEASES" || FAILED=1
run_step "icc" step14_icc_stability.py "--releases $RELEASES" || FAILED=1

if ! $SKIP_FIGURES; then
    echo "[Phase 4] Figures..."
    run_step "figures_main" step09_figures_mss_mdc.py "--releases $RELEASES" || FAILED=1
    run_step "figures_supp" step10_figures_supplementary.py "--releases $RELEASES" || FAILED=1
fi

echo ""
if [[ $FAILED -eq 0 ]]; then
    echo "ALL STEPS COMPLETED SUCCESSFULLY"
else
    echo "SOME STEPS FAILED - check $LOG_DIR"
fi
exit $FAILED