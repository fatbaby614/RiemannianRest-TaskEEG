# run_all.ps1 — Windows 一键启动整个管线
#
# 用法：
#   .\run_all.ps1                  # 全流程
#   .\run_all.ps1 -OnlyStep 1      # 只跑 step01（预处理）
#   .\run_all.ps1 -OnlyStep 6      # 只跑 step06（MSS/MDC）
#   .\run_all.ps1 -SkipPreprocess  # 跳过 step01（默认会跑）
#   .\run_all.ps1 -SkipFeatures    # 跳过 step12（特征提取）
#   .\run_all.ps1 -SkipFigures     # 只跑统计，不出图
#   .\run_all.ps1 -Jobs 12         # 预处理并发数（默认 1）
#   .\run_all.ps1 -Force           # 强制重跑（覆盖）

[CmdletBinding()]
param(
    [int]$OnlyStep = 0,
    [switch]$SkipPreprocess,
    [switch]$SkipFeatures,
    [switch]$SkipFigures,
    [switch]$Force,
    [int]$Jobs = 1
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# 检查 Python
try {
    $python = (Get-Command python -ErrorAction Stop).Source
} catch {
    Write-Error "找不到 python，请先安装 Python 3.10+ 并加入 PATH"
    exit 1
}

$pyArgs = @()
if ($OnlyStep -gt 0) {
    Write-Host "[run_all] 仅跑 step$OnlyStep" -ForegroundColor Yellow
}

# ── Step 01: 预处理 ────────────────────────────────────────────────────────
$runPreprocess = -not $SkipPreprocess -and ($OnlyStep -eq 0 -or $OnlyStep -eq 1)
if ($runPreprocess) {
    Write-Host "`n=== Step 01: Preprocessing R1-R10 (jobs=$Jobs) ===" -ForegroundColor Cyan
    $overwrite = if ($Force) { "--overwrite" } else { "" }
    python step01_preprocess.py --task all --jobs $Jobs $overwrite
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 12: 新任务特征（symbolSearch + surroundSupp） ─────────────────────
$runFeatures = -not $SkipFeatures -and ($OnlyStep -eq 0 -or $OnlyStep -eq 12)
if ($runFeatures) {
    Write-Host "`n=== Step 12: Extract new-task features ===" -ForegroundColor Cyan
    python step12_extract_newtask_features.py --task both
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 06: MSS / MDC ────────────────────────────────────────────────────
$run06 = $OnlyStep -eq 0 -or $OnlyStep -eq 6
if ($run06) {
    Write-Host "`n=== Step 06: MSS / MDC ===" -ForegroundColor Cyan
    python step06_mss_mdc.py --seq both
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 07: 统计 ─────────────────────────────────────────────────────────
$run07 = $OnlyStep -eq 0 -or $OnlyStep -eq 7
if ($run07) {
    Write-Host "`n=== Step 07: MSS statistics ===" -ForegroundColor Cyan
    python step07_mss_statistics.py --seq both
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 08: MDC 描述性 ───────────────────────────────────────────────────
$run08 = $OnlyStep -eq 0 -or $OnlyStep -eq 8
if ($run08) {
    Write-Host "`n=== Step 08: MDC descriptive ===" -ForegroundColor Cyan
    python step08_mdc_descriptive.py --seq both
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 11: Sex × Age 交互 ───────────────────────────────────────────────
$run11 = $OnlyStep -eq 0 -or $OnlyStep -eq 11
if ($run11) {
    Write-Host "`n=== Step 11: Sex × Age interaction ===" -ForegroundColor Cyan
    python step11_sex_age_interaction.py --seq both
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 13: Task Gradient ────────────────────────────────────────────────
$run13 = $OnlyStep -eq 0 -or $OnlyStep -eq 13
if ($run13) {
    Write-Host "`n=== Step 13: Task Gradient ===" -ForegroundColor Cyan
    python step13_task_gradient.py --seq both
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── Step 14: ICC 稳定性 ───────────────────────────────────────────────────
$run14 = $OnlyStep -eq 0 -or $OnlyStep -eq 14
if ($run14) {
    Write-Host "`n=== Step 14: ICC stability ===" -ForegroundColor Cyan
    python step14_icc_stability.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ── 出图 ──────────────────────────────────────────────────────────────────
$runFigures = -not $SkipFigures -and ($OnlyStep -eq 0)
if ($runFigures) {
    Write-Host "`n=== Step 09: Main figures ===" -ForegroundColor Cyan
    python step09_figures_mss_mdc.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "`n=== Step 10: Supplementary figures ===" -ForegroundColor Cyan
    python step10_figures_supplementary.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n✅ All steps done." -ForegroundColor Green