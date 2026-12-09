# -*- coding: utf-8 -*-
r"""
config.py — HBN-课题2 项目配置（2026-08-25 完全重写版）

目标期刊：Human Brain Mapping

设计原则：
1. **不依赖任何外部项目**——所有路径独立配置，避免跨机器迁移出错
2. **跨平台**：Windows 本机 (E:\datasets\HBN, D:\TanHuangWork\HBN2) +
   Linux 工作站 (/mnt/data1/home/tanhuang/...)
4. **环境变量优先级最高**：HBN_DATA_ROOT / HBN_PREPROC_DIR / HBN_FEATURE_DIR
5. **路径默认值不互相推导**——每个路径独立判断，避免循环依赖

环境变量覆盖（推荐用法）：
    Windows:   $env:HBN_DATA_ROOT = 'E:\datasets\HBN'
    Linux:     export HBN_DATA_ROOT=/mnt/data1/home/tanhuang/datasets/HBN
"""
import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────

# 1) HBN 原始 BIDS 数据根目录（包含 HBN-Release1-ds005505/ 等 10 个子目录）
_env_root = os.environ.get("HBN_DATA_ROOT")
if _env_root:
    DATA_ROOT = Path(_env_root)
elif os.name == "nt":  # Windows 本机
    DATA_ROOT = Path(r"E:\datasets\HBN")
else:                   # Linux 工作站
    DATA_ROOT = Path("/mnt/data1/home/tanhuang/datasets/HBN")

# 2) 预处理后 fif 输出目录
#    注意：放在数据目录下（与原 BIDS 同级），便于备份
_env_preproc = os.environ.get("HBN_PREPROC_DIR")
if _env_preproc:
    PREPROC_DIR = Path(_env_preproc)
elif os.name == "nt":
    PREPROC_DIR = Path(r"E:\datasets\HBN\results\preprocessed")
else:
    PREPROC_DIR = Path("/mnt/data1/home/tanhuang/datasets/HBN/results/preprocessed")

# 3) 特征 npz 目录
_env_feat = os.environ.get("HBN_FEATURE_DIR")
if _env_feat:
    FEATURE_DIR = Path(_env_feat)
elif os.name == "nt":
    # 权威口径：features_nofloor（无绝对地板，μV²）。
    # data/features 是 legacy 版（绝对地板 1e-7 V²，特征值被 clip 至 ~2e-7、
    # κ≈1.0 近各向同性），仅供伪影复现，不得作为任何主/修订分析的数据源。
    FEATURE_DIR = Path(r"D:\TanHuangWork\HBN2\data\features_nofloor")
else:
    FEATURE_DIR = Path("/mnt/data1/home/tanhuang/code/EEG_code/HBN2/data/features_nofloor")

# ── Project root（自动推导）─────────────────────────────────────────────────
CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent

# ── Output directories ──────────────────────────────────────────────────────
# 全部输出统一在 results/ 下，按子目录区分用途
RESULTS_DIR = PROJECT_ROOT / "results"
# 权威口径：analysis_v2（corr 修正）。旧 results/analysis 已归档至
# results/archive_superseded_20261120/，不得再作为默认读写位置——此前默认
# 指向过期目录，曾导致图件 Spearman 与正文 Table 1 矛盾（另见 step27 注释）。
ANALYSIS_DIR = RESULTS_DIR / "analysis_v2"
_env_an = os.environ.get("HBN_ANALYSIS_DIR")
if _env_an:
    ANALYSIS_DIR = Path(_env_an)
LOG_DIR = RESULTS_DIR / "logs"
FIGURE_DIR = RESULTS_DIR / "figures"           # 草稿图（探索性）
PAPER_FIG_DIR = RESULTS_DIR / "paper_figures"  # 论文用图（最终）
DATA_DIR = RESULTS_DIR / "data"                # 中间数据（若需）

# ── 矩阵口径（审稿第二轮 N1）────────────────────────────────────────────
# covmats 的度量口径，决定 MSS/MDC 的科学含义：
#   "corr"      相关矩阵 D^{-1/2} C D^{-1/2} —— 逐通道去尺度。
#               MSS 只反映连接结构的变化，与总功率无关（主分析口径）。
#   "tracenorm" trace 归一化协方差 —— 只去掉全局功率，保留通道相对功率。
#   "nofloor"   原始协方差 + 相对地板（保留部分功率成分）。
#   "legacy"    原管线：绝对地板 1e-7 V²（κ≈1.00–1.01，AIRD 退化为
#               对数功率比）—— 仅作对照，不用于主分析。
MATRIX_FLAVOR = os.environ.get("HBN_MATRIX_FLAVOR", "corr")
REL_FLOOR = float(os.environ.get("HBN_REL_FLOOR", "1e-10"))

# ── Multi-Release Configuration (R1–R10) ───────────────────────────────────
# 与 HBN 官方 release notes 同步
RELEASES = {
    1:  {"dataset": "ds005505", "n_subjects": 136},
    2:  {"dataset": "ds005506", "n_subjects": 150},
    3:  {"dataset": "ds005507", "n_subjects": 184},
    4:  {"dataset": "ds005508", "n_subjects": 324},
    5:  {"dataset": "ds005509", "n_subjects": 330},
    6:  {"dataset": "ds005510", "n_subjects": 135},
    7:  {"dataset": "ds005511", "n_subjects": 381},
    8:  {"dataset": "ds005512", "n_subjects": 257},
    9:  {"dataset": "ds005514", "n_subjects": 295},
    10: {"dataset": "ds005515", "n_subjects": 533},
}
RELEASES_TO_PROCESS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# R10 has no seqLearning tasks → excluded from task analysis
RELEASES_WITH_TASK = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# ── EEG parameters ──────────────────────────────────────────────────────────
SFREQ = 500
LINE_FREQ = 60
N_CHANNELS = 128
REFERENCE = "Cz"
REREFERENCE = "average"
MONTAGE = "GSN-HydroCel-128"
CHANNEL_NAMES = [f"E{i}" for i in range(1, 129)]

EOG_PROXY_CHANNELS = ["E8", "E14", "E17", "E21", "E25",
                      "E125", "E126", "E127", "E128"]

# ── Preprocessing constants ────────────────────────────────────────────────
BANDPASS_LOW = 0.5
BANDPASS_HIGH = 45.0
NOTCH_FREQ = 60.0

ICA_N_COMPONENTS = 30
ICA_METHOD = "fastica"
ICA_RANDOM_STATE = 42
ICA_MAX_VARIANCE_LOSS = 0.40

BAD_CH_STD_FACTOR = 5.0
BAD_CH_CORR_THRESHOLD = 0.05
MAX_BAD_CH_RATIO = 0.30

# ── Frequency bands ─────────────────────────────────────────────────────────
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]
PRIORITY_BANDS = ["theta", "alpha"]

# ── Task names ──────────────────────────────────────────────────────────────
REST_TASK = "RestingState"
SEQ6_TASK = "seqLearning6target"
SEQ8_TASK = "seqLearning8target"
SYMBOL_TASK = "symbolSearch"
SURROUND_TASK = "surroundSupp"

# ── CBCL factor names ──────────────────────────────────────────────────────
CBCL_VARS = ["p_factor", "attention", "internalizing", "externalizing"]

# ── MSS / MDC parameters ───────────────────────────────────────────────────
MSS_PERCENTILE_ZSCORE = True
MDC_AGE_GROUPS = ["5-8", "9-12", "13-16", "17-21"]
MDC_N_AGE_BINS = 12
MDC_BANDWIDTH = 1.5

# ── Statistical thresholds ─────────────────────────────────────────────────
ALPHA = 0.05
N_PERMUTATIONS = 5_000
N_BOOTSTRAP = 2_000
RISK_PERCENTILE_HIGH = 75
RISK_PERCENTILE_LOW = 25
RANDOM_STATE = 42

# ── Age groups ─────────────────────────────────────────────────────────────
AGE_GROUPS = {
    "5-8":   (5, 9),
    "9-12":  (9, 13),
    "13-16": (13, 17),
    "17-21": (17, 22),
}

# ── Figure parameters ──────────────────────────────────────────────────────
FIG_DPI = 300
FIGSIZE_SINGLE = (3.35, 2.5)
FIGSIZE_DOUBLE = (6.69, 2.5)

# ── Startup diagnostics ─────────────────────────────────────────────────────
def startup_check(verbose: bool = False) -> None:
    """打印路径与目录存在性，便于排查。不会 raise。"""
    if not verbose:
        # 静默模式只确保目录存在
        for d in (RESULTS_DIR, ANALYSIS_DIR, LOG_DIR, FIGURE_DIR, PAPER_FIG_DIR,
                  DATA_DIR):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        return
    print(f"[config] DATA_ROOT    = {DATA_ROOT}  (exists={DATA_ROOT.exists()})")
    print(f"[config] PREPROC_DIR  = {PREPROC_DIR}")
    print(f"[config] FEATURE_DIR  = {FEATURE_DIR}  (exists={FEATURE_DIR.exists()})")
    print(f"[config] PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"[config] OS           = {'Windows' if os.name == 'nt' else 'Linux'}")
    # 自动创建输出目录
    for d in (RESULTS_DIR, ANALYSIS_DIR, LOG_DIR, FIGURE_DIR, PAPER_FIG_DIR,
              DATA_DIR, PREPROC_DIR):
        d.mkdir(parents=True, exist_ok=True)


# 模块加载时自动确保输出目录存在（无需显式调用 startup_check()）
startup_check(verbose=False)


if __name__ == "__main__":
    startup_check()