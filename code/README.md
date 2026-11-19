# HBN-课题2 代码说明

> 本目录包含完整可执行的 Python 流水线。本版本是 **2026-08-25 完全重写版**，
> 从原始 EEG 数据（`HBN-Release1-ds005505` 等）开始，跨 R1–R10 全部重做预处理与特征提取。

## 项目目标

研究问题：跨任务黎曼流形状态位移（MSS）的儿童认知灵活性发育图谱及行为关联。

## 快速启动

### Windows（本机 E 盘 + D 盘项目目录）
```powershell
cd D:\TanHuangWork\HBN2\code
.\run_all.ps1                 # 全流程
.\run_all.ps1 -OnlyStep 6     # 只跑 step06
.\run_all.ps1 -SkipFigures    # 只跑统计，不出图
.\run_all.ps1 -ForceRerun     # 强制重跑
```

### Linux（工作站）
```bash
cd /mnt/data1/home/tanhuang/code/EEG_code/HBN2/code
bash run_all.sh                    # 全流程
bash run_all.sh --only-step 6      # 只跑 step06
bash run_all.sh --skip-figures     # 只跑统计
bash run_all.sh --force            # 强制重跑
```

## 数据路径

### 原始 BIDS 数据

通过环境变量 `HBN_DATA_ROOT` 控制，指向 HBN 原始数据集：

| 平台 | 默认值 |
|---|---|
| Windows 本机 | `E:\datasets\HBN` |
| Linux 工作站 | `/mnt/data1/home/tanhuang/datasets/HBN` |

每个 Release 是一个 BIDS 目录：
```
HBN-Release1-ds005505/
├── participants.tsv         # 被试元数据
└── sub-NDARAC904DMU/
    └── eeg/
        ├── sub-NDARAC904DMU_task-RestingState_eeg.set
        ├── sub-NDARAC904DMU_task-RestingState_events.tsv
        └── ...
```

### 预处理后 fif 输出

通过环境变量 `HBN_PREPROC_DIR` 控制：

| 平台 | 默认值 |
|---|---|
| Windows 本机 | `E:\datasets\HBN\results\preprocessed\` |
| Linux 工作站 | `/mnt/data1/home/tanhuang/datasets/HBN/results/preprocessed/` |

⚠ **不要再从 DATA_ROOT 推导 PREPROC_DIR**——预处理输出位于**数据目录**，
与上一课题不同（上一课题输出到代码目录 `code/HBN/results/preprocessed`）。

### SPD 特征 npz

通过环境变量 `HBN_FEATURE_DIR` 控制：

| 平台 | 默认值 |
|---|---|
| Windows 本机 | `D:\TanHuangWork\HBN2\data\features\` |
| Linux 工作站 | `/mnt/data1/home/tanhuang/code/EEG_code/HBN2/data/features/` |

## 模块清单

| 脚本 | 用途 | 输出 |
|---|---|---|
| `config.py` | 跨平台配置：路径、BANDS、CBCL 字段、统计阈值、Release 元信息 | — |
| `utils.py` | 特征加载、日志、统计辅助、黎曼工具（AIRD、SPD 正则） | — |
| `plot_style.py` | 统一配色（蓝→青→绿渐变）、绘图风格 | — |
| `step01_preprocess.py` | **R1–R10 全量预处理**：坏通道/滤波/重参考/ICA/分段 | `<PREPROC_DIR>/<sub>_task-<task>_clean.fif` |
| `step06_mss_mdc.py` | MSS / MDC / C_ref / 切向量 | `mss_per_subject.csv`, `mdc_per_band.csv`, `c_ref_per_band.npz` |
| `step07_mss_statistics.py` | GAM / 偏相关 / ROC / 性别差异 | `mss_age_gam`, `mss_cbcl_partial`, `mss_cbcl_roc`, `mss_sex_diff` |
| `step08_mdc_descriptive.py` | MDC 群体级 / 年龄分层 / 性别分层 | `mdc_age_groups.csv` |
| `step09_figures_mss_mdc.py` | 主图（Figure 1–5 + 8） | `paper/figures/figure0*.png` |
| `step10_figures_supplementary.py` | 补充图（Figure 6, 7, 9, 10 + S1–S3） | `paper/figures/figure*S*.png` |
| `step11_sex_age_interaction.py` | 实验3：Sex×Age 交互 | `sex_age_interaction.csv` |
| `step12_extract_newtask_features.py` | 新任务特征：symbolSearch + surroundSupp run-1/2 | `data/features/symbolSearch_features_all.npz` 等 |
| `step13_task_gradient.py` | 实验2：Task Gradient（Rest/Seq/Symbol） | `task_gradient_per_subject.csv`, `task_gradient_summary.csv` |
| `step14_icc_stability.py` | 实验1：ICC（surroundSupp run-1/2） | `icc_stability_per_subject.csv`, `icc_stability_summary.csv` |
| `run_all.ps1` / `run_all.sh` | 一键启动 | — |

## 依赖

```bash
pip install -r requirements.txt
```

新增 `mne-icalabel`（ICA 解释方差）。

## 输出目录

```
D:\TanHuangWork\HBN2\
├── results/
│   ├── analysis/    # 所有 CSV 与 .npz 中间产物
│   └── logs/        # 执行日志
├── drafts/
│   └── figures/     # PNG 出图（300 dpi）
├── paper/
│   └── figures/     # main.tex 实际引用的图
└── data/
    └── features/     # 特征 .npz 文件
```

## 数据约定

- 输入：每个被试每个任务的 `<sub>_task-<task>_clean.fif`
- 处理：5 频段（delta/theta/alpha/beta/gamma）协方差矩阵 `(n, 5, 128, 128)`
- R10 因无 seqLearning 任务，自动从主分析排除；但可用于纯 RestingState 检验
- 任务列表：RestingState / seqLearning6target / seqLearning8target / symbolSearch / surroundSupp

## 常见问题

**Q: 为什么 PREPROC_DIR 在数据目录下，不在代码目录？**
A: 重写版统一了路径约定。预处理 fif 与原始数据放一起，便于将来备份。

**Q: mne_icalabel 缺失怎么办？**
A: `pip install mne-icalabel`。如果不想装，step01 会自动 fallback 到 PCA 估计。

**Q: GAM 拟合失败？**
A: step07 内部用 statsmodels GLMGam。失败时自动 fallback 到线性回归。

**Q: 如何只跑 MSS 不跑 MDC？**
A: step06 默认同时计算 MSS 与 MDC。如只需 MSS，注释掉 `compute_tangent_vectors` 与 `mdc_from_tangents` 即可。