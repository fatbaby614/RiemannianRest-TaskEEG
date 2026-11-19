# -*- coding: utf-8 -*-
"""远端诊断：step23 eyes 重算被试 sub-NDARAA948VFH (seq6, alpha=47.9147 存储)
在两种 HBN_FEATURE_DIR 下分别运行，对比哪种复现存储值。
外部运行：
  cd /mnt/data1/home/tanhuang/code/EEG_code/HBN2
  ~/miniconda3/bin/python code/diag_step23_flavor.py
  HBN_FEATURE_DIR=/mnt/data1/home/tanhuang/code/EEG_code/HBN2/data/features_nofloor ~/miniconda3/bin/python code/diag_step23_flavor.py
"""
import os
import sys

sys.path.insert(0, "/mnt/data1/home/tanhuang/code/EEG_code/HBN2/code")
import numpy as np
import pandas as pd

import config
import step23_eyes_open_closed as S
from utils import affine_invariant_distance, apply_flavor, regularize_spd

SID = "sub-NDARAA948VFH"
BAND = "alpha"
bi = S.BAND_ORDER.index(BAND)

print("FEATURE_DIR =", config.FEATURE_DIR)
print("FLAVOR      =", config.MATRIX_FLAVOR)

# ── task 协方差（当前 FEATURE_DIR, corr 口径） ──
tk_sids, tk_covs = S.load_task_covs(S.SEQ6_TASK)
pos = np.where(tk_sids == SID)[0]
task_cov = tk_covs[pos[0]]
print("task_cov shape =", task_cov.shape, " n_pos =", len(pos))
print("task_cov trace =", float(np.trace(task_cov[bi])))

# ── 对照：另一目录的 task 协方差 ──
other = ("/mnt/data1/home/tanhuang/code/EEG_code/HBN2/data/features_nofloor"
         if "nofloor" not in str(config.FEATURE_DIR)
         else "/mnt/data1/home/tanhuang/code/EEG_code/HBN2/data/features")
tk2 = []
sids2 = []
from pathlib import Path
for r in sorted(config.RELEASES.keys()):
    p = Path(other) / f"{S.SEQ6_TASK}_features_R{r}.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        tk2.append(apply_flavor(d["covmats"]))
        sids2.append(d["subject_ids"].astype(str))
tk_sids2 = np.concatenate(sids2)
tk_covs2 = np.concatenate(tk2, axis=0)
task_cov2 = tk_covs2[np.where(tk_sids2 == SID)[0][0]]
print(f"AIRD(task@{config.FEATURE_DIR.name}, task@nofloor/features) = "
      f"{affine_invariant_distance(task_cov, task_cov2):.2f} deg")

# ── rest 切段与条件协方差（与 step23 完全同路径） ──
rel_root = S.bids_root_for_release(3)
evt_path = rel_root / SID / "eeg" / f"{SID}_task-RestingState_events.tsv"
fif = Path("/mnt/data1/home/tanhuang/code/EEG_code/HBN/results/preprocessed") / f"{SID}_task-RestingState_clean.fif"
import mne
mne.set_log_level("ERROR")
raw = mne.io.read_raw_fif(str(fif), preload=True, verbose=False)
data = raw.get_data()
sfreq = float(raw.info["sfreq"])
open_segs, closed_segs, note = S.eye_segments_from_events(evt_path)
print("segments note =", note, "| n_open =", len(open_segs), "| n_closed =", len(closed_segs))
open_covs, closed_covs = S.compute_condition_covs(data, sfreq, open_segs, closed_segs)

d_open_task = affine_invariant_distance(open_covs[bi], task_cov[bi])
d_closed_task = affine_invariant_distance(closed_covs[bi], task_cov[bi])
d_open_task2 = affine_invariant_distance(open_covs[bi], task_cov2[bi])
d_open_closed = affine_invariant_distance(open_covs[bi], closed_covs[bi])
print(f"[{BAND}] MSS_open  (recompute, this task dir) = {d_open_task:.4f}   (stored 47.9147)")
print(f"[{BAND}] MSS_closed(recompute, this task dir) = {d_closed_task:.4f}   (stored 47.9147)")
print(f"[{BAND}] MSS_open  vs OTHER-dir task cov        = {d_open_task2:.4f}")
print(f"[{BAND}] AIRD(C_open, C_closed)               = {d_open_closed:.4f}")
print(f"kappa C_open  = {np.linalg.cond(open_covs[bi]):.3e}")
print(f"kappa C_closed= {np.linalg.cond(closed_covs[bi]):.3e}")
print(f"kappa C_task(this) = {np.linalg.cond(task_cov[bi]):.3e}  trace={np.trace(task_cov[bi]):.3f}")
print(f"kappa C_task(other)= {np.linalg.cond(task_cov2[bi]):.3e}  trace={np.trace(task_cov2[bi]):.3f}")
