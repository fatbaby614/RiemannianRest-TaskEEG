# -*- coding: utf-8 -*-
"""远端诊断 v2：相对地板版 step23 条件协方差，单被试验证修复效果。
HBN_FEATURE_DIR=.../features_nofloor ~/miniconda3/bin/python code/diag_step23_rel.py
"""
import os
import sys

sys.path.insert(0, "/mnt/data1/home/tanhuang/code/EEG_code/HBN2/code")
import numpy as np
from pathlib import Path

import config
import step23_eyes_open_closed as S
from utils import affine_invariant_distance, apply_flavor, regularize_spd

SID = "sub-NDARAA948VFH"
FIF_ROOT = Path("/mnt/data1/home/tanhuang/code/EEG_code/HBN/results/preprocessed")

print("FEATURE_DIR =", config.FEATURE_DIR, "| FLAVOR =", config.MATRIX_FLAVOR)

tk_sids, tk_covs = S.load_task_covs(S.SEQ6_TASK)
task_cov = tk_covs[np.where(tk_sids == SID)[0][0]]


def lwf_rel(filtered, segs, sfreq):
    """相对地板：eps = 1e-8 × mean(diag)，尺度无关。"""
    from pyriemann.estimation import Covariances
    n_samples = filtered.shape[1]
    cols = []
    for t0, t1 in segs:
        i0 = max(0, min(int(round(t0 * sfreq)), n_samples))
        i1 = max(0, min(int(round(t1 * sfreq)), n_samples))
        if i1 <= i0:
            continue
        cols.append(filtered[:, i0:i1])
    if not cols:
        return None
    cat = np.concatenate(cols, axis=1)
    cov = Covariances(estimator="lwf").fit_transform(cat[np.newaxis, ...])[0]
    md = float(np.mean(np.diag(cov)))
    return regularize_spd(cov, eps=1e-8 * md)


import mne
mne.set_log_level("ERROR")
raw = mne.io.read_raw_fif(str(FIF_ROOT / f"{SID}_task-RestingState_clean.fif"),
                          preload=True, verbose=False)
data = raw.get_data()
sfreq = float(raw.info["sfreq"])
open_segs, closed_segs, note = S.eye_segments_from_events(
    S.bids_root_for_release(3) / SID / "eeg" / f"{SID}_task-RestingState_events.tsv")
assert note == "ok"

for b, band in enumerate(S.BAND_ORDER):
    l, h = S.BANDS[band]
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [l, h], btype="bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, data, axis=1)
    oc = lwf_rel(filtered, open_segs, sfreq)
    cc = lwf_rel(filtered, closed_segs, sfreq)
    oc5 = apply_flavor(oc[np.newaxis, ...])[0]
    cc5 = apply_flavor(cc[np.newaxis, ...])[0]
    d_open = affine_invariant_distance(oc5, task_cov[b])
    d_closed = affine_invariant_distance(cc5, task_cov[b])
    d_oc = affine_invariant_distance(oc5, cc5)
    print(f"[{band}] MSS_open={d_open:.3f}  MSS_closed={d_closed:.3f}  "
          f"AIRD(oc,cc)={d_oc:.3f}  kappa_open={np.linalg.cond(oc5):.2e}")
