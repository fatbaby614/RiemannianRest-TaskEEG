"""Step 25: Table 2 (tbl:gam) Spearman rho + Fisher-z 95% CI + p + BH q for MSS vs age.

Reads per-subject MSS (corr flavor, analysis_v2) and GAM F/p_FDR, writes one CSV per seq
into HBN_REVISION_DIR (default results/revision_v2).
BH corrected across the five bands within each cohort, Spearman family only.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
ANALYSIS_DIR = Path(os.environ.get("HBN_ANALYSIS_DIR", str(RESULTS_DIR / "analysis_v2")))
OUT_DIR = Path(os.environ.get("HBN_REVISION_DIR", str(RESULTS_DIR / "revision_v2")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def bh_q(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out = np.empty(n)
    out[order] = q
    return out


def fisher_ci(r, n, alpha=0.05):
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    lo = z - 1.959963984540054 * se
    hi = z + 1.959963984540054 * se
    return np.tanh(lo), np.tanh(hi)


for seq in ("seq6", "seq8"):
    df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
    gam = pd.read_csv(ANALYSIS_DIR / f"mss_age_gam_{seq}.csv").set_index("band")
    rows = []
    for band in BANDS:
        sub = df[["age", f"mss_{band}"]].dropna()
        rho, p = spearmanr(sub["age"], sub[f"mss_{band}"])
        ci_lo, ci_hi = fisher_ci(rho, len(sub))
        rows.append(dict(band=band, n=len(sub), rho=rho, ci_lo=ci_lo, ci_hi=ci_hi,
                         p_value=p, gam_F=gam.loc[band, "F"], gam_p=gam.loc[band, "p_value"],
                         gam_p_fdr=gam.loc[band, "p_fdr"]))
    res = pd.DataFrame(rows)
    res["q_fdr"] = bh_q(res["p_value"].values)
    res.to_csv(OUT_DIR / f"table2_spearman_ci_{seq}.csv", index=False, float_format="%.6g")
    print(f"[{seq}]")
    print(res.to_string(index=False))
print("done ->", OUT_DIR)
