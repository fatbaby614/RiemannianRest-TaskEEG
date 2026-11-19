# RiemannianRest-TaskEEG

Riemannian geometry of brain-state reconfiguration in pediatric EEG.

This repository provides the reproducible code for **"Riemannian rest-task EEG: alpha sex, null age effects."** Using the Child Mind Institute's [Healthy Brain Network](http://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/) (HBN) public dataset, we model EEG covariance matrices as points on the symmetric positive-definite (SPD) manifold and quantify the *geometric cost* of switching between resting-state and active-task brain networks.

## Manifold State Shift (MSS)

For each child, we estimate SPD covariance matrices separately for the resting state and a sequence-learning task, across five canonical frequency bands. The **manifold state shift (MSS)** is the affine-invariant Riemannian distance between the two states:

$$
\mathrm{MSS}(A, B) = \left\lVert \log\!\left(A^{-1/2}\, B\, A^{-1/2}\right) \right\rVert_F
$$

We further derive the **manifold direction consistency (MDC)** from tangent-space vectors, testing whether children reconfigure their networks in a shared geometric direction.

## Research questions

- **H1 — Development:** Does the geometric switching cost (MSS) decrease with age, reflecting more flexible network transitions?
- **H2 — Behavior:** Within an age band, do children with shorter MSS perform better on the sequence-learning task?
- **H3 — Psychopathology:** Are atypical MSS values associated with CBCL internalizing/externalizing scores?
- **H4 — Direction maturity:** Does manifold direction consistency (MDC) increase with age?

## Method overview

| Stage | Implementation |
|-------|----------------|
| Preprocessing | Bad-channel interpolation, band-pass filtering, average re-reference, ICA artifact rejection |
| Covariance | Ledoit–Wolf shrinkage (`pyriemann` `Covariances(estimator="lwf")`) + SPD regularization |
| State distance | Affine-invariant Riemannian distance (`AIRD`) on the SPD manifold |
| Reference state | Iterative Karcher/Fréchet mean with leave-one-out stability checks |
| Statistics | GAM age fits, partial correlations, ROC, paired tests, Bayes factors, BH-FDR |

Five frequency bands are analyzed: delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), gamma (30–45 Hz).

## Repository layout

This repository contains the analysis code only. HBN raw data, preprocessed files, and generated outputs are not redistributed.

```
.
├── code/
│   ├── config.py                 # Paths, bands, phenotype fields, release metadata
│   ├── utils.py / utils_geom.py  # AIRD, SPD regularization, logging, shared geometry
│   ├── plot_style.py             # Unified color palette and figure style
│   ├── step01_preprocess.py      # R1–R10 EEG preprocessing → clean .fif
│   ├── step06_mss_mdc.py         # Core MSS / MDC / tangent vectors / reference mean
│   ├── step07_mss_statistics.py  # GAM, partial correlations, ROC, sex differences
│   ├── step08_mdc_descriptive.py # MDC group / age / sex summaries
│   ├── step09–14_*.py            # Figures, sex×age interaction, task gradient, ICC
│   ├── step15–22_*.py            # Regional MSS, multiband prediction, Bayes factors, revision analyses
│   ├── step23–30_*.py            # Eye-state analyses, isotropy diagnostics, final figures
│   ├── verify_*.py / diag_*.py   # Geometry checks and pipeline diagnostics
│   ├── requirements.txt
│   ├── README.md                 # Detailed module documentation (Chinese)
│   └── run_pipeline.sh / run_all.ps1 / run_all.sh  # One-click runners (Linux / Windows)
├── LICENSE                       # MIT
└── README.md                     # This file
```

## Installation

Python 3.10+ recommended.

```bash
git clone https://github.com/fatbaby614/RiemannianRest-TaskEEG.git
cd RiemannianRest-TaskEEG/code
pip install -r requirements.txt
```

Key dependencies: `numpy`, `scipy`, `pandas`, `scikit-learn`, `pyriemann`, `mne`, `mne-icalabel`, `statsmodels`, `pingouin`, `matplotlib`, `seaborn`.

## Data access

This repository does **not** redistribute the HBN raw data, which remains governed by its original [terms of use](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/). Download the BIDS-formatted EEG releases (OpenNeuro `ds005505`–`ds005515`) and organize them as:

```
<HBN_DATA_ROOT>/
├── HBN-Release1-ds005505/
│   ├── participants.tsv
│   └── sub-NDARAC904DMU/eeg/
│       ├── sub-NDARAC904DMU_task-RestingState_eeg.set
│       └── sub-NDARAC904DMU_task-RestingState_events.tsv
└── ...
```

Paths are configured with environment variables (defaults shown are the authors' machine paths):

| Variable | Purpose | Linux default |
|----------|---------|---------------|
| `HBN_DATA_ROOT` | BIDS root directory | `/mnt/data1/home/tanhuang/datasets/HBN` |
| `HBN_PREPROC_DIR` | Preprocessed `.fif` output | `<HBN_DATA_ROOT>/results/preprocessed` |
| `HBN_FEATURE_DIR` | SPD covariance `.npz` | `<repo>/data/features` |
| `HBN_FIF_ROOT` | `clean.fif` input for step23 workstation mode | same as preprocessed dir |

## Reproducing the analysis

Run the full pipeline from preprocessing to figures:

```bash
cd code
bash run_pipeline.sh --jobs 8
```

Run a single stage, for example the core MSS/MDC computation:

```bash
bash run_pipeline.sh --only-step step06
```

Eyes-open vs eyes-closed stratified re-analysis (reads precomputed `clean.fif`):

```bash
python step23_eyes_open_closed.py --seq both --jobs 8
# or directly from raw EEG, skipping the need for precomputed .fif
python step23_eyes_open_closed.py --seq seq8 --from-raw --release 1 --limit 20
```

## Citation

If you use this code, please cite the accompanying paper (manuscript in preparation). A BibTeX entry will be added here upon publication.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

We thank the Child Mind Institute and the participating families for making the Healthy Brain Network dataset openly available.
