# Scanner Detection through Behavioral Assumption Validation in Network Telescope Data — Reproducibility Artifact

This repository is the reproducibility artifact for:

**Scanner Detection through Behavioral Assumption Validation in Network Telescope Data**
Saurabh Chamotra, Ferdous A. Barbhuiya — Department of CSE, IIIT Guwahati
*Submitted to IEEE Transactions on Dependable and Secure Computing (TDSC)*

---

## What this artifact is

The paper introduces two things, kept explicitly separate throughout the code:

1. **AVF (Assumption Validation Framework)** — a *diagnostic-only* layer
   that quantifies three behavioral assumptions relied on by
   representation-learning-based scanner clustering:
   - **A1 — Temporal co-occurrence** (port entropy, port-range spread, campaign burst marker)
   - **A2 — Per-IP stability** (adjacent-window Jaccard stability, Jensen–Shannon divergence)
   - **A3 — Smooth evolution** (drift variance, change-point count, PSSE cosine continuity)

   AVF terminates after producing these indicators and violation flags.
   It never modifies embeddings, clustering procedures, or outcomes
   (Sec. IV, Algorithm 1 lines 1–10).

2. **AVF-HF (Assumption-Aware Hybrid Framework)** — a *separate,
   downstream* operational pipeline that consumes AVF's diagnostic
   output as regulation cues (dispersion suppression, temporal
   smoothing, regime segmentation — Table VIII), then fuses the
   regulated features through a small autoencoder and clusters the
   resulting latent representation (Algorithm 1 lines 11–16).

The method used in the paper is implemented in `scripts/fixed_backbone_reference.py`, extracted verbatim from
the experiment notebook. All thresholds are learned on the calibration period only: component bounds are the q50
and q90 quantiles, and the A3 threshold is the calibration q90 of the aggregate A3 score. The default command runs
this method.

An earlier pipeline with fixed thresholds is kept in `legacy/` for traceability. **The paper does not use it.**

## Repository structure

```
.
├── scripts/
│   ├── fixed_backbone_reference.py   # the current AVF / AVF-HF method (extracted from the experiment notebook)
│   ├── fast_daily_features.py        # faster, equivalence-checked daily feature builder
│   └── idarkvec_reference.py         # i-DarkVec reference implementation (incremental word2vec)
├── experiments/                      # revision experiments (matched-unit evaluation, V2 robustness)
├── results/R3C4_C5_Matched_IP_Evaluation/   # matched-evaluation script
├── data/
│   ├── sample/sample_data_asiaccs_sanitized.csv   # Dataset I sample, source IPs pseudonymized
│   └── README.md
├── legacy/                           # earlier fixed-threshold pipeline and a one-run runner of the current
│                                       # method; NOT the main command (see legacy/README.md)
├── requirements.txt
└── README.md
```

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python >= 3.9 and PyTorch, which the method's autoencoder uses. A GPU is used automatically if one is
available.

## Usage

The main command, `experiments/revision_r2/run_all.py`, is not in this copy yet: it comes with the revision package.
Until then, `legacy/run_current_method.py` runs the current method once on the sample:

```bash
python legacy/run_current_method.py          # -> legacy/results_current_default/
```

It uses the method's own settings and seeds 11, 17, 23, 29 and 31, and has no options for seeds or settings.

## Source pseudonymization

Every source IP address in `data/sample/` and in all outputs is replaced with a code (`src_00001` …); see
`data/README.md`. The mapping is not published, and the repository was republished without its earlier history.

`legacy/results_current_default/` holds one run of `legacy/run_current_method.py` on the coded sample, reported as
it came out: mean AMI 0.307, mean ARI 0.392, K = 5, 5, 7, 5, 6 over the five seeds. The encoder ran on a GPU. An
earlier CPU run on the original addresses gave AMI 0.299, ARI 0.387 and K = 5, 5, 4, 5, 6. The two differ in the
identifiers (which change row and token order) and in the device, so small differences are expected.

## On matching the paper's published numbers

**This repository's `results/` outputs are produced by re-running the
released code on the released sanitized sample — they are real,
non-fabricated computations, but they are not guaranteed to be
numerically identical to the tables printed in the paper.** Two
reasons:

1. The sanitized sample released here is the complete enriched
   Dataset I corpus prior to certain paper-internal partitioning
   choices; see `data/README.md` for exactly what is and isn't
   included.
2. Several paper tables (the full 216-combination regulation ablation
   grid, the label-noise perturbation experiment on all three methods,
   Dataset II cross-cohort transfer, the TGNN baseline) require either
   compute budgets or artifacts not included in this repository's
   current script set. `results/` here covers the core end-to-end
   AVF-HF run; it is not a full
   replication of every table.

If you are extending this artifact toward full paper-table
reproduction, treat `run_manifest.json` as the source of truth for
what configuration actually produced a given `results/` directory,
and do not hand-edit metric values — regenerate them by re-running the
scripts.

## Data availability

`data/sample/sample_data_asiaccs_sanitized.csv` is the sanitized
Dataset I sample (see `data/README.md`). Full raw operational
telescope telemetry and Dataset II are not publicly released; see the
paper's Sec. III-A for the reasons (both deployments remain
operational).

## Citation

```
@article{chamotra_avf_tdsc,
  title   = {Scanner Detection through Behavioral Assumption Validation in Network Telescope Data},
  author  = {Chamotra, Saurabh and Barbhuiya, Ferdous A.},
  journal = {IEEE Transactions on Dependable and Secure Computing},
  year    = {under review}
}
```

## License

Released for research and academic use only.
