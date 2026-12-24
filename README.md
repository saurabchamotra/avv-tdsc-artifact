# Scanner Detection through Behavioral Assumption Validation in Network Telescope Data: Reproducibility Artifact

Saurabh Chamotra and Ferdous A. Barbhuiya, Department of CSE, IIIT Guwahati.
Submitted to IEEE Transactions on Dependable and Secure Computing (TDSC).

## What is in the artifact

- **AVF (Assumption Validation Framework)** is diagnostic only. For each source and active day it scores three behavioral
  assumptions between 0 and 1, using calibration-period bounds (median and 90th percentile):
  - **A1, temporal co-occurrence:** port entropy, port-range spread, inverse port concentration
  - **A2, per-source stability:** Jensen-Shannon divergence, Jaccard instability, cosine drift
  - **A3, smooth evolution:** cosine drift, drift variance, hourly variation
- **AVF-HF** is a separate downstream method that uses these scores to regulate clustering. A1 and A2 act continuously and have
  no on/off threshold. A3 starts a new regime when its score reaches the calibration 90th percentile in two consecutive active
  windows.

Both are implemented in `scripts/fixed_backbone_reference.py`.

## Repository structure

```
scripts/
  fixed_backbone_reference.py            AVF, AVF-HF, the ablation variants and the classical baselines
  idarkvec_reference.py                  i-DarkVec reference implementation
  fast_daily_features.py                 faster, equivalence-checked daily feature builder
experiments/
  revision_r2/                           analyses added or rerun for the revised paper, with stored outputs
  matched_ip_evaluation/, v2_matched_robustness/   further evaluation scripts
results/R3C4_C5_Matched_IP_Evaluation/   matched comparison of i-DarkVec and AVF-HF (script)
data/sample/                             Dataset I with pseudonymous source addresses
legacy/                                  earlier fixed-threshold version; the paper does not use it
```

## Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/revision_r2/run_all.py        # about 1.5 to 2 hours on CPU
```

`experiments/revision_r2/README.md` lists which script produces which table or figure. `run_all.py` overwrites the stored outputs
in that folder, so work in a copy if you want to compare. Python 3.9 or later is required.

## What can be reproduced

| Paper item | Status |
|---|---|
| Table VIII, Figs. 7 and 8, temporal comparison, A2-reset check, 20-seed repeat of the ablation | Scripts and stored outputs in `experiments/revision_r2/` |
| Tables X, XI and XIV to XVII | Code included. The published values come from runs on the original addresses, partly on a GPU, so reruns differ slightly |
| Table VII | Published values come from the GPU run. `step3b_linear.py` computes the same AUROCs on the released data (0.671, 0.656 and 0.603 for entropy, JSD and AVS) |
| Tables VI, XII (TGNN) and XVIII (runtime) | Not included |
| Table XIII (Dataset II transfer) | Not reproducible here, because Dataset II is not released |

Pseudonyms change the order in which sources are processed, and K-means can then settle on a different partition. Results on
individual seeds can therefore differ from the paper even with the same settings.

## Data

`data/sample/sample_data_asiaccs_sanitized.csv` holds Dataset I. Every source address is replaced by a code (`src_00001`, ...), and
the mapping is not published. Dataset II, the raw telescope telemetry and the telescope prefixes are not released, because the
deployments are still operational. See `data/README.md`.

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
