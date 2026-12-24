# Legacy pipeline (not used by the paper)

This folder holds an earlier AVF / AVF-HF pipeline. Its thresholds are fixed (`src/assumptions/thresholds.py`), and
it clusters per (day, source) observation. **The paper does not use this code.** The paper's method is
`scripts/fixed_backbone_reference.py`, which `experiments/revision_r2/run_all.py` runs (once the revision package is added).

It is kept only so that earlier outputs can be traced.

| Path | What it was |
|---|---|
| `src/` | Old modules: indicators, fixed thresholds, regulation, NumPy autoencoder, auto-k KMeans/HDBSCAN, old i-DarkVec baseline, I/O and metrics |
| `run_full_pipeline_legacy.py` | The former default command (fixed thresholds) |
| `run_current_method.py`, `results_current_default/` | One-run runner of the current method (`scripts/fixed_backbone_reference.py`) and its stored 5-seed output on the coded sample; moved here so that `experiments/revision_r2/run_all.py` is the single main command |
| `reproduce_tables.py` | Formats legacy outputs as tables |
| `notebooks/AVV_HF_dependable_secure.ipynb` | Walkthrough of the old pipeline; run it from `legacy/notebooks/` |
| `results/` | Outputs of the old default command on the coded sample (seed 17), regenerated once after pseudonymization |

To run it:

```bash
python legacy/run_full_pipeline_legacy.py --data data/sample/sample_data_asiaccs_sanitized.csv \
    --calibration-end 2024-04-23 --outdir legacy/results --with-idarkvec
python legacy/reproduce_tables.py
```

The last run gave these results:
- **Old AVF-HF:** AMI 0.092, ARI −0.002.
- **Old i-DarkVec baseline:** AMI 0.592, ARI 0.455.

The two are not on the same evaluation unit: AVF-HF is clustered per (day, source) and i-DarkVec per source.
