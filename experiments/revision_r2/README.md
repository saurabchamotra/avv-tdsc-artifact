# Revision experiments (Dataset I, pseudonymized)

These scripts produce the results that were added or rerun for the revised paper. Everything runs on CPU from
`data/sample/sample_data_asiaccs_sanitized.csv`. Run `python run_all.py` from this folder (about 1.5 to 2 hours).

| Paper item | Script | Output |
|---|---|---|
| Table VIII, i-DarkVec and backbone rows | `step2_ablation.py`, `step3a_idarkvec.py`, `step3c_table8.py` | `step3c_table8.log` |
| Table VIII, TF-IDF and Bag-of-Ports rows | `step4_baselines.py` | `step4_baselines.log` |
| Fig. 7(a), leave-one-actor-out | `step5_robustness.py loao` | `step5_loao0.csv`, `step5_loao1.csv` |
| Fig. 7(b), score shuffling; repeat of the ablation | `step6_more_seeds.py` | `step6_seeds_0.csv`, `step6_seeds_1.csv` |
| Fig. 8, temporal comparison, A2-reset check | `step7_settings.py` | `step7_settings_0.csv`, `step7_settings_1.csv` |

**Seeds.** Steps 2 to 5 use the five prespecified seeds (11, 17, 23, 29, 31). On these seeds, repeated runs that differed
only in the source identifiers gave inconsistent results, because K-means settled on different partitions. In one run
about 78% of the Silhouette gain remained after shuffling the scores; in the run stored here none did. Steps 6 and 7 were
therefore added with 20 further seeds (101 to 120), fixed before they were run. The paper reports the 20-seed results. The
five-seed outputs (`step2b_*`, `step5_perm.csv`, `step5_temporal.csv`) are kept for comparison.

**Tie tolerance.** Many A3 scores equal the threshold of 2/3 exactly. These scripts set `A3_TOLERANCE = 1e-6` so that ties
are treated consistently. The default in `scripts/fixed_backbone_reference.py` is 0, the exact comparison used for Tables X to
XVII.

Results can differ slightly with other library versions. The stored outputs used Python 3.13, numpy 2.5.3, pandas 3.0.5,
scikit-learn 1.9.1, gensim 4.4.0, torch 2.16.0.
