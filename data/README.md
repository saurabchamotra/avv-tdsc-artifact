# Sanitized Sample Data

`sample_data_asiaccs_sanitized.csv` is the sanitized analysis cohort
corresponding to **Dataset I** in the paper (Sec. III-A / Table II):
288,462 connection records, 4,402 unique source IPs, collected between
3 January and 25 September 2024 from a passive network-telescope
deployment monitoring routed but unused IPv4 address space.

## Schema

| Column         | Description                                                        |
|----------------|---------------------------------------------------------------------|
| `local_ip`     | Anonymized identifier for the monitored (destination) telescope host |
| `remote_ip`    | Pseudonymous source code (`src_00001` …) replacing the source IP address; see below |
| `local_port`   | Destination port targeted                                            |
| `attack_time`  | Timestamp of the connection attempt                                  |
| `Threat_Actor` | GreyNoise-enriched weak label (Sec. III-A); not present for all rows |
| `date`         | Calendar date (redundant with `attack_time`, kept for convenience)   |

## Source pseudonymization

Every source IP address has been replaced with a code `src_NNNNN`. Codes are numbered in order of first appearance
in this file. The same code is used for the same address in this file and in every file under `results/`.

- The mapping from codes back to addresses is not published.
- The methods use source identity only as a token. No code in this repository parses addresses, so every method
  runs unchanged.
- Results can still differ slightly from runs on the original addresses. Anything that sorts or hashes the
  identifiers changes order, for example row order or word2vec vocabulary order.

## Important caveats (see paper, Sec. III-A and Limitations)

- Labels are **weak, single-source (GreyNoise) attributions**, not
  ground truth, and are directional rather than merely noisy:
  prominent, long-lived infrastructure is more likely to be labeled
  than low-rate, short-lived, or emerging scanners.
- This is the **complete enriched Dataset I corpus** before
  chronological partitioning and experiment-specific eligibility
  filtering (at least five records and two active days per source in
  the holdout, applied by the scripts). Do not treat row
  counts here as equal to the counts reported for any individual
  results table; the paper's Sections V-A and VII-A document exactly
  which filtered subset backs each table.
- Full raw operational telemetry, direct IP identifiers beyond this
  sanitized export, and exact telescope prefixes are **not** publicly
  released, per the institutional/operational restrictions described
  in the paper (the two telescope deployments remain operational).
- This repository does not include a public export of Dataset II
  (the larger cross-cohort transfer corpus); the paper's
  Dataset II experiment (Sec. VII-C) is not independently
  reproducible from this artifact alone.

## Regenerating derived artifacts

The stored outputs in `experiments/revision_r2/` are regenerated from this file by `experiments/revision_r2/run_all.py`.
