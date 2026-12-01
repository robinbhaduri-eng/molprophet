# How much does solubility prediction change on unseen scaffolds?

| ESOL model | Test panel | R² | MAE | RMSE |
|---|---|---:|---:|---:|
| Existing gradient booster | Random | 0.909 | 0.443 | 0.582 |
| Existing gradient booster | Scaffold | 0.803 | 0.750 | 0.973 |
| CatBoost 1.2.10 | Random | 0.909 | 0.449 | 0.582 |
| CatBoost 1.2.10 | Scaffold | 0.815 | 0.716 | 0.944 |

MAE and RMSE are in log₁₀(mol/L). On this split, the existing model’s MAE increased by 0.306 (69%), RMSE increased by 0.391 and R² decreased by 0.106. CatBoost used the same features with 200 iterations, depth 5 and learning rate 0.1. Both configurations were fixed before scoring. The two models are fresh fits for the benchmark. The app’s shipped models were trained on the full datasets.

## Data and split

1. Identify molecules with RDKit canonical isomeric SMILES after removing atom-map annotations. Preserve specified atom and bond stereochemistry, isotopes, charges and disconnected fragments. Keep unspecified stereo as supplied. Tautomers, salt forms and protonation states can have separate keys. The existing fingerprint uses its original chirality-insensitive settings.
2. Audit each endpoint independently. Ignore missing/nonfinite labels for agreement. Collapse identical values to the first labeled source row. Exclude the entire identity if any two finite labels differ, including small regression differences. Differences may represent variation between measurements. Source row numbers in the CSVs are zero-based data rows after the header.
3. Sort eligible ESOL identities. Group by RDKit Bemis–Murcko scaffold without chirality. All acyclic molecules share one group. Shuffle sorted scaffold keys with NumPy seed 42, accepting whole groups that fit until 222 molecules are reserved. Draw 222 molecules uniformly without replacement from the remainder with the same generator. Train each model once on the other 667. Neither test panel participated in fitting, tuning, early stopping or model selection.
4. The random panel has 57 scaffolds and 188/222 molecules share a training scaffold. The scaffold panel has 108 scaffolds and 0/222 share a training scaffold. The training set has 124 scaffolds. The random baseline is conditional on the reserved scaffold panel. This differs from legacy five-fold CV.
5. Two groups exceed the scaffold panel size (315 acyclic and 253 benzene-core molecules), so neither could enter that panel. They account for 142/222 random-panel molecules. The gap reflects this particular change in chemical mix. An unfamiliar scaffold can still share substructures with training molecules. Published test scores should be treated as descriptive if used to guide further changes. Reserve a fresh final panel for subsequent model selection.

Recent molecular benchmarks also examine how distant test compounds are from the training chemistry. See [Scaffold splits hide structural-frontier failures in ADMET models (2026 preprint)](https://arxiv.org/abs/2607.10729).

## Duplicate and label audit

| Endpoint | Raw rows | Invalid structures | Missing labels | Repeated identities | Conflicting identities | Usable unique labeled |
|---|---:|---:|---:|---:|---:|---:|
| ESOL | 1,128 | 0 | 0 | 11 | 6 | 1,111 |
| BBBP | 2,050 | 11 | 0 | 60 | 10 | 1,965 |
| Lipophilicity | 4,200 | 0 | 0 | 0 | 0 | 4,200 |
| Tox21 NR-AhR | 7,831 | 8 | 1,282 | 0 | 0 | 6,542 |
| Tox21 SR-MMP | 7,831 | 8 | 2,021 | 0 | 0 | 5,804 |
| Tox21 NR-AR | 7,831 | 8 | 566 | 0 | 0 | 7,258 |
| Tox21 SR-ARE | 7,831 | 8 | 1,999 | 0 | 0 | 5,825 |

Missing-label and invalid-structure counts can overlap. [Duplicate rows](duplicate_rows.csv) identify every repeated structure, source row, label and conflict. [ESOL membership](esol_membership.csv) records identity, scaffold, partition, target and test predictions. [Results](results.json) records full-precision scores, counts, input hashes and software versions.

## Reproduce

From the repository root, with Python 3.12 in a clean virtual environment:

```bash
python -m pip install -r requirements-evaluation.txt
python evaluate_scaffolds.py --cache /tmp/molprophet-data --out /tmp/molprophet-results
python -m pytest -q
```

The command downloads four source files on first use and verifies SHA-256 before reading each file. Cached inputs work offline. Compare the three generated files against the committed copies in this directory.
