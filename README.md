# missense-variant-predictor

Code for the manuscript on missense pathogenicity prediction from
OpenCRAVAT-annotated ClinVar variants. It covers data preparation, the
two-round leakage audit, sequential ablation, training and evaluation.

The study uses two data regimes:

| Regime | Data | Notebooks |
|---|---|---|
| **B** (main) | 63,463 ClinVar variants annotated with OpenCRAVAT 3.1.1 (hg38, 182 modules, ClinVar release 2026.04.01), 777 named columns | `notebooks/50`–`59` |
| **A** | Anonymized disease-panel collection: pooled table (2,931 variants) and three gene-limited subsets (111 / 388 / 372), 351 anonymized columns (`AL_*`, `CAT_*`, `EK_*`, `AA_*`) | `notebooks/12`–`48` |

Notebooks `02`–`11` and `notebooks/legacy/` are earlier exploratory work on
a smaller OpenCRAVAT table (`data/raw/`). The manuscript does not use them.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python ≥ 3.10 is required (the code was developed on 3.12). The Regime B
feature-family ablation (NB59) was run with `lightgbm==4.6.0`,
`xgboost==3.2.0`, `scikit-learn==1.6.1` and `optuna==4.8.0`. Some single
Regime A experiments need extra packages, which are listed as optional at
the end of `requirements.txt`.

All paths are resolved relative to `config.PROJECT_ROOT`, so notebooks can
be run from any working directory. The random seed is fixed in
`config.SEED` (42).

## Data

**Regime B.** The OpenCRAVAT export is not stored in this repository
because of its size (786 MB). Download it from the link in the
manuscript's Data Availability statement and place it at:

```
data/63k_genis/full_cravat_v3_63k.csv
```

ClinVar records are public domain. Scores from third-party tools inside
the OpenCRAVAT annotation stay under their original licenses.

`data/63k_genis/` also contains the ClinVar query that produced the
variant list (`clin_var_ids.txt`,
`clinvar_result_full_context_from_clinvar.txt`,
`settings_clinvar_filters.png`).

**Regime A.** The data were supplied by the TEKNOFEST 2026 *Artificial
Intelligence in Healthcare* competition organizers and are not
redistributed here. The notebooks expect them at
`data/real_data/YARISMA_TRAIN_{MASTER,CFTR,KANSER,PAH}.csv`.

## Reproducing Regime B (run in this order)

| Step | Notebook | Purpose | Outputs |
|---|---|---|---|
| 1 | `50_63k_prep_eda.ipynb` | Missense filter, unlabeled/duplicate removal, schema-based (round 1) leakage exclusion, column typing, parquet intermediates | `results/v31_63k_prep/` |
| 2 | `51_63k_leakage_audit.ipynb` | Empirical leakage audit: high-AUC column screen, meta-predictor ablation, gene memorization, duplicate rows | `results/v32_63k_audit/` |
| 3 | `52_63k_baseline_hypotheses.ipynb` | Single-axis sequential ablation of Regime A practices (H1–H8) | `results/v33_63k_baseline/` |
| 4 | `53_63k_optimization.ipynb` | Optuna tuning and stacking test; freezes the champion recipe | `results/v34_63k_optimization/nb53_champion_recipe_v2.json` |
| 5 | `54_63k_final.ipynb` | Single opening of the held-out partition with the frozen recipe, SHAP, error analysis | `results/v35_63k_final/` |
| 6 | `55_63k_single_score_baselines.ipynb` | Single-score input baselines on the same partition (Table 1) | `results/v36_63k_single_score/` |
| 7 | `56_63k_id_leak_rerun.ipynb` | Second audit round: identifier and literature-reference columns, rerun without them | `results/v37_63k_id_leak_rerun/` |
| 8 | `57_63k_feature_selection_fix.ipynb` | Feature selection repeated inside training-only folds | `results/v38_63k_feature_selection_fix/` |
| 9 | `58_63k_ditto_paired_test.ipynb` | Paired model-vs-DITTO comparison (McNemar, DeLong) | `results/v41_63k_ditto_paired/` |
| 10 | `59_63k_feature_family_ablation_colab.ipynb` | Feature-family ablation (no frequency / no meta-predictor / both); runs `scripts/nb59_family_ablation.py` as one worker per arm | `results/v42_63k_feature_family_ablation/` |

Run the notebooks in the order above. Every step reads the parquet files
and column lists written by NB50. NB53 starts from the NB52 recipe, and
NB54 opens the held-out partition with the recipe frozen in NB53. NB55–NB58
reuse NB54's split (`results/v35_63k_final/nb54_split_indices.json`) and
results; NB56 and NB57 also retrain with the NB52/NB53 recipe, and NB58
uses the NB55 single-score table.

Additional checks cited in the manuscript live in
`results/v39_63k_paper_checks/`, `results/v40_63k_idcols_dedup/`,
`scripts/nb58_raw_auc_check.py` and `scripts/nb59_raw_auc.py`.

## Leakage audit artifacts

These are the column lists and per-column adjudication tables referenced
in the manuscript:

| File | Content |
|---|---|
| `src/columns_63k.py` | Exclusion lists used by the pipeline: `CLINVAR_LEAK_COLS`, `ID_TEXT_TRANSCRIPT_COLS`, `LEAKY_META_PREDICTOR_SCORES` / `_RANKSCORES` / `_PREDS`, `NB51_ADDITIONAL_ID_LEAK_COLS`, `NB56_ID_LEAK_COLS`, `NB56_DISPUTED_COLS` |
| `results/v31_63k_prep/nb50_column_lists.json` | Round 1 (schema-based) column lists: meta-predictor scores (33), rank scores (24), predictions (6), constant (70) and duplicate columns |
| `results/v32_63k_audit/nb51_high_auc_classification.csv` | Every column with univariate AUC > 0.95 and its category (`meta_predictor`, `population_freq`, `functional_assay`, `UNKNOWN_INVESTIGATE`) |
| `results/v37_63k_id_leak_rerun/nb56_column_adjudication.csv` | Round 2 per-column adjudication of identifier and literature-reference columns. `category`: `KESIN` = definite leak, `TARTISMALI` = disputed. `gerekce` = rationale (in Turkish). `in_nb54_final_200` marks columns that were in the final 200-feature model |
| `results/v37_63k_id_leak_rerun/nb56_feature_list_{B,C}.json` | Feature lists of the rerun arms |

## Repository layout

```
config.py        paths, seed, Optuna budgets
src/             column definitions, feature engineering, models, metrics, stacking
notebooks/       numbered experiments (see tables above)
scripts/         stand-alone workers and checks
results/         per-experiment outputs (CSV / JSON / PNG)
reports/         auto-generated PDF reports per experiment
models/          saved models (large encoders excluded, see .gitignore)
```

## License

Code: MIT (see `LICENSE`).
