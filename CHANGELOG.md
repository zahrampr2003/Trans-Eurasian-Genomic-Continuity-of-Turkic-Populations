# Changelog

All notable changes to this repository are documented in this file.

## [2.0.0] - 2026-12-15

Methodological hardening and reproducibility release following post-publication research integrity audit remediation across all eight forensic vectors. All primary scientific conclusions were preserved or strengthened on the empirical GRCh37 PLINK datasets ($N = 907$, `268,749` autosomal SNPs).

### Fixed & Remediated
1. **Stage 1 Boundary Overlap Audit (`src/stage1_masking.py`, `src/plotting.py`):** Removed tautological specificity (`1.000` by construction) and misnamed posterior-mean "sensitivity" metrics; replaced with label-blind non-Turkic boundary containment (`83.5%`), Turkic overlap rate (`36.8%`), exact Western Turkic counts (`n = 60` total, `n = 2` outside boundary), and factual West-Eurasian genetic-space overlap labeling in Figure 1C.
2. **Cohort Split Provenance & Generalization Audits (`src/io_plink.py`, `src/stage4_ibs_alder.py`, `src/stage6_benchmark.py`, `src/plotting.py`):** Renamed internal population-stratified 60%/20%/20% splits factually (`Layer2_Discovery_Split`, `Layer3_Holdout_Split1`, `Layer4_Holdout_Split2`) and added `results/tables/supp_sensitivity_lopo_and_cross_panel.tsv` (Supplementary Table S4) reporting 43-fold LOPO (`0.751` ElasticNet / `0.716` XGBoost), 5-fold population GroupKFold (`0.746 / 0.712`), 4-fold Leave-One-Panel-Out transfer, and Geography+Batch-only baselines (`0.783 / 0.789`).
3. **100% Fully Nested Discovery OOF CV (`src/stage5_stability.py`, `src/stage6_benchmark.py`):** Nested Discovery 4-pole NNLS fitting, IBS 90th-percentile threshold estimation, FWL orthogonalization, and 250-bootstrap ElasticNet feature selection strictly inside every outer and inner Discovery OOF fold (SuperLearner nested OOF AUROC = `0.8797`; Holdout Split 1 = `0.8551`, Split 2 = `0.8897`, Pooled Holdout = `0.8712`).
4. **Exact Convex Simplex QP & Busing-Weighted $f_4$ (`src/stage3_deconvolution.py`, `src/reporting.py`):** Replaced ad-hoc shifted/clipped NNLS with exact vectorized KKT convex simplex-constrained least squares ($r = 0.953$ with the 18k-SNP Steppe axis; `27/28` directional agreement with $f_4$, resolving Kurds/Lezgins/Tajiks inversions), upgraded 5-Mb block jackknife to Busing et al. (1999) SNP-count-weighted variance, and removed the ungrounded `1.15 * ssm` heuristic and ancient-DNA aliases from Main Table 1.
5. **Unpenalized MLE Multivariable Independence Audit (`src/stage7_xai_fairness.py`, `configs/pipeline_config.yaml`):** Replaced L2-penalized (`C = 0.65`) MAP regression, `[0.05, 0.95]` probability clipping, and `+1.5 * I` Fisher ridge with unpenalized MLE (`C = 1e9`, `fisher_ridge = 0.0`) and centered `z_lat * z_lon` interaction (Holdout-only $N = 290$ LRT $\chi^2 = 67.05$, $p = 2.65 \times 10^{-16}$, adjusted OR = `6.40 [3.76–10.91]`; Pooled $N = 795$ LRT $\chi^2 = 172.07$, $p = 2.61 \times 10^{-39}$).
6. **Out-of-Sample Holdout XAI & Stratum Fairness (`src/stage7_xai_fairness.py`, `src/plotting.py`):** Moved TreeSHAP, 256-step BINN Integrated Gradients, and 30-repeat permutation Brier strictly to the sequestered Holdout cohort ($N = 290$; `SHAP-Brier rho = +0.5238`, `SHAP-IG rho = +0.3571`), removed the artificial `1e-5` permutation floor, reported Pooled and Holdout-only stratum AUROCs separately in `stage7_geographic_stratum_fairness.tsv` and Figure 8B, and displayed both rank correlations in Figure 7B.
7. **Contiguity-Guarded IBS, Pair-Count-Weighted ALDER & Figure 3A Error Bars (`src/io_plink.py`, `src/stage4_ibs_alder.py`, `src/plotting.py`):** Enforced `3.0 Mb` maximum inter-SNP gap, $\ge 3$ SNPs per run, and consistent `1.0 Mb/cM` scaling for Steppe IBS runs; upgraded 22-chromosome ALDER aggregation and LOCO jackknife to pair-count weighting with optimizer-boundary/decay-Z guards (`Azerbaijanis: 1063 CE`, `Anatolian Turks: 1204 CE`); added `results/tables/supp_sensitivity_alder_controls_and_dmin.tsv` (Supplementary Table S5); replaced arbitrary `SD / 4.0` bars in Figure 3A with exact `1.96 * SE` (95% CI).
8. **Artifact Serialization & Verification (`tests/test_stats_and_models.py`, `results/json/artifact_sha256_manifest.tsv`):** Regenerated all persisted `models/*.joblib` and `models/*.pt` artifacts under the current `src.*` layout, added unit tests for simplex QP, IBS contiguity guard, and model deserialization (`11/11` passing), and refreshed the `58/58` SHA-256 manifest.

### Documentation & Release Packaging
- Updated `README.md` with v2.0.0 ground-truth metrics, exact reproduction/SHA-256 verification commands, and six mandatory scope-boundary disclosures.
- Updated `.gitignore` to track publication figures (`figures/*.pdf`, `figures/*.png`) alongside code, configs, tests, and `results/`, while excluding raw PLINK data, logs, caches, and binary model weights.
- Added `CITATION.cff` (v2.0.0) and `CHANGELOG.md` for GitHub release and Zenodo DOI archiving.

## [1.0.0] - 2026-12-10

- Initial modular Python 3.12 repository release (`commit 3bc6708`) with multi-panel PLINK ingestion, Stages 1–7, unit tests, formatted tables, and Figures 1–8.
