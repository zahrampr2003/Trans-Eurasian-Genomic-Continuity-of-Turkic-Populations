# Trans-Eurasian Genomic Continuity of Turkic-Speaking Populations

[![Release](https://img.shields.io/badge/release-v2.0.0-blue.svg)](https://github.com/zahrampr2003/Trans-Eurasian-Genomic-Continuity-of-Turkic-Populations/releases/tag/v2.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

Python 3.12 computational population genomics pipeline for multi-panel PLINK genotype harmonization, symmetric MHC/inversion masking, Frisch-Waugh-Lovell (FWL) geographic and batch orthogonalization, exact convex 5-pole simplex ancestry deconvolution, Busing-weighted 5-Mb block-jackknife Patterson's $f_4$ symmetry testing, pair-count-weighted 22-chromosome ALDER admixture dating, and fully nested cross-validated classification with out-of-sample explainability across Eurasian Turkic-speaking and sympatric populations.

## Cohort & Harmonization Summary

All analyses operate on four published GRCh37/b37 Illumina/1000G-harmonized human SNP-array panels in PLINK 1.9 binary format (`GLOBAL_SEED = 66157`):

- **Total individuals:** $N = 907$ across three reference/evaluation tiers:
  - **Layer 0 (African Outgroup):** $N = 43$ (Yoruba and Ethiopian outgroup samples for $f_4$ rooting and SNP polarization).
  - **Layer 1 (East Steppe / Siberia Reference):** $N = 69$ (Buryats, Mongols, Evenks, Evens, Kets, Nganassans, Nenets, Kalmyks, Koryaks, Chukchis).
  - **Core Eurasian Cohort:** $N = 795$ unique individuals across `43` populations (`296` Turkic-speaking, `499` sympatric non-Turkic; panel sources: `Panel 0 = 271`, `Panel 1 = 204`, `Panel 2 = 24`, `Panel 3 = 296`), partitioned via a deterministic population-stratified 60%/20%/20% internal split into **Layer 2 Discovery Split** ($N = 505$), **Layer 3 Holdout Split 1** ($N = 148$), and **Layer 4 Holdout Split 2** ($N = 142$).
- **Autosomal SNP harmonization:** `268,749` shared autosomal SNPs (chr 1–22) with `0` chromosome mismatches, `0` GRCh37 base-pair mismatches, `0` palindromic A/T or C/G SNPs, `0` incompatible alleles, `243,387` exact-order matches, `25,362` allele-swap flips reconciled, `48,643` transversions, and `0.079%` missingness across the 18,000-SNP autosomal screening matrix (`results/tables/qc_snp_strand_audit.tsv`). Missing genotypes (`0b01`) are preserved as `NaN` during PLINK decoding and imputed using training-fold medians only.
- **Cryptic relatedness (KING-robust kinship):** Across `146,450` Discovery-vs-Holdout pairs (and all `315,615` core pairs), there are `0` duplicate/monozygotic pairs ($\hat{\phi} \ge 0.354$), `3` first-degree pairs (all within Turkmens, max $\hat{\phi} = 0.2556$), `3` second-degree pairs, and `1` third-degree cross-split pair (`results/tables/supp_sensitivity_cryptic_relatedness_ibs.tsv`). Excluding all $\ge$3rd-degree cross-split relatives ($n = 7$) changes pooled Holdout SuperLearner AUROC from `0.8712` to `0.8658` (`results/tables/supp_sensitivity_holdout_unrelated_auroc.tsv`).

## Seven-Stage Methodology & Key Results (v2.0.0)

| Stage | Module | Methodological Design | Key Verified Outputs (`pipeline_results.json`) |
| :--- | :--- | :--- | :--- |
| **1** | `src/stage1_masking.py` | Symmetric masking of Chr6 MHC/HLA (`25–35 Mb`) and `chr8p23.1`/`chr17q21.31` inversions (`120` neutral vs. `30` MHC windows); non-destructive label-blind West-Eurasian genetic-space overlap audit fitted on Discovery (`PCA + MinCovDet + GMM`). | Neutral OOF AUROC = `0.7517` vs. MHC/HLA-only = `0.5772` (DeLong $Z = 5.75$, $p = 8.92 \times 10^{-9}$). Non-Turkic boundary containment = `83.5%`; Turkic overlap = `36.8%` (`70/20/19` in L2/L3/L4, mean posterior = `0.9945`); primary `.fam` labels retained unaltered. |
| **2** | `src/stage2_orthogonalize.py` | Out-of-fold Frisch-Waugh-Lovell partitioned Gram orthogonalization ($\Omega_k$, $\lambda = 80$) removing linear spatial (`Latitude`, `Longitude`, `Lat*Lon/100`) and panel-batch (`Batch1–Batch3`) variance from neutral and housekeeping windows. | Housekeeping negative-control false positives = `0/10` (`min BH-FDR q = 0.295`); OOF Discovery vs. Holdout effect replication $r = 0.6676$ (Split 1, $p = 8.27 \times 10^{-17}$) and $r = 0.6585$ (Split 2, $p = 2.99 \times 10^{-16}$). |
| **3** | `src/stage3_deconvolution.py` | Exact vectorized KKT convex 5-pole simplex QP ($\min_{\mathbf{w} \ge 0, \sum w_k = 1} \|\mathbf{S}\mathbf{w}-\mathbf{x}\|_2^2$) on neutral windows; 18,000-SNP Patterson's $f_4(\text{Outgroup}, \text{Steppe}; \text{Neighbor}, \text{Turkic})$ with Busing et al. (1999) SNP-count-weighted 5-Mb block jackknife, Hudson $F_{ST}$, and strand/transversion sensitivity. | Simplex East-Steppe weights correlate at $r = 0.953$ with the 18k-SNP Steppe axis and agree in direction with $f_4$ in `27/28` regional pairs (e.g., Azerbaijanis `5.7%` vs. Kurds `0.5%`, Armenians `0.5%`, Georgians `1.5%`, Iranians `3.5%`; Anatolian Turks `5.5%` vs. Greeks `2.4%`; Kumyks `5.4%` vs. Lezgins `3.9%`). Across `28` contrasts: $f_4\ Z \in [+0.63, +53.92]$ (`27/28` with $Z > +4.4$); exact-order $r = 0.9993$, transversion-only $r = 0.9924$. |
| **4** | `src/stage4_ibs_alder.py` & `src/io_plink.py` | Contiguity-guarded within-chromosome Steppe IBS run sharing (`max_gap = 3.0 Mb`, $\ge 3$ consecutive informative SNPs, `1.0 Mb/cM`); pair-count-weighted 22-chromosome ALDER weighted LD decay + leave-one-chromosome-out (LOCO) jackknife (`29 yr/gen`, `1950 CE` reference, optimizer-boundary guard `2.5 < g < 145` and `g_Z >= 2.0`), plus sympatric non-Turkic controls and `d_min = 0.5 vs. 1.0 cM` audit. | `10/11` Turkic groups show significant medieval admixture decay (e.g., Azerbaijanis `30.6 ± 8.3 gen` = `1063 CE [591–1535 CE]`, $R^2 = 0.641$; Anatolian Turks `25.7 ± 3.7 gen` = `1204 CE [995–1412 CE]`, $R^2 = 0.762$; Bashkirs `1157 CE`; Uzbeks `1076 CE`; Kyrgyz/Karakalpaks `962 CE`; Gagauz unresolved). All `10/10` significant Turkic dates persist at `d_min = 1.0 cM`, while `7/9` non-Turkic controls are `Weak/Noisy`. |
| **5** | `src/stage5_stability.py` | 1,000-iteration randomized ElasticNet stability selection with fold-isolated NNLS poles, IBS thresholds, and $\Omega_k$ inside 5-fold 1-SE inner CV. | Max inner CV AUROC = `0.8656 ± 0.0089` (1-SE cutoff = `0.8567`); locked parsimonious signature $k^* = 8$: `NNLS_East_Steppe_Siberia_Ref`, `IBD_2_to_5cM`, `Chr16_rs10431909`, `Chr02_rs13427419`, `IBD_1_to_2cM`, `NNLS_Forest_Steppe_NE_Euro_Ref`, `IBD_gt_5cM`, `Chr21_rs460640`. |
| **6** | `src/stage6_benchmark.py` & `src/models_binn.py` | Fully nested 5×5 Discovery OOF CV (nesting NNLS poles, IBS cutoffs, $\Omega_k$, ElasticNet feature selection, scalers, base models, Platt calibration, and stacking inside every fold), locked evaluation on Holdout Split 1/2, plus unseen-population 43-fold LOPO, 5-fold population GroupKFold, 4-fold Leave-One-Panel-Out, and Geography+Batch-only baselines. | SuperLearner AUROC: Nested Discovery OOF = `0.880` (`[0.848–0.910]`), Holdout Split 1 = `0.855` (`[0.788–0.913]`), Holdout Split 2 = `0.890` (`[0.829–0.938]`), Pooled Holdout = `0.871` (vs. HLA-only `0.569 / 0.636 / 0.511`; Geography+Batch-only `0.783 / 0.789`, pooled `0.786`). Unseen-population 43-fold LOPO = `0.751` (ElasticNet) / `0.716` (XGBoost); 5-fold GroupKFold = `0.746 / 0.712`; Leave-One-Panel-Out = `0.664` (`Panel 0`), `0.770` (`Panel 1`), `0.519–0.607` (`Panel 2`, $n = 24$), `0.894` (`Panel 3`). |
| **7** | `src/stage7_xai_fairness.py` | Unpenalized MLE multivariable logistic regression (`C = 1e9`, `fisher_ridge = 0.0`, centered `z_lat * z_lon`) + Wilks LRT on Holdout-only ($N = 290$) and Pooled ($N = 795$) cohorts; out-of-sample Holdout ($N = 290$) TreeSHAP, 256-step BINN Integrated Gradients, and 30-repeat permutation Brier; Pooled and Holdout geographic stratum AUROCs. | Holdout-only LRT $\chi^2 = 67.05$ ($p = 2.65 \times 10^{-16}$), adjusted OR = `6.40 [3.76–10.91]` per SD ($Z = 6.82$, $p = 9.02 \times 10^{-12}$); Pooled LRT $\chi^2 = 172.07$ ($p = 2.61 \times 10^{-39}$); all panel-batch indicators null ($p > 0.28$). Holdout XAI concordance: SHAP–Brier $\rho = +0.5238$, SHAP–IG $\rho = +0.3571$. Holdout stratum AUROCs: Central Asia `0.898`, Volga-Ural `0.872`, Iran-Caucasus `0.870`, North Caucasus `0.808`, Balkans-West (`n = 4` Turkic) `0.668`. |

## Repository Structure

```text
Trans-Eurasian-Genomic-Continuity-of-Turkic-Populations/
├── configs/
│   └── pipeline_config.yaml                  # Paths, seed (66157), hyperparameters, population & contrast maps
├── src/
│   ├── __init__.py
│   ├── config.py                             # YAML/CLI config loader, deterministic seeding, GPU/CPU detection
│   ├── io_plink.py                           # PLINK .bed/.bim/.fam decoding, strand QC, IBS runs, KING kinship
│   ├── stats_utils.py                        # Exact t/log10p, JZS BF10 quadrature, Cliff's delta, DeLong, cNRI/IDI
│   ├── stage1_masking.py                     # MHC/inversion masking & label-blind boundary overlap audit
│   ├── stage2_orthogonalize.py               # Out-of-fold FWL regional and panel-batch orthogonalization (Omega_k)
│   ├── stage3_deconvolution.py               # Exact KKT 5-pole simplex QP, Busing-weighted 5-Mb jackknife f4, Fst
│   ├── stage4_ibs_alder.py                   # Steppe IBS spectra, carrier enrichment, pair-weighted 22-chr ALDER
│   ├── stage5_stability.py                   # 1,000-iteration randomized ElasticNet stability & fold feature builders
│   ├── models_binn.py                        # PyTorch BINN, ElasticNet/XGBoost/LightGBM wrappers, Platt calibration
│   ├── stage6_benchmark.py                   # Fully nested 5x5 OOF CV, Holdout Split 1/2, LOPO & cross-panel audits
│   ├── stage7_xai_fairness.py                # Out-of-sample Holdout XAI, subgroup fairness & unpenalized MLE LRTs
│   ├── plotting.py                           # Vector PDF & 1200-DPI PNG generation for Figures 1-8
│   └── reporting.py                          # JSON summary, Main/Supplementary TSV & Markdown tables, SHA-256 manifest
├── tests/
│   ├── test_plink_and_strand_qc.py                 # PLINK 2-bit decoding and 4-panel strand/allele QC tests
│   ├── test_split_isolation_and_orthogonalize.py   # Fold disjointness, FWL covariates, and frozen purifier tests
│   └── test_stats_and_models.py                    # Statistical primitives, simplex QP, IBS guard & model reload tests
├── results/
│   ├── json/
│   │   ├── pipeline_results.json                   # Complete structured numerical summary across Stages 1-7
│   │   └── artifact_sha256_manifest.tsv            # SHA-256 digests and sizes across all 58 generated artifacts
│   └── tables/                                     # Main Tables 1-3, Supplementary Tables S1-S5 & per-stage TSVs
├── figures/                                        # Figures 1-8 in vector PDF and 1200-DPI PNG
├── run_pipeline.py                                 # CLI entrypoint
├── requirements.txt                                # Pinned Python 3.12 dependencies
├── CITATION.cff                                    # Citation File Format metadata (v2.0.0)
├── CHANGELOG.md                                    # Release history and v2.0.0 audit remediation summary
├── LICENSE                                         # MIT License
├── .gitignore
└── README.md
```

## Data Availability

Raw genotype datasets are not redistributed in this repository (excluded via `.gitignore`). Download the four published GRCh37/b37 PLINK 1.9 binary panels from their original public sources:

| Panel (`Panel_Source`) | Expected Local Filenames | Public Source / Accession | Reference |
| :--- | :--- | :--- | :--- |
| Turkic (`0`) | `turkic.{bed,bim,fam}` | NCBI GEO [`GSE66157`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66157); Estonian Biocentre ([`evolbio.ut.ee`](https://evolbio.ut.ee/)) | Yunusbayev et al. (2015), *PLOS Genetics* |
| Caucasus (`1`) | `caucasus_paper_data_dbSNP-b131_pos-b37_1KG_strand.{bed,bim,fam}` | Estonian Biocentre ([`evolbio.ut.ee/caucasus/`](https://evolbio.ut.ee/caucasus/)) | Yunusbayev et al. (2012), *Mol. Biol. Evol.* |
| Afghan (`2`) | `afghan.{bed,bim,fam}` | Estonian Biocentre ([`evolbio.ut.ee/afghan/`](https://evolbio.ut.ee/afghan/)) | Haber et al. (2012), *PLOS ONE* |
| Khazar3 (`3`) | `full_data_panel_for_khazar_paper/khazar3_1-22_maf0.01mind0.035geno0.005.{bed,bim,fam}` | Estonian Biocentre ([`evolbio.ut.ee`](https://evolbio.ut.ee/)) | Behar et al. (2013), *Human Biology* |

Place the downloaded files in `data/raw/` (or directly in `data/`; `src/io_plink.py` searches `data/raw/` first and falls back to `data/` without making network requests):

```text
data/raw/
├── turkic.{bed,bim,fam}
├── caucasus_paper_data_dbSNP-b131_pos-b37_1KG_strand.{bed,bim,fam}
├── afghan.{bed,bim,fam}
└── full_data_panel_for_khazar_paper/
    └── khazar3_1-22_maf0.01mind0.035geno0.005.{bed,bim,fam}
```

## Installation & Reproduction

Python 3.12 is recommended. CUDA acceleration is used automatically for PyTorch BINN and XGBoost when available; CPU execution is supported automatically otherwise.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 1. Run Unit & Integrity Tests (`11/11` tests)

```bash
pytest -q
```

### 2. Run the Full End-to-End Pipeline

```bash
python run_pipeline.py --config configs/pipeline_config.yaml
```

Optional CLI overrides:

```bash
python run_pipeline.py \
  --config configs/pipeline_config.yaml \
  --data-dir /path/to/plink_data \
  --output-dir /path/to/outputs \
  --seed 66157 \
  --skip-figures
```

Running `run_pipeline.py` regenerates the ignored local directories (`data/processed/`, `models/`, and `logs/`) alongside `results/` and `figures/`.

### 3. Verify SHA-256 Artifact Manifest (`58/58` artifacts)

After a full local run (covering all `58` entries across `data/processed/`, `models/`, `results/`, and `figures/`), verify byte sizes and SHA-256 digests:

```bash
python -c "
import hashlib, pandas as pd
from pathlib import Path
root = Path('.')
man = pd.read_csv('results/json/artifact_sha256_manifest.tsv', sep='\t')
mismatches = [
    r['Relative_Path'] for _, r in man.iterrows()
    if not (root / r['Relative_Path']).exists()
    or hashlib.sha256((root / r['Relative_Path']).read_bytes()).hexdigest() != r['SHA256_Digest']
    or (root / r['Relative_Path']).stat().st_size != int(r['Size_Bytes'])
]
print(f'Verified {len(man) - len(mismatches)}/{len(man)} artifacts; mismatches={len(mismatches)}')
assert not mismatches, f'Failed artifacts: {mismatches}'
"
```

On a fresh GitHub clone (before running `run_pipeline.py` locally), the `40` tracked artifacts in `results/` and `figures/` can be verified directly against the same manifest by filtering `Relative_Path` to `results/` and `figures/`.

## Data Provenance & Inherent Scope Boundaries

The following six methodological scope boundaries reflect inherent properties of the empirical SNP-array datasets and study design and should be preserved when interpreting outputs:

1. **Internal Stratified Splits vs. Unseen-Population Generalization:** Layers 2, 3, and 4 are deterministic population-stratified 60%/20%/20% internal splits across the 43 pooled Eurasian populations from four harmonized panels rather than independently recruited external cohorts. Because within-population splits share population centroids across training and holdout sets (where geography and panel batch alone reach AUROC `0.783–0.789`), zero-population-overlap generalization is explicitly audited via 43-fold LOPO (`0.751` ElasticNet / `0.716` XGBoost), 5-fold population GroupKFold (`0.746 / 0.712`), and 4-fold Leave-One-Panel-Out transfer (`results/tables/supp_sensitivity_lopo_and_cross_panel.tsv`).
2. **Modern Proxy Reference Poles (No Ancient DNA):** The 5-pole simplex QP models contemporary autosomal allele dosages against modern Eurasian proxy panels (Layer 1 Siberian/East Steppe reference and four Discovery West Eurasian clusters) rather than ancient DNA (`aDNA`) genomes. East-Steppe simplex shares quantify affinity along the modern East-West Steppe cline and are not direct ancient medieval source ancestry estimates without formal `qpAdm`/aDNA modeling.
3. **Unphased SNP-Array IBS Runs & Physical-to-Genetic Mapping:** Because all four PLINK `.bim` files carry zeroed centiMorgan columns (`cM = 0`), ALDER and Steppe IBS runs approximate genetic distance from GRCh37 physical coordinates (`1.0 Mb/cM`). Unphased SNP-array genotypes measure high-concordance identity-by-state (`IBS`) allele-sharing runs (constrained by a `3.0 Mb` maximum inter-SNP gap and $\ge 3$ consecutive markers) rather than phased identity-by-descent (`IBD`) haplotypes; absolute cM sums and calendar dates (assuming `29 yr/generation`) carry uncertainty from recombination-rate heterogeneity and multi-pulse admixture.
4. **ALDER Sympatric Negative Controls & Regional Power Limits:** At `d_min = 1.0 cM` (`results/tables/supp_sensitivity_alder_controls_and_dmin.tsv`), `7/9` sympatric non-Turkic controls yield `Weak/Noisy` fits, whereas Central Asian Tajiks (`19.5%` East-Steppe simplex share, `~1251 CE`) and Iranians (`~63 CE`, weak $R^2 = 0.229$) exhibit detectable East-Steppe LD decay consistent with historical Steppe contact in non-Turkic speakers. Balkars vs. North Ossetians ($f_4\ Z = +0.63$) and small-sample Balkans-West Gagauz ($n = 12$ total, $n = 4$ holdout; Holdout AUROC = `0.668`, ALDER unresolved) represent demographic boundaries near SNP-array detection limits.
5. **Partial Feature Orthogonalization & Feature Collinearity:** Stage 2 FWL orthogonalization ($\Omega_k$) removes linear geographic and panel-batch variance from the 120 neutral autosomal windows (`mean |r| < 0.09` on Holdout), whereas simplex ancestry weights (`NNLS`) and Steppe IBS run bins intentionally preserve the macro-geographic Steppe cline (`r_Lon = 0.42–0.70`). Unpenalized MLE multivariable logistic regression on Holdout-only samples ($N = 290$) confirms statistical independence beyond latitude, longitude, their centered interaction, and all panel indicators (LRT $\chi^2 = 67.05$, $p = 2.65 \times 10^{-16}$; adjusted OR = `6.40 [3.76–10.91]`). Moderate cross-method XAI rank correlations (`SHAP-Brier +0.52`, `SHAP-IG +0.36`) reflect collinearity among the three IBS bins and `NNLS_East_Steppe_Siberia_Ref`.
6. **Cryptic Relatedness:** Full pairwise KING-robust kinship screening confirms `0` duplicate/MZ pairs across all `315,615` core pairs and `3` first-degree (all Turkmens) plus `3` second-degree Discovery–Holdout pairs; excluding all $\ge$3rd-degree cross-split relatives ($n = 7$) leaves pooled Holdout SuperLearner AUROC virtually unchanged (`0.8712` vs. `0.8658`).

## Citation

If you use this codebase or summary outputs, please cite the software metadata in [`CITATION.cff`](CITATION.cff) alongside the four original genotyping panel publications listed under Data Availability.
