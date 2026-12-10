# Turkic-Populations: Multi-Cohort Population Genomics Pipeline

Python 3.12 pipeline for multi-panel PLINK genotype quality control, Frisch-Waugh-Lovell geographic and batch orthogonalization, 5-pole simplex NNLS ancestry deconvolution, 5-Mb block-jackknife Patterson's $f_4$ symmetry testing, 22-chromosome ALDER weighted LD decay dating, and nested cross-validated classification across Eurasian Turkic-speaking and sympatric populations. The pipeline analyzes 268,749 shared autosomal SNPs across 907 individuals spanning 43 core Eurasian populations, an East Steppe/Siberia reference panel ($N = 69$), and an African outgroup ($N = 43$).

## Repository Structure

Only source code, configuration, tests, and lightweight numerical summary tables are tracked in this repository:

```text
Turkic-Populations/
├── configs/
│   └── pipeline_config.yaml                  # Paths, seed (66157), hyperparameters, population & contrast maps
├── src/
│   ├── __init__.py
│   ├── config.py                             # YAML/CLI configuration loader, seeding, device detection
│   ├── io_plink.py                           # PLINK .bed/.bim/.fam decoding, strand QC, KING kinship audit
│   ├── stats_utils.py                        # Exact t/log10p, JZS BF10 quadrature, Cliff's delta, DeLong, cNRI/IDI
│   ├── stage1_masking.py                     # MHC/inversion masking comparison and boundary outlier audit
│   ├── stage2_orthogonalize.py               # Out-of-fold FWL regional and panel-batch orthogonalization
│   ├── stage3_deconvolution.py               # 5-pole simplex NNLS, 18k-SNP 5-Mb jackknife f4, Hudson Fst
│   ├── stage4_ibs_alder.py                   # Steppe IBS run spectra, carrier enrichment, 22-chr ALDER LD decay
│   ├── stage5_stability.py                   # 1,000-iteration randomized ElasticNet stability selection & 1-SE rule
│   ├── models_binn.py                        # PyTorch BINN, GBDT/ElasticNet wrappers, Platt calibration, metrics
│   ├── stage6_benchmark.py                   # Nested 5x5 Discovery OOF CV and locked Holdout Val1/Val2 evaluation
│   ├── stage7_xai_fairness.py                # TreeSHAP, 256-step IG, Brier permutation, fairness & LRT audits
│   ├── plotting.py                           # Vector PDF and 1200-DPI PNG generation for Figures 1-8
│   └── reporting.py                          # Summary JSON, TSV/Markdown tables, SHA-256 artifact manifest
├── tests/
│   ├── test_plink_and_strand_qc.py                 # PLINK 2-bit decoding and strand/allele classification tests
│   ├── test_stats_and_models.py                    # Statistical utilities and BINN checkpoint round-trip tests
│   └── test_split_isolation_and_orthogonalize.py   # Fold disjointness, FWL covariates, and frozen purifier tests
├── results/
│   ├── json/
│   │   ├── pipeline_results.json                   # Complete structured numerical summary across Stages 1-7
│   │   └── artifact_sha256_manifest.tsv            # SHA-256 digests of generated outputs
│   └── tables/                                     # Main Tables 1-3, stage summaries, and sensitivity audit TSV/MD files
├── run_pipeline.py                                 # CLI entrypoint
├── requirements.txt                                # Python 3.12 dependencies
├── LICENSE                                         # MIT License
├── .gitignore
└── README.md
```

## Data Availability

Raw genotype datasets are not redistributed in this repository. All analyses use four published Illumina/1000G-harmonized human SNP-array panels in PLINK 1.9 binary format (GRCh37/b37):

| Panel (`Panel_Source`) | Expected Local Filenames | Public Source / Accession | Reference |
| :--- | :--- | :--- | :--- |
| Turkic (`0`) | `turkic.{bed,bim,fam}` | NCBI GEO [`GSE66157`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66157); Estonian Biocentre ([`evolbio.ut.ee`](https://evolbio.ut.ee/)) | Yunusbayev et al. (2015), *PLOS Genetics* |
| Caucasus (`1`) | `caucasus_paper_data_dbSNP-b131_pos-b37_1KG_strand.{bed,bim,fam}` | Estonian Biocentre ([`evolbio.ut.ee/caucasus/`](https://evolbio.ut.ee/caucasus/)) | Yunusbayev et al. (2012), *Mol. Biol. Evol.* |
| Afghan (`2`) | `afghan.{bed,bim,fam}` | Estonian Biocentre ([`evolbio.ut.ee/afghan/`](https://evolbio.ut.ee/afghan/)) | Haber et al. (2012), *PLOS ONE* |
| Khazar3 (`3`) | `full_data_panel_for_khazar_paper/khazar3_1-22_maf0.01mind0.035geno0.005.{bed,bim,fam}` | Estonian Biocentre ([`evolbio.ut.ee`](https://evolbio.ut.ee/)) | Behar et al. (2013), *Human Biology* |

After downloading, place the files in `data/raw/` (or directly in `data/`; `src/io_plink.py` checks `data/raw/` first and falls back to `data/` without attempting network downloads):

```text
data/raw/
├── turkic.{bed,bim,fam}
├── caucasus_paper_data_dbSNP-b131_pos-b37_1KG_strand.{bed,bim,fam}
├── afghan.{bed,bim,fam}
└── full_data_panel_for_khazar_paper/
    └── khazar3_1-22_maf0.01mind0.035geno0.005.{bed,bim,fam}
```

## Installation

Python 3.12 is recommended. A CUDA-capable GPU accelerates PyTorch BINN and XGBoost training; CPU execution is supported automatically if CUDA is unavailable.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Usage

1. Run unit and split-isolation tests:

```bash
pytest tests/
```

2. Execute the pipeline from PLINK ingestion through deconvolution, ALDER dating, nested cross-validation, attribution analysis, figure export, and table generation:

```bash
python run_pipeline.py --config configs/pipeline_config.yaml
```

Optional CLI arguments:

```bash
python run_pipeline.py \
  --config configs/pipeline_config.yaml \
  --data-dir /path/to/plink_data \
  --output-dir /path/to/outputs \
  --seed 66157 \
  --skip-figures
```

## Output Description

Lightweight summary outputs included in this repository allow direct verification of reported manuscript metrics:

- `results/json/pipeline_results.json`: Structured JSON containing study metadata, QC summaries, and numerical results from Stages 1–7.
- `results/json/artifact_sha256_manifest.tsv`: SHA-256 digests and byte sizes recorded for all artifacts produced during a pipeline run.
- `results/tables/Manuscript_All_Tables_Formatted.md`: Formatted Markdown version of Main Tables 1–3 and Supplementary Tables S1–S3.
- `results/tables/Main_Table_1_Regional_Deconvolution_and_f4.tsv`: Population NNLS proportions and 5-Mb block-jackknife $f_4$ contrasts across 28 regional pairs.
- `results/tables/Main_Table_2_LD_Decay_Chronology.tsv`: 22-chromosome leave-one-chromosome-out jackknife ALDER admixture dates.
- `results/tables/Main_Table_3_MultiArchitecture_Benchmark.tsv`: Nested Discovery OOF and locked Holdout Val 1 / Val 2 metrics across all six model paradigms.
- `results/tables/manuscript_summary_metrics.tsv`: Flat key-value summary of headline statistics.
- `results/tables/stage3_*.tsv`, `stage4_chromosome_ld_decay_dating.tsv`, `stage4_*.tsv`, `stage5_*.tsv`, `stage6_*.tsv`, `stage7_*.tsv`: Full per-stage outputs, including TreeSHAP/IG/Brier attributions, geographic fairness strata, pooled (`N = 795`) and holdout-only (`N = 290`) multivariable logistic regression LRTs.
- `results/tables/qc_snp_strand_audit.tsv` & `supp_sensitivity_*.tsv`: Four-panel allele/strand QC, non-palindromic/exact-order/transversion $f_4$ sensitivity, Discovery-vs-Holdout KING-robust kinship audit, and unrelated-only holdout AUROC sensitivity.

Running `run_pipeline.py` locally also regenerates ignored directories (`data/processed/`, `models/`, `figures/`, and `logs/`).
