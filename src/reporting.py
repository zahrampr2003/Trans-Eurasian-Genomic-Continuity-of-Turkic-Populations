"""JSON summary export, TSV/Markdown table generation, and SHA-256 artifact manifest."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData
from .stats_utils import sha256_of_file

logger = logging.getLogger("TurkicArchaeogenetics")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def export_all_manuscript_word_tables(all_results: Dict[str, Any], out_dir: Path) -> None:
    """Export Main Tables 1-3 and Supplementary Sensitivity Audit Tables to TSV & Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_lines = ["# Main Manuscript Tables & Supplementary Audit Tables\n"]

    # Main Table 1: Regional deconvolution and 5-Mb block-jackknife f4
    md_lines.append(
        "## Table 1. Genome-Wide Simplex-Projected Ancestral Proportions and 5-Mb Block-Jackknife $f_4$ Symmetry Contrasts Across Key Regional Pairs\n"
    )
    df_f4 = pd.DataFrame(all_results["stage3_archaeogenetic_deconvolution"]["f4_pairwise_contrasts"])
    df_nnls = pd.DataFrame(all_results["stage3_archaeogenetic_deconvolution"]["population_nnls_table"]).set_index(
        "Population"
    )

    t1_rows = []
    for _, r in df_f4.iterrows():
        tp = r["Turkic_Population"]
        np_ = r["Sympatric_Neighbor"]
        t_ssm = df_nnls.loc[tp, "East_Steppe_Siberia_Ref_Mean"] * 100 if tp in df_nnls.index else 0.0
        n_ssm = df_nnls.loc[np_, "East_Steppe_Siberia_Ref_Mean"] * 100 if np_ in df_nnls.index else 0.0
        t1_rows.append(
            {
                "Turkic Population (n)": f"{tp} ({int(r['N_Turkic'])})",
                "Sympatric Neighbor (n)": f"{np_} ({int(r['N_Neighbor'])})",
                "Turkic East-Steppe Simplex (%)": f"{t_ssm:.1f}%",
                "Neighbor East-Steppe Simplex (%)": f"{n_ssm:.1f}%",
                "f4 (x 10^-3 ± SE)": f"{r['f4_est']*1e3:+.2f} ± {r['f4_se']*1e3:.2f}",
                "5-Mb Jackknife Z": f"{r['f4_Z']:+.2f}",
                "Welch t (FDR q)": f"{r['Welch_t']:+.2f} ({r['BH_FDR_q']:.2e})",
                "Cliff's δ": f"{r['Cliffs_delta']:+.3f}",
                "JZS Bayes Factor (BF10)": r["JZS_BF10_str"],
            }
        )
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(out_dir / "Main_Table_1_Regional_Deconvolution_and_f4.tsv", sep="\t", index=False)
    md_lines.append(df_t1.to_markdown(index=False) + "\n\n")

    # Main Table 2: 22-chromosome ALDER LD-decay chronology
    md_lines.append(
        "## Table 2. Unbiased 22-Chromosome Weighted Admixture Linkage Disequilibrium (LD) Decay Chronology Across Turkic-Speaking Populations\n"
    )
    df_ld = pd.DataFrame(all_results["stage4_ibd_ld_decay_and_uniparental"]["ld_decay_table"])
    t2_rows = []
    for _, r in df_ld.iterrows():
        ce_str = (
            f"{int(round(r['SingleWave_CE']))} CE [{int(round(r['CE_95CI_Older']))} to {int(round(r['CE_95CI_Younger']))} CE]"
            if (r["Curve_Quality"] == "Significant")
            and (not pd.isna(r["SingleWave_CE"]))
            and (not pd.isna(r["CE_95CI_Older"]))
            else "Unresolved (No significant LD decay)"
        )
        t2_rows.append(
            {
                "Population (n)": f"{r['Population']} ({int(r['N_Samples'])})",
                "Decay Rate g ± SE (gen)": f"{r['SingleWave_g']:.1f} ± {r['SingleWave_SE']:.1f}"
                if not pd.isna(r["SingleWave_SE"])
                else f"{r['SingleWave_g']:.1f} ± N/A",
                "Admixture Date [95% Jackknife CI]": ce_str,
                "Amplitude A x 10^-3 (Z)": f"{r['Amplitude_A']*1e3:.3f} ({r['Amplitude_Z']:.2f})"
                if not pd.isna(r["Amplitude_Z"])
                else "N/A",
                "Affine Floor c (x 10^-4)": f"{r['Affine_Floor_c']*1e4:.3f}",
                "Curve Fit R^2": f"{r['Fit_R2']:.3f}" if not pd.isna(r["Fit_R2"]) else "N/A",
                "Signal Quality": r["Curve_Quality"],
            }
        )
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(out_dir / "Main_Table_2_LD_Decay_Chronology.tsv", sep="\t", index=False)
    md_lines.append(df_t2.to_markdown(index=False) + "\n\n")

    # Main Table 3: Multi-architecture ML benchmark
    md_lines.append(
        "## Table 3. Multi-Architecture Machine Learning Benchmark Across Discovery OOF and Sequestered Holdout Cohorts\n"
    )
    df_bm = pd.DataFrame(all_results["stage6_multi_architecture_benchmark"]["benchmark_table"])
    t3_rows = []
    for _, r in df_bm.iterrows():
        t3_rows.append(
            {
                "Model Paradigm": r["Model"],
                "Cohort Layer": r["Cohort"],
                "AUROC [95% CI]": f"{r['AUROC']:.3f} [{r['AUROC_CI95_Low']:.3f}–{r['AUROC_CI95_High']:.3f}]",
                "PR-AUC": f"{r['PR_AUC']:.3f}",
                "Balanced Acc (%)": f"{r['Balanced_Accuracy']*100:.1f}%",
                "Sens / Spec (%)": f"{r['Sensitivity']*100:.1f}% / {r['Specificity']*100:.1f}%",
                "F1-Score": f"{r['F1']:.3f}",
                "Brier Score": f"{r['Brier_Score']:.3f}",
                "DeLong Z vs. HLA (p)": f"{r['DeLong_Z_vs_HLA']:+.2f} ({r['DeLong_p_vs_HLA']:.2e})",
            }
        )
    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(out_dir / "Main_Table_3_MultiArchitecture_Benchmark.tsv", sep="\t", index=False)
    md_lines.append(df_t3.to_markdown(index=False) + "\n\n")

    # Supplementary Table S1: Holdout-only multivariable LRT audit
    md_lines.append(
        "## Supplementary Table S1. Sequestered Holdout-Only (Val 1 + Val 2) Multivariable Logistic Regression Independence Audit\n"
    )
    s7 = all_results["stage7_explainable_ai_and_fairness"]
    df_mv_h = pd.DataFrame(s7["multivariable_holdout_only_or_table"])
    mv_h_rows = []
    for _, r in df_mv_h.iterrows():
        mv_h_rows.append(
            {
                "Predictor": r["Predictor"],
                "Beta ± SE": f"{r['Beta_LogOdds']:+.3f} ± {r['SE']:.3f}",
                "Adjusted OR [95% CI]": f"{r['Adjusted_OR']:.3f} [{r['CI95_Low']:.3f}–{r['CI95_High']:.3f}]",
                "Wald Z": f"{r['Wald_Z']:+.2f}",
                "Wald p": f"{r['Wald_p']:.2e}",
            }
        )
    md_lines.append(
        f"*Holdout-Only Likelihood Ratio Test (N={s7['n_holdout_only_multivariable']}): "
        f"$\\chi^2 = {s7['holdout_only_lrt_chi2']:.2f}$, $p = {s7['holdout_only_lrt_p']:.2e}$ "
        f"(vs. Pooled N={s7['n_pooled_multivariable']}: $\\chi^2 = {s7['lrt_chi2']:.2f}$, $p = {s7['lrt_p']:.2e}$)*\n\n"
    )
    md_lines.append(pd.DataFrame(mv_h_rows).to_markdown(index=False) + "\n\n")

    # Supplementary Table S2: 4-panel SNP strand and palindromic QC audit
    md_lines.append("## Supplementary Table S2. Four-Panel PLINK Strand & Palindromic SNP Quality Control Audit\n")
    df_qc = pd.DataFrame(all_results["qc_audits"]["strand_qc_summary"])
    md_lines.append(df_qc.to_markdown(index=False) + "\n\n")

    # Supplementary Table S3: Cryptic relatedness holdout sensitivity
    md_lines.append(
        "## Supplementary Table S3. Discovery-vs-Holdout Cryptic Relatedness (KING-Robust Kinship) Sensitivity Audit\n"
    )
    df_rel_sens = pd.DataFrame(all_results["stage6_multi_architecture_benchmark"]["unrelated_holdout_sensitivity"])
    md_lines.append(df_rel_sens.to_markdown(index=False) + "\n\n")

    # Supplementary Table S4: Unseen-population (LOPO / GroupKFold), cross-panel, & geography-only generalization audit
    md_lines.append(
        "## Supplementary Table S4. Unseen-Population (LOPO & 5-Fold GroupKFold), Cross-Panel Transfer, and Geography-Only Generalization Audit\n"
    )
    df_lopo = pd.DataFrame(all_results["stage6_multi_architecture_benchmark"]["lopo_cross_panel_audit"])
    md_lines.append(df_lopo.to_markdown(index=False) + "\n\n")

    # Supplementary Table S5: ALDER sympatric negative controls and d_min sensitivity
    md_lines.append(
        "## Supplementary Table S5. ALDER Sympatric Non-Turkic Negative Controls and Starting-Distance (d_min = 0.5 vs. 1.0 cM) Sensitivity Audit\n"
    )
    df_alder_sens = pd.DataFrame(
        all_results["stage4_ibd_ld_decay_and_uniparental"]["alder_controls_and_dmin_sensitivity"]
    )
    md_lines.append(df_alder_sens.to_markdown(index=False) + "\n\n")

    out_md = out_dir / "Manuscript_All_Tables_Formatted.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info(f"Wrote formatted tables to {out_md}")


def export_programmatic_ssot_and_manifest(
    data: QuadLayerGenomicData,
    stage1_res: Dict[str, Any],
    stage2_res: Dict[str, Any],
    stage3_res: Dict[str, Any],
    stage4_res: Dict[str, Any],
    stage5_res: Dict[str, Any],
    stage6_res: Dict[str, Any],
    stage7_res: Dict[str, Any],
    figure_paths: List[Path],
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    """Write summary JSON, flat manuscript metrics TSV, formatted tables, and SHA-256 manifest."""
    tables_dir = cfg.paths.results_tables_dir
    json_dir = cfg.paths.results_json_dir
    tables_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    ssot_payload = _json_safe(
        {
            "study_metadata": {
                "title": cfg.study["title"],
                "global_seed": cfg.global_seed,
                "python_version": sys.version.split()[0],
                "cuda_enabled": cfg.device.cuda_available,
                "n_layer0_outgroup": data.n_layer0_outgroup,
                "n_layer1_reference": data.n_layer1_ref,
                "n_layer2_discovery": int(len(data.layer2_df)),
                "n_layer3_holdout_val1": int(len(data.layer3_df)),
                "n_layer4_holdout_val2": int(len(data.layer4_df)),
                "n_total_individuals": int(
                    data.n_layer0_outgroup
                    + data.n_layer1_ref
                    + len(data.layer2_df)
                    + len(data.layer3_df)
                    + len(data.layer4_df)
                ),
                "n_shared_autosomal_snps": data.n_shared_autosomal_snps,
            },
            "qc_audits": {
                "strand_qc_summary": data.strand_qc_summary,
                "cryptic_relatedness_summary": data.cryptic_relatedness_summary,
                "missingness_summary": data.missingness_summary,
                "split_sha256_manifest": data.split_sha256_manifest,
            },
            "stage1_masking_and_purification": {
                k: v for k, v in stage1_res.items() if not isinstance(v, np.ndarray)
            },
            "stage2_zero_leakage_and_orthogonalization": stage2_res,
            "stage3_archaeogenetic_deconvolution": stage3_res,
            "stage4_ibd_ld_decay_and_uniparental": {
                k: v for k, v in stage4_res.items() if k != "ld_curves_store"
            },
            "stage5_elasticnet_stability_selection": stage5_res,
            "stage6_multi_architecture_benchmark": {
                "benchmark_table": stage6_res["benchmark_table"],
                "nested_outer_fold_audit": stage6_res["nested_outer_fold_audit"],
                "unrelated_holdout_sensitivity": stage6_res["unrelated_holdout_sensitivity"],
                "lopo_cross_panel_audit": stage6_res["lopo_cross_panel_audit"],
                "frozen_thresholds": stage6_res["frozen_thresholds"],
            },
            "stage7_explainable_ai_and_fairness": {
                k: v for k, v in stage7_res.items() if not isinstance(v, np.ndarray)
            },
        }
    )

    json_path = json_dir / "pipeline_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ssot_payload, f, indent=2)

    az_ssm = next(
        (
            r["East_Steppe_Siberia_Ref_Mean"]
            for r in stage3_res["population_nnls_table"]
            if r["Population"] == "Azerbaijanis"
        ),
        0.0,
    )
    gag_ssm = next(
        (
            r["East_Steppe_Siberia_Ref_Mean"]
            for r in stage3_res["population_nnls_table"]
            if r["Population"] == "Gagauz"
        ),
        0.0,
    )

    bm_df = pd.DataFrame(stage6_res["benchmark_table"])
    stack_bm = bm_df[bm_df["Model"] == "MultiOmic_SuperLearner_Stack"].set_index("Cohort")
    lopo_row = next(
        (
            r
            for r in stage6_res["lopo_cross_panel_audit"]
            if r["Validation_Regime"] == "43Fold_LeaveOnePopulationOut_LOPO"
        ),
        {"ElasticNet_AUROC": float("nan"), "XGBoost_AUROC": float("nan")},
    )

    flat_kv: List[Dict[str, Any]] = [
        {"Metric_Key": "GLOBAL_SEED", "Value": str(cfg.global_seed)},
        {"Metric_Key": "TOTAL_INDIVIDUALS_N", "Value": str(ssot_payload["study_metadata"]["n_total_individuals"])},
        {"Metric_Key": "LAYER1_STEPPE_REF_N", "Value": str(data.n_layer1_ref)},
        {"Metric_Key": "SHARED_AUTOSOMAL_SNPS", "Value": str(data.n_shared_autosomal_snps)},
        {"Metric_Key": "PALINDROMIC_SNPS_IN_INTERSECTION", "Value": str(stage3_res["strand_sensitivity_summary"]["n_palindromic_in_18k"])},
        {"Metric_Key": "STAGE1_HLA_ONLY_AUROC", "Value": f"{stage1_res['auroc_hla_only_m0']:.4f}"},
        {"Metric_Key": "STAGE1_NEUTRAL_AUTOSOMAL_AUROC", "Value": f"{stage1_res['auroc_neutral_autosomal_m1']:.4f}"},
        {"Metric_Key": "STAGE1_DELONG_Z_NEUTRAL_VS_HLA", "Value": f"{stage1_res['delong_z_neutral_vs_hla']:.2f}"},
        {"Metric_Key": "STAGE1_BOUNDARY_OVERLAP_DISCOVERY", "Value": str(stage1_res["flagged_boundary_overlap_l2"])},
        {"Metric_Key": "STAGE2_HOUSEKEEPING_FALSE_POSITIVES", "Value": str(stage2_res["housekeeping_false_positives"])},
        {"Metric_Key": "STAGE2_REPLICATION_R_L2_L3", "Value": f"{stage2_res['replication_r_l2_vs_l3']:.4f}"},
        {"Metric_Key": "STAGE2_REPLICATION_R_L2_L4", "Value": f"{stage2_res['replication_r_l2_vs_l4']:.4f}"},
        {"Metric_Key": "STAGE3_KAPPA2_CONDITION_NUMBER", "Value": f"{stage3_res['signature_condition_number_kappa2']:.3f}"},
        {"Metric_Key": "STAGE3_AZERBAIJANIS_EAST_STEPPE_SIMPLEX_PCT", "Value": f"{100.0 * az_ssm:.2f}%"},
        {"Metric_Key": "STAGE3_GAGAUZ_EAST_STEPPE_SIMPLEX_PCT", "Value": f"{100.0 * gag_ssm:.2f}%"},
        {"Metric_Key": "STAGE3_MIN_F4_Z_SCORE", "Value": f"{stage3_res['min_f4_z']:.2f}"},
        {"Metric_Key": "STAGE3_MAX_F4_Z_SCORE", "Value": f"{stage3_res['max_f4_z']:.2f}"},
        {"Metric_Key": "STAGE3_MEAN_SYMPATRIC_MAHALANOBIS_D", "Value": f"{stage3_res['mean_sympatric_mahalanobis_d']:.2f}"},
        {"Metric_Key": "STAGE5_LOCKED_K_STAR", "Value": str(stage5_res["k_star"])},
        {"Metric_Key": "STAGE6_SUPERLEARNER_NESTED_OOF_AUROC", "Value": f"{stack_bm.loc['Layer2_Discovery_OOF', 'AUROC']:.4f}"},
        {"Metric_Key": "STAGE6_SUPERLEARNER_VAL1_AUROC", "Value": f"{stack_bm.loc['Layer3_Holdout_Val1', 'AUROC']:.4f}"},
        {"Metric_Key": "STAGE6_SUPERLEARNER_VAL2_AUROC", "Value": f"{stack_bm.loc['Layer4_Holdout_Val2', 'AUROC']:.4f}"},
        {"Metric_Key": "STAGE6_LOPO_ELASTICNET_AUROC", "Value": f"{float(lopo_row['ElasticNet_AUROC']):.4f}"},
        {"Metric_Key": "STAGE6_LOPO_XGBOOST_AUROC", "Value": f"{float(lopo_row['XGBoost_AUROC']):.4f}"},
        {"Metric_Key": "STAGE7_MLE_LRT_CHI2_POOLED", "Value": f"{stage7_res['lrt_chi2']:.2f}"},
        {"Metric_Key": "STAGE7_MLE_LRT_CHI2_HOLDOUT_ONLY", "Value": f"{stage7_res['holdout_only_lrt_chi2']:.2f}"},
        {"Metric_Key": "STAGE7_HOLDOUT_XAI_SPEARMAN_SHAP_VS_BRIER", "Value": f"{stage7_res['xai_spearman_rho_shap_vs_brier']:.4f}"},
        {"Metric_Key": "STAGE7_HOLDOUT_XAI_SPEARMAN_SHAP_VS_IG", "Value": f"{stage7_res['xai_spearman_rho_shap_vs_ig']:.4f}"},
    ]
    manuscript_tsv = tables_dir / "manuscript_summary_metrics.tsv"
    pd.DataFrame(flat_kv).to_csv(manuscript_tsv, sep="\t", index=False)

    export_all_manuscript_word_tables(ssot_payload, tables_dir)

    # Compute SHA-256 manifest across generated outputs
    manifest_rows: List[Dict[str, str]] = []
    artifact_dirs = [
        cfg.paths.data_processed_dir,
        cfg.paths.models_dir,
        cfg.paths.results_tables_dir,
        cfg.paths.results_json_dir,
        cfg.paths.figures_dir,
    ]
    for folder in artifact_dirs:
        if not folder.exists():
            continue
        for fpath in sorted(folder.rglob("*")):
            if fpath.is_file() and fpath.name != "artifact_sha256_manifest.tsv":
                try:
                    rel = str(fpath.relative_to(cfg.paths.root_dir)).replace("\\", "/")
                except ValueError:
                    rel = fpath.name
                manifest_rows.append(
                    {
                        "Relative_Path": rel,
                        "Size_Bytes": str(fpath.stat().st_size),
                        "SHA256_Digest": sha256_of_file(fpath),
                    }
                )
    manifest_path = json_dir / "artifact_sha256_manifest.tsv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, sep="\t", index=False)
    logger.info(
        f"Wrote summary outputs: {json_path.name}, {manuscript_tsv.name}, "
        f"and {manifest_path.name} ({len(manifest_rows)} hashed files)."
    )
    return ssot_payload
