"""Export manuscript figures 1-8 as vector PDF and 1200-DPI PNG."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData

logger = logging.getLogger("TurkicArchaeogenetics")

DEFAULT_PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "crimson": "#B22222",
    "amber": "#D97706",
    "purple": "#6D28D9",
    "slate": "#475569",
    "light_grey": "#E2E8F0",
    "emerald": "#059669",
}


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_dual_format_figure(
    fig: plt.Figure, figures_dir: Path, stem_name: str, dpi_png: int = 1200
) -> Tuple[Path, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem_name}.pdf"
    png_path = figures_dir / f"{stem_name}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=dpi_png, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved figure: {pdf_path.name}, {png_path.name} ({dpi_png} DPI)")
    return pdf_path, png_path


def generate_all_8_publication_figures(
    data: QuadLayerGenomicData,
    stage1_res: Dict[str, Any],
    stage2_res: Dict[str, Any],
    stage3_res: Dict[str, Any],
    stage4_res: Dict[str, Any],
    stage5_res: Dict[str, Any],
    stage6_res: Dict[str, Any],
    stage7_res: Dict[str, Any],
    cfg: PipelineConfig,
) -> List[Path]:
    """Generate and save all 8 figures in vector PDF and PNG formats."""
    _configure_matplotlib_style()
    figures_dir = cfg.paths.figures_dir
    dpi_png = int(cfg.figures.get("dpi_png", 1200))
    PALETTE = dict(DEFAULT_PALETTE)
    PALETTE.update(cfg.figures.get("palette", {}))
    seed = cfg.global_seed

    exported_paths: List[Path] = []
    y2 = data.layer2_df["Primary_Ethno_Label"].to_numpy(dtype=int)
    y3 = data.layer3_df["Primary_Ethno_Label"].to_numpy(dtype=int)
    y4 = data.layer4_df["Primary_Ethno_Label"].to_numpy(dtype=int)

    # Figure 1: Architecture, masking, boundary audit, and cross-cohort replication
    fig1 = plt.figure(figsize=(11.5, 8.2))
    gs1 = gridspec.GridSpec(2, 2, hspace=0.27, wspace=0.20)

    ax1a = fig1.add_subplot(gs1[0, 0])
    n_l1_ref = int(data.n_layer1_ref)
    n_tot_fig1 = n_l1_ref + len(y2) + len(y3) + len(y4)
    cohorts_labels = [
        f"Layer 1: East Steppe/Siberia\nReference Panel (N={n_l1_ref})",
        f"Layer 2: Discovery Split\n(60%, 4 Panels, N={len(y2)})",
        f"Layer 3: Holdout Split 1\n(20%, 4 Panels, N={len(y3)})",
        f"Layer 4: Holdout Split 2\n(20%, 4 Panels, N={len(y4)})",
    ]
    counts_t = [0, int(np.sum(y2 == 1)), int(np.sum(y3 == 1)), int(np.sum(y4 == 1))]
    counts_n = [n_l1_ref, int(np.sum(y2 == 0)), int(np.sum(y3 == 0)), int(np.sum(y4 == 0))]
    y_pos = np.arange(len(cohorts_labels))
    ax1a.barh(y_pos - 0.18, counts_t, height=0.34, color=PALETTE["teal"], label="Turkic-Speaking (.fam Label)")
    ax1a.barh(y_pos + 0.18, counts_n, height=0.34, color=PALETTE["slate"], label="Sympatric Non-Turkic / Reference")
    ax1a.set_yticks(y_pos)
    ax1a.set_yticklabels(cohorts_labels, rotation=28, ha="right", va="center", rotation_mode="anchor")
    ax1a.invert_yaxis()
    ax1a.set_xlabel("Real Sample Size (N Individuals)")
    ax1a.set_title(f"A. Multi-Cohort Real PLINK Architecture (N = {n_tot_fig1})")
    ax1a.legend(loc="lower right", frameon=False)

    ax1b = fig1.add_subplot(gs1[0, 1])
    fpr_h, tpr_h, _ = roc_curve(y2, stage1_res["oof_hla_probs"])
    fpr_n, tpr_n, _ = roc_curve(y2, stage1_res["oof_neutral_probs"])
    ax1b.plot(
        fpr_n,
        tpr_n,
        color=PALETTE["teal"],
        lw=2.2,
        label=f"Mask-Clean Neutral Genome (M=1)\nAUROC = {stage1_res['auroc_neutral_autosomal_m1']:.3f}",
    )
    ax1b.plot(
        fpr_h,
        tpr_h,
        color=PALETTE["crimson"],
        lw=2.0,
        ls="--",
        label=f"Unmasked Chr6 MHC/HLA Only (M=0)\nAUROC = {stage1_res['auroc_hla_only_m0']:.3f}",
    )
    ax1b.plot([0, 1], [0, 1], color="grey", lw=1.0, ls=":")
    ax1b.set_xlabel("1 - Specificity (False Positive Rate)")
    ax1b.set_ylabel("Sensitivity (True Positive Rate)")
    ax1b.set_title(f"B. Real Symmetric Genomic Masking Audit (DeLong Z = {stage1_res['delong_z_neutral_vs_hla']:.2f})")
    ax1b.legend(loc="lower right", frameon=False)

    ax1c = fig1.add_subplot(gs1[1, 0])
    df2 = data.layer2_df
    m_turk = (df2["Primary_Ethno_Label"] == 1).to_numpy()
    m_non = (df2["Primary_Ethno_Label"] == 0).to_numpy()
    m_flag = (df2["Flagged_Admin_Mislabeled"] == 1).to_numpy()
    ax1c.scatter(
        df2.loc[m_turk, "Sympatric_NonTurkic_Posterior"],
        df2.loc[m_turk, "IBD_Total_Steppe_cM"],
        c=PALETTE["teal"],
        s=18,
        alpha=0.70,
        label="Turkic (.fam Label)",
    )
    ax1c.scatter(
        df2.loc[m_non, "Sympatric_NonTurkic_Posterior"],
        df2.loc[m_non, "IBD_Total_Steppe_cM"],
        c=PALETTE["slate"],
        s=18,
        alpha=0.60,
        label="Sympatric Non-Turkic",
    )
    if np.any(m_flag):
        ax1c.scatter(
            df2.loc[m_flag, "Sympatric_NonTurkic_Posterior"],
            df2.loc[m_flag, "IBD_Total_Steppe_cM"],
            c=PALETTE["crimson"],
            marker="x",
            s=42,
            lw=1.5,
            label=f"West-Eurasian Boundary Overlap (n={int(np.sum(m_flag))})",
        )
    ax1c.axvline(0.90, color=PALETTE["crimson"], ls="--", lw=1.2)
    ax1c.set_xlabel("GMM Posterior Probability of Sympatric Non-Turkic Cluster")
    ax1c.set_ylabel("Chromosomal Steppe IBS Run Sharing (cM)")
    ax1c.set_title("C. West-Eurasian Genetic-Space Overlap Audit (F_ethno)")
    ax1c.legend(loc="upper right", bbox_to_anchor=(0.84, 0.99), frameon=False)

    ax1d = fig1.add_subplot(gs1[1, 1])
    eff2 = np.asarray(stage2_res["effect_sizes_l2"])
    eff3 = np.asarray(stage2_res["effect_sizes_l3"])
    eff4 = np.asarray(stage2_res["effect_sizes_l4"])
    ax1d.scatter(
        eff2,
        eff3,
        color=PALETTE["navy"],
        s=22,
        alpha=0.75,
        label=f"Holdout Val1: r = {stage2_res['replication_r_l2_vs_l3']:.3f}",
    )
    ax1d.scatter(
        eff2,
        eff4,
        color=PALETTE["amber"],
        s=22,
        alpha=0.75,
        marker="^",
        label=f"Holdout Val2: r = {stage2_res['replication_r_l2_vs_l4']:.3f}",
    )
    lims = [min(eff2.min(), eff3.min()) - 0.2, max(eff2.max(), eff3.max()) + 0.2]
    ax1d.plot(lims, lims, color="grey", ls="--", lw=1.2)
    ax1d.set_xlabel("Discovery Cohort OOF Orthogonalized Effect Size (d)")
    ax1d.set_ylabel("Holdout Validation Standardized Effect Size (d)")
    ax1d.set_title("D. Cross-Cohort Effect Replication Under Omega_k Orthogonalizer")
    ax1d.legend(loc="upper left", frameon=False)

    exported_paths.extend(
        _save_dual_format_figure(fig1, figures_dir, "Figure1_Real_Architecture_Masking_Orthogonalization", dpi_png)
    )

    # Figure 2: NNLS deconvolution, 5-Mb block-jackknife f4, and Bayesian evidence
    fig2 = plt.figure(figsize=(13.2, 9.6))
    gs2_top = gridspec.GridSpec(1, 1, top=0.89, bottom=0.57, left=0.07, right=0.97)
    gs2_bot = gridspec.GridSpec(
        1, 2, top=0.43, bottom=0.10, left=0.165, right=0.97, width_ratios=[1.0, 1.15], wspace=0.24
    )

    ax2a = fig2.add_subplot(gs2_top[0])
    nnls_df = pd.DataFrame(stage3_res["population_nnls_table"])
    nnls_df = nnls_df.sort_values(["Ethno_Turkic", "East_Steppe_Siberia_Ref_Mean"], ascending=[False, False])
    pops_order = nnls_df["Population"].tolist()
    x_idx = np.arange(len(pops_order))
    comp_colors = [PALETTE["teal"], PALETTE["navy"], PALETTE["amber"], PALETTE["purple"], PALETTE["slate"]]
    bottom = np.zeros(len(pops_order))
    for cname, col_c in zip(data.ancient_centroid_names, comp_colors):
        vals = nnls_df[f"{cname}_Mean"].to_numpy(dtype=float) * 100.0
        ax2a.bar(x_idx, vals, bottom=bottom, color=col_c, width=0.75, label=cname.replace("_", " "))
        bottom += vals
    ax2a.set_xticks(x_idx)
    ax2a.set_xticklabels([p.replace("_", " ") for p in pops_order], rotation=55, ha="right", fontsize=7.0)
    ax2a.set_ylabel("Simplex-Projected NNLS Profile (%)")
    ax2a.set_ylim(0, 105)
    ax2a.set_title(
        f"A. Real Genome-Wide Simplex-Projected NNLS Deconvolution Across {len(pops_order)} Eurasian Populations",
        pad=24,
    )
    ax2a.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)

    ax2b = fig2.add_subplot(gs2_bot[0])
    f4_df = pd.DataFrame(stage3_res["f4_pairwise_contrasts"]).head(15).iloc[::-1]
    pair_labels = [
        f"{r['Turkic_Population'].replace('_', ' ')} vs. {r['Sympatric_Neighbor'].replace('_', ' ')}"
        for _, r in f4_df.iterrows()
    ]
    y_f4 = np.arange(len(f4_df))
    f4_vals = f4_df["f4_est"].to_numpy(dtype=float) * 1000.0
    f4_errs = f4_df["f4_se"].to_numpy(dtype=float) * 1000.0 * 1.96
    ax2b.errorbar(
        f4_vals, y_f4, xerr=f4_errs, fmt="o", color=PALETTE["teal"], ecolor=PALETTE["navy"], elinewidth=1.5, capsize=3
    )
    ax2b.axvline(0.0, color=PALETTE["crimson"], ls="--", lw=1.2)
    ax2b.set_yticks(y_f4)
    ax2b.set_yticklabels(pair_labels, fontsize=7.0)
    ax2b.set_xlabel("Real f4(Outgroup, Steppe_Ref; Neighbor, Turkic) x 10^3\n(+/- 95% 5-Mb Block-Jackknife CI)")
    ax2b.set_title("B. Authentic 5-Mb Block-Jackknife f4 Symmetry Contrasts")

    ax2c = fig2.add_subplot(gs2_bot[1])
    f4_all_df = pd.DataFrame(stage3_res["f4_pairwise_contrasts"])
    sc = ax2c.scatter(
        f4_all_df["Steppe_Mahalanobis_D"],
        f4_all_df["JZS_log10_BF10"],
        c=f4_all_df["f4_Z"],
        cmap="viridis",
        s=55,
        edgecolors="black",
        linewidth=0.5,
    )
    plt.colorbar(sc, ax=ax2c, label="5-Mb Block-Jackknife f4 Z-Score")
    ax2c.axhline(2.0, color=PALETTE["crimson"], ls="--", lw=1.1, label="Decisive Evidence (BF10 > 100)")
    ax2c.set_xlabel("Sympatric Genetic Distance (Steppe Mahalanobis D)")
    ax2c.set_ylabel("Exact Quadrature log10(JZS BF10)")
    ax2c.set_title("C. Sympatric Genetic Divergence vs. Bayesian Evidence")
    ax2c.legend(loc="lower right", frameon=False)

    exported_paths.extend(
        _save_dual_format_figure(fig2, figures_dir, "Figure2_Real_Deconvolution_f4_Genetic_Distance", dpi_png)
    )

    # Figure 3: Steppe IBS run spectrum, 22-chr ALDER LD decay, and enrichment
    fig3 = plt.figure(figsize=(14.5, 10))
    gs3 = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.28)

    ax3a = fig3.add_subplot(gs3[0, 0])
    ibd_df = pd.DataFrame(stage4_res["ibd_spectrum_table"])
    ibd_l2 = ibd_df[ibd_df["Cohort"] == "Layer2_Discovery_Split"].iloc[:3]
    bins_labels = ["1.0 - 2.0 cM", "2.0 - 5.0 cM", "> 5.0 cM"]
    xb = np.arange(3)
    ax3a.bar(
        xb - 0.18,
        ibd_l2["Turkic_Mean_cM"],
        yerr=1.96 * ibd_l2["Turkic_SE_cM"],
        width=0.34,
        color=PALETTE["teal"],
        capsize=3,
        label="Turkic Populations (Mean +/- 95% CI)",
    )
    ax3a.bar(
        xb + 0.18,
        ibd_l2["NonTurkic_Mean_cM"],
        yerr=1.96 * ibd_l2["NonTurkic_SE_cM"],
        width=0.34,
        color=PALETTE["slate"],
        capsize=3,
        label="Sympatric Non-Turkic (Mean +/- 95% CI)",
    )
    ax3a.set_xticks(xb)
    ax3a.set_xticklabels(bins_labels)
    ax3a.set_ylabel("Within-Chromosome Steppe IBS Run Sharing (cM)")
    ax3a.set_title("A. Real Multi-Scale Chromosomal Steppe IBS Run Spectrum")
    ax3a.legend(frameon=False)

    ax3b = fig3.add_subplot(gs3[0, 1])
    curves = stage4_res["ld_curves_store"]
    for pname, col_p in [
        ("Azerbaijanis", PALETTE["teal"]),
        ("Anatolian_Turks", PALETTE["navy"]),
        ("Turkmens", PALETTE["amber"]),
        ("Uzbeks", PALETTE["crimson"]),
    ]:
        if pname in curves:
            c_info = curves[pname]
            d_cm = np.asarray(c_info["d_morgans"]) * 100.0
            ax3b.scatter(d_cm, np.asarray(c_info["observed_w"]) * 1000.0, color=col_p, s=12, alpha=0.55)
            ax3b.plot(d_cm, np.asarray(c_info["one_wave_fit"]) * 1000.0, color=col_p, lw=2.0, label=pname.replace("_", " "))
    ax3b.axhline(0.0, color="grey", ls=":", lw=0.9)
    ax3b.set_xlabel("Physical/Genetic Distance d (cM / Mb)")
    ax3b.set_ylabel("Signed Weighted Admixture LD w(d) x 10^3")
    ax3b.set_title("B. Unbiased 22-Chromosome Weighted LD-Decay Curves (ALDER Model)")
    ax3b.legend(frameon=False)

    ax3c = fig3.add_subplot(gs3[1, 0])
    ld_df = pd.DataFrame(stage4_res["ld_decay_table"])
    ld_df = ld_df[(ld_df["Curve_Quality"] == "Significant") & (~ld_df["SingleWave_CE"].isna())].iloc[::-1]
    yp = np.arange(len(ld_df))
    err_left = np.maximum(ld_df["SingleWave_CE"] - ld_df["CE_95CI_Older"], 0.0)
    err_right = np.maximum(ld_df["CE_95CI_Younger"] - ld_df["SingleWave_CE"], 0.0)
    ax3c.axvspan(
        500, 1400, color=PALETTE["amber"], alpha=0.22, zorder=0, label="Medieval Turkic Interaction Horizon"
    )
    ax3c.errorbar(
        ld_df["SingleWave_CE"],
        yp,
        xerr=[err_left, err_right],
        fmt="s",
        color=PALETTE["teal"],
        ecolor=PALETTE["navy"],
        capsize=3,
        label="Single-Pulse ALDER Mean\n(+/- 95% 22-Chr Jackknife CI)",
    )
    ax3c.set_ylim(-0.85, len(ld_df) - 0.35)
    ax3c.set_yticks(yp)
    ax3c.set_yticklabels([p.replace("_", " ") for p in ld_df["Population"]])
    ax3c.set_xlabel("Estimated Admixture-Weighted Mean Date (Calendar Year CE, 1950 - 29g)")
    ax3c.set_title("C. Unbiased 22-Chromosome Jackknife LD-Decay Chronology")
    ax3c.legend(loc="lower left", bbox_to_anchor=(0.01, 0.07), frameon=False, fontsize=6.8)

    ax3d = fig3.add_subplot(gs3[1, 1])
    uni_df = pd.DataFrame(stage4_res["uniparental_table"])
    y_uni = np.arange(len(uni_df))
    labels_u = [
        f"{'Discovery Split' if 'Discovery' in r['Cohort'] else ('Holdout Split 1' if 'Split1' in r['Cohort'] or 'Val1' in r['Cohort'] else 'Holdout Split 2')} "
        f"({'SSM' if 'SSM' in r['Marker_System'] else 'IBS'})"
        for _, r in uni_df.iterrows()
    ]
    ax3d.errorbar(
        uni_df["Haldane_OR"],
        y_uni,
        xerr=[
            uni_df["Haldane_OR"] - uni_df["Woolf_CI95_Low"],
            uni_df["Woolf_CI95_High"] - uni_df["Haldane_OR"],
        ],
        fmt="D",
        color=PALETTE["navy"],
        ecolor=PALETTE["crimson"],
        capsize=3,
    )
    ax3d.axvline(1.0, color="grey", ls="--", lw=1.1)
    ax3d.set_xscale("log")
    ax3d.set_yticks(y_uni)
    ax3d.set_yticklabels(labels_u)
    ax3d.set_xlabel("Haldane Odds Ratio (Log Scale, +/- Woolf 95% CI)")
    ax3d.set_title("D. Real Autosomal Steppe & Chromosomal IBS Carrier Enrichment")

    exported_paths.extend(
        _save_dual_format_figure(fig3, figures_dir, "Figure3_Real_IBD_Spectrum_LD_Decay_Enrichment", dpi_png)
    )

    # Figure 4: ElasticNet stability selection, 1-SE trajectory, and heatmap
    fig4 = plt.figure(figsize=(14.5, 9.6))
    left_edge = 0.165
    right_edge = 0.915

    gs4_top = gridspec.GridSpec(
        1, 2, top=0.92, bottom=0.56, left=left_edge, right=right_edge, width_ratios=[1.0, 1.05], wspace=0.22
    )
    gs4_bot = gridspec.GridSpec(1, 1, top=0.44, bottom=0.10, left=left_edge, right=right_edge)

    ax4a = fig4.add_subplot(gs4_top[0])
    top20 = pd.DataFrame(stage5_res["top_30_features"]).head(18).iloc[::-1]
    y20 = np.arange(len(top20))
    colors20 = [PALETTE["teal"] if s == 1 else PALETTE["slate"] for s in top20["Selected_1SE_Signature"]]
    ax4a.barh(y20, top20["Stability_Probability_Pi"], color=colors20, height=0.72)
    ax4a.axvline(0.75, color=PALETTE["crimson"], ls="--", lw=1.2)
    ax4a.set_yticks(y20)
    ax4a.set_yticklabels([n.replace("IBD_", "IBS_")[:32] for n in top20["Feature_Name"]], fontsize=6.8)
    ax4a.set_xlabel("Empirical Selection Probability Pi_j (1,000 Subsamples)")
    ax4a.set_title(f"A. Real ElasticNet Stability Selection (Locked k* = {stage5_res['k_star']})")

    ax4b = fig4.add_subplot(gs4_top[1])
    kg = stage5_res["k_grid"]
    cm = stage5_res["cv_auroc_means"]
    cs = stage5_res["cv_auroc_ses"]
    ax4b.errorbar(kg, cm, yerr=cs, fmt="-o", color=PALETTE["navy"], ecolor=PALETTE["teal"], capsize=3, lw=1.8)
    ax4b.axhline(stage5_res["one_se_threshold"], color=PALETTE["crimson"], ls="--", lw=1.2, label="1-SE Threshold")
    ax4b.axvline(
        stage5_res["k_star"], color=PALETTE["emerald"], ls=":", lw=1.8, label=f"Locked k* = {stage5_res['k_star']}"
    )
    ax4b.set_xlabel("Candidate Signature Size (k Features)")
    ax4b.set_ylabel("5-Fold Inner CV AUROC (+/- 1 SE)")
    ax4b.set_title("B. 1-Standard-Error (1-SE) Parsimony Trajectory")
    ax4b.legend(loc="lower right", frameon=False)

    ax4c = fig4.add_subplot(gs4_bot[0])
    order_samples = np.argsort(-y2 * 10.0 - data.layer2_df["NNLS_East_Steppe_Siberia_Ref"].to_numpy(dtype=float))
    X_heat = stage7_res["X2_sig_std"][order_samples].T
    im = ax4c.imshow(np.clip(X_heat, -2.5, 2.5), aspect="auto", cmap="RdBu_r", interpolation="nearest")
    cax4 = fig4.add_axes([right_edge + 0.012, 0.10, 0.013, 0.34])
    plt.colorbar(im, cax=cax4, label="Orthogonalized Z-Score")
    ax4c.set_yticks(np.arange(len(stage5_res["selected_feature_names"])))
    ax4c.set_yticklabels([n.replace("IBD_", "IBS_")[:30] for n in stage5_res["selected_feature_names"]], fontsize=6.8)
    ax4c.axvline(int(np.sum(y2 == 1)), color="black", lw=2.0, ls="--")
    ax4c.set_xlabel("Discovery Cohort Individuals (Left: Turkic | Right: Sympatric Non-Turkic)")
    ax4c.set_title(f"C. Real Individual-Level Profile Across Locked k* = {stage5_res['k_star']} Signature")

    exported_paths.extend(
        _save_dual_format_figure(fig4, figures_dir, "Figure4_Real_ElasticNet_Stability_Signature_Heatmap", dpi_png)
    )

    # Figure 5: Multi-architecture ROC and PR curves across cohorts
    fig5 = plt.figure(figsize=(15, 9.5))
    gs5 = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.28)

    model_styles = [
        ("MultiOmic_SuperLearner_Stack", PALETTE["teal"], "-", 2.2),
        ("XGBoost_CUDA", PALETTE["navy"], "-", 1.8),
        ("Deep_Archaeogenetic_BINN", PALETTE["purple"], "-.", 1.8),
        ("LightGBM_LeafWise", PALETTE["amber"], "--", 1.6),
        ("Occam_ElasticNet", PALETTE["emerald"], ":", 1.6),
        ("HLA_Only_Confounded_Baseline", PALETTE["crimson"], "--", 1.8),
    ]

    cohort_sets = [
        ("Layer 2: Discovery OOF", y2, stage6_res["oof_calibrated_probs"]),
        ("Layer 3: Holdout Val 1", y3, stage6_res["ext1_calibrated_probs"]),
        ("Layer 4: Holdout Val 2", y4, stage6_res["ext2_calibrated_probs"]),
    ]

    for col_i, (c_title, y_vec, p_dict) in enumerate(cohort_sets):
        ax_roc = fig5.add_subplot(gs5[0, col_i])
        ax_pr = fig5.add_subplot(gs5[1, col_i])
        for m_name, col_m, ls_m, lw_m in model_styles:
            pv = p_dict[m_name]
            fpr_m, tpr_m, _ = roc_curve(y_vec, pv)
            prec_m, rec_m, _ = precision_recall_curve(y_vec, pv)
            auc_v = roc_auc_score(y_vec, pv)
            short_lbl = m_name.replace("_Confounded_Baseline", "").replace("MultiOmic_", "")
            ax_roc.plot(fpr_m, tpr_m, color=col_m, ls=ls_m, lw=lw_m, label=f"{short_lbl} ({auc_v:.3f})")
            ax_pr.plot(rec_m, prec_m, color=col_m, ls=ls_m, lw=lw_m)

        ax_roc.plot([0, 1], [0, 1], color="grey", ls=":", lw=1.0)
        ax_roc.set_title(f"{chr(65 + col_i)}. ROC — {c_title}")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        if col_i == 0:
            ax_roc.legend(loc="lower right", frameon=False, fontsize=6.3)

        ax_pr.set_title(f"{chr(68 + col_i)}. PR Curve — {c_title}")
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision (PPV)")
        ax_pr.set_ylim(0.25, 1.03)

    exported_paths.extend(
        _save_dual_format_figure(fig5, figures_dir, "Figure5_Real_MultiArchitecture_ROC_and_PR_Curves", dpi_png)
    )

    # Figure 6: Platt reliability calibration, DCA, and frozen operating threshold
    fig6 = plt.figure(figsize=(13.2, 9.2))
    gs6 = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.19)

    ax6a = fig6.add_subplot(gs6[0, 0])
    for c_lbl, y_v, p_v, col_c in [
        ("Discovery OOF", y2, stage6_res["oof_calibrated_probs"]["MultiOmic_SuperLearner_Stack"], PALETTE["teal"]),
        ("Holdout Val 1", y3, stage6_res["ext1_calibrated_probs"]["MultiOmic_SuperLearner_Stack"], PALETTE["navy"]),
        ("Holdout Val 2", y4, stage6_res["ext2_calibrated_probs"]["MultiOmic_SuperLearner_Stack"], PALETTE["amber"]),
    ]:
        qs = np.linspace(0, 1, 8)
        b_idx = np.digitize(p_v, qs[1:-1], right=True)
        mp, my = [], []
        for b in range(7):
            m = b_idx == b
            if np.any(m):
                mp.append(float(np.mean(p_v[m])))
                my.append(float(np.mean(y_v[m])))
        brier_v = brier_score_loss(y_v, p_v)
        ax6a.plot(mp, my, "-o", color=col_c, lw=1.8, label=f"{c_lbl} (Brier = {brier_v:.3f})")
    ax6a.plot([0, 1], [0, 1], color="grey", ls="--", lw=1.1, label="Ideal Calibration")
    ax6a.set_xlabel("Predicted Probability of Turkic Genomic Continuity")
    ax6a.set_ylabel("Observed Empirical Fraction")
    ax6a.set_title("A. Platt-Calibrated Reliability Curves (SuperLearner Stack)")
    ax6a.legend(loc="upper left", frameon=False)

    ax6b = fig6.add_subplot(gs6[0, 1])
    pt_grid = np.linspace(0.05, 0.90, 80)
    prev = float(np.mean(y3))
    nb_all = prev - (1.0 - prev) * (pt_grid / (1.0 - pt_grid))
    nb_none = np.zeros_like(pt_grid)

    for m_name, col_m, ls_m in [
        ("MultiOmic_SuperLearner_Stack", PALETTE["teal"], "-"),
        ("XGBoost_CUDA", PALETTE["navy"], "--"),
        ("Deep_Archaeogenetic_BINN", PALETTE["purple"], "-."),
        ("HLA_Only_Confounded_Baseline", PALETTE["crimson"], ":"),
    ]:
        pv = stage6_res["ext1_calibrated_probs"][m_name]
        nb_m = []
        for pt in pt_grid:
            tp_rate = float(np.mean((pv >= pt) & (y3 == 1)))
            fp_rate = float(np.mean((pv >= pt) & (y3 == 0)))
            nb_m.append(tp_rate - fp_rate * (pt / (1.0 - pt)))
        ax6b.plot(pt_grid, nb_m, color=col_m, ls=ls_m, lw=1.9, label=m_name.replace("_Confounded_Baseline", ""))

    ax6b.plot(pt_grid, nb_all, color="grey", ls="--", lw=1.2, label="Classify All as Turkic")
    ax6b.plot(pt_grid, nb_none, color="black", ls="-", lw=1.0, label="Classify None")
    ax6b.set_ylim(-0.05, 0.55)
    ax6b.set_xlabel("Operating Threshold Probability (p_t)")
    ax6b.set_ylabel("Net Benefit (Holdout Val 1)")
    ax6b.set_title("B. Decision Curve Analysis (DCA)")
    ax6b.legend(loc="upper right", frameon=False, fontsize=6.8)

    ax6c = fig6.add_subplot(gs6[1, :])
    bench_df = pd.DataFrame(stage6_res["benchmark_table"])
    stack_rows = bench_df[bench_df["Model"] == "MultiOmic_SuperLearner_Stack"]
    metric_cols = ["AUROC", "PR_AUC", "Balanced_Accuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1"]
    xm = np.arange(len(metric_cols))
    for idx_c, (_, r_c) in enumerate(stack_rows.iterrows()):
        vals = [float(r_c[mc]) for mc in metric_cols]
        col_bar = [PALETTE["teal"], PALETTE["navy"], PALETTE["amber"]][idx_c]
        ax6c.bar(xm + (idx_c - 1) * 0.24, vals, width=0.22, color=col_bar, label=str(r_c["Cohort"]))
    ax6c.set_xticks(xm)
    ax6c.set_xticklabels([m.replace("_", " ") for m in metric_cols])
    ax6c.set_ylim(0.50, 1.03)
    ax6c.margins(x=0.025)
    ax6c.set_ylabel("Metric Score (Frozen Youden Threshold tau*)")
    ax6c.set_title(
        f"C. Prospective Operating Threshold Compliance (Frozen tau* = {stage6_res['frozen_thresholds']['MultiOmic_SuperLearner_Stack']:.3f})",
        pad=22,
    )
    ax6c.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)

    exported_paths.extend(
        _save_dual_format_figure(fig6, figures_dir, "Figure6_Real_Calibration_DCA_and_Operating_Threshold", dpi_png)
    )

    # Figure 7: TreeSHAP, 256-step IG, Brier permutation, and epistatic interactions
    fig7 = plt.figure(figsize=(15, 10))
    gs7 = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.32)

    shap_mat = stage7_res["shap_values_matrix"]
    X_std_sig = stage7_res.get("X_hold_sig_std", stage7_res["X2_sig_std"])
    f_names = [n.replace("IBD_", "IBS_") for n in stage7_res["selected_names"]]
    order_sh = np.argsort(np.mean(np.abs(shap_mat), axis=0))

    ax7a = fig7.add_subplot(gs7[0, 0])
    rng_j = np.random.default_rng(seed)
    sc_b = None
    for pos_y, f_idx in enumerate(order_sh):
        y_jit = pos_y + rng_j.normal(0.0, 0.14, size=shap_mat.shape[0])
        sc_b = ax7a.scatter(
            shap_mat[:, f_idx],
            y_jit,
            c=np.clip(X_std_sig[:, f_idx], -2.5, 2.5),
            cmap="coolwarm",
            s=10,
            alpha=0.70,
        )
    if sc_b is not None:
        plt.colorbar(sc_b, ax=ax7a, label="Feature Value (Z-Score)")
    ax7a.axvline(0.0, color="grey", ls="--", lw=1.0)
    ax7a.set_yticks(np.arange(len(f_names)))
    ax7a.set_yticklabels([f_names[i][:32] for i in order_sh], fontsize=6.6)
    ax7a.set_xlabel("First-Order TreeSHAP Attribution phi_u(f, x) (Log-Odds)")
    ax7a.set_title("A. Holdout First-Order TreeSHAP Summary Distribution (N=290)")

    ax7b = fig7.add_subplot(gs7[0, 1])
    xai_df = pd.DataFrame(stage7_res["xai_feature_table"]).iloc[::-1]
    yx = np.arange(len(xai_df))
    sh_norm = xai_df["Mean_Abs_TreeSHAP"] / max(float(xai_df["Mean_Abs_TreeSHAP"].max()), 1e-9)
    ig_norm = xai_df["Mean_Abs_IntegratedGradients"] / max(
        float(xai_df["Mean_Abs_IntegratedGradients"].max()), 1e-9
    )
    pm_vals = np.maximum(xai_df["Permutation_Delta_Brier_Mean"].to_numpy(dtype=float), 0.0)
    pm_norm = pm_vals / max(float(np.max(pm_vals)), 1e-9)
    ax7b.barh(yx - 0.22, sh_norm, height=0.22, color=PALETTE["teal"], label="TreeSHAP |phi_u| (Holdout)")
    ax7b.barh(yx, ig_norm, height=0.22, color=PALETTE["purple"], label="256-Step BINN Integrated Gradients")
    ax7b.barh(yx + 0.22, pm_norm, height=0.22, color=PALETTE["amber"], label="30-Repeat Holdout Permutation Brier")
    ax7b.set_yticks(yx)
    ax7b.set_yticklabels([n.replace("IBD_", "IBS_")[:32] for n in xai_df["Feature_Name"]], fontsize=6.6)
    ax7b.set_xlabel("Normalized Attribution Magnitude")
    rho_brier = stage7_res.get("xai_spearman_rho_shap_vs_brier", float("nan"))
    rho_ig = stage7_res.get("xai_spearman_rho_shap_vs_ig", float("nan"))
    ax7b.set_title(
        f"B. Holdout XAI Attribution (SHAP-Brier rho={rho_brier:+.2f}; SHAP-IG rho={rho_ig:+.2f})"
    )
    ax7b.set_ylim(-2.15, len(xai_df) - 0.35)
    ax7b.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.01),
        borderaxespad=0.20,
        labelspacing=0.38,
        frameon=False,
        fontsize=6.8,
    )

    ax7c = fig7.add_subplot(gs7[1, 0])
    inter_mat = stage7_res["shap_interaction_mean_matrix"].copy()
    np.fill_diagonal(inter_mat, 0.0)
    top8 = order_sh[-min(8, len(order_sh)) :][::-1]
    sub_inter = inter_mat[np.ix_(top8, top8)]
    im_i = ax7c.imshow(sub_inter, cmap="YlOrRd", aspect="auto")
    plt.colorbar(im_i, ax=ax7c, label="Mean |Phi_{u,v}(f, x)|")
    ax7c.set_xticks(np.arange(len(top8)))
    ax7c.set_xticklabels([f_names[i][:18] for i in top8], rotation=45, ha="right", fontsize=6.8)
    ax7c.set_yticks(np.arange(len(top8)))
    ax7c.set_yticklabels([f_names[i][:22] for i in top8], fontsize=6.8)
    ax7c.set_title("C. Second-Order TreeSHAP Epistatic Interaction Tensor (Phi_{u,v})")

    ax7d = fig7.add_subplot(gs7[1, 1])
    top_idx = int(order_sh[-1])
    sec_idx = int(order_sh[-2])
    sc_d = ax7d.scatter(
        X_std_sig[:, top_idx],
        shap_mat[:, top_idx],
        c=X_std_sig[:, sec_idx],
        cmap="viridis",
        s=18,
        alpha=0.80,
    )
    plt.colorbar(sc_d, ax=ax7d, label=f"Interaction: {f_names[sec_idx][:20]}")
    ax7d.axhline(0.0, color="grey", ls="--", lw=1.0)
    ax7d.set_xlabel(f"{f_names[top_idx]} (Standardized Z-Score)")
    ax7d.set_ylabel("TreeSHAP Attribution (Log-Odds)")
    ax7d.set_title("D. Non-Linear Dose-Response & Epistatic Synergy")

    exported_paths.extend(
        _save_dual_format_figure(fig7, figures_dir, "Figure7_Real_Explainable_AI_TreeSHAP_IG_Epistasis", dpi_png)
    )

    # Figure 8: Multivariable independence, subgroup fairness, and waterfall atlas
    fig8 = plt.figure(figsize=(13.6, 9.8))
    gs8 = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.22, width_ratios=[0.95, 1.05])

    ax8a = fig8.add_subplot(gs8[0, 0])
    mv_df = pd.DataFrame(stage7_res["multivariable_or_table"]).iloc[::-1]
    ymv = np.arange(len(mv_df))
    ax8a.errorbar(
        mv_df["Adjusted_OR"],
        ymv,
        xerr=[mv_df["Adjusted_OR"] - mv_df["CI95_Low"], mv_df["CI95_High"] - mv_df["Adjusted_OR"]],
        fmt="s",
        color=PALETTE["teal"],
        ecolor=PALETTE["navy"],
        capsize=3,
        lw=1.6,
    )
    ax8a.axvline(1.0, color=PALETTE["crimson"], ls="--", lw=1.2)
    ax8a.set_xscale("log")
    ax8a.set_ylim(-0.60, len(mv_df) - 0.40)
    ax8a.set_yticks(ymv)

    label_2line_map = {
        "Autosomal_AI_Continuity_Score_per_SD": "Autosomal AI Continuity\nScore per SD",
        "Geographic_Latitude_per_SD": "Geographic Latitude\nper SD",
        "Geographic_Longitude_per_SD": "Geographic Longitude\nper SD",
        "Spatial_Lat_x_Lon_Interaction_per_SD": "Spatial Lat x Lon\nInteraction per SD",
        "Cohort_Panel1_Caucasus_vs_TurkicRef": "Panel 1 (Caucasus)\nvs. Turkic Ref",
        "Cohort_Panel2_Afghan_vs_TurkicRef": "Panel 2 (Afghan)\nvs. Turkic Ref",
        "Cohort_Panel3_Khazar3_vs_TurkicRef": "Panel 3 (Khazar3)\nvs. Turkic Ref",
    }

    def _wrap_two_lines(pred_str: str) -> str:
        if pred_str in label_2line_map:
            return label_2line_map[pred_str]
        words = pred_str.replace("_", " ").split()
        mid = max(1, len(words) // 2)
        return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])

    ax8a.set_yticklabels([_wrap_two_lines(p) for p in mv_df["Predictor"]], fontsize=6.7)
    ax8a.set_xlabel("Multivariable Adjusted Odds Ratio (Log Scale, +/- 95% CI)")
    ax8a.set_title(
        f"A. Multivariable Audit (Pooled LRT = {stage7_res['lrt_chi2']:.1f}; Holdout = {stage7_res['holdout_only_lrt_chi2']:.1f})"
    )

    ax8b = fig8.add_subplot(gs8[0, 1])
    st_df = pd.DataFrame(stage7_res["stratum_fairness_table"])
    xs = np.arange(len(st_df))
    ax8b.bar(xs - 0.17, st_df["AUROC"], width=0.32, color=PALETTE["teal"], label="Pooled Stratum AUROC (N=795)")
    ax8b.bar(xs + 0.17, st_df["Holdout_AUROC"], width=0.32, color=PALETTE["navy"], label="Holdout Stratum AUROC (N=290)")
    ax8b.axhline(0.50, color=PALETTE["slate"], ls=":", lw=1.0, label="Chance Baseline (0.50)")
    ax8b.set_xticks(xs)
    ax8b.set_xticklabels([g.replace("_", "\n") for g in st_df["Geographic_Stratum"]], fontsize=7.2)
    ax8b.set_ylim(0.45, 1.05)
    ax8b.set_ylabel("Stratum AUROC")
    ax8b.set_title("B. Trans-Eurasian Geographic Subgroup Performance (Pooled vs. Holdout)")
    ax8b.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        fontsize=6.8,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    ax8c = fig8.add_subplot(gs8[1, :])
    comb_df = pd.concat([data.layer2_df, data.layer3_df, data.layer4_df], ignore_index=True)
    y_comb = comb_df["Primary_Ethno_Label"].to_numpy(dtype=int)
    p_comb = comb_df["Prob_MultiOmic_SuperLearner_Stack"].to_numpy(dtype=float)
    tau_s = stage6_res["frozen_thresholds"]["MultiOmic_SuperLearner_Stack"]
    logits_centered = special.logit(np.clip(p_comb, 1e-4, 1.0 - 1e-4)) - special.logit(tau_s)
    sort_idx = np.argsort(-logits_centered)
    colors_w = [PALETTE["teal"] if y_comb[i] == 1 else PALETTE["crimson"] for i in sort_idx]
    ax8c.bar(np.arange(len(sort_idx)), logits_centered[sort_idx], color=colors_w, width=1.0)
    ax8c.axhline(0.0, color="black", lw=1.2)
    ax8c.set_xlim(0, len(sort_idx))
    ax8c.set_xlabel(f"All {len(sort_idx)} Core Eurasian Individuals Ranked by Calibrated Continuity Logit")
    ax8c.set_ylabel("Calibrated Log-Odds Relative to Frozen Threshold tau*")
    ax8c.set_title("C. Real Pan-Eurasian Genomic Continuity Waterfall Atlas (Teal = Turkic | Crimson = Sympatric Non-Turkic)")

    exported_paths.extend(
        _save_dual_format_figure(fig8, figures_dir, "Figure8_Real_Multivariable_Subgroup_Waterfall_Atlas", dpi_png)
    )
    return exported_paths
