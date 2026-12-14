"""Stage 1: Genomic masking (MHC/inversions) and boundary outlier audit."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData
from .stage3_deconvolution import solve_simplex_projected_nnls
from .stats_utils import exact_delong_roc_test, fit_column_medians, impute_with_medians

logger = logging.getLogger("TurkicArchaeogenetics")


@dataclass
class EthnolinguisticPurifierState:
    pca_projection: PCA
    mcd_non_turkic: MinCovDet
    gmm_posterior: GaussianMixture
    non_turkic_component_idx: int
    feature_medians: np.ndarray
    ibd_median: float
    ibd_iqr: float
    ibd_steppe_q88_cutoff: float
    maha_q95_cutoff: float
    posterior_threshold: float = 0.90


def fit_ethnolinguistic_label_purifier(
    X_neutral_train: np.ndarray,
    df_train: pd.DataFrame,
    seed: int = 66157,
    pca_components: int = 4,
    mcd_support_fraction: float = 0.80,
    gmm_components: int = 2,
    gmm_n_init: int = 5,
    ibs_q_cutoff_pct: float = 88.0,
    maha_q_cutoff_pct: float = 95.0,
    posterior_threshold: float = 0.90,
) -> EthnolinguisticPurifierState:
    """Fit PCA/MinCovDet/GMM outlier detector on Discovery samples and store cutoffs."""
    feat_medians = fit_column_medians(X_neutral_train, fallback=0.5)
    X_imp = impute_with_medians(X_neutral_train, feat_medians)

    pca = PCA(n_components=pca_components, random_state=seed)
    Z_train = pca.fit_transform(X_imp)

    ibd_vec = df_train["IBD_Total_Steppe_cM"].to_numpy(dtype=float)[:, None]
    ibd_med = float(np.median(ibd_vec))
    ibd_iqr = float(stats.iqr(ibd_vec))
    ibd_scaled = (ibd_vec - ibd_med) / (ibd_iqr + 1e-6)
    feat_space = np.hstack([Z_train[:, :3], ibd_scaled])

    ref_non_turkic_mask = df_train["Primary_Ethno_Label"].to_numpy(dtype=int) == 0
    if int(np.sum(ref_non_turkic_mask)) < 5:
        raise ValueError("Insufficient non-Turkic Discovery reference samples to fit MinCovDet.")

    mcd = MinCovDet(random_state=seed, support_fraction=mcd_support_fraction)
    mcd.fit(feat_space[ref_non_turkic_mask])

    # Estimate Mahalanobis cutoff from Discovery non-Turkic reference distribution
    train_maha_nonturkic = mcd.mahalanobis(feat_space[ref_non_turkic_mask])
    maha_q95_cutoff = float(np.percentile(train_maha_nonturkic, maha_q_cutoff_pct))

    gmm = GaussianMixture(
        n_components=gmm_components,
        covariance_type="full",
        random_state=seed,
        n_init=gmm_n_init,
    )
    gmm.fit(feat_space)

    comp_ibd_means = [float(gmm.means_[c, -1]) for c in range(gmm_components)]
    non_turkic_comp = int(np.argmin(comp_ibd_means))
    ibd_q88 = float(np.percentile(df_train.loc[ref_non_turkic_mask, "IBD_Total_Steppe_cM"], ibs_q_cutoff_pct))

    return EthnolinguisticPurifierState(
        pca_projection=pca,
        mcd_non_turkic=mcd,
        gmm_posterior=gmm,
        non_turkic_component_idx=non_turkic_comp,
        feature_medians=feat_medians,
        ibd_median=ibd_med,
        ibd_iqr=ibd_iqr,
        ibd_steppe_q88_cutoff=ibd_q88,
        maha_q95_cutoff=maha_q95_cutoff,
        posterior_threshold=posterior_threshold,
    )


def score_nonturkic_boundary_blind(
    state: EthnolinguisticPurifierState,
    X_neutral_eval: np.ndarray,
    ibd_total_eval: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score evaluation samples against stored Discovery boundary cutoffs without using eval labels."""
    X_imp = impute_with_medians(X_neutral_eval, state.feature_medians)
    Z_eval = state.pca_projection.transform(X_imp)

    ibd_raw = np.asarray(ibd_total_eval, dtype=float)
    ibd_scaled = ((ibd_raw - state.ibd_median) / (state.ibd_iqr + 1e-6))[:, None]
    feat_space = np.hstack([Z_eval[:, :3], ibd_scaled])

    post_probs = state.gmm_posterior.predict_proba(feat_space)[:, state.non_turkic_component_idx]
    maha_dist = state.mcd_non_turkic.mahalanobis(feat_space)

    in_nonturkic_boundary = (
        (post_probs >= state.posterior_threshold)
        & (ibd_raw <= state.ibd_steppe_q88_cutoff)
        & (maha_dist <= state.maha_q95_cutoff)
    )
    return in_nonturkic_boundary, post_probs, maha_dist


def apply_ethnolinguistic_label_purifier(
    state: EthnolinguisticPurifierState,
    X_neutral_eval: np.ndarray,
    df_eval: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Discovery-fitted boundary thresholds to flag admixed boundary outliers."""
    ibd_raw = df_eval["IBD_Total_Steppe_cM"].to_numpy(dtype=float)
    in_boundary, post_probs, _ = score_nonturkic_boundary_blind(state, X_neutral_eval, ibd_raw)

    primary_labels = df_eval["Primary_Ethno_Label"].to_numpy(dtype=int)
    flagged_mask = (primary_labels == 1) & in_boundary
    sensitivity_labels = primary_labels.copy()
    sensitivity_labels[flagged_mask] = 0
    return sensitivity_labels, flagged_mask, post_probs


def run_stage1_masking_and_label_purification(
    data: QuadLayerGenomicData, cfg: PipelineConfig
) -> Tuple[Dict[str, Any], EthnolinguisticPurifierState]:
    """Run Stage 1 MHC/inversion masking evaluation and boundary outlier audit."""
    logger.info("Stage 1: Genomic masking (MHC/inversions) and boundary outlier audit")

    s1_cfg = cfg.stage1
    seed = cfg.global_seed
    X_l2 = data.layer2_X_raw
    df_l2 = data.layer2_df

    X_l2_neutral = X_l2[:, data.neutral_feature_mask]
    X_l3_neutral = data.layer3_X_raw[:, data.neutral_feature_mask]
    X_l4_neutral = data.layer4_X_raw[:, data.neutral_feature_mask]

    purifier_state = fit_ethnolinguistic_label_purifier(
        X_l2_neutral,
        df_l2,
        seed=seed,
        pca_components=int(s1_cfg["pca_components"]),
        mcd_support_fraction=float(s1_cfg["mcd_support_fraction"]),
        gmm_components=int(s1_cfg["gmm_components"]),
        gmm_n_init=int(s1_cfg["gmm_n_init"]),
        ibs_q_cutoff_pct=float(s1_cfg["ibs_q_cutoff_pct"]),
        maha_q_cutoff_pct=float(s1_cfg["maha_q_cutoff_pct"]),
        posterior_threshold=float(s1_cfg["posterior_threshold"]),
    )

    sens_l2, flag_l2, post_l2 = apply_ethnolinguistic_label_purifier(purifier_state, X_l2_neutral, df_l2)
    sens_l3, flag_l3, post_l3 = apply_ethnolinguistic_label_purifier(purifier_state, X_l3_neutral, data.layer3_df)
    sens_l4, flag_l4, post_l4 = apply_ethnolinguistic_label_purifier(purifier_state, X_l4_neutral, data.layer4_df)

    for df_c, sens_c, flag_c, post_c in [
        (data.layer2_df, sens_l2, flag_l2, post_l2),
        (data.layer3_df, sens_l3, flag_l3, post_l3),
        (data.layer4_df, sens_l4, flag_l4, post_l4),
    ]:
        df_c["Purified_Ethno_Label"] = df_c["Primary_Ethno_Label"]
        df_c["Sensitivity_Trimmed_Label"] = sens_c
        df_c["Flagged_Admin_Mislabeled"] = flag_c.astype(int)
        df_c["Sympatric_NonTurkic_Posterior"] = post_c

    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(purifier_state, cfg.paths.models_dir / "purifier_state.joblib")

    in_boundary_l2, _, _ = score_nonturkic_boundary_blind(
        purifier_state, X_l2_neutral, df_l2["IBD_Total_Steppe_cM"].to_numpy(dtype=float)
    )
    verified_nonturkic_l2 = df_l2["Primary_Ethno_Label"].to_numpy(dtype=int) == 0
    verified_turkic_l2 = ~verified_nonturkic_l2
    nonturkic_containment_l2 = float(np.mean(in_boundary_l2[verified_nonturkic_l2]))
    turkic_overlap_rate_l2 = float(np.mean(in_boundary_l2[verified_turkic_l2]))
    flagged_mean_post_l2 = float(np.mean(post_l2[flag_l2])) if np.any(flag_l2) else float("nan")

    # Discovery-imputed simplex NNLS preview for Western Turkic boundary overlap summary
    W2_emp = solve_simplex_projected_nnls(
        X_l2_neutral, data.ancient_signature_matrix, feature_medians=purifier_state.feature_medians
    )
    df_l2["Empirical_W_SSM"] = W2_emp[:, 0]
    west_mask = df_l2["Nominal_Pop"].isin(["Azerbaijanis", "Anatolian_Turks", "Gagauz", "Balkars", "Kumyks"])
    west_turkic_all = west_mask & (df_l2["Primary_Ethno_Label"] == 1)
    west_turkic_unflagged = west_mask & (df_l2["Sensitivity_Trimmed_Label"] == 1)
    n_west_total = int(np.sum(west_turkic_all))
    n_west_unflagged = int(np.sum(west_turkic_unflagged))
    ssm_unpurified = float(df_l2.loc[west_turkic_all, "Empirical_W_SSM"].mean())
    ssm_unflagged = (
        float(df_l2.loc[west_turkic_unflagged, "Empirical_W_SSM"].mean())
        if n_west_unflagged > 0
        else float("nan")
    )

    ibd_unpurified = float(df_l2.loc[west_turkic_all, "IBD_Total_Steppe_cM"].mean())
    ibd_unflagged = (
        float(df_l2.loc[west_turkic_unflagged, "IBD_Total_Steppe_cM"].mean())
        if n_west_unflagged > 0
        else float("nan")
    )

    # 5-fold CV comparing MHC/HLA-only (M=0) vs neutral autosomal windows (M=1)
    skf = StratifiedKFold(n_splits=int(s1_cfg["cv_splits"]), shuffle=True, random_state=seed)
    y_target = df_l2["Primary_Ethno_Label"].to_numpy(dtype=int)
    X_hla = X_l2[:, data.hla_mhc_feature_mask]

    oof_hla = np.zeros(len(y_target), dtype=float)
    oof_neutral = np.zeros(len(y_target), dtype=float)

    for tr_idx, va_idx in skf.split(X_l2, y_target):
        med_h = fit_column_medians(X_hla[tr_idx], fallback=0.5)
        X_h_tr = impute_with_medians(X_hla[tr_idx], med_h)
        X_h_va = impute_with_medians(X_hla[va_idx], med_h)
        scaler_h = StandardScaler().fit(X_h_tr)
        clf_h = LogisticRegression(C=float(s1_cfg["hla_logreg_c"]), max_iter=500, random_state=seed)
        clf_h.fit(scaler_h.transform(X_h_tr), y_target[tr_idx])
        oof_hla[va_idx] = clf_h.predict_proba(scaler_h.transform(X_h_va))[:, 1]

        med_n = fit_column_medians(X_l2_neutral[tr_idx], fallback=0.5)
        X_n_tr = impute_with_medians(X_l2_neutral[tr_idx], med_n)
        X_n_va = impute_with_medians(X_l2_neutral[va_idx], med_n)
        scaler_n = StandardScaler().fit(X_n_tr)
        clf_n = LogisticRegression(
            C=float(s1_cfg["neutral_logreg_c"]), max_iter=500, random_state=seed
        )
        clf_n.fit(scaler_n.transform(X_n_tr), y_target[tr_idx])
        oof_neutral[va_idx] = clf_n.predict_proba(scaler_n.transform(X_n_va))[:, 1]

    auroc_hla = float(roc_auc_score(y_target, oof_hla))
    auroc_neutral = float(roc_auc_score(y_target, oof_neutral))
    z_delong, p_delong, _, _ = exact_delong_roc_test(y_target, oof_neutral, oof_hla)

    logger.info(
        f"Stage 1: MHC/HLA-only (M=0) OOF AUROC={auroc_hla:.4f} vs. "
        f"neutral autosomal (M=1) OOF AUROC={auroc_neutral:.4f} "
        f"(DeLong Z={z_delong:.2f}, p={p_delong:.2e}) | "
        f"Maha Q95={purifier_state.maha_q95_cutoff:.2f} | "
        f"flagged (L2/L3/L4)={int(np.sum(flag_l2))}/{int(np.sum(flag_l3))}/{int(np.sum(flag_l4))}"
    )

    stage1_res = {
        "n_neutral_features": int(np.sum(data.neutral_feature_mask)),
        "n_hla_masked_features": int(np.sum(data.hla_mhc_feature_mask)),
        "n_housekeeping_features": int(np.sum(data.housekeeping_feature_mask)),
        "auroc_hla_only_m0": auroc_hla,
        "auroc_neutral_autosomal_m1": auroc_neutral,
        "delong_z_neutral_vs_hla": z_delong,
        "delong_p_neutral_vs_hla": p_delong,
        "frozen_maha_q95_cutoff": purifier_state.maha_q95_cutoff,
        "frozen_ibd_q88_cutoff": purifier_state.ibd_steppe_q88_cutoff,
        "flagged_boundary_overlap_l2": int(np.sum(flag_l2)),
        "flagged_boundary_overlap_l3": int(np.sum(flag_l3)),
        "flagged_boundary_overlap_l4": int(np.sum(flag_l4)),
        "nonturkic_boundary_containment_rate_l2": nonturkic_containment_l2,
        "turkic_boundary_overlap_rate_l2": turkic_overlap_rate_l2,
        "flagged_boundary_mean_posterior_l2": flagged_mean_post_l2,
        "western_turkic_discovery_n_total": n_west_total,
        "western_turkic_discovery_n_outside_boundary": n_west_unflagged,
        "western_turkic_ssm_all_pct": ssm_unpurified * 100.0,
        "western_turkic_ssm_outside_boundary_pct": ssm_unflagged * 100.0 if not np.isnan(ssm_unflagged) else float("nan"),
        "western_turkic_ibs_all_cm": ibd_unpurified,
        "western_turkic_ibs_outside_boundary_cm": ibd_unflagged,
        "oof_hla_probs": oof_hla,
        "oof_neutral_probs": oof_neutral,
    }
    return stage1_res, purifier_state
