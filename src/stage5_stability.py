"""Stage 5: 1,000-iteration randomized ElasticNet stability selection and 1-SE parsimony rule."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData, compute_real_chromosomal_ibs_runs
from .stage2_orthogonalize import (
    apply_partitioned_gram_orthogonalizer,
    fit_partitioned_gram_orthogonalizer,
)
from .stage3_deconvolution import solve_simplex_projected_nnls
from .stats_utils import fit_column_medians

logger = logging.getLogger("TurkicArchaeogenetics")


def assemble_multimodal_neutral_feature_matrix(
    X_neutral_perp: np.ndarray,
    df_cohort: pd.DataFrame,
    neutral_feature_names: List[str],
    ancient_centroid_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Combine 5 NNLS poles, 3 log1p(Steppe IBS run) bins, and 120 orthogonalized neutral windows."""
    nnls_cols = [f"NNLS_{c}" for c in ancient_centroid_names]
    ibs_cols = ["IBD_1_to_2cM", "IBD_2_to_5cM", "IBD_gt_5cM"]

    W_mat = df_cohort[nnls_cols].to_numpy(dtype=float)
    I_mat = np.log1p(np.maximum(df_cohort[ibs_cols].to_numpy(dtype=float), 0.0))

    X_combined = np.hstack([W_mat, I_mat, X_neutral_perp])
    combined_names = nnls_cols + ibs_cols + list(neutral_feature_names)
    return X_combined, combined_names


def _robust_scale_fit_transform(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.median(X_train, axis=0)
    raw_iqr = np.percentile(X_train, 75.0, axis=0) - np.percentile(X_train, 25.0, axis=0)
    iqr = np.where(raw_iqr > 1e-6, raw_iqr, 1.0)
    X_s = np.clip((X_train - med[None, :]) / iqr[None, :], -4.5, 4.5)
    return X_s, med, iqr


def _robust_scale_transform(X_eval: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    return np.clip((X_eval - med[None, :]) / iqr[None, :], -4.5, 4.5)


def fit_discovery_reference_poles(
    X_neutral_train: np.ndarray,
    df_train: pd.DataFrame,
    layer1_pole: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Fit the 4 Discovery non-Steppe NNLS poles on training rows only and combine with Layer 1."""
    poles: List[np.ndarray] = [np.asarray(layer1_pole, dtype=np.float64)]
    y_tr = df_train["Primary_Ethno_Label"].to_numpy(dtype=int)
    for p_entry in cfg.stage3["reference_poles"][1:]:
        p_mask = df_train["Nominal_Pop"].isin(p_entry["populations"]).to_numpy()
        if int(np.sum(p_mask)) == 0:
            p_mask = y_tr == 0
        with np.errstate(all="ignore"):
            vec = np.nanmean(X_neutral_train[p_mask], axis=0)
        poles.append(np.where(np.isnan(vec), 0.5, vec))
    return np.column_stack(poles)


def build_fold_multimodal_features(
    data: QuadLayerGenomicData,
    cfg: PipelineConfig,
    X_act_tr: np.ndarray,
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_act_ev: np.ndarray,
    df_ev: pd.DataFrame,
    fold_id: int = 0,
    train_indices: np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit NNLS poles, IBS 90th-percentile cutoffs, and FWL orthogonalizer strictly on training rows."""
    n_neutral = int(np.sum(data.neutral_feature_mask))
    lambda_g = float(cfg.stage2["lambda_ridge"])
    gm_cfg = cfg.genomic_masking

    # 1. Fit FWL orthogonalizer on training rows
    omega = fit_partitioned_gram_orthogonalizer(
        X_act_tr,
        df_tr,
        y_tr,
        fold_id=fold_id,
        train_indices=train_indices,
        val_indices=val_indices,
        lambda_g=lambda_g,
    )
    X_tr_neu_perp = apply_partitioned_gram_orthogonalizer(omega, X_act_tr, df_tr)[:, :n_neutral]
    X_ev_neu_perp = apply_partitioned_gram_orthogonalizer(omega, X_act_ev, df_ev)[:, :n_neutral]

    # 2. Fit 4 Discovery NNLS poles + medians on training rows and project via exact simplex QP
    X_tr_neu_raw = X_act_tr[:, :n_neutral]
    X_ev_neu_raw = X_act_ev[:, :n_neutral]
    S_tr = fit_discovery_reference_poles(
        X_tr_neu_raw, df_tr, data.ancient_signature_matrix[:, 0], cfg
    )
    med_tr = fit_column_medians(X_tr_neu_raw, fallback=0.5)
    W_tr = solve_simplex_projected_nnls(X_tr_neu_raw, S_tr, feature_medians=med_tr)
    W_ev = solve_simplex_projected_nnls(X_ev_neu_raw, S_tr, feature_medians=med_tr)

    # 3. Fit Steppe IBS concordance thresholds strictly on training rows
    tr_core_idx = df_tr["Core_Row_Index"].to_numpy(dtype=int)
    ev_core_idx = df_ev["Core_Row_Index"].to_numpy(dtype=int)
    G_ibs_pair = np.vstack([data.G_core_ibs_oriented[tr_core_idx], data.G_core_ibs_oriented[ev_core_idx]])
    is_tr_mask = np.zeros(len(tr_core_idx) + len(ev_core_idx), dtype=bool)
    is_tr_mask[: len(tr_core_idx)] = True
    i12, i25, i5 = compute_real_chromosomal_ibs_runs(
        G_ibs_pair,
        data.chr_ibs_2400,
        data.bp_ibs_2400,
        data.ssm_ibs_ref_2400,
        data.out_ibs_ref_2400,
        is_tr_mask,
        concordance_floor=float(gm_cfg["ibs_concordance_floor"]),
        discovery_percentile=float(gm_cfg["ibs_discovery_percentile"]),
        bp_per_cm=float(gm_cfg["ibs_bp_per_cm"]),
        max_inter_snp_gap_bp=int(gm_cfg.get("ibs_max_inter_snp_gap_bp", 3_000_000)),
        min_snps_per_run=int(gm_cfg.get("ibs_min_snps_per_run", 3)),
        max_tract_cm=float(gm_cfg["ibs_max_tract_cm"]),
    )
    I_pair = np.log1p(np.maximum(np.column_stack([i12, i25, i5]), 0.0))
    I_tr = I_pair[: len(tr_core_idx)]
    I_ev = I_pair[len(tr_core_idx) :]

    X_tr_cand = np.hstack([W_tr, I_tr, X_tr_neu_perp])
    X_ev_cand = np.hstack([W_ev, I_ev, X_ev_neu_perp])
    return X_tr_cand, X_ev_cand


def rank_features_elasticnet_stability(
    X_cand_train: np.ndarray,
    y_train: np.ndarray,
    n_bootstraps: int,
    sub_frac: float,
    w_low: float,
    w_high: float,
    alpha_en: float,
    l1_en: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run randomized ElasticNet stability ranking strictly on a given training matrix."""
    n_features = X_cand_train.shape[1]
    rng = np.random.default_rng(seed)
    selection_counts = np.zeros(n_features, dtype=np.float64)
    coef_sums = np.zeros(n_features, dtype=np.float64)

    idx_pos = np.where(y_train == 1)[0]
    idx_neg = np.where(y_train == 0)[0]
    n_sub_pos = max(2, int(sub_frac * len(idx_pos)))
    n_sub_neg = max(2, int(sub_frac * len(idx_neg)))

    for _ in range(n_bootstraps):
        sub_p = rng.choice(idx_pos, size=n_sub_pos, replace=False)
        sub_n = rng.choice(idx_neg, size=n_sub_neg, replace=False)
        sub_idx = np.concatenate([sub_p, sub_n])
        X_sub_s, _, _ = _robust_scale_fit_transform(X_cand_train[sub_idx])
        weakness_w = rng.uniform(w_low, w_high, size=n_features)
        enet = ElasticNet(
            alpha=alpha_en,
            l1_ratio=l1_en,
            max_iter=1000,
            tol=1e-3,
            random_state=int(rng.integers(1, 1_000_000)),
        )
        enet.fit(X_sub_s * weakness_w[None, :], y_train[sub_idx].astype(float))
        beta = enet.coef_ * weakness_w
        selection_counts += (np.abs(beta) > 1e-4).astype(float)
        coef_sums += np.abs(beta)

    pi_probs = selection_counts / float(n_bootstraps)
    mean_abs_beta = coef_sums / float(n_bootstraps)
    rank_score = pi_probs + 1e-4 * (mean_abs_beta / (np.max(mean_abs_beta) + 1e-8))
    return np.argsort(rank_score)[::-1], pi_probs, mean_abs_beta


def run_stage5_elasticnet_stability_selection(
    data: QuadLayerGenomicData,
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    """Run 1,000-iteration randomized ElasticNet stability selection and 5-fold 1-SE parsimony."""
    logger.info("Stage 5: 1,000-iteration randomized ElasticNet stability selection and 1-SE rule")

    s5_cfg = cfg.stage5
    seed = cfg.global_seed
    lambda_g = float(cfg.stage2["lambda_ridge"])
    n_bootstraps = int(s5_cfg["n_bootstraps"])
    sub_frac = float(s5_cfg["subsample_fraction"])
    w_low = float(s5_cfg["weakness_low"])
    w_high = float(s5_cfg["weakness_high"])
    alpha_en = float(s5_cfg["elasticnet_alpha"])
    l1_en = float(s5_cfg["elasticnet_l1_ratio"])
    k_grid = [int(k) for k in s5_cfg["k_grid"]]
    min_k = int(s5_cfg["min_k_parsimony"])
    n_splits = int(s5_cfg["cv_splits"])

    active_mask = data.neutral_feature_mask | data.housekeeping_feature_mask
    n_neutral = int(np.sum(data.neutral_feature_mask))
    X2_act = data.layer2_X_raw[:, active_mask]
    df2 = data.layer2_df
    y_l2 = df2["Primary_Ethno_Label"].to_numpy(dtype=int)
    neutral_names = [fn for fn, m in zip(data.all_feature_names, data.neutral_feature_mask) if m]

    _, cand_names = assemble_multimodal_neutral_feature_matrix(
        np.zeros((len(y_l2), n_neutral), dtype=float),
        df2,
        neutral_names,
        data.ancient_centroid_names,
    )
    n_features = len(cand_names)

    rng = np.random.default_rng(seed + 505)
    selection_counts = np.zeros(n_features, dtype=np.float64)
    coef_sums = np.zeros(n_features, dtype=np.float64)

    idx_pos = np.where(y_l2 == 1)[0]
    idx_neg = np.where(y_l2 == 0)[0]
    n_sub_pos = int(sub_frac * len(idx_pos))
    n_sub_neg = int(sub_frac * len(idx_neg))

    # Fit orthogonalizer and robust scaling within each bootstrap subsample
    for _ in range(n_bootstraps):
        sub_p = rng.choice(idx_pos, size=n_sub_pos, replace=False)
        sub_n = rng.choice(idx_neg, size=n_sub_neg, replace=False)
        sub_idx = np.concatenate([sub_p, sub_n])

        df_sub = df2.iloc[sub_idx]
        y_sub = y_l2[sub_idx]
        omega_sub = fit_partitioned_gram_orthogonalizer(
            X2_act[sub_idx], df_sub, y_sub, fold_id=-1, lambda_g=lambda_g
        )
        X_sub_neu_perp = apply_partitioned_gram_orthogonalizer(omega_sub, X2_act[sub_idx], df_sub)[:, :n_neutral]
        X_sub_cand, _ = assemble_multimodal_neutral_feature_matrix(
            X_sub_neu_perp, df_sub, neutral_names, data.ancient_centroid_names
        )
        X_sub_scaled, _, _ = _robust_scale_fit_transform(X_sub_cand)

        weakness_w = rng.uniform(w_low, w_high, size=n_features)
        X_sub_weighted = X_sub_scaled * weakness_w[None, :]

        enet = ElasticNet(
            alpha=alpha_en,
            l1_ratio=l1_en,
            max_iter=1000,
            tol=1e-3,
            random_state=int(rng.integers(1, 1_000_000)),
        )
        enet.fit(X_sub_weighted, y_sub.astype(float))
        beta = enet.coef_ * weakness_w
        selected = np.abs(beta) > 1e-4
        selection_counts += selected.astype(float)
        coef_sums += np.abs(beta)

    pi_probs = selection_counts / float(n_bootstraps)
    mean_abs_beta = coef_sums / float(n_bootstraps)

    rank_score = pi_probs + 1e-4 * (mean_abs_beta / (np.max(mean_abs_beta) + 1e-8))
    rank_order = np.argsort(rank_score)[::-1]

    # Precompute fold-specific NNLS, IBS, orthogonalized, and scaled matrices for 1-SE inner CV
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 550)
    inner_fold_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f_k, (tr_i, va_i) in enumerate(skf.split(X2_act, y_l2)):
        df_tr, df_va = df2.iloc[tr_i], df2.iloc[va_i]
        X_tr_cand, X_va_cand = build_fold_multimodal_features(
            data,
            cfg,
            X2_act[tr_i],
            df_tr,
            y_l2[tr_i],
            X2_act[va_i],
            df_va,
            fold_id=f_k + 1,
            train_indices=tr_i,
            val_indices=va_i,
        )
        X_tr_s, med_i, iqr_i = _robust_scale_fit_transform(X_tr_cand)
        X_va_s = _robust_scale_transform(X_va_cand, med_i, iqr_i)
        inner_fold_data.append((X_tr_s, y_l2[tr_i], X_va_s, y_l2[va_i]))

    cv_means: List[float] = []
    cv_ses: List[float] = []
    for k in k_grid:
        top_k_idx = rank_order[:k]
        fold_aucs = []
        for X_tr_s, y_tr_i, X_va_s, y_va_i in inner_fold_data:
            clf = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
            clf.fit(X_tr_s[:, top_k_idx], y_tr_i)
            p_va = clf.predict_proba(X_va_s[:, top_k_idx])[:, 1]
            fold_aucs.append(float(roc_auc_score(y_va_i, p_va)))
        fold_aucs_arr = np.array(fold_aucs, dtype=float)
        cv_means.append(float(np.mean(fold_aucs_arr)))
        cv_ses.append(float(np.std(fold_aucs_arr, ddof=1) / math.sqrt(float(n_splits))))

    cv_means_arr = np.array(cv_means)
    cv_ses_arr = np.array(cv_ses)
    best_idx = int(np.argmax(cv_means_arr))
    one_se_thresh = float(cv_means_arr[best_idx] - cv_ses_arr[best_idx])

    k_star = int(k_grid[best_idx])
    for idx_k, k_val in enumerate(k_grid):
        if k_val >= min_k and cv_means_arr[idx_k] >= one_se_thresh:
            k_star = int(k_val)
            break

    selected_indices = rank_order[:k_star]
    selected_names = [cand_names[i] for i in selected_indices]

    stability_rows = []
    for r_i, feat_idx in enumerate(rank_order[:30]):
        stability_rows.append(
            {
                "Rank": r_i + 1,
                "Feature_Index": int(feat_idx),
                "Feature_Name": cand_names[feat_idx],
                "Stability_Probability_Pi": float(pi_probs[feat_idx]),
                "Mean_ElasticNet_Beta": float(mean_abs_beta[feat_idx]),
                "Selected_1SE_Signature": int(r_i < k_star),
            }
        )

    pd.DataFrame(stability_rows).to_csv(
        cfg.paths.results_tables_dir / "stage5_elasticnet_stability_selection.tsv", sep="\t", index=False
    )

    logger.info(
        f"Stage 5: Max 5-fold inner CV AUROC={cv_means_arr[best_idx]:.4f} "
        f"+/- {cv_ses_arr[best_idx]:.4f} | 1-SE threshold={one_se_thresh:.4f} | "
        f"selected k*={k_star}"
    )
    logger.info(f"Stage 5: Top 5 selected features: {selected_names[:5]}")

    return {
        "k_star": k_star,
        "selected_feature_indices": selected_indices.tolist(),
        "selected_feature_names": selected_names,
        "candidate_feature_names": cand_names,
        "k_grid": k_grid,
        "cv_auroc_means": cv_means_arr.tolist(),
        "cv_auroc_ses": cv_ses_arr.tolist(),
        "best_cv_auroc": float(cv_means_arr[best_idx]),
        "one_se_threshold": one_se_thresh,
        "top_30_features": stability_rows,
    }
