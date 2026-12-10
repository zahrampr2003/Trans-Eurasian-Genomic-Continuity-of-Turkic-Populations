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
from .io_plink import QuadLayerGenomicData
from .stage2_orthogonalize import (
    apply_partitioned_gram_orthogonalizer,
    fit_partitioned_gram_orthogonalizer,
)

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

    # Precompute fold-specific orthogonalized and scaled matrices for 1-SE inner CV
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 550)
    inner_fold_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f_k, (tr_i, va_i) in enumerate(skf.split(X2_act, y_l2)):
        df_tr, df_va = df2.iloc[tr_i], df2.iloc[va_i]
        omega_i = fit_partitioned_gram_orthogonalizer(
            X2_act[tr_i], df_tr, y_l2[tr_i], fold_id=f_k + 1,
            train_indices=tr_i, val_indices=va_i, lambda_g=lambda_g,
        )
        X_tr_neu = apply_partitioned_gram_orthogonalizer(omega_i, X2_act[tr_i], df_tr)[:, :n_neutral]
        X_va_neu = apply_partitioned_gram_orthogonalizer(omega_i, X2_act[va_i], df_va)[:, :n_neutral]
        X_tr_cand, _ = assemble_multimodal_neutral_feature_matrix(
            X_tr_neu, df_tr, neutral_names, data.ancient_centroid_names
        )
        X_va_cand, _ = assemble_multimodal_neutral_feature_matrix(
            X_va_neu, df_va, neutral_names, data.ancient_centroid_names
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
