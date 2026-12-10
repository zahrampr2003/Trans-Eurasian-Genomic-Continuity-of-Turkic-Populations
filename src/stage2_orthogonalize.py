"""Stage 2: Out-of-fold Frisch-Waugh-Lovell regional and batch orthogonalization (Omega_k)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import linalg, stats
from sklearn.model_selection import StratifiedKFold

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData
from .stats_utils import (
    benjamini_hochberg_fdr,
    fit_column_medians,
    impute_with_medians,
    sha256_of_array,
)

logger = logging.getLogger("TurkicArchaeogenetics")


@dataclass
class ZeroLeakageFoldState:
    fold_id: int
    train_sha256: str
    val_sha256: str
    feature_medians: np.ndarray
    feature_iqrs: np.ndarray
    cov_means: np.ndarray
    cov_stds: np.ndarray
    gamma_c_nuisance: np.ndarray
    beta_y_protected: np.ndarray
    lambda_ridge: float


def build_nuisance_covariate_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build spatial & multi-panel nuisance design matrix C_raw with distinct b1, b2, b3 indicators."""
    lat = df["Latitude"].to_numpy(dtype=float)
    lon = df["Longitude"].to_numpy(dtype=float)
    batch_ids = df["Batch_ID"].to_numpy(dtype=int)
    b1 = (batch_ids == 1).astype(float)
    b2 = (batch_ids == 2).astype(float)
    b3 = (batch_ids == 3).astype(float)
    return np.column_stack([lat, lon, lat * lon / 100.0, b1, b2, b3])


def fit_partitioned_gram_orthogonalizer(
    X_train: np.ndarray,
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    fold_id: int = 0,
    val_indices: Optional[np.ndarray] = None,
    train_indices: Optional[np.ndarray] = None,
    lambda_g: float = 80.0,
) -> ZeroLeakageFoldState:
    """Fit Frisch-Waugh-Lovell regional and batch orthogonalizer on training rows."""
    if train_indices is not None and val_indices is not None:
        overlap = set(train_indices.tolist()).intersection(set(val_indices.tolist()))
        assert len(overlap) == 0, f"Index overlap detected in fold {fold_id}: {len(overlap)} shared rows"
        tr_hash = sha256_of_array(train_indices)
        va_hash = sha256_of_array(val_indices)
    else:
        tr_hash = sha256_of_array(np.nan_to_num(X_train[:5], nan=-1.0))
        va_hash = "FULL_DISCOVERY_LOCK"

    medians = fit_column_medians(X_train, fallback=0.5)
    with np.errstate(all="ignore"):
        q75 = np.nanpercentile(X_train, 75.0, axis=0)
        q25 = np.nanpercentile(X_train, 25.0, axis=0)
    raw_iqr = q75 - q25
    iqrs = np.where((~np.isnan(raw_iqr)) & (raw_iqr > 1e-6), raw_iqr, 1.0)

    X_imp = impute_with_medians(X_train, medians)
    X_tilde = (X_imp - medians[None, :]) / iqrs[None, :]

    C_raw = build_nuisance_covariate_matrix(df_train)
    cov_means = np.mean(C_raw, axis=0)
    cov_raw_stds = np.std(C_raw, axis=0, ddof=1)
    cov_stds = np.where(cov_raw_stds > 1e-6, cov_raw_stds, 1.0)
    C_tilde = (C_raw - cov_means[None, :]) / cov_stds[None, :]

    y_vec = y_train.astype(float)[:, None]
    y_tilde = y_vec - np.mean(y_vec)

    proj_y_on_c = (y_tilde.T @ C_tilde) / float(np.sum(y_tilde**2) + 1e-8)
    C_orth = C_tilde - (y_tilde @ proj_y_on_c)

    D_aug = np.hstack([C_orth, y_tilde])
    q_plus_1 = D_aug.shape[1]
    gram_reg = D_aug.T @ D_aug + lambda_g * np.eye(q_plus_1, dtype=float)
    rhs = D_aug.T @ X_tilde
    theta_hat = linalg.solve(gram_reg, rhs, assume_a="pos")

    return ZeroLeakageFoldState(
        fold_id=fold_id,
        train_sha256=tr_hash,
        val_sha256=va_hash,
        feature_medians=medians,
        feature_iqrs=iqrs,
        cov_means=cov_means,
        cov_stds=cov_stds,
        gamma_c_nuisance=theta_hat[:-1, :],
        beta_y_protected=theta_hat[-1:, :],
        lambda_ridge=lambda_g,
    )


def apply_partitioned_gram_orthogonalizer(
    state: ZeroLeakageFoldState, X_eval: np.ndarray, df_eval: pd.DataFrame
) -> np.ndarray:
    """Apply frozen fold/master orthogonalizer parameters to evaluation rows."""
    X_imp = impute_with_medians(X_eval, state.feature_medians)
    X_tilde = (X_imp - state.feature_medians[None, :]) / state.feature_iqrs[None, :]

    C_raw = build_nuisance_covariate_matrix(df_eval)
    C_tilde = (C_raw - state.cov_means[None, :]) / state.cov_stds[None, :]

    return X_tilde - (C_tilde @ state.gamma_c_nuisance)


def run_stage2_zero_leakage_and_orthogonalization(
    data: QuadLayerGenomicData, cfg: PipelineConfig
) -> Tuple[
    Dict[str, Any],
    ZeroLeakageFoldState,
    List[ZeroLeakageFoldState],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Run out-of-fold Discovery orthogonalization and locked Holdout projection.

    Returns:
      stage2_summary, master_omega_state, fold_states,
      X2_neutral_perp_oof (OOF-projected Layer 2),
      X2_neutral_perp_locked (full Layer 2 projected by master_omega_state),
      X3_neutral_perp (Val 1 projected by master_omega_state),
      X4_neutral_perp (Val 2 projected by master_omega_state)
    """
    logger.info("Stage 2: Out-of-fold FWL regional/batch orthogonalization (Omega_k)")

    s2_cfg = cfg.stage2
    seed = cfg.global_seed
    lambda_g = float(s2_cfg["lambda_ridge"])
    n_splits = int(s2_cfg["cv_splits"])

    active_mask = data.neutral_feature_mask | data.housekeeping_feature_mask
    X2_act = data.layer2_X_raw[:, active_mask]
    X3_act = data.layer3_X_raw[:, active_mask]
    X4_act = data.layer4_X_raw[:, active_mask]

    y2 = data.layer2_df["Primary_Ethno_Label"].to_numpy(dtype=int)
    y3 = data.layer3_df["Primary_Ethno_Label"].to_numpy(dtype=int)
    y4 = data.layer4_df["Primary_Ethno_Label"].to_numpy(dtype=int)

    n_neutral = int(np.sum(data.neutral_feature_mask))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_hashes: List[Dict[str, str]] = []
    fold_states: List[ZeroLeakageFoldState] = []
    X2_perp_oof_all = np.empty_like(X2_act, dtype=np.float64)

    for k, (tr_idx, va_idx) in enumerate(skf.split(X2_act, y2)):
        f_state = fit_partitioned_gram_orthogonalizer(
            X2_act[tr_idx],
            data.layer2_df.iloc[tr_idx],
            y2[tr_idx],
            fold_id=k + 1,
            val_indices=va_idx,
            train_indices=tr_idx,
            lambda_g=lambda_g,
        )
        X2_perp_oof_all[va_idx] = apply_partitioned_gram_orthogonalizer(
            f_state, X2_act[va_idx], data.layer2_df.iloc[va_idx]
        )
        fold_states.append(f_state)
        fold_hashes.append(
            {
                "fold": str(k + 1),
                "train_sha256": f_state.train_sha256[:16],
                "val_sha256": f_state.val_sha256[:16],
                "n_train": str(len(tr_idx)),
                "n_val": str(len(va_idx)),
            }
        )

    X2_neutral_perp_oof = X2_perp_oof_all[:, :n_neutral]
    X2_hk_perp_oof = X2_perp_oof_all[:, n_neutral:]

    # Fit full-Discovery orthogonalizer for prospective Holdout Val1/Val2 projection
    master_omega_state = fit_partitioned_gram_orthogonalizer(
        X2_act, data.layer2_df, y2, fold_id=0, lambda_g=lambda_g
    )
    X2_perp_locked_all = apply_partitioned_gram_orthogonalizer(master_omega_state, X2_act, data.layer2_df)
    X3_perp_all = apply_partitioned_gram_orthogonalizer(master_omega_state, X3_act, data.layer3_df)
    X4_perp_all = apply_partitioned_gram_orthogonalizer(master_omega_state, X4_act, data.layer4_df)

    X2_neutral_perp_locked = X2_perp_locked_all[:, :n_neutral]
    X3_neutral_perp = X3_perp_all[:, :n_neutral]
    X4_neutral_perp = X4_perp_all[:, :n_neutral]

    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(master_omega_state, cfg.paths.models_dir / "master_omega_state.joblib")
    joblib.dump(fold_states, cfg.paths.models_dir / "fold_omega_states.joblib")

    # Housekeeping negative-control false-positive check on OOF orthogonalized features
    hk_pvals = []
    for j in range(X2_hk_perp_oof.shape[1]):
        _, p_val = stats.ttest_ind(
            X2_hk_perp_oof[y2 == 1, j], X2_hk_perp_oof[y2 == 0, j], equal_var=False
        )
        hk_pvals.append(float(p_val))
    hk_qvals = benjamini_hochberg_fdr(np.asarray(hk_pvals))
    hk_false_positives = int(np.sum(hk_qvals < float(s2_cfg["fdr_alpha"])))

    def _effect_vector(X_mat: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
        m1 = np.mean(X_mat[y_vec == 1], axis=0)
        m0 = np.mean(X_mat[y_vec == 0], axis=0)
        s_pool = np.sqrt(
            0.5 * (np.var(X_mat[y_vec == 1], axis=0, ddof=1) + np.var(X_mat[y_vec == 0], axis=0, ddof=1)) + 1e-8
        )
        return (m1 - m0) / s_pool

    # Cross-cohort effect replication: OOF Discovery vs Holdout Val1 and Val2
    eff_l2 = _effect_vector(X2_neutral_perp_oof, y2)
    eff_l3 = _effect_vector(X3_neutral_perp, y3)
    eff_l4 = _effect_vector(X4_neutral_perp, y4)

    r_l2_l3, p_r23 = stats.pearsonr(eff_l2, eff_l3)
    rho_l2_l3, _ = stats.spearmanr(eff_l2, eff_l3)
    r_l2_l4, p_r24 = stats.pearsonr(eff_l2, eff_l4)
    rho_l2_l4, _ = stats.spearmanr(eff_l2, eff_l4)

    logger.info(
        f"Stage 2: Housekeeping negative-control FP (OOF)={hk_false_positives}/{X2_hk_perp_oof.shape[1]} "
        f"(min BH-FDR q={float(np.min(hk_qvals)):.3f})"
    )
    logger.info(
        f"Stage 2: Cross-cohort effect replication (OOF Discovery vs Holdout): "
        f"Val1 r={r_l2_l3:.4f} (p={p_r23:.2e}) | Val2 r={r_l2_l4:.4f} (p={p_r24:.2e})"
    )

    stage2_summary = {
        "fold_hash_manifest": fold_hashes,
        "nuisance_covariates": ["Latitude", "Longitude", "Lat_x_Lon_div100", "Batch1_Caucasus", "Batch2_Afghan", "Batch3_Khazar3"],
        "housekeeping_false_positives": hk_false_positives,
        "min_housekeeping_qval": float(np.min(hk_qvals)),
        "replication_r_l2_vs_l3": float(r_l2_l3),
        "replication_rho_l2_vs_l3": float(rho_l2_l3),
        "replication_r_l2_vs_l4": float(r_l2_l4),
        "replication_rho_l2_vs_l4": float(rho_l2_l4),
        "effect_sizes_l2": eff_l2.tolist(),
        "effect_sizes_l3": eff_l3.tolist(),
        "effect_sizes_l4": eff_l4.tolist(),
    }
    return (
        stage2_summary,
        master_omega_state,
        fold_states,
        X2_neutral_perp_oof,
        X2_neutral_perp_locked,
        X3_neutral_perp,
        X4_neutral_perp,
    )
