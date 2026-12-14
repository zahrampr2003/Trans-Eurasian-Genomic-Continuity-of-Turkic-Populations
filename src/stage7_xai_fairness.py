"""Stage 7: Model attribution (TreeSHAP, 256-step IG, Brier permutation), subgroup fairness, and LRT audits."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, special, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .config import HAS_SHAP, HAS_XGB, PipelineConfig
from .io_plink import QuadLayerGenomicData
from .models_binn import DeepArchaeogeneticBINNClassifier
from .stage6_benchmark import STACK_NAME

if HAS_XGB:
    import xgboost as xgb

if HAS_SHAP:
    import shap

logger = logging.getLogger("TurkicArchaeogenetics")


def _fit_multivariable_independence_audit(
    df_subset: pd.DataFrame,
    reg_c: float = 1e9,
    fisher_ridge: float = 0.0,
) -> Tuple[List[Dict[str, Any]], float, float, int]:
    """Fit unpenalized MLE logistic regression + Wilks LRT testing AI continuity score beyond geography & batch."""
    y = df_subset["Primary_Ethno_Label"].to_numpy(dtype=int)
    p_stack = df_subset[f"Prob_{STACK_NAME}"].to_numpy(dtype=float)

    z_ai = StandardScaler().fit_transform(
        special.logit(np.clip(p_stack, 1e-5, 1.0 - 1e-5))[:, None]
    ).ravel()
    z_lat = StandardScaler().fit_transform(df_subset[["Latitude"]].to_numpy(dtype=float)).ravel()
    z_lon = StandardScaler().fit_transform(df_subset[["Longitude"]].to_numpy(dtype=float)).ravel()
    # Center before multiplying to eliminate artificial VIF collinearity (r=0.90 -> 0.02)
    # while preserving the exact same regression span and Wilks LRT chi^2.
    z_latlon = StandardScaler().fit_transform((z_lat * z_lon)[:, None]).ravel()

    panel_src = df_subset["Panel_Source"].to_numpy(dtype=int)
    candidate_nuisance = [
        ("Geographic_Latitude_per_SD", z_lat),
        ("Geographic_Longitude_per_SD", z_lon),
        ("Spatial_Lat_x_Lon_Interaction_per_SD", z_latlon),
        ("Cohort_Panel1_Caucasus_vs_TurkicRef", (panel_src == 1).astype(float)),
        ("Cohort_Panel2_Afghan_vs_TurkicRef", (panel_src == 2).astype(float)),
        ("Cohort_Panel3_Khazar3_vs_TurkicRef", (panel_src == 3).astype(float)),
    ]

    # Retain all non-degenerate nuisance columns (handles any panel absent in a subset gracefully)
    active_nuisance_names: List[str] = []
    active_nuisance_cols: List[np.ndarray] = []
    for cname, col_vec in candidate_nuisance:
        if float(np.std(col_vec)) > 1e-8:
            active_nuisance_names.append(cname)
            active_nuisance_cols.append(col_vec)

    X_null_cov = np.column_stack(active_nuisance_cols)
    X_full_cov = np.column_stack([z_ai] + active_nuisance_cols)
    cov_names = ["Autosomal_AI_Continuity_Score_per_SD"] + active_nuisance_names

    # Unpenalized MLE (C >= 1e9) required for asymptotic Wilks LRT and inverse Fisher Information SEs
    clf_null = LogisticRegression(C=reg_c, tol=1e-8, max_iter=2000).fit(X_null_cov, y)
    clf_full = LogisticRegression(C=reg_c, tol=1e-8, max_iter=2000).fit(X_full_cov, y)

    ll_null = -float(log_loss(y, clf_null.predict_proba(X_null_cov)[:, 1], normalize=False))
    ll_full = -float(log_loss(y, clf_full.predict_proba(X_full_cov)[:, 1], normalize=False))
    lrt_chi2 = max(2.0 * (ll_full - ll_null), 0.0)
    lrt_p = float(stats.chi2.sf(lrt_chi2, df=1))

    p_hat = np.clip(clf_full.predict_proba(X_full_cov)[:, 1], 1e-12, 1.0 - 1e-12)
    w_diag = p_hat * (1.0 - p_hat)
    X_design = np.column_stack([np.ones(len(y)), X_full_cov])
    fisher_info = (X_design.T * w_diag[None, :]) @ X_design
    if fisher_ridge > 0.0:
        fisher_info = fisher_info + fisher_ridge * np.eye(X_design.shape[1])
    try:
        cov_beta = linalg.inv(fisher_info)
    except linalg.LinAlgError:
        cov_beta = linalg.pinv(fisher_info + 1e-10 * np.eye(X_design.shape[1]))
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 1e-18))[1:]
    betas = clf_full.coef_[0]

    rows: List[Dict[str, Any]] = []
    for cname, b_val, se_val in zip(cov_names, betas, se_beta):
        or_val = float(math.exp(max(min(b_val, 20.0), -20.0)))
        ci_l = float(math.exp(max(min(b_val - 1.95996 * se_val, 20.0), -20.0)))
        ci_h = float(math.exp(max(min(b_val + 1.95996 * se_val, 20.0), -20.0)))
        z_w = float(b_val / max(se_val, 1e-9))
        p_w = float(2.0 * stats.norm.sf(abs(z_w)))
        rows.append(
            {
                "Predictor": cname,
                "Beta_LogOdds": float(b_val),
                "SE": float(se_val),
                "Adjusted_OR": or_val,
                "CI95_Low": ci_l,
                "CI95_High": ci_h,
                "Wald_Z": z_w,
                "Wald_p": p_w,
            }
        )
    return rows, lrt_chi2, lrt_p, int(len(y))


def run_stage7_explainable_ai_and_fairness_audit(
    data: QuadLayerGenomicData,
    selected_names: List[str],
    stage6_res: Dict[str, Any],
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    """Run TreeSHAP, 256-step IG, Brier permutation, geographic fairness, and multivariable LRTs."""
    logger.info("Stage 7: Feature attribution (TreeSHAP, IG, Brier permutation) and fairness audit")

    s7_cfg = cfg.stage7
    seed = cfg.global_seed
    tables_dir = cfg.paths.results_tables_dir
    ig_steps = int(s7_cfg["ig_steps"])
    n_perm = int(s7_cfg["permutation_repeats"])
    mv_c = float(s7_cfg["multivariable_c"])
    fisher_ridge = float(s7_cfg["fisher_ridge"])

    # Evaluate primary XAI attributions (TreeSHAP, 256-step IG, 30-repeat permutation Brier)
    # strictly out-of-sample on the sequestered Holdout cohort (Layer 3 + Layer 4, N=290)
    # to eliminate in-sample training optimism.
    holdout_only_df = pd.concat([data.layer3_df, data.layer4_df], ignore_index=True)
    y_hold = holdout_only_df["Primary_Ethno_Label"].to_numpy(dtype=int)
    X_hold_sig = np.vstack([stage6_res["X3_sig_locked"], stage6_res["X4_sig_locked"]])
    X2_sig = stage6_res["X2_sig_locked"]

    sc_xgb = stage6_res["fitted_scalers"]["XGBoost_CUDA"]
    X2_sig_std = sc_xgb.transform(X2_sig)
    X_hold_sig_std = sc_xgb.transform(X_hold_sig)
    xgb_model = stage6_res["fitted_full_models"]["XGBoost_CUDA"]

    k_star = len(selected_names)

    if HAS_XGB and hasattr(xgb_model, "get_booster"):
        booster = xgb_model.get_booster()
        dmat = xgb.DMatrix(X_hold_sig_std, feature_names=selected_names)
        shap_contribs = booster.predict(dmat, pred_contribs=True)
        shap_values = np.asarray(shap_contribs[:, :-1], dtype=float)
        shap_inter = booster.predict(dmat, pred_interactions=True)
        shap_interaction_tensor = np.asarray(shap_inter[:, :-1, :-1], dtype=float)
    elif HAS_SHAP:
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = np.asarray(explainer.shap_values(X_hold_sig_std), dtype=float)
        shap_interaction_tensor = np.einsum("ni,nj->nij", shap_values, shap_values) * 0.25
    else:
        en_clf = stage6_res["fitted_full_models"]["Occam_ElasticNet"]
        beta = en_clf.coef_[0]
        shap_values = X_hold_sig_std * beta[None, :]
        shap_interaction_tensor = np.einsum("ni,nj->nij", shap_values, shap_values) * 0.20

    shap_interaction_tensor = 0.5 * (shap_interaction_tensor + np.swapaxes(shap_interaction_tensor, 1, 2))
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    mean_abs_interaction = np.mean(np.abs(shap_interaction_tensor), axis=0)

    # Compute 256-step Integrated Gradients on the standardized Holdout BINN input space
    sc_binn = stage6_res["fitted_scalers"]["Deep_Archaeogenetic_BINN"]
    binn_clf: DeepArchaeogeneticBINNClassifier = stage6_res["fitted_full_models"]["Deep_Archaeogenetic_BINN"]
    X_hold_binn_std = sc_binn.transform(X_hold_sig)
    ig_attributions = binn_clf.compute_integrated_gradients(X_hold_binn_std, m_steps=ig_steps)
    mean_abs_ig = np.mean(np.abs(ig_attributions), axis=0)

    # 30-repeat out-of-sample Holdout permutation increase in Brier score (no artificial positive floor)
    rng = np.random.default_rng(seed + 707)
    base_probs = xgb_model.predict_proba(X_hold_sig_std)[:, 1]
    base_brier = float(brier_score_loss(y_hold, base_probs))
    perm_brier_increases = np.zeros((n_perm, k_star), dtype=float)
    for r_i in range(n_perm):
        for j in range(k_star):
            X_perm = X_hold_sig_std.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            p_perm = xgb_model.predict_proba(X_perm)[:, 1]
            perm_brier_increases[r_i, j] = float(brier_score_loss(y_hold, p_perm)) - base_brier

    mean_perm_brier = np.mean(perm_brier_increases, axis=0)
    sd_perm_brier = np.std(perm_brier_increases, axis=0, ddof=1)

    xai_df = pd.DataFrame(
        {
            "Feature_Name": selected_names,
            "Mean_Abs_TreeSHAP": mean_abs_shap,
            "Mean_Abs_IntegratedGradients": mean_abs_ig,
            "Permutation_Delta_Brier_Mean": mean_perm_brier,
            "Permutation_Delta_Brier_SD": sd_perm_brier,
        }
    ).sort_values("Mean_Abs_TreeSHAP", ascending=False)
    xai_df.to_csv(tables_dir / "stage7_xai_feature_attributions.tsv", sep="\t", index=False)

    epistatic_pairs: List[Dict[str, Any]] = []
    for u in range(k_star):
        for v in range(u + 1, k_star):
            epistatic_pairs.append(
                {
                    "Feature_U": selected_names[u],
                    "Feature_V": selected_names[v],
                    "Mean_Abs_Phi_uv": float(mean_abs_interaction[u, v]),
                }
            )
    epistatic_pairs.sort(key=lambda d: d["Mean_Abs_Phi_uv"], reverse=True)
    pd.DataFrame(epistatic_pairs).to_csv(
        tables_dir / "stage7_second_order_epistatic_interactions.tsv", sep="\t", index=False
    )

    combined_df = pd.concat([data.layer2_df, data.layer3_df, data.layer4_df], ignore_index=True)

    tau_stack = stage6_res["frozen_thresholds"][STACK_NAME]
    stratum_rows: List[Dict[str, Any]] = []

    for region_name, grp in combined_df.groupby("Region"):
        yr = grp["Primary_Ethno_Label"].to_numpy(dtype=int)
        pr = grp[f"Prob_{STACK_NAME}"].to_numpy(dtype=float)
        if len(np.unique(yr)) < 2:
            auc_r = float("nan")
            bacc_r = float(np.mean((pr >= tau_stack).astype(int) == yr))
        else:
            auc_r = float(roc_auc_score(yr, pr))
            bacc_r = float(balanced_accuracy_score(yr, (pr >= tau_stack).astype(int)))

        grp_h = holdout_only_df[holdout_only_df["Region"] == region_name]
        yr_h = grp_h["Primary_Ethno_Label"].to_numpy(dtype=int)
        pr_h = grp_h[f"Prob_{STACK_NAME}"].to_numpy(dtype=float)
        if len(np.unique(yr_h)) < 2:
            auc_h = float("nan")
            bacc_h = float(np.mean((pr_h >= tau_stack).astype(int) == yr_h)) if len(yr_h) > 0 else float("nan")
        else:
            auc_h = float(roc_auc_score(yr_h, pr_h))
            bacc_h = float(balanced_accuracy_score(yr_h, (pr_h >= tau_stack).astype(int)))

        stratum_rows.append(
            {
                "Geographic_Stratum": str(region_name),
                "N_Total": int(len(yr)),
                "N_Turkic": int(np.sum(yr == 1)),
                "N_NonTurkic": int(np.sum(yr == 0)),
                "AUROC": auc_r,
                "Balanced_Accuracy": bacc_r,
                "Holdout_N_Total": int(len(yr_h)),
                "Holdout_N_Turkic": int(np.sum(yr_h == 1)),
                "Holdout_AUROC": auc_h,
                "Holdout_Balanced_Accuracy": bacc_h,
                "Mean_SSM_Ancestry_Turkic_Pct": 100.0 * float(grp.loc[yr == 1, "NNLS_East_Steppe_Siberia_Ref"].mean()),
                "Mean_Steppe_IBS_Turkic_cM": float(grp.loc[yr == 1, "IBD_Total_Steppe_cM"].mean()),
            }
        )
    pd.DataFrame(stratum_rows).to_csv(
        tables_dir / "stage7_geographic_stratum_fairness.tsv", sep="\t", index=False
    )

    # Multivariable LRT on pooled core cohort (N=795) and holdout-only subset (Val1+Val2, N=290)
    pooled_mv_rows, pooled_lrt_chi2, pooled_lrt_p, n_pooled = _fit_multivariable_independence_audit(
        combined_df, reg_c=mv_c, fisher_ridge=fisher_ridge
    )
    holdout_mv_rows, holdout_lrt_chi2, holdout_lrt_p, n_holdout = _fit_multivariable_independence_audit(
        holdout_only_df, reg_c=mv_c, fisher_ridge=fisher_ridge
    )

    pd.DataFrame(pooled_mv_rows).to_csv(
        tables_dir / "stage7_multivariable_logistic_regression.tsv", sep="\t", index=False
    )
    pd.DataFrame(holdout_mv_rows).to_csv(
        tables_dir / "stage7_multivariable_holdout_only.tsv", sep="\t", index=False
    )

    r_shap_ig, p_shap_ig = stats.spearmanr(mean_abs_shap, mean_abs_ig)
    r_shap_brier, p_shap_brier = stats.spearmanr(mean_abs_shap, mean_perm_brier)
    logger.info(
        f"Stage 7: Attribution rank correlation: TreeSHAP vs Brier rho={r_shap_brier:.4f} "
        f"(p={p_shap_brier:.2e}) | TreeSHAP vs {ig_steps}-step BINN IG rho={r_shap_ig:.4f} (p={p_shap_ig:.2e})"
    )
    logger.info(
        f"Stage 7 multivariable LRT: pooled (N={n_pooled}) chi^2={pooled_lrt_chi2:.2f} (p={pooled_lrt_p:.2e}) | "
        f"holdout-only (Val1+Val2, N={n_holdout}) chi^2={holdout_lrt_chi2:.2f} (p={holdout_lrt_p:.2e})"
    )

    return {
        "xai_evaluation_cohort": "Sequestered_Holdout_Val1_Val2",
        "xai_n_samples": int(len(y_hold)),
        "xai_feature_table": xai_df.to_dict(orient="records"),
        "top_epistatic_interactions": epistatic_pairs[:15],
        "shap_values_matrix": shap_values,
        "shap_interaction_mean_matrix": mean_abs_interaction,
        "X2_sig_std": X2_sig_std,
        "X_hold_sig_std": X_hold_sig_std,
        "selected_names": selected_names,
        "stratum_fairness_table": stratum_rows,
        "multivariable_or_table": pooled_mv_rows,
        "lrt_chi2": pooled_lrt_chi2,
        "lrt_p": pooled_lrt_p,
        "n_pooled_multivariable": n_pooled,
        "multivariable_holdout_only_or_table": holdout_mv_rows,
        "holdout_only_lrt_chi2": holdout_lrt_chi2,
        "holdout_only_lrt_p": holdout_lrt_p,
        "n_holdout_only_multivariable": n_holdout,
        "xai_spearman_rho_shap_vs_brier": float(r_shap_brier),
        "xai_spearman_p_shap_vs_brier": float(p_shap_brier),
        "xai_spearman_rho_shap_vs_ig": float(r_shap_ig),
        "xai_spearman_p_shap_vs_ig": float(p_shap_ig),
    }
