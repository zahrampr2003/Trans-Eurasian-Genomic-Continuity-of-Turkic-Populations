"""Stage 6: Nested Discovery OOF cross-validation, locked Holdout evaluation, and model export."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy import special
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import HAS_TORCH, PipelineConfig
from .io_plink import QuadLayerGenomicData
from .models_binn import (
    DeepArchaeogeneticBINNClassifier,
    apply_platt_calibrator,
    build_base_model_instance,
    compute_comprehensive_classification_metrics,
    compute_optimal_youden_threshold,
    fit_platt_calibrator,
)
from .stage2_orthogonalize import (
    ZeroLeakageFoldState,
    apply_partitioned_gram_orthogonalizer,
    build_nuisance_covariate_matrix,
)
from .stage5_stability import (
    assemble_multimodal_neutral_feature_matrix,
    build_fold_multimodal_features,
    rank_features_elasticnet_stability,
)
from .stats_utils import (
    compute_cnri_and_idi,
    exact_delong_roc_test,
    fit_column_medians,
    impute_with_medians,
    sha256_of_array,
)

logger = logging.getLogger("TurkicArchaeogenetics")

BASE_PARADIGMS = [
    "HLA_Only_Confounded_Baseline",
    "Occam_ElasticNet",
    "XGBoost_CUDA",
    "LightGBM_LeafWise",
    "Deep_Archaeogenetic_BINN",
]

STACK_MEMBERS = [
    "Occam_ElasticNet",
    "XGBoost_CUDA",
    "LightGBM_LeafWise",
    "Deep_Archaeogenetic_BINN",
]

STACK_NAME = "MultiOmic_SuperLearner_Stack"


def _build_signature_matrix_with_omega(
    omega_state: ZeroLeakageFoldState,
    X_act: np.ndarray,
    df_sub: pd.DataFrame,
    n_neutral: int,
    neutral_names: List[str],
    ancient_centroid_names: List[str],
    selected_indices: List[int],
) -> np.ndarray:
    X_neu_perp = apply_partitioned_gram_orthogonalizer(omega_state, X_act, df_sub)[:, :n_neutral]
    X_cand, _ = assemble_multimodal_neutral_feature_matrix(
        X_neu_perp, df_sub, neutral_names, ancient_centroid_names
    )
    return X_cand[:, selected_indices]


def run_stage6_multi_architecture_benchmark(
    data: QuadLayerGenomicData,
    master_omega_state: ZeroLeakageFoldState,
    selected_indices: List[int],
    selected_names: List[str],
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    """Run nested 5x5 Discovery OOF CV and locked evaluation on Holdout Val 1 and Val 2."""
    logger.info("Stage 6: Nested multi-architecture ML and BINN benchmark")

    s6_cfg = cfg.stage6
    s5_cfg = cfg.stage5
    seed = cfg.global_seed
    n_outer = int(s6_cfg["outer_cv_splits"])
    n_inner = int(s6_cfg["inner_cv_splits"])
    n_boot_ci = int(s6_cfg["n_bootstrap_ci"])
    meta_c = float(s6_cfg["meta_c"])
    platt_c = float(s6_cfg["platt_c"])
    platt_scale = float(s6_cfg["platt_logit_scale"])
    k_star = len(selected_indices)

    active_mask = data.neutral_feature_mask | data.housekeeping_feature_mask
    n_neutral = int(np.sum(data.neutral_feature_mask))
    neutral_names = [fn for fn, m in zip(data.all_feature_names, data.neutral_feature_mask) if m]

    X2_act = data.layer2_X_raw[:, active_mask]
    X3_act = data.layer3_X_raw[:, active_mask]
    X4_act = data.layer4_X_raw[:, active_mask]

    X2_hla = data.layer2_X_raw[:, data.hla_mhc_feature_mask]
    X3_hla = data.layer3_X_raw[:, data.hla_mhc_feature_mask]
    X4_hla = data.layer4_X_raw[:, data.hla_mhc_feature_mask]

    df2, df3, df4 = data.layer2_df, data.layer3_df, data.layer4_df
    y2 = df2["Primary_Ethno_Label"].to_numpy(dtype=int)
    y3 = df3["Primary_Ethno_Label"].to_numpy(dtype=int)
    y4 = df4["Primary_Ethno_Label"].to_numpy(dtype=int)

    skf_outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)

    oof_raw_store: Dict[str, np.ndarray] = {m: np.zeros(len(y2), dtype=float) for m in BASE_PARADIGMS}
    oof_cal_store: Dict[str, np.ndarray] = {m: np.zeros(len(y2), dtype=float) for m in BASE_PARADIGMS + [STACK_NAME]}
    oof_stack_raw = np.zeros(len(y2), dtype=float)
    nested_fold_audit: List[Dict[str, Any]] = []

    # Fully nested 5-fold Discovery OOF cross-validation:
    # NNLS poles, IBS 90th-percentile thresholds, FWL orthogonalizer, ElasticNet stability
    # feature selection, scalers, base models, Platt calibrators, and meta-learner are ALL
    # fitted strictly within tr_idx for each outer fold.
    for fold_k, (tr_idx, va_idx) in enumerate(skf_outer.split(X2_act, y2)):
        assert set(tr_idx.tolist()).isdisjoint(set(va_idx.tolist())), (
            f"Outer fold {fold_k + 1} train/val index overlap detected"
        )
        tr_hash = sha256_of_array(tr_idx)
        va_hash = sha256_of_array(va_idx)

        df_tr, df_va = df2.iloc[tr_idx], df2.iloc[va_idx]
        y_tr = y2[tr_idx]

        X_tr_cand, X_va_cand = build_fold_multimodal_features(
            data,
            cfg,
            X2_act[tr_idx],
            df_tr,
            y_tr,
            X2_act[va_idx],
            df_va,
            fold_id=fold_k + 1,
            train_indices=tr_idx,
            val_indices=va_idx,
        )

        # Nested feature selection strictly inside tr_idx (250 randomized ElasticNet subsamples)
        fold_rank, _, _ = rank_features_elasticnet_stability(
            X_tr_cand,
            y_tr,
            n_bootstraps=250,
            sub_frac=float(s5_cfg["subsample_fraction"]),
            w_low=float(s5_cfg["weakness_low"]),
            w_high=float(s5_cfg["weakness_high"]),
            alpha_en=float(s5_cfg["elasticnet_alpha"]),
            l1_en=float(s5_cfg["elasticnet_l1_ratio"]),
            seed=seed + 600 + fold_k,
        )
        fold_sel_idx = fold_rank[:k_star].tolist()
        X_tr_sig = X_tr_cand[:, fold_sel_idx]
        X_va_sig = X_va_cand[:, fold_sel_idx]

        hla_med_outer = fit_column_medians(X2_hla[tr_idx], fallback=0.5)
        X_tr_hla = impute_with_medians(X2_hla[tr_idx], hla_med_outer)
        X_va_hla = impute_with_medians(X2_hla[va_idx], hla_med_outer)

        # Inner 5-fold CV inside tr_idx for Platt calibration and stacking meta-features
        skf_inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed + 100 * (fold_k + 1))
        inner_oof_raw: Dict[str, np.ndarray] = {m: np.zeros(len(tr_idx), dtype=float) for m in BASE_PARADIGMS}

        for in_k, (in_tr_loc, in_va_loc) in enumerate(skf_inner.split(X_tr_sig, y_tr)):
            in_tr_global = tr_idx[in_tr_loc]
            in_va_global = tr_idx[in_va_loc]
            assert set(in_tr_global.tolist()).isdisjoint(set(in_va_global.tolist()))
            assert set(in_tr_global.tolist()).isdisjoint(set(va_idx.tolist()))

            df_in_tr, df_in_va = df2.iloc[in_tr_global], df2.iloc[in_va_global]
            X_in_tr_cand, X_in_va_cand = build_fold_multimodal_features(
                data,
                cfg,
                X2_act[in_tr_global],
                df_in_tr,
                y2[in_tr_global],
                X2_act[in_va_global],
                df_in_va,
                fold_id=(fold_k + 1) * 10 + (in_k + 1),
                train_indices=in_tr_global,
                val_indices=in_va_global,
            )
            X_in_tr_sig = X_in_tr_cand[:, fold_sel_idx]
            X_in_va_sig = X_in_va_cand[:, fold_sel_idx]

            sc_in_sig = StandardScaler().fit(X_in_tr_sig)
            X_in_tr_sig_s = sc_in_sig.transform(X_in_tr_sig)
            X_in_va_sig_s = sc_in_sig.transform(X_in_va_sig)

            hla_med_in = fit_column_medians(X2_hla[in_tr_global], fallback=0.5)
            sc_in_hla = StandardScaler().fit(impute_with_medians(X2_hla[in_tr_global], hla_med_in))
            X_in_tr_hla_s = sc_in_hla.transform(impute_with_medians(X2_hla[in_tr_global], hla_med_in))
            X_in_va_hla_s = sc_in_hla.transform(impute_with_medians(X2_hla[in_va_global], hla_med_in))

            for m_name in BASE_PARADIGMS:
                is_hla = m_name == "HLA_Only_Confounded_Baseline"
                clf_in = build_base_model_instance(m_name, cfg, seed=seed + 100 * fold_k + in_k)
                clf_in.fit(X_in_tr_hla_s if is_hla else X_in_tr_sig_s, y2[in_tr_global])
                inner_oof_raw[m_name][in_va_loc] = clf_in.predict_proba(
                    X_in_va_hla_s if is_hla else X_in_va_sig_s
                )[:, 1]

        # Fit per-fold Platt calibrators on inner-OOF predictions within tr_idx
        inner_oof_cal: Dict[str, np.ndarray] = {}
        sc_outer_sig = StandardScaler().fit(X_tr_sig)
        X_tr_sig_s = sc_outer_sig.transform(X_tr_sig)
        X_va_sig_s = sc_outer_sig.transform(X_va_sig)

        sc_outer_hla = StandardScaler().fit(X_tr_hla)
        X_tr_hla_s = sc_outer_hla.transform(X_tr_hla)
        X_va_hla_s = sc_outer_hla.transform(X_va_hla)

        for m_name in BASE_PARADIGMS:
            platt_k = fit_platt_calibrator(
                inner_oof_raw[m_name], y_tr, C=platt_c, logit_scale=platt_scale, seed=seed + fold_k
            )
            inner_oof_cal[m_name] = apply_platt_calibrator(platt_k, inner_oof_raw[m_name], logit_scale=platt_scale)

            is_hla = m_name == "HLA_Only_Confounded_Baseline"
            clf_k = build_base_model_instance(m_name, cfg, seed=seed + fold_k)
            clf_k.fit(X_tr_hla_s if is_hla else X_tr_sig_s, y_tr)
            raw_va_k = clf_k.predict_proba(X_va_hla_s if is_hla else X_va_sig_s)[:, 1]
            oof_raw_store[m_name][va_idx] = raw_va_k
            oof_cal_store[m_name][va_idx] = apply_platt_calibrator(platt_k, raw_va_k, logit_scale=platt_scale)

        # Fit nested SuperLearner meta-learner and calibrator within tr_idx
        S_tr_meta = np.column_stack(
            [special.logit(np.clip(inner_oof_cal[m], 1e-5, 1.0 - 1e-5)) for m in STACK_MEMBERS]
        )
        S_va_meta = np.column_stack(
            [special.logit(np.clip(oof_cal_store[m][va_idx], 1e-5, 1.0 - 1e-5)) for m in STACK_MEMBERS]
        )

        inner_stack_raw = np.zeros(len(tr_idx), dtype=float)
        for in_tr_loc, in_va_loc in skf_inner.split(S_tr_meta, y_tr):
            meta_in = LogisticRegression(C=meta_c, max_iter=500, random_state=seed + fold_k)
            meta_in.fit(S_tr_meta[in_tr_loc], y_tr[in_tr_loc])
            inner_stack_raw[in_va_loc] = meta_in.predict_proba(S_tr_meta[in_va_loc])[:, 1]

        platt_stack_k = fit_platt_calibrator(
            inner_stack_raw, y_tr, C=platt_c, logit_scale=platt_scale, seed=seed + fold_k
        )
        meta_k = LogisticRegression(C=meta_c, max_iter=500, random_state=seed + fold_k)
        meta_k.fit(S_tr_meta, y_tr)
        raw_va_stack = meta_k.predict_proba(S_va_meta)[:, 1]
        oof_stack_raw[va_idx] = raw_va_stack
        oof_cal_store[STACK_NAME][va_idx] = apply_platt_calibrator(
            platt_stack_k, raw_va_stack, logit_scale=platt_scale
        )

        overlap_locked = len(set(fold_sel_idx).intersection(set(selected_indices)))
        nested_fold_audit.append(
            {
                "outer_fold": fold_k + 1,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "train_sha256": tr_hash[:16],
                "val_sha256": va_hash[:16],
                "fold_selected_overlap_with_locked_k": f"{overlap_locked}/{k_star}",
                "stack_fold_auroc": float(roc_auc_score(y2[va_idx], oof_cal_store[STACK_NAME][va_idx])),
            }
        )

    # Full-Discovery refit for prospective Holdout Val1/Val2 evaluation
    X2_sig_locked = _build_signature_matrix_with_omega(
        master_omega_state, X2_act, df2, n_neutral, neutral_names,
        data.ancient_centroid_names, selected_indices,
    )
    X3_sig_locked = _build_signature_matrix_with_omega(
        master_omega_state, X3_act, df3, n_neutral, neutral_names,
        data.ancient_centroid_names, selected_indices,
    )
    X4_sig_locked = _build_signature_matrix_with_omega(
        master_omega_state, X4_act, df4, n_neutral, neutral_names,
        data.ancient_centroid_names, selected_indices,
    )

    hla_med_full = fit_column_medians(X2_hla, fallback=0.5)
    X2_hla_full = impute_with_medians(X2_hla, hla_med_full)
    X3_hla_full = impute_with_medians(X3_hla, hla_med_full)
    X4_hla_full = impute_with_medians(X4_hla, hla_med_full)

    ext1_cal_store: Dict[str, np.ndarray] = {}
    ext2_cal_store: Dict[str, np.ndarray] = {}
    frozen_tau_store: Dict[str, float] = {}
    fitted_full_models: Dict[str, Any] = {}
    fitted_scalers: Dict[str, StandardScaler] = {}
    fitted_platt_calibrators: Dict[str, LogisticRegression] = {}

    for m_name in BASE_PARADIGMS:
        is_hla = m_name == "HLA_Only_Confounded_Baseline"
        X_tr_src = X2_hla_full if is_hla else X2_sig_locked
        X_e1_src = X3_hla_full if is_hla else X3_sig_locked
        X_e2_src = X4_hla_full if is_hla else X4_sig_locked

        # Fit final Platt calibrator on outer-OOF predictions and lock Youden threshold
        platt_full = fit_platt_calibrator(
            oof_raw_store[m_name], y2, C=platt_c, logit_scale=platt_scale, seed=seed
        )
        tau_star = compute_optimal_youden_threshold(y2, oof_cal_store[m_name])

        sc_full = StandardScaler()
        X_tr_full_s = sc_full.fit_transform(X_tr_src)
        clf_full = build_base_model_instance(m_name, cfg, seed=seed)
        clf_full.fit(X_tr_full_s, y2)

        raw_e1 = clf_full.predict_proba(sc_full.transform(X_e1_src))[:, 1]
        raw_e2 = clf_full.predict_proba(sc_full.transform(X_e2_src))[:, 1]

        ext1_cal_store[m_name] = apply_platt_calibrator(platt_full, raw_e1, logit_scale=platt_scale)
        ext2_cal_store[m_name] = apply_platt_calibrator(platt_full, raw_e2, logit_scale=platt_scale)
        frozen_tau_store[m_name] = tau_star
        fitted_full_models[m_name] = clf_full
        fitted_scalers[m_name] = sc_full
        fitted_platt_calibrators[m_name] = platt_full

    # Fit locked SuperLearner stack on nested OOF calibrated logits
    S_oof_meta_locked = np.column_stack(
        [special.logit(np.clip(oof_cal_store[m], 1e-5, 1.0 - 1e-5)) for m in STACK_MEMBERS]
    )
    S_e1_meta = np.column_stack(
        [special.logit(np.clip(ext1_cal_store[m], 1e-5, 1.0 - 1e-5)) for m in STACK_MEMBERS]
    )
    S_e2_meta = np.column_stack(
        [special.logit(np.clip(ext2_cal_store[m], 1e-5, 1.0 - 1e-5)) for m in STACK_MEMBERS]
    )

    meta_full = LogisticRegression(C=meta_c, max_iter=500, random_state=seed)
    meta_full.fit(S_oof_meta_locked, y2)
    platt_stack_full = fit_platt_calibrator(
        oof_stack_raw, y2, C=platt_c, logit_scale=platt_scale, seed=seed
    )

    ext1_cal_store[STACK_NAME] = apply_platt_calibrator(
        platt_stack_full, meta_full.predict_proba(S_e1_meta)[:, 1], logit_scale=platt_scale
    )
    ext2_cal_store[STACK_NAME] = apply_platt_calibrator(
        platt_stack_full, meta_full.predict_proba(S_e2_meta)[:, 1], logit_scale=platt_scale
    )
    frozen_tau_store[STACK_NAME] = compute_optimal_youden_threshold(y2, oof_cal_store[STACK_NAME])
    fitted_platt_calibrators[STACK_NAME] = platt_stack_full

    # Export trained models, scalers, calibrators, and selected signature
    models_dir = cfg.paths.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    for m_name, clf_obj in fitted_full_models.items():
        if m_name == "Deep_Archaeogenetic_BINN" and HAS_TORCH and isinstance(clf_obj, DeepArchaeogeneticBINNClassifier):
            clf_obj.save_checkpoint(models_dir / f"model_{m_name}.pt")
        else:
            joblib.dump(clf_obj, models_dir / f"model_{m_name}.joblib")

    joblib.dump(meta_full, models_dir / "meta_learner_superlearner.joblib")
    joblib.dump(
        {
            "fitted_scalers": fitted_scalers,
            "hla_medians_discovery": hla_med_full,
        },
        models_dir / "scalers.joblib",
    )
    joblib.dump(fitted_platt_calibrators, models_dir / "platt_calibrators.joblib")
    with open(models_dir / "selected_signature.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "k_star": len(selected_indices),
                "selected_feature_indices": [int(i) for i in selected_indices],
                "selected_feature_names": list(selected_names),
                "frozen_thresholds": frozen_tau_store,
                "nested_outer_fold_audit": nested_fold_audit,
            },
            f,
            indent=2,
        )
    logger.info(f"Stage 6: Saved 6 models, scalers, and calibrators to {models_dir}")

    # Benchmark metrics across Discovery OOF, Holdout Val1, and Holdout Val2
    all_models = BASE_PARADIGMS + [STACK_NAME]
    benchmark_rows: List[Dict[str, Any]] = []

    for m_name in all_models:
        tau_m = frozen_tau_store[m_name]
        for cohort_label, y_vec, p_vec, ref_p_vec in [
            ("Layer2_Discovery_OOF", y2, oof_cal_store[m_name], oof_cal_store["HLA_Only_Confounded_Baseline"]),
            ("Layer3_Holdout_Val1", y3, ext1_cal_store[m_name], ext1_cal_store["HLA_Only_Confounded_Baseline"]),
            ("Layer4_Holdout_Val2", y4, ext2_cal_store[m_name], ext2_cal_store["HLA_Only_Confounded_Baseline"]),
        ]:
            m_metrics = compute_comprehensive_classification_metrics(
                y_vec, p_vec, tau_m, n_boot=n_boot_ci, seed=seed
            )
            z_delong, p_delong, _, _ = exact_delong_roc_test(y_vec, p_vec, ref_p_vec)
            reclass = compute_cnri_and_idi(y_vec, p_vec, ref_p_vec)

            row_out = {"Model": m_name, "Cohort": cohort_label}
            row_out.update(m_metrics)
            row_out["DeLong_Z_vs_HLA"] = z_delong
            row_out["DeLong_p_vs_HLA"] = p_delong
            row_out["cNRI_vs_HLA"] = reclass["cNRI"]
            row_out["IDI_vs_HLA"] = reclass["IDI"]
            row_out["IDI_p_vs_HLA"] = reclass["IDI_p"]
            benchmark_rows.append(row_out)

    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(cfg.paths.results_tables_dir / "stage6_multi_architecture_benchmark.tsv", sep="\t", index=False)

    for m_name in all_models:
        data.layer2_df[f"Prob_{m_name}"] = oof_cal_store[m_name]
        data.layer3_df[f"Prob_{m_name}"] = ext1_cal_store[m_name]
        data.layer4_df[f"Prob_{m_name}"] = ext2_cal_store[m_name]

    # Sensitivity check: Holdout AUROC after excluding cryptically related individuals
    rel2_set = set(data.cryptic_relatedness_summary.get("related_ge_2nd_core_indices", []))
    rel3_set = set(data.cryptic_relatedness_summary.get("related_ge_3rd_core_indices", []))
    unrelated_sens_rows: List[Dict[str, Any]] = []
    for cohort_lbl, df_c, y_c, p_c in [
        ("Layer3_Holdout_Val1", df3, y3, ext1_cal_store[STACK_NAME]),
        ("Layer4_Holdout_Val2", df4, y4, ext2_cal_store[STACK_NAME]),
        (
            "Pooled_Sequestered_Holdout",
            pd.concat([df3, df4], ignore_index=True),
            np.concatenate([y3, y4]),
            np.concatenate([ext1_cal_store[STACK_NAME], ext2_cal_store[STACK_NAME]]),
        ),
    ]:
        core_ids = df_c["Core_Row_Index"].to_numpy(dtype=int)
        for filt_name, excl_set in [
            ("Full_Holdout", set()),
            ("Exclude_ge_2nd_Degree_KING_0.0884", rel2_set),
            ("Exclude_ge_3rd_Degree_KING_0.0442", rel3_set),
        ]:
            keep = np.array([int(cid) not in excl_set for cid in core_ids], dtype=bool)
            if int(np.sum(keep)) >= 10 and len(np.unique(y_c[keep])) == 2:
                auc_sub = float(roc_auc_score(y_c[keep], p_c[keep]))
            else:
                auc_sub = float("nan")
            unrelated_sens_rows.append(
                {
                    "Holdout_Cohort": cohort_lbl,
                    "Filter_Regime": filt_name,
                    "N_Retained": int(np.sum(keep)),
                    "N_Excluded": int(np.sum(~keep)),
                    "SuperLearner_AUROC": auc_sub,
                }
            )
    pd.DataFrame(unrelated_sens_rows).to_csv(
        cfg.paths.results_tables_dir / "supp_sensitivity_holdout_unrelated_auroc.tsv", sep="\t", index=False
    )

    # Generalization audit: Unseen-population (LOPO & 5-fold GroupKFold), Cross-Panel, & Geography-Only
    df_all_core = pd.concat([df2, df3, df4], ignore_index=True).sort_values("Core_Row_Index").reset_index(drop=True)
    X_all_raw_cat = np.vstack([data.layer2_X_raw, data.layer3_X_raw, data.layer4_X_raw])
    order_core = np.argsort(
        np.concatenate(
            [
                df2["Core_Row_Index"].to_numpy(dtype=int),
                df3["Core_Row_Index"].to_numpy(dtype=int),
                df4["Core_Row_Index"].to_numpy(dtype=int),
            ]
        )
    )
    X_all_act = X_all_raw_cat[order_core][:, active_mask]
    y_all = df_all_core["Primary_Ethno_Label"].to_numpy(dtype=int)

    def _fit_predict_split_models(tr_rows: np.ndarray, te_rows: np.ndarray, split_seed: int) -> Dict[str, np.ndarray]:
        X_tr_c, X_te_c = build_fold_multimodal_features(
            data,
            cfg,
            X_all_act[tr_rows],
            df_all_core.iloc[tr_rows],
            y_all[tr_rows],
            X_all_act[te_rows],
            df_all_core.iloc[te_rows],
            fold_id=-2,
            train_indices=tr_rows,
            val_indices=te_rows,
        )
        # Re-select top k_star features strictly inside tr_rows so te_rows never touch feature selection
        split_rank, _, _ = rank_features_elasticnet_stability(
            X_tr_c,
            y_all[tr_rows],
            n_bootstraps=120,
            sub_frac=float(s5_cfg["subsample_fraction"]),
            w_low=float(s5_cfg["weakness_low"]),
            w_high=float(s5_cfg["weakness_high"]),
            alpha_en=float(s5_cfg["elasticnet_alpha"]),
            l1_en=float(s5_cfg["elasticnet_l1_ratio"]),
            seed=split_seed,
        )
        split_sel = split_rank[:k_star].tolist()
        X_tr_s_raw = X_tr_c[:, split_sel]
        X_te_s_raw = X_te_c[:, split_sel]
        sc_g = StandardScaler().fit(X_tr_s_raw)
        X_tr_s_std = sc_g.transform(X_tr_s_raw)
        X_te_s_std = sc_g.transform(X_te_s_raw)
        preds: Dict[str, np.ndarray] = {}
        for m_nm in ("Occam_ElasticNet", "XGBoost_CUDA", "LightGBM_LeafWise"):
            clf_g = build_base_model_instance(m_nm, cfg, seed=seed)
            clf_g.fit(X_tr_s_std, y_all[tr_rows])
            preds[m_nm] = clf_g.predict_proba(X_te_s_std)[:, 1]
        return preds

    gen_audit_rows: List[Dict[str, Any]] = []

    # 1. Geography + Panel-Batch ONLY baseline on Holdout Split 1 and Split 2
    C2_geo = build_nuisance_covariate_matrix(df2)
    C3_geo = build_nuisance_covariate_matrix(df3)
    C4_geo = build_nuisance_covariate_matrix(df4)
    sc_geo = StandardScaler().fit(C2_geo)
    lr_geo = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(sc_geo.transform(C2_geo), y2)
    for split_lbl, y_s, C_s in [
        ("Holdout_Split1_Val1", y3, C3_geo),
        ("Holdout_Split2_Val2", y4, C4_geo),
        ("Pooled_Holdout_Val1_Val2", np.concatenate([y3, y4]), np.vstack([C3_geo, C4_geo])),
    ]:
        p_geo = lr_geo.predict_proba(sc_geo.transform(C_s))[:, 1]
        gen_audit_rows.append(
            {
                "Validation_Regime": "Geography_and_Batch_Only_Baseline",
                "Test_Subset": split_lbl,
                "N_Test": int(len(y_s)),
                "N_Turkic": int(np.sum(y_s == 1)),
                "ElasticNet_AUROC": float(roc_auc_score(y_s, p_geo)),
                "XGBoost_AUROC": float("nan"),
                "LightGBM_AUROC": float("nan"),
            }
        )

    # 2. 5-Fold GroupKFold by Population (zero population overlap between train & test)
    gkf = GroupKFold(n_splits=5)
    pop_groups = df_all_core["Nominal_Pop"].to_numpy()
    oof_gkf = {m: np.zeros(len(y_all), dtype=float) for m in ("Occam_ElasticNet", "XGBoost_CUDA", "LightGBM_LeafWise")}
    for gk_i, (tr_r, te_r) in enumerate(gkf.split(X_all_act, y_all, groups=pop_groups)):
        p_map = _fit_predict_split_models(tr_r, te_r, split_seed=seed + 1100 + gk_i)
        for m_nm, pv in p_map.items():
            oof_gkf[m_nm][te_r] = pv
    gen_audit_rows.append(
        {
            "Validation_Regime": "5Fold_GroupKFold_Unseen_Populations",
            "Test_Subset": "All_43_Populations_OOF",
            "N_Test": int(len(y_all)),
            "N_Turkic": int(np.sum(y_all == 1)),
            "ElasticNet_AUROC": float(roc_auc_score(y_all, oof_gkf["Occam_ElasticNet"])),
            "XGBoost_AUROC": float(roc_auc_score(y_all, oof_gkf["XGBoost_CUDA"])),
            "LightGBM_AUROC": float(roc_auc_score(y_all, oof_gkf["LightGBM_LeafWise"])),
        }
    )

    # 3. 43-Fold Leave-One-Population-Out (LOPO)
    oof_lopo = {m: np.zeros(len(y_all), dtype=float) for m in ("Occam_ElasticNet", "XGBoost_CUDA", "LightGBM_LeafWise")}
    for lp_i, pop_name in enumerate(df_all_core["Nominal_Pop"].unique()):
        te_r = np.where(pop_groups == pop_name)[0]
        tr_r = np.where(pop_groups != pop_name)[0]
        p_map = _fit_predict_split_models(tr_r, te_r, split_seed=seed + 1200 + lp_i)
        for m_nm, pv in p_map.items():
            oof_lopo[m_nm][te_r] = pv
    gen_audit_rows.append(
        {
            "Validation_Regime": "43Fold_LeaveOnePopulationOut_LOPO",
            "Test_Subset": "All_43_Populations_OOF",
            "N_Test": int(len(y_all)),
            "N_Turkic": int(np.sum(y_all == 1)),
            "ElasticNet_AUROC": float(roc_auc_score(y_all, oof_lopo["Occam_ElasticNet"])),
            "XGBoost_AUROC": float(roc_auc_score(y_all, oof_lopo["XGBoost_CUDA"])),
            "LightGBM_AUROC": float(roc_auc_score(y_all, oof_lopo["LightGBM_LeafWise"])),
        }
    )

    # 4. 4-Fold Leave-One-Panel-Out (Cross-Panel Transfer)
    panel_labels = {0: "Panel0_Turkic", 1: "Panel1_Caucasus", 2: "Panel2_Afghan", 3: "Panel3_Khazar3"}
    panel_vec = df_all_core["Panel_Source"].to_numpy(dtype=int)
    for pid in range(4):
        te_r = np.where(panel_vec == pid)[0]
        tr_r = np.where(panel_vec != pid)[0]
        p_map = _fit_predict_split_models(tr_r, te_r, split_seed=seed + 1300 + pid)
        gen_audit_rows.append(
            {
                "Validation_Regime": "LeaveOnePanelOut_CrossPanel",
                "Test_Subset": panel_labels[pid],
                "N_Test": int(len(te_r)),
                "N_Turkic": int(np.sum(y_all[te_r] == 1)),
                "ElasticNet_AUROC": float(roc_auc_score(y_all[te_r], p_map["Occam_ElasticNet"])),
                "XGBoost_AUROC": float(roc_auc_score(y_all[te_r], p_map["XGBoost_CUDA"])),
                "LightGBM_AUROC": float(roc_auc_score(y_all[te_r], p_map["LightGBM_LeafWise"])),
            }
        )

    pd.DataFrame(gen_audit_rows).to_csv(
        cfg.paths.results_tables_dir / "supp_sensitivity_lopo_and_cross_panel.tsv", sep="\t", index=False
    )

    stack_l2_auc = float(roc_auc_score(y2, oof_cal_store[STACK_NAME]))
    stack_l3_auc = float(roc_auc_score(y3, ext1_cal_store[STACK_NAME]))
    stack_l4_auc = float(roc_auc_score(y4, ext2_cal_store[STACK_NAME]))

    logger.info(
        f"Stage 6: {STACK_NAME} AUROC: "
        f"Fully-Nested Discovery OOF={stack_l2_auc:.4f} | Split1={stack_l3_auc:.4f} | Split2={stack_l4_auc:.4f} | "
        f"LOPO (EN/XGB)={roc_auc_score(y_all, oof_lopo['Occam_ElasticNet']):.4f}/{roc_auc_score(y_all, oof_lopo['XGBoost_CUDA']):.4f}"
    )

    return {
        "benchmark_table": benchmark_rows,
        "nested_outer_fold_audit": nested_fold_audit,
        "unrelated_holdout_sensitivity": unrelated_sens_rows,
        "lopo_cross_panel_audit": gen_audit_rows,
        "oof_calibrated_probs": oof_cal_store,
        "ext1_calibrated_probs": ext1_cal_store,
        "ext2_calibrated_probs": ext2_cal_store,
        "frozen_thresholds": frozen_tau_store,
        "fitted_full_models": fitted_full_models,
        "fitted_scalers": fitted_scalers,
        "fitted_platt_calibrators": fitted_platt_calibrators,
        "meta_learner": meta_full,
        "X2_sig_locked": X2_sig_locked,
        "X3_sig_locked": X3_sig_locked,
        "X4_sig_locked": X4_sig_locked,
    }
