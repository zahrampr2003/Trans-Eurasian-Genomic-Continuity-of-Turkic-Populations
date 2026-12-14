"""Stage 3: 5-pole simplex NNLS deconvolution, 18k-SNP 5-Mb block-jackknife f4, and Hudson Fst."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData
from .stats_utils import (
    benjamini_hochberg_fdr,
    compute_cliffs_delta,
    compute_jzs_bf10,
    exact_t_pvalue_and_log10p,
    fit_column_medians,
    impute_with_medians,
)

logger = logging.getLogger("TurkicArchaeogenetics")


def solve_simplex_projected_nnls(
    X_neutral_raw: np.ndarray,
    S_matrix: np.ndarray,
    feature_medians: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve exact convex simplex-constrained least squares: min ||S w - x||_2^2 s.t. w >= 0, sum(w) = 1.

    Uses vectorized KKT active-set enumeration across all 2^K - 1 nonempty support sets
    for exact global optimality when K <= 10 (with SLSQP fallback for larger K).
    """
    if feature_medians is not None:
        X_use = impute_with_medians(X_neutral_raw, feature_medians).astype(np.float64)
    else:
        meds = fit_column_medians(X_neutral_raw, fallback=0.5)
        X_use = impute_with_medians(X_neutral_raw, meds).astype(np.float64)

    S = np.asarray(S_matrix, dtype=np.float64)
    n_samples = X_use.shape[0]
    k_anc = S.shape[1]

    if k_anc > 10:
        W_hat = np.zeros((n_samples, k_anc), dtype=float)
        cons = {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}
        bnds = [(0.0, 1.0)] * k_anc
        w0 = np.full(k_anc, 1.0 / k_anc, dtype=float)
        for i in range(n_samples):
            res = optimize.minimize(
                lambda w: float(np.sum((S @ w - X_use[i]) ** 2)),
                w0,
                method="SLSQP",
                bounds=bnds,
                constraints=cons,
            )
            w_sol = np.clip(res.x, 0.0, 1.0)
            W_hat[i] = w_sol / max(float(np.sum(w_sol)), 1e-12)
        return W_hat

    G = S.T @ S + 1e-12 * np.eye(k_anc, dtype=np.float64)
    B = X_use @ S  # (N, K)

    best_obj = np.full(n_samples, np.inf, dtype=np.float64)
    best_W = np.zeros((n_samples, k_anc), dtype=np.float64)

    for mask_int in range(1, 1 << k_anc):
        idx = [j for j in range(k_anc) if (mask_int >> j) & 1]
        m = len(idx)
        G_sub = G[np.ix_(idx, idx)]
        kkt = np.zeros((m + 1, m + 1), dtype=np.float64)
        kkt[:m, :m] = G_sub
        kkt[:m, m] = 1.0
        kkt[m, :m] = 1.0
        rhs = np.vstack([B[:, idx].T, np.ones((1, n_samples), dtype=np.float64)])
        try:
            sol = linalg.solve(kkt, rhs)
        except linalg.LinAlgError:
            continue
        w_sub = sol[:m, :].T
        feas = np.all(w_sub >= -1e-12, axis=1)
        if not np.any(feas):
            continue
        w_feas = np.clip(w_sub[feas], 0.0, 1.0)
        w_feas /= np.maximum(np.sum(w_feas, axis=1, keepdims=True), 1e-12)
        obj = 0.5 * np.einsum("ni,ij,nj->n", w_feas, G_sub, w_feas) - np.sum(
            w_feas * B[feas][:, idx], axis=1
        )
        feas_rows = np.where(feas)[0]
        better = obj < best_obj[feas_rows]
        if np.any(better):
            upd = feas_rows[better]
            best_obj[upd] = obj[better]
            best_W[upd] = 0.0
            best_W[np.ix_(upd, idx)] = w_feas[better]

    return best_W


def compute_real_f4_and_genetic_distance(
    G_clean_all: np.ndarray,
    chr_all: np.ndarray,
    bp_all: np.ndarray,
    p_steppe_ref: np.ndarray,
    p_outgroup_ref: np.ndarray,
    df_all_core: pd.DataFrame,
    turkic_pop: str,
    neighbor_pop: str,
    snp_subset_mask: Optional[np.ndarray] = None,
    block_size_bp: int = 5_000_000,
) -> Dict[str, Any]:
    """Compute Patterson's f4(Outgroup, Steppe_Ref; Neighbor, Turkic) with 5-Mb block jackknife."""
    mask_t = (df_all_core["Nominal_Pop"] == turkic_pop).to_numpy()
    mask_n = (df_all_core["Nominal_Pop"] == neighbor_pop).to_numpy()

    if snp_subset_mask is not None:
        G_t = G_clean_all[mask_t][:, snp_subset_mask]
        G_n = G_clean_all[mask_n][:, snp_subset_mask]
        chr_use = chr_all[snp_subset_mask]
        bp_use = bp_all[snp_subset_mask]
        p_steppe = p_steppe_ref[snp_subset_mask]
        p_out = p_outgroup_ref[snp_subset_mask]
    else:
        G_t = G_clean_all[mask_t]
        G_n = G_clean_all[mask_n]
        chr_use = chr_all
        bp_use = bp_all
        p_steppe = p_steppe_ref
        p_out = p_outgroup_ref

    with np.errstate(all="ignore"):
        p_t = np.nanmean(G_t, axis=0)
        p_n = np.nanmean(G_n, axis=0)

    n_t_obs = np.sum(~np.isnan(G_t), axis=0)
    n_n_obs = np.sum(~np.isnan(G_n), axis=0)
    valid_sites = (
        (~np.isnan(p_t))
        & (~np.isnan(p_n))
        & (~np.isnan(p_steppe))
        & (~np.isnan(p_out))
        & (n_t_obs >= 2)
        & (n_n_obs >= 2)
    )

    p_t_v = p_t[valid_sites]
    p_n_v = p_n[valid_sites]
    p_s_v = p_steppe[valid_sites]
    p_o_v = p_out[valid_sites]
    chr_v = chr_use[valid_sites]
    bp_v = bp_use[valid_sites]
    n_t_v = n_t_obs[valid_sites]
    n_n_v = n_n_obs[valid_sites]

    site_f4 = (p_s_v - p_o_v) * (p_t_v - p_n_v)
    f4_mean = float(np.mean(site_f4))

    phys_block_ids = chr_v * 1000 + (bp_v // block_size_bp)
    unique_blocks = np.unique(phys_block_ids)
    n_blocks = len(unique_blocks)

    # Busing et al. (1999) SNP-count-weighted 5-Mb block jackknife
    block_sums = np.array([np.sum(site_f4[phys_block_ids == b]) for b in unique_blocks], dtype=float)
    block_counts = np.array([np.sum(phys_block_ids == b) for b in unique_blocks], dtype=float)
    tot_sum = float(np.sum(block_sums))
    tot_n = float(len(site_f4))

    jack_estimates = (tot_sum - block_sums) / np.maximum(tot_n - block_counts, 1.0)
    h_j = tot_n / np.maximum(block_counts, 1.0)
    theta_j = float(n_blocks) * f4_mean - float(np.sum((1.0 - block_counts / tot_n) * jack_estimates))
    tau_j = h_j * f4_mean - (h_j - 1.0) * jack_estimates
    jack_var = (1.0 / float(max(n_blocks, 1))) * float(
        np.sum(((tau_j - theta_j) ** 2) / np.maximum(h_j - 1.0, 1e-9))
    )
    f4_se = math.sqrt(max(jack_var, 1e-12))
    z_score = f4_mean / f4_se
    p_val = float(2.0 * stats.norm.sf(abs(z_score)))

    # Unbiased Hudson Fst using exact per-SNP non-missing haploid counts
    num_fst = (
        (p_t_v - p_n_v) ** 2
        - (p_t_v * (1.0 - p_t_v)) / np.maximum(2 * n_t_v - 1, 1)
        - (p_n_v * (1.0 - p_n_v)) / np.maximum(2 * n_n_v - 1, 1)
    )
    den_fst = p_t_v * (1.0 - p_n_v) + p_n_v * (1.0 - p_t_v)
    hudson_fst = float(max(np.sum(num_fst) / max(float(np.sum(den_fst)), 1e-9), 0.0001))

    # NaN-safe individual Steppe-axis projection
    w_vec = p_s_v - p_o_v
    G_t_v = G_t[:, valid_sites]
    G_n_v = G_n[:, valid_sites]
    obs_t = (~np.isnan(G_t_v)).astype(float)
    obs_n = (~np.isnan(G_n_v)).astype(float)
    proj_t = (np.where(np.isnan(G_t_v), 0.0, G_t_v) @ w_vec) / np.maximum(np.sum(obs_t, axis=1), 1.0)
    proj_n = (np.where(np.isnan(G_n_v), 0.0, G_n_v) @ w_vec) / np.maximum(np.sum(obs_n, axis=1), 1.0)

    s_pool = math.sqrt(0.5 * (float(np.var(proj_t, ddof=1)) + float(np.var(proj_n, ddof=1))) + 1e-12)
    mahalanobis_d = abs(float(np.mean(proj_t) - np.mean(proj_n))) / s_pool

    t_res = stats.ttest_ind(proj_t, proj_n, equal_var=False)
    t_stat = float(t_res.statistic)
    v1 = float(np.var(proj_t, ddof=1) / max(len(proj_t), 1))
    v2 = float(np.var(proj_n, ddof=1) / max(len(proj_n), 1))
    denom_welch = (v1**2) / max(len(proj_t) - 1, 1) + (v2**2) / max(len(proj_n) - 1, 1)
    df_welch = ((v1 + v2) ** 2) / max(denom_welch, 1e-30)
    _, log10_p, p_str = exact_t_pvalue_and_log10p(t_stat, df_welch)
    u_stat, u_pval = stats.mannwhitneyu(proj_t, proj_n, alternative="two-sided")
    c_delta = compute_cliffs_delta(proj_t, proj_n)
    bf10, log10_bf10, bf10_str = compute_jzs_bf10(t_stat, len(proj_t), len(proj_n))

    return {
        "Turkic_Population": turkic_pop,
        "Sympatric_Neighbor": neighbor_pop,
        "N_Turkic": int(len(proj_t)),
        "N_Neighbor": int(len(proj_n)),
        "N_SNPs_Used": int(np.sum(valid_sites)),
        "N_Physical_5Mb_Blocks": int(n_blocks),
        "f4_est": f4_mean,
        "f4_se": f4_se,
        "f4_Z": z_score,
        "f4_p": p_val,
        "Hudson_Fst": hudson_fst,
        "Steppe_Mahalanobis_D": mahalanobis_d,
        "Welch_t": t_stat,
        "Welch_df": df_welch,
        "Welch_p_str": p_str,
        "Welch_log10_p": log10_p,
        "MannWhitney_U": float(u_stat),
        "MannWhitney_p": float(u_pval),
        "Cliffs_delta": c_delta,
        "JZS_BF10": bf10,
        "JZS_log10_BF10": log10_bf10,
        "JZS_BF10_str": bf10_str,
    }


def run_stage3_archaeogenetic_deconvolution(
    data: QuadLayerGenomicData, cfg: PipelineConfig
) -> Dict[str, Any]:
    """Run Stage 3 NNLS deconvolution, 18k-SNP f4 contrasts, and strand/transversion sensitivity."""
    logger.info("Stage 3: NNLS deconvolution, 18k-SNP 5-Mb block-jackknife f4, and strand sensitivity")

    tables_dir = cfg.paths.results_tables_dir
    block_bp = int(cfg.stage3["f4_block_size_bp"])

    S = data.ancient_signature_matrix
    svals = linalg.svdvals(S)
    kappa_2 = float(svals[0] / max(svals[-1], 1e-12))

    # Impute missing neutral windows from Discovery medians before NNLS projection
    disc_neutral_medians = fit_column_medians(
        data.layer2_X_raw[:, data.neutral_feature_mask], fallback=0.5
    )
    W2 = solve_simplex_projected_nnls(
        data.layer2_X_raw[:, data.neutral_feature_mask], S, feature_medians=disc_neutral_medians
    )
    W3 = solve_simplex_projected_nnls(
        data.layer3_X_raw[:, data.neutral_feature_mask], S, feature_medians=disc_neutral_medians
    )
    W4 = solve_simplex_projected_nnls(
        data.layer4_X_raw[:, data.neutral_feature_mask], S, feature_medians=disc_neutral_medians
    )

    legacy_aliases = data.ancient_centroid_legacy_aliases
    for col_idx, cname in enumerate(data.ancient_centroid_names):
        alias_c = legacy_aliases[col_idx]
        for df_c, W_c in [(data.layer2_df, W2), (data.layer3_df, W3), (data.layer4_df, W4)]:
            df_c[f"NNLS_{cname}"] = W_c[:, col_idx]
            df_c[f"NNLS_{alias_c}"] = W_c[:, col_idx]

    df_all_core = pd.concat([data.layer2_df, data.layer3_df, data.layer4_df], ignore_index=True)
    df_all_core = df_all_core.sort_values("Core_Row_Index").reset_index(drop=True)

    pop_nnls_summary: List[Dict[str, Any]] = []
    for pname, sub in df_all_core.groupby("Nominal_Pop", sort=False):
        is_t = int(sub["Primary_Ethno_Label"].iloc[0])
        reg_str = str(sub["Region"].iloc[0])
        row_dict: Dict[str, Any] = {
            "Population": str(pname),
            "Ethno_Turkic": is_t,
            "Region": reg_str,
            "N_Purified": int(len(sub)),
        }
        for col_idx, cname in enumerate(data.ancient_centroid_names):
            alias_c = legacy_aliases[col_idx]
            vals = sub[f"NNLS_{cname}"].to_numpy(dtype=float)
            row_dict[f"{cname}_Mean"] = float(np.mean(vals))
            row_dict[f"{cname}_SD"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row_dict[f"{alias_c}_Mean"] = row_dict[f"{cname}_Mean"]
            row_dict[f"{alias_c}_SD"] = row_dict[f"{cname}_SD"]

        pop_nnls_summary.append(row_dict)

    pop_nnls_df = pd.DataFrame(pop_nnls_summary).sort_values(
        ["Ethno_Turkic", "East_Steppe_Siberia_Ref_Mean"], ascending=[False, False]
    )
    pop_nnls_df.to_csv(tables_dir / "stage3_population_nnls_deconvolution.tsv", sep="\t", index=False)

    regional_contrasts = [(str(a), str(b)) for a, b in cfg.stage3["regional_f4_contrasts"]]

    f4_results: List[Dict[str, Any]] = []
    for t_pop, n_pop in regional_contrasts:
        res = compute_real_f4_and_genetic_distance(
            data.G_clean_2400_all,
            data.chr_clean_2400,
            data.bp_clean_2400,
            data.p_steppe_ref_2400,
            data.p_outgroup_ref_2400,
            df_all_core,
            t_pop,
            n_pop,
            block_size_bp=block_bp,
        )
        f4_results.append(res)

    raw_pvals = np.array([10.0 ** r["Welch_log10_p"] for r in f4_results], dtype=float)
    qvals = benjamini_hochberg_fdr(raw_pvals)
    for idx, r in enumerate(f4_results):
        r["BH_FDR_q"] = float(qvals[idx])

    f4_df = pd.DataFrame(f4_results)
    f4_df.to_csv(tables_dir / "stage3_f4_symmetry_and_genetic_distance.tsv", sep="\t", index=False)

    # Sensitivity checks: non-palindromic, exact allele-order across panels, and transversions only
    non_pal_mask = (~data.is_palindromic_clean) & (~data.is_incompatible_clean)
    exact_ord_mask = data.is_exact_order_clean & non_pal_mask
    transv_mask = data.is_transversion_clean & non_pal_mask

    sens_rows: List[Dict[str, Any]] = []
    for t_pop, n_pop in regional_contrasts:
        base_r = next(r for r in f4_results if r["Turkic_Population"] == t_pop and r["Sympatric_Neighbor"] == n_pop)
        np_r = compute_real_f4_and_genetic_distance(
            data.G_clean_2400_all, data.chr_clean_2400, data.bp_clean_2400,
            data.p_steppe_ref_2400, data.p_outgroup_ref_2400, df_all_core,
            t_pop, n_pop, snp_subset_mask=non_pal_mask, block_size_bp=block_bp,
        )
        ex_r = compute_real_f4_and_genetic_distance(
            data.G_clean_2400_all, data.chr_clean_2400, data.bp_clean_2400,
            data.p_steppe_ref_2400, data.p_outgroup_ref_2400, df_all_core,
            t_pop, n_pop, snp_subset_mask=exact_ord_mask, block_size_bp=block_bp,
        )
        tv_r = compute_real_f4_and_genetic_distance(
            data.G_clean_2400_all, data.chr_clean_2400, data.bp_clean_2400,
            data.p_steppe_ref_2400, data.p_outgroup_ref_2400, df_all_core,
            t_pop, n_pop, snp_subset_mask=transv_mask, block_size_bp=block_bp,
        )
        sens_rows.append(
            {
                "Turkic_Population": t_pop,
                "Sympatric_Neighbor": n_pop,
                "Primary_N_SNPs": base_r["N_SNPs_Used"],
                "Primary_f4_x1e3": base_r["f4_est"] * 1e3,
                "Primary_f4_Z": base_r["f4_Z"],
                "NonPalindromic_N_SNPs": np_r["N_SNPs_Used"],
                "NonPalindromic_f4_x1e3": np_r["f4_est"] * 1e3,
                "NonPalindromic_f4_Z": np_r["f4_Z"],
                "ExactAlleleOrder_N_SNPs": ex_r["N_SNPs_Used"],
                "ExactAlleleOrder_f4_x1e3": ex_r["f4_est"] * 1e3,
                "ExactAlleleOrder_f4_Z": ex_r["f4_Z"],
                "TransversionOnly_N_SNPs": tv_r["N_SNPs_Used"],
                "TransversionOnly_f4_x1e3": tv_r["f4_est"] * 1e3,
                "TransversionOnly_f4_Z": tv_r["f4_Z"],
            }
        )

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(tables_dir / "supp_sensitivity_strand_palindromic_f4.tsv", sep="\t", index=False)

    r_nonpal = float(stats.pearsonr(sens_df["Primary_f4_Z"], sens_df["NonPalindromic_f4_Z"])[0])
    r_exact = float(stats.pearsonr(sens_df["Primary_f4_Z"], sens_df["ExactAlleleOrder_f4_Z"])[0])
    r_transv = float(stats.pearsonr(sens_df["Primary_f4_Z"], sens_df["TransversionOnly_f4_Z"])[0])

    min_f4_z = float(f4_df["f4_Z"].min())
    max_f4_z = float(f4_df["f4_Z"].max())
    min_log10_bf10 = float(f4_df["JZS_log10_BF10"].min())
    mean_sympatric_d = float(f4_df["Steppe_Mahalanobis_D"].mean())

    logger.info(
        f"Stage 3: {len(f4_results)} regional pairs (18,000 SNPs, African outgroup): "
        f"f4 Z range=[{min_f4_z:+.2f}, {max_f4_z:+.2f}] | "
        f"mean Steppe Mahalanobis D={mean_sympatric_d:.2f} SD"
    )
    logger.info(
        f"Stage 3 strand sensitivity (f4 Z Pearson r vs primary): "
        f"non-palindromic ({int(np.sum(non_pal_mask))} SNPs) r={r_nonpal:.4f} | "
        f"exact-order ({int(np.sum(exact_ord_mask))} SNPs) r={r_exact:.4f} | "
        f"transversion-only ({int(np.sum(transv_mask))} SNPs) r={r_transv:.4f}"
    )

    return {
        "signature_condition_number_kappa2": kappa_2,
        "population_nnls_table": pop_nnls_df.to_dict(orient="records"),
        "f4_pairwise_contrasts": f4_results,
        "min_f4_z": min_f4_z,
        "max_f4_z": max_f4_z,
        "min_jzs_log10_bf10": min_log10_bf10,
        "mean_sympatric_mahalanobis_d": mean_sympatric_d,
        "strand_sensitivity_summary": {
            "n_palindromic_in_18k": int(np.sum(data.is_palindromic_clean)),
            "n_non_palindromic_snps": int(np.sum(non_pal_mask)),
            "n_exact_order_snps": int(np.sum(exact_ord_mask)),
            "n_transversion_snps": int(np.sum(transv_mask)),
            "f4_z_pearson_r_non_palindromic": r_nonpal,
            "f4_z_pearson_r_exact_order": r_exact,
            "f4_z_pearson_r_transversion_only": r_transv,
            "sign_concordance_non_palindromic_pct": float(
                100.0 * np.mean(np.sign(sens_df["Primary_f4_Z"]) == np.sign(sens_df["NonPalindromic_f4_Z"]))
            ),
            "sign_concordance_transversion_pct": float(
                100.0 * np.mean(np.sign(sens_df["Primary_f4_Z"]) == np.sign(sens_df["TransversionOnly_f4_Z"]))
            ),
        },
    }
