"""Stage 4: Steppe IBS run spectra, carrier enrichment, and 22-chromosome jackknife ALDER LD decay."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .config import PipelineConfig
from .io_plink import QuadLayerGenomicData
from .stats_utils import compute_cliffs_delta, compute_jzs_bf10

logger = logging.getLogger("TurkicArchaeogenetics")


def compute_real_chromosome_weighted_ld_curve(
    G_pop: np.ndarray,
    chr_vec: np.ndarray,
    bp_vec: np.ndarray,
    weights_admix: np.ndarray,
    d_edges_morgans: np.ndarray,
    n_top_snps: int = 8800,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-chromosome signed ALDER weighted admixture LD sums and pair counts.

    Returns (chr_sums, chr_counts) of shape (22, n_bins) so genome-wide curves and
    leave-one-chromosome-out jackknife replicates weight chromosomes proportionally to
    their SNP pair counts rather than giving chr22 equal weight to chr1.
    """
    n_bins = len(d_edges_morgans) - 1
    chr_sums = np.zeros((22, n_bins), dtype=np.float64)
    chr_counts = np.zeros((22, n_bins), dtype=np.float64)

    valid_w = ~np.isnan(weights_admix)
    abs_w = np.where(valid_w, np.abs(weights_admix), -1.0)
    n_keep = min(n_top_snps, int(np.sum(valid_w)))
    top_ld_idx = np.sort(np.argsort(abs_w)[::-1][:n_keep])

    G_sub = G_pop[:, top_ld_idx].astype(np.float64)
    chr_sub = chr_vec[top_ld_idx]
    bp_sub = bp_vec[top_ld_idx]
    w_sub = weights_admix[top_ld_idx]

    with np.errstate(all="ignore"):
        snp_means = np.nanmean(G_sub, axis=0, keepdims=True)
    obs_mask_all = (~np.isnan(G_sub)).astype(np.float64)
    G_centered_zero = np.where(np.isnan(G_sub), 0.0, G_sub - snp_means)

    for c_idx, c_id in enumerate(range(1, 23)):
        loc = np.where(chr_sub == c_id)[0]
        if len(loc) < 15:
            continue
        Z_c = G_centered_zero[:, loc]
        M_c = obs_mask_all[:, loc]
        w_c = w_sub[loc]
        bp_c = bp_sub[loc].astype(np.float64)

        n_pair = M_c.T @ M_c
        cov_mat = (Z_c.T @ Z_c) / np.maximum(n_pair - 1.0, 1.0)
        cov_mat = np.where(n_pair >= 4.0, cov_mat, np.nan)

        signed_ld = cov_mat * np.outer(w_c, w_c)
        dist_morgans = np.abs(bp_c[:, None] - bp_c[None, :]) / 1e8

        iu = np.triu_indices(len(loc), k=1)
        d_flat = dist_morgans[iu]
        w_flat = signed_ld[iu]

        in_range = (d_flat >= d_edges_morgans[0]) & (d_flat < d_edges_morgans[-1]) & (~np.isnan(w_flat))
        if not np.any(in_range):
            continue
        d_use = d_flat[in_range]
        w_use = w_flat[in_range]
        bin_ids = np.digitize(d_use, d_edges_morgans) - 1

        for b_k in range(n_bins):
            in_b = bin_ids == b_k
            cnt = int(np.sum(in_b))
            if cnt >= 5:
                chr_sums[c_idx, b_k] = float(np.sum(w_use[in_b]))
                chr_counts[c_idx, b_k] = float(cnt)

    return chr_sums, chr_counts


def _fit_alder_exponential_jackknife(
    G_pop: np.ndarray,
    chr_vec: np.ndarray,
    bp_vec: np.ndarray,
    weights_admix: np.ndarray,
    d_edges: np.ndarray,
    n_top_snps: int,
    gen_years: float,
    present_ce: float,
    min_amp_z: float,
    min_r2: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit pair-count-weighted 22-chromosome ALDER decay curve and LOCO jackknife SEs."""
    d_morgans = 0.5 * (d_edges[:-1] + d_edges[1:])
    n_chr = 22

    def _one_wave(d: np.ndarray, A: float, g: float, c: float) -> np.ndarray:
        return A * np.exp(-g * d) + c

    chr_sums, chr_counts = compute_real_chromosome_weighted_ld_curve(
        G_pop, chr_vec, bp_vec, weights_admix, d_edges, n_top_snps=n_top_snps
    )
    tot_sums = np.sum(chr_sums, axis=0)
    tot_counts = np.sum(chr_counts, axis=0)
    mean_w = np.where(tot_counts > 0.0, tot_sums / np.maximum(tot_counts, 1.0), np.nan)
    valid_b = ~np.isnan(mean_w)
    d_fit = d_morgans[valid_b]
    w_fit = mean_w[valid_b]

    c_init = float(np.median(w_fit[-8:]))
    a_init = max(float(np.mean(w_fit[:3]) - c_init), 1e-6)

    try:
        popt1, _ = optimize.curve_fit(
            _one_wave,
            d_fit,
            w_fit,
            p0=[a_init, 30.0, c_init],
            bounds=([1e-9, 2.0, -0.05], [1.0, 150.0, 0.05]),
            maxfev=15000,
        )
        fit_ok = True
    except Exception:
        popt1 = np.array([a_init, np.nan, c_init], dtype=float)
        fit_ok = False

    if fit_ok:
        pred_w = _one_wave(d_fit, *popt1)
        ss_res = float(np.sum((w_fit - pred_w) ** 2))
        ss_tot = float(np.sum((w_fit - np.mean(w_fit)) ** 2)) + 1e-18
        r2_fit = 1.0 - (ss_res / ss_tot)
    else:
        pred_w = np.full_like(w_fit, np.nan)
        r2_fit = float("nan")

    jack_g: List[float] = []
    jack_A: List[float] = []
    jack_c: List[float] = []
    if fit_ok:
        for c_leave in range(n_chr):
            s_jk = (tot_sums - chr_sums[c_leave])[valid_b]
            c_jk = (tot_counts - chr_counts[c_leave])[valid_b]
            w_jk = s_jk / np.maximum(c_jk, 1.0)
            try:
                p_jk, _ = optimize.curve_fit(
                    _one_wave,
                    d_fit,
                    w_jk,
                    p0=popt1,
                    bounds=([1e-9, 2.0, -0.05], [1.0, 150.0, 0.05]),
                    maxfev=6000,
                )
                jack_A.append(float(p_jk[0]))
                jack_g.append(float(p_jk[1]))
                jack_c.append(float(p_jk[2]))
            except Exception:
                pass

    def _true_jack_se(vals: List[float]) -> float:
        if len(vals) < 5:
            return float("nan")
        arr = np.asarray(vals, dtype=float)
        n_j = len(arr)
        return float(math.sqrt(((n_j - 1.0) / float(n_j)) * np.sum((arr - np.mean(arr)) ** 2)))

    A_hat = float(popt1[0])
    g_hat = float(popt1[1])
    c_hat = float(popt1[2])
    A_se = _true_jack_se(jack_A)
    g_se = _true_jack_se(jack_g)
    A_z = float(A_hat / A_se) if (not np.isnan(A_se) and A_se > 1e-12) else float("nan")
    g_z = float(g_hat / g_se) if (not np.isnan(g_se) and g_se > 1e-12) else float("nan")

    ce_point = present_ce - gen_years * g_hat if not np.isnan(g_hat) else float("nan")
    ce_older = (
        present_ce - gen_years * (g_hat + 1.96 * g_se)
        if (not np.isnan(g_hat) and not np.isnan(g_se))
        else float("nan")
    )
    ce_younger = (
        min(present_ce, present_ce - gen_years * max(g_hat - 1.96 * g_se, 0.0))
        if (not np.isnan(g_hat) and not np.isnan(g_se))
        else float("nan")
    )

    # Reject fits pinned on optimizer bounds (g <= 2.5 or g >= 145) or lacking significant decay rate
    is_sig = (
        (not np.isnan(A_z))
        and (A_z >= min_amp_z)
        and (not np.isnan(g_z))
        and (g_z >= min_amp_z)
        and (not np.isnan(g_hat))
        and (2.5 < g_hat < 145.0)
        and (not np.isnan(r2_fit))
        and (r2_fit >= min_r2)
    )
    quality_flag = "Significant" if is_sig else "Weak/Noisy"

    stats_dict = {
        "Amplitude_A": A_hat,
        "Amplitude_SE": A_se,
        "Amplitude_Z": A_z,
        "SingleWave_g": g_hat,
        "SingleWave_SE": g_se,
        "Decay_Z": g_z,
        "SingleWave_CE": ce_point,
        "CE_95CI_Older": ce_older,
        "CE_95CI_Younger": ce_younger,
        "Affine_Floor_c": c_hat,
        "Fit_R2": r2_fit,
        "Curve_Quality": quality_flag,
    }
    curve_dict = {
        "d_morgans": d_fit.tolist(),
        "observed_w": w_fit.tolist(),
        "one_wave_fit": pred_w.tolist(),
    }
    return stats_dict, curve_dict


def run_stage4_ibs_alder_and_enrichment(
    data: QuadLayerGenomicData, cfg: PipelineConfig
) -> Dict[str, Any]:
    """Run Stage 4 ALDER LD decay dating, IBS run spectra, and carrier enrichment."""
    logger.info("Stage 4: Chromosomal IBS spectrum, carrier enrichment, and 22-chr ALDER LD decay")

    s4_cfg = cfg.stage4
    tables_dir = cfg.paths.results_tables_dir

    d_edges = np.linspace(
        float(s4_cfg["alder_d_min_morgans"]),
        float(s4_cfg["alder_d_max_morgans"]),
        int(s4_cfg["alder_n_edges"]),
    )
    d_edges_1cm = np.linspace(0.010, float(s4_cfg["alder_d_max_morgans"]), int(s4_cfg["alder_n_edges"]))
    n_top_snps = int(s4_cfg["alder_n_top_snps"])
    gen_years = float(s4_cfg["alder_generation_years"])
    present_ce = float(s4_cfg["alder_present_year_ce"])
    min_amp_z = float(s4_cfg["alder_min_amplitude_z"])
    min_r2 = float(s4_cfg["alder_min_r2"])

    df_all_core = pd.concat([data.layer2_df, data.layer3_df, data.layer4_df], ignore_index=True)
    df_all_core = df_all_core.sort_values("Core_Row_Index").reset_index(drop=True)

    west_ref_pops = list(s4_cfg["west_eurasian_ref_pops"])
    west_ref_idx = data.layer2_df.loc[
        (data.layer2_df["Primary_Ethno_Label"] == 0)
        & (data.layer2_df["Nominal_Pop"].isin(west_ref_pops)),
        "Core_Row_Index",
    ].to_numpy(dtype=int)

    with np.errstate(all="ignore"):
        p_west_eurasian_ref = np.nanmean(data.G_clean_2400_all[west_ref_idx], axis=0)
    weights_admix = data.p_steppe_ref_2400 - p_west_eurasian_ref

    target_ld_pops = [(str(entry[0]), [str(p) for p in entry[1]]) for entry in s4_cfg["target_ld_pops"]]

    ld_decay_results: List[Dict[str, Any]] = []
    ld_curves_store: Dict[str, Dict[str, Any]] = {}
    alder_sensitivity_rows: List[Dict[str, Any]] = []

    for pname, pop_list in target_ld_pops:
        pop_mask = df_all_core["Nominal_Pop"].isin(pop_list).to_numpy()
        if int(np.sum(pop_mask)) < 5:
            continue
        G_pop = data.G_clean_2400_all[pop_mask]

        fit_res, curve_res = _fit_alder_exponential_jackknife(
            G_pop,
            data.chr_clean_2400,
            data.bp_clean_2400,
            weights_admix,
            d_edges,
            n_top_snps=n_top_snps,
            gen_years=gen_years,
            present_ce=present_ce,
            min_amp_z=min_amp_z,
            min_r2=min_r2,
        )
        fit_1cm, _ = _fit_alder_exponential_jackknife(
            G_pop,
            data.chr_clean_2400,
            data.bp_clean_2400,
            weights_admix,
            d_edges_1cm,
            n_top_snps=n_top_snps,
            gen_years=gen_years,
            present_ce=present_ce,
            min_amp_z=min_amp_z,
            min_r2=min_r2,
        )

        logger.info(
            f"Stage 4 ALDER {pname:18s} (n={int(np.sum(pop_mask)):2d}): "
            f"g={fit_res['SingleWave_g']:5.1f} +/- {fit_res['SingleWave_SE']:4.1f} gen "
            f"({fit_res['SingleWave_CE']:6.0f} CE) | A_Z={fit_res['Amplitude_Z']:4.2f} | "
            f"R^2={fit_res['Fit_R2']:+.3f} [{fit_res['Curve_Quality']}]"
        )

        row_ld = {"Population": pname, "N_Samples": int(np.sum(pop_mask))}
        row_ld.update(fit_res)
        ld_decay_results.append(row_ld)
        ld_curves_store[pname] = curve_res

        alder_sensitivity_rows.append(
            {
                "Group_Type": "Target_Turkic",
                "Population": pname,
                "N_Samples": int(np.sum(pop_mask)),
                "dMin_0.5cM_g": fit_res["SingleWave_g"],
                "dMin_0.5cM_SE": fit_res["SingleWave_SE"],
                "dMin_0.5cM_CE": fit_res["SingleWave_CE"],
                "dMin_0.5cM_A_Z": fit_res["Amplitude_Z"],
                "dMin_0.5cM_R2": fit_res["Fit_R2"],
                "dMin_0.5cM_Quality": fit_res["Curve_Quality"],
                "dMin_1.0cM_g": fit_1cm["SingleWave_g"],
                "dMin_1.0cM_SE": fit_1cm["SingleWave_SE"],
                "dMin_1.0cM_CE": fit_1cm["SingleWave_CE"],
                "dMin_1.0cM_A_Z": fit_1cm["Amplitude_Z"],
                "dMin_1.0cM_R2": fit_1cm["Fit_R2"],
                "dMin_1.0cM_Quality": fit_1cm["Curve_Quality"],
            }
        )

    # Negative-control sympatric non-Turkic ALDER sensitivity check
    neg_ctrl_pops = [str(p) for p in s4_cfg.get("alder_negative_control_pops", [])]
    for ctrl_pop in neg_ctrl_pops:
        pm_c = (df_all_core["Nominal_Pop"] == ctrl_pop).to_numpy()
        if int(np.sum(pm_c)) < 5:
            continue
        G_ctrl = data.G_clean_2400_all[pm_c]
        c_05, _ = _fit_alder_exponential_jackknife(
            G_ctrl, data.chr_clean_2400, data.bp_clean_2400, weights_admix,
            d_edges, n_top_snps, gen_years, present_ce, min_amp_z, min_r2,
        )
        c_10, _ = _fit_alder_exponential_jackknife(
            G_ctrl, data.chr_clean_2400, data.bp_clean_2400, weights_admix,
            d_edges_1cm, n_top_snps, gen_years, present_ce, min_amp_z, min_r2,
        )
        alder_sensitivity_rows.append(
            {
                "Group_Type": "Sympatric_NonTurkic_Control",
                "Population": ctrl_pop,
                "N_Samples": int(np.sum(pm_c)),
                "dMin_0.5cM_g": c_05["SingleWave_g"],
                "dMin_0.5cM_SE": c_05["SingleWave_SE"],
                "dMin_0.5cM_CE": c_05["SingleWave_CE"],
                "dMin_0.5cM_A_Z": c_05["Amplitude_Z"],
                "dMin_0.5cM_R2": c_05["Fit_R2"],
                "dMin_0.5cM_Quality": c_05["Curve_Quality"],
                "dMin_1.0cM_g": c_10["SingleWave_g"],
                "dMin_1.0cM_SE": c_10["SingleWave_SE"],
                "dMin_1.0cM_CE": c_10["SingleWave_CE"],
                "dMin_1.0cM_A_Z": c_10["Amplitude_Z"],
                "dMin_1.0cM_R2": c_10["Fit_R2"],
                "dMin_1.0cM_Quality": c_10["Curve_Quality"],
            }
        )

    ld_df = pd.DataFrame(ld_decay_results)
    ld_df.to_csv(tables_dir / "stage4_chromosome_ld_decay_dating.tsv", sep="\t", index=False)
    pd.DataFrame(alder_sensitivity_rows).to_csv(
        tables_dir / "supp_sensitivity_alder_controls_and_dmin.tsv", sep="\t", index=False
    )

    ibd_summary_rows: List[Dict[str, Any]] = []
    for cohort_name, df_c in [
        ("Layer2_Discovery_Split", data.layer2_df),
        ("Layer3_Holdout_Split1", data.layer3_df),
        ("Layer4_Holdout_Split2", data.layer4_df),
    ]:
        t_mask = df_c["Primary_Ethno_Label"].to_numpy(dtype=int) == 1
        n_mask = ~t_mask
        for bin_col in ("IBD_1_to_2cM", "IBD_2_to_5cM", "IBD_gt_5cM", "IBD_Total_Steppe_cM"):
            v_t = df_c.loc[t_mask, bin_col].to_numpy(dtype=float)
            v_n = df_c.loc[n_mask, bin_col].to_numpy(dtype=float)
            t_res = stats.ttest_ind(v_t, v_n, equal_var=False)
            bf10, log10_bf10, bf_str = compute_jzs_bf10(float(t_res.statistic), len(v_t), len(v_n))
            ibd_summary_rows.append(
                {
                    "Cohort": cohort_name,
                    "IBS_Bin": bin_col.replace("IBD_", "IBS_"),
                    "IBD_Bin": bin_col,
                    "N_Turkic": int(len(v_t)),
                    "N_NonTurkic": int(len(v_n)),
                    "Turkic_Mean_cM": float(np.mean(v_t)),
                    "Turkic_SD_cM": float(np.std(v_t, ddof=1)),
                    "Turkic_SE_cM": float(np.std(v_t, ddof=1) / math.sqrt(max(len(v_t), 1))),
                    "NonTurkic_Mean_cM": float(np.mean(v_n)),
                    "NonTurkic_SD_cM": float(np.std(v_n, ddof=1)),
                    "NonTurkic_SE_cM": float(np.std(v_n, ddof=1) / math.sqrt(max(len(v_n), 1))),
                    "Welch_t": float(t_res.statistic),
                    "Cliffs_delta": compute_cliffs_delta(v_t, v_n),
                    "JZS_BF10": bf10,
                    "JZS_log10_BF10": log10_bf10,
                    "JZS_BF10_str": bf_str,
                }
            )
    pd.DataFrame(ibd_summary_rows).to_csv(
        tables_dir / "stage4_multiscale_ibs_spectrum.tsv", sep="\t", index=False
    )

    carrier_pct = float(s4_cfg["carrier_percentile"])
    disc_non_mask = data.layer2_df["Primary_Ethno_Label"].to_numpy(dtype=int) == 0
    ssm_q90_cut = float(np.percentile(data.layer2_df.loc[disc_non_mask, "NNLS_East_Steppe_Siberia_Ref"], carrier_pct))
    ibd_q90_cut = float(np.percentile(data.layer2_df.loc[disc_non_mask, "IBD_Total_Steppe_cM"], carrier_pct))

    enrichment_rows: List[Dict[str, Any]] = []
    for cohort_name, df_c in [
        ("Layer2_Discovery_Split", data.layer2_df),
        ("Layer3_Holdout_Split1", data.layer3_df),
        ("Layer4_Holdout_Split2", data.layer4_df),
    ]:
        df_c["Real_Steppe_Ancestry_Carrier"] = (df_c["NNLS_East_Steppe_Siberia_Ref"] > ssm_q90_cut).astype(int)
        df_c["Real_Steppe_IBD_Tract_Carrier"] = (df_c["IBD_Total_Steppe_cM"] > ibd_q90_cut).astype(int)

        t_mask = df_c["Primary_Ethno_Label"].to_numpy(dtype=int) == 1
        n_mask = ~t_mask
        for col_m, label_str in [
            ("Real_Steppe_Ancestry_Carrier", "Autosomal_Steppe_SSM_Enrichment"),
            ("Real_Steppe_IBD_Tract_Carrier", "Chromosomal_Steppe_IBS_Enrichment"),
        ]:
            a = int(np.sum(df_c.loc[t_mask, col_m] == 1))
            b = int(np.sum(df_c.loc[t_mask, col_m] == 0))
            c = int(np.sum(df_c.loc[n_mask, col_m] == 1))
            d = int(np.sum(df_c.loc[n_mask, col_m] == 0))

            a_h, b_h, c_h, d_h = a + 0.5, b + 0.5, c + 0.5, d + 0.5
            or_haldane = (a_h * d_h) / (b_h * c_h)
            se_log_or = math.sqrt(1.0 / a_h + 1.0 / b_h + 1.0 / c_h + 1.0 / d_h)
            ci_low = math.exp(math.log(or_haldane) - 1.95996 * se_log_or)
            ci_high = math.exp(math.log(or_haldane) + 1.95996 * se_log_or)
            _, fisher_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")

            enrichment_rows.append(
                {
                    "Cohort": cohort_name,
                    "Marker_System": label_str,
                    "Turkic_Carriers": a,
                    "Turkic_NonCarriers": b,
                    "Turkic_Rate_Pct": 100.0 * a / max(a + b, 1),
                    "NonTurkic_Carriers": c,
                    "NonTurkic_NonCarriers": d,
                    "NonTurkic_Rate_Pct": 100.0 * c / max(c + d, 1),
                    "Haldane_OR": or_haldane,
                    "Woolf_CI95_Low": ci_low,
                    "Woolf_CI95_High": ci_high,
                    "Fisher_Exact_p": float(fisher_p),
                }
            )
    pd.DataFrame(enrichment_rows).to_csv(
        tables_dir / "stage4_steppe_carrier_enrichment.tsv", sep="\t", index=False
    )

    return {
        "ld_decay_table": ld_decay_results,
        "alder_controls_and_dmin_sensitivity": alder_sensitivity_rows,
        "ld_curves_store": ld_curves_store,
        "ibd_spectrum_table": ibd_summary_rows,
        "uniparental_table": enrichment_rows,
    }
