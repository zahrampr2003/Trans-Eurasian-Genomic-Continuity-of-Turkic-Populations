"""Exact statistical inference, cryptographic hashing, and discrimination utilities."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy import integrate, stats


def sha256_of_array(arr: np.ndarray) -> str:
    """Return hex SHA-256 digest of a contiguous NumPy array."""
    contig = np.ascontiguousarray(arr)
    return hashlib.sha256(contig.tobytes()).hexdigest()


def sha256_of_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file streamed in 64 KiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_t_pvalue_and_log10p(t_stat: float, df: float) -> Tuple[float, float, str]:
    """Compute exact two-sided Student-t p-value and log10(p) without underflow."""
    if df <= 0 or np.isnan(t_stat):
        return 1.0, 0.0, "1.00e+00"
    log_sf = float(stats.t.logsf(abs(float(t_stat)), df=float(df)))
    log_p = math.log(2.0) + log_sf
    log10_p = log_p / math.log(10.0)
    if log10_p < -300.0:
        mantissa = 10.0 ** (log10_p - math.floor(log10_p))
        exponent = int(math.floor(log10_p))
        return 1e-300, log10_p, f"{mantissa:.2f}e{exponent:+d}"
    p_val = float(math.exp(log_p))
    return p_val, log10_p, f"{p_val:.2e}"


def compute_jzs_bf10(
    t_stat: float, n1: int, n2: int, r_scale: float = 0.7071067811865476
) -> Tuple[float, float, str]:
    """Compute exact Jeffreys-Zellner-Siow (JZS) Bayes Factor BF10 via numerical quadrature."""
    df = float(max(n1 + n2 - 2, 1))
    n_eff = float(n1 * n2) / float(max(n1 + n2, 1))
    t2 = float(t_stat) ** 2
    log_denom = -0.5 * (df + 1.0) * math.log1p(t2 / df)

    g_grid = np.logspace(-4, 4, 400)
    v_grid = 1.0 + n_eff * g_grid
    log_vals = (
        -0.5 * np.log(v_grid)
        - 0.5 * (df + 1.0) * np.log1p(t2 / (df * v_grid))
        - 1.5 * np.log(g_grid)
        - 0.5 * math.log(2.0 * math.pi)
        - math.log(r_scale)
        - 1.0 / (2.0 * (r_scale**2) * g_grid)
    )
    max_log = float(np.max(log_vals))

    def _integrand(g: float) -> float:
        if g <= 1e-15:
            return 0.0
        v = 1.0 + n_eff * g
        lp = (
            -0.5 * math.log(v)
            - 0.5 * (df + 1.0) * math.log1p(t2 / (df * v))
            - 1.5 * math.log(g)
            - 0.5 * math.log(2.0 * math.pi)
            - math.log(r_scale)
            - 1.0 / (2.0 * (r_scale**2) * g)
        )
        return float(math.exp(max(min(lp - max_log, 700.0), -700.0)))

    integral_scaled, _ = integrate.quad(_integrand, 0.0, np.inf, limit=200)
    log_num = max_log + math.log(max(integral_scaled, 1e-300))
    log_bf10 = log_num - log_denom
    log10_bf10 = log_bf10 / math.log(10.0)
    if log10_bf10 > 300.0:
        mantissa = 10.0 ** (log10_bf10 - math.floor(log10_bf10))
        exp_int = int(math.floor(log10_bf10))
        return 1e300, log10_bf10, f"{mantissa:.2f}e+{exp_int}"
    bf10 = float(math.exp(max(min(log_bf10, 700.0), -700.0)))
    return bf10, log10_bf10, f"{bf10:.2e}"


def compute_cliffs_delta(x1: np.ndarray, x2: np.ndarray) -> float:
    """Compute exact non-parametric Cliff's delta dominance statistic."""
    a = np.asarray(x1, dtype=float)[:, None]
    b = np.asarray(x2, dtype=float)[None, :]
    n1, n2 = a.shape[0], b.shape[1]
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.sum(a > b) - np.sum(a < b)) / float(n1 * n2)


def benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q_ordered = ranked * float(m) / np.arange(1, m + 1, dtype=float)
    q_ordered = np.minimum.accumulate(q_ordered[::-1])[::-1]
    q_ordered = np.clip(q_ordered, 0.0, 1.0)
    q_out = np.empty_like(q_ordered)
    q_out[order] = q_ordered
    return q_out


def exact_delong_roc_test(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray
) -> Tuple[float, float, float, float]:
    """Compute exact paired DeLong ROC comparison Z-statistic and two-sided p-value."""
    y = np.asarray(y_true, dtype=int)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n = len(pos_idx), len(neg_idx)
    if m < 2 or n < 2:
        return 0.0, 1.0, 0.5, 0.5

    def _v_components(scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        s_pos = scores[pos_idx][:, None]
        s_neg = scores[neg_idx][None, :]
        kernel = (s_pos > s_neg).astype(float) + 0.5 * (s_pos == s_neg).astype(float)
        theta = float(np.mean(kernel))
        v10 = np.mean(kernel, axis=1)
        v01 = np.mean(kernel, axis=0)
        return theta, v10, v01

    theta_a, v10_a, v01_a = _v_components(np.asarray(prob_a, dtype=float))
    theta_b, v10_b, v01_b = _v_components(np.asarray(prob_b, dtype=float))

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1) / float(m)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1) / float(n)
    s_tot = s10 + s01
    var_diff = float(s_tot[0, 0] + s_tot[1, 1] - 2.0 * s_tot[0, 1])
    if var_diff <= 1e-15:
        return 0.0, 1.0, theta_a, theta_b
    z_stat = (theta_a - theta_b) / math.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return float(z_stat), p_val, theta_a, theta_b


def compute_cnri_and_idi(
    y_true: np.ndarray, prob_new: np.ndarray, prob_ref: np.ndarray
) -> Dict[str, float]:
    """Compute category-free Net Reclassification Improvement (cNRI) and IDI."""
    y = np.asarray(y_true, dtype=int)
    p_new = np.asarray(prob_new, dtype=float)
    p_ref = np.asarray(prob_ref, dtype=float)
    ev = y == 1
    nev = y == 0
    diff = p_new - p_ref

    up_ev = float(np.mean(diff[ev] > 0))
    down_ev = float(np.mean(diff[ev] < 0))
    down_nev = float(np.mean(diff[nev] < 0))
    up_nev = float(np.mean(diff[nev] > 0))
    cnri = (up_ev - down_ev) + (down_nev - up_nev)

    idi = float(
        (np.mean(p_new[ev]) - np.mean(p_ref[ev])) - (np.mean(p_new[nev]) - np.mean(p_ref[nev]))
    )
    se_ev = float(np.std(diff[ev], ddof=1) / math.sqrt(max(int(np.sum(ev)), 1)))
    se_nev = float(np.std(diff[nev], ddof=1) / math.sqrt(max(int(np.sum(nev)), 1)))
    idi_se = math.sqrt(max(se_ev**2 + se_nev**2, 1e-15))
    idi_z = idi / idi_se
    idi_p = float(2.0 * stats.norm.sf(abs(idi_z)))
    return {"cNRI": cnri, "IDI": idi, "IDI_z": idi_z, "IDI_p": idi_p}


def fit_column_medians(X_train: np.ndarray, fallback: float = 0.5) -> np.ndarray:
    """Compute per-column medians on X_train, substituting fallback for all-NaN columns."""
    with np.errstate(all="ignore"):
        meds = np.nanmedian(X_train, axis=0)
    return np.where(np.isnan(meds), fallback, meds)


def impute_with_medians(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Replace NaN values in X using pre-fitted training medians."""
    return np.where(np.isnan(X), medians[None, :], X)
