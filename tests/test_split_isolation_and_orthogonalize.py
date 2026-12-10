"""Unit tests for fold index disjointness, FWL orthogonalizer, and frozen purifier state."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_masking import (
    apply_ethnolinguistic_label_purifier,
    fit_ethnolinguistic_label_purifier,
    score_nonturkic_boundary_blind,
)
from src.stage2_orthogonalize import (
    apply_partitioned_gram_orthogonalizer,
    build_nuisance_covariate_matrix,
    fit_partitioned_gram_orthogonalizer,
)
from src.stats_utils import sha256_of_array


def _make_cohort_fixture(n: int, seed: int = 123) -> tuple[np.ndarray, pd.DataFrame]:
    """Build deterministic numeric fixture for unit testing algebraic invariants."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.5, scale=0.15, size=(n, 20))
    X[0, 0] = np.nan
    X[-1, 3] = np.nan
    y = np.array([1 if i % 2 == 0 else 0 for i in range(n)], dtype=int)
    df = pd.DataFrame(
        {
            "Latitude": rng.uniform(35.0, 58.0, size=n),
            "Longitude": rng.uniform(25.0, 75.0, size=n),
            "Batch_ID": np.array([i % 4 for i in range(n)], dtype=int),
            "Primary_Ethno_Label": y,
            "IBD_Total_Steppe_cM": np.where(y == 1, rng.uniform(60.0, 180.0, size=n), rng.uniform(5.0, 45.0, size=n)),
        }
    )
    return X, df


def test_zero_leakage_orthogonalizer_rejects_overlapping_indices() -> None:
    """fit_partitioned_gram_orthogonalizer raises AssertionError when train and val overlap."""
    X, df = _make_cohort_fixture(40)
    tr_idx = np.arange(0, 30)
    va_idx_bad = np.arange(25, 40)
    with pytest.raises(AssertionError):
        fit_partitioned_gram_orthogonalizer(
            X[tr_idx],
            df.iloc[tr_idx],
            df["Primary_Ethno_Label"].to_numpy()[tr_idx],
            fold_id=1,
            train_indices=tr_idx,
            val_indices=va_idx_bad,
        )


def test_orthogonalizer_includes_distinct_khazar3_batch_indicator_and_sha256() -> None:
    """Verify nuisance design matrix includes b1, b2, b3 and exact SHA-256 index digests."""
    X, df = _make_cohort_fixture(60)
    C = build_nuisance_covariate_matrix(df)
    assert C.shape == (60, 6), "Expected 6 nuisance columns: lat, lon, lat*lon/100, b1, b2, b3"
    assert np.array_equal(C[:, 5], (df["Batch_ID"].to_numpy() == 3).astype(float))

    tr_idx = np.arange(0, 45)
    va_idx = np.arange(45, 60)
    state = fit_partitioned_gram_orthogonalizer(
        X[tr_idx],
        df.iloc[tr_idx],
        df["Primary_Ethno_Label"].to_numpy()[tr_idx],
        fold_id=2,
        train_indices=tr_idx,
        val_indices=va_idx,
    )
    assert state.train_sha256 == sha256_of_array(tr_idx)
    assert state.val_sha256 == sha256_of_array(va_idx)
    assert state.gamma_c_nuisance.shape == (6, 20)

    X_va_perp = apply_partitioned_gram_orthogonalizer(state, X[va_idx], df.iloc[va_idx])
    assert X_va_perp.shape == (15, 20)
    assert not np.any(np.isnan(X_va_perp)), "Missing eval entries should be imputed using training medians"


def test_frozen_purifier_zero_evaluation_label_leakage() -> None:
    """Verify EthnolinguisticPurifierState freezes Discovery cutoffs independently of eval labels."""
    X_tr, df_tr = _make_cohort_fixture(80, seed=101)
    X_ev, df_ev = _make_cohort_fixture(40, seed=202)

    state = fit_ethnolinguistic_label_purifier(X_tr, df_tr, seed=66157)
    assert np.isfinite(state.maha_q95_cutoff) and state.maha_q95_cutoff > 0.0
    assert np.isfinite(state.ibd_median) and np.isfinite(state.ibd_iqr)

    ibd_ev = df_ev["IBD_Total_Steppe_cM"].to_numpy(dtype=float)
    in_b_1, post_1, maha_1 = score_nonturkic_boundary_blind(state, X_ev, ibd_ev)

    _, _, post_orig = apply_ethnolinguistic_label_purifier(state, X_ev, df_ev)

    df_ev_all_ones = df_ev.copy()
    df_ev_all_ones["Primary_Ethno_Label"] = 1
    sens_all1, flag_all1, post_all1 = apply_ethnolinguistic_label_purifier(state, X_ev, df_ev_all_ones)

    np.testing.assert_allclose(post_orig, post_1, atol=1e-12)
    np.testing.assert_allclose(post_all1, post_1, atol=1e-12)
    assert np.array_equal(flag_all1, in_b_1), "Flagging when all labels=1 should match label-blind boundary mask"
    assert np.array_equal(sens_all1, (~in_b_1).astype(int))
    assert np.all(np.isfinite(maha_1))
