"""Unit tests for statistical utilities, SHA-256 hashing, and single-scaled BINN persistence."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HAS_TORCH
from src.models_binn import DeepArchaeogeneticBINNClassifier
from src.stats_utils import (
    benjamini_hochberg_fdr,
    compute_cliffs_delta,
    compute_cnri_and_idi,
    compute_jzs_bf10,
    exact_delong_roc_test,
    exact_t_pvalue_and_log10p,
    sha256_of_file,
)


def test_sha256_of_file_deterministic(tmp_path: Path) -> None:
    f = tmp_path / "artifact.txt"
    f.write_text("turkic-genomics-sha256-check", encoding="utf-8")
    d1 = sha256_of_file(f)
    d2 = sha256_of_file(f)
    assert len(d1) == 64 and d1 == d2


def test_exact_statistical_primitives() -> None:
    p, log10p, p_str = exact_t_pvalue_and_log10p(45.0, 200.0)
    assert p <= 1e-100 and log10p < -100.0 and "e-" in p_str

    bf10, log10_bf, bf_str = compute_jzs_bf10(8.5, 30, 30)
    assert bf10 > 1e5 and log10_bf > 5.0 and len(bf_str) > 0

    delta = compute_cliffs_delta(np.array([5.0, 6.0, 7.0]), np.array([1.0, 2.0, 3.0]))
    assert delta == 1.0

    q = benjamini_hochberg_fdr(np.array([0.001, 0.02, 0.5]))
    assert q[0] <= q[1] <= q[2] and q[0] < 0.01

    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    p_good = np.array([0.92, 0.88, 0.84, 0.79, 0.75, 0.15, 0.22, 0.18, 0.30, 0.10])
    p_bad = np.array([0.52, 0.48, 0.55, 0.49, 0.51, 0.50, 0.47, 0.53, 0.49, 0.51])
    z, p_del, auc_a, auc_b = exact_delong_roc_test(y, p_good, p_bad)
    assert auc_a > auc_b and z > 0.0 and p_del < 0.05

    reclass = compute_cnri_and_idi(y, p_good, p_bad)
    assert reclass["cNRI"] > 1.0 and reclass["IDI"] > 0.4


def test_binn_no_double_scaling_ig_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify BINN skips internal scaling when scale_inputs=False, computes finite IG, and reloads .pt checkpoints."""
    rng = np.random.default_rng(66157)
    X_pos = rng.normal(loc=0.8, scale=1.0, size=(30, 12))
    X_neg = rng.normal(loc=-0.8, scale=1.0, size=(30, 12))
    X = np.vstack([X_pos, X_neg]).astype(np.float32)
    y = np.array([1] * 30 + [0] * 30, dtype=int)

    clf = DeepArchaeogeneticBINNClassifier(epochs=10, batch_size=16, seed=66157, scale_inputs=False)
    clf.fit(X, y)
    assert clf.scaler_ is None, "BINN should not fit an internal StandardScaler when scale_inputs=False"

    probs_orig = clf.predict_proba(X)[:, 1]
    assert probs_orig.shape == (60,)
    assert np.all((probs_orig >= 0.0) & (probs_orig <= 1.0))

    ig = clf.compute_integrated_gradients(X[:10], m_steps=32)
    assert ig.shape == (10, 12)
    assert np.all(np.isfinite(ig))

    if HAS_TORCH:
        ckpt = tmp_path / "binn_test.pt"
        clf.save_checkpoint(ckpt)
        assert ckpt.exists()
        reloaded = DeepArchaeogeneticBINNClassifier.load_checkpoint(ckpt)
        probs_reloaded = reloaded.predict_proba(X)[:, 1]
        np.testing.assert_allclose(probs_orig, probs_reloaded, atol=1e-6)
