"""Unit tests for PLINK .bed decoding and 4-panel strand/allele QC."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_pipeline_config
from src.io_plink import (
    classify_snp_allele_compatibility,
    decode_plink_bed_subset,
    locate_plink_datasets,
)


def test_decode_plink_bed_preserves_missing_nan(tmp_path: Path) -> None:
    """Verify 2-bit PLINK SNP-major decoding maps missing calls (0b01) to np.nan."""
    # 4 samples, 2 SNPs:
    # SNP 0: sample0=00(1.0), sample1=01(NaN), sample2=10(0.5), sample3=11(0.0)
    #   byte = 0b11_10_01_00 = 0xE4
    # SNP 1: sample0=11(0.0), sample1=10(0.5), sample2=01(NaN), sample3=00(1.0)
    #   byte = 0b00_01_10_11 = 0x1B
    bed_file = tmp_path / "mini.bed"
    bed_file.write_bytes(b"\x6c\x1b\x01" + bytes([0xE4, 0x1B]))

    G = decode_plink_bed_subset(
        bed_file,
        n_samples=4,
        snp_indices=np.array([0, 1]),
        sample_indices=np.array([0, 1, 2, 3]),
    )
    assert G.shape == (4, 2)
    assert G[0, 0] == 1.0
    assert np.isnan(G[1, 0]), "Missing genotype (0b01) should decode to np.nan"
    assert G[2, 0] == 0.5
    assert G[3, 0] == 0.0

    assert G[0, 1] == 0.0
    assert G[1, 1] == 0.5
    assert np.isnan(G[2, 1]), "Missing genotype (0b01) should decode to np.nan"
    assert G[3, 1] == 1.0


def test_strand_and_palindromic_allele_classification() -> None:
    """Verify exact_match, allele_swap, complement, palindromic, and incompatible detection."""
    a1_ref = np.array(["A", "A", "A", "A", "A", "C", "A", "0"])
    a2_ref = np.array(["G", "G", "G", "G", "T", "G", "G", "G"])
    a1_qry = np.array(["A", "G", "T", "C", "A", "G", "A", "A"])
    a2_qry = np.array(["G", "A", "C", "T", "T", "C", "C", "G"])

    cats, flips, pals, incs = classify_snp_allele_compatibility(a1_ref, a2_ref, a1_qry, a2_qry)
    expected_cats = [
        "exact_match",
        "allele_swap",
        "complement_match",
        "complement_swap",
        "palindromic_same_order",
        "palindromic_swapped",
        "incompatible",
        "incompatible",
    ]
    assert list(cats) == expected_cats
    assert list(flips) == [False, True, False, True, False, True, False, False]
    assert list(pals) == [False, False, False, False, True, True, False, False]
    assert list(incs) == [False, False, False, False, False, False, True, True]


def test_real_plink_files_detected_and_decodable() -> None:
    """Verify local PLINK datasets are located and decode to valid allele dosages."""
    cfg = load_pipeline_config(REPO_ROOT / "configs" / "pipeline_config.yaml", root_dir=REPO_ROOT)
    paths = locate_plink_datasets(cfg)
    for key in (
        "turkic_bed", "turkic_bim", "turkic_fam",
        "caucasus_bed", "caucasus_bim", "caucasus_fam",
        "afghan_bed", "afghan_bim", "afghan_fam",
        "khazar3_bed", "khazar3_bim", "khazar3_fam",
    ):
        assert paths[key].exists(), f"Missing expected PLINK file: {key}"

    fam_t = pd.read_csv(paths["turkic_fam"], sep=r"\s+", header=None)
    G_slice = decode_plink_bed_subset(
        paths["turkic_bed"],
        n_samples=len(fam_t),
        snp_indices=np.arange(25),
        sample_indices=np.arange(min(20, len(fam_t))),
    )
    assert G_slice.shape == (min(20, len(fam_t)), 25)
    valid_vals = G_slice[~np.isnan(G_slice)]
    assert set(np.unique(valid_vals).tolist()).issubset({0.0, 0.5, 1.0})
