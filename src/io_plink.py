"""PLINK binary (.bed/.bim/.fam) decoding, strand/allele QC, cohort splitting, and kinship audit.

Missing genotypes (PLINK 2-bit code 0b01) are decoded as np.nan.
Panel_Source batch IDs: 0 = turkic, 1 = caucasus, 2 = afghan, 3 = khazar3.
"""

from __future__ import annotations

import logging
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg

from .config import PipelineConfig, set_all_seeds
from .stats_utils import fit_column_medians, impute_with_medians, sha256_of_array

logger = logging.getLogger("TurkicArchaeogenetics")

COMPLEMENT_MAP: Dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}
PALINDROMIC_PAIRS = {frozenset(("A", "T")), frozenset(("C", "G"))}
TRANSVERSION_PAIRS = {
    frozenset(("A", "C")),
    frozenset(("G", "T")),
}


@dataclass
class QuadLayerGenomicData:
    ancient_centroid_names: List[str]
    ancient_centroid_legacy_aliases: List[str]
    ancient_signature_matrix: np.ndarray
    ancient_populations_df: pd.DataFrame
    G_clean_2400_all: np.ndarray
    chr_clean_2400: np.ndarray
    bp_clean_2400: np.ndarray
    p_steppe_ref_2400: np.ndarray
    p_outgroup_ref_2400: np.ndarray
    all_feature_names: List[str]
    neutral_feature_mask: np.ndarray
    hla_mhc_feature_mask: np.ndarray
    housekeeping_feature_mask: np.ndarray
    layer2_df: pd.DataFrame
    layer2_X_raw: np.ndarray
    layer3_df: pd.DataFrame
    layer3_X_raw: np.ndarray
    layer4_df: pd.DataFrame
    layer4_X_raw: np.ndarray
    # Dynamic metadata & QC audit fields
    n_layer0_outgroup: int = 0
    n_layer1_ref: int = 0
    n_shared_autosomal_snps: int = 0
    screen_clean_rsids: List[str] = field(default_factory=list)
    is_palindromic_clean: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    is_incompatible_clean: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    is_transversion_clean: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    is_exact_order_clean: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    strand_qc_summary: List[Dict[str, Any]] = field(default_factory=list)
    cryptic_relatedness_summary: Dict[str, Any] = field(default_factory=dict)
    missingness_summary: Dict[str, float] = field(default_factory=dict)
    split_sha256_manifest: Dict[str, str] = field(default_factory=dict)
    # Pre-oriented 2,400-SNP IBS inputs for nested fold-specific threshold fitting
    G_core_ibs_oriented: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    chr_ibs_2400: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    bp_ibs_2400: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    ssm_ibs_ref_2400: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    out_ibs_ref_2400: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))


def _locate_existing_file(
    rel_candidates: List[str], search_dirs: List[Path], label: str
) -> Path:
    """Locate an existing dataset file across data/raw/ and data/ without downloading."""
    for base in search_dirs:
        if not base.exists():
            continue
        for rel in rel_candidates:
            cand = base / rel
            if cand.exists():
                return cand
    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"Missing required PLINK asset ({label}: {rel_candidates}) in [{searched}]. "
        "Automatic downloads are disabled."
    )


def locate_plink_datasets(cfg: PipelineConfig) -> Dict[str, Path]:
    """Locate the 4 PLINK binary panels in data/raw/ or data/."""
    search_dirs: List[Path] = []
    for d in (cfg.paths.data_raw_dir, cfg.paths.data_fallback_dir):
        if d not in search_dirs:
            search_dirs.append(d)

    ds = cfg.plink_datasets
    resolved: Dict[str, Path] = {}
    for key in ("turkic", "caucasus", "afghan"):
        pref = ds[key]["prefix"]
        for ext in ("bed", "bim", "fam"):
            resolved[f"{key}_{ext}"] = _locate_existing_file(
                [f"{pref}.{ext}"], search_dirs, f"{key}.{ext}"
            )

    # Locate Khazar3 (already extracted directory preferred; non-destructive extraction fallback)
    k_cfg = ds["khazar3"]
    k_subdir = k_cfg["subdir"]
    k_prefix = k_cfg["prefix"]
    k_archive = k_cfg["archive"]

    khazar_bed: Optional[Path] = None
    for base in search_dirs:
        cand = base / k_subdir / f"{k_prefix}.bed"
        if cand.exists():
            khazar_bed = cand
            break
        if (base / k_subdir).exists():
            found = list((base / k_subdir).rglob("khazar3*.bed"))
            if found:
                khazar_bed = found[0]
                break

    if khazar_bed is None:
        for base in search_dirs:
            arc = base / k_archive
            if arc.exists():
                target_dir = base / k_subdir
                target_dir.mkdir(parents=True, exist_ok=True)
                with tarfile.open(arc, "r:bz2") as tar:
                    tar.extractall(path=target_dir)
                found = list(target_dir.rglob("khazar3*.bed"))
                if found:
                    khazar_bed = found[0]
                    break

    if khazar_bed is None:
        raise FileNotFoundError(
            f"Missing Khazar3 PLINK binary dataset ({k_subdir}/{k_prefix}.bed) in {search_dirs}."
        )

    khazar_bim = Path(str(khazar_bed)[:-4] + ".bim")
    khazar_fam = Path(str(khazar_bed)[:-4] + ".fam")
    if not (khazar_bim.exists() and khazar_fam.exists()):
        raise FileNotFoundError(f"Incomplete Khazar3 trio around {khazar_bed}.")

    resolved["khazar3_bed"] = khazar_bed
    resolved["khazar3_bim"] = khazar_bim
    resolved["khazar3_fam"] = khazar_fam

    logger.info(
        f"Located 4 PLINK panels on disk (search paths: {[str(d) for d in search_dirs]})."
    )
    return resolved


def decode_plink_bed_subset(
    bed_path: Path, n_samples: int, snp_indices: np.ndarray, sample_indices: np.ndarray
) -> np.ndarray:
    """Decode SNP-major PLINK .bed genotypes preserving missing genotypes as np.nan.

    PLINK 1.9 2-bit encoding (SNP-major mode, magic 0x6c 0x1b 0x01):
      00 -> homozygote A1/A1 -> 1.0
      01 -> missing genotype -> np.nan
      10 -> heterozygote A1/A2 -> 0.5
      11 -> homozygote A2/A2 -> 0.0
    """
    bytes_per_snp = (n_samples + 3) // 4
    n_snps = len(snp_indices)
    out = np.empty((len(sample_indices), n_snps), dtype=np.float32)

    lut = np.array([1.0, np.nan, 0.5, 0.0], dtype=np.float32)

    with open(bed_path, "rb") as f:
        magic = f.read(3)
        if magic != b"\x6c\x1b\x01":
            raise ValueError(f"Invalid PLINK .bed magic header in {bed_path}: {magic!r}")
        raw_bytes = np.frombuffer(f.read(), dtype=np.uint8)

    for j, s_idx in enumerate(snp_indices):
        start_b = int(s_idx) * bytes_per_snp
        snp_bytes = raw_bytes[start_b : start_b + bytes_per_snp]
        g0 = snp_bytes & 0x03
        g1 = (snp_bytes >> 2) & 0x03
        g2 = (snp_bytes >> 4) & 0x03
        g3 = (snp_bytes >> 6) & 0x03
        codes = np.empty(bytes_per_snp * 4, dtype=np.uint8)
        codes[0::4] = g0
        codes[1::4] = g1
        codes[2::4] = g2
        codes[3::4] = g3
        out[:, j] = lut[codes[:n_samples]][sample_indices]

    return out


def classify_snp_allele_compatibility(
    a1_ref: np.ndarray, a2_ref: np.ndarray, a1_qry: np.ndarray, a2_qry: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Audit strand and allele compatibility between reference and query panel .bim alleles.

    Returns:
      categories: str array of per-SNP classes in
        {'exact_match', 'allele_swap', 'complement_match', 'complement_swap',
         'palindromic_same_order', 'palindromic_swapped', 'incompatible'}
      needs_flip: bool array (True when dosage must be inverted via 1.0 - g)
      is_palindromic: bool array (True for A/T or C/G SNPs)
      is_incompatible: bool array (True when allele pairs cannot be reconciled)
    """
    n = len(a1_ref)
    categories = np.empty(n, dtype=object)
    needs_flip = np.zeros(n, dtype=bool)
    is_palindromic = np.zeros(n, dtype=bool)
    is_incompatible = np.zeros(n, dtype=bool)

    valid_bases = {"A", "C", "G", "T"}
    for i in range(n):
        r1 = str(a1_ref[i]).strip().upper()
        r2 = str(a2_ref[i]).strip().upper()
        q1 = str(a1_qry[i]).strip().upper()
        q2 = str(a2_qry[i]).strip().upper()

        if r1 not in valid_bases or r2 not in valid_bases or q1 not in valid_bases or q2 not in valid_bases:
            categories[i] = "incompatible"
            is_incompatible[i] = True
            continue

        pair_ref = frozenset((r1, r2))
        pal = pair_ref in PALINDROMIC_PAIRS
        is_palindromic[i] = pal

        if q1 == r1 and q2 == r2:
            categories[i] = "palindromic_same_order" if pal else "exact_match"
        elif q1 == r2 and q2 == r1:
            categories[i] = "palindromic_swapped" if pal else "allele_swap"
            needs_flip[i] = True
        else:
            cq1 = COMPLEMENT_MAP.get(q1, "?")
            cq2 = COMPLEMENT_MAP.get(q2, "?")
            if cq1 == r1 and cq2 == r2 and not pal:
                categories[i] = "complement_match"
            elif cq1 == r2 and cq2 == r1 and not pal:
                categories[i] = "complement_swap"
                needs_flip[i] = True
            else:
                categories[i] = "incompatible"
                is_incompatible[i] = True

    return categories, needs_flip, is_palindromic, is_incompatible


def parse_real_fam_entry(
    fam_id: str, prefix_map: Dict[str, Tuple[str, int, str, float, float]]
) -> Optional[Tuple[str, int, str, float, float]]:
    """Map a PLINK .fam family ID prefix to population metadata."""
    m = re.match(r"^[A-Za-z_]+", str(fam_id).strip())
    if not m:
        return None
    return prefix_map.get(m.group(0), None)


def compute_real_chromosomal_ibs_runs(
    G_clean: np.ndarray,
    chr_vec: np.ndarray,
    bp_vec: np.ndarray,
    steppe_ref_profile: np.ndarray,
    outgroup_ref_profile: np.ndarray,
    is_discovery_mask: np.ndarray,
    concordance_floor: float = 0.18,
    discovery_percentile: float = 90.0,
    bp_per_cm: float = 1.0e6,
    max_inter_snp_gap_bp: int = 3_000_000,
    min_snps_per_run: int = 3,
    max_tract_cm: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute contiguity-guarded within-chromosome Steppe IBS run sharing spans (1-2, 2-5, >5 cM).

    Runs are split whenever consecutive markers exceed max_inter_snp_gap_bp so spans cannot
    bridge centromeres or sparse marker deserts, and require at least min_snps_per_run hits.
    Missing genotypes (np.nan) are excluded from reference percentile thresholds.
    """
    n_ind = G_clean.shape[0]
    ibs_1_2 = np.zeros(n_ind, dtype=np.float64)
    ibs_2_5 = np.zeros(n_ind, dtype=np.float64)
    ibs_gt5 = np.zeros(n_ind, dtype=np.float64)

    steppe_spec = np.clip(steppe_ref_profile - outgroup_ref_profile, 0.0, 1.0)
    concordance = G_clean * steppe_spec[None, :]
    with np.errstate(all="ignore"):
        disc_thresh = np.nanpercentile(concordance[is_discovery_mask], discovery_percentile, axis=0)
    disc_thresh = np.where(np.isnan(disc_thresh), concordance_floor, disc_thresh)
    hits = (~np.isnan(concordance)) & (concordance >= np.maximum(disc_thresh[None, :], concordance_floor))

    for c_id in np.unique(chr_vec):
        c_mask = chr_vec == c_id
        if int(np.sum(c_mask)) < max(5, min_snps_per_run):
            continue
        bp_c = bp_vec[c_mask]
        hits_c = hits[:, c_mask]

        # Break chromosome into physically contiguous marker segments separated by gaps > max_inter_snp_gap_bp
        gap_breaks = np.where(np.diff(bp_c) > max_inter_snp_gap_bp)[0] + 1
        segments = np.split(np.arange(len(bp_c)), gap_breaks)

        for seg in segments:
            if len(seg) < min_snps_per_run:
                continue
            bp_s = bp_c[seg]
            hits_s = hits_c[:, seg]
            for i in range(n_ind):
                h_row = hits_s[i]
                if not np.any(h_row):
                    continue
                padded = np.concatenate([[False], h_row, [False]])
                starts = np.where(padded[1:] & (~padded[:-1]))[0]
                ends = np.where((~padded[1:]) & padded[:-1])[0] - 1
                for s_idx, e_idx in zip(starts, ends):
                    if (e_idx - s_idx + 1) < min_snps_per_run:
                        continue
                    span_cm = float(bp_s[e_idx] - bp_s[s_idx]) / bp_per_cm
                    if 1.0 <= span_cm < 2.0:
                        ibs_1_2[i] += span_cm
                    elif 2.0 <= span_cm < 5.0:
                        ibs_2_5[i] += span_cm
                    elif span_cm >= 5.0:
                        ibs_gt5[i] += min(span_cm, max_tract_cm)

    return ibs_1_2, ibs_2_5, ibs_gt5


def audit_cross_split_cryptic_relatedness(
    G_core_clean: np.ndarray,
    df_core: pd.DataFrame,
    l2_idx: np.ndarray,
    l3_idx: np.ndarray,
    l4_idx: np.ndarray,
    out_table_path: Path,
) -> Dict[str, Any]:
    """Compute pairwise genome-wide IBS and KING-robust kinship between Discovery and Holdout."""
    G_disc = G_core_clean[l2_idx].astype(np.float64)
    hold_idx = np.concatenate([l3_idx, l4_idx])
    G_hold = G_core_clean[hold_idx].astype(np.float64)

    # Genotype states: 1.0 -> 2 copies A1, 0.5 -> het, 0.0 -> 0 copies
    obs_d = (~np.isnan(G_disc)).astype(np.float64)
    obs_h = (~np.isnan(G_hold)).astype(np.float64)

    het_d = ((~np.isnan(G_disc)) & (np.abs(G_disc - 0.5) < 0.05)).astype(np.float64)
    het_h = ((~np.isnan(G_hold)) & (np.abs(G_hold - 0.5) < 0.05)).astype(np.float64)

    hom2_d = ((~np.isnan(G_disc)) & (G_disc > 0.9)).astype(np.float64)
    hom0_d = ((~np.isnan(G_disc)) & (G_disc < 0.1)).astype(np.float64)
    hom2_h = ((~np.isnan(G_hold)) & (G_hold > 0.9)).astype(np.float64)
    hom0_h = ((~np.isnan(G_hold)) & (G_hold < 0.1)).astype(np.float64)

    # Cross-split matrices of shape (N_holdout, N_discovery)
    n_obs = obs_h @ obs_d.T
    n_11 = het_h @ het_d.T
    n_02 = (hom2_h @ hom0_d.T) + (hom0_h @ hom2_d.T)
    n_het_h_joint = het_h @ obs_d.T
    n_het_d_joint = obs_h @ het_d.T

    # Mean IBS: |G_h - G_d| = 1.0 for opposite homozygotes (n_02), 0.5 for het-vs-hom, 0 otherwise
    n_het_hom = n_het_h_joint + n_het_d_joint - 2.0 * n_11
    ibs_mat = 1.0 - (n_02 + 0.5 * n_het_hom) / np.maximum(n_obs, 1.0)

    # KING-robust kinship coefficient (Manichaikul et al. 2010, Eq. 11)
    min_het = np.maximum(np.minimum(n_het_h_joint, n_het_d_joint), 1.0)
    kinship_mat = (n_11 - 2.0 * n_02) / (2.0 * min_het) + 0.5 - (n_het_h_joint + n_het_d_joint) / (4.0 * min_het)

    max_kin_per_hold = np.max(kinship_mat, axis=1)
    argmax_kin = np.argmax(kinship_mat, axis=1)
    max_ibs_per_hold = np.max(ibs_mat, axis=1)

    # Standard KING relatedness thresholds (Manichaikul et al., 2010):
    # Duplicate/MZ: > 0.354 | 1st-degree: [0.177, 0.354] | 2nd-degree: [0.0884, 0.177) | 3rd-degree: [0.0442, 0.0884)
    n_dup = int(np.sum(kinship_mat >= 0.354))
    n_deg1 = int(np.sum((kinship_mat >= 0.177) & (kinship_mat < 0.354)))
    n_deg2 = int(np.sum((kinship_mat >= 0.0884) & (kinship_mat < 0.177)))
    n_deg3 = int(np.sum((kinship_mat >= 0.0442) & (kinship_mat < 0.0884)))

    hold_rows: List[Dict[str, Any]] = []
    n_l3 = len(l3_idx)
    for idx_h, core_h in enumerate(hold_idx):
        best_d_local = int(argmax_kin[idx_h])
        core_d = int(l2_idx[best_d_local])
        kin_val = float(max_kin_per_hold[idx_h])
        ibs_val = float(ibs_mat[idx_h, best_d_local])
        if kin_val >= 0.354:
            rel_class = "Duplicate_or_MZ"
        elif kin_val >= 0.177:
            rel_class = "1st_Degree"
        elif kin_val >= 0.0884:
            rel_class = "2nd_Degree"
        elif kin_val >= 0.0442:
            rel_class = "3rd_Degree"
        else:
            rel_class = "Unrelated"

        hold_rows.append(
            {
                "Holdout_Layer": "Layer3_Val1" if idx_h < n_l3 else "Layer4_Val2",
                "Holdout_Fam_ID": str(df_core.loc[core_h, "Fam_ID"]),
                "Holdout_Sample_ID": str(df_core.loc[core_h, "Sample_ID"]),
                "Holdout_Pop": str(df_core.loc[core_h, "Nominal_Pop"]),
                "Closest_Discovery_Fam_ID": str(df_core.loc[core_d, "Fam_ID"]),
                "Closest_Discovery_Pop": str(df_core.loc[core_d, "Nominal_Pop"]),
                "Max_KING_Kinship": kin_val,
                "Paired_IBS_Mean": ibs_val,
                "Max_IBS_Any_Discovery": float(max_ibs_per_hold[idx_h]),
                "Relatedness_Class": rel_class,
                "Holdout_Core_Row_Index": int(core_h),
            }
        )

    rel_df = pd.DataFrame(hold_rows).sort_values("Max_KING_Kinship", ascending=False)
    rel_df.to_csv(out_table_path, sep="\t", index=False)

    n_hold_ge_2nd = int(np.sum(max_kin_per_hold >= 0.0884))
    n_hold_ge_3rd = int(np.sum(max_kin_per_hold >= 0.0442))
    summary = {
        "n_discovery": int(len(l2_idx)),
        "n_holdout_total": int(len(hold_idx)),
        "n_cross_split_pairs": int(len(l2_idx) * len(hold_idx)),
        "max_cross_split_kinship": float(np.max(kinship_mat)),
        "median_max_holdout_kinship": float(np.median(max_kin_per_hold)),
        "max_cross_split_ibs": float(np.max(ibs_mat)),
        "median_max_holdout_ibs": float(np.median(max_ibs_per_hold)),
        "pairs_duplicate_or_mz_ge_0.354": n_dup,
        "pairs_1st_degree_0.177_0.354": n_deg1,
        "pairs_2nd_degree_0.0884_0.177": n_deg2,
        "pairs_3rd_degree_0.0442_0.0884": n_deg3,
        "holdout_samples_with_ge_2nd_deg_discovery_relative": n_hold_ge_2nd,
        "holdout_samples_with_ge_3rd_deg_discovery_relative": n_hold_ge_3rd,
        "related_ge_2nd_core_indices": rel_df.loc[
            rel_df["Max_KING_Kinship"] >= 0.0884, "Holdout_Core_Row_Index"
        ].astype(int).tolist(),
        "related_ge_3rd_core_indices": rel_df.loc[
            rel_df["Max_KING_Kinship"] >= 0.0442, "Holdout_Core_Row_Index"
        ].astype(int).tolist(),
    }

    logger.info(
        f"Cryptic relatedness ({summary['n_cross_split_pairs']:,} Discovery-vs-Holdout pairs): "
        f"dup/MZ={n_dup}, 1st-deg={n_deg1}, 2nd-deg={n_deg2}, 3rd-deg={n_deg3} | "
        f"max KING kinship={summary['max_cross_split_kinship']:.4f}, max IBS={summary['max_cross_split_ibs']:.4f}"
    )
    return summary


def build_or_ingest_quad_layer_cohorts(cfg: PipelineConfig) -> QuadLayerGenomicData:
    """Load the 4 PLINK panels, run strand and kinship QC, and build cohort splits."""
    set_all_seeds(cfg.global_seed)
    logger.info("Loading multi-cohort PLINK binary genotypes...")

    cfg.paths.ensure_output_dirs()
    paths = locate_plink_datasets(cfg)
    prefix_map = cfg.real_fam_prefix_map
    gm_cfg = cfg.genomic_masking
    ds_cfg = cfg.plink_datasets

    bim_cols = ["Chr", "SNP_ID", "cM", "BP", "A1", "A2"]
    fam_cols = ["Fam_ID", "Sample_ID", "P", "M", "Sex", "Pheno"]

    bim_turkic = pd.read_csv(paths["turkic_bim"], sep=r"\s+", header=None, names=bim_cols)
    bim_cauc = pd.read_csv(paths["caucasus_bim"], sep=r"\s+", header=None, names=bim_cols)
    bim_afgh = pd.read_csv(paths["afghan_bim"], sep=r"\s+", header=None, names=bim_cols)
    bim_khaz = pd.read_csv(paths["khazar3_bim"], sep=r"\s+", header=None, names=bim_cols)

    fam_turkic = pd.read_csv(paths["turkic_fam"], sep=r"\s+", header=None, names=fam_cols)
    fam_cauc = pd.read_csv(paths["caucasus_fam"], sep=r"\s+", header=None, names=fam_cols)
    fam_afgh = pd.read_csv(paths["afghan_fam"], sep=r"\s+", header=None, names=fam_cols)
    fam_khaz = pd.read_csv(paths["khazar3_fam"], sep=r"\s+", header=None, names=fam_cols)

    common_snps = (
        set(bim_turkic["SNP_ID"].astype(str))
        & set(bim_cauc["SNP_ID"].astype(str))
        & set(bim_afgh["SNP_ID"].astype(str))
        & set(bim_khaz["SNP_ID"].astype(str))
    )

    bim_t_sub = bim_turkic[bim_turkic["SNP_ID"].astype(str).isin(common_snps)].drop_duplicates("SNP_ID").copy()
    bim_t_sub["Chr_num"] = pd.to_numeric(bim_t_sub["Chr"], errors="coerce").fillna(0).astype(int)
    bim_t_sub["BP_num"] = pd.to_numeric(bim_t_sub["BP"], errors="coerce").fillna(0).astype(int)
    bim_t_sub = bim_t_sub[
        (bim_t_sub["Chr_num"] >= int(gm_cfg["autosome_min"]))
        & (bim_t_sub["Chr_num"] <= int(gm_cfg["autosome_max"]))
    ].sort_values(["Chr_num", "BP_num"])

    cauc_map = {s: idx for idx, s in enumerate(bim_cauc["SNP_ID"].astype(str))}
    afgh_map = {s: idx for idx, s in enumerate(bim_afgh["SNP_ID"].astype(str))}
    khaz_map = {s: idx for idx, s in enumerate(bim_khaz["SNP_ID"].astype(str))}
    shared_rsids = bim_t_sub["SNP_ID"].astype(str).tolist()

    idx_t_all = bim_t_sub.index.to_numpy(dtype=int)
    idx_c_all = np.array([cauc_map[s] for s in shared_rsids], dtype=int)
    idx_a_all = np.array([afgh_map[s] for s in shared_rsids], dtype=int)
    idx_k_all = np.array([khaz_map[s] for s in shared_rsids], dtype=int)

    # Cross-panel strand and palindromic allele audit
    a1_t = bim_t_sub["A1"].astype(str).to_numpy()
    a2_t = bim_t_sub["A2"].astype(str).to_numpy()

    cat_c, flip_c_all, pal_c, inc_c = classify_snp_allele_compatibility(
        a1_t, a2_t, bim_cauc.iloc[idx_c_all]["A1"].to_numpy(), bim_cauc.iloc[idx_c_all]["A2"].to_numpy()
    )
    cat_a, flip_a_all, pal_a, inc_a = classify_snp_allele_compatibility(
        a1_t, a2_t, bim_afgh.iloc[idx_a_all]["A1"].to_numpy(), bim_afgh.iloc[idx_a_all]["A2"].to_numpy()
    )
    cat_k, flip_k_all, pal_k, inc_k = classify_snp_allele_compatibility(
        a1_t, a2_t, bim_khaz.iloc[idx_k_all]["A1"].to_numpy(), bim_khaz.iloc[idx_k_all]["A2"].to_numpy()
    )

    is_palindromic_all = pal_c | pal_a | pal_k
    is_incompatible_all = inc_c | inc_a | inc_k
    is_transversion_all = np.array(
        [frozenset((str(r1).upper(), str(r2).upper())) in TRANSVERSION_PAIRS for r1, r2 in zip(a1_t, a2_t)],
        dtype=bool,
    )
    is_exact_order_all = (cat_c == "exact_match") & (cat_a == "exact_match") & (cat_k == "exact_match")

    qc_rows: List[Dict[str, Any]] = []
    for panel_name, cats in [("caucasus", cat_c), ("afghan", cat_a), ("khazar3", cat_k)]:
        vc = pd.Series(cats).value_counts().to_dict()
        qc_rows.append(
            {
                "Panel_vs_TurkicRef": panel_name,
                "Total_Shared_Autosomal_SNPs": int(len(shared_rsids)),
                "Exact_Match": int(vc.get("exact_match", 0)),
                "Allele_Swap_Flipped": int(vc.get("allele_swap", 0)),
                "Complement_Match": int(vc.get("complement_match", 0)),
                "Complement_Swap_Flipped": int(vc.get("complement_swap", 0)),
                "Palindromic_Same_Order": int(vc.get("palindromic_same_order", 0)),
                "Palindromic_Swapped": int(vc.get("palindromic_swapped", 0)),
                "Incompatible_Alleles": int(vc.get("incompatible", 0)),
            }
        )
    qc_rows.append(
        {
            "Panel_vs_TurkicRef": "ALL_4_PANELS_INTERSECTION",
            "Total_Shared_Autosomal_SNPs": int(len(shared_rsids)),
            "Exact_Match": int(np.sum(is_exact_order_all)),
            "Allele_Swap_Flipped": int(np.sum((~is_exact_order_all) & (~is_palindromic_all) & (~is_incompatible_all))),
            "Complement_Match": int(np.sum((cat_c == "complement_match") | (cat_a == "complement_match") | (cat_k == "complement_match"))),
            "Complement_Swap_Flipped": int(np.sum((cat_c == "complement_swap") | (cat_a == "complement_swap") | (cat_k == "complement_swap"))),
            "Palindromic_Same_Order": int(np.sum(is_palindromic_all)),
            "Palindromic_Swapped": int(np.sum((cat_c == "palindromic_swapped") | (cat_a == "palindromic_swapped") | (cat_k == "palindromic_swapped"))),
            "Incompatible_Alleles": int(np.sum(is_incompatible_all)),
        }
    )
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(cfg.paths.results_tables_dir / "qc_snp_strand_audit.tsv", sep="\t", index=False)
    qc_df.to_csv(cfg.paths.data_processed_dir / "qc_snp_strand_audit.tsv", sep="\t", index=False)

    logger.info(
        f"Strand QC: {len(shared_rsids):,} shared autosomal SNPs | "
        f"palindromic A/T & C/G={int(np.sum(is_palindromic_all))} | "
        f"incompatible={int(np.sum(is_incompatible_all))} | "
        f"exact-order={int(np.sum(is_exact_order_all)):,} | "
        f"transversions={int(np.sum(is_transversion_all)):,}"
    )

    chr_shared = bim_t_sub["Chr_num"].to_numpy(dtype=int)
    bp_shared = bim_t_sub["BP_num"].to_numpy(dtype=int)

    mhc_cfg = gm_cfg["mhc_region"]
    is_mhc = (
        (chr_shared == int(mhc_cfg["chr"]))
        & (bp_shared >= int(mhc_cfg["start_bp"]))
        & (bp_shared <= int(mhc_cfg["end_bp"]))
    )
    is_inv = np.zeros_like(is_mhc, dtype=bool)
    for inv in gm_cfg["inversions"]:
        is_inv |= (
            (chr_shared == int(inv["chr"]))
            & (bp_shared >= int(inv["start_bp"]))
            & (bp_shared <= int(inv["end_bp"]))
        )

    clean_pool_pos = np.where((~is_mhc) & (~is_inv) & (~is_incompatible_all))[0]
    mhc_pool_pos = np.where((is_mhc | is_inv) & (~is_incompatible_all))[0]

    n_screen_clean = int(gm_cfg["n_screen_clean"])
    n_screen_mhc = min(len(mhc_pool_pos), int(gm_cfg["n_screen_mhc"]))
    screen_clean_pos = clean_pool_pos[np.linspace(0, len(clean_pool_pos) - 1, n_screen_clean, dtype=int)]
    screen_mhc_pos = mhc_pool_pos[np.linspace(0, len(mhc_pool_pos) - 1, n_screen_mhc, dtype=int)]

    # Decode PLINK .bed matrices preserving missing calls as np.nan
    G_t_clean = decode_plink_bed_subset(
        paths["turkic_bed"], len(fam_turkic), idx_t_all[screen_clean_pos], np.arange(len(fam_turkic))
    )
    G_c_clean = decode_plink_bed_subset(
        paths["caucasus_bed"], len(fam_cauc), idx_c_all[screen_clean_pos], np.arange(len(fam_cauc))
    )
    G_a_clean = decode_plink_bed_subset(
        paths["afghan_bed"], len(fam_afgh), idx_a_all[screen_clean_pos], np.arange(len(fam_afgh))
    )
    G_c_clean[:, flip_c_all[screen_clean_pos]] = 1.0 - G_c_clean[:, flip_c_all[screen_clean_pos]]
    G_a_clean[:, flip_a_all[screen_clean_pos]] = 1.0 - G_a_clean[:, flip_a_all[screen_clean_pos]]

    G_t_mhc = decode_plink_bed_subset(
        paths["turkic_bed"], len(fam_turkic), idx_t_all[screen_mhc_pos], np.arange(len(fam_turkic))
    )
    G_c_mhc = decode_plink_bed_subset(
        paths["caucasus_bed"], len(fam_cauc), idx_c_all[screen_mhc_pos], np.arange(len(fam_cauc))
    )
    G_a_mhc = decode_plink_bed_subset(
        paths["afghan_bed"], len(fam_afgh), idx_a_all[screen_mhc_pos], np.arange(len(fam_afgh))
    )
    G_c_mhc[:, flip_c_all[screen_mhc_pos]] = 1.0 - G_c_mhc[:, flip_c_all[screen_mhc_pos]]
    G_a_mhc[:, flip_a_all[screen_mhc_pos]] = 1.0 - G_a_mhc[:, flip_a_all[screen_mhc_pos]]

    # Assign distinct panel source indicators (0=turkic, 1=caucasus, 2=afghan, 3=khazar3)
    fam_turkic["Panel_Source"] = int(ds_cfg["turkic"]["panel_source"])
    fam_cauc["Panel_Source"] = int(ds_cfg["caucasus"]["panel_source"])
    fam_afgh["Panel_Source"] = int(ds_cfg["afghan"]["panel_source"])

    existing_ids = (
        set(fam_turkic["Fam_ID"].astype(str).str.lower())
        | set(fam_cauc["Fam_ID"].astype(str).str.lower())
        | set(fam_afgh["Fam_ID"].astype(str).str.lower())
    )
    overlap_prefs = set(ds_cfg["khazar3_overlap_prefixes"])
    khaz_keep_rows: List[int] = []
    for r_i, fid in enumerate(fam_khaz["Fam_ID"].astype(str)):
        if fid.lower() in existing_ids:
            continue
        m_pref = re.match(r"^[A-Za-z_]+", fid.strip())
        pref_s = m_pref.group(0) if m_pref else ""
        if pref_s in overlap_prefs:
            continue
        if parse_real_fam_entry(fid, prefix_map) is not None:
            khaz_keep_rows.append(r_i)
            existing_ids.add(fid.lower())

    khaz_keep_arr = np.array(khaz_keep_rows, dtype=int)
    G_k_clean = decode_plink_bed_subset(
        paths["khazar3_bed"], len(fam_khaz), idx_k_all[screen_clean_pos], khaz_keep_arr
    )
    G_k_mhc = decode_plink_bed_subset(
        paths["khazar3_bed"], len(fam_khaz), idx_k_all[screen_mhc_pos], khaz_keep_arr
    )
    G_k_clean[:, flip_k_all[screen_clean_pos]] = 1.0 - G_k_clean[:, flip_k_all[screen_clean_pos]]
    G_k_mhc[:, flip_k_all[screen_mhc_pos]] = 1.0 - G_k_mhc[:, flip_k_all[screen_mhc_pos]]

    fam_k_sub = fam_khaz.iloc[khaz_keep_arr].copy().reset_index(drop=True)
    fam_k_sub["Panel_Source"] = int(ds_cfg["khazar3"]["panel_source"])

    G_all_clean = np.vstack([G_t_clean, G_c_clean, G_a_clean, G_k_clean])
    G_all_mhc = np.vstack([G_t_mhc, G_c_mhc, G_a_mhc, G_k_mhc])
    fam_all = pd.concat([fam_turkic, fam_cauc, fam_afgh, fam_k_sub], ignore_index=True)

    parsed_meta = [parse_real_fam_entry(fid, prefix_map) for fid in fam_all["Fam_ID"].astype(str)]
    valid_mask = np.array([m is not None for m in parsed_meta], dtype=bool)
    fam_all = fam_all.loc[valid_mask].reset_index(drop=True)
    G_all_clean = G_all_clean[valid_mask]
    G_all_mhc = G_all_mhc[valid_mask]
    parsed_valid = [m for m in parsed_meta if m is not None]

    fam_all["Nominal_Pop"] = [m[0] for m in parsed_valid]
    fam_all["Primary_Ethno_Label"] = [int(m[1]) for m in parsed_valid]
    fam_all["Region"] = [m[2] for m in parsed_valid]
    fam_all["Latitude"] = [float(m[3]) for m in parsed_valid]
    fam_all["Longitude"] = [float(m[4]) for m in parsed_valid]

    is_layer0_outgroup = (fam_all["Region"] == "Layer0_African_Outgroup").to_numpy()
    is_layer1_ref = (fam_all["Region"] == "Layer1_Steppe_Siberia_Ref").to_numpy()
    n_layer0 = int(np.sum(is_layer0_outgroup))
    n_layer1 = int(np.sum(is_layer1_ref))

    G_layer0_outgroup_clean = G_all_clean[is_layer0_outgroup]
    G_layer1_ref_clean = G_all_clean[is_layer1_ref]

    core_mask = (~is_layer0_outgroup) & (~is_layer1_ref)
    df_core = fam_all.loc[core_mask].copy().reset_index(drop=True)
    G_core_clean = G_all_clean[core_mask]
    G_core_mhc = G_all_mhc[core_mask]
    n_core = len(df_core)

    miss_summary = {
        "clean_18k_missing_rate_pct": float(100.0 * np.mean(np.isnan(G_core_clean))),
        "mhc_300_missing_rate_pct": float(100.0 * np.mean(np.isnan(G_core_mhc))),
        "layer0_missing_rate_pct": float(100.0 * np.mean(np.isnan(G_layer0_outgroup_clean))),
        "layer1_missing_rate_pct": float(100.0 * np.mean(np.isnan(G_layer1_ref_clean))),
    }
    panel_counts = df_core["Panel_Source"].value_counts().sort_index().to_dict()

    logger.info(
        f"Parsed .fam cohorts: Layer 0 African outgroup N={n_layer0} | "
        f"Layer 1 East Steppe/Siberia ref N={n_layer1} | "
        f"Core Eurasian N={n_core} across {df_core['Nominal_Pop'].nunique()} populations "
        f"(Turkic={int(df_core['Primary_Ethno_Label'].sum())}, "
        f"Non-Turkic={int((df_core['Primary_Ethno_Label'] == 0).sum())}) | "
        f"Total N={n_layer0 + n_layer1 + n_core} | Panel_Source={panel_counts} | "
        f"missingness={miss_summary['clean_18k_missing_rate_pct']:.3f}%"
    )

    # Deterministic population-stratified 3:1:1 cohort splitting (Layer 2 / Layer 3 / Layer 4)
    l2_indices: List[int] = []
    l3_indices: List[int] = []
    l4_indices: List[int] = []
    for _, grp in df_core.groupby("Nominal_Pop", sort=False):
        g_idx = grp.index.to_numpy(dtype=int)
        for pos_i, row_idx in enumerate(g_idx):
            rem = pos_i % 5
            if rem < 3:
                l2_indices.append(int(row_idx))
            elif rem == 3:
                l3_indices.append(int(row_idx))
            else:
                l4_indices.append(int(row_idx))

    l2_idx = np.array(sorted(l2_indices), dtype=int)
    l3_idx = np.array(sorted(l3_indices), dtype=int)
    l4_idx = np.array(sorted(l4_indices), dtype=int)

    s2, s3, s4 = set(l2_idx.tolist()), set(l3_idx.tolist()), set(l4_idx.tolist())
    assert s2.isdisjoint(s3) and s2.isdisjoint(s4) and s3.isdisjoint(s4), "Cohort split overlap detected"

    split_sha256_manifest = {
        "layer2_discovery_indices_sha256": sha256_of_array(l2_idx),
        "layer3_val1_indices_sha256": sha256_of_array(l3_idx),
        "layer4_val2_indices_sha256": sha256_of_array(l4_idx),
    }

    is_discovery_core = np.zeros(n_core, dtype=bool)
    is_discovery_core[l2_idx] = True

    # Cross-split cryptic relatedness audit between Discovery and Holdout
    cryptic_summary = audit_cross_split_cryptic_relatedness(
        G_core_clean,
        df_core,
        l2_idx,
        l3_idx,
        l4_idx,
        cfg.paths.results_tables_dir / "supp_sensitivity_cryptic_relatedness_ibs.tsv",
    )

    # Reference allele frequencies using nanmean across non-missing calls
    with np.errstate(all="ignore"):
        p_steppe_ref_all = np.nanmean(G_layer1_ref_clean, axis=0)
        p_outgroup_ref_all = np.nanmean(G_layer0_outgroup_clean, axis=0)
    p_steppe_ref_all = np.where(np.isnan(p_steppe_ref_all), 0.5, p_steppe_ref_all)
    p_outgroup_ref_all = np.where(np.isnan(p_outgroup_ref_all), 0.5, p_outgroup_ref_all)

    # Unsupervised AIM and housekeeping SNP ranking on Discovery samples only
    G_disc = G_core_clean[l2_idx]
    disc_medians = fit_column_medians(G_disc, fallback=0.5)
    G_disc_imp = impute_with_medians(G_disc, disc_medians)

    ext_ref_diff = p_steppe_ref_all - p_outgroup_ref_all
    unsupervised_disc_sd = np.std(G_disc_imp, axis=0)
    G_disc_centered = G_disc_imp - np.mean(G_disc_imp, axis=0, keepdims=True)
    _, _, vt_pc = linalg.svd(G_disc_centered, full_matrices=False)
    pc1_loadings = np.abs(vt_pc[0])

    unsupervised_aim_score = (
        np.abs(ext_ref_diff)
        * (0.5 + pc1_loadings / (np.max(pc1_loadings) + 1e-8))
        * unsupervised_disc_sd
    )
    unsupervised_hk_score = np.abs(ext_ref_diff) + pc1_loadings

    order_aim_pos = np.argsort(unsupervised_aim_score)[::-1]
    order_hk = np.argsort(unsupervised_hk_score)

    chr_clean_all = chr_shared[screen_clean_pos]
    bp_clean_all = bp_shared[screen_clean_pos]

    n_neutral = int(gm_cfg["n_neutral_windows"])
    n_hla_masked = int(gm_cfg["n_hla_windows"])
    n_housekeeping = int(gm_cfg["n_housekeeping_windows"])
    p_total = n_neutral + n_hla_masked + n_housekeeping

    # Within-individual window aggregation via nanmean (preserves NaN if entire window missing;
    # never borrows across individuals before splitting)
    top_aim_loc = np.sort(order_aim_pos[: int(gm_cfg["n_top_aim_snps"])])
    win_splits_neutral = np.array_split(top_aim_loc, n_neutral)
    with np.errstate(all="ignore"):
        G_win_neutral_raw = np.column_stack(
            [np.nanmean(G_core_clean[:, sp], axis=1) for sp in win_splits_neutral]
        )
        G_l1_win_neutral = np.column_stack(
            [np.nanmean(G_layer1_ref_clean[:, sp], axis=1) for sp in win_splits_neutral]
        )

    bot_hk_loc = np.sort(order_hk[: int(gm_cfg["n_bot_hk_snps"])])
    win_splits_hk = np.array_split(bot_hk_loc, n_housekeeping)
    with np.errstate(all="ignore"):
        G_win_hk_raw = np.column_stack(
            [np.nanmean(G_core_clean[:, sp], axis=1) for sp in win_splits_hk]
        )

    win_splits_mhc = np.array_split(np.arange(G_core_mhc.shape[1]), n_hla_masked)
    with np.errstate(all="ignore"):
        G_win_mhc_raw = np.column_stack(
            [np.nanmean(G_core_mhc[:, sp], axis=1) for sp in win_splits_mhc]
        )

    neutral_lead_pos = [screen_clean_pos[sp[0]] for sp in win_splits_neutral]
    hla_lead_pos = [screen_mhc_pos[sp[0]] for sp in win_splits_mhc]
    hk_lead_pos = [screen_clean_pos[sp[0]] for sp in win_splits_hk]

    neutral_names = [f"Chr{chr_shared[p]:02d}_{shared_rsids[p]}" for p in neutral_lead_pos]
    hla_masked_names = [f"MHC_Chr{chr_shared[p]:02d}_{shared_rsids[p]}" for p in hla_lead_pos]
    housekeeping_names = [f"HK_Chr{chr_shared[p]:02d}_{shared_rsids[p]}" for p in hk_lead_pos]
    all_feature_names = neutral_names + hla_masked_names + housekeeping_names

    neutral_mask = np.zeros(p_total, dtype=bool)
    neutral_mask[:n_neutral] = True
    hla_mask = np.zeros(p_total, dtype=bool)
    hla_mask[n_neutral : n_neutral + n_hla_masked] = True
    hk_mask = np.zeros(p_total, dtype=bool)
    hk_mask[n_neutral + n_hla_masked :] = True

    # 5-Pole Reference Signature Matrix S_empirical (Layer 1 + Discovery-only poles)
    poles_cfg = cfg.stage3["reference_poles"]
    ancient_centroid_names = [str(p["name"]) for p in poles_cfg]
    ancient_centroid_legacy_aliases = [str(p["legacy_alias"]) for p in poles_cfg]
    df_l2_meta = df_core.iloc[l2_idx]
    G_l2_win = G_win_neutral_raw[l2_idx]

    pole_vectors: List[np.ndarray] = []
    pop_desc_rows: List[Dict[str, str]] = []
    for p_entry in poles_cfg:
        if p_entry["source_layer"] == "layer1":
            with np.errstate(all="ignore"):
                vec = np.nanmean(G_l1_win_neutral, axis=0)
            src_desc = f"{p_entry['description']} (N={n_layer1})"
        else:
            p_mask = df_l2_meta["Nominal_Pop"].isin(p_entry["populations"]).to_numpy()
            with np.errstate(all="ignore"):
                vec = np.nanmean(G_l2_win[p_mask], axis=0)
            src_desc = str(p_entry["description"])
        pole_vectors.append(np.where(np.isnan(vec), 0.5, vec))
        pop_desc_rows.append(
            {"Reference_Pole": str(p_entry["name"]), "Source_Populations": src_desc}
        )

    S_empirical = np.column_stack(pole_vectors)

    # Within-chromosome Steppe IBS run spectra (using top 2,400 Discovery-ranked SNPs)
    top_ibs_loc = np.sort(order_aim_pos[: int(gm_cfg["n_top_ibs_snps"])])
    G_core_ibs_oriented = np.where(
        ext_ref_diff[top_ibs_loc][None, :] >= 0.0,
        G_core_clean[:, top_ibs_loc],
        1.0 - G_core_clean[:, top_ibs_loc],
    )
    ssm_ibs_ref = np.where(
        ext_ref_diff[top_ibs_loc] >= 0.0,
        p_steppe_ref_all[top_ibs_loc],
        1.0 - p_steppe_ref_all[top_ibs_loc],
    )
    out_ibs_ref = np.where(
        ext_ref_diff[top_ibs_loc] >= 0.0,
        p_outgroup_ref_all[top_ibs_loc],
        1.0 - p_outgroup_ref_all[top_ibs_loc],
    )

    ibs_1_2, ibs_2_5, ibs_gt5 = compute_real_chromosomal_ibs_runs(
        G_core_ibs_oriented,
        chr_clean_all[top_ibs_loc],
        bp_clean_all[top_ibs_loc],
        ssm_ibs_ref,
        out_ibs_ref,
        is_discovery_core,
        concordance_floor=float(gm_cfg["ibs_concordance_floor"]),
        discovery_percentile=float(gm_cfg["ibs_discovery_percentile"]),
        bp_per_cm=float(gm_cfg["ibs_bp_per_cm"]),
        max_inter_snp_gap_bp=int(gm_cfg.get("ibs_max_inter_snp_gap_bp", 3_000_000)),
        min_snps_per_run=int(gm_cfg.get("ibs_min_snps_per_run", 3)),
        max_tract_cm=float(gm_cfg["ibs_max_tract_cm"]),
    )

    df_core["Batch_ID"] = df_core["Panel_Source"].astype(int)
    df_core["Nominal_Admin_Label"] = df_core["Primary_Ethno_Label"].astype(int)
    df_core["Purified_Ethno_Label"] = df_core["Primary_Ethno_Label"].astype(int)
    df_core["IBD_1_to_2cM"] = ibs_1_2
    df_core["IBD_2_to_5cM"] = ibs_2_5
    df_core["IBD_gt_5cM"] = ibs_gt5
    df_core["IBD_Total_Steppe_cM"] = ibs_1_2 + ibs_2_5 + ibs_gt5

    X_real_all = np.hstack([G_win_neutral_raw, G_win_mhc_raw, G_win_hk_raw]).astype(np.float64)

    layer2_df = df_core.iloc[l2_idx].copy().reset_index(drop=True)
    layer2_df["Cohort_Layer"] = "Layer2_Discovery_Split"
    layer2_df["Core_Row_Index"] = l2_idx
    layer2_X = X_real_all[l2_idx]

    layer3_df = df_core.iloc[l3_idx].copy().reset_index(drop=True)
    layer3_df["Cohort_Layer"] = "Layer3_Holdout_Split1"
    layer3_df["Core_Row_Index"] = l3_idx
    layer3_X = X_real_all[l3_idx]

    layer4_df = df_core.iloc[l4_idx].copy().reset_index(drop=True)
    layer4_df["Cohort_Layer"] = "Layer4_Holdout_Split2"
    layer4_df["Core_Row_Index"] = l4_idx
    layer4_X = X_real_all[l4_idx]

    ancient_populations_df = pd.DataFrame(pop_desc_rows)

    proc_dir = cfg.paths.data_processed_dir
    layer2_df.to_csv(proc_dir / "real_layer2_discovery_metadata.tsv", sep="\t", index=False)
    layer3_df.to_csv(proc_dir / "real_layer3_holdout_val1_metadata.tsv", sep="\t", index=False)
    layer4_df.to_csv(proc_dir / "real_layer4_holdout_val2_metadata.tsv", sep="\t", index=False)
    ancient_populations_df.to_csv(proc_dir / "real_layer1_reference_poles.tsv", sep="\t", index=False)

    split_manifest_df = pd.DataFrame(
        [
            {"Split": "Layer2_Discovery", "N": len(l2_idx), "Indices_SHA256": split_sha256_manifest["layer2_discovery_indices_sha256"]},
            {"Split": "Layer3_Holdout_Val1", "N": len(l3_idx), "Indices_SHA256": split_sha256_manifest["layer3_val1_indices_sha256"]},
            {"Split": "Layer4_Holdout_Val2", "N": len(l4_idx), "Indices_SHA256": split_sha256_manifest["layer4_val2_indices_sha256"]},
        ]
    )
    split_manifest_df.to_csv(proc_dir / "cohort_split_manifest.tsv", sep="\t", index=False)

    logger.info(
        f"Cohort ingestion complete: Layer2 Discovery={len(layer2_df)} | "
        f"Layer3 Val1={len(layer3_df)} | Layer4 Val2={len(layer4_df)} | "
        f"autosomal SNPs for f4/ALDER={G_core_clean.shape[1]}"
    )

    return QuadLayerGenomicData(
        ancient_centroid_names=ancient_centroid_names,
        ancient_centroid_legacy_aliases=ancient_centroid_legacy_aliases,
        ancient_signature_matrix=S_empirical,
        ancient_populations_df=ancient_populations_df,
        G_clean_2400_all=G_core_clean,
        chr_clean_2400=chr_clean_all,
        bp_clean_2400=bp_clean_all,
        p_steppe_ref_2400=p_steppe_ref_all,
        p_outgroup_ref_2400=p_outgroup_ref_all,
        all_feature_names=all_feature_names,
        neutral_feature_mask=neutral_mask,
        hla_mhc_feature_mask=hla_mask,
        housekeeping_feature_mask=hk_mask,
        layer2_df=layer2_df,
        layer2_X_raw=layer2_X,
        layer3_df=layer3_df,
        layer3_X_raw=layer3_X,
        layer4_df=layer4_df,
        layer4_X_raw=layer4_X,
        n_layer0_outgroup=n_layer0,
        n_layer1_ref=n_layer1,
        n_shared_autosomal_snps=len(shared_rsids),
        screen_clean_rsids=[shared_rsids[p] for p in screen_clean_pos],
        is_palindromic_clean=is_palindromic_all[screen_clean_pos],
        is_incompatible_clean=is_incompatible_all[screen_clean_pos],
        is_transversion_clean=is_transversion_all[screen_clean_pos],
        is_exact_order_clean=is_exact_order_all[screen_clean_pos],
        strand_qc_summary=qc_rows,
        cryptic_relatedness_summary=cryptic_summary,
        missingness_summary=miss_summary,
        split_sha256_manifest=split_sha256_manifest,
        G_core_ibs_oriented=G_core_ibs_oriented.astype(np.float32),
        chr_ibs_2400=chr_clean_all[top_ibs_loc],
        bp_ibs_2400=bp_clean_all[top_ibs_loc],
        ssm_ibs_ref_2400=ssm_ibs_ref,
        out_ibs_ref_2400=out_ibs_ref,
    )
