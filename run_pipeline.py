#!/usr/bin/env python3
"""Command-line entrypoint for the Turkic population genomics pipeline.

Usage:
    python run_pipeline.py --config configs/pipeline_config.yaml
    python run_pipeline.py --config configs/pipeline_config.yaml --data-dir data --seed 66157
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_pipeline_config, setup_logging
from src.io_plink import build_or_ingest_quad_layer_cohorts
from src.plotting import generate_all_8_publication_figures
from src.reporting import export_programmatic_ssot_and_manifest
from src.stage1_masking import run_stage1_masking_and_label_purification
from src.stage2_orthogonalize import run_stage2_zero_leakage_and_orthogonalization
from src.stage3_deconvolution import run_stage3_archaeogenetic_deconvolution
from src.stage4_ibs_alder import run_stage4_ibs_alder_and_enrichment
from src.stage5_stability import run_stage5_elasticnet_stability_selection
from src.stage6_benchmark import run_stage6_multi_architecture_benchmark
from src.stage7_xai_fairness import run_stage7_explainable_ai_and_fairness_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Turkic population genomics analysis pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pipeline_config.yaml",
        help="Path to YAML pipeline configuration file (default: configs/pipeline_config.yaml).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override directory containing input PLINK files (searches raw/ then dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override root directory for processed data, models, results, figures, and logs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for global random seed (default from YAML: 66157).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip rendering PDF and PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    cfg = load_pipeline_config(
        config_path=args.config,
        root_dir=REPO_ROOT,
        data_dir_override=args.data_dir,
        output_root_override=args.output_dir,
        seed_override=args.seed,
    )
    cfg.paths.ensure_output_dirs()
    logger, log_path = setup_logging(cfg.paths.logs_dir)

    logger.info(
        f"Starting pipeline | Python {sys.version.split()[0]} | seed={cfg.global_seed} | "
        f"device={cfg.device.gpu_name} (VRAM={cfg.device.gpu_vram_gb:.1f} GB, "
        f"compute={cfg.device.gpu_capability}, CUDA={cfg.device.cuda_available})"
    )
    logger.info(
        f"Paths | config={cfg.config_path} | log={log_path} | "
        f"tables={cfg.paths.results_tables_dir} | models={cfg.paths.models_dir}"
    )

    data = build_or_ingest_quad_layer_cohorts(cfg)
    stage1_res, _purifier_state = run_stage1_masking_and_label_purification(data, cfg)

    (
        stage2_res,
        master_omega_state,
        _fold_omega_states,
        _X2_neu_oof,
        _X2_neu_locked,
        _X3_neu_perp,
        _X4_neu_perp,
    ) = run_stage2_zero_leakage_and_orthogonalization(data, cfg)

    stage3_res = run_stage3_archaeogenetic_deconvolution(data, cfg)
    stage4_res = run_stage4_ibs_alder_and_enrichment(data, cfg)
    stage5_res = run_stage5_elasticnet_stability_selection(data, cfg)

    stage6_res = run_stage6_multi_architecture_benchmark(
        data=data,
        master_omega_state=master_omega_state,
        selected_indices=stage5_res["selected_feature_indices"],
        selected_names=stage5_res["selected_feature_names"],
        cfg=cfg,
    )

    stage7_res = run_stage7_explainable_ai_and_fairness_audit(
        data=data,
        selected_names=stage5_res["selected_feature_names"],
        stage6_res=stage6_res,
        cfg=cfg,
    )

    if args.skip_figures:
        figure_paths = []
        logger.info("Figure generation skipped via --skip-figures.")
    else:
        figure_paths = generate_all_8_publication_figures(
            data, stage1_res, stage2_res, stage3_res, stage4_res, stage5_res, stage6_res, stage7_res, cfg
        )

    export_programmatic_ssot_and_manifest(
        data, stage1_res, stage2_res, stage3_res, stage4_res, stage5_res, stage6_res, stage7_res, figure_paths, cfg
    )

    elapsed = time.perf_counter() - t_start
    logger.info(f"Pipeline completed in {elapsed:.2f} s.")


if __name__ == "__main__":
    main()
