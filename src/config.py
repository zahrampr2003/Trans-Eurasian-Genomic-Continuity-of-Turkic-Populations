"""Configuration loader, deterministic seeding, device detection, and logging."""

from __future__ import annotations

import datetime as dt
import logging
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import torch

    HAS_TORCH = True
    TORCH_CUDA = bool(torch.cuda.is_available())
    TORCH_DEVICE = torch.device("cuda:0" if TORCH_CUDA else "cpu")
    if TORCH_CUDA:
        GPU_NAME = torch.cuda.get_device_name(0)
        GPU_CAPABILITY = ".".join(map(str, torch.cuda.get_device_capability(0)))
        GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        GPU_NAME, GPU_CAPABILITY, GPU_VRAM_GB = "CPU_Fallback", "N/A", 0.0
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False
    TORCH_CUDA = False
    TORCH_DEVICE = None
    GPU_NAME, GPU_CAPABILITY, GPU_VRAM_GB = "No_PyTorch", "N/A", 0.0

try:
    import xgboost as xgb  # noqa: F401

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb  # noqa: F401

    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import shap  # noqa: F401

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


@dataclass
class DeviceInfo:
    has_torch: bool = HAS_TORCH
    cuda_available: bool = TORCH_CUDA
    torch_device: Any = TORCH_DEVICE
    gpu_name: str = GPU_NAME
    gpu_capability: str = GPU_CAPABILITY
    gpu_vram_gb: float = GPU_VRAM_GB
    has_xgb: bool = HAS_XGB
    has_lgb: bool = HAS_LGB
    has_shap: bool = HAS_SHAP


@dataclass
class PipelinePaths:
    root_dir: Path
    data_raw_dir: Path
    data_fallback_dir: Path
    data_processed_dir: Path
    models_dir: Path
    results_tables_dir: Path
    results_json_dir: Path
    figures_dir: Path
    logs_dir: Path

    def ensure_output_dirs(self) -> None:
        for d in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.models_dir,
            self.results_tables_dir,
            self.results_json_dir,
            self.figures_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class PipelineConfig:
    raw: Dict[str, Any]
    paths: PipelinePaths
    global_seed: int
    device: DeviceInfo = field(default_factory=DeviceInfo)
    config_path: Optional[Path] = None

    @property
    def study(self) -> Dict[str, Any]:
        return self.raw["study"]

    @property
    def plink_datasets(self) -> Dict[str, Any]:
        return self.raw["plink_datasets"]

    @property
    def genomic_masking(self) -> Dict[str, Any]:
        return self.raw["genomic_masking"]

    @property
    def stage1(self) -> Dict[str, Any]:
        return self.raw["stage1"]

    @property
    def stage2(self) -> Dict[str, Any]:
        return self.raw["stage2"]

    @property
    def stage3(self) -> Dict[str, Any]:
        return self.raw["stage3"]

    @property
    def stage4(self) -> Dict[str, Any]:
        return self.raw["stage4"]

    @property
    def stage5(self) -> Dict[str, Any]:
        return self.raw["stage5"]

    @property
    def stage6(self) -> Dict[str, Any]:
        return self.raw["stage6"]

    @property
    def stage7(self) -> Dict[str, Any]:
        return self.raw["stage7"]

    @property
    def figures(self) -> Dict[str, Any]:
        return self.raw["figures"]

    @property
    def real_fam_prefix_map(self) -> Dict[str, tuple[str, int, str, float, float]]:
        out: Dict[str, tuple[str, int, str, float, float]] = {}
        for k, v in self.raw["real_fam_prefix_map"].items():
            out[str(k)] = (str(v[0]), int(v[1]), str(v[2]), float(v[3]), float(v[4]))
        return out


def _resolve_path(root_dir: Path, raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (root_dir / p).resolve()


def set_all_seeds(seed: int = 66157, deterministic_torch: bool = True) -> np.random.Generator:
    """Configure deterministic PRNG seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    np.random.seed(seed)
    if HAS_TORCH and torch is not None:
        torch.manual_seed(seed)
        if TORCH_CUDA:
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    return np.random.default_rng(seed)


def load_pipeline_config(
    config_path: str | Path,
    root_dir: Optional[str | Path] = None,
    data_dir_override: Optional[str | Path] = None,
    output_root_override: Optional[str | Path] = None,
    seed_override: Optional[int] = None,
) -> PipelineConfig:
    """Load YAML pipeline configuration with optional CLI overrides."""
    cfg_file = Path(config_path).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with open(cfg_file, "r", encoding="utf-8") as f:
        raw_cfg: Dict[str, Any] = yaml.safe_load(f)

    if root_dir is not None:
        repo_root = Path(root_dir).resolve()
    else:
        # Assume configs/pipeline_config.yaml sits one directory below repo root
        repo_root = cfg_file.parent.parent if cfg_file.parent.name == "configs" else cfg_file.parent

    out_root = Path(output_root_override).resolve() if output_root_override is not None else repo_root
    p_cfg = raw_cfg["paths"]

    if data_dir_override is not None:
        dd = Path(data_dir_override).resolve()
        data_raw = dd / "raw" if (dd / "raw").exists() else dd
        data_fallback = dd
    else:
        data_raw = _resolve_path(repo_root, p_cfg["data_raw_dir"])
        data_fallback = _resolve_path(repo_root, p_cfg["data_fallback_dir"])

    paths = PipelinePaths(
        root_dir=repo_root,
        data_raw_dir=data_raw,
        data_fallback_dir=data_fallback,
        data_processed_dir=_resolve_path(out_root, p_cfg["data_processed_dir"]),
        models_dir=_resolve_path(out_root, p_cfg["models_dir"]),
        results_tables_dir=_resolve_path(out_root, p_cfg["results_tables_dir"]),
        results_json_dir=_resolve_path(out_root, p_cfg["results_json_dir"]),
        figures_dir=_resolve_path(out_root, p_cfg["figures_dir"]),
        logs_dir=_resolve_path(out_root, p_cfg["logs_dir"]),
    )

    seed = int(seed_override) if seed_override is not None else int(raw_cfg["study"]["global_seed"])
    os.environ["OMP_NUM_THREADS"] = str(raw_cfg["study"].get("omp_num_threads", 8))
    os.environ["MKL_NUM_THREADS"] = str(raw_cfg["study"].get("mkl_num_threads", 8))

    set_all_seeds(seed)
    return PipelineConfig(
        raw=raw_cfg,
        paths=paths,
        global_seed=seed,
        device=DeviceInfo(),
        config_path=cfg_file,
    )


def setup_logging(logs_dir: Path, logger_name: str = "TurkicArchaeogenetics") -> tuple[logging.Logger, Path]:
    """Configure console + timestamped file logging."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"pipeline_execution_{ts}.log"

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    return logger, log_path
