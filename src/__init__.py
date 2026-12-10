"""Population genomics analysis package for Eurasian Turkic cohorts.

Provides multi-panel PLINK I/O, Frisch-Waugh-Lovell regional orthogonalization,
5-Mb block-jackknife f4 symmetry testing, 22-chromosome ALDER admixture dating,
nested cross-validated classification, and model attribution utilities.
"""

__version__ = "1.0.0"

from .config import PipelineConfig, load_pipeline_config, set_all_seeds, setup_logging

__all__ = [
    "__version__",
    "PipelineConfig",
    "load_pipeline_config",
    "set_all_seeds",
    "setup_logging",
]
