"""
QR — Reproducible Research Execution Wrapper
=============================================
Run anything. Capture everything needed to reproduce it.
"""

from qr.sdk import (
    RunContext,
    activate,
    artifact,
    artifact_log,
    config_log,
    data_log,
    dataset,
    dataset_log,
    finish,
    init,
    input_dataset,
    is_main_process,
    log,
    log_artifact,
    log_config,
    log_dataset,
    log_metric,
    log_note,
    metric,
    metric_log,
    note,
    params,
    run,
    seed,
    timer,
)

__version__ = "0.1.8"

__all__ = [
    "__version__",
    "init",
    "activate",
    "finish",
    "run",
    "RunContext",
    "timer",
    "seed",
    "is_main_process",
    # Primary log_* API (IDE autocomplete friendly)
    "log",
    "log_metric",
    "log_config",
    "log_dataset",
    "log_artifact",
    "log_note",
    # Shorthand aliases
    "metric",
    "dataset",
    "metric_log",
    "config_log",
    "dataset_log",
    "data_log",
    "artifact",
    "artifact_log",
    "input_dataset",
    "note",
    "params",
]

