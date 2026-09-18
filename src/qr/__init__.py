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
    dataset_log,
    finish,
    init,
    input_dataset,
    log,
    log_artifact,
    log_config,
    log_dataset,
    log_metric,
    log_note,
    metric_log,
    note,
    params,
    run,
    timer,
)

__version__ = "0.1.7"

__all__ = [
    "__version__",
    "init",
    "activate",
    "finish",
    "run",
    "RunContext",
    "timer",
    # Primary log_* API (IDE autocomplete friendly)
    "log",
    "log_metric",
    "log_config",
    "log_dataset",
    "log_artifact",
    "log_note",
    # Aliases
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

