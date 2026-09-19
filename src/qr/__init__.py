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
    config,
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
    log_model_summary,
    log_note,
    metric,
    metric_log,
    model_stats,
    model_summary,
    note,
    note_log,
    params,
    run,
    seed,
    timer,
)

__version__ = "0.1.9"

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
    "log_model_summary",
    # Shorthand aliases
    "metric",
    "dataset",
    "metric_log",
    "config",
    "config_log",
    "dataset_log",
    "data_log",
    "artifact",
    "artifact_log",
    "input_dataset",
    "note",
    "note_log",
    "params",
    "model_summary",
    "model_stats",
]

