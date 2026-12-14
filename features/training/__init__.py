"""Training of the estimators compared in the paper."""

from features.training.pod_sweep import (
    PODObservationDataset,
    compute_channel_mean_std,
    run_gappy_case,
    run_mlp_case,
    run_ridge_closed_form_case,
    save_test_raw,
    set_global_seed,
    split_indices,
)
from features.training.vcnn_config import (
    CheckpointConfig,
    DataSourceConfig,
    MaskConfig,
    SweepConfig,
    TrainConfig,
    VcnnConfig,
)
from features.training.vcnn_sweep import run_vcnn_sweep
from features.training.vcnn_trainer import train_vcnn

__all__ = [
    # POD-coefficient estimators
    "PODObservationDataset",
    "compute_channel_mean_std",
    "run_gappy_case",
    "run_mlp_case",
    "run_ridge_closed_form_case",
    "run_pod_model_sweep",
    "save_test_raw",
    "split_indices",
    "train_pod_model",
    # convolutional estimator
    "CheckpointConfig",
    "DataSourceConfig",
    "MaskConfig",
    "SweepConfig",
    "TrainConfig",
    "VcnnConfig",
    "run_vcnn_sweep",
    "train_vcnn",
]
