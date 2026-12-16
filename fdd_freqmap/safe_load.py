"""
SAFE LOADING of the published CSI-4CAST checkpoints under PyTorch 2.6+.

Why this exists:
  PyTorch 2.6 only loads "plain data" from checkpoint files by default
  (weights_only=True), as a safety measure. The authors' checkpoints (made with
  PyTorch 2.5.1) also store their training-settings objects, so 2.6 refuses them.

What this does:
  Keeps that safety check ON, and allows exactly seven extra classes: the plain
  @dataclass settings containers from the authors' src/cp/config/config.py.
  This list was obtained by reading every FDD checkpoint's contents (without
  executing anything). Nothing else is allowed.

Usage:  from fdd_freqmap import safe_load   (before any checkpoint is loaded; CSI-4CAST must be on sys.path)
"""
import torch

from src.cp.config.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)

torch.serialization.add_safe_globals([
    DataConfig, ExperimentConfig, LossConfig, ModelConfig,
    OptimizerConfig, SchedulerConfig, TrainingConfig,
])
