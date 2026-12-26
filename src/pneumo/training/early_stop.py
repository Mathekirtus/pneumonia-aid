"""Early stopping utility monitoring a validation metric (default: val_roc_auc)."""

from __future__ import annotations


import math


class EarlyStopping:
    """Track validation metric improvement and signal when patience is exhausted."""

    def __init__(self, patience: int = 6, min_delta: float = 1e-4, mode: str = "max") -> None:
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value: float | None = None
        self.best_epoch: int = -1
        self.bad_epochs: int = 0

    def step(self, value: float, epoch: int) -> tuple[bool, bool]:
        """Update state with latest metric.

        Returns:
          (is_best, should_stop)
        """
        val = float(value)
        if not math.isfinite(val):
            self.bad_epochs += 1
            return False, self.bad_epochs >= self.patience

        if self.best_value is None:
            self.best_value = val
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True, False

        improved = (
            (val - self.best_value) > self.min_delta
            if self.mode == "max"
            else (self.best_value - val) > self.min_delta
        )
        if improved:
            self.best_value = val
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True, False

        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience
