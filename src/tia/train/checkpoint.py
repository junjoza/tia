"""Checkpoint management for PyTorch model training.

Provides utilities for saving and loading model checkpoints with metric tracking,
top-k checkpoint management, and early stopping mechanism.
"""

from collections import defaultdict
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Optional

import torch

from tia.train.metrics import Metrics

from .schema import HyperParams

DATA_FORMAT = "%Y%m%d%H%M%S"


class EarlyStopping:
    """Early stopping mechanism to halt training when metric stops improving.

    Tracks a metric across epochs and triggers early stopping if no improvement
    is observed for a specified number of consecutive epochs (patience).

    Args:
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change in monitored metric to qualify as improvement
        higher_is_better: True if higher metric values are better (e.g., BLEU),
                         False if lower is better (e.g., loss, CER, WER)
        verbose: Print messages when metric improves or patience counter increases

    Attributes:
        best_score: Best metric value observed so far
        counter: Number of epochs without improvement
        early_stop: Flag indicating whether to stop training

    Example:
        >>> early_stopping = EarlyStopping(patience=5, higher_is_better=True)
        >>> for epoch in range(num_epochs):
        ...     val_metric = validate(model)
        ...     early_stopping(val_metric)
        ...     if early_stopping.early_stop:
        ...         print("Early stopping triggered!")
        ...         break
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        higher_is_better: bool = True,
        verbose: bool = True,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.higher_is_better = higher_is_better
        self.verbose = verbose

        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False

    def __call__(self, metric: float) -> None:
        """Update early stopping state with new metric value.

        Args:
            metric: Current epoch's metric value to evaluate
        """
        if self.best_score is None:
            # First epoch
            self.best_score = metric
            if self.verbose:
                print(f"Initial metric: {metric:.6f}")
        elif self._is_improvement(metric):
            # Improvement detected
            if self.verbose:
                print(f"Metric improved from {self.best_score:.6f} to {metric:.6f}")
            self.best_score = metric
            self.counter = 0
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(
                    f"No improvement. Patience counter: {self.counter}/{self.patience}"
                )
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(
                        f"Early stopping triggered after {self.counter} epochs without improvement"
                    )

    def _is_improvement(self, metric: float) -> bool:
        """Check if metric represents an improvement over best score.

        Args:
            metric: Current metric value

        Returns:
            True if metric improved beyond min_delta threshold
        """
        if self.higher_is_better:
            return metric > (self.best_score + self.min_delta)
        else:
            return metric < (self.best_score - self.min_delta)

    def reset(self) -> None:
        """Reset early stopping state to initial values."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


@dataclass
class CheckPoint:
    name: str
    epoch: int
    metrics: Metrics
    date: datetime
    hyperparams: Optional[HyperParams] = None


class CheckpointManager:
    """Manages model checkpoints with automatic scanning, metric tracking, and top-k pruning.

    Automatically maintains only the top-k checkpoints based on the primary metric,
    removing worse-performing checkpoints when the limit is exceeded.

    Args:
        model_dir: Directory to store/load checkpoints
        template: Filename template with placeholders (date, epoch, metric)
        max_checkpoints: Maximum number of checkpoints to keep (None = unlimited)
        higher_is_better: Whether higher metric values are better for top-k selection
        current_hyperparams: Current hyperparameters to filter checkpoints by

    Example:
        >>> # Keep only top 5 checkpoints based on BLEU score (higher is better)
        >>> hyperparams = HyperParams(d_model=512, d_ff=2048, d_layers=6, n_heads=8)
        >>> ckpts = CheckpointManager("./models", "model_{date}_{epoch}_{metric}.pt",
        ...                          primary_key="bleu", max_checkpoints=5,
        ...                          higher_is_better=True, current_hyperparams=hyperparams)
    """

    def __init__(
        self,
        model_dir: str | Path,
        template: str,
        max_checkpoints: Optional[int] = None,
        higher_is_better: bool = True,
        current_hyperparams: Optional[HyperParams] = None,
    ):
        self.model_dir = Path(model_dir)
        self.template = Template(template)
        self.max_checkpoints = max_checkpoints
        self.higher_is_better = higher_is_better
        self.current_hyperparams = current_hyperparams
        self.__checkpoints = self.__scan_checkpoints()

        self.model_dir.mkdir(parents=True, exist_ok=True)

    def __scan_checkpoints(self) -> dict[Path, CheckPoint]:
        """Scan directory for existing checkpoints matching template.

        Returns:
            Dictionary mapping file path to CheckPoint instance
        """
        checkpoints = {}
        regex = self.template.safe_substitute(
            date=r"(\d{14})",
            epoch=r"(\d{4})",
            metric=r"([A-Za-z0-9_]+_([0-9]+\.[0-9]+))",
        )
        index = regex.rfind(".pt")
        regex = regex[:index]
        # Make wildcards for the score since pt doesn't embed score in filename
        pattern = re.compile(f"^{regex}$")

        for file in self.model_dir.glob("*.pt"):
            match = pattern.match(file.stem)
            if not match:
                continue

            # Load checkpoint to extract hyperparameters
            try:
                checkpoint_data = torch.load(file, map_location="cpu", weights_only=False)
            except Exception as e:
                print(f"Warning: Could not load checkpoint {file}: {e}")
                continue

            date = datetime.strptime(match.group(1), DATA_FORMAT)
            epoch = int(match.group(2))

            # Extract hyperparameters from checkpoint
            hyperparams = None
            if "hyperparams" in checkpoint_data:
                hyperparams = HyperParams.model_validate(checkpoint_data["hyperparams"])

            if "metrics" in checkpoint_data:
                data = checkpoint_data['metrics'].dict() if isinstance(checkpoint_data['metrics'], Metrics) else checkpoint_data['metrics']
                metrics = Metrics(data)

            # Only include checkpoints with matching hyperparameters if current_hyperparams is set
            if (
                self.current_hyperparams is not None
                and hyperparams != self.current_hyperparams
            ):
                print("curr", self.current_hyperparams)
                print("found: ", hyperparams)
                continue

            checkpoint = CheckPoint(
                name=file.name,
                epoch=epoch,
                metrics=metrics,
                date=date,
                hyperparams=hyperparams,
            )
            checkpoints[file] = checkpoint

        return checkpoints

    def __get_path(self, epoch: int, metric: str, score: float) -> (Path, datetime):
        """Generate checkpoint path based on epoch and metric score.

        Args:
            epoch: Training epoch number
            score: Metric score value

        Returns:
            Path object for checkpoint file
        """
        date = datetime.now().strftime("%Y%m%d%H%M%S")
        values = {
            "epoch": f"{epoch:04d}",
            "metric": f"{metric}_{score:.4f}",
            "date": date,
        }
        name = self.template.safe_substitute(**values)
        return self.model_dir / name, date

    def __get_latest(self) -> Optional[Path]:
        """Get path to the latest checkpoint by epoch number.

        Returns:
            Path to latest checkpoint or None if no checkpoints exist
        """
        if not self.__checkpoints:
            raise ValueError(f'{self.__checkpoints}')
            return None
        return max(self.__checkpoints.items(), key=lambda x: x[1].epoch)[0]

    def __get_best(self, metric: str, higher_is_better: bool) -> Optional[Path]:
        """Get path to the best checkpoint for a specific metric.

        Args:
            metric: Metric name to compare
            higher_is_better: Whether higher metric values are better

        Returns:
            Path to best checkpoint or None if no matching checkpoints
        """
        filtered = {
            path: (ckpt.metrics[metric].score, ckpt.epoch)
            for path, ckpt in self.__checkpoints.items()
            if metric in ckpt.metrics
        }
        if not filtered:
            return None
        if higher_is_better:
            return max(filtered.items(), key=lambda x: (x[1][0], x[1][1]))[0]
        else:
            return min(filtered.items(), key=lambda x: (x[1][0], -x[1][1]))[0]

    def __get_worst_for_metric(self, metric: str, higher_is_better) -> Optional[Path]:
        """Get path to the worst checkpoint for the primary metric.

        Uses the manager's higher_is_better setting to determine worst checkpoint.
        This is used for top-k pruning when max_checkpoints is set.

        Args:
            metric: Metric name to compare

        Returns:
            Path to worst checkpoint or None if no matching checkpoints
        """
        filtered = {
            path: (ckpt.metrics[metric].score, ckpt.epoch)
            for path, ckpt in self.__checkpoints.items()
            if metric in ckpt.metrics
        }
        if not filtered:
            return None
        if higher_is_better:
            # If higher is better, worst is minimum
            return min(filtered.items(), key=lambda x: (x[1][0], -x[1][1]))[0]
        else:
            # If lower is better, worst is maximum
            return max(filtered.items(), key=lambda x: (x[1][0], x[1][1]))[0]

    def get_checkpoints(self) -> dict[Path, CheckPoint]:
        """Retrieve the dictionary of all available checkpoints.

        Returns:
            Dictionary mapping file path to CheckPoint instance
        """
        return self.__checkpoints.copy()

    def remove(self, name: str) -> bool:
        """Remove a checkpoint by its filename.

        Args:
            name: Checkpoint filename (with or without extension)

        Returns:
            True if checkpoint was removed, False if not found

        Raises:
            OSError: If file deletion fails
        """
        # Ensure name has .pt extension
        if not name.endswith(".pt"):
            name = f"{name}.pt"

        # Find checkpoint in dictionary
        checkpoint_path = self.model_dir / name

        if checkpoint_path not in self.__checkpoints:
            return False

        # Remove file from disk
        if checkpoint_path.exists():
            checkpoint_path.unlink()

        # Remove from internal dictionary
        del self.__checkpoints[checkpoint_path]

        return True

    def load(
        self,
        mode,
        metric: Optional[str] = None,
        higher_is_better: Optional[bool] = False,
    ) -> Optional[Path]:
        """Load checkpoint based on selection mode.

        Args:
            mode: Loading mode - 'latest', 'best', or tuple of (epoch, metric)
            metric: Metric name (required for 'best' mode)
            higher_is_better: Whether higher is better (for 'best' mode)

        Returns:
            Path to selected checkpoint or None if not found
        """
        match mode:
            case "latest":
                return self.__get_latest()
            case "best":
                metrics = Metrics()
                m = metrics[metric]
                if not m:
                    return None
                return self.__get_best(metric, m.higher_is_better)
            case (epoch, metric):
                for path, ckpt in self.__checkpoints.items():
                    if ckpt.epoch == epoch and ckpt.metric == metric:
                        return path
                return None
            case _:
                return None

    def save(
        self,
        model,
        optimizer,
        global_step: int,
        val_steps: int,
        epoch: int,
        metrics: dict[str, float],
        primary_key: str,
    ) -> Path:
        """Save model checkpoint with metrics and automatic top-k pruning.

        Saves the checkpoint and automatically removes the worst checkpoint if
        max_checkpoints limit is exceeded for the primary metric.

        Args:
            model: PyTorch model to save
            optimizer: Optimizer state to save
            global_step: Global training step counter
            epoch: Current epoch number
            metrics: Dictionary of metric names and values
            primary_key: Primary metric for filename (overrides constructor value)

        Returns:
            Path where checkpoint was saved

        Raises:
            ValueError: If primary_key not found in metrics

        Note:
            If max_checkpoints is set, this will automatically delete the worst
            checkpoint when the limit is exceeded, keeping only the top-k best.
        """
        m = Metrics(**metrics)
        if primary_key not in m:
            raise ValueError(f"Metric {primary_key} not found in {m}")
        higher_is_better = m[primary_key].higher_is_better

        ckpt_path, date = self.__get_path(epoch, primary_key, m[primary_key].score)

        # Prepare checkpoint data including hyperparameters
        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "metrics": m.dict(),
            "val_steps": val_steps,
        }

        # Add hyperparameters if available
        if self.current_hyperparams is not None:
            checkpoint_data["hyperparams"] = self.current_hyperparams.dict()

        torch.save(checkpoint_data, ckpt_path)

        # Add checkpoint to internal dictionary
        checkpoint = CheckPoint(
            name=ckpt_path.name,
            epoch=epoch,
            metrics=m,
            date=date,
            hyperparams=self.current_hyperparams,
        )
        self.__checkpoints[ckpt_path] = checkpoint

        # Prune checkpoints if we exceed max_checkpoints
        if self.max_checkpoints is not None:
            # Count checkpoints with the same metric as primary_metric
            if len(self.__checkpoints) > self.max_checkpoints:
                # Find and remove the worst checkpoint
                worst_path = self.__get_worst_for_metric(primary_key, higher_is_better)
                if worst_path:
                    print(
                        f"Removing worst checkpoint: {worst_path.name} "
                        f"(score: {self.__checkpoints[worst_path].metrics[primary_key].score:.6f})"
                    )
                    self.remove(worst_path.name)

        return ckpt_path

    def set_hyperparams(self, hyperparams: HyperParams) -> None:
        """Update current hyperparameters and rescan checkpoints.

        Args:
            hyperparams: New hyperparameters to filter checkpoints by
        """
        self.current_hyperparams = hyperparams
        self.__checkpoints = self.__scan_checkpoints()

    def list(self, metric: str) -> None:
        metrics = Metrics()
        if metric not in metrics:
            return
        higher_is_better = metrics[metric].higher_is_better

        checkpoints = sorted(
            self.__checkpoints.items(),
            key=lambda x: (x[1].metrics[metric].score, x[1].epoch),
            reverse=self.higher_is_better,
        )

        print(f"Top models base in '{metric}' metric:")
        for i, (path, ckpt) in enumerate(checkpoints):
            print(f" {i}. {path.name} {ckpt.metrics[metric].score}")
