import re
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Optional

import torch


class CheckpointManager:
    def __init__(
        self, model_dir: str | Path, template: str, primary_key: Optional[str] = None
    ):
        self.model_dir = Path(model_dir)
        self.template = Template(template)
        self.primary_metric = primary_key
        self.__checkpoints = self.__scan_checkpoints()

        self.model_dir.mkdir(parents=True, exist_ok=True)

    def __scan_checkpoints(self):
        checkpoints = []
        regex = self.template.safe_substitute(
            date=r"(\d{14})",
            epoch=r"(\d{4})",
            metric=r"([A-Za-z0-9]+_([0-9]+\.[0-9]+))",
        )
        # Make wildcards for the score since JSON doesn't embed score in filename
        pattern = re.compile(regex)

        for file in self.model_dir.glob("*.json"):
            match = pattern.match(file.name)
            if not match:
                continue

            date = match.group(1)
            epoch = int(match.group(2))
            metric = match.group(3)

            metric_name, metric_score = metric.split("_")
            score = float(metric_score)

            checkpoints.append((epoch, metric_name, score, date, file))

        return checkpoints

    def __get_path(self, epoch: int, score: float) -> Path:
        date = datetime.now().strftime("%Y%m%d%H%M%S")
        values = {
            "epoch": f"{epoch:04d}",
            "metric": f"{self.primary_metric}_{score:.4f}",
            "date": date,
        }
        name = self.template.safe_substitute(**values)
        return self.model_dir / name

    def __get_latest(self) -> Optional[Path]:
        if not self.__checkpoints:
            return None
        return max(self.__checkpoints, key=lambda x: x[0])[4]

    def __get_best(self, metric: str, higher_is_better: bool) -> Optional[Path]:
        filtered = [ckpt for ckpt in self.__checkpoints if ckpt[1] == metric]
        if not filtered:
            return None
        if higher_is_better:
            return max(filtered, key=lambda x: (x[2], x[0]))[4]
        else:
            return min(filtered, key=lambda x: (x[2], -x[0]))[4]

    def load(
        self,
        mode,
        metric: Optional[str] = None,
        higher_is_better: Optional[bool] = False,
    ) -> Optional[Path]:
        match mode:
            case "latest":
                return self.__get_latest()
            case "best":
                return self.__get_best(metric, higher_is_better)
            case (epoch, metric):
                for ep, m, score, date, path in self.__checkpoints:
                    if ep == epoch and m == metric:
                        return path
                return None
            case _:
                return None

    def save(
        self,
        model,
        optimzier,
        global_step,
        epoch: int,
        metrics: dict[str, float],
        primary_key: Optional = None,
    ) -> Path:
        self.primary_metric = primary_key if primary_key else self.primary_metric
        if self.primary_metric not in metrics:
            raise ValueError(f"Metric {primary_key} not found in {metrics}")

        ckpt_path = self.__get_path(epoch, metrics[self.primary_metric])
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimzier.state_dict(),
                "global_step": global_step,
                "metrics": metrics,
            },
            ckpt_path,
        )
        return ckpt_path
