from dataclasses import dataclass
from typing import Any, Optional

from torchmetrics.metric import Metric as TorchMetric


@dataclass
class Metric:
    name: str
    score: float
    higher_is_better: bool
    model: Optional[TorchMetric] = None

    def reset(
        self,
    ) -> None:
        if self.model:
            self.model.reset()

    def compute(
        self,
    ) -> Any:
        if self.model:
            return self.model.compute()

    def update(self, preds: Any, targets: Any) -> None:
        if self.model:
            self.model.update(preds, targets)


class Metrics:
    def __init__(self):
        self.avg_loss = Metric("avg_loss", 0.0, False)
        self.cer = Metric("cer", 0.0, False)
        self.wer = Metric("wer", 0.0, False)
        self.bleu = Metric("bleu", 0.0, False)
        self.sacrebleu = Metric("sacrebleu", 0.0, False)

    def __getitem__(self, name: str) -> Metric:
        return getattr(self, name, None)

    def __iter__(self):
        return iter(self.__dict__.values())

    def reset(self):
        for metric in self:
            metric.reset()

    def update(self, preds, targets: Any):
        for metric in self:
            metric.update(preds, targets)

