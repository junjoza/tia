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
    def __init__(
        self,
        avg_loss: float = 0.0,
        cer: float = 99.0,
        wer: float = 99.0,
        bleu: float = 0.0,
        sacrebleu: float = 0.0,
        comet: float = 0.0
    ):
        self.avg_loss = Metric("avg_loss", avg_loss, False)
        self.cer = Metric("cer", cer, False)
        self.wer = Metric("wer", wer, False)
        self.bleu = Metric("bleu", bleu, True)
        self.sacrebleu = Metric("sacrebleu", sacrebleu, True)
        self.comet = Metric("comet", comet, True)

    def __getitem__(self, name: str) -> Metric:
        return getattr(self, name, None)

    def __iter__(self) -> Metric:
        return iter(self.__dict__.values())

    def reset(self):
        for metric in self:
            metric.reset()

    def update(self, preds, targets: Any):
        for metric in self:
            metric.update(preds, targets)

    def __str__(self):
        return {metric.name: metric.score for metric in self}.__str__()

    def __contains__(self, item: str) -> bool:
        return item in self.__dict__

    def dict(self):
        return {metric.name: metric.score for metric in self}
