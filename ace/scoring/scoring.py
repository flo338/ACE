import logging

from ace.scoring.types import Metrics

logger = logging.getLogger(__name__)


class Scorer:
    def score(
        self,
        pred: list[float],
        target: list[float],
        metrics: list[Metrics],
    ) -> dict[str, float]:
        if len(pred) != len(target):
            raise ValueError("Predictions and target values must have the same length.")

        computed_metrics = {}
        distances = []
        correct_mask = []
        if "accuracy" in metrics:
            correct_mask = [p == t for p, t in zip(pred, target)]
            computed_metrics["accuracy"] = sum(correct_mask) / len(correct_mask)

        if "mse" in metrics or "mae" in metrics:
            distances = [abs(p - t) for p, t in zip(pred, target)]

        if "mse" in metrics:
            computed_metrics["mse"] = sum(x**2 for x in distances) / len(distances)

        if "mae" in metrics:
            computed_metrics["mae"] = sum(distances) / len(distances)

        return computed_metrics
