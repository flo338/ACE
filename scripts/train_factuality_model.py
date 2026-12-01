"""Train the regression the multistage factuality method combines its ratings with.

Fits OLS from the five sub-agent ratings to MBFC's ``factual_reporting_score`` on
one run's ``results.csv``, or with ``--estimator cwls`` confidence-weighted
least squares with a learned confidence map, and saves it as
``models/<name>.joblib``. Point the method config's ``model`` at
that file. Both the ``FactualityRating`` columns and the ``pred_`` / ``conf_``
columns of older runs are read.

    python -m scripts.train_factuality_model RESULTS_CSV [--estimator cwls] [--name NAME]
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ace.credibility_estimation.methods.multistage.aggregation import (
    ConfidenceWeightedLeastSquares,
    FactualityFeatures,
    FactualityScoreRegressor,
    FactualityScoreRule,
    FullScaleAggregationEvaluator,
    RunLoader,
)
from ace.env import REPO_ROOT
from scripts.model_training import ModelTrainer, TrainingCommand

MODELS_DIR = REPO_ROOT / "models"


@dataclass(frozen=True)
class FactualityModelTrainer(ModelTrainer):
    ESTIMATORS: ClassVar[dict[str, Callable[[], FactualityScoreRule]]] = {
        "ols": lambda: FactualityScoreRegressor(
            binning="3bin", estimator=LinearRegression()
        ),
        "cwls": lambda: ConfidenceWeightedLeastSquares(
            binning="3bin", learn_confidence_map=True
        ),
    }

    def frame(self) -> pd.DataFrame:
        frame = RunLoader.read_results(path=self.results)
        rated = frame["predicted_factuality"].notna()
        scored = frame["factual_reporting_score"].notna()
        return frame[rated & scored].reset_index(drop=True)

    def _design(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        return (
            FactualityFeatures().build(frame),
            frame["factual_reporting_score"].to_numpy(dtype=float),
            frame["source_url"].str.strip().str.lower().to_numpy(),
        )

    def _evaluator(self) -> FullScaleAggregationEvaluator:
        return FullScaleAggregationEvaluator.for_factuality(
            n_splits=self.FOLDS, n_repeats=1
        )


def main(argv: list[str] | None = None) -> None:
    TrainingCommand(trainer=FactualityModelTrainer, description=__doc__).run(
        argv=argv, models_dir=MODELS_DIR
    )


if __name__ == "__main__":
    main()
