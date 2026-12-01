"""Train the regression the multistage bias method combines its ratings with.

Fits OLS from the five sub-agent ratings to MBFC's ``bias_score`` on one run's
``results.csv``, or with ``--estimator cwls`` confidence-weighted least squares
with a learned confidence map, and saves it as ``models/<name>.joblib``. Point the method config's ``model`` at that file. Both
the ``BiasRating`` columns and the ``bias_pred_`` / ``bias_conf_`` columns of
older runs are read; of a seven-dimension run, the five final criteria.

    python -m scripts.train_bias_model RESULTS_CSV [--estimator cwls] [--name NAME]
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ace.credibility_estimation.methods.multistage.aggregation import (
    BiasConfidenceWeightedLeastSquares,
    BiasFeatures,
    BiasRunLoader,
    BiasScoreRegressor,
    BiasScoreRule,
    FullScaleAggregationEvaluator,
)
from ace.env import REPO_ROOT
from scripts.model_training import ModelTrainer, TrainingCommand

MODELS_DIR = REPO_ROOT / "models"


@dataclass(frozen=True)
class BiasModelTrainer(ModelTrainer):
    ESTIMATORS: ClassVar[dict[str, Callable[[], BiasScoreRule]]] = {
        "ols": lambda: BiasScoreRegressor(binning="5bin", estimator=LinearRegression()),
        "cwls": lambda: BiasConfidenceWeightedLeastSquares(
            binning="5bin", learn_confidence_map=True
        ),
    }

    def frame(self) -> pd.DataFrame:
        return BiasRunLoader().load_results(path=self.results)

    def _design(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        return (
            BiasFeatures().build(frame),
            frame[BiasRunLoader.TRUTH_COLUMN].to_numpy(dtype=float),
            frame["source_key"].to_numpy(),
        )

    def _evaluator(self) -> FullScaleAggregationEvaluator:
        return FullScaleAggregationEvaluator.for_bias(n_splits=self.FOLDS, n_repeats=1)


def main(argv: list[str] | None = None) -> None:
    TrainingCommand(trainer=BiasModelTrainer, description=__doc__).run(
        argv=argv, models_dir=MODELS_DIR
    )


if __name__ == "__main__":
    main()
