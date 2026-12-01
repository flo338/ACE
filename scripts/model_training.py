import argparse
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ace.credibility_estimation.methods.multistage.aggregation import (
    ConfidenceWeightedFit,
    FullScaleAggregationEvaluator,
)


@dataclass(frozen=True)
class ModelTrainer(ABC):
    ESTIMATORS: ClassVar[dict[str, Callable[[], BaseEstimator]]]
    FOLDS: ClassVar[int] = 10

    results: Path
    estimator: str = "ols"

    @abstractmethod
    def frame(self) -> pd.DataFrame:
        ...

    def fit(self, frame: pd.DataFrame) -> BaseEstimator:
        X, y, groups = self._design(frame=frame)
        return self.ESTIMATORS[self.estimator]().fit(X, y, groups=groups)

    def evaluate(
        self, frame: pd.DataFrame, model: BaseEstimator
    ) -> dict[str, dict[str, float]]:
        X, y, groups = self._design(frame=frame)
        errors = model.full_scale(X) - y
        out_of_fold = self._evaluator().score(
            self.ESTIMATORS[self.estimator](), X, y, groups
        )
        return {
            "in-sample": {"mae": np.abs(errors).mean(), "mse": (errors**2).mean()},
            f"{self.FOLDS}-fold CV": {
                "mae": out_of_fold["mae"],
                "mse": out_of_fold["mse"],
            },
        }

    @abstractmethod
    def _design(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        ...

    @abstractmethod
    def _evaluator(self) -> FullScaleAggregationEvaluator:
        ...


@dataclass(frozen=True)
class TrainingCommand:
    trainer: type[ModelTrainer]
    description: str

    def run(self, argv: list[str] | None, models_dir: Path) -> None:
        args = self._parser().parse_args(argv)
        trainer = self.trainer(results=args.results, estimator=args.estimator)
        frame = trainer.frame()
        model = trainer.fit(frame=frame)

        models_dir.mkdir(exist_ok=True)
        name = args.name or args.results.resolve().parent.parent.name + (
            "_cwls" if args.estimator == "cwls" else ""
        )
        path = models_dir / f"{name}.joblib"
        joblib.dump(model, path)

        print(f"saved {path}")
        self._report(model=model)
        print(f"{len(frame)} rows, MBFC points:")
        for label, metrics in trainer.evaluate(frame=frame, model=model).items():
            print(f"  {label:<12} MAE {metrics['mae']:.4f}, MSE {metrics['mse']:.4f}")

    def _parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=self.description,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument("results", type=Path, help="A run's results.csv.")
        parser.add_argument(
            "--estimator",
            choices=list(self.trainer.ESTIMATORS),
            default="ols",
            help="OLS, or confidence-weighted least squares with a learned confidence map.",
        )
        parser.add_argument(
            "--name",
            help="Model file name under models/; defaults to the run's config name "
            "(suffixed _cwls for cwls).",
        )
        return parser

    @staticmethod
    def _report(model: BaseEstimator) -> None:
        if isinstance(model, ConfidenceWeightedFit):
            for column, weight in model.weights_.items():
                print(f"  {column}: {weight:.4f}")
            print(f"  intercept: {model.intercept_:+.4f}, scale: {model.scale_:.4f}")
            mapped = ", ".join(
                f"{k:g} -> {v:.3f}" for k, v in model.confidence_map_.items()
            )
            print(f"  confidence map: {mapped}")
        else:
            for column, coef in zip(model.columns_, model.estimator_.coef_):
                print(f"  {column}: {coef:+.4f}")
            print(f"  intercept: {model.estimator_.intercept_:+.4f}")
