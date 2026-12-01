from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from itertools import combinations
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ace.credibility_estimation.methods.models import (
    CONFIDENCE_SCORES as _CONFIDENCE_SCORES,
)
from ace.credibility_estimation.methods.models import confidence_score
from ace.credibility_estimation.methods.multistage.method_bias import BiasMethod
from ace.credibility_estimation.methods.multistage.method_factuality import (
    FactualityMethod,
)
from ace.experiment.serialize import BIAS_RATING_COLUMNS as BIAS_RATING_LAYOUT
from ace.experiment.serialize import FACTUALITY_RATING_COLUMNS
from ace.scoring import Scaler
from ace.scoring.types import Binning, Scale, TargetType

logger = logging.getLogger(__name__)

DIMENSIONS = (
    "transparency",
    "failed_fact_checks_web",
    "headlines",
    "network_reputation_web",
    "sourcing",
)
RATING_COLUMNS = [f"pred_{dimension}" for dimension in DIMENSIONS]
CONFIDENCE_SCORES: dict[str, float] = dict(_CONFIDENCE_SCORES)


def confidence_column(column: pd.Series) -> np.ndarray:
    """Read a stored confidence column onto the shared ``0..1`` axis.

    Returns:
        One confidence per row, an unreadable entry counting as ``0.0``.
    """
    return column.map(confidence_score).astype(float).fillna(0.0).to_numpy(dtype=float)


BIAS_DIMENSIONS = (
    "economic_system",
    "liberalism_vs_conservatism",
    "news_reporting_balance",
    "editorial_bias",
    "network_reputation_web",
)
BIAS_RATING_PREFIX = "bias_pred_"
BIAS_RATING_COLUMNS = [f"{BIAS_RATING_PREFIX}{d}" for d in BIAS_DIMENSIONS]


def bias_rating_columns(X: pd.DataFrame) -> list[str]:
    return [column for column in X.columns if column.startswith(BIAS_RATING_PREFIX)]


BIN_NAMES = ("high", "mixed", "low")

DEFAULT_CONFIDENCE_EDGES = (0.35, 0.5, 0.6, 0.65, 0.7, 0.75)

BIAS_CONFIDENCE_EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1)


@dataclass(frozen=True)
class ConfidenceStrata:
    """The groups a confidence column is split into for a stratified panel.

    Attributes:
        numeric_confidences: Whether the run's confidences are numbers the
            sub-agents reported (bands) rather than named levels.
        edges: Band boundaries, used only when :attr:`numeric_confidences`.
            The first band is closed on the left.
    """

    numeric_confidences: bool = False
    edges: Sequence[float] = BIAS_CONFIDENCE_EDGES

    @property
    def labels(self) -> list[str]:
        """The groups in ascending confidence order, for axes and columns."""
        if not self.numeric_confidences:
            return list(CONFIDENCE_SCORES)
        return [
            f"{low:.2f}-{high:.2f}" for low, high in zip(self.edges, self.edges[1:])
        ]

    def assign(self, column: pd.Series) -> np.ndarray:
        """Return the group each row falls in, ``None`` where it falls in none."""
        values = pd.Series(confidence_column(column))
        if self.numeric_confidences:
            bands = pd.cut(
                values, bins=list(self.edges), labels=self.labels, include_lowest=True
            )
            return bands.astype(object).where(bands.notna(), None).to_numpy()

        levels = {score: level for level, score in CONFIDENCE_SCORES.items()}
        assigned = values.map(levels).astype(object)
        if (unmapped := assigned.isna().mean()) > 0.5:
            logger.warning(
                "%.0f%% of the confidences are not one of the five levels; this "
                "run looks like it stored numbers, so pass "
                "ConfidenceStrata(numeric_confidences=True)",
                unmapped * 100,
            )
        return assigned.where(assigned.notna(), None).to_numpy()


@dataclass(frozen=True)
class BinScheme:
    target_type: TargetType
    binning: Binning
    names: tuple[str, ...]

    @property
    def labels(self) -> tuple[float, ...]:
        return tuple(float(index) for index in range(1, len(self.names) + 1))


FACTUALITY_3BIN = BinScheme(target_type="Factuality", binning="3bin", names=BIN_NAMES)
FACTUALITY_6BIN = BinScheme(
    target_type="Factuality",
    binning="6bin",
    names=("very_high", "high", "mostly_factual", "mixed", "low", "very_low"),
)
BIAS_3BIN = BinScheme(
    target_type="Bias", binning="3bin", names=("left", "center", "right")
)
BIAS_5BIN = BinScheme(
    target_type="Bias",
    binning="5bin",
    names=("left", "left_center", "center", "right_center", "right"),
)
BIAS_7BIN = BinScheme(
    target_type="Bias",
    binning="7bin",
    names=(
        "very_left",
        "left",
        "left_center",
        "center",
        "right_center",
        "right",
        "very_right",
    ),
)

BIN_SCHEMES: dict[tuple[TargetType, Binning], BinScheme] = {
    (scheme.target_type, scheme.binning): scheme
    for scheme in (FACTUALITY_3BIN, FACTUALITY_6BIN, BIAS_3BIN, BIAS_5BIN, BIAS_7BIN)
}


@dataclass(frozen=True)
class Stratum:
    """Model performance on one band of a stratifying variable.

    Attributes:
        mae: Mean absolute error, ``nan`` for an empty band. In the units the
            evaluator that produced it scores in: bin units for
            :class:`AggregationEvaluator`, MBFC points for
            :class:`FullScaleAggregationEvaluator`.
    """

    label: str
    size: int
    mae: float
    confusion: pd.DataFrame


@dataclass
class RunLoader:
    """Reads one or more multi-stage run directories into a tidy frame.

    Attributes:
        binnings: The binnings to materialise as ``factuality_<binning>`` columns.
        three_bin: Keep only sources whose nominal label has a position on the
            3-bin scale -- high / mixed / low. ``Very High``, ``Mostly Factual``
            and ``Very Low`` have none, so those sources are dropped instead of
            being folded into a neighbour. A *label* filter, orthogonal to the
            binning: off by default, which keeps every source and lets
            ``factuality_3bin`` cut the whole scale.
    """

    legacy_one_sidedness_runs: frozenset[Path] = frozenset()
    scaler: Scaler = field(default_factory=Scaler)
    binnings: tuple[Binning, ...] = ("3bin", "6bin")
    three_bin: bool = False

    LEGACY_ONE_SIDEDNESS_LEVELS = 5
    CURRENT_ONE_SIDEDNESS_LEVELS = 11

    # MBFC's numeric factuality behind the nominal label, on 0..10 where *lower*
    # is more factual.
    TRUTH_SCORE_COLUMN = "factual_reporting_score"
    FULL_SCALE_RANGE = (0.0, 10.0)

    def load(self, run_dirs: list[Path | str]) -> pd.DataFrame:
        """Load and pool several runs.

        Args:
            run_dirs: Directories holding a ``results.csv`` and an ``items.jsonl``.

        Returns:
            One row per successfully rated source, carrying the stage ratings,
            confidences, agent-extracted metadata and the ground-truth bins.
            Sources whose label has no 3-bin position are dropped when
            :attr:`three_bin` is set.
        """
        frames = [self._load_run(run_dir=Path(run_dir)) for run_dir in run_dirs]
        return pd.concat(frames, ignore_index=True)

    @classmethod
    def read_results(cls, path: Path | str) -> pd.DataFrame:
        # Namibia's ISO code is the literal string "NA".
        frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
        return frame.rename(columns=cls._rating_column_names())

    @staticmethod
    def _rating_column_names() -> dict[str, str]:
        prefix = FACTUALITY_RATING_COLUMNS.prefix
        names = {f"{prefix}factuality_score": "predicted_factuality"}
        for dimension, feature in FactualityMethod.FEATURES.items():
            names[f"{prefix}{dimension}_rating"] = feature
            names[f"{prefix}{dimension}_confidence"] = feature.replace(
                "pred_", "conf_", 1
            )
        return names

    def _load_run(self, run_dir: Path) -> pd.DataFrame:
        results = self.read_results(path=run_dir / "results.csv")
        results["index"] = range(len(results))
        results = results[results["predicted_factuality"].notna()]

        merged = results.merge(
            self._agent_metadata(run_dir=run_dir, results=results),
            on="index",
            how="inner",
        )
        merged["run"] = run_dir.name
        merged["run_dir"] = str(run_dir)
        merged["source_key"] = merged["source_url"].str.strip().str.lower()

        if run_dir in self.legacy_one_sidedness_runs:
            merged["pred_one_sidedness"] = self._stretch_legacy_one_sidedness(
                ratings=merged["pred_one_sidedness"]
            )

        if self.three_bin:
            merged = self._drop_unrepresentable(results=merged, run_dir=run_dir)

        merged["factuality_score"] = self._truth_score(results=merged, run_dir=run_dir)
        return self.add_target_bins(frame=merged)

    def add_target_bins(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Materialise the ``factuality_<binning>`` target columns on a frame.

        A row with no score therefore has no target: the bins are ``NaN`` and a
        warning names how many.

        Args:
            frame: Any frame carrying ``factuality_score`` or the raw
                ``factual_reporting_score`` it is clipped from.

        Returns:
            The same frame, with one ``factuality_<binning>`` column per entry of
            :attr:`binnings` written (overwriting them if they were already
            there, so a frame from the harmonised export is re-derived rather
            than trusted).
        """
        scores = self._scores_of(frame=frame)
        missing = int(scores.isna().sum())
        if missing:
            logger.warning(
                "%d of %d rows carry no %s, so they get no target bin",
                missing,
                len(frame),
                self.TRUTH_SCORE_COLUMN,
            )
        known = scores.notna()
        for binning in self.binnings:
            bins = pd.Series(np.nan, index=frame.index, dtype=float)
            bins[known] = self.scaler.rescale(
                labels=scores[known].tolist(),
                from_scale="full_scale",
                to_scale="reduced_scale",
                target_type="Factuality",
                binning=binning,
            )
            frame[f"factuality_{binning}"] = bins
        return frame

    def _scores_of(self, frame: pd.DataFrame) -> pd.Series:
        low, high = self.FULL_SCALE_RANGE
        for column in ("factuality_score", self.TRUTH_SCORE_COLUMN):
            if column in frame.columns:
                return frame[column].astype(float).clip(low, high)
        raise ValueError(
            f"neither factuality_score nor {self.TRUTH_SCORE_COLUMN} is present, "
            "so the target cannot be binned"
        )

    def representable_3bin(self, labels: Sequence[str]) -> np.ndarray:
        """Mask of the nominal labels the 3-bin factuality scale has a bin for.

        Args:
            labels: MBFC factuality labels, one per row.

        Returns:
            A boolean mask, ``True`` where the label has a 3-bin position.
        """
        reduced = self.scaler.nominal_to_reduced_numeric(
            list(labels), target_type="Factuality", current_binning="3bin"
        )
        return np.asarray(reduced) != 0.0

    def _drop_unrepresentable(
        self, results: pd.DataFrame, run_dir: Path
    ) -> pd.DataFrame:
        keep = self.representable_3bin(labels=results["factual_reporting"])
        dropped = int((~keep).sum())
        if dropped:
            logger.info(
                "%s: dropped %d of %d sources with no 3-bin position "
                "(very high / mostly factual / very low)",
                run_dir.name,
                dropped,
                len(results),
            )
        return results[keep].copy()

    def _truth_score(self, results: pd.DataFrame, run_dir: Path) -> pd.Series:
        low, high = self.FULL_SCALE_RANGE
        if self.TRUTH_SCORE_COLUMN not in results.columns:
            logger.info(
                "%s: no %s column, so its rows cannot be scored on the full scale",
                run_dir.name,
                self.TRUTH_SCORE_COLUMN,
            )
            return pd.Series(np.nan, index=results.index)
        return results[self.TRUTH_SCORE_COLUMN].astype(float).clip(low, high)

    def _stretch_legacy_one_sidedness(self, ratings: pd.Series) -> pd.Series:
        span = (self.CURRENT_ONE_SIDEDNESS_LEVELS - 1) / (
            self.LEGACY_ONE_SIDEDNESS_LEVELS - 1
        )
        return ratings * span

    @classmethod
    def _agent_metadata(cls, run_dir: Path, results: pd.DataFrame) -> pd.DataFrame:
        predicted = {"predicted_country", "predicted_media_type"}
        if predicted <= set(results.columns):
            return pd.DataFrame(
                {
                    "index": results["index"].to_numpy(),
                    "agent_country": results["predicted_country"]
                    .fillna("Unknown")
                    .to_numpy(),
                    "agent_media_type": results["predicted_media_type"]
                    .fillna("Unknown")
                    .to_numpy(),
                }
            )
        return cls._item_metadata(run_dir=run_dir)

    @staticmethod
    def _item_metadata(run_dir: Path) -> pd.DataFrame:
        rows = []
        with (run_dir / "items.jsonl").open() as handle:
            for line in handle:
                item = json.loads(line)
                factuality = (item.get("credibility") or {}).get("factuality") or {}
                dimensions = factuality.get("dimension_scores") or {}
                if not dimensions:
                    continue
                transparency = dimensions.get("transparency", {})
                rows.append(
                    {
                        "index": item["index"],
                        "agent_country": str(transparency.get("country") or "Unknown"),
                        "agent_media_type": str(
                            transparency.get("media_type") or "Unknown"
                        ),
                    }
                )
        return pd.DataFrame(rows)


@dataclass
class BiasRunLoader:
    """Reads one or more multi-stage *bias* run directories into a tidy frame.

    Attributes:
        binnings: The binnings to materialise as ``bias_<binning>`` columns.
        three_bin: Target the 3-bin scale, which holds only left / center /
            right. The left-center ``[-5, -2]`` and right-center ``[2, 5]``
            bands have no bin there, so sources whose ``bias_score`` falls in
            them are dropped instead of being folded into center. Off by
            default, which keeps ``bias_3bin`` collapsing at the +/-5
            cut-points.
        dimensions: The dimensions whose ratings a run must carry; a
            baseline run carries only its one.
    """

    scaler: Scaler = field(default_factory=Scaler)
    binnings: tuple[Binning, ...] = ("3bin", "5bin", "7bin")
    three_bin: bool = False
    dimensions: tuple[str, ...] = BIAS_DIMENSIONS

    TRUTH_COLUMN = "bias_score"

    def load(self, run_dirs: list[Path | str]) -> pd.DataFrame:
        """Load and pool several runs.

        Args:
            run_dirs: Directories holding a ``results.csv``.

        Returns:
            One row per successfully rated source, carrying the stage ratings,
            confidences and the ground-truth bins. Rows whose prediction failed
            or whose ground truth is missing are dropped, as are the
            center-leaning ones when :attr:`three_bin` is set.
        """
        frames = [
            self.load_results(path=Path(run_dir) / "results.csv")
            for run_dir in run_dirs
        ]
        return pd.concat(frames, ignore_index=True)

    @classmethod
    def read_results(cls, path: Path | str) -> pd.DataFrame:
        # Namibia's ISO code is the literal string "NA".
        frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
        return frame.rename(columns=cls._rating_column_names())

    @staticmethod
    def _rating_column_names() -> dict[str, str]:
        prefix = BIAS_RATING_LAYOUT.prefix
        names = {f"{prefix}bias_score": "predicted_bias"}
        for dimension, feature in BiasMethod.FEATURES.items():
            names[f"{prefix}{dimension}_rating"] = feature
            names[f"{prefix}{dimension}_confidence"] = feature.replace(
                BIAS_RATING_PREFIX, "bias_conf_", 1
            )
        return names

    def load_results(self, path: Path | str) -> pd.DataFrame:
        """Load one run's ``results.csv``; see :meth:`load`.

        Returns:
            One row per successfully rated source with a ground truth.

        Raises:
            ValueError: If the file lacks the truth, the prediction or a rating.
        """
        path = Path(path)
        run_dir = path.parent
        results = self.read_results(path=path)
        missing = [
            column
            for column in (
                self.TRUTH_COLUMN,
                "predicted_bias",
                *(f"{BIAS_RATING_PREFIX}{dimension}" for dimension in self.dimensions),
            )
            if column not in results.columns
        ]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")

        results = results[
            results["predicted_bias"].notna() & results[self.TRUTH_COLUMN].notna()
        ].copy()
        results["run"] = run_dir.name
        results["run_dir"] = str(run_dir)
        results["source_key"] = results["source_url"].str.strip().str.lower()

        results[self.TRUTH_COLUMN] = (
            results[self.TRUTH_COLUMN].astype(float).clip(-10.0, 10.0)
        )
        if self.three_bin:
            results = self._drop_unrepresentable(results=results, run_dir=run_dir)

        truth = results[self.TRUTH_COLUMN].tolist()
        for binning in self.binnings:
            results[f"bias_{binning}"] = self.scaler.rescale(
                labels=truth,
                from_scale="full_scale",
                to_scale="reduced_scale",
                target_type="Bias",
                binning=binning,
            )
        return results.reset_index(drop=True)

    def _drop_unrepresentable(
        self, results: pd.DataFrame, run_dir: Path
    ) -> pd.DataFrame:
        keep = ~results[self.TRUTH_COLUMN].map(
            lambda score: self.scaler.is_unrepresentable(
                score=score, target_type="Bias", binning="3bin"
            )
        )
        dropped = int((~keep).sum())
        if dropped:
            logger.info(
                "%s: dropped %d of %d sources with no 3-bin position "
                "(left-center / right-center)",
                run_dir.name,
                dropped,
                len(results),
            )
        return results[keep].copy()


class StageFeatures(ABC):
    """Builds the model matrix from a run-loader frame."""

    RATING_PREFIX: ClassVar[str]
    CONFIDENCE_PREFIX: ClassVar[str]
    DIMENSIONS: ClassVar[tuple[str, ...]]
    TARGET_TYPE: ClassVar[TargetType]
    FEATURE_BINNING: ClassVar[Binning]
    CATEGORICAL: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        dimensions: Sequence[str] | None = None,
        categorical: Sequence[str] | None = None,
        binning: Binning | None = None,
        scaler: Scaler | None = None,
    ) -> None:
        self.dimensions = list(self.DIMENSIONS if dimensions is None else dimensions)
        self.categorical = list(
            self.CATEGORICAL if categorical is None else categorical
        )
        self.binning = self.FEATURE_BINNING if binning is None else binning
        self.scaler = scaler if scaler is not None else Scaler()

    def build(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Assemble ratings, confidences, cross-dimension summaries and metadata.

        Args:
            frame: Tidy frame as returned by the matching run loader.

        Returns:
            A feature frame whose categorical columns are named in
            :attr:`categorical` and whose remaining columns are numeric.
        """
        ratings = frame[
            [f"{self.RATING_PREFIX}{dimension}" for dimension in self.dimensions]
        ].astype(float)
        features = ratings.copy()

        weights = np.column_stack(
            [
                self._confidence(frame=frame, dimension=dimension)
                for dimension in self.dimensions
            ]
        )
        for dimension in self.dimensions:
            column = f"{self.CONFIDENCE_PREFIX}{dimension}"
            if column in frame.columns and frame[column].nunique() > 1:
                features[f"cf_{dimension}"] = self._confidence(
                    frame=frame, dimension=dimension
                )

        values = ratings.to_numpy()
        for name, column in self.summaries(values=values, weights=weights).items():
            features[name] = column
        features["mean_conf"] = weights.mean(axis=1)

        for column in self.categorical:
            features[column] = frame[column].to_numpy()
        return features.reset_index(drop=True)

    @abstractmethod
    def summaries(
        self, values: np.ndarray, weights: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Return the cross-dimension summary columns for this dimension's scale.

        Args:
            values: ``(n_sources, n_dimensions)`` ratings, kept dimensions only.
            weights: The matching confidence weights.

        Returns:
            The summary columns, keyed by feature name.
        """

    @staticmethod
    def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return (values * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)

    def reduced(self, values: np.ndarray) -> np.ndarray:
        """Bin each individual rating with the :class:`Scaler`'s own cut-points.

        Args:
            values: ``(n_sources, n_dimensions)`` ratings on the full scale.

        Returns:
            The matching 1-based bin indices, same shape.
        """
        flat = self.scaler.rescale(
            labels=values.ravel().tolist(),
            from_scale="full_scale",
            to_scale="reduced_scale",
            target_type=self.TARGET_TYPE,
            binning=self.binning,
        )
        return np.asarray(flat, dtype=float).reshape(values.shape)

    @property
    def n_bins(self) -> int:
        return len(BIN_SCHEMES[self.TARGET_TYPE, self.binning].names)

    def _confidence(self, frame: pd.DataFrame, dimension: str) -> np.ndarray:
        column = f"{self.CONFIDENCE_PREFIX}{dimension}"
        if column not in frame.columns:
            return np.zeros(len(frame))
        return confidence_column(frame[column])


class FactualityFeatures(StageFeatures):
    """Feature block for the five factuality dimensions (``0..10``, higher = worse)."""

    RATING_PREFIX = "pred_"
    CONFIDENCE_PREFIX = "conf_"
    DIMENSIONS = DIMENSIONS
    TARGET_TYPE = "Factuality"
    FEATURE_BINNING = "3bin"
    CATEGORICAL: ClassVar[tuple[str, ...]] = ()

    def summaries(
        self, values: np.ndarray, weights: np.ndarray
    ) -> dict[str, np.ndarray]:
        severe = self.reduced(values) >= self.n_bins
        return {
            "mean": values.mean(axis=1),
            "conf_weighted_mean": self._weighted_mean(values=values, weights=weights),
            "spread": values.max(axis=1) - values.min(axis=1),
            "n_severe": severe.sum(axis=1),
        }


class BiasFeatures(StageFeatures):
    """Feature block for the five bias dimensions (``-10..10``, negative = left)."""

    RATING_PREFIX = "bias_pred_"
    CONFIDENCE_PREFIX = "bias_conf_"
    DIMENSIONS = BIAS_DIMENSIONS
    TARGET_TYPE = "Bias"
    FEATURE_BINNING = "5bin"

    def summaries(
        self, values: np.ndarray, weights: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {
            "mean": values.mean(axis=1),
            "conf_weighted_mean": self._weighted_mean(values=values, weights=weights),
        }


class OrdinalAggregator(BaseEstimator, ClassifierMixin):
    """Maps a set of stage ratings onto an ordered bin label.

    Attributes:
        min_category_frequency: Categories rarer than this are pooled into an
            ``infrequent`` level by the one-hot encoder.
    """

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        min_category_frequency: int = 3,
    ) -> None:
        self.estimator = estimator
        self.min_category_frequency = min_category_frequency

    def _build_pipeline(self, categorical: list[str]) -> Pipeline:
        estimator = (
            clone(self.estimator)
            if self.estimator is not None
            else ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=2, random_state=0, max_depth=20
            )
        )
        encoder = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=self.min_category_frequency,
                        sparse_output=False,
                    ),
                    categorical,
                )
            ],
            remainder="passthrough",
        )
        return Pipeline([("encode", encoder), ("estimate", estimator)])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> OrdinalAggregator:
        """Fit the aggregator.

        The categorical columns are detected from the frame's dtypes, so dropping
        one for an ablation needs no further configuration.

        Args:
            X: Feature frame from a :class:`StageFeatures` builder.
            y: Ground-truth bin indices, ascending in the target's own order.
        """
        categorical = [
            column
            for column in X.columns
            if not pd.api.types.is_numeric_dtype(X[column])
        ]
        self.classes_ = np.unique(np.asarray(y))
        encoded = np.searchsorted(self.classes_, np.asarray(y))
        self.pipeline_ = self._build_pipeline(categorical=categorical).fit(X, encoded)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the predicted distribution over the ordered bins."""
        return self.pipeline_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the median of the predicted distribution, i.e. the MAE-optimal bin."""
        return self.median_of(
            probabilities=self.predict_proba(X), classes=self.classes_
        )

    @staticmethod
    def median_of(probabilities: np.ndarray, classes: np.ndarray) -> np.ndarray:
        """Pick the smallest class whose cumulative probability reaches 0.5."""
        order = np.argsort(classes)
        ordered = np.asarray(classes)[order]
        cumulative = np.cumsum(probabilities[:, order], axis=1)
        position = (cumulative < 0.5).sum(axis=1).clip(0, len(ordered) - 1)
        return ordered[position]


class FactualityAggregator(OrdinalAggregator):
    ...


class BiasAggregator(OrdinalAggregator):
    ...


@dataclass
class BaseAggregationEvaluator(ABC):
    """Group-aware, repeated, stratified cross-validation of an aggregator.

    Attributes:
        n_splits: Folds per repeat, or ``0`` to fit on every row and score the
            same rows. That is an in-sample number: a floor on what
            cross-validation would report, useful for a rule with nothing to
            fit or for reading a fit's own residuals, and never to be put in a
            table beside an out-of-fold score. ``1`` is refused -- one fold is
            neither a split nor the whole.
        n_repeats: How many times the whole split is redrawn. Ignored when
            :attr:`n_splits` is ``0``, since there is nothing to redraw.
        bins: The target's bin scheme, used to label confusion matrices. Defaults
            to the 3-bin factuality target; pass :data:`BIAS_5BIN` for bias.
        features: The feature builder a dimension ablation rebuilds from.
        aggregator: The aggregator an ablation defaults to.
        confidence_edges: Default bands for :meth:`stratify`, since the two axes
            report confidence on different scales.
    """

    n_splits: int = 5
    n_repeats: int = 5
    bins: BinScheme = FACTUALITY_3BIN
    features: type[StageFeatures] = FactualityFeatures
    aggregator: type[OrdinalAggregator] = FactualityAggregator
    confidence_edges: Sequence[float] = DEFAULT_CONFIDENCE_EDGES

    def __post_init__(self) -> None:
        if self.n_splits < 0 or self.n_splits == 1:
            raise ValueError(
                f"n_splits={self.n_splits}: use 0 to fit and score on every row, "
                "or at least 2 folds to cross-validate"
            )

    @property
    def in_sample(self) -> bool:
        return self.n_splits == 0

    @classmethod
    def for_bias(
        cls, bins: BinScheme = BIAS_5BIN, n_splits: int = 5, n_repeats: int = 5
    ) -> BaseAggregationEvaluator:
        """Return an evaluator wired for the bias dimension.

        Args:
            bins: The bias target's bin scheme (``BIAS_3BIN``/``5BIN``/``7BIN``).
            n_splits: Folds per repeat, or ``0`` for in-sample scoring.
            n_repeats: How many times the whole split is redrawn.
        """
        return cls(
            n_splits=n_splits,
            n_repeats=n_repeats,
            bins=bins,
            features=BiasFeatures,
            aggregator=BiasAggregator,
            confidence_edges=BIAS_CONFIDENCE_EDGES,
        )

    @abstractmethod
    def _strata(self, y: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def _predict(self, model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
        ...

    @abstractmethod
    def _fit_target(self, model: BaseEstimator, y: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def _metrics(self, predictions: np.ndarray, y: np.ndarray) -> dict[str, float]:
        ...

    @abstractmethod
    def _bins_of(self, values: np.ndarray) -> np.ndarray:
        ...

    def splits(self, y: np.ndarray, groups: np.ndarray, repeat: int = 0):
        """Yield the train/test indices of one repeat, grouped by source."""
        if self.in_sample:
            everything = np.arange(len(y))
            yield everything, everything
            return
        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits, shuffle=True, random_state=repeat
        )
        yield from splitter.split(np.zeros(len(y)), self._strata(y=y), groups)

    def cross_val_predict(
        self,
        model: BaseEstimator,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        y_fit: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return out-of-fold predictions, one row per repeat.

        In-sample there is one row: the repeats redraw the split, and with no
        split there is nothing to redraw, so ``mae_std`` comes out ``0``.

        Args:
            model: The estimator to clone and fit per fold.
            X: The feature frame.
            y: The ground truth the predictions are scored against.
            groups: Source keys, so folds stay group-aware.
            y_fit: The target to fit on, when it differs from *y*. Defaults to
                :meth:`_fit_target`.
        """
        y = np.asarray(y)
        target = np.asarray(
            self._fit_target(model=model, y=y) if y_fit is None else y_fit
        )
        repeats = 1 if self.in_sample else self.n_repeats
        predictions = np.zeros((repeats, len(y)))
        for repeat in range(repeats):
            for train, test in self.splits(y=y, groups=groups, repeat=repeat):
                fitted = clone(model).fit(X.iloc[train], target[train])
                predictions[repeat, test] = self._predict(model=fitted, X=X.iloc[test])
        return predictions

    def score(
        self,
        model: BaseEstimator,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        y_fit: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Cross-validate and summarise MAE, MSE and accuracy.

        The units of MAE and MSE follow the subclass: bin units for
        :class:`AggregationEvaluator`, MBFC points for
        :class:`FullScaleAggregationEvaluator`.
        """
        y = np.asarray(y)
        predictions = self.cross_val_predict(
            model=model, X=X, y=y, groups=groups, y_fit=y_fit
        )
        return self._metrics(predictions=predictions, y=y)

    def confusion(self, y: np.ndarray, predictions: np.ndarray) -> pd.DataFrame:
        """Confusion matrix of one set of predictions, labelled by :attr:`bins`.

        An empty input yields an all-zero matrix rather than an error, so an empty
        stratum still plots.
        """
        labels = self.bins.labels
        matrix = (
            confusion_matrix(
                self._bins_of(values=y),
                self._bins_of(values=predictions),
                labels=list(labels),
            )
            if len(y)
            else np.zeros((len(labels), len(labels)), dtype=int)
        )
        return pd.DataFrame(
            matrix,
            index=[f"true {name}" for name in self.bins.names],
            columns=[f"pred {name}" for name in self.bins.names],
        )

    def stratify(
        self,
        y: np.ndarray,
        predictions: np.ndarray,
        values: np.ndarray,
        edges: Sequence[float] | None = None,
    ) -> list[Stratum]:
        """Split predictions into bands of *values* and score each band.

        Args:
            y: The ground truth, on whatever scale the evaluator scores.
            predictions: One row of out-of-fold predictions.
            values: The quantity to band on, e.g. the ``mean_conf`` column.
            edges: Band boundaries; the first band is closed on the left.
                Defaults to :attr:`confidence_edges`, which follows the axis the
                evaluator was built for.

        Returns:
            One :class:`Stratum` per band, empty bands included so the bands stay
            comparable across models.
        """
        y = np.asarray(y)
        predictions = np.asarray(predictions)
        edges = self.confidence_edges if edges is None else edges
        labels = [f"{low:.2f}-{high:.2f}" for low, high in zip(edges, edges[1:])]
        bands = pd.cut(
            np.asarray(values), bins=list(edges), labels=labels, include_lowest=True
        )
        strata = []
        for label in labels:
            mask = np.asarray(bands == label)
            size = int(mask.sum())
            strata.append(
                Stratum(
                    label=label,
                    size=size,
                    mae=(
                        float(np.abs(predictions[mask] - y[mask]).mean())
                        if size
                        else float("nan")
                    ),
                    confusion=self.confusion(y[mask], predictions[mask]),
                )
            )
        return strata

    def ablate_dimensions(
        self,
        frame: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        model: BaseEstimator | None = None,
        dimensions: Sequence[str] | None = None,
        drop_size: int = 1,
    ) -> pd.DataFrame:
        """Score the model with every set of ``drop_size`` dimensions removed.

        Args:
            frame: Tidy frame as returned by the matching run loader.
            y: Ground-truth bin indices.
            groups: Source keys, so folds stay group-aware.
            model: The aggregator to score; defaults to :attr:`aggregator`.
            dimensions: The dimensions of the full model, each of which is
                considered for dropping; defaults to every dimension of
                :attr:`features`. The features are built in this order.
            drop_size: How many dimensions to remove at once.

        Returns:
            One row per dropped set (joined with ``" + "``) with its MAE and the
            change against the full model, worst (most damaging to drop) first.
            The full model is the first row of ``delta`` 0.
        """
        model = model if model is not None else self.aggregator()
        dimensions = list(
            self.features.DIMENSIONS if dimensions is None else dimensions
        )
        if not 1 <= drop_size < len(dimensions):
            raise ValueError(
                f"drop_size must be in 1..{len(dimensions) - 1}, got {drop_size}"
            )

        def mae_of(kept: Sequence[str]) -> float:
            features = self.features(dimensions=list(kept)).build(frame)
            return self.score(model=model, X=features, y=y, groups=groups)["mae"]

        full = mae_of(dimensions)
        rows = [{"dropped": "nothing (full model)", "mae": full, "delta": 0.0}]
        for dropped in combinations(dimensions, drop_size):
            kept = [other for other in dimensions if other not in dropped]
            mae = mae_of(kept)
            rows.append(
                {"dropped": " + ".join(dropped), "mae": mae, "delta": mae - full}
            )
        return (
            pd.DataFrame(rows)
            .sort_values("delta", ascending=False)
            .reset_index(drop=True)
        )


@dataclass
class AggregationEvaluator(BaseAggregationEvaluator):
    """Scores bin predictions against bin ground truth, in bin units."""

    def _strata(self, y: np.ndarray) -> np.ndarray:
        return y

    def _predict(self, model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
        return model.predict(X)

    def _fit_target(self, model: BaseEstimator, y: np.ndarray) -> np.ndarray:
        if getattr(model, "FIT_SCALE", "reduced_scale") == "full_scale":
            raise TypeError(
                f"{type(model).__name__} fits on the full scale, and this "
                "evaluator only has the binned truth to fit it on. Score it "
                "with FullScaleAggregationEvaluator, which carries the raw "
                "MBFC score."
            )
        return y

    def _bins_of(self, values: np.ndarray) -> np.ndarray:
        return values

    def _metrics(self, predictions: np.ndarray, y: np.ndarray) -> dict[str, float]:
        errors = np.abs(predictions - y)
        return {
            "mae": float(errors.mean(axis=1).mean()),
            "mae_std": float(errors.mean(axis=1).std()),
            "mse": float(((predictions - y) ** 2).mean(axis=1).mean()),
            "accuracy": float((predictions == y).mean(axis=1).mean()),
        }


@dataclass
class FullScaleAggregationEvaluator(BaseAggregationEvaluator):
    """Scores full-scale predictions against the raw MBFC score, in MBFC points.

    A model qualifies if it exposes ``full_scale(X)`` -- the whole
    :class:`FactualityScoreRule` and :class:`BiasScoreRule` families do -- or
    if it is an sklearn regressor.
    An ordinal classifier does not: mapping its bin back to a midpoint would
    invent a precision it never had, so it is rejected rather than scored.

    Note that factuality's full scale runs the other way from intuition (``0`` is
    *Very High*, ``10`` *Very Low*), so a factuality MAE reads as MBFC
    failed-fact-check points off, not as "factuality missed by".

    Attributes:
        full_scale_range: Bounds the truth and the predictions are clamped to
            before binning for accuracy and confusion matrices. Bias runs
            ``-10..10``; pass ``(0.0, 10.0)`` for factuality.
    """

    full_scale_range: tuple[float, float] = (-10.0, 10.0)

    @classmethod
    def for_factuality(
        cls,
        bins: BinScheme = FACTUALITY_3BIN,
        n_splits: int = 5,
        n_repeats: int = 5,
    ) -> FullScaleAggregationEvaluator:
        """Return an evaluator wired for the factuality dimension.

        Args:
            bins: The factuality target's bin scheme.
            n_splits: Folds per repeat, or ``0`` for in-sample scoring.
            n_repeats: How many times the whole split is redrawn.

        Returns:
            The configured evaluator, scoring on ``0..10``.
        """
        return cls(
            n_splits=n_splits,
            n_repeats=n_repeats,
            bins=bins,
            full_scale_range=(0.0, 10.0),
        )

    @property
    def cut_points(self) -> ScalerCutPoints:
        return ScalerCutPoints(
            binning=self.bins.binning,
            target_type=self.bins.target_type,
            full_scale_range=self.full_scale_range,
        )

    def _bins_of(self, values: np.ndarray) -> np.ndarray:
        return self.cut_points.bin(np.asarray(values, dtype=float))

    def _strata(self, y: np.ndarray) -> np.ndarray:
        return self._bins_of(values=y)

    @staticmethod
    def _reader(model: BaseEstimator):
        if hasattr(model, "full_scale"):
            return model.full_scale
        return model.predict if is_regressor(model) else None

    def _predict(self, model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._reader(model=model)(X), dtype=float)

    def _fit_target(self, model: BaseEstimator, y: np.ndarray) -> np.ndarray:
        if self._reader(model=model) is None:
            raise TypeError(
                f"{type(model).__name__} predicts bins, not full-scale scores. "
                "This evaluator needs a model exposing full_scale(X) (every "
                "FactualityScoreRule and BiasScoreRule does) or an sklearn "
                "regressor. Scoring a bin "
                "index against a raw MBFC score would report a "
                "plausible-looking number that means nothing; use "
                "AggregationEvaluator for a bin model."
            )
        fits_bins = (
            hasattr(model, "full_scale")
            and getattr(model, "FIT_SCALE", "reduced_scale") != "full_scale"
        )
        return self._bins_of(values=y) if fits_bins else y

    def _metrics(self, predictions: np.ndarray, y: np.ndarray) -> dict[str, float]:
        errors = np.abs(predictions - y)
        truth_bins = self._bins_of(values=y)
        hits = np.asarray(
            [self._bins_of(values=row) == truth_bins for row in predictions]
        )
        return {
            "mae": float(errors.mean(axis=1).mean()),
            "mae_std": float(errors.mean(axis=1).std()),
            "mse": float(((predictions - y) ** 2).mean(axis=1).mean()),
            "accuracy": float(hits.mean(axis=1).mean()),
        }


class FactualityScoreRule(BaseEstimator, ClassifierMixin, ABC):
    """A rule that reduces the factuality dimensions to one score, then bins it.

    Attributes:
        binning: The factuality binning to cut into; must match the binning of
            the target the rule is scored against.
    """

    FULL_SCALE_RANGE: ClassVar[tuple[float, float]] = (0.0, 10.0)
    RATING_PREFIX: ClassVar[str] = "pred_"

    def __init__(self, binning: Binning = "3bin") -> None:
        self.binning = binning
        self.scaler = Scaler()

    @abstractmethod
    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Reduce the frame's ratings to one full-scale score per row."""

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> FactualityScoreRule:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return ScalerCutPoints(
            binning=self.binning,
            target_type="Factuality",
            full_scale_range=self.FULL_SCALE_RANGE,
            scaler=self.scaler,
        ).bin(self.score(X))

    def full_scale(self, X: pd.DataFrame) -> np.ndarray:
        return self.score(X)

    @classmethod
    def _ratings(cls, X: pd.DataFrame) -> list[str]:
        return [column for column in X.columns if column.startswith(cls.RATING_PREFIX)]


class MeanRuleBaseline(FactualityScoreRule):
    def score(self, X: pd.DataFrame) -> np.ndarray:
        return X[self._ratings(X)].to_numpy(dtype=float).mean(axis=1)


class WeightedMeanRuleBaseline(FactualityScoreRule):
    """Confidence-weighted mean of the dimensions, then bin with the Scaler.

    A dimension without a ``cf_`` column (its confidence never varies, e.g.
    transparency) weighs 1.0. A row whose weights are all zero falls back to the
    unweighted mean.
    """

    def score(self, X: pd.DataFrame) -> np.ndarray:
        ratings = self._ratings(X)
        values = X[ratings].to_numpy(dtype=float)
        weights = np.column_stack(
            [
                X[f"cf_{column.removeprefix('pred_')}"].to_numpy(dtype=float)
                if f"cf_{column.removeprefix('pred_')}" in X.columns
                else np.ones(len(X))
                for column in ratings
            ]
        )
        total = weights.sum(axis=1)
        return np.where(
            total > 0,
            (values * weights).sum(axis=1) / np.maximum(total, 1e-9),
            values.mean(axis=1),
        )


@dataclass(frozen=True)
class ScalerCutPoints:
    """The production cut-points, delegated to the :class:`Scaler`.

    Attributes:
        full_scale_range: Bounds a score is clamped to before binning.
    """

    binning: Binning
    target_type: TargetType = "Bias"
    full_scale_range: tuple[float, float] = (-10.0, 10.0)
    scaler: Scaler = field(default_factory=Scaler)

    def bin(self, scores: np.ndarray) -> np.ndarray:
        low, high = self.full_scale_range
        return np.asarray(
            self.scaler.rescale(
                labels=list(np.clip(np.asarray(scores, dtype=float), low, high)),
                from_scale="full_scale",
                to_scale="reduced_scale",
                target_type=self.target_type,
                binning=self.binning,
            )
        )


class BiasScoreRule(BaseEstimator, ClassifierMixin, ABC):
    """A rule that reduces the signed dimensions to one score, then bins it.

    Attributes:
        binning: The bias binning to cut into; must match the target the
            aggregator is scored against.
        FIT_SCALE: The scale :class:`FullScaleAggregationEvaluator` fits this
            rule on. Ignored by rules with nothing to fit.
    """

    FIT_SCALE: ClassVar[Scale] = "reduced_scale"
    FULL_SCALE_RANGE: ClassVar[tuple[float, float]] = (-10.0, 10.0)
    RATING_PREFIX: ClassVar[str] = BIAS_RATING_PREFIX

    def __init__(self, binning: Binning = "5bin") -> None:
        self.binning = binning
        self.scaler = Scaler()

    @abstractmethod
    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Reduce the frame's signed ratings to one full-scale score per row."""

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> BiasScoreRule:
        if y is not None:
            self.classes_ = np.unique(np.asarray(y, dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return ScalerCutPoints(binning=self.binning, scaler=self.scaler).bin(
            self.full_scale(X)
        )

    def full_scale(self, X: pd.DataFrame) -> np.ndarray:
        return self.score(X)

    @classmethod
    def _ratings(cls, X: pd.DataFrame) -> list[str]:
        return bias_rating_columns(X)


class BiasMeanRuleBaseline(BiasScoreRule):
    def score(self, X: pd.DataFrame) -> np.ndarray:
        return X[bias_rating_columns(X)].to_numpy(dtype=float).mean(axis=1)


class BiasWeightedMeanRuleBaseline(BiasScoreRule):
    """Confidence-weighted mean of the signed dimensions, then bin.

    A dimension without a ``cf_`` column weighs 1.0, and a row whose weights are
    all zero falls back to the unweighted mean.
    """

    def score(self, X: pd.DataFrame) -> np.ndarray:
        ratings = bias_rating_columns(X)
        values = X[ratings].to_numpy(dtype=float)
        weights = np.column_stack(
            [
                X[f"cf_{column.removeprefix(BIAS_RATING_PREFIX)}"].to_numpy(dtype=float)
                if f"cf_{column.removeprefix(BIAS_RATING_PREFIX)}" in X.columns
                else np.ones(len(X))
                for column in ratings
            ]
        )
        total = weights.sum(axis=1)
        return np.where(
            total > 0,
            (values * weights).sum(axis=1) / np.maximum(total, 1e-9),
            values.mean(axis=1),
        )


@dataclass
class StageWeightOLS:
    """Least-squares weights for one stage's dimensions, with their inference.

    Attributes:
        alpha: Two-sided significance level of the reported intervals.
        cluster: Use cluster-robust (CR1) standard errors when a source appears
            more than once. Ignored when each source appears once, and when
            :meth:`fit` is given no groups.
        categorical: Columns to one-hot encode alongside the ratings.
        min_category_size: Levels with fewer rows than this are pooled into
            ``other`` before the reference level is chosen.
        confidence_interactions: Also fit ``rating x confidence`` beside each
            rating, so the weight a dimension carries is allowed to depend on
            how sure that dimension was.
    """

    RATING_PREFIX: ClassVar[str] = ""
    OTHER: ClassVar[str] = "other"

    alpha: float = 0.05
    cluster: bool = True
    categorical: Sequence[str] = ()
    min_category_size: int = 10
    confidence_interactions: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> StageWeightOLS:
        """Fit the model and derive every reported quantity from it.

        Rows whose target or regressors are not finite are dropped before the
        fit -- a run that never recorded a numeric score would otherwise turn
        every coefficient into ``nan`` in silence. :attr:`n_dropped_` and the
        ``n`` of :attr:`diagnostics` say how many were used.

        Args:
            X: Feature frame; the ``RATING_PREFIX`` columns are read as the
                ratings, plus whatever :attr:`categorical` names.
            y: The target the weights are fitted against, which sets the unit of
                every reported number.
            groups: Source keys, so repeated sources can be clustered. Omit when
                every row is its own source.
        """
        self.columns_ = [
            column for column in X.columns if column.startswith(self.RATING_PREFIX)
        ]
        interactions = self._interactions(X=X)
        dummies = self._dummies(X=X)
        regressors = pd.concat(
            [
                X[self.columns_].astype(float).reset_index(drop=True),
                interactions,
                dummies,
            ],
            axis=1,
        )
        target = np.asarray(y, dtype=float)

        keep = np.isfinite(target) & np.isfinite(regressors.to_numpy()).all(axis=1)
        self.n_dropped_ = int((~keep).sum())
        regressors, target = regressors[keep], target[keep]
        groups = None if groups is None else np.asarray(groups)[keep]

        self.names_ = (
            ["intercept"]
            + [column.removeprefix(self.RATING_PREFIX) for column in self.columns_]
            + list(interactions.columns)
            + list(dummies.columns)
        )
        self.regressors_ = regressors.to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(self.regressors_)), self.regressors_])
        n_rows, n_params = design.shape

        self.params_ = np.linalg.lstsq(design, target, rcond=None)[0]
        self.residuals_ = target - design @ self.params_
        gram_inverse = np.linalg.pinv(design.T @ design)

        codes = self._clusters(groups=groups, n_rows=n_rows)
        if codes is None:
            self.n_clusters_ = None
            self.df_ = n_rows - n_params
            scale = float(self.residuals_ @ self.residuals_) / self.df_
            self.covariance_ = gram_inverse * scale
        else:
            self.n_clusters_ = int(len(np.unique(codes)))
            self.df_ = self.n_clusters_ - 1
            self.covariance_ = self._cluster_covariance(
                design=design, gram_inverse=gram_inverse, codes=codes
            )

        self.n_rows_ = n_rows
        self.n_params_ = n_params
        self.target_ = target
        return self

    def _interactions(self, X: pd.DataFrame) -> pd.DataFrame:
        self.interaction_columns_: list[str] = []
        if not self.confidence_interactions:
            return pd.DataFrame(index=range(len(X)))
        columns: dict[str, np.ndarray] = {}
        for column in self.columns_:
            dimension = column.removeprefix(self.RATING_PREFIX)
            confidence = f"cf_{dimension}"
            if confidence not in X.columns:
                continue
            self.interaction_columns_.append(f"{dimension} x confidence")
            columns[f"{dimension} x confidence"] = X[column].to_numpy(dtype=float) * X[
                confidence
            ].to_numpy(dtype=float)
        return pd.DataFrame(columns, index=range(len(X)))

    def _dummies(self, X: pd.DataFrame) -> pd.DataFrame:
        self.references_: dict[str, str] = {}
        self.blocks_: dict[str, list[str]] = {}
        columns: dict[str, np.ndarray] = {}
        for column in self.categorical:
            if column not in X.columns:
                continue
            values = X[column].astype(str).reset_index(drop=True)
            counts = values.value_counts()
            common = counts[counts >= self.min_category_size].index
            pooled = values.where(values.isin(common), other=self.OTHER)
            levels = pooled.value_counts()
            self.references_[column] = str(levels.index[0])
            self.blocks_[column] = [f"{column}={level}" for level in levels.index[1:]]
            for level in levels.index[1:]:
                columns[f"{column}={level}"] = (pooled == level).to_numpy(dtype=float)
        return pd.DataFrame(columns, index=range(len(X)))

    def _clusters(self, groups: np.ndarray | None, n_rows: int) -> np.ndarray | None:
        if groups is None or not self.cluster:
            return None
        codes = pd.factorize(np.asarray(groups))[0]
        return None if len(np.unique(codes)) == n_rows else codes

    def _cluster_covariance(
        self, design: np.ndarray, gram_inverse: np.ndarray, codes: np.ndarray
    ) -> np.ndarray:
        n_rows, n_params = design.shape
        meat = np.zeros((n_params, n_params))
        for code in np.unique(codes):
            rows = codes == code
            scores = design[rows].T @ self.residuals_[rows]
            meat += np.outer(scores, scores)
        correction = (self.n_clusters_ / (self.n_clusters_ - 1)) * (
            (n_rows - 1) / (n_rows - n_params)
        )
        return gram_inverse @ meat @ gram_inverse * correction

    @property
    def standard_errors_(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance_))

    @property
    def summary(self) -> pd.DataFrame:
        """One row per parameter: the weight, how precise it is, and its VIF.

        Returns:
            A frame indexed by parameter name, carrying ``coef``, ``std_err``,
            ``t``, ``p_value``, the two interval bounds named after the
            percentiles they are (``ci_2.5%`` at the default alpha), and
            ``vif`` -- ``nan`` on the intercept, which no regressor explains.
        """
        errors = self.standard_errors_
        t_values = self.params_ / errors
        critical = stats.t.ppf(1 - self.alpha / 2, self.df_)
        low, high = 100 * self.alpha / 2, 100 * (1 - self.alpha / 2)
        return pd.DataFrame(
            {
                "coef": self.params_,
                "std_err": errors,
                "t": t_values,
                "p_value": 2 * stats.t.sf(np.abs(t_values), self.df_),
                f"ci_{low:g}%": self.params_ - critical * errors,
                f"ci_{high:g}%": self.params_ + critical * errors,
                "vif": np.concatenate([[np.nan], self._variance_inflation()]),
            },
            index=pd.Index(self.names_, name="parameter"),
        )

    def _variance_inflation(self) -> np.ndarray:
        if self.regressors_.shape[1] < 2:
            return np.full(self.regressors_.shape[1], np.nan)
        inflations = []
        for index in range(self.regressors_.shape[1]):
            others = np.delete(self.regressors_, index, axis=1)
            design = np.column_stack([np.ones(len(others)), others])
            column = self.regressors_[:, index]
            fitted = design @ np.linalg.lstsq(design, column, rcond=None)[0]
            inflations.append(1 / max(1 - self._r_squared(column, fitted), 1e-12))
        return np.asarray(inflations)

    @staticmethod
    def _r_squared(truth: np.ndarray, fitted: np.ndarray) -> float:
        centred = truth - truth.mean()
        return 1 - float(((truth - fitted) ** 2).sum() / (centred @ centred))

    @property
    def diagnostics(self) -> pd.Series:
        r_squared = self._r_squared(self.target_, self.target_ - self.residuals_)
        df_model = self.n_params_ - 1
        df_residual = self.n_rows_ - self.n_params_
        f_statistic = (r_squared / df_model) / ((1 - r_squared) / df_residual)
        return pd.Series(
            {
                "n": float(self.n_rows_),
                "n_dropped": float(self.n_dropped_),
                "n_clusters": float(self.n_clusters_ or self.n_rows_),
                "df": float(self.df_),
                "r_squared": r_squared,
                "adj_r_squared": 1 - (1 - r_squared) * (self.n_rows_ - 1) / df_residual,
                "f": f_statistic,
                "f_p_value": float(stats.f.sf(f_statistic, df_model, df_residual)),
                "mae": float(np.abs(self.residuals_).mean()),
                "residual_std": float(
                    np.sqrt(self.residuals_ @ self.residuals_ / df_residual)
                ),
            }
        )

    @property
    def standard_error_type(self) -> str:
        return (
            "classical (homoskedastic)"
            if self.n_clusters_ is None
            else f"cluster-robust (CR1) by source, {self.n_clusters_} clusters"
        )

    def _wald(self, indices: Sequence[int], restriction: np.ndarray) -> pd.Series:
        indices = list(indices)
        deviation = self.params_[indices] - restriction
        covariance = self.covariance_[np.ix_(indices, indices)]
        wald = float(deviation @ np.linalg.pinv(covariance) @ deviation) / len(indices)
        return pd.Series(
            {
                "f": wald,
                "df_num": float(len(indices)),
                "df_denom": float(self.df_),
                "p_value": float(stats.f.sf(wald, len(indices), self.df_)),
            }
        )

    def test_mean_rule(self) -> pd.Series:
        """Wald test of the production rule: every rating ``1/n``, everything else ``0``."""
        n_dimensions = len(self.columns_)
        restriction = np.concatenate(
            [
                [0.0],
                np.full(n_dimensions, 1 / n_dimensions),
                np.zeros(self.n_params_ - 1 - n_dimensions),
            ]
        )
        return self._wald(indices=range(self.n_params_), restriction=restriction)

    def test_confidence_interactions(self) -> pd.Series:
        """Joint test that confidence changes no dimension's weight.

        Returns:
            The ``f`` statistic, its two degrees of freedom and its ``p_value``;
            empty when no interaction was fitted.
        """
        if not self.interaction_columns_:
            return pd.Series(dtype=float)
        indices = [self.names_.index(name) for name in self.interaction_columns_]
        return self._wald(indices=indices, restriction=np.zeros(len(indices)))

    def test_categorical(self) -> pd.DataFrame:
        """Joint test of each categorical: are all of its levels worth nothing?

        Returns:
            One row per categorical that survived encoding, carrying ``levels``
            (how many dummies), the ``reference`` they are contrasts against,
            and the ``f``/``p_value`` of dropping the block entirely.
        """
        rows = []
        for column, names in self.blocks_.items():
            if not names:
                continue
            indices = [self.names_.index(name) for name in names]
            test = self._wald(indices=indices, restriction=np.zeros(len(indices)))
            rows.append(
                {
                    "categorical": column,
                    "levels": len(names),
                    "reference": self.references_[column],
                    **test.to_dict(),
                }
            )
        return pd.DataFrame(rows)


@dataclass
class BiasWeightOLS(StageWeightOLS):
    """:class:`StageWeightOLS` over the signed bias dimensions (``-10..10``)."""

    RATING_PREFIX: ClassVar[str] = BIAS_RATING_PREFIX


@dataclass
class FactualityWeightOLS(StageWeightOLS):
    """:class:`StageWeightOLS` over the factuality dimensions (``0..10``).

    The scale runs the other way from intuition -- ``0`` is *Very High*, ``10``
    *Very Low* -- so a positive coefficient means the dimension pushes a source
    toward *less* factual, and the target is ``factual_reporting_score``, not a
    bin.
    """

    RATING_PREFIX: ClassVar[str] = "pred_"
    categorical: Sequence[str] = FactualityFeatures.CATEGORICAL


class RatingsDesign:
    """One fitted weight per sub-agent rating, and no other regressor.

    Attributes:
        estimator: The regressor to fit, cloned per fit. ``None`` means ordinary
            least squares, which makes the model exactly the production mean
            rule with its equal weights replaced by fitted ones.
    """

    RATING_PREFIX: ClassVar[str]
    WEIGHT_OLS: ClassVar[type[StageWeightOLS]]

    estimator: BaseEstimator | None

    def design(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[
            [column for column in X.columns if column.startswith(self.RATING_PREFIX)]
        ]

    def _fit_ratings(
        self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None
    ) -> None:
        design = self.design(X)
        self.columns_ = list(design.columns)
        self.design_ = design
        self.target_ = np.asarray(y, dtype=float)
        self.groups_ = groups
        estimator = (
            clone(self.estimator) if self.estimator is not None else LinearRegression()
        )
        self.estimator_ = estimator.fit(design, self.target_)

    def _fitted(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(
            self.estimator_.predict(self.design(X)[self.columns_]), dtype=float
        )

    @property
    def weights_(self) -> pd.Series:
        """The fitted weights as shares of their total, i.e. against ``1/n``.

        Raises:
            AttributeError: If the estimator has no coefficients.
        """
        if not hasattr(self.estimator_, "coef_"):
            raise AttributeError(
                f"{type(self.estimator_).__name__} has no coefficients, so it has "
                "no weights to read against 1/n"
            )
        coefficients = np.asarray(self.estimator_.coef_, dtype=float)
        total = coefficients.sum()
        return pd.Series(
            coefficients / total if total else coefficients,
            index=[column.removeprefix(self.RATING_PREFIX) for column in self.columns_],
        )

    @property
    def inference_(self) -> StageWeightOLS:
        """This fit's own standard errors, intervals, p-values and VIFs.

        The unit follows the fit: a coefficient is MBFC points per point for a
        :class:`FactualityScoreRegressor` or :class:`BiasScoreRegressor`, and
        *bins* per point for a :class:`BinRatingsRegressor`, which regressed on
        a bin index. Both are in-sample on the rows the fit was given -- an
        interval is a statement about the fit, not a cross-validated score.

        Raises:
            AttributeError: If the estimator is not a linear fit, so there are
                no coefficients to put an interval around.
        """
        if not hasattr(self.estimator_, "coef_"):
            raise AttributeError(
                f"{type(self.estimator_).__name__} is not a linear fit, so it has "
                "no coefficients to report intervals for"
            )
        return self.WEIGHT_OLS(categorical=()).fit(
            self.design_, self.target_, groups=self.groups_
        )

    @property
    def summary(self) -> pd.DataFrame:
        """:attr:`inference_`'s parameter table: coef, std_err, t, p_value, CI, VIF."""
        return self.inference_.summary

    @property
    def comparable_to_the_mean_rule(self) -> bool:
        """Whether ``1/n`` is this fit's reference weight at all.

        Only on the full scale.
        """
        return getattr(self, "FIT_SCALE", "reduced_scale") == "full_scale"

    def weight_table(self) -> pd.DataFrame:
        """The loadings with the two readings of a wide interval flagged.

        One row per parameter, carrying the interval and ``spans 0`` -- whether
        this sample can tell the weight apart from unused. On a full-scale fit
        it also carries ``spans 1/n``, whether the weight can be told apart from
        the production rule's; see :attr:`comparable_to_the_mean_rule` for why
        that column is absent on a bin-index fit.
        """
        summary = self.inference_.summary.copy()
        low, high = summary.columns[4], summary.columns[5]
        if self.comparable_to_the_mean_rule:
            equal = 1 / len(self.columns_)
            summary["spans 1/n"] = [
                "-"
                if name == "intercept"
                else ("yes" if bottom <= equal <= top else "no")
                for name, bottom, top in zip(summary.index, summary[low], summary[high])
            ]
        summary["spans 0"] = [
            "yes" if bottom <= 0 <= top else "no"
            for bottom, top in zip(summary[low], summary[high])
        ]
        return summary


class ConfidenceScaledRatings:
    """Scales each rating by its own confidence before the fit.

    Mixed in before a :class:`RatingsDesign` regressor, it replaces the design's
    ratings by ``rating * cf_<dimension>``, so an unsure dimension pulls the
    fitted position less. A dimension without a ``cf_`` column counts as 1.
    """

    def design(self, X: pd.DataFrame) -> pd.DataFrame:
        ratings = super().design(X)
        confidences = np.column_stack(
            [
                X[confidence].to_numpy(dtype=float)
                if (confidence := f"cf_{column.removeprefix(self.RATING_PREFIX)}")
                in X.columns
                else np.ones(len(X))
                for column in ratings.columns
            ]
        )
        return pd.DataFrame(
            ratings.to_numpy(dtype=float) * confidences,
            columns=ratings.columns,
            index=ratings.index,
        )


class BinRatingsRegressor(RatingsDesign, BaseEstimator, ClassifierMixin, ABC):
    """Regress the ratings onto the bin index, then round onto the nearest bin."""

    def __init__(self, estimator: BaseEstimator | None = None) -> None:
        self.estimator = estimator

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None
    ) -> BinRatingsRegressor:
        """Fit on the bin index the evaluator hands a reduced-scale model.

        Args:
            X: Feature frame from a :class:`StageFeatures` builder.
            y: Ground-truth bin indices, ascending in the target's own order.
            groups: Source keys, used only by :attr:`inference_` for
                cluster-robust standard errors.
        """
        self.classes_ = np.unique(np.asarray(y, dtype=float))
        self._fit_ratings(X=X, y=y, groups=groups)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the fitted position rounded to the nearest bin it can hold."""
        return np.clip(
            np.rint(self._fitted(X)), self.classes_.min(), self.classes_.max()
        )


class FactualityBinRegressor(BinRatingsRegressor):
    """The factuality ratings regressed onto their bin index (higher = less factual)."""

    RATING_PREFIX: ClassVar[str] = "pred_"
    WEIGHT_OLS: ClassVar[type[StageWeightOLS]] = FactualityWeightOLS


class BiasBinRegressor(BinRatingsRegressor):
    """The signed bias ratings regressed onto their bin index (``-10..10``)."""

    RATING_PREFIX: ClassVar[str] = BIAS_RATING_PREFIX
    WEIGHT_OLS: ClassVar[type[StageWeightOLS]] = BiasWeightOLS


class FactualityScoreRegressor(RatingsDesign, FactualityScoreRule):
    """The factuality ratings regressed onto the raw ``factual_reporting_score``."""

    FIT_SCALE: ClassVar[Scale] = "full_scale"
    RATING_PREFIX: ClassVar[str] = "pred_"
    WEIGHT_OLS: ClassVar[type[StageWeightOLS]] = FactualityWeightOLS

    def __init__(
        self, estimator: BaseEstimator | None = None, binning: Binning = "3bin"
    ) -> None:
        super().__init__(binning=binning)
        self.estimator = estimator

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None
    ) -> FactualityScoreRegressor:
        """Fit the weights against the full-scale truth.

        Args:
            X: Feature frame; only the ``pred_`` columns are read.
            y: The raw ``factual_reporting_score``, as the evaluator hands a
                ``FIT_SCALE == "full_scale"`` model.
        """
        self._fit_ratings(X=X, y=y, groups=groups)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """The fitted score, clamped to the scale it was fitted on."""
        return np.clip(self._fitted(X), *self.FULL_SCALE_RANGE)


class ConfidenceWeightedFit:
    """Least-squares weights, intercept and scale on the confidence-weighted mean.

    For source i, with ratings x_id, the stage confidences c_id (the ``cf_``
    columns; a dimension without one, e.g. transparency, counts as 1) and a
    weight b_d per dimension,

        score_i = a + s * sum_d b_d * c_id * x_id  /  sum_d b_d * c_id

    fitted by least squares against the raw MBFC score and clamped to the
    scale. b = softmax([0, theta]) keeps the shares positive and summing to 1.
    With ``learn_confidence_map`` the confidences are remapped by a monotone g
    with g(0) = 0 and g(1) = 1, fitted jointly. With ``binary_confidences`` a
    confidence only says whether its dimension counts: g(c) = 0 for c = 0 and 1
    otherwise, so the mean runs over the dimensions with a confidence above
    zero. A row whose confidences are all zero falls back to the weights alone.

    Without ``calibrate`` a = 0 and s = 1 stay fixed, so the score is the
    weighted mean itself and only its shares are fitted:

        score_i = sum_d b_d * c_id * x_id  /  sum_d b_d * c_id

    Mixed in before a score rule (:class:`FactualityScoreRule`,
    :class:`BiasScoreRule`), which supplies the rating columns, the scale's
    bounds and the binning of ``predict``.

    Attributes:
        learn_confidence_map: Fit the monotone remap g of the confidence levels
            alongside the weights; off, g is the identity.
        calibrate: Fit the intercept a and the scale s around the weighted
            mean; off, they stay 0 and 1.
        binary_confidences: Read a confidence as 0 where it is 0 and as 1
            otherwise, which leaves no map to learn.
    """

    FIT_SCALE = "full_scale"
    CONFIDENCE_LEVELS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    learn_confidence_map: bool
    calibrate: bool = True
    binary_confidences: bool = False

    @classmethod
    def _confidence_map(cls, phi: np.ndarray) -> np.ndarray:
        steps = softmax(np.concatenate([[0.0], phi]))
        return np.concatenate([[0.0], np.cumsum(steps)])

    def _remap(self, confidences: np.ndarray, mapped: np.ndarray) -> np.ndarray:
        if self.binary_confidences:
            return (np.asarray(confidences) > 0).astype(float)
        return np.interp(confidences, self.CONFIDENCE_LEVELS, mapped)

    def _design(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        values = X[self.columns_].to_numpy(dtype=float)
        confidences = np.column_stack(
            [
                X[confidence].to_numpy(dtype=float)
                if confidence in self.confidences_
                else np.ones(len(X))
                for confidence in self._confidence_columns()
            ]
        )
        return values, confidences

    def _confidence_columns(self) -> list[str]:
        return [
            f"cf_{column.removeprefix(self.RATING_PREFIX)}" for column in self.columns_
        ]

    def reported_confidences(self, X: pd.DataFrame) -> np.ndarray:
        """The confidences of the dimensions the fit saw one for.

        Returns:
            ``(n_rows, n_reporting_dimensions)``, on the stages' ``0..1`` axis.
        """
        _, confidences = self._design(X)
        reporting = [
            column in self.confidences_ for column in self._confidence_columns()
        ]
        return confidences[:, reporting]

    def effective_shares(self, X: pd.DataFrame) -> np.ndarray:
        """Each dimension's share of every row's weighted mean.

        Returns:
            ``b_d * g(c_id)`` normalised per row, ``(n_rows, n_dimensions)``.
        """
        _, confidences = self._design(X)
        effective = self.weights_.to_numpy() * self._remap(
            confidences, self.confidence_map_.to_numpy()
        )
        return effective / effective.sum(axis=1, keepdims=True)

    @staticmethod
    def _combine(
        weights: np.ndarray, values: np.ndarray, confidences: np.ndarray
    ) -> np.ndarray:
        effective = weights * confidences
        total = effective.sum(axis=1)
        return np.where(
            total > 0,
            (effective * values).sum(axis=1) / np.maximum(total, 1e-12),
            values @ weights,
        )

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None
    ) -> ConfidenceWeightedFit:
        if self.learn_confidence_map and self.binary_confidences:
            raise ValueError("binary confidences leave no confidence map to learn")
        self.columns_ = self._ratings(X)
        self.confidences_ = [
            column for column in self._confidence_columns() if column in X.columns
        ]
        values, confidences = self._design(X)
        y = np.asarray(y, dtype=float)

        n_weights = len(self.columns_) - 1
        n_map = len(self.CONFIDENCE_LEVELS) - 2 if self.learn_confidence_map else 0
        affine = [0.0, 1.0] if self.calibrate else []
        n_affine = len(affine)

        def unpack(params: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
            intercept, scale = params[:n_affine] if n_affine else (0.0, 1.0)
            theta = params[n_affine : n_affine + n_weights]
            phi = params[n_affine + n_weights :]
            weights = softmax(np.concatenate([[0.0], theta]))
            mapped = (
                self._confidence_map(phi) if n_map else self.CONFIDENCE_LEVELS.copy()
            )
            return intercept, scale, weights, mapped

        def residuals(params: np.ndarray) -> np.ndarray:
            intercept, scale, weights, mapped = unpack(params)
            remapped = self._remap(confidences, mapped)
            return intercept + scale * self._combine(weights, values, remapped) - y

        result = least_squares(
            residuals, x0=np.concatenate([affine, np.zeros(n_weights + n_map)])
        )
        self.intercept_, self.scale_, weights, mapped = unpack(result.x)
        self.weights_ = pd.Series(weights, index=self.columns_)
        self.confidence_map_ = pd.Series(
            self._remap(self.CONFIDENCE_LEVELS, mapped), index=self.CONFIDENCE_LEVELS
        )
        self.result_ = result
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        values, confidences = self._design(X)
        remapped = self._remap(confidences, self.confidence_map_.to_numpy())
        return np.clip(
            self.intercept_
            + self.scale_ * self._combine(self.weights_.to_numpy(), values, remapped),
            *self.FULL_SCALE_RANGE,
        )


class ConfidenceWeightedLeastSquares(ConfidenceWeightedFit, FactualityScoreRule):
    """:class:`ConfidenceWeightedFit` on the factuality ratings (``0..10``).

    Fitted against the raw ``factual_reporting_score``.
    """

    def __init__(
        self,
        binning: Binning = "3bin",
        learn_confidence_map: bool = False,
        calibrate: bool = True,
        binary_confidences: bool = False,
    ) -> None:
        super().__init__(binning=binning)
        self.learn_confidence_map = learn_confidence_map
        self.calibrate = calibrate
        self.binary_confidences = binary_confidences


class BiasConfidenceWeightedLeastSquares(ConfidenceWeightedFit, BiasScoreRule):
    """:class:`ConfidenceWeightedFit` on the signed bias ratings (``-10..10``).

    Fitted against the raw ``bias_score``.
    """

    def __init__(
        self,
        binning: Binning = "5bin",
        learn_confidence_map: bool = False,
        calibrate: bool = True,
        binary_confidences: bool = False,
    ) -> None:
        super().__init__(binning=binning)
        self.learn_confidence_map = learn_confidence_map
        self.calibrate = calibrate
        self.binary_confidences = binary_confidences


class BiasScoreRegressor(RatingsDesign, BiasScoreRule):
    """The signed bias ratings regressed onto the raw ``bias_score``."""

    FIT_SCALE: ClassVar[Scale] = "full_scale"
    RATING_PREFIX: ClassVar[str] = BIAS_RATING_PREFIX
    WEIGHT_OLS: ClassVar[type[StageWeightOLS]] = BiasWeightOLS

    def __init__(
        self, estimator: BaseEstimator | None = None, binning: Binning = "5bin"
    ) -> None:
        super().__init__(binning=binning)
        self.estimator = estimator

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None
    ) -> BiasScoreRegressor:
        """Fit the weights against the raw ``bias_score``."""
        self._fit_ratings(X=X, y=y, groups=groups)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        low, high = ScalerCutPoints(
            binning=self.binning, scaler=self.scaler
        ).full_scale_range
        return np.clip(self._fitted(X), low, high)


class BiasConfidenceScaledScoreRegressor(ConfidenceScaledRatings, BiasScoreRegressor):
    """:class:`BiasScoreRegressor` on the ratings scaled by their confidences."""

    def __init__(
        self, estimator: BaseEstimator | None = None, binning: Binning = "5bin"
    ) -> None:
        super().__init__(estimator=estimator, binning=binning)
