from __future__ import annotations

import logging


from ace.credibility_estimation.methods.models import (
    Bias3Bin,
    Bias5Bin,
    Bias7Bin,
    BiasLevel,
    BinnedBias,
    BinnedCredibility,
    BinnedFactuality,
    Credibility,
    CredibilityLevel,
    Factuality3Bin,
    Factuality6Bin,
    FactualityLevel,
)
from ace.scoring.types import Binning, Scale, TargetType

logger = logging.getLogger(__name__)


class Scaler:
    CREDIBILITY_HIGH_MIN = 6.0
    CREDIBILITY_MEDIUM_MIN = 3.0

    UNREPRESENTABLE_BANDS: dict[
        tuple[TargetType, Binning], tuple[tuple[float, float], ...]
    ] = {
        ("Bias", "3bin"): ((-5.0, -2.0), (2.0, 5.0)),
    }

    def is_unrepresentable(
        self, score: float, target_type: TargetType, binning: Binning
    ) -> bool:
        """Whether a full-scale score falls in a band *binning* has no bin for."""
        return any(
            low <= score <= high
            for low, high in self.UNREPRESENTABLE_BANDS.get((target_type, binning), ())
        )

    def bin(
        self,
        credibility: Credibility,
        factuality_binning: Binning,
        bias_binning: Binning,
    ) -> BinnedCredibility:
        return BinnedCredibility(
            score=self._credibility_level(credibility.score),
            factuality=BinnedFactuality(
                score=self.factuality_level(
                    credibility.factuality.score, factuality_binning
                ),
                binning=factuality_binning,
            ),
            bias=BinnedBias(
                score=self.bias_level(credibility.bias.score, bias_binning),
                binning=bias_binning,
            ),
        )

    def factuality_level(
        self, score: float | None, binning: Binning
    ) -> FactualityLevel | None:
        """Map a full-scale factuality score onto its binned nominal label."""
        if score is None:
            return None
        levels = {"3bin": Factuality3Bin, "6bin": Factuality6Bin}.get(binning)
        if levels is None:
            raise ValueError(
                f"{binning} binning not available for TargetType: Factuality"
            )
        bin_number = self._rescale_full_to_reduced([score], binning, "Factuality")[0]
        return list(levels)[int(bin_number) - 1]

    def bias_level(self, score: float | None, binning: Binning) -> BiasLevel | None:
        """Map a full-scale bias score onto its binned nominal label."""
        if score is None:
            return None
        levels = {"3bin": Bias3Bin, "5bin": Bias5Bin, "7bin": Bias7Bin}.get(binning)
        if levels is None:
            raise ValueError(f"{binning} binning not available for TargetType: Bias")
        bin_number = self._rescale_full_to_reduced([score], binning, "Bias")[0]
        return list(levels)[int(bin_number) - 1]

    def _credibility_level(self, score: float | None) -> CredibilityLevel | None:
        if score is None:
            return None
        if score >= self.CREDIBILITY_HIGH_MIN:
            return CredibilityLevel.HIGH
        if score >= self.CREDIBILITY_MEDIUM_MIN:
            return CredibilityLevel.MEDIUM
        return CredibilityLevel.LOW

    def nominal_to_reduced_numeric(
        self, nominal: list[str], target_type: TargetType, current_binning: Binning
    ) -> list[float]:
        if current_binning == "3bin":
            if target_type == "Factuality":
                mapping = {"low": 3.0, "mixed": 2.0, "high": 1.0}
            elif target_type == "Bias":
                mapping = {"left": 1.0, "center": 2.0, "right": 3.0}
            else:
                logger.error(f"Unsupported target type: {target_type}")
                raise ValueError()

        elif current_binning == "5bin":
            if target_type == "Factuality":
                raise ValueError(
                    "5bin binning not available for TargetType: Factuality"
                )
            elif target_type == "Bias":
                mapping = {
                    "left": 1.0,
                    "left_center": 2.0,
                    "center": 3.0,
                    "right_center": 4.0,
                    "right": 5.0,
                }
            else:
                raise ValueError()

        elif current_binning == "6bin":
            if target_type == "Factuality":
                mapping = {
                    "very_low": 6.0,
                    "low": 5.0,
                    "mixed": 4.0,
                    "mostly_factual": 3.0,
                    "high": 2.0,
                    "very_high": 1.0,
                }
            elif target_type == "Bias":
                raise ValueError("6bin binning not available for TargetType: Bias")
            else:
                raise ValueError()
        else:
            raise ValueError(f"Unsupported binning strategy: {current_binning}")

        return [
            mapping.get(self._normalise_label(value, target_type), float())
            for value in nominal
        ]

    def rescale(
        self,
        labels: list[float],
        from_scale: Scale,
        to_scale: Scale,
        target_type: TargetType,
        binning: Binning,
    ) -> list[float]:
        match to_scale:
            case "full_scale":
                match from_scale:
                    case "full_scale":
                        return labels
                    case "reduced_scale":
                        return self._rescale_reduced_to_full(
                            labels, binning, target_type
                        )
                    case "unit_scale":
                        return self._rescale_unit_to_full(labels, binning, target_type)
                    case _:
                        raise ValueError(f"Unsupported from_scale: {from_scale}")

            case "reduced_scale":
                match from_scale:
                    case "full_scale":
                        return self._rescale_full_to_reduced(
                            labels, binning, target_type
                        )
                    case "reduced_scale":
                        return labels
                    case "unit_scale":
                        return self._rescale_unit_to_reduced(
                            labels, binning, target_type
                        )
                    case _:
                        raise ValueError(f"Unsupported from_scale: {from_scale}")

            case "unit_scale":
                match from_scale:
                    case "full_scale":
                        return self._rescale_full_to_unit(labels, binning, target_type)
                    case "reduced_scale":
                        return self._rescale_reduced_to_unit(
                            labels, binning, target_type
                        )
                    case "unit_scale":
                        return labels
                    case _:
                        raise ValueError(f"Unsupported from_scale: {from_scale}")
            case _:
                raise ValueError(f"Unsupported target scale: {to_scale}")

    @staticmethod
    def _rescale_reduced_to_full(
        labels: list[float], binning: Binning, target_type: TargetType
    ) -> list[float]:
        match target_type:
            case "Factuality":
                match binning:
                    case "3bin":
                        mapping = {
                            1.0: 0.0,
                            2.0: 5.0,
                            3.0: 10.0,
                        }
                    case "6bin":
                        mapping = {
                            1.0: 0.5,
                            2.0: 1.5,
                            3.0: 2.5,
                            4.0: 5.5,
                            5.0: 9.0,
                            6.0: 10.0,
                        }
                    case _:
                        raise ValueError(
                            f"{binning} binning not available for TargetType: Factuality"
                        )
            case "Bias":
                match binning:
                    case "3bin":
                        mapping = {1.0: -7.5, 2.0: 0.0, 3.0: 7.5}
                    case "5bin":
                        mapping = {1.0: -7.5, 2.0: -3.5, 3.0: 0.0, 4.0: 3.5, 5.0: 7.5}
                    case "7bin":
                        mapping = {
                            1.0: -9.0,
                            2.0: -7.0,
                            3.0: -3.5,
                            4.0: 0.0,
                            5.0: 3.5,
                            6.0: 7.0,
                            7.0: 9.0,
                        }
                    case _:
                        raise ValueError(
                            f"{binning} binning not available for TargetType: Bias"
                        )
            case _:
                raise ValueError(f"Unsupported target type: {target_type}")

        return [mapping.get(value, float("nan")) for value in labels]

    @staticmethod
    def _rescale_reduced_to_unit(
        labels: list[float], binning: Binning, target_type: TargetType
    ) -> list[float]:
        match target_type:
            case "Factuality":
                match binning:
                    case "3bin":
                        mapping = {1.0: 0.1, 2.0: 0.5, 3.0: 0.9}
                    case "6bin":
                        mapping = {
                            1.0: 0.0,
                            2.0: 0.2,
                            3.0: 0.4,
                            4.0: 0.6,
                            5.0: 0.8,
                            6.0: 1.0,
                        }
                    case _:
                        raise ValueError(
                            f"{binning} binning not available for TargetType: Factuality"
                        )
            case "Bias":
                match binning:
                    case "3bin":
                        mapping = {1.0: 0.75, 2.0: 0.0, 3.0: 0.75}
                    case "5bin":
                        mapping = {1.0: 0.75, 2.0: 0.35, 3.0: 0.0, 4.0: 0.35, 5.0: 0.75}
                    case "7bin":
                        mapping = {
                            1.0: 0.90,
                            2.0: 0.70,
                            3.0: 0.35,
                            4.0: 0.0,
                            5.0: 0.35,
                            6.0: 0.70,
                            7.0: 0.90,
                        }
                    case _:
                        raise ValueError(
                            f"{binning} binning not available for TargetType: Bias"
                        )
            case _:
                raise ValueError(f"Unsupported target type: {target_type}")

        return [mapping.get(value, float("nan")) for value in labels]

    @staticmethod
    def _rescale_full_to_reduced(
        labels: list[float], binning: Binning, target_type: TargetType
    ) -> list[float]:
        match target_type:
            case "Factuality":
                match binning:
                    case "3bin":

                        def mapping(label: float) -> float:
                            if label >= 6.5:
                                return 3.0
                            elif label >= 4.5:
                                return 2.0
                            elif label >= 0.0:
                                return 1.0
                            elif label >= -0.001:
                                return 1.0
                            raise ValueError(
                                f"Label {label} is out of range for Factuality with 3bin binning."
                            )
                    case "6bin":

                        def mapping(label: float) -> float:
                            if label >= 8.5:
                                return 6.0
                            elif label >= 6.5:
                                return 5.0
                            elif label >= 4.5:
                                return 4.0
                            elif label >= 2.0:
                                return 3.0
                            elif label > 0.0:
                                return 2.0
                            elif label == 0.0:
                                return 1.0
                            raise ValueError(
                                f"Label {label} is out of range for Factuality with 6bin binning."
                            )
                    case _:
                        raise ValueError(
                            f"{binning} binning not available for TargetType: Factuality"
                        )
            case "Bias":
                match binning:
                    case "3bin":

                        def mapping(label: float) -> float:
                            if -10.0 <= label < -5.0:
                                return 1.0
                            elif label <= 5.0:
                                return 2.0
                            elif label <= 10.0:
                                return 3.0
                            raise ValueError(
                                f"Label {label} is out of range for Bias with 3bin binning."
                            )
                    case "5bin":

                        def mapping(label: float) -> float:
                            if -10.0 <= label < -5.0:
                                return 1.0
                            elif label <= -2.0:
                                return 2.0
                            elif label < 2.0:
                                return 3.0
                            elif label <= 5.0:
                                return 4.0
                            elif 5.0 <= label <= 10.0:
                                return 5.0
                            raise ValueError(
                                f"Label {label} is out of range for Bias with 5bin binning."
                            )
                    case "7bin":

                        def mapping(label: float) -> float:
                            if -10.0 <= label <= -8.0:
                                return 1.0
                            elif label <= -5.0:
                                return 2.0
                            elif label <= -2.0:
                                return 3.0
                            elif label <= 2.0:
                                return 4.0
                            elif label <= 5.0:
                                return 5.0
                            elif label <= 8.0:
                                return 6.0
                            elif label <= 10.0:
                                return 7.0
                            raise ValueError(
                                f"Label {label} is out of range for Bias with 7bin binning."
                            )
                    case _:
                        raise ValueError(
                            f"{binning} binning not available for TargetType: Bias"
                        )
            case _:
                raise ValueError(f"Unsupported target type: {target_type}")

        return [mapping(value) for value in labels]

    @staticmethod
    def _rescale_unit_to_full(
        labels: list[float], binning: Binning, target_type: TargetType
    ) -> list[float]:
        raise NotImplementedError(
            "Rescaling from unit scale to full scale is not implemented yet."
        )

    @staticmethod
    def _rescale_unit_to_reduced(
        labels: list[float], binning: Binning, target_type: TargetType
    ) -> list[float]:
        raise NotImplementedError(
            "Rescaling from unit scale to reduced scale is not implemented yet."
        )

    @staticmethod
    def _rescale_full_to_unit(
        labels: list[float], binning: Binning, target_type: TargetType
    ) -> list[float]:
        raise NotImplementedError(
            "Rescaling from full scale to unit scale is not implemented yet."
        )

    @staticmethod
    def _normalize_bias_label(label: str) -> str:
        label = label.replace("-", "_").replace(" ", "_").lower()
        match label:
            case "center":
                return label
            case "pro_science":
                return "center"
            case "least_biased":
                return "center"
            case "questionable":
                logger.warning(
                    "Questionable sources can be extreme left or extreme right"
                )
                return label
            case "conspiracy_pseudoscience":
                logger.warning(
                    "Conspiracy and pseudoscience sources can be extreme left or extreme right"
                )
                return label
            case _:
                return label

    @staticmethod
    def _normalise_label(label: str, target_type: TargetType) -> str:
        match target_type:
            case "Factuality":
                label = label.replace("-", "_").replace(" ", "_")
                return label.lower()
            case "Bias":
                return Scaler._normalize_bias_label(label)
            case _:
                logger.error(f"Unsupported target type: {target_type}")
                raise ValueError(f"Unsupported target type: {target_type}")
