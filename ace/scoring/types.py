from typing import Literal, TypeAlias


Metrics: TypeAlias = Literal["mse", "mae", "accuracy"]
TargetType: TypeAlias = Literal["Factuality", "Bias"]

Binning: TypeAlias = Literal["3bin", "5bin", "6bin", "7bin"]

Scale: TypeAlias = Literal["full_scale", "reduced_scale", "unit_scale"]
