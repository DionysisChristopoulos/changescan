"""Baselines of Table 2 that run on a ChangeScan Index (no other model): change points on the state curves and
classify-then-compare. The Random row is `changescan.evaluation.random_baseline`. The baselines that need other models
(segmentation, change detection, MLLMs, Text-ITSR) are wrappers under `baselines/` at the repository root."""
from .change_points import CHANGE_POINTS, change_point_candidates
from .classify_compare import CLASSIFY_COMPARE, classify_compare_candidates

__all__ = ["CHANGE_POINTS", "change_point_candidates", "CLASSIFY_COMPARE", "classify_compare_candidates"]
