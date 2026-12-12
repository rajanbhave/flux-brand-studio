"""Dual-signal evaluation harness (Bedrock VLM judge + CLIPScore/DINOv2 + comparison grids)."""

from flux_brand_studio.evaluation.embeddings import ClipDinoScorer, VisionMetricsScorer
from flux_brand_studio.evaluation.harness import compute_pearson, compute_spearman, run_evaluation
from flux_brand_studio.evaluation.vlm_judge import (
    BedrockVLMJudge,
    build_balanced_pairwise_schedule,
    prepare_image_for_bedrock,
)

__all__ = [
    "BedrockVLMJudge",
    "ClipDinoScorer",
    "VisionMetricsScorer",
    "build_balanced_pairwise_schedule",
    "compute_pearson",
    "compute_spearman",
    "prepare_image_for_bedrock",
    "run_evaluation",
]
