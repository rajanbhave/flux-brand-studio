"""Pydantic v2 schemas for API serving, evaluation, and FinOps benchmarking."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ProviderName = Literal["bfl", "azure_bfl", "self_hosted"]
WorkerState = Literal["STARTING", "READY", "DRAINING", "FAILED", "STOPPED"]
PairwiseChoice = Literal["image_1", "image_2", "tie"]


class GenerateRequest(BaseModel):
    """Unified image generation contract across hosted and self-hosted backends."""

    provider: ProviderName = "self_hosted"
    model: str | None = None
    prompt: str = Field(..., min_length=1, max_length=4000)
    width: int = Field(default=1024, ge=64, le=2048)
    height: int = Field(default=1024, ge=64, le=2048)
    steps: int = Field(default=28, ge=1, le=100)
    guidance: float = Field(default=3.5, ge=0.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    lora_id: str | None = Field(default=None, min_length=1, max_length=128)
    lora_scale: float = Field(default=0.9, ge=0.0, le=2.0)
    return_base64: bool = True

    @field_validator("prompt")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("prompt must not be blank")
        return stripped

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_32(cls, value: int) -> int:
        if value % 32 != 0:
            raise ValueError(f"dimension {value} must be a multiple of 32")
        return value


class TelemetryBreakdown(BaseModel):
    """Per-request timing telemetry in milliseconds."""

    queue_ms: float = 0.0
    submit_ms: float = 0.0
    adapter_switch_ms: float = 0.0
    inference_ms: float = 0.0
    poll_ms: float = 0.0
    download_ms: float = 0.0
    encode_ms: float = 0.0
    total_ms: float = 0.0
    batch_size: int = 1
    cold_start: bool = False


class GenerateResponse(BaseModel):
    """Unified response payload returned by POST /v1/generate."""

    request_id: str
    provider: ProviderName
    model: str
    lora_id: str | None = None
    requested_seed: int | None = None
    effective_seed: int | None = None
    width: int
    height: int
    image_base64: str | None = None
    estimated_cost_usd: float
    telemetry: TelemetryBreakdown


class AdapterLoadRequest(BaseModel):
    """Manifest-constrained LoRA adapter registration payload."""

    lora_id: str = Field(..., pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    filename: str = Field(..., min_length=1, max_length=256)


class AdapterLoadResponse(BaseModel):
    lora_id: str
    resolved_path: str
    registered_adapters: list[str]


class SingleEvalScore(BaseModel):
    """Structured VLM single-image rubric result."""

    prompt_id: str
    candidate: str
    prompt_adherence: int | None = Field(default=None, ge=1, le=5)
    style_consistency: int | None = Field(default=None, ge=1, le=5)
    visual_quality: int | None = Field(default=None, ge=1, le=5)
    brand_invariants_matched: list[str] = Field(default_factory=list)
    brand_invariants_missed: list[str] = Field(default_factory=list)
    rationale: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    estimated_cost_usd: float = 0.0
    judge_error: str | None = None


class PairwiseEvalResult(BaseModel):
    """Balanced blind pairwise A/B judgment result."""

    prompt_id: str
    label_a: str
    label_b: str
    presented_order: tuple[str, str]
    is_repeat_reversed: bool = False
    raw_adherence_winner: PairwiseChoice | None = None
    raw_style_winner: PairwiseChoice | None = None
    raw_overall_winner: PairwiseChoice | None = None
    adherence_winner: str | None = None
    style_winner: str | None = None
    overall_winner: str | None = None
    rationale: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    estimated_cost_usd: float = 0.0
    judge_error: str | None = None


class EmbeddingMetrics(BaseModel):
    prompt_id: str
    candidate: str
    clip_score: float
    dino_style_similarity: float | None = None


class CorrelationStats(BaseModel):
    pearson_r: float | None = None
    spearman_rho: float | None = None
    sample_count: int = 0


class EvalSummary(BaseModel):
    eval_run_id: str
    prompt_count: int
    candidates: list[str]
    per_candidate_means: dict[str, dict[str, float | None]]
    per_category_means: dict[str, dict[str, dict[str, float | None]]]
    pairwise_summary: dict[str, dict[str, float | int | None]]
    correlations: dict[str, CorrelationStats]
    total_judge_cost_usd: float
    judge_error_count: int


class BenchmarkSample(BaseModel):
    provider: str
    scenario: str
    concurrency: int
    request_index: int
    success: bool
    error: str | None = None
    client_wall_ms: float = 0.0
    total_ms: float = 0.0
    queue_ms: float = 0.0
    inference_ms: float = 0.0
    poll_ms: float = 0.0
    cold_start: bool = False
    estimated_cost_usd: float = 0.0


class LatencyStats(BaseModel):
    provider: str
    scenario: str
    concurrency: int
    sample_count: int
    success_count: int
    error_rate: float
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    mean_ms: float | None = None
    mean_client_wall_ms: float | None = None
    mean_queue_ms: float | None = None
    mean_inference_ms: float | None = None
    mean_poll_ms: float | None = None
    throughput_img_per_min: float | None = None


class UtilizationTierResult(BaseModel):
    utilization: float
    monthly_capacity_images: int
    effective_cost_per_image_usd: float | None = None
    vs_bfl_pro_break_even_volume: int
    vs_bfl_pro_feasible: bool
    vs_bfl_dev_break_even_volume: int
    vs_bfl_dev_feasible: bool


class CostScenarioResult(BaseModel):
    instance_type: str
    billing_mode: Literal["on_demand", "spot"]
    hourly_gpu_usd: float
    monthly_storage_usd: float
    monthly_fixed_usd: float
    availability: float
    tiers: list[UtilizationTierResult]


class CostModelReport(BaseModel):
    pricing_as_of: str
    sec_per_image: float
    measured_images_per_sec: float
    bfl_pro_per_image_usd: float
    bfl_dev_per_image_usd: float
    scenarios: list[CostScenarioResult]
