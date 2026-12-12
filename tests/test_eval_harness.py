"""Tests for end-to-end evaluation harness, cache invalidation, correlations, and eval grid."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import VLMJudgeError
from flux_brand_studio.evaluation.harness import (
    EvalCandidateSpec,
    compute_pearson,
    compute_spearman,
    run_evaluation,
)
from flux_brand_studio.evaluation.vlm_judge import BedrockVLMJudge
from flux_brand_studio.schemas import GenerateRequest, GenerateResponse, TelemetryBreakdown


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buf, format="PNG")
    return buf.getvalue()


class StubProvider:
    def __init__(self, name: str, color: tuple[int, int, int]) -> None:
        self.name = name
        self._color = color
        self.calls: list[GenerateRequest] = []

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        self.calls.append(req)
        b = _png_bytes(self._color)
        resp = GenerateResponse(
            request_id="req_stub",
            provider=req.provider,
            model=req.model or "stub",
            lora_id=req.lora_id,
            requested_seed=req.seed,
            effective_seed=req.seed,
            width=req.width,
            height=req.height,
            image_base64=None,
            estimated_cost_usd=0.01,
            telemetry=TelemetryBreakdown(total_ms=10.0),
        )
        return b, resp

    async def health(self) -> dict[str, Any]:
        return {"ok": True}

    async def list_adapters(self) -> list[str]:
        return ["kova_press"]

    async def close(self) -> None:
        return None


class StubBedrockClient:
    def __init__(self, *, fail_judgments: bool = False) -> None:
        self.fail_judgments = fail_judgments

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        text_prompt = kwargs["messages"][0]["content"][0]["text"]
        if text_prompt == "Reply OK.":
            return {"output": {"message": {"content": [{"text": "OK"}]}}, "stopReason": "end_turn"}
        if self.fail_judgments:
            return {
                "output": {"message": {"content": [{"text": "not json"}]}},
                "usage": {"inputTokens": 10, "outputTokens": 5},
                "stopReason": "end_turn",
            }
        if "Image 1 vs Image 2" in text_prompt:
            payload = {
                "adherence_winner": "tie",
                "style_winner": "image_2",
                "overall_winner": "image_2",
                "rationale": "Image 2 matches reference style.",
            }
        else:
            is_cand = "Candidate Image:" in str(kwargs["messages"][0]["content"])
            score = 4 if is_cand else 3
            payload = {
                "prompt_adherence": score,
                "style_consistency": score,
                "visual_quality": 4,
                "brand_invariants_matched": ["keylines"],
                "brand_invariants_missed": [],
                "rationale": "Consistent woodblock lines.",
            }
        return {
            "output": {"message": {"content": [{"text": json.dumps(payload)}]}},
            "usage": {"inputTokens": 100, "outputTokens": 40},
            "stopReason": "end_turn",
        }


class StubVisionScorer:
    def __init__(self) -> None:
        self._counter = 0

    def clip_prompt_score(self, image_bytes: bytes, prompt: str) -> float:
        self._counter += 1
        return 0.70 + 0.01 * self._counter

    def dino_style_score(self, image_bytes: bytes, reference_images: list[bytes]) -> float:
        return 0.65


def test_correlations_handle_zero_variance_and_small_n() -> None:
    assert compute_pearson([1.0, 2.0], [1.0, 2.0]) is None
    assert compute_pearson([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]) is None
    assert compute_pearson([0.1, 0.1, 0.1], [1.0, 2.0, 3.0]) is None
    assert compute_spearman([0.1, 0.1, 0.1], [1.0, 2.0, 3.0]) is None
    assert compute_pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    assert compute_spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0


@pytest.mark.asyncio
async def test_eval_aborts_when_all_judgments_fail(tmp_path: Path) -> None:
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    for i in range(3):
        (refs_dir / f"ref_{i}.png").write_bytes(_png_bytes((245, 239, 224)))

    judge = BedrockVLMJudge(Settings(), bedrock_client=StubBedrockClient(fail_judgments=True), max_retries=0)
    providers = {"self_hosted": StubProvider("self_hosted", (27, 59, 139))}
    cands = [EvalCandidateSpec("self_hosted_lora", "self_hosted", "flux-dev", "kova", 0.9, "trigger")]
    with pytest.raises(VLMJudgeError, match="All 2 VLM single-image judgments failed"):
        await run_evaluation(
            providers=providers,
            judge=judge,
            refs_dir=refs_dir,
            out_dir=tmp_path / "eval_fail",
            candidates=cands,
            max_prompts=2,
            width=256,
            height=256,
        )


@pytest.mark.asyncio
async def test_eval_harness_end_to_end_and_cache_invalidation(tmp_path: Path) -> None:
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    for i in range(3):
        (refs_dir / f"ref_{i}.png").write_bytes(_png_bytes((245, 239, 224)))

    out_dir = tmp_path / "eval_out"
    prov_sh = StubProvider("self_hosted", (27, 59, 139))
    prov_bfl = StubProvider("bfl", (230, 62, 38))
    providers = {"self_hosted": prov_sh, "bfl": prov_bfl}
    judge = BedrockVLMJudge(Settings(), bedrock_client=StubBedrockClient())

    cands_v1 = [
        EvalCandidateSpec("self_hosted_base_prompted", "self_hosted", "flux-dev", None, 0.0, "brand_suffix"),
        EvalCandidateSpec("self_hosted_lora", "self_hosted", "flux-dev", "kova_press", 0.9, "trigger", adapter_hash="hash_v1"),
        EvalCandidateSpec("hosted_bfl_prompted", "bfl", "flux-pro-1.1", None, 0.0, "brand_suffix"),
    ]

    res1 = await run_evaluation(
        providers=providers,
        judge=judge,
        refs_dir=refs_dir,
        out_dir=out_dir,
        candidates=cands_v1,
        vision_scorer=StubVisionScorer(),
        max_prompts=4,
        width=256,
        height=256,
    )
    assert len(prov_sh.calls) == 8  # 4 prompts * 2 self_hosted candidates
    assert (out_dir / "eval_results.json").is_file()
    assert (out_dir / "eval_report.md").is_file()
    assert (out_dir / "eval_grid.png").is_file()
    assert res1["summary"]["correlations"]["style_vs_dino"]["pearson_r"] is None  # zero variance in stub

    # Re-run with identical adapter_hash -> zero new provider calls (cache hit)
    prov_sh.calls.clear()
    await run_evaluation(
        providers=providers,
        judge=judge,
        refs_dir=refs_dir,
        out_dir=out_dir,
        candidates=cands_v1,
        vision_scorer=StubVisionScorer(),
        max_prompts=4,
        width=256,
        height=256,
    )
    assert len(prov_sh.calls) == 0

    # Mutate adapter_hash -> invalidates ONLY self_hosted_lora cache (4 calls)
    cands_v2 = [
        cands_v1[0],
        EvalCandidateSpec("self_hosted_lora", "self_hosted", "flux-dev", "kova_press", 0.9, "trigger", adapter_hash="hash_v2"),
        cands_v1[2],
    ]
    await run_evaluation(
        providers=providers,
        judge=judge,
        refs_dir=refs_dir,
        out_dir=out_dir,
        candidates=cands_v2,
        vision_scorer=StubVisionScorer(),
        max_prompts=4,
        width=256,
        height=256,
    )
    assert len(prov_sh.calls) == 4
    assert all(c.lora_id == "kova_press" for c in prov_sh.calls)
