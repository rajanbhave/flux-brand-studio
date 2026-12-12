"""Tests for Bedrock VLM Judge normalization, JSON retries, and balanced pairwise un-shuffling."""

from __future__ import annotations

import io
import json
from typing import Any

from PIL import Image

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import VLMJudgeError
from flux_brand_studio.evaluation.vlm_judge import (
    BedrockVLMJudge,
    build_balanced_pairwise_schedule,
    prepare_image_for_bedrock,
)


def _make_png(size: tuple[int, int] = (256, 256), *, noisy: bool = False) -> bytes:
    if noisy:
        import numpy as np

        rng = np.random.default_rng(7)
        arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
    else:
        img = Image.new("RGB", size, (245, 239, 224))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeBedrockClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self._responses.pop(0)


def test_prepare_image_for_bedrock_respects_size_and_dim() -> None:
    fmt, out = prepare_image_for_bedrock(_make_png((512, 512)), max_bytes=3_750_000, max_dim=8000)
    assert fmt == "png"
    assert len(out) <= 3_750_000

    # Force JPEG compression path with small max_bytes on incompressible random-pixel PNG
    fmt2, out2 = prepare_image_for_bedrock(_make_png((512, 512), noisy=True), max_bytes=40_000, max_dim=400)
    assert fmt2 == "jpeg"
    assert len(out2) <= 40_000


def test_score_single_fenced_json_retry_and_error_separation() -> None:
    fake = FakeBedrockClient(
        [
            {
                "output": {"message": {"content": [{"text": "not json at all"}]}},
                "usage": {"inputTokens": 100, "outputTokens": 20},
                "stopReason": "end_turn",
            },
            {
                "output": {
                    "message": {
                        "content": [
                            {
                                "text": '```json\n{"prompt_adherence": 5, "style_consistency": 4, "visual_quality": 5, '
                                '"brand_invariants_matched": ["keylines"], "brand_invariants_missed": [], "rationale": "Strong print."}\n```'
                            }
                        ]
                    }
                },
                "usage": {"inputTokens": 110, "outputTokens": 40},
                "stopReason": "end_turn",
            },
        ]
    )
    judge = BedrockVLMJudge(Settings(), bedrock_client=fake, max_retries=2)
    ref = _make_png()
    res = judge.score_single(
        prompt_id="p1",
        candidate="self_hosted_lora",
        image_bytes=ref,
        subject_prompt="a lighthouse",
        reference_images=[ref, ref, ref],
        brand_config={"brand_name": "KOVA Press", "judge_rubric_criteria": ["keylines"]},
    )
    assert res.judge_error is None
    assert res.prompt_adherence == 5
    assert res.style_consistency == 4
    assert res.retries == 1
    assert res.input_tokens == 210

    # Exhausted retries must produce judge_error and None scores (never coerced to 1).
    bad_client = FakeBedrockClient(
        [
            {
                "output": {"message": {"content": [{"text": "bad"}]}},
                "usage": {"inputTokens": 10, "outputTokens": 5},
                "stopReason": "end_turn",
            }
            for _ in range(3)
        ]
    )
    judge2 = BedrockVLMJudge(Settings(), bedrock_client=bad_client, max_retries=2)
    err_res = judge2.score_single(
        prompt_id="p2",
        candidate="base",
        image_bytes=ref,
        subject_prompt="a lighthouse",
        reference_images=[ref],
        brand_config={"brand_name": "KOVA Press"},
    )
    assert err_res.judge_error is not None
    assert err_res.prompt_adherence is None


def test_balanced_pairwise_schedule_and_remapping_all_three_winners() -> None:
    pids = [f"eval_{i:02d}" for i in range(20)]
    schedule = build_balanced_pairwise_schedule(pids, seed=42, repeat_count=6)
    primary = [s for s in schedule if not s[2]]
    repeats = [s for s in schedule if s[2]]
    assert len(primary) == 20
    assert sum(1 for _, flip, _ in primary if flip) == 10
    assert len(repeats) == 6

    payload = json.dumps(
        {
            "adherence_winner": "image_1",
            "style_winner": "image_2",
            "overall_winner": "tie",
            "rationale": "Image 1 sharper, Image 2 better ink grain.",
        }
    )
    fake = FakeBedrockClient(
        [
            {
                "output": {"message": {"content": [{"text": payload}]}},
                "usage": {"inputTokens": 200, "outputTokens": 50},
                "stopReason": "end_turn",
            },
            {
                "output": {"message": {"content": [{"text": payload}]}},
                "usage": {"inputTokens": 200, "outputTokens": 50},
                "stopReason": "end_turn",
            },
        ]
    )
    judge = BedrockVLMJudge(Settings(), bedrock_client=fake)
    img = _make_png()

    # Unflipped: image_1=base, image_2=lora
    r_unflipped = judge.judge_pairwise(
        prompt_id="p1",
        image_a=img,
        image_b=img,
        label_a="base",
        label_b="lora",
        subject_prompt="test",
        reference_images=[img],
        brand_config={"brand_name": "KOVA Press"},
        flip=False,
    )
    assert r_unflipped.presented_order == ("base", "lora")
    assert r_unflipped.adherence_winner == "base"
    assert r_unflipped.style_winner == "lora"
    assert r_unflipped.overall_winner == "tie"

    # Flipped: image_1=lora, image_2=base
    img_a = _make_png((256, 256), noisy=False)
    img_b = _make_png((256, 256), noisy=True)
    r_flipped = judge.judge_pairwise(
        prompt_id="p1",
        image_a=img_a,
        image_b=img_b,
        label_a="base",
        label_b="lora",
        subject_prompt="test",
        reference_images=[img],
        brand_config={"brand_name": "KOVA Press"},
        flip=True,
    )
    assert r_flipped.presented_order == ("lora", "base")
    assert r_flipped.adherence_winner == "lora"
    assert r_flipped.style_winner == "base"
    assert r_flipped.overall_winner == "tie"
    # Confirm distinct candidate bytes actually swapped in the Bedrock payload.
    flipped_blocks = [b["image"]["source"]["bytes"] for b in fake.calls[1]["messages"][0]["content"] if "image" in b]
    assert flipped_blocks[1] == img_b
    assert flipped_blocks[2] != img_b


def test_judge_preflight_catches_retired_model() -> None:
    import pytest

    class BrokenBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("ResourceNotFoundException: Model retired")

    judge = BedrockVLMJudge(Settings(), bedrock_client=BrokenBedrock())
    with pytest.raises(VLMJudgeError, match="preflight failed"):
        judge.preflight()
