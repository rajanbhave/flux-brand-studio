"""AWS Bedrock Converse API VLM judge with image size normalization, retries, and balanced A/B."""

from __future__ import annotations

import io
import json
import random
import re
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from flux_brand_studio.config import Settings, load_pricing_config
from flux_brand_studio.errors import VLMJudgeError
from flux_brand_studio.schemas import PairwiseChoice, PairwiseEvalResult, SingleEvalScore

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class _RawSingleJudgment(BaseModel):
    prompt_adherence: int = Field(..., ge=1, le=5)
    style_consistency: int = Field(..., ge=1, le=5)
    visual_quality: int = Field(..., ge=1, le=5)
    brand_invariants_matched: list[str] = Field(default_factory=list)
    brand_invariants_missed: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)


class _RawPairwiseJudgment(BaseModel):
    adherence_winner: PairwiseChoice
    style_winner: PairwiseChoice
    overall_winner: PairwiseChoice
    rationale: str = Field(..., min_length=1)


def prepare_image_for_bedrock(
    img_bytes: bytes,
    *,
    max_bytes: int = 3_750_000,
    max_dim: int = 8000,
) -> tuple[str, bytes]:
    """Normalize image bytes to fit Bedrock Converse limits (<= 3.75 MB, <= 8000 px)."""
    with Image.open(io.BytesIO(img_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

        png_buf = io.BytesIO()
        rgb.save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()
        if len(png_bytes) <= max_bytes:
            return "png", png_bytes

        # Fall back to JPEG with progressive downscaling if PNG exceeds Bedrock's 3.75 MB limit.
        for quality in (92, 85, 75, 65):
            jpg_buf = io.BytesIO()
            rgb.save(jpg_buf, format="JPEG", quality=quality, optimize=True)
            jpg_bytes = jpg_buf.getvalue()
            if len(jpg_bytes) <= max_bytes:
                return "jpeg", jpg_bytes

        cur = rgb
        while True:
            cur = cur.resize((max(64, cur.width // 2), max(64, cur.height // 2)), Image.Resampling.LANCZOS)
            jpg_buf = io.BytesIO()
            cur.save(jpg_buf, format="JPEG", quality=70, optimize=True)
            jpg_bytes = jpg_buf.getvalue()
            if len(jpg_bytes) <= max_bytes or max(cur.size) <= 64:
                return "jpeg", jpg_bytes


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    if "{" in cleaned and "}" in cleaned:
        start = cleaned.index("{")
        end = cleaned.rindex("}") + 1
        return cleaned[start:end]
    return cleaned


def build_balanced_pairwise_schedule(
    prompt_ids: list[str],
    *,
    seed: int = 42,
    repeat_count: int = 6,
) -> list[tuple[str, bool, bool]]:
    """Return an exact 50/50 balanced (prompt_id, flip, is_repeat_reversed) schedule."""
    rng = random.Random(seed)
    n = len(prompt_ids)
    flips = [i < (n // 2) for i in range(n)]
    rng.shuffle(flips)
    schedule: list[tuple[str, bool, bool]] = [
        (pid, flip, False) for pid, flip in zip(prompt_ids, flips, strict=True)
    ]

    if repeat_count > 0 and n > 0:
        sample_k = min(repeat_count, n)
        indices = rng.sample(range(n), sample_k)
        for idx in indices:
            pid, flip, _ = schedule[idx]
            schedule.append((pid, not flip, True))
    return schedule


def _remap_choice(choice: PairwiseChoice, presented_order: tuple[str, str]) -> str:
    if choice == "image_1":
        return presented_order[0]
    if choice == "image_2":
        return presented_order[1]
    return "tie"


class BedrockVLMJudge:
    """Structured VLM judge using AWS Bedrock Converse API."""

    def __init__(
        self,
        settings: Settings,
        *,
        bedrock_client: Any | None = None,
        pricing: dict[str, Any] | None = None,
        max_retries: int = 2,
    ) -> None:
        self._settings = settings
        self._model_id = settings.bedrock_model_id
        self._pricing = pricing or load_pricing_config()
        self._max_retries = max_retries
        if bedrock_client is not None:
            self._client = bedrock_client
        else:
            session = boto3.Session(
                profile_name=settings.aws_profile or None,
                region_name=settings.aws_region,
            )
            self._client = session.client("bedrock-runtime")

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        bedrock_cfg = self._pricing.get("bedrock", {})
        in_rate = float(bedrock_cfg.get("input_per_1k_tokens_usd", 0.003))
        out_rate = float(bedrock_cfg.get("output_per_1k_tokens_usd", 0.015))
        return round((input_tokens / 1000.0) * in_rate + (output_tokens / 1000.0) * out_rate, 6)

    def preflight(self) -> dict[str, Any]:
        """Verify Bedrock judge model availability before running billable image generation."""
        try:
            resp = self._client.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": "Reply OK."}]}],
                inferenceConfig={"temperature": 0.0, "maxTokens": 8},
            )
            return {"ok": True, "model_id": self._model_id, "stop_reason": resp.get("stopReason")}
        except Exception as exc:  # noqa: BLE001
            raise VLMJudgeError(
                f"Bedrock VLM judge preflight failed for model '{self._model_id}': {exc}"
            ) from exc

    def _invoke_converse(
        self,
        *,
        content_blocks: list[dict[str, Any]],
        schema_cls: type[BaseModel],
    ) -> tuple[BaseModel | None, int, int, int, str | None]:
        total_in = 0
        total_out = 0
        last_err: str | None = None

        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.converse(
                    modelId=self._model_id,
                    messages=[{"role": "user", "content": content_blocks}],
                    inferenceConfig={"temperature": 0.0, "maxTokens": 1024},
                )
            except (ClientError, BotoCoreError, Exception) as exc:  # noqa: BLE001
                last_err = f"Bedrock API error: {exc}"
                continue

            usage = resp.get("usage", {})
            total_in += int(usage.get("inputTokens", 0))
            total_out += int(usage.get("outputTokens", 0))

            stop_reason = resp.get("stopReason")
            if stop_reason == "max_tokens":
                last_err = "Bedrock response truncated at maxTokens."
                continue

            msg_blocks = resp.get("output", {}).get("message", {}).get("content", [])
            raw_text = "".join(b.get("text", "") for b in msg_blocks if isinstance(b, dict))
            try:
                parsed_json = json.loads(_strip_json_fences(raw_text))
                validated = schema_cls.model_validate(parsed_json)
                return validated, total_in, total_out, attempt, None
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_err = f"Invalid judge JSON output: {exc}"

        return None, total_in, total_out, self._max_retries, last_err

    def score_single(
        self,
        *,
        prompt_id: str,
        candidate: str,
        image_bytes: bytes,
        subject_prompt: str,
        reference_images: list[bytes],
        brand_config: dict[str, Any],
    ) -> SingleEvalScore:
        criteria = "\n".join(f"- {c}" for c in brand_config.get("judge_rubric_criteria", []))
        blocks: list[dict[str, Any]] = [
            {
                "text": (
                    f"You are a strict visual evaluation judge for brand '{brand_config.get('brand_name', 'KOVA Press')}'.\n"
                    f"First, inspect the {len(reference_images)} Brand Reference images below.\n"
                    f"Brand Style Invariants:\n{criteria}\n\n"
                    f"Target Subject Prompt: \"{subject_prompt}\"\n"
                    "Evaluate the final Candidate Image against BOTH the Target Subject Prompt and the Brand Style Invariants.\n"
                    "Respond ONLY with valid JSON matching:\n"
                    '{"prompt_adherence": 1-5, "style_consistency": 1-5, "visual_quality": 1-5, '
                    '"brand_invariants_matched": ["..."], "brand_invariants_missed": ["..."], "rationale": "..."}'
                )
            }
        ]
        for idx, ref_bytes in enumerate(reference_images, start=1):
            fmt, norm = prepare_image_for_bedrock(ref_bytes)
            blocks.append({"text": f"Reference {idx}:"})
            blocks.append({"image": {"format": fmt, "source": {"bytes": norm}}})

        cand_fmt, cand_norm = prepare_image_for_bedrock(image_bytes)
        blocks.append({"text": "Candidate Image:"})
        blocks.append({"image": {"format": cand_fmt, "source": {"bytes": cand_norm}}})

        parsed, in_tok, out_tok, retries, err = self._invoke_converse(
            content_blocks=blocks, schema_cls=_RawSingleJudgment
        )
        cost = self._estimate_cost(in_tok, out_tok)
        if parsed is None:
            return SingleEvalScore(
                prompt_id=prompt_id,
                candidate=candidate,
                input_tokens=in_tok,
                output_tokens=out_tok,
                retries=retries,
                estimated_cost_usd=cost,
                judge_error=err or "Unknown judge failure",
            )

        assert isinstance(parsed, _RawSingleJudgment)
        return SingleEvalScore(
            prompt_id=prompt_id,
            candidate=candidate,
            prompt_adherence=parsed.prompt_adherence,
            style_consistency=parsed.style_consistency,
            visual_quality=parsed.visual_quality,
            brand_invariants_matched=parsed.brand_invariants_matched,
            brand_invariants_missed=parsed.brand_invariants_missed,
            rationale=parsed.rationale,
            input_tokens=in_tok,
            output_tokens=out_tok,
            retries=retries,
            estimated_cost_usd=cost,
            judge_error=None,
        )

    def judge_pairwise(
        self,
        *,
        prompt_id: str,
        image_a: bytes,
        image_b: bytes,
        label_a: str,
        label_b: str,
        subject_prompt: str,
        reference_images: list[bytes],
        brand_config: dict[str, Any],
        flip: bool,
        is_repeat_reversed: bool = False,
    ) -> PairwiseEvalResult:
        if flip:
            img_1_bytes, img_2_bytes = image_b, image_a
            presented_order = (label_b, label_a)
        else:
            img_1_bytes, img_2_bytes = image_a, image_b
            presented_order = (label_a, label_b)

        criteria = "\n".join(f"- {c}" for c in brand_config.get("judge_rubric_criteria", []))
        blocks: list[dict[str, Any]] = [
            {
                "text": (
                    f"You are an impartial visual judge comparing Image 1 vs Image 2 for brand '{brand_config.get('brand_name', 'KOVA Press')}'.\n"
                    f"Brand Style Invariants:\n{criteria}\n\n"
                    f"Target Subject Prompt: \"{subject_prompt}\"\n"
                    "Judge strictly on prompt adherence and style consistency relative to the Reference images.\n"
                    "Respond ONLY with valid JSON matching:\n"
                    '{"adherence_winner": "image_1"|"image_2"|"tie", '
                    '"style_winner": "image_1"|"image_2"|"tie", '
                    '"overall_winner": "image_1"|"image_2"|"tie", "rationale": "..."}'
                )
            }
        ]
        for idx, ref_bytes in enumerate(reference_images, start=1):
            fmt, norm = prepare_image_for_bedrock(ref_bytes)
            blocks.append({"text": f"Reference {idx}:"})
            blocks.append({"image": {"format": fmt, "source": {"bytes": norm}}})

        f1, b1 = prepare_image_for_bedrock(img_1_bytes)
        f2, b2 = prepare_image_for_bedrock(img_2_bytes)
        blocks.append({"text": "Image 1:"})
        blocks.append({"image": {"format": f1, "source": {"bytes": b1}}})
        blocks.append({"text": "Image 2:"})
        blocks.append({"image": {"format": f2, "source": {"bytes": b2}}})

        parsed, in_tok, out_tok, retries, err = self._invoke_converse(
            content_blocks=blocks, schema_cls=_RawPairwiseJudgment
        )
        cost = self._estimate_cost(in_tok, out_tok)
        if parsed is None:
            return PairwiseEvalResult(
                prompt_id=prompt_id,
                label_a=label_a,
                label_b=label_b,
                presented_order=presented_order,
                is_repeat_reversed=is_repeat_reversed,
                input_tokens=in_tok,
                output_tokens=out_tok,
                retries=retries,
                estimated_cost_usd=cost,
                judge_error=err or "Unknown pairwise judge failure",
            )

        assert isinstance(parsed, _RawPairwiseJudgment)
        return PairwiseEvalResult(
            prompt_id=prompt_id,
            label_a=label_a,
            label_b=label_b,
            presented_order=presented_order,
            is_repeat_reversed=is_repeat_reversed,
            raw_adherence_winner=parsed.adherence_winner,
            raw_style_winner=parsed.style_winner,
            raw_overall_winner=parsed.overall_winner,
            adherence_winner=_remap_choice(parsed.adherence_winner, presented_order),
            style_winner=_remap_choice(parsed.style_winner, presented_order),
            overall_winner=_remap_choice(parsed.overall_winner, presented_order),
            rationale=parsed.rationale,
            input_tokens=in_tok,
            output_tokens=out_tok,
            retries=retries,
            estimated_cost_usd=cost,
            judge_error=None,
        )
