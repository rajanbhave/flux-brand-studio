"""Base provider protocol, capability matrix, and image normalization helpers."""

from __future__ import annotations

import io
from typing import Any, Protocol

from PIL import Image

from flux_brand_studio.errors import UnsupportedParameterError, UpstreamProviderError
from flux_brand_studio.schemas import GenerateRequest, GenerateResponse


class ImageProvider(Protocol):
    """Unified async interface implemented by all generation backends."""

    name: str

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        """Generate PNG bytes and structured response metadata."""
        ...

    async def health(self) -> dict[str, Any]:
        """Return provider readiness and metadata."""
        ...

    async def list_adapters(self) -> list[str]:
        """Return registered adapter identifiers."""
        ...

    async def close(self) -> None:
        """Release underlying HTTP or compute resources."""
        ...


def validate_request_for_provider(
    req: GenerateRequest,
    *,
    azure_route_mode: str = "bfl_provider",
) -> None:
    """Enforce provider-specific parameter constraints before billable or GPU work."""
    if req.provider in ("bfl", "azure_bfl") and req.lora_id is not None:
        raise UnsupportedParameterError(
            f"Parameter 'lora_id' is not supported on hosted provider '{req.provider}'."
        )

    if req.provider == "bfl":
        if not (256 <= req.width <= 1440) or not (256 <= req.height <= 1440):
            raise UnsupportedParameterError(
                "BFL API dimensions 'width' and 'height' must be between 256 and 1440 pixels."
            )
    elif req.provider == "azure_bfl" and azure_route_mode == "openai_images":
        if req.seed is not None:
            raise UnsupportedParameterError(
                "Parameter 'seed' is not supported on Azure OpenAI-compatible images route; "
                "use azure_route_mode='bfl_provider' for seed control."
            )
        if not (256 <= req.width <= 1440) or not (256 <= req.height <= 1440):
            raise UnsupportedParameterError(
                "Azure BFL dimensions 'width' and 'height' must be between 256 and 1440 pixels."
            )


def normalize_image_to_png(
    raw_bytes: bytes,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
) -> bytes:
    """Validate decoded image bytes and normalize JPEG/WebP/PNG payloads into PNG."""
    if not raw_bytes:
        raise UpstreamProviderError("Upstream provider returned empty image payload.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
            if (
                expected_width is not None
                and expected_height is not None
                and rgb_img.size != (expected_width, expected_height)
            ):
                rgb_img = rgb_img.resize((expected_width, expected_height), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb_img.save(out, format="PNG")
            return out.getvalue()
    except Exception as exc:  # noqa: BLE001
        raise UpstreamProviderError(f"Failed to decode upstream image bytes: {exc}") from exc


def encode_pil_to_png(image: Image.Image) -> bytes:
    """Encode a PIL Image into PNG bytes."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
