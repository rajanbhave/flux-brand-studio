"""Optional Azure AI Foundry BFL provider (supports BFL provider route and OpenAI Images route)."""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from typing import Any

import httpx

from flux_brand_studio.config import Settings, load_pricing_config
from flux_brand_studio.errors import (
    AmbiguousSubmissionError,
    ProviderNotConfiguredError,
    UpstreamProviderError,
    UpstreamTimeoutError,
)
from flux_brand_studio.providers.base import normalize_image_to_png, validate_request_for_provider
from flux_brand_studio.schemas import GenerateRequest, GenerateResponse, TelemetryBreakdown


class AzureBFLProvider:
    """Async client for Azure AI Foundry hosted Black Forest Labs models."""

    name = "azure_bfl"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        pricing: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._endpoint = settings.azure_bfl_endpoint.rstrip("/")
        self._route_mode = settings.azure_bfl_route_mode
        self._auth_mode = settings.azure_bfl_auth_mode
        self._pricing = pricing or load_pricing_config()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=settings.azure_bfl_timeout_s)

    def _check_configured(self) -> None:
        if not self._endpoint or not self._settings.azure_bfl_api_key:
            raise ProviderNotConfiguredError(
                "AZURE_BFL_ENDPOINT and AZURE_BFL_API_KEY must be configured for azure_bfl."
            )

    def _auth_headers(self) -> dict[str, str]:
        key = self._settings.azure_bfl_api_key
        if self._auth_mode == "api_key":
            return {"api-key": key}
        return {"Authorization": f"Bearer {key}"}

    def _build_url_and_payload(self, req: GenerateRequest, deployment: str) -> tuple[str, dict[str, Any]]:
        api_version = self._settings.azure_bfl_api_version
        if self._route_mode == "openai_images":
            url = f"{self._endpoint}/openai/v1/images/generations?api-version={api_version}"
            payload: dict[str, Any] = {
                "model": deployment,
                "prompt": req.prompt,
                "n": 1,
                "size": f"{req.width}x{req.height}",
                "output_format": "png",
            }
            return url, payload

        model_path = self._settings.azure_bfl_model_path.strip("/")
        url = f"{self._endpoint}/providers/blackforestlabs/v1/{model_path}?api-version={api_version}"
        payload = {
            "model": deployment,
            "prompt": req.prompt,
            "width": req.width,
            "height": req.height,
            "output_format": "png",
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        return url, payload

    def _estimate_cost(self, deployment: str) -> float:
        models = self._pricing.get("azure_bfl", {}).get("models", {})
        return float(models.get(deployment, 0.03))

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        self._check_configured()
        validate_request_for_provider(req, azure_route_mode=self._route_mode)

        deployment = req.model or self._settings.azure_bfl_deployment
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        t_start = time.monotonic()
        url, payload = self._build_url_and_payload(req, deployment)
        headers = self._auth_headers()

        # Retry only explicit HTTP 429 rate limits; never blindly retry ambiguous timeouts/5xx.
        t_submit_0 = time.monotonic()
        resp: httpx.Response | None = None
        for attempt in range(3):
            try:
                resp = await self._client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self._settings.azure_bfl_timeout_s,
                )
            except httpx.TimeoutException as exc:
                raise AmbiguousSubmissionError(
                    f"Azure BFL request timed out; aborting without retry: {exc}"
                ) from exc
            except httpx.HTTPError as exc:
                raise UpstreamProviderError(f"Azure BFL transport error: {exc}") from exc

            if resp.status_code == 429 and attempt < 2:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (1.0 * (2**attempt))
                await asyncio.sleep(wait_s)
                continue
            break

        assert resp is not None
        submit_ms = (time.monotonic() - t_submit_0) * 1000.0

        if resp.status_code in (500, 502, 503, 504):
            raise AmbiguousSubmissionError(
                f"Azure BFL returned HTTP {resp.status_code}; aborting without duplicate POST."
            )
        if resp.status_code >= 400:
            raise UpstreamProviderError(
                f"Azure BFL failed with HTTP {resp.status_code}: {resp.text[:300]}"
            )

        data = resp.json()
        item = (data.get("data") or [{}])[0] if isinstance(data.get("data"), list) else data
        t_dl_0 = time.monotonic()
        raw_bytes: bytes | None = None
        if isinstance(item, dict) and item.get("b64_json"):
            raw_bytes = base64.b64decode(item["b64_json"])
        elif isinstance(item, dict) and item.get("url"):
            try:
                dl_resp = await self._client.get(item["url"], timeout=30.0)
                if dl_resp.status_code >= 400:
                    raise UpstreamProviderError(
                        f"Azure image URL download failed with HTTP {dl_resp.status_code}"
                    )
                raw_bytes = dl_resp.content
            except httpx.TimeoutException as exc:
                raise UpstreamTimeoutError(f"Azure image URL download timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                raise UpstreamProviderError(f"Azure image URL download failed: {exc}") from exc
        else:
            raise UpstreamProviderError(f"Azure BFL response missing data[0].b64_json or data[0].url: {data}")

        png_bytes = normalize_image_to_png(
            raw_bytes, expected_width=req.width, expected_height=req.height
        )
        download_ms = (time.monotonic() - t_dl_0) * 1000.0
        total_ms = (time.monotonic() - t_start) * 1000.0

        effective_seed = item.get("seed", req.seed) if isinstance(item, dict) else req.seed
        response = GenerateResponse(
            request_id=request_id,
            provider="azure_bfl",
            model=deployment,
            lora_id=None,
            requested_seed=req.seed,
            effective_seed=effective_seed,
            width=req.width,
            height=req.height,
            image_base64=base64.b64encode(png_bytes).decode("ascii") if req.return_base64 else None,
            estimated_cost_usd=self._estimate_cost(deployment),
            telemetry=TelemetryBreakdown(
                submit_ms=round(submit_ms, 2),
                download_ms=round(download_ms, 2),
                total_ms=round(total_ms, 2),
                batch_size=1,
                cold_start=False,
            ),
        )
        return png_bytes, response

    async def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": bool(self._endpoint and self._settings.azure_bfl_api_key),
            "route_mode": self._route_mode,
            "deployment": self._settings.azure_bfl_deployment,
        }

    async def list_adapters(self) -> list[str]:
        return []

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
