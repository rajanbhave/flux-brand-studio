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
from flux_brand_studio.providers.base import (
    normalize_image_to_png,
    validate_external_https_url,
    validate_request_for_provider,
)
from flux_brand_studio.schemas import GenerateRequest, GenerateResponse, TelemetryBreakdown


class AzureBFLProvider:
    """Async client for Azure AI Foundry hosted Black Forest Labs models."""

    name = "azure_bfl"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        download_client: httpx.AsyncClient | None = None,
        pricing: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._endpoint = settings.azure_bfl_endpoint.rstrip("/")
        self._route_mode = settings.azure_bfl_route_mode
        self._auth_mode = settings.azure_bfl_auth_mode
        self._pricing = pricing or load_pricing_config()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=settings.azure_bfl_timeout_s)
        self._owns_dl_client = download_client is None
        self._download_client = download_client or httpx.AsyncClient(timeout=30.0)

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

    async def _download_url_with_retry(self, url: str, *, deadline: float) -> bytes:
        delay = 0.5
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UpstreamTimeoutError("Azure image URL download exceeded deadline.")
            try:
                dl_resp = await self._download_client.get(url, timeout=min(remaining, 20.0))
            except httpx.TimeoutException as exc:
                if attempt == 2:
                    raise UpstreamTimeoutError(f"Azure image URL download timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                if attempt == 2:
                    raise UpstreamProviderError("Azure image URL download failed.") from exc
            else:
                if dl_resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    await asyncio.sleep(min(delay, 5.0, max(0.0, deadline - time.monotonic())))
                    delay = min(delay * 2.0, 5.0)
                    continue
                if dl_resp.status_code >= 400:
                    raise UpstreamProviderError(
                        f"Azure image URL download failed with HTTP {dl_resp.status_code}."
                    )
                return dl_resp.content
            await asyncio.sleep(min(delay, 5.0, max(0.0, deadline - time.monotonic())))
            delay = min(delay * 2.0, 5.0)
        raise UpstreamProviderError("Azure image URL download failed after retries.")

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        self._check_configured()
        validate_request_for_provider(req, azure_route_mode=self._route_mode)
        try:
            async with asyncio.timeout(self._settings.azure_bfl_timeout_s):
                return await self._generate_inner(req)
        except TimeoutError as exc:
            raise UpstreamTimeoutError("Azure BFL request exceeded overall deadline.") from exc

    async def _generate_inner(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        deployment = req.model or self._settings.azure_bfl_deployment
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        t_start = time.monotonic()
        deadline = t_start + self._settings.azure_bfl_timeout_s
        url, payload = self._build_url_and_payload(req, deployment)
        headers = self._auth_headers()

        # Retry only explicit HTTP 429 rate limits within deadline; never retry ambiguous timeouts/5xx.
        t_submit_0 = time.monotonic()
        resp: httpx.Response | None = None
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UpstreamTimeoutError("Azure BFL request exceeded overall deadline.")
            try:
                resp = await self._client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=min(remaining, self._settings.azure_bfl_timeout_s),
                )
            except httpx.TimeoutException as exc:
                raise AmbiguousSubmissionError(
                    "Azure BFL request timed out; aborting without retry."
                ) from exc
            except httpx.HTTPError as exc:
                raise UpstreamProviderError(f"Azure BFL transport error: {exc}") from exc

            if resp.status_code == 429 and attempt < 2:
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (1.0 * (2**attempt))
                await asyncio.sleep(min(wait_s, 5.0, max(0.0, deadline - time.monotonic())))
                continue
            break

        assert resp is not None
        submit_ms = (time.monotonic() - t_submit_0) * 1000.0

        if 500 <= resp.status_code < 600:
            raise AmbiguousSubmissionError(
                f"Azure BFL returned HTTP {resp.status_code}; aborting without duplicate POST."
            )
        if resp.status_code >= 400:
            raise UpstreamProviderError(f"Azure BFL failed with HTTP {resp.status_code}.")

        try:
            data = resp.json()
        except ValueError as exc:
            raise UpstreamProviderError("Azure BFL returned invalid JSON.") from exc

        item = (data.get("data") or [{}])[0] if isinstance(data.get("data"), list) else data
        t_dl_0 = time.monotonic()
        if isinstance(item, dict) and item.get("b64_json"):
            raw_bytes = base64.b64decode(item["b64_json"])
        elif isinstance(item, dict) and item.get("url"):
            img_url = str(item["url"])
            if not validate_external_https_url(img_url):
                raise UpstreamProviderError("Azure BFL returned unsafe image URL.")
            raw_bytes = await self._download_url_with_retry(img_url, deadline=deadline)
        else:
            raise UpstreamProviderError("Azure BFL response missing data[0].b64_json or data[0].url.")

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
        if self._owns_dl_client:
            await self._download_client.aclose()
