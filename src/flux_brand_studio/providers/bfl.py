"""Direct Black Forest Labs (BFL) API provider with safe polling, strict deadlines, and isolated downloads."""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from typing import Any
from urllib.parse import urlparse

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

_TERMINAL_ERROR_STATUSES = {"Error", "Request Moderated", "Content Moderated", "Task not found"}


class BFLProvider:
    """Async client for Black Forest Labs REST API (api.bfl.ai)."""

    name = "bfl"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        download_client: httpx.AsyncClient | None = None,
        pricing: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._base_url = settings.bfl_base_url.rstrip("/")
        self._pricing = pricing or load_pricing_config()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=30.0)
        self._owns_dl_client = download_client is None
        self._download_client = download_client or httpx.AsyncClient(timeout=30.0)

    def _check_configured(self) -> None:
        if not self._settings.bfl_api_key:
            raise ProviderNotConfiguredError("BFL_API_KEY is not configured.")

    def _estimate_cost(self, model: str, submit_data: dict[str, Any], poll_data: dict[str, Any]) -> float:
        bfl_cfg = self._pricing.get("bfl", {})
        credit_usd = float(bfl_cfg.get("credit_usd", 0.01))
        for payload in (poll_data, submit_data):
            raw_cost = payload.get("cost")
            if isinstance(raw_cost, (int, float)) and raw_cost >= 0:
                return round(float(raw_cost) * credit_usd, 6)
        models = bfl_cfg.get("models", {})
        return float(models.get(model, 0.04))

    @staticmethod
    def _build_submit_body(req: GenerateRequest, model: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prompt": req.prompt,
            "width": req.width,
            "height": req.height,
            "output_format": "png",
        }
        if req.seed is not None:
            body["seed"] = req.seed
        # Only flux-dev accepts steps/guidance; flux-pro-1.1 and flux-2-pro omit them in BFL schema.
        if model == "flux-dev":
            body["steps"] = req.steps
            body["guidance"] = req.guidance
        return body

    async def _get_with_retry(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        headers: dict[str, str] | None,
        deadline: float,
        max_retries: int = 3,
    ) -> httpx.Response:
        delay = 0.5
        for attempt in range(max_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UpstreamTimeoutError("BFL operation exceeded overall polling deadline.")
            try:
                resp = await client.get(url, headers=headers, timeout=min(remaining, 20.0))
            except httpx.TimeoutException as exc:
                if attempt == max_retries:
                    raise UpstreamTimeoutError(f"BFL GET timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                if attempt == max_retries:
                    raise UpstreamProviderError("BFL GET transport failure.") from exc
            else:
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
                    await asyncio.sleep(min(wait_s, 5.0, max(0.0, deadline - time.monotonic())))
                    delay = min(delay * 2.0, 5.0)
                    continue
                if resp.status_code >= 400:
                    raise UpstreamProviderError(f"BFL GET failed with HTTP {resp.status_code}.")
                return resp

            await asyncio.sleep(min(delay, 5.0, max(0.0, deadline - time.monotonic())))
            delay = min(delay * 2.0, 5.0)
        raise UpstreamProviderError("BFL GET failed after retries.")

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        self._check_configured()
        validate_request_for_provider(req)
        try:
            async with asyncio.timeout(self._settings.bfl_poll_timeout_s):
                return await self._generate_inner(req)
        except TimeoutError as exc:
            raise UpstreamTimeoutError("BFL operation exceeded overall deadline.") from exc

    async def _generate_inner(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        model = req.model or "flux-pro-1.1"
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        t_start = time.monotonic()
        deadline = t_start + self._settings.bfl_poll_timeout_s

        body = self._build_submit_body(req, model)
        auth_headers = {"x-key": self._settings.bfl_api_key}
        submit_url = f"{self._base_url}/v1/{model}"

        # Safe submission policy: never retry ambiguous POST errors or timeouts to avoid duplicate billing.
        t_submit_0 = time.monotonic()
        try:
            submit_resp = await self._client.post(
                submit_url,
                json=body,
                headers=auth_headers,
                timeout=min(30.0, self._settings.bfl_poll_timeout_s),
            )
        except httpx.TimeoutException as exc:
            raise AmbiguousSubmissionError(
                "BFL submission timed out; aborting without retry to prevent duplicate billing."
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamProviderError(f"BFL submission transport error: {exc}") from exc

        submit_ms = (time.monotonic() - t_submit_0) * 1000.0
        if submit_resp.status_code == 429 or 500 <= submit_resp.status_code < 600:
            raise AmbiguousSubmissionError(
                f"BFL submission returned HTTP {submit_resp.status_code}; "
                "aborting without retry to prevent duplicate billing."
            )
        if submit_resp.status_code >= 400:
            raise UpstreamProviderError(f"BFL submission failed with HTTP {submit_resp.status_code}.")

        try:
            submit_data = submit_resp.json()
        except ValueError as exc:
            raise UpstreamProviderError("BFL submission returned invalid JSON.") from exc

        task_id = submit_data.get("id")
        poll_url = submit_data.get("polling_url") or (
            f"{self._base_url}/v1/get_result?id={task_id}" if task_id else ""
        )
        base_host = urlparse(self._base_url).hostname
        if not poll_url or not validate_external_https_url(
            poll_url,
            allowed_domains=self._settings.bfl_allowed_poll_domains,
            extra_exact_host=base_host,
        ):
            raise UpstreamProviderError("BFL returned missing or disallowed polling_url.")

        t_poll_0 = time.monotonic()
        poll_data: dict[str, Any] = {}
        while True:
            poll_resp = await self._get_with_retry(
                self._client, poll_url, headers=auth_headers, deadline=deadline, max_retries=3
            )
            try:
                poll_data = poll_resp.json()
            except ValueError as exc:
                raise UpstreamProviderError("BFL polling response returned invalid JSON.") from exc

            status = poll_data.get("status")
            if status == "Ready":
                break
            if status in _TERMINAL_ERROR_STATUSES:
                raise UpstreamProviderError(
                    f"BFL task {task_id} failed with terminal status '{status}'."
                )

            await asyncio.sleep(
                min(self._settings.bfl_poll_interval_s, max(0.0, deadline - time.monotonic()))
            )

        poll_ms = (time.monotonic() - t_poll_0) * 1000.0

        sample_url = (poll_data.get("result") or {}).get("sample")
        if not sample_url or not validate_external_https_url(sample_url):
            raise UpstreamProviderError("BFL Ready response missing or unsafe result.sample URL.")

        # Isolated unauthenticated client ensures x-key is never sent to signed delivery URLs.
        t_dl_0 = time.monotonic()
        dl_resp = await self._get_with_retry(
            self._download_client, sample_url, headers=None, deadline=deadline, max_retries=2
        )
        png_bytes = normalize_image_to_png(
            dl_resp.content, expected_width=req.width, expected_height=req.height
        )
        download_ms = (time.monotonic() - t_dl_0) * 1000.0
        total_ms = (time.monotonic() - t_start) * 1000.0

        effective_seed = (poll_data.get("result") or {}).get("seed", req.seed)
        cost_usd = self._estimate_cost(model, submit_data, poll_data)

        response = GenerateResponse(
            request_id=request_id,
            provider="bfl",
            model=model,
            lora_id=None,
            requested_seed=req.seed,
            effective_seed=effective_seed,
            width=req.width,
            height=req.height,
            image_base64=base64.b64encode(png_bytes).decode("ascii") if req.return_base64 else None,
            estimated_cost_usd=cost_usd,
            telemetry=TelemetryBreakdown(
                submit_ms=round(submit_ms, 2),
                poll_ms=round(poll_ms, 2),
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
            "configured": bool(self._settings.bfl_api_key),
            "base_url": self._base_url,
        }

    async def list_adapters(self) -> list[str]:
        return []

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
        if self._owns_dl_client:
            await self._download_client.aclose()
