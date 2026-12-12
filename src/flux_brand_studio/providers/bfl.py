"""Direct Black Forest Labs (BFL) API provider with safe polling and PNG normalization."""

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
from flux_brand_studio.providers.base import normalize_image_to_png, validate_request_for_provider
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
        pricing: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._base_url = settings.bfl_base_url.rstrip("/")
        self._pricing = pricing or load_pricing_config()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=30.0)

    def _check_configured(self) -> None:
        if not self._settings.bfl_api_key:
            raise ProviderNotConfiguredError("BFL_API_KEY is not configured.")

    def _is_allowed_poll_url(self, poll_url: str) -> bool:
        parsed = urlparse(poll_url)
        if parsed.scheme not in ("https", "http") or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        base_host = (urlparse(self._base_url).hostname or "").lower()
        if host == base_host:
            return True
        return any(
            host == domain or host.endswith(f".{domain}")
            for domain in self._settings.bfl_allowed_poll_domains
        )

    def _estimate_cost(self, model: str, submit_data: dict[str, Any], poll_data: dict[str, Any]) -> float:
        bfl_cfg = self._pricing.get("bfl", {})
        credit_usd = float(bfl_cfg.get("credit_usd", 0.01))
        for payload in (poll_data, submit_data):
            raw_cost = payload.get("cost")
            if isinstance(raw_cost, (int, float)) and raw_cost >= 0:
                return round(float(raw_cost) * credit_usd, 6)
        models = bfl_cfg.get("models", {})
        return float(models.get(model, 0.04))

    async def _get_with_retry(
        self,
        url: str,
        *,
        headers: dict[str, str] | None,
        deadline: float,
        max_retries: int = 3,
    ) -> httpx.Response:
        delay = 0.5
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UpstreamTimeoutError("BFL operation exceeded overall polling deadline.")
            try:
                resp = await self._client.get(url, headers=headers, timeout=min(remaining, 20.0))
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt == max_retries:
                    raise UpstreamTimeoutError(f"BFL GET timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt == max_retries:
                    raise UpstreamProviderError(f"BFL GET transport failure: {exc}") from exc
            else:
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
                    await asyncio.sleep(min(wait_s, max(0.0, deadline - time.monotonic())))
                    delay *= 2.0
                    continue
                if resp.status_code >= 400:
                    raise UpstreamProviderError(
                        f"BFL GET failed with HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                return resp

            await asyncio.sleep(min(delay, max(0.0, deadline - time.monotonic())))
            delay *= 2.0
        raise UpstreamProviderError(f"BFL GET failed after retries: {last_exc}")

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        self._check_configured()
        validate_request_for_provider(req)

        model = req.model or "flux-pro-1.1"
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        t_start = time.monotonic()
        deadline = t_start + self._settings.bfl_poll_timeout_s

        body: dict[str, Any] = {
            "prompt": req.prompt,
            "width": req.width,
            "height": req.height,
            "steps": req.steps,
            "guidance": req.guidance,
            "output_format": "png",
        }
        if req.seed is not None:
            body["seed"] = req.seed

        auth_headers = {"x-key": self._settings.bfl_api_key}
        submit_url = f"{self._base_url}/v1/{model}"

        # Safe submission policy: never blindly retry ambiguous POST timeouts or 5xx to prevent duplicate billing.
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
                f"BFL submission timed out; aborting without retry to prevent duplicate billing: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamProviderError(f"BFL submission transport error: {exc}") from exc

        submit_ms = (time.monotonic() - t_submit_0) * 1000.0
        if submit_resp.status_code in (500, 502, 503, 504):
            raise AmbiguousSubmissionError(
                f"BFL submission returned ambiguous HTTP {submit_resp.status_code}; "
                "aborting without retry to prevent duplicate billing."
            )
        if submit_resp.status_code >= 400:
            raise UpstreamProviderError(
                f"BFL submission failed with HTTP {submit_resp.status_code}: {submit_resp.text[:300]}"
            )

        submit_data = submit_resp.json()
        task_id = submit_data.get("id")
        poll_url = submit_data.get("polling_url") or (
            f"{self._base_url}/v1/get_result?id={task_id}" if task_id else ""
        )
        if not poll_url or not self._is_allowed_poll_url(poll_url):
            raise UpstreamProviderError(f"BFL returned missing or disallowed polling_url: {poll_url!r}")

        t_poll_0 = time.monotonic()
        poll_data: dict[str, Any] = {}
        while True:
            if time.monotonic() >= deadline:
                raise UpstreamTimeoutError(f"BFL task {task_id} timed out during polling.")

            poll_resp = await self._get_with_retry(
                poll_url, headers=auth_headers, deadline=deadline, max_retries=3
            )
            poll_data = poll_resp.json()
            status = poll_data.get("status")

            if status == "Ready":
                break
            if status in _TERMINAL_ERROR_STATUSES:
                raise UpstreamProviderError(
                    f"BFL task {task_id} failed with terminal status '{status}': {poll_data}"
                )

            await asyncio.sleep(
                min(self._settings.bfl_poll_interval_s, max(0.0, deadline - time.monotonic()))
            )

        poll_ms = (time.monotonic() - t_poll_0) * 1000.0

        sample_url = (poll_data.get("result") or {}).get("sample")
        if not sample_url:
            raise UpstreamProviderError(f"BFL Ready response missing result.sample: {poll_data}")

        # Never forward API credentials to signed delivery URLs.
        t_dl_0 = time.monotonic()
        dl_resp = await self._get_with_retry(sample_url, headers=None, deadline=deadline, max_retries=2)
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
