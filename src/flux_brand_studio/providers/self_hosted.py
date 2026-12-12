"""Local and remote self-hosted FLUX provider wrappers."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import StudioError, UpstreamProviderError, UpstreamTimeoutError
from flux_brand_studio.providers.worker import FluxGPUWorker
from flux_brand_studio.schemas import GenerateRequest, GenerateResponse


class LocalSelfHostedProvider:
    """In-process provider backed by FluxGPUWorker."""

    name = "self_hosted"

    def __init__(self, worker: FluxGPUWorker) -> None:
        self._worker = worker

    @property
    def worker(self) -> FluxGPUWorker:
        return self._worker

    async def start(self) -> None:
        await self._worker.start()

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        return await self._worker.submit(req)

    def register_adapter(self, lora_id: str, filename: str) -> Path:
        return self._worker.register_adapter(lora_id, filename)

    async def list_adapters(self) -> list[str]:
        return self._worker.list_adapters()

    async def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "mode": "local",
            "state": self._worker.state,
            "model_id": self._worker._backend.model_id,
            "queue_depth": self._worker.pending_count(),
            "adapters": self._worker.list_adapters(),
            "adapter_hashes": self._worker.registry.hashes_map(),
        }

    async def close(self) -> None:
        await self._worker.stop()


class RemoteSelfHostedProvider:
    """HTTP proxy provider targeting a remote GPU FastAPI instance (e.g., via SSM tunnel)."""

    name = "self_hosted"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = settings.self_hosted_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=180.0)

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        payload = req.model_dump()
        payload["provider"] = "self_hosted"
        payload["return_base64"] = True
        try:
            resp = await self._client.post(f"{self._base_url}/v1/generate", json=payload)
        except httpx.TimeoutException as exc:
            raise UpstreamTimeoutError(f"Remote self-hosted server timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise UpstreamProviderError(f"Remote self-hosted connection failed: {exc}") from exc

        if resp.status_code >= 400:
            err_code = "upstream_provider_error"
            detail = f"Remote self-hosted returned HTTP {resp.status_code}"
            try:
                body = resp.json()
                if isinstance(body, dict):
                    detail = str(body.get("detail", detail))
                    err_code = str(body.get("error_code", err_code))
            except ValueError:
                pass
            preserved_status = (
                resp.status_code if resp.status_code in (400, 404, 422, 502, 503, 504) else 502
            )
            raise StudioError(detail, status_code=preserved_status, error_code=err_code)

        try:
            parsed = GenerateResponse.model_validate(resp.json())
        except Exception as exc:  # noqa: BLE001
            raise UpstreamProviderError(f"Invalid JSON from remote self-hosted server: {exc}") from exc
        if not parsed.image_base64:
            raise UpstreamProviderError("Remote self-hosted response omitted image_base64.")
        png_bytes = base64.b64decode(parsed.image_base64)
        if not req.return_base64:
            parsed.image_base64 = None
        return png_bytes, parsed

    async def health(self) -> dict[str, Any]:
        try:
            resp = await self._client.get(f"{self._base_url}/health", timeout=10.0)
            resp.raise_for_status()
            return {"provider": self.name, "mode": "remote", "upstream": resp.json()}
        except httpx.HTTPError as exc:
            return {"provider": self.name, "mode": "remote", "reachable": False, "error": str(exc)}

    async def list_adapters(self) -> list[str]:
        resp = await self._client.get(f"{self._base_url}/v1/providers", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        return list(data.get("providers", {}).get("self_hosted", {}).get("adapters", []))

    async def get_server_metadata(self) -> dict[str, Any]:
        """Fetch remote self_hosted model_id and adapter SHA-256 hashes when reachable."""
        try:
            resp = await self._client.get(f"{self._base_url}/health", timeout=5.0)
            resp.raise_for_status()
            sh = resp.json().get("providers", {}).get("self_hosted", {})
            return {
                "model_id": sh.get("model_id"),
                "adapter_hashes": sh.get("adapter_hashes", {}),
            }
        except Exception:  # noqa: BLE001
            return {}

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
