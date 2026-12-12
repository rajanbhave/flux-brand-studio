"""Unified FastAPI service routing hosted and self-hosted FLUX generation."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import ProviderNotConfiguredError, StudioError
from flux_brand_studio.providers.azure_bfl import AzureBFLProvider
from flux_brand_studio.providers.base import ImageProvider
from flux_brand_studio.providers.bfl import BFLProvider
from flux_brand_studio.providers.self_hosted import (
    LocalSelfHostedProvider,
    RemoteSelfHostedProvider,
)
from flux_brand_studio.providers.worker import DiffusersFluxBackend, FluxGPUWorker
from flux_brand_studio.schemas import (
    AdapterLoadRequest,
    AdapterLoadResponse,
    GenerateRequest,
    GenerateResponse,
)

logger = logging.getLogger("flux_brand_studio.service")


def _build_default_providers(settings: Settings) -> dict[str, ImageProvider]:
    providers: dict[str, ImageProvider] = {
        "bfl": BFLProvider(settings),
        "azure_bfl": AzureBFLProvider(settings),
    }
    mode = settings.self_hosted_mode.lower()
    if mode == "local":
        backend = DiffusersFluxBackend(
            settings.flux_model_id,
            torch_compile=settings.torch_compile,
            hf_token=settings.hf_token,
        )
        providers["self_hosted"] = LocalSelfHostedProvider(FluxGPUWorker(backend, settings))
    elif mode == "remote":
        providers["self_hosted"] = RemoteSelfHostedProvider(settings)
    elif mode == "auto":
        # Never proxy to RemoteSelfHostedProvider in auto mode to avoid 127.0.0.1:8000 self-loops on CPU.
        try:
            import torch

            if torch.cuda.is_available():
                backend = DiffusersFluxBackend(
                    settings.flux_model_id,
                    torch_compile=settings.torch_compile,
                    hf_token=settings.hf_token,
                )
                providers["self_hosted"] = LocalSelfHostedProvider(FluxGPUWorker(backend, settings))
        except ImportError:
            pass
    return providers


def create_app(
    settings: Settings | None = None,
    providers: dict[str, ImageProvider] | None = None,
) -> FastAPI:
    """Create FastAPI gateway with lifecycle management and structured error handling."""
    cfg = settings or Settings()
    provider_map = providers if providers is not None else _build_default_providers(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        for prov in provider_map.values():
            start_fn = getattr(prov, "start", None)
            if callable(start_fn):
                await start_fn()
        try:
            yield
        finally:
            for prov in provider_map.values():
                await prov.close()

    app = FastAPI(
        title="flux-brand-studio",
        version="0.1.0",
        description="Unified FLUX generation gateway across BFL API, Azure Foundry, and self-hosted diffusers.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.providers = provider_map

    @app.exception_handler(StudioError)
    async def _handle_studio_error(_request: Request, exc: StudioError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc), "error_code": exc.error_code},
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(exc.errors()), "error_code": "validation_error"},
        )

    @app.middleware("http")
    async def _structured_logging_middleware(request: Request, call_next: Any) -> Any:
        t0 = time.monotonic()
        trace_id = uuid.uuid4().hex[:10]
        response = await call_next(request)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        ctx = getattr(request.state, "log_ctx", {})
        log_record = {
            "event": "http_request",
            "trace_id": trace_id,
            "request_id": ctx.get("request_id"),
            "provider": ctx.get("provider"),
            "lora_id": ctx.get("lora_id"),
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "total_ms": elapsed_ms,
        }
        logger.info(json.dumps(log_record))
        return response

    @app.get("/health")
    async def health() -> dict[str, Any]:
        details: dict[str, Any] = {}
        for name, prov in provider_map.items():
            details[name] = await prov.health()
        return {"status": "ok", "providers": details}

    @app.get("/v1/providers")
    async def list_providers() -> dict[str, Any]:
        info: dict[str, Any] = {}
        for name, prov in provider_map.items():
            info[name] = {
                "health": await prov.health(),
                "adapters": await prov.list_adapters(),
            }
        return {"providers": info}

    @app.post("/v1/generate", response_model=GenerateResponse)
    async def generate(req: GenerateRequest, request: Request) -> GenerateResponse:
        request.state.log_ctx = {"provider": req.provider, "lora_id": req.lora_id}
        provider = provider_map.get(req.provider)
        if provider is None:
            raise ProviderNotConfiguredError(f"Provider '{req.provider}' is not enabled on this server.")
        _png_bytes, response = await provider.generate(req)
        request.state.log_ctx = {
            "request_id": response.request_id,
            "provider": response.provider,
            "lora_id": response.lora_id,
        }
        return response

    @app.post("/v1/adapters/load", response_model=AdapterLoadResponse)
    async def load_adapter(req: AdapterLoadRequest) -> AdapterLoadResponse:
        provider = provider_map.get("self_hosted")
        if provider is None or not hasattr(provider, "register_adapter"):
            raise ProviderNotConfiguredError("Local self_hosted worker is not enabled on this server.")
        resolved = provider.register_adapter(req.lora_id, req.filename)
        adapters = await provider.list_adapters()
        return AdapterLoadResponse(
            lora_id=req.lora_id,
            resolved_path=str(resolved),
            registered_adapters=adapters,
        )

    return app
