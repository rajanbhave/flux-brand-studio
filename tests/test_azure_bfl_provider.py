"""Tests for optional Azure AI Foundry BFL provider."""

from __future__ import annotations

import base64
import io

import httpx
import pytest
import respx
from PIL import Image

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import UnsupportedParameterError
from flux_brand_studio.providers.azure_bfl import AzureBFLProvider
from flux_brand_studio.schemas import GenerateRequest


def _png_bytes(size: tuple[int, int] = (256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (230, 62, 38)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_azure_bfl_provider_route_b64_and_429_retry() -> None:
    settings = Settings(
        azure_bfl_endpoint="https://example-foundry.api.cognitive.microsoft.com",
        azure_bfl_api_key="az-secret",
        azure_bfl_deployment="FLUX.2-pro",
        azure_bfl_model_path="flux-2-pro",
        azure_bfl_route_mode="bfl_provider",
        azure_bfl_auth_mode="bearer",
    )
    b64_payload = base64.b64encode(_png_bytes()).decode("ascii")

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(
            "https://example-foundry.api.cognitive.microsoft.com/providers/blackforestlabs/v1/flux-2-pro?api-version=preview"
        ).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.Response(200, json={"data": [{"b64_json": b64_payload, "seed": 77}]}),
            ]
        )
        prov = AzureBFLProvider(settings)
        try:
            out_bytes, resp = await prov.generate(
                GenerateRequest(provider="azure_bfl", prompt="woodblock print", width=256, height=256, seed=11)
            )
        finally:
            await prov.close()

    assert route.call_count == 2
    assert route.calls[0].request.headers["Authorization"] == "Bearer az-secret"
    assert len(out_bytes) > 0
    assert resp.model == "FLUX.2-pro"
    assert resp.requested_seed == 11
    assert resp.effective_seed == 77
    assert resp.estimated_cost_usd == 0.03


@pytest.mark.asyncio
async def test_azure_openai_images_route_url_download_and_seed_guard() -> None:
    settings = Settings(
        azure_bfl_endpoint="https://example-foundry.services.ai.azure.com",
        azure_bfl_api_key="az-key",
        azure_bfl_deployment="FLUX.2-pro",
        azure_bfl_route_mode="openai_images",
        azure_bfl_auth_mode="api_key",
    )
    png = _png_bytes()

    prov = AzureBFLProvider(settings)
    with pytest.raises(UnsupportedParameterError, match="seed"):
        await prov.generate(
            GenerateRequest(provider="azure_bfl", prompt="test", width=256, height=256, seed=42)
        )

    with respx.mock(assert_all_called=True) as mock:
        post_route = mock.post(
            "https://example-foundry.services.ai.azure.com/openai/v1/images/generations?api-version=preview"
        ).mock(return_value=httpx.Response(200, json={"data": [{"url": "https://cdn.example.com/out.png"}]}))
        mock.get("https://cdn.example.com/out.png").mock(return_value=httpx.Response(200, content=png))
        try:
            out_bytes, resp = await prov.generate(
                GenerateRequest(provider="azure_bfl", prompt="woodblock", width=256, height=256)
            )
        finally:
            await prov.close()

    assert post_route.calls[0].request.headers["api-key"] == "az-key"
    assert len(out_bytes) > 0
    assert resp.provider == "azure_bfl"
