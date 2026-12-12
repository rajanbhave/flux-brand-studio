"""Tests for BFLProvider safe polling, retry policy, credential isolation, and PNG normalization."""

from __future__ import annotations

import io
import json

import httpx
import pytest
import respx
from PIL import Image

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import (
    AmbiguousSubmissionError,
    UnsupportedParameterError,
    UpstreamProviderError,
    UpstreamTimeoutError,
)
from flux_brand_studio.providers.bfl import BFLProvider
from flux_brand_studio.schemas import GenerateRequest


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (256, 256)) -> bytes:
    img = Image.new("RGB", size, (27, 59, 139))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_bfl_regional_polling_url_and_no_key_on_sample_download() -> None:
    settings = Settings(
        bfl_api_key="test-bfl-secret",
        bfl_base_url="https://api.bfl.ai",
        bfl_poll_interval_s=0.01,
        bfl_poll_timeout_s=5.0,
    )
    jpeg_bytes = _make_image_bytes("JPEG", (256, 256))

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "task-123",
                    "polling_url": "https://api.eu.bfl.ai/v1/get_result?id=task-123",
                    "cost": 4,
                },
            )
        )
        poll_route = mock.get("https://api.eu.bfl.ai/v1/get_result?id=task-123").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.Response(200, json={"id": "task-123", "status": "Pending"}),
                httpx.Response(
                    200,
                    json={
                        "id": "task-123",
                        "status": "Ready",
                        "result": {"sample": "https://delivery.bfl.ai/signed/img.jpg", "seed": 99},
                    },
                ),
            ]
        )
        dl_route = mock.get("https://delivery.bfl.ai/signed/img.jpg").mock(
            return_value=httpx.Response(200, content=jpeg_bytes)
        )

        provider = BFLProvider(settings)
        try:
            req = GenerateRequest(provider="bfl", prompt="a lighthouse", width=256, height=256, seed=42)
            out_bytes, resp = await provider.generate(req)
        finally:
            await provider.close()

    assert poll_route.call_count == 3
    assert dl_route.call_count == 1
    # Must NOT leak x-key to signed download URL.
    assert "x-key" not in {k.lower() for k in dl_route.calls[0].request.headers}
    # JPEG response must be normalized into valid PNG.
    with Image.open(io.BytesIO(out_bytes)) as im:
        assert im.format == "PNG"
        assert im.size == (256, 256)
    assert resp.estimated_cost_usd == 0.04
    assert resp.requested_seed == 42
    assert resp.effective_seed == 99


@pytest.mark.asyncio
async def test_bfl_no_blind_post_retry_on_timeout() -> None:
    settings = Settings(bfl_api_key="test-bfl-secret", bfl_poll_timeout_s=5.0)
    with respx.mock(assert_all_called=True) as mock:
        post_route = mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
            side_effect=httpx.ReadTimeout("timeout")
        )
        provider = BFLProvider(settings)
        try:
            with pytest.raises(AmbiguousSubmissionError):
                await provider.generate(
                    GenerateRequest(provider="bfl", prompt="test", width=256, height=256)
                )
        finally:
            await provider.close()

    assert post_route.call_count == 1


@pytest.mark.asyncio
async def test_bfl_terminal_moderation_and_disallowed_poll_host() -> None:
    settings = Settings(bfl_api_key="test-bfl-secret", bfl_poll_interval_s=0.01)
    with respx.mock() as mock:
        mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
            return_value=httpx.Response(
                200,
                json={"id": "t1", "polling_url": "https://evil.example.com/get?id=t1"},
            )
        )
        provider = BFLProvider(settings)
        try:
            with pytest.raises(UpstreamProviderError):
                await provider.generate(
                    GenerateRequest(provider="bfl", prompt="test", width=256, height=256)
                )
        finally:
            await provider.close()

    with respx.mock() as mock:
        mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
            return_value=httpx.Response(
                200,
                json={"id": "t2", "polling_url": "https://api.bfl.ai/v1/get_result?id=t2"},
            )
        )
        mock.get("https://api.bfl.ai/v1/get_result?id=t2").mock(
            return_value=httpx.Response(200, json={"id": "t2", "status": "Content Moderated"})
        )
        provider = BFLProvider(settings)
        try:
            with pytest.raises(UpstreamProviderError, match="Content Moderated"):
                await provider.generate(
                    GenerateRequest(provider="bfl", prompt="test", width=256, height=256)
                )
        finally:
            await provider.close()


@pytest.mark.asyncio
async def test_bfl_rejects_lora_and_invalid_dimensions_before_http() -> None:
    settings = Settings(bfl_api_key="test-bfl-secret")
    provider = BFLProvider(settings)
    try:
        with pytest.raises(UnsupportedParameterError):
            await provider.generate(
                GenerateRequest(provider="bfl", prompt="test", width=256, height=256, lora_id="kova")
            )
        with pytest.raises(UnsupportedParameterError):
            await provider.generate(
                GenerateRequest(provider="bfl", prompt="test", width=1920, height=1024)
            )
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_bfl_flux_pro_omits_steps_guidance_and_isolates_headers() -> None:
    settings = Settings(
        bfl_api_key="test-bfl-secret",
        bfl_base_url="https://api.bfl.ai",
        bfl_poll_interval_s=0.01,
        bfl_poll_timeout_s=5.0,
    )
    png_bytes = _make_image_bytes("PNG", (256, 256))
    injected_auth_client = httpx.AsyncClient(headers={"x-key": "test-bfl-secret"})

    with respx.mock(assert_all_called=True) as mock:
        submit_route = mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
            return_value=httpx.Response(
                200,
                json={"id": "t1", "polling_url": "https://api.bfl.ai/v1/get_result?id=t1"},
            )
        )
        mock.get("https://api.bfl.ai/v1/get_result?id=t1").mock(
            return_value=httpx.Response(
                200, json={"id": "t1", "status": "Ready", "result": {"sample": "https://delivery.bfl.ai/a.png"}}
            )
        )
        dl_route = mock.get("https://delivery.bfl.ai/a.png").mock(
            return_value=httpx.Response(200, content=png_bytes)
        )

        provider = BFLProvider(settings, client=injected_auth_client)
        try:
            await provider.generate(GenerateRequest(provider="bfl", prompt="test", width=256, height=256))
        finally:
            await provider.close()
            await injected_auth_client.aclose()

    sent_payload = json.loads(submit_route.calls[0].request.content.decode("utf-8"))
    assert "steps" not in sent_payload
    assert "guidance" not in sent_payload
    # Even when main client carries default x-key header, download_client stays isolated.
    assert "x-key" not in {k.lower() for k in dl_route.calls[0].request.headers}


@pytest.mark.asyncio
async def test_bfl_post_429_and_501_raise_ambiguous() -> None:
    settings = Settings(bfl_api_key="test-bfl-secret", bfl_poll_timeout_s=5.0)
    for status in (429, 501):
        with respx.mock(assert_all_called=True) as mock:
            post_route = mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
                return_value=httpx.Response(status)
            )
            provider = BFLProvider(settings)
            try:
                with pytest.raises(AmbiguousSubmissionError):
                    await provider.generate(
                        GenerateRequest(provider="bfl", prompt="test", width=256, height=256)
                    )
            finally:
                await provider.close()
            assert post_route.call_count == 1


@pytest.mark.asyncio
async def test_bfl_poll_timeout() -> None:
    settings = Settings(bfl_api_key="test-bfl-secret", bfl_poll_interval_s=0.02, bfl_poll_timeout_s=0.05)
    with respx.mock() as mock:
        mock.post("https://api.bfl.ai/v1/flux-pro-1.1").mock(
            return_value=httpx.Response(
                200,
                json={"id": "t3", "polling_url": "https://api.bfl.ai/v1/get_result?id=t3"},
            )
        )
        mock.get("https://api.bfl.ai/v1/get_result?id=t3").mock(
            return_value=httpx.Response(200, json=json.loads('{"id": "t3", "status": "Pending"}'))
        )
        provider = BFLProvider(settings)
        try:
            with pytest.raises(UpstreamTimeoutError):
                await provider.generate(
                    GenerateRequest(provider="bfl", prompt="test", width=256, height=256)
                )
        finally:
            await provider.close()
