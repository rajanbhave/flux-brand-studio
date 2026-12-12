"""Tests for FluxGPUWorker state machine, micro-batching FIFO, security allowlist, and FastAPI."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from flux_brand_studio.config import Settings
from flux_brand_studio.errors import AdapterSecurityError, QueueFullError, WorkerUnavailableError
from flux_brand_studio.providers.self_hosted import LocalSelfHostedProvider
from flux_brand_studio.providers.worker import FluxGPUWorker
from flux_brand_studio.schemas import GenerateRequest
from flux_brand_studio.service.app import create_app


class SpyPipelineBackend:
    """In-memory spy backend simulating FLUX inference latency and recording batch/adapter calls."""

    model_id = "stub-flux-dev"

    def __init__(self, delay_s: float = 0.02, fail_on_call: int | None = None) -> None:
        self.delay_s = delay_s
        self.fail_on_call = fail_on_call
        self.call_count = 0
        self.batch_sizes: list[int] = []
        self.prompt_batches: list[list[str]] = []
        self.adapter_events: list[tuple[str, str | None]] = []

    def load_pipeline(self) -> None:
        return None

    def set_lora(self, lora_id: str, adapter_path: Path, scale: float) -> None:
        self.adapter_events.append(("set_lora", lora_id))

    def clear_lora(self) -> None:
        self.adapter_events.append(("clear_lora", None))

    def generate_batch(
        self,
        *,
        prompts: list[str],
        seeds: list[int],
        width: int,
        height: int,
        steps: int,
        guidance: float,
    ) -> list[Image.Image]:
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count == self.fail_on_call:
            raise RuntimeError("Simulated CUDA OOM")
        time.sleep(self.delay_s)
        self.batch_sizes.append(len(prompts))
        self.prompt_batches.append(list(prompts))
        return [Image.new("RGB", (width, height), (27, 59, 139)) for _ in prompts]


def _make_lora_dir(tmp_path: Path) -> Path:
    lora_dir = tmp_path / "loras"
    lora_dir.mkdir(parents=True)
    (lora_dir / "kova_a.safetensors").write_bytes(b"stub-weights-a")
    (lora_dir / "kova_b.safetensors").write_bytes(b"stub-weights-b")
    return lora_dir


@pytest.mark.asyncio
async def test_worker_micro_batch_aaaaa_and_aba_and_abba(tmp_path: Path) -> None:
    lora_dir = _make_lora_dir(tmp_path)

    # 1. AAAAA with max_batch_size=4 -> batches [4, 1]
    backend1 = SpyPipelineBackend(delay_s=0.03)
    settings1 = Settings(lora_dir=lora_dir, max_batch_size=4, micro_batch_window_ms=40, max_queue_size=16)
    worker1 = FluxGPUWorker(backend1, settings1)
    await worker1.start()
    try:
        res_a = await asyncio.gather(
            *[
                worker1.submit(
                    GenerateRequest(provider="self_hosted", prompt=f"p{i}", width=256, height=256, lora_id="kova_a")
                )
                for i in range(5)
            ]
        )
    finally:
        await worker1.stop()

    assert backend1.batch_sizes == [4, 1]
    assert res_a[0][1].telemetry.cold_start is True
    assert res_a[4][1].telemetry.cold_start is False
    # Adapter activated once for kova_a, never redundantly re-activated.
    assert backend1.adapter_events == [("set_lora", "kova_a")]

    # 2. ABA strict FIFO (stop on first mismatch -> [1, 1, 1], never reordered to [2, 1])
    backend2 = SpyPipelineBackend(delay_s=0.02)
    settings2 = Settings(lora_dir=lora_dir, max_batch_size=4, micro_batch_window_ms=40, max_queue_size=16)
    worker2 = FluxGPUWorker(backend2, settings2)
    await worker2.start()
    try:
        # Hold worker busy while enqueueing A, B, A so all 3 wait in queue together.
        t_first = asyncio.create_task(
            worker2.submit(GenerateRequest(provider="self_hosted", prompt="lead", width=256, height=256))
        )
        await asyncio.sleep(0.005)
        t_a1 = asyncio.create_task(
            worker2.submit(GenerateRequest(provider="self_hosted", prompt="A1", width=256, height=256, lora_id="kova_a"))
        )
        t_b = asyncio.create_task(
            worker2.submit(GenerateRequest(provider="self_hosted", prompt="B", width=256, height=256, lora_id="kova_b"))
        )
        t_a2 = asyncio.create_task(
            worker2.submit(GenerateRequest(provider="self_hosted", prompt="A2", width=256, height=256, lora_id="kova_a"))
        )
        await asyncio.gather(t_first, t_a1, t_b, t_a2)
    finally:
        await worker2.stop()

    assert backend2.prompt_batches == [["lead"], ["A1"], ["B"], ["A2"]]

    # 3. ABBA -> [lead], [A1], [B1, B2], [A2]
    backend3 = SpyPipelineBackend(delay_s=0.02)
    worker3 = FluxGPUWorker(backend3, settings2)
    await worker3.start()
    try:
        tasks = [
            asyncio.create_task(worker3.submit(GenerateRequest(provider="self_hosted", prompt="lead", width=256, height=256))),
        ]
        await asyncio.sleep(0.005)
        tasks.extend(
            [
                asyncio.create_task(worker3.submit(GenerateRequest(provider="self_hosted", prompt="A1", width=256, height=256, lora_id="kova_a"))),
                asyncio.create_task(worker3.submit(GenerateRequest(provider="self_hosted", prompt="B1", width=256, height=256, lora_id="kova_b"))),
                asyncio.create_task(worker3.submit(GenerateRequest(provider="self_hosted", prompt="B2", width=256, height=256, lora_id="kova_b"))),
                asyncio.create_task(worker3.submit(GenerateRequest(provider="self_hosted", prompt="A2", width=256, height=256, lora_id="kova_a"))),
            ]
        )
        await asyncio.gather(*tasks)
    finally:
        await worker3.stop()

    assert backend3.prompt_batches == [["lead"], ["A1"], ["B1", "B2"], ["A2"]]


@pytest.mark.asyncio
async def test_worker_queue_saturation_and_batch_failure_state(tmp_path: Path) -> None:
    lora_dir = _make_lora_dir(tmp_path)
    backend = SpyPipelineBackend(delay_s=0.05)
    settings = Settings(lora_dir=lora_dir, max_batch_size=1, micro_batch_window_ms=0, max_queue_size=1)
    worker = FluxGPUWorker(backend, settings)
    await worker.start()
    try:
        t1 = asyncio.create_task(
            worker.submit(GenerateRequest(provider="self_hosted", prompt="1", width=256, height=256))
        )
        await asyncio.sleep(0.01)  # t1 is now executing in thread; queue is empty
        t2 = asyncio.create_task(
            worker.submit(GenerateRequest(provider="self_hosted", prompt="2", width=256, height=256))
        )
        await asyncio.sleep(0)  # Let t2 enqueue before submitting the overflowing 3rd request
        with pytest.raises(QueueFullError):
            await worker.submit(GenerateRequest(provider="self_hosted", prompt="3", width=256, height=256))
        await asyncio.gather(t1, t2)
    finally:
        await worker.stop()

    # Batch failure transitions worker to FAILED and fails callers.
    fail_backend = SpyPipelineBackend(delay_s=0.01, fail_on_call=1)
    fail_worker = FluxGPUWorker(fail_backend, Settings(lora_dir=lora_dir, max_queue_size=4))
    await fail_worker.start()
    try:
        with pytest.raises(WorkerUnavailableError):
            await fail_worker.submit(GenerateRequest(provider="self_hosted", prompt="oom", width=256, height=256))
        assert fail_worker.state == "FAILED"
        with pytest.raises(WorkerUnavailableError):
            await fail_worker.submit(GenerateRequest(provider="self_hosted", prompt="after", width=256, height=256))
    finally:
        await fail_worker.stop()


def test_adapter_security_and_fastapi_endpoints(tmp_path: Path) -> None:
    lora_dir = _make_lora_dir(tmp_path)
    backend = SpyPipelineBackend(delay_s=0.005)
    settings = Settings(lora_dir=lora_dir, max_batch_size=1, micro_batch_window_ms=0)
    worker = FluxGPUWorker(backend, settings)

    with pytest.raises(AdapterSecurityError):
        worker.register_adapter("escape", "../secret.safetensors")
    with pytest.raises(AdapterSecurityError):
        worker.register_adapter("bad_ext", "kova_a.ckpt")

    providers = {"self_hosted": LocalSelfHostedProvider(worker)}
    app = create_app(settings=settings, providers=providers)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["providers"]["self_hosted"]["state"] == "READY"

        p = client.get("/v1/providers")
        assert p.status_code == 200
        assert "kova_a" in p.json()["providers"]["self_hosted"]["adapters"]

        # Reject path traversal over HTTP
        bad_load = client.post("/v1/adapters/load", json={"lora_id": "x", "filename": "../../etc/passwd"})
        assert bad_load.status_code == 400
        assert bad_load.json()["error_code"] == "adapter_security_error"

        # Valid generation
        gen = client.post(
            "/v1/generate",
            json={
                "provider": "self_hosted",
                "prompt": "kovapress style, lighthouse",
                "width": 256,
                "height": 256,
                "lora_id": "kova_a",
            },
        )
        assert gen.status_code == 200
        body = gen.json()
        assert body["lora_id"] == "kova_a"
        assert body["image_base64"] is not None
        assert body["telemetry"]["batch_size"] == 1

        # Missing adapter -> 404
        missing = client.post(
            "/v1/generate",
            json={"provider": "self_hosted", "prompt": "test", "width": 256, "height": 256, "lora_id": "nope"},
        )
        assert missing.status_code == 404

        # Invalid dimension -> 422
        bad_dim = client.post(
            "/v1/generate",
            json={"provider": "self_hosted", "prompt": "test", "width": 250, "height": 256},
        )
        assert bad_dim.status_code == 422
