"""Single-GPU worker with explicit state machine, strict FIFO micro-batching, and safe LoRA registry."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from flux_brand_studio.config import Settings, load_pricing_config
from flux_brand_studio.errors import (
    AdapterNotFoundError,
    AdapterSecurityError,
    QueueFullError,
    WorkerUnavailableError,
)
from flux_brand_studio.providers.base import encode_pil_to_png
from flux_brand_studio.schemas import (
    GenerateRequest,
    GenerateResponse,
    TelemetryBreakdown,
    WorkerState,
)


class PipelineBackend(Protocol):
    """Abstraction over diffusers FluxPipeline for CPU testing and real GPU serving."""

    model_id: str

    def load_pipeline(self) -> None:
        ...

    def set_lora(self, lora_id: str, adapter_path: Path, scale: float) -> None:
        ...

    def clear_lora(self) -> None:
        ...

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
        ...


class DiffusersFluxBackend:
    """Lazy-imported Hugging Face diffusers backend for FLUX.1-dev in bf16."""

    def __init__(self, model_id: str, *, torch_compile: bool = False, hf_token: str = "") -> None:
        self.model_id = model_id
        self._torch_compile = torch_compile
        self._hf_token = hf_token or None
        self._pipe: Any = None
        self._loaded_adapters: set[str] = set()
        self._device: str = "cpu"

    def load_pipeline(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers import FluxPipeline

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._pipe = FluxPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            token=self._hf_token,
        ).to(self._device)
        if self._torch_compile and self._device == "cuda":
            self._pipe.transformer = torch.compile(
                self._pipe.transformer, mode="reduce-overhead", fullgraph=False
            )

    def set_lora(self, lora_id: str, adapter_path: Path, scale: float) -> None:
        self.load_pipeline()
        if lora_id not in self._loaded_adapters:
            self._pipe.load_lora_weights(str(adapter_path), adapter_name=lora_id)
            self._loaded_adapters.add(lora_id)
        if hasattr(self._pipe, "enable_lora"):
            self._pipe.enable_lora()
        self._pipe.set_adapters([lora_id], adapter_weights=[scale])

    def clear_lora(self) -> None:
        if self._pipe is not None and self._loaded_adapters:
            self._pipe.disable_lora()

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
        self.load_pipeline()
        import torch

        generators = [
            torch.Generator(device=self._device).manual_seed(int(seed)) for seed in seeds
        ]
        result = self._pipe(
            prompt=prompts,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generators,
        )
        return list(result.images)


class AdapterRegistry:
    """Server-controlled LoRA manifest confined strictly inside lora_dir."""

    def __init__(self, lora_dir: Path) -> None:
        self._lora_dir = lora_dir.resolve()
        self._adapters: dict[str, Path] = {}

    @property
    def lora_dir(self) -> Path:
        return self._lora_dir

    def _validate_relative_path(self, filename: str) -> Path:
        rel = Path(filename)
        if rel.is_absolute() or ".." in rel.parts:
            raise AdapterSecurityError("Adapter filename must be a relative path within LORA_DIR.")
        if rel.suffix != ".safetensors":
            raise AdapterSecurityError("Adapter file must have a .safetensors extension.")
        candidate = (self._lora_dir / rel).resolve()
        if not candidate.is_relative_to(self._lora_dir):
            raise AdapterSecurityError("Adapter path escapes configured LORA_DIR.")
        if not candidate.is_file():
            raise AdapterNotFoundError(f"Adapter weights file not found under LORA_DIR: {filename}")
        return candidate

    def register(self, lora_id: str, filename: str) -> Path:
        resolved = self._validate_relative_path(filename)
        self._adapters[lora_id] = resolved
        return resolved

    def get(self, lora_id: str) -> Path:
        path = self._adapters.get(lora_id)
        if path is None:
            raise AdapterNotFoundError(f"LoRA adapter '{lora_id}' is not registered.")
        return path

    def list_ids(self) -> list[str]:
        return sorted(self._adapters.keys())

    def scan_manifest(self) -> list[str]:
        """Auto-register <lora_id>/pytorch_lora_weights.safetensors or <lora_id>.safetensors inside LORA_DIR."""
        if not self._lora_dir.is_dir():
            return []
        for entry in sorted(self._lora_dir.iterdir()):
            if entry.is_file() and entry.suffix == ".safetensors":
                self._adapters.setdefault(entry.stem, entry.resolve())
            elif entry.is_dir():
                weights = entry / "pytorch_lora_weights.safetensors"
                if weights.is_file() and weights.resolve().is_relative_to(self._lora_dir):
                    self._adapters.setdefault(entry.name, weights.resolve())
        return self.list_ids()


@dataclass
class _QueuedItem:
    request_id: str
    req: GenerateRequest
    effective_seed: int
    enqueued_at: float
    future: asyncio.Future[tuple[bytes, GenerateResponse]]
    batch_key: tuple[str | None, float, int, int, int, float]


class FluxGPUWorker:
    """Single-worker async GPU scheduler with bounded queue and contiguous FIFO micro-batching."""

    def __init__(
        self,
        backend: PipelineBackend,
        settings: Settings,
        *,
        pricing: dict[str, Any] | None = None,
    ) -> None:
        self._backend = backend
        self._settings = settings
        self._pricing = pricing or load_pricing_config()
        self._max_queue_size = max(1, settings.max_queue_size)
        self._max_batch_size = max(1, settings.max_batch_size)
        self._micro_batch_window_s = max(0.0, settings.micro_batch_window_ms / 1000.0)
        self._registry = AdapterRegistry(settings.lora_dir)
        self._registry.scan_manifest()

        self._queue: asyncio.Queue[_QueuedItem] = asyncio.Queue()
        self._overflow_item: _QueuedItem | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._state: WorkerState = "STOPPED"
        self._last_error: str | None = None
        self._cold_start: bool = True
        self._current_adapter: tuple[str | None, float] = (None, 0.0)

    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def registry(self) -> AdapterRegistry:
        return self._registry

    def pending_count(self) -> int:
        return self._queue.qsize() + (1 if self._overflow_item is not None else 0)

    def _hourly_gpu_rate(self) -> float:
        instances = self._pricing.get("aws_ec2", {}).get("instances", {})
        inst = instances.get(self._settings.gpu_instance_type, {})
        return float(inst.get("on_demand_hourly", 1.861))

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._state = "STARTING"
        self._last_error = None
        self._worker_task = asyncio.create_task(self._run_loop(), name="flux-gpu-worker")
        self._state = "READY"

    async def stop(self) -> None:
        if self._state in ("STOPPED", "DRAINING"):
            return
        self._state = "DRAINING"
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        self._fail_pending(WorkerUnavailableError("GPU worker is shutting down."))
        self._state = "STOPPED"

    def _fail_pending(self, exc: Exception) -> None:
        if self._overflow_item is not None:
            if not self._overflow_item.future.done():
                self._overflow_item.future.set_exception(exc)
            self._overflow_item = None
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(exc)

    def register_adapter(self, lora_id: str, filename: str) -> Path:
        return self._registry.register(lora_id, filename)

    def list_adapters(self) -> list[str]:
        return self._registry.list_ids()

    async def submit(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        if self._state != "READY":
            msg = f"GPU worker is not READY (state={self._state})"
            if self._last_error:
                msg = f"{msg}: {self._last_error}"
            raise WorkerUnavailableError(msg)

        if req.lora_id is not None:
            self._registry.get(req.lora_id)

        if self.pending_count() >= self._max_queue_size:
            raise QueueFullError(
                f"GPU worker queue is full (max_queue_size={self._max_queue_size}); retry later."
            )

        effective_seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
        norm_scale = req.lora_scale if req.lora_id is not None else 0.0
        batch_key = (
            req.lora_id,
            norm_scale,
            req.width,
            req.height,
            req.steps,
            req.guidance,
        )
        loop = asyncio.get_running_loop()
        item = _QueuedItem(
            request_id=f"req_{uuid.uuid4().hex[:12]}",
            req=req,
            effective_seed=effective_seed,
            enqueued_at=time.monotonic(),
            future=loop.create_future(),
            batch_key=batch_key,
        )
        self._queue.put_nowait(item)
        return await item.future

    async def _next_active_item(self) -> _QueuedItem:
        while True:
            if self._overflow_item is not None:
                item = self._overflow_item
                self._overflow_item = None
            else:
                item = await self._queue.get()
            if not item.future.cancelled():
                return item

    async def _collect_batch(self) -> list[_QueuedItem]:
        lead = await self._next_active_item()
        batch = [lead]
        if self._max_batch_size <= 1:
            return batch

        deadline = time.monotonic() + self._micro_batch_window_s
        while len(batch) < self._max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                candidate = await asyncio.wait_for(self._queue.get(), timeout=remaining)
            except TimeoutError:
                break
            if candidate.future.cancelled():
                continue
            if candidate.batch_key == lead.batch_key:
                batch.append(candidate)
            else:
                self._overflow_item = candidate
                break
        return batch

    async def _activate_adapter_if_needed(self, lora_id: str | None, lora_scale: float) -> float:
        target = (lora_id, lora_scale if lora_id is not None else 0.0)
        if target == self._current_adapter:
            return 0.0

        t0 = time.monotonic()
        try:
            if lora_id is None:
                await asyncio.to_thread(self._backend.clear_lora)
            else:
                path = self._registry.get(lora_id)
                await asyncio.to_thread(self._backend.set_lora, lora_id, path, lora_scale)
        except Exception as exc:
            # Attempt best-effort rollback to previous adapter state on failure.
            prev_id, prev_scale = self._current_adapter
            try:
                if prev_id is None:
                    await asyncio.to_thread(self._backend.clear_lora)
                else:
                    prev_path = self._registry.get(prev_id)
                    await asyncio.to_thread(self._backend.set_lora, prev_id, prev_path, prev_scale)
            except Exception:
                pass
            raise WorkerUnavailableError(f"Adapter activation failed for {lora_id}: {exc}") from exc

        self._current_adapter = target
        return (time.monotonic() - t0) * 1000.0

    async def _run_loop(self) -> None:
        try:
            while True:
                batch = await self._collect_batch()
                active_batch = [item for item in batch if not item.future.cancelled()]
                if not active_batch:
                    continue

                t_batch_start = time.monotonic()
                lead = active_batch[0]

                try:
                    adapter_switch_ms = await self._activate_adapter_if_needed(
                        lead.req.lora_id, lead.req.lora_scale
                    )
                    was_cold = self._cold_start
                    t_inf_0 = time.monotonic()
                    images = await asyncio.to_thread(
                        self._backend.generate_batch,
                        prompts=[item.req.prompt for item in active_batch],
                        seeds=[item.effective_seed for item in active_batch],
                        width=lead.req.width,
                        height=lead.req.height,
                        steps=lead.req.steps,
                        guidance=lead.req.guidance,
                    )
                    inference_ms = (time.monotonic() - t_inf_0) * 1000.0
                    self._cold_start = False

                    if len(images) != len(active_batch):
                        raise WorkerUnavailableError(
                            f"Pipeline returned {len(images)} images for batch of {len(active_batch)}."
                        )

                    hourly_rate = self._hourly_gpu_rate()
                    per_item_cost = round(
                        (hourly_rate / 3600.0) * (inference_ms / 1000.0) / len(active_batch), 6
                    )

                    for item, pil_img in zip(active_batch, images, strict=True):
                        if item.future.done():
                            continue
                        t_enc_0 = time.monotonic()
                        png_bytes = encode_pil_to_png(pil_img)
                        encode_ms = (time.monotonic() - t_enc_0) * 1000.0
                        queue_ms = (t_batch_start - item.enqueued_at) * 1000.0
                        total_ms = (time.monotonic() - item.enqueued_at) * 1000.0
                        resp = GenerateResponse(
                            request_id=item.request_id,
                            provider="self_hosted",
                            model=item.req.model or self._backend.model_id,
                            lora_id=item.req.lora_id,
                            requested_seed=item.req.seed,
                            effective_seed=item.effective_seed,
                            width=item.req.width,
                            height=item.req.height,
                            image_base64=(
                                base64.b64encode(png_bytes).decode("ascii")
                                if item.req.return_base64
                                else None
                            ),
                            estimated_cost_usd=per_item_cost,
                            telemetry=TelemetryBreakdown(
                                queue_ms=round(queue_ms, 2),
                                adapter_switch_ms=round(adapter_switch_ms, 2),
                                inference_ms=round(inference_ms, 2),
                                encode_ms=round(encode_ms, 2),
                                total_ms=round(total_ms, 2),
                                batch_size=len(active_batch),
                                cold_start=was_cold,
                            ),
                        )
                        item.future.set_result((png_bytes, resp))

                except Exception as exc:
                    err = (
                        exc
                        if isinstance(exc, WorkerUnavailableError)
                        else WorkerUnavailableError(f"GPU batch inference failed: {exc}")
                    )
                    self._last_error = str(err)
                    self._state = "FAILED"
                    for item in active_batch:
                        if not item.future.done():
                            item.future.set_exception(err)
                    self._fail_pending(err)
                    return
        except asyncio.CancelledError:
            return
