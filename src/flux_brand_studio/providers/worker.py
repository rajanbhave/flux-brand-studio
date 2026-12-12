"""Single-GPU worker with serialized executor, strict FIFO micro-batching, and safe LoRA registry."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import hashlib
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
        self._loaded_adapter_hashes: dict[str, str] = {}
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

    def set_lora(
        self, lora_id: str, adapter_path: Path, scale: float, *, sha256: str | None = None
    ) -> None:
        self.load_pipeline()
        version_key = sha256 or str(adapter_path)
        if self._loaded_adapter_hashes.get(lora_id) != version_key:
            if lora_id in self._loaded_adapter_hashes and hasattr(self._pipe, "delete_adapters"):
                self._pipe.delete_adapters(lora_id)
            self._pipe.load_lora_weights(str(adapter_path), adapter_name=lora_id)
            self._loaded_adapter_hashes[lora_id] = version_key
        if hasattr(self._pipe, "enable_lora"):
            self._pipe.enable_lora()
        self._pipe.set_adapters([lora_id], adapter_weights=[scale])

    def clear_lora(self) -> None:
        if self._pipe is not None and self._loaded_adapter_hashes:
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


@dataclass(frozen=True)
class AdapterEntry:
    path: Path
    sha256: str


class AdapterRegistry:
    """Server-controlled LoRA manifest confined strictly inside lora_dir."""

    def __init__(self, lora_dir: Path) -> None:
        self._lora_dir = lora_dir.resolve()
        self._adapters: dict[str, AdapterEntry] = {}

    @property
    def lora_dir(self) -> Path:
        return self._lora_dir

    def _validate_relative_path(self, filename: str | Path) -> Path:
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

    @staticmethod
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    def register(self, lora_id: str, filename: str | Path) -> Path:
        resolved = self._validate_relative_path(filename)
        digest = self._file_sha256(resolved)
        self._adapters[lora_id] = AdapterEntry(path=resolved, sha256=digest)
        return resolved

    def get(self, lora_id: str) -> AdapterEntry:
        entry = self._adapters.get(lora_id)
        if entry is None:
            raise AdapterNotFoundError(f"LoRA adapter '{lora_id}' is not registered.")
        return entry

    def list_ids(self) -> list[str]:
        return sorted(self._adapters.keys())

    def hashes_map(self) -> dict[str, str]:
        return {k: v.sha256 for k, v in sorted(self._adapters.items())}

    def scan_manifest(self) -> list[str]:
        """Auto-register validated .safetensors adapters inside LORA_DIR."""
        if not self._lora_dir.is_dir():
            return []
        for entry in sorted(self._lora_dir.iterdir()):
            if entry.is_file() and entry.suffix == ".safetensors":
                with contextlib.suppress(AdapterSecurityError, AdapterNotFoundError):
                    if entry.stem not in self._adapters:
                        self.register(entry.stem, entry.name)
            elif entry.is_dir():
                rel = Path(entry.name) / "pytorch_lora_weights.safetensors"
                with contextlib.suppress(AdapterSecurityError, AdapterNotFoundError):
                    if entry.name not in self._adapters:
                        self.register(entry.name, rel)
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
    """Single-worker async GPU scheduler with serialized executor and contiguous FIFO micro-batching."""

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
        self._max_batch_size = min(4, max(1, settings.max_batch_size))
        self._micro_batch_window_s = max(0.0, settings.micro_batch_window_ms / 1000.0)
        self._registry = AdapterRegistry(settings.lora_dir)
        self._registry.scan_manifest()

        self._queue: asyncio.Queue[_QueuedItem] = asyncio.Queue(maxsize=self._max_queue_size)
        self._overflow_item: _QueuedItem | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._state: WorkerState = "STOPPED"
        self._last_error: str | None = None
        self._cold_start: bool = True
        self._current_adapter: tuple[str | None, str | None, float] = (None, None, 0.0)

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
        async with self._lifecycle_lock:
            if self._worker_task is not None and not self._worker_task.done():
                return
            self._state = "STARTING"
            self._last_error = None
            self._stop_event = asyncio.Event()
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="flux-gpu"
            )
            self._worker_task = asyncio.create_task(self._run_loop(), name="flux-gpu-worker")
            self._state = "READY"

    async def stop(self) -> None:
        async with self._lifecycle_lock:
            if self._state == "STOPPED":
                return
            self._state = "DRAINING"
            self._stop_event.set()
            if self._worker_task is not None:
                await self._worker_task
                self._worker_task = None
            self._fail_pending(WorkerUnavailableError("GPU worker is shutting down."))
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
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

    async def _run_in_gpu_thread(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        assert self._executor is not None
        loop = asyncio.get_running_loop()
        call = functools.partial(fn, *args, **kwargs)
        return await loop.run_in_executor(self._executor, call)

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
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise QueueFullError(
                f"GPU worker queue is full (max_queue_size={self._max_queue_size}); retry later."
            ) from exc
        return await item.future

    async def _get_or_stop(self, timeout: float | None = None) -> _QueuedItem | None:
        if self._stop_event.is_set():
            return None
        get_task = asyncio.create_task(self._queue.get())
        stop_task = asyncio.create_task(self._stop_event.wait())
        try:
            done, pending = await asyncio.wait(
                {get_task, stop_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await p
            if get_task in done and not get_task.cancelled():
                return get_task.result()
            return None
        except BaseException:
            for t in (get_task, stop_task):
                if not t.done():
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await t
            raise

    async def _next_active_item(self) -> _QueuedItem | None:
        while True:
            if self._stop_event.is_set():
                return None
            if self._overflow_item is not None:
                item = self._overflow_item
                self._overflow_item = None
            else:
                item = await self._get_or_stop()
                if item is None:
                    return None
            if not item.future.cancelled():
                return item

    async def _collect_batch(self) -> list[_QueuedItem]:
        lead = await self._next_active_item()
        if lead is None:
            return []
        batch = [lead]
        if self._max_batch_size <= 1:
            return batch

        deadline = time.monotonic() + self._micro_batch_window_s
        while len(batch) < self._max_batch_size:
            if self._stop_event.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            candidate = await self._get_or_stop(timeout=remaining)
            if candidate is None:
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
        if lora_id is None:
            target: tuple[str | None, str | None, float] = (None, None, 0.0)
            entry = None
        else:
            entry = self._registry.get(lora_id)
            target = (lora_id, entry.sha256, lora_scale)

        if target == self._current_adapter:
            return 0.0

        t0 = time.monotonic()
        try:
            if lora_id is None or entry is None:
                await self._run_in_gpu_thread(self._backend.clear_lora)
            else:
                try:
                    await self._run_in_gpu_thread(
                        self._backend.set_lora, lora_id, entry.path, lora_scale, sha256=entry.sha256
                    )
                except TypeError:
                    await self._run_in_gpu_thread(
                        self._backend.set_lora, lora_id, entry.path, lora_scale
                    )
        except Exception as exc:
            prev_id, prev_sha, prev_scale = self._current_adapter
            try:
                if prev_id is None:
                    await self._run_in_gpu_thread(self._backend.clear_lora)
                else:
                    prev_entry = self._registry.get(prev_id)
                    try:
                        await self._run_in_gpu_thread(
                            self._backend.set_lora, prev_id, prev_entry.path, prev_scale, sha256=prev_sha
                        )
                    except TypeError:
                        await self._run_in_gpu_thread(
                            self._backend.set_lora, prev_id, prev_entry.path, prev_scale
                        )
            except Exception as rollback_exc:
                raise WorkerUnavailableError(
                    f"Adapter activation failed for {lora_id} ({exc}) and rollback failed ({rollback_exc})"
                ) from rollback_exc
            raise WorkerUnavailableError(f"Adapter activation failed for {lora_id}: {exc}") from exc

        self._current_adapter = target
        return (time.monotonic() - t0) * 1000.0

    async def _run_loop(self) -> None:
        active_batch: list[_QueuedItem] = []
        try:
            while not self._stop_event.is_set():
                batch = await self._collect_batch()
                if not batch:
                    break
                if self._stop_event.is_set():
                    stop_err = WorkerUnavailableError("GPU worker is shutting down.")
                    for item in batch:
                        if not item.future.done():
                            item.future.set_exception(stop_err)
                    break

                active_batch = [item for item in batch if not item.future.cancelled()]
                if not active_batch:
                    continue

                t_batch_start = time.monotonic()
                lead = active_batch[0]

                try:
                    adapter_switch_ms = await self._activate_adapter_if_needed(
                        lead.req.lora_id, lead.req.lora_scale
                    )
                    # Re-check cancellations right after awaiting adapter activation.
                    active_batch = [item for item in active_batch if not item.future.cancelled()]
                    if not active_batch:
                        continue

                    was_cold = self._cold_start
                    t_inf_0 = time.monotonic()
                    images = await self._run_in_gpu_thread(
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
                            model=self._backend.model_id,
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
                    active_batch = []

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
                    active_batch = []
                    self._fail_pending(err)
                    return
        finally:
            if active_batch:
                err = WorkerUnavailableError("GPU worker stopped before batch settled.")
                for item in active_batch:
                    if not item.future.done():
                        item.future.set_exception(err)
            self._fail_pending(WorkerUnavailableError("GPU worker stopped."))
