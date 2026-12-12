"""Tests for latency & concurrency benchmark runner and small-sample p99 suppression."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from flux_brand_studio.benchmark.runner import aggregate_latency_stats, run_latency_benchmark
from flux_brand_studio.schemas import (
    BenchmarkSample,
    GenerateRequest,
    GenerateResponse,
    TelemetryBreakdown,
)


def test_p99_suppressed_under_20_samples() -> None:
    small = [
        BenchmarkSample(
            provider="bfl",
            scenario="warm_seq",
            concurrency=1,
            request_index=i,
            success=True,
            total_ms=1000.0 + i * 10.0,
        )
        for i in range(10)
    ]
    st_small = aggregate_latency_stats(small, provider="bfl", scenario="warm_seq", concurrency=1)
    assert st_small.p99_ms is None
    assert st_small.p50_ms is not None
    assert st_small.p95_ms is not None

    large = [
        BenchmarkSample(
            provider="bfl",
            scenario="warm_seq",
            concurrency=1,
            request_index=i,
            success=True,
            total_ms=1000.0 + i * 10.0,
        )
        for i in range(20)
    ]
    st_large = aggregate_latency_stats(large, provider="bfl", scenario="warm_seq", concurrency=1)
    assert st_large.p99_ms is not None


class StubBenchProvider:
    def __init__(self, name: str, delay_s: float = 0.005) -> None:
        self.name = name
        self._delay_s = delay_s
        self._first = True

    async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
        await asyncio.sleep(self._delay_s)
        cold = self._first
        self._first = False
        return b"png", GenerateResponse(
            request_id="r",
            provider=req.provider,
            model="stub",
            width=req.width,
            height=req.height,
            image_base64=None,
            estimated_cost_usd=0.01,
            telemetry=TelemetryBreakdown(
                total_ms=self._delay_s * 1000.0,
                inference_ms=self._delay_s * 1000.0,
                cold_start=cold,
            ),
        )

    async def health(self) -> dict[str, Any]:
        return {"ok": True}

    async def list_adapters(self) -> list[str]:
        return []

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_run_latency_benchmark_produces_reports_and_charts(tmp_path: Path) -> None:
    providers = {"self_hosted": StubBenchProvider("self_hosted")}
    res = await run_latency_benchmark(
        providers=providers,
        out_dir=tmp_path / "bench",
        n_warm=3,
        concurrency_levels=(1, 2, 4),
        requests_per_concurrency=4,
        width=256,
        height=256,
        steps=4,
    )
    assert len(res["stats"]) == 5  # cold_start + warm_seq + c=1,2,4
    assert (tmp_path / "bench" / "bench_results.json").is_file()
    assert (tmp_path / "bench" / "bench_report.md").is_file()
    assert (tmp_path / "bench" / "latency_comparison.png").is_file()
    assert (tmp_path / "bench" / "cost_model" / "plot_cost_vs_volume.png").is_file()


@pytest.mark.asyncio
async def test_benchmark_all_failures_omits_cost_model(tmp_path: Path) -> None:
    class FailingProvider(StubBenchProvider):
        async def generate(self, req: GenerateRequest) -> tuple[bytes, GenerateResponse]:
            raise RuntimeError("GPU unreachable")

    res = await run_latency_benchmark(
        providers={"self_hosted": FailingProvider("self_hosted")},
        out_dir=tmp_path / "bench_fail",
        n_warm=2,
        concurrency_levels=(1,),
        requests_per_concurrency=2,
        width=256,
        height=256,
    )
    assert res["cost_model"] is None
    assert "No successful self-hosted requests completed" in (tmp_path / "bench_fail" / "bench_report.md").read_text(encoding="utf-8")
