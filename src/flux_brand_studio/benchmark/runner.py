"""Async latency & concurrency benchmark runner across hosted and self-hosted backends."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flux_brand_studio.benchmark.cost_model import (
    compute_cost_comparison,
    write_cost_model_artifacts,
)
from flux_brand_studio.providers.base import ImageProvider
from flux_brand_studio.schemas import BenchmarkSample, GenerateRequest, LatencyStats


def aggregate_latency_stats(
    samples: list[BenchmarkSample],
    *,
    provider: str,
    scenario: str,
    concurrency: int,
    wall_duration_s: float | None = None,
) -> LatencyStats:
    """Compute latency percentiles and throughput; suppress p99 when sample_count < 20."""
    n_total = len(samples)
    ok = [s for s in samples if s.success]
    n_ok = len(ok)
    error_rate = round((n_total - n_ok) / n_total, 4) if n_total > 0 else 0.0

    if n_ok == 0:
        return LatencyStats(
            provider=provider,
            scenario=scenario,
            concurrency=concurrency,
            sample_count=n_total,
            success_count=0,
            error_rate=error_rate,
        )

    totals = np.asarray([s.total_ms for s in ok], dtype=np.float64)
    walls = np.asarray([s.client_wall_ms or s.total_ms for s in ok], dtype=np.float64)
    p50 = round(float(np.percentile(totals, 50)), 2)
    p95 = round(float(np.percentile(totals, 95)), 2)
    p99 = round(float(np.percentile(totals, 99)), 2) if n_ok >= 20 else None
    mean_ms = round(float(np.mean(totals)), 2)
    mean_wall = round(float(np.mean(walls)), 2)
    mean_queue = round(float(np.mean([s.queue_ms for s in ok])), 2)
    mean_inf = round(float(np.mean([s.inference_ms for s in ok])), 2)
    mean_poll = round(float(np.mean([s.poll_ms for s in ok])), 2)

    if wall_duration_s and wall_duration_s > 0:
        throughput = round((n_ok / wall_duration_s) * 60.0, 2)
    else:
        sum_s = float(np.sum(walls)) / 1000.0
        throughput = round((n_ok / sum_s) * 60.0, 2) if sum_s > 0 else None

    return LatencyStats(
        provider=provider,
        scenario=scenario,
        concurrency=concurrency,
        sample_count=n_total,
        success_count=n_ok,
        error_rate=error_rate,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        mean_ms=mean_ms,
        mean_client_wall_ms=mean_wall,
        mean_queue_ms=mean_queue,
        mean_inference_ms=mean_inf,
        mean_poll_ms=mean_poll,
        throughput_img_per_min=throughput,
    )


async def _run_burst(
    provider: ImageProvider,
    *,
    provider_name: str,
    scenario: str,
    concurrency: int,
    total_requests: int,
    prompt: str,
    model: str | None,
    lora_id: str | None,
    width: int,
    height: int,
    steps: int,
    use_seed: bool = True,
) -> tuple[list[BenchmarkSample], float]:
    sem = asyncio.Semaphore(concurrency)
    t_wall_0 = time.monotonic()

    async def _one(idx: int) -> BenchmarkSample:
        async with sem:
            req = GenerateRequest(
                provider=provider_name,  # type: ignore[arg-type]
                model=model,
                prompt=prompt,
                width=width,
                height=height,
                steps=steps,
                seed=(5000 + idx) if use_seed else None,
                lora_id=lora_id,
                return_base64=False,
            )
            t_req_0 = time.monotonic()
            try:
                _bytes, resp = await provider.generate(req)
                wall_ms = (time.monotonic() - t_req_0) * 1000.0
                return BenchmarkSample(
                    provider=provider_name,
                    scenario=scenario,
                    concurrency=concurrency,
                    request_index=idx,
                    success=True,
                    client_wall_ms=round(wall_ms, 2),
                    total_ms=resp.telemetry.total_ms,
                    queue_ms=resp.telemetry.queue_ms,
                    inference_ms=resp.telemetry.inference_ms,
                    poll_ms=resp.telemetry.poll_ms,
                    cold_start=resp.telemetry.cold_start,
                    estimated_cost_usd=resp.estimated_cost_usd,
                )
            except Exception as exc:  # noqa: BLE001
                wall_ms = (time.monotonic() - t_req_0) * 1000.0
                return BenchmarkSample(
                    provider=provider_name,
                    scenario=scenario,
                    concurrency=concurrency,
                    request_index=idx,
                    success=False,
                    client_wall_ms=round(wall_ms, 2),
                    error=str(exc),
                )

    results = await asyncio.gather(*[_one(i) for i in range(total_requests)])
    wall_s = time.monotonic() - t_wall_0
    return list(results), wall_s


def _plot_latency_chart(stats: list[LatencyStats], output_path: Path) -> Path:
    valid = [s for s in stats if s.p50_ms is not None]
    labels = [f"{s.provider}\n{s.scenario} (c={s.concurrency})" for s in valid]
    p50s = [s.p50_ms or 0.0 for s in valid]
    p95s = [s.p95_ms or 0.0 for s in valid]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8.0, len(labels) * 1.4), 5.0), dpi=160)
    if valid:
        ax.bar(x - width / 2, p50s, width, label="p50 (ms)", color="#1B3B8B")
        ax.bar(x + width / 2, p95s, width, label="p95 (ms)", color="#E63E26")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Generation Latency (p50 vs p95) Across Providers & Concurrency")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    if valid:
        ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


async def run_latency_benchmark(
    *,
    providers: dict[str, ImageProvider],
    out_dir: Path,
    prompt: str = "kovapress style, a coastal lighthouse on basalt cliffs at dusk",
    n_warm: int = 10,
    concurrency_levels: tuple[int, ...] = (1, 2, 4),
    requests_per_concurrency: int = 8,
    width: int = 1024,
    height: int = 1024,
    steps: int = 28,
    lora_id: str | None = None,
    instance_type: str = "g6e.xlarge",
    azure_use_seed: bool = True,
) -> dict[str, Any]:
    """Run cold, warm sequential, and concurrent benchmarks and feed measured speed into cost model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_samples: list[BenchmarkSample] = []
    all_stats: list[LatencyStats] = []

    for pname, prov in providers.items():
        use_lora = lora_id if pname == "self_hosted" else None
        use_seed = not (pname == "azure_bfl" and not azure_use_seed)

        cold_samples, cold_wall = await _run_burst(
            prov,
            provider_name=pname,
            scenario="cold_start",
            concurrency=1,
            total_requests=1,
            prompt=prompt,
            model=None,
            lora_id=use_lora,
            width=width,
            height=height,
            steps=steps,
            use_seed=use_seed,
        )
        all_samples.extend(cold_samples)
        all_stats.append(
            aggregate_latency_stats(
                cold_samples, provider=pname, scenario="cold_start", concurrency=1, wall_duration_s=cold_wall
            )
        )

        warm_samples, warm_wall = await _run_burst(
            prov,
            provider_name=pname,
            scenario="warm_seq",
            concurrency=1,
            total_requests=n_warm,
            prompt=prompt,
            model=None,
            lora_id=use_lora,
            width=width,
            height=height,
            steps=steps,
            use_seed=use_seed,
        )
        all_samples.extend(warm_samples)
        all_stats.append(
            aggregate_latency_stats(
                warm_samples, provider=pname, scenario="warm_seq", concurrency=1, wall_duration_s=warm_wall
            )
        )

        for conc in concurrency_levels:
            burst_samples, burst_wall = await _run_burst(
                prov,
                provider_name=pname,
                scenario="concurrent",
                concurrency=conc,
                total_requests=requests_per_concurrency,
                prompt=prompt,
                model=None,
                lora_id=use_lora,
                width=width,
                height=height,
                steps=steps,
                use_seed=use_seed,
            )
            all_samples.extend(burst_samples)
            all_stats.append(
                aggregate_latency_stats(
                    burst_samples,
                    provider=pname,
                    scenario="concurrent",
                    concurrency=conc,
                    wall_duration_s=burst_wall,
                )
            )

    # Derive measured economics ONLY from actual successful self_hosted throughput (never fabricate fallback).
    sh_candidates = [
        s
        for s in all_stats
        if s.provider == "self_hosted"
        and s.scenario in ("warm_seq", "concurrent")
        and s.success_count > 0
        and s.throughput_img_per_min
    ]
    cost_report = None
    cost_chart_path: str | None = None
    if sh_candidates:
        best_sh = max(sh_candidates, key=lambda s: float(s.throughput_img_per_min or 0.0))
        sec_per_img = 60.0 / float(best_sh.throughput_img_per_min)
        cost_report = compute_cost_comparison(sec_per_image=sec_per_img, instance_type=instance_type)
        cost_files = write_cost_model_artifacts(cost_report, out_dir / "cost_model")
        cost_chart_path = str(cost_files["chart"])

    latency_chart = _plot_latency_chart(all_stats, out_dir / "latency_comparison.png")

    md_lines = [
        "# Latency & Concurrency Benchmark Report",
        "",
        "| Provider | Scenario | Concurrency | Samples (OK/Total) | Error Rate | p50 (ms) | p95 (ms) | p99 (ms) | Client Wall (ms) | Queue (ms) | Inference (ms) | Poll (ms) | Throughput (img/min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for st in all_stats:
        p99_str = f"{st.p99_ms}" if st.p99_ms is not None else "N/A (n<20)"
        md_lines.append(
            f"| `{st.provider}` | {st.scenario} | {st.concurrency} | {st.success_count}/{st.sample_count} | "
            f"{st.error_rate:.2%} | {st.p50_ms} | {st.p95_ms} | {p99_str} | {st.mean_client_wall_ms} | "
            f"{st.mean_queue_ms} | {st.mean_inference_ms} | {st.mean_poll_ms} | {st.throughput_img_per_min} |"
        )
    if cost_report is None:
        md_lines.extend(
            [
                "",
                "> **Cost Model Note:** No successful self-hosted requests completed; measured GPU unit economics omitted.",
            ]
        )
    (out_dir / "bench_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    payload = {
        "stats": [s.model_dump() for s in all_stats],
        "samples": [s.model_dump() for s in all_samples],
        "cost_model": cost_report.model_dump() if cost_report else None,
        "latency_chart": str(latency_chart),
        "cost_chart": cost_chart_path,
    }
    (out_dir / "bench_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
