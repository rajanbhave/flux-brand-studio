"""Typer CLI entrypoint for flux-brand-studio."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
import uvicorn
from rich.console import Console

from flux_brand_studio.benchmark.cost_model import (
    compute_cost_comparison,
    write_cost_model_artifacts,
)
from flux_brand_studio.benchmark.runner import run_latency_benchmark
from flux_brand_studio.config import Settings, find_repo_root
from flux_brand_studio.evaluation.harness import default_candidates, run_evaluation
from flux_brand_studio.evaluation.vlm_judge import BedrockVLMJudge
from flux_brand_studio.providers.azure_bfl import AzureBFLProvider
from flux_brand_studio.providers.bfl import BFLProvider
from flux_brand_studio.providers.self_hosted import RemoteSelfHostedProvider
from flux_brand_studio.schemas import GenerateRequest, ProviderName
from flux_brand_studio.training.dataset import (
    build_contact_sheet,
    import_local_dataset,
    prepare_cc0_dataset,
    validate_dataset,
)
from flux_brand_studio.training.train_lora import LoraTrainingConfig, train_flux_lora

app = typer.Typer(name="flux-studio", help="Dual-backend FLUX serving, LoRA training, VLM eval, and GPU FinOps.")
dataset_app = typer.Typer(help="Prepare, import, validate, and inspect CC0 or licensed training datasets.")
app.add_typer(dataset_app, name="dataset")
console = Console()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host (defaults to 127.0.0.1 for SSM tunnel security)."),
    port: int = typer.Option(8000, help="Bind port."),
    provider_mode: str = typer.Option("auto", help="Self-hosted mode: auto | local | remote | disabled."),
) -> None:
    """Run the unified FastAPI image generation gateway."""
    import os
    from urllib.parse import urlparse

    settings = Settings()
    if provider_mode.lower() == "remote":
        parsed = urlparse(settings.self_hosted_url)
        target_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if parsed.hostname in {"127.0.0.1", "localhost", host} and target_port == port:
            raise typer.BadParameter(
                f"SELF_HOSTED_URL ({settings.self_hosted_url}) points to this listening server {host}:{port}; "
                "refusing recursive proxy configuration."
            )

    os.environ["SELF_HOSTED_MODE"] = provider_mode
    uvicorn.run("flux_brand_studio.service.app:create_app", factory=True, host=host, port=port)


@app.command()
def generate(
    prompt: str = typer.Option(..., help="Generation prompt."),
    provider: ProviderName = typer.Option("self_hosted", help="Provider: bfl | azure_bfl | self_hosted."),
    model: str | None = typer.Option(None, help="Optional model/deployment override."),
    width: int = typer.Option(1024),
    height: int = typer.Option(1024),
    steps: int = typer.Option(28),
    guidance: float = typer.Option(3.5),
    seed: int | None = typer.Option(None),
    lora_id: str | None = typer.Option(None),
    lora_scale: float = typer.Option(0.9),
    out: Path = typer.Option(Path("outputs/generated.png"), help="Local output PNG path."),
) -> None:
    """Generate a single image via configured provider and save locally."""
    settings = Settings()

    async def _run() -> None:
        if provider == "bfl":
            prov = BFLProvider(settings)
        elif provider == "azure_bfl":
            prov = AzureBFLProvider(settings)
        else:
            prov = RemoteSelfHostedProvider(settings)

        try:
            req = GenerateRequest(
                provider=provider,
                model=model,
                prompt=prompt,
                width=width,
                height=height,
                steps=steps,
                guidance=guidance,
                seed=seed,
                lora_id=lora_id,
                lora_scale=lora_scale,
                return_base64=False,
            )
            png_bytes, resp = await prov.generate(req)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(png_bytes)
            console.print(f"[green]Saved[/green] {out}")
            console.print_json(resp.model_dump_json())
        finally:
            await prov.close()

    asyncio.run(_run())


@dataset_app.command("cc0")
def dataset_cc0(
    sources: Path = typer.Option(Path("configs/dataset_cc0_sources.yaml")),
    out: Path = typer.Option(Path("data/kova_press")),
    image_size: int = typer.Option(1024),
) -> None:
    """Download curated CC0-1.0 printmaking artworks and generate provenance manifest."""
    summary = prepare_cc0_dataset(sources, out, image_size=image_size)
    console.print_json(json.dumps(summary))


@dataset_app.command("import")
def dataset_import(
    input_dir: Path = typer.Option(..., help="Directory of licensed PNG/JPG artwork."),
    out: Path = typer.Option(Path("data/custom_brand")),
    trigger_phrase: str = typer.Option("kovapress style"),
    license_name: str = typer.Option("User-Licensed"),
    attribution: str = typer.Option("User-supplied dataset"),
    reference_count: int = typer.Option(3),
    image_size: int = typer.Option(1024),
) -> None:
    """Import a local licensed image folder into training/reference splits with SHA-256 manifest."""
    summary = import_local_dataset(
        input_dir,
        out,
        trigger_phrase=trigger_phrase,
        license_name=license_name,
        attribution=attribution,
        reference_count=reference_count,
        image_size=image_size,
    )
    console.print_json(json.dumps(summary))


@dataset_app.command("validate")
def dataset_validate(
    dataset_dir: Path = typer.Option(Path("data/kova_press")),
    eval_prompts: Path | None = typer.Option(Path("configs/prompts_eval.yaml")),
) -> None:
    """Verify dataset provenance checksums, trigger captions, and disjoint eval split."""
    res = validate_dataset(dataset_dir, eval_prompts_path=eval_prompts)
    console.print_json(json.dumps(res))


@dataset_app.command("grid")
def dataset_grid(
    input_dir: Path = typer.Option(Path("data/kova_press/train")),
    out: Path = typer.Option(Path("data/kova_press/contact_sheet.png")),
    cols: int = typer.Option(4),
) -> None:
    """Render a labeled contact sheet from PNG/JPG files in input_dir."""
    imgs = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    labels = [p.stem for p in imgs]
    path = build_contact_sheet(imgs, labels, out, cols=cols)
    console.print(f"[green]Contact sheet saved:[/green] {path}")


@app.command()
def train(
    dataset_dir: Path = typer.Option(Path("data/kova_press")),
    output_dir: Path = typer.Option(Path("models/loras/kova_press")),
    steps: int = typer.Option(800),
    rank: int = typer.Option(16),
    lr: float = typer.Option(1e-4),
    dry_run: bool = typer.Option(False, help="Validate dataset and config on CPU without CUDA."),
    smoke_test: bool = typer.Option(False, help="Run a 1-step GPU forward/backward verification."),
) -> None:
    """Train a FLUX.1-dev LoRA adapter on a validated dataset."""
    settings = Settings()
    cfg = LoraTrainingConfig(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        model_id=settings.flux_model_id,
        hf_token=settings.hf_token,
        max_train_steps=steps,
        rank=rank,
        lora_alpha=rank,
        learning_rate=lr,
        gpu_instance_type=settings.gpu_instance_type,
        eval_prompts_path=find_repo_root() / "configs" / "prompts_eval.yaml",
    )
    summary = train_flux_lora(cfg, dry_run=dry_run, smoke_test=smoke_test)
    console.print_json(json.dumps(summary))


@app.command("eval")
def run_eval(
    prompts: Path = typer.Option(Path("configs/prompts_eval.yaml")),
    refs_dir: Path = typer.Option(Path("data/kova_press/refs")),
    out_dir: Path = typer.Option(Path("artifacts/eval")),
    hosted_provider: str = typer.Option("bfl", help="Hosted baseline: bfl | azure_bfl."),
    hosted_model: str = typer.Option("flux-pro-1.1"),
    include_hosted: bool = typer.Option(True, "--include-hosted/--no-include-hosted", help="Include hosted baseline candidate."),
    lora_id: str = typer.Option("kova_press"),
    with_vision_metrics: bool = typer.Option(False, help="Also compute CLIPScore and DINOv2 (requires eval-vision extra)."),
    max_prompts: int | None = typer.Option(None, help="Limit prompt count for cheap smoke runs."),
) -> None:
    """Run Bedrock VLM + optional CLIP/DINOv2 evaluation harness."""
    settings = Settings()

    async def _run() -> None:
        sh_prov = RemoteSelfHostedProvider(settings)
        prov_map = {"self_hosted": sh_prov}
        if include_hosted:
            if hosted_provider == "azure_bfl":
                prov_map["azure_bfl"] = AzureBFLProvider(settings)
            else:
                prov_map["bfl"] = BFLProvider(settings)

        meta = await sh_prov.get_server_metadata()
        adapter_hash = str(meta.get("adapter_hashes", {}).get(lora_id, "none"))
        sh_model = str(meta.get("model_id") or settings.flux_model_id)

        judge = BedrockVLMJudge(settings)
        scorer = None
        if with_vision_metrics:
            from flux_brand_studio.evaluation.embeddings import ClipDinoScorer

            scorer = ClipDinoScorer()

        candidates = default_candidates(
            hosted_provider=hosted_provider,
            hosted_model=hosted_model,
            self_hosted_model=sh_model,
            lora_id=lora_id,
            adapter_hash=adapter_hash,
            include_hosted=include_hosted,
        )
        use_seed = not (
            hosted_provider == "azure_bfl" and settings.azure_bfl_route_mode == "openai_images"
        )
        try:
            res = await run_evaluation(
                providers=prov_map,
                judge=judge,
                refs_dir=refs_dir,
                out_dir=out_dir,
                prompts_path=prompts,
                candidates=candidates,
                vision_scorer=scorer,
                max_prompts=max_prompts,
                use_seed=use_seed,
            )
            console.print_json(json.dumps(res["summary"]))
        finally:
            for p in prov_map.values():
                await p.close()

    asyncio.run(_run())


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("artifacts/bench")),
    self_hosted_url: str | None = typer.Option(None),
    include_bfl: bool = typer.Option(True),
    include_azure: bool = typer.Option(False),
    n_warm: int = typer.Option(10),
    requests_per_concurrency: int = typer.Option(8),
    lora_id: str | None = typer.Option(None),
) -> None:
    """Run cold, warm, and concurrent latency benchmarks plus capacity-aware cost model."""
    settings = Settings()
    if self_hosted_url:
        settings.self_hosted_url = self_hosted_url

    async def _run() -> None:
        prov_map = {"self_hosted": RemoteSelfHostedProvider(settings)}
        if include_bfl and settings.bfl_api_key:
            prov_map["bfl"] = BFLProvider(settings)
        if include_azure and settings.azure_bfl_endpoint and settings.azure_bfl_api_key:
            prov_map["azure_bfl"] = AzureBFLProvider(settings)

        azure_use_seed = settings.azure_bfl_route_mode != "openai_images"
        try:
            res = await run_latency_benchmark(
                providers=prov_map,
                out_dir=out_dir,
                n_warm=n_warm,
                requests_per_concurrency=requests_per_concurrency,
                lora_id=lora_id,
                instance_type=settings.gpu_instance_type,
                azure_use_seed=azure_use_seed,
            )
            console.print(f"[green]Benchmark report written to[/green] {out_dir / 'bench_report.md'}")
            console.print_json(json.dumps(res["stats"]))
        finally:
            for p in prov_map.values():
                await p.close()

    asyncio.run(_run())


@app.command("cost-model")
def cost_model_cmd(
    sec_per_image: float = typer.Option(8.4, help="Measured or modeled self-hosted seconds per 1024x1024 image."),
    instance_type: str = typer.Option("g6e.xlarge", help="AWS instance type key from configs/pricing.yaml."),
    out_dir: Path = typer.Option(Path("artifacts/cost_model")),
) -> None:
    """Generate offline utilization-adjusted FinOps cost tables and PNG break-even charts."""
    report = compute_cost_comparison(sec_per_image=sec_per_image, instance_type=instance_type)
    files = write_cost_model_artifacts(report, out_dir)
    console.print(f"[green]FinOps artifacts generated:[/green] {files['markdown']}, {files['chart']}")


if __name__ == "__main__":
    app()
