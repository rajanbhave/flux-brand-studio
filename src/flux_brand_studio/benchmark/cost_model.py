"""Capacity-aware GPU FinOps utilization and break-even cost model."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flux_brand_studio.config import load_pricing_config
from flux_brand_studio.schemas import CostModelReport, CostScenarioResult, UtilizationTierResult


def compute_cost_comparison(
    *,
    sec_per_image: float,
    instance_type: str = "g6e.xlarge",
    pricing_cfg: dict[str, Any] | None = None,
    utilizations: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.80, 1.00),
    bfl_pro_model: str = "flux-pro-1.1",
    bfl_dev_model: str = "flux-dev",
) -> CostModelReport:
    """Compute utilization-adjusted GPU unit economics and capacity-feasible break-even volumes."""
    if sec_per_image <= 0:
        raise ValueError("sec_per_image must be strictly positive.")

    pricing = pricing_cfg or load_pricing_config()
    pricing_as_of = str(pricing.get("pricing_as_of", "2026-12-12"))
    ec2_cfg = pricing.get("aws_ec2", {})
    monthly_hours_d = Decimal(str(ec2_cfg.get("monthly_hours", 730)))
    ebs_gb_d = Decimal(str(ec2_cfg.get("default_ebs_gb", 150)))
    ebs_rate_d = Decimal(str(ec2_cfg.get("ebs_gp3_gb_month", 0.08)))
    monthly_storage_d = (ebs_gb_d * ebs_rate_d).quantize(Decimal("0.01"))

    inst = ec2_cfg.get("instances", {}).get(instance_type)
    if not inst:
        raise KeyError(f"Instance type '{instance_type}' not found in pricing.yaml")

    bfl_models = pricing.get("bfl", {}).get("models", {})
    bfl_pro_d = Decimal(str(bfl_models.get(bfl_pro_model, 0.04)))
    bfl_dev_d = Decimal(str(bfl_models.get(bfl_dev_model, 0.025)))
    bfl_pro_price = float(bfl_pro_d)
    bfl_dev_price = float(bfl_dev_d)
    img_per_sec = 1.0 / sec_per_image

    scenarios: list[CostScenarioResult] = []
    for billing_mode in ("on_demand", "spot"):
        hourly_d = Decimal(str(inst[f"{billing_mode}_hourly"]))
        availability = float(inst[f"{billing_mode}_availability"])
        monthly_fixed_d = (hourly_d * monthly_hours_d + monthly_storage_d).quantize(Decimal("0.01"))
        monthly_fixed = float(monthly_fixed_d)

        # Exact decimal floor division avoids float precision off-by-one errors on boundary volumes.
        pro_break_even = int(monthly_fixed_d // bfl_pro_d) + 1
        dev_break_even = int(monthly_fixed_d // bfl_dev_d) + 1

        tiers: list[UtilizationTierResult] = []
        for util in utilizations:
            cap = math.floor(img_per_sec * 3600.0 * float(monthly_hours_d) * util * availability)
            eff_cost = round(monthly_fixed / cap, 4) if cap > 0 else None
            tiers.append(
                UtilizationTierResult(
                    utilization=util,
                    monthly_capacity_images=cap,
                    effective_cost_per_image_usd=eff_cost,
                    vs_bfl_pro_break_even_volume=pro_break_even,
                    vs_bfl_pro_feasible=pro_break_even <= cap,
                    vs_bfl_dev_break_even_volume=dev_break_even,
                    vs_bfl_dev_feasible=dev_break_even <= cap,
                )
            )

        scenarios.append(
            CostScenarioResult(
                instance_type=instance_type,
                billing_mode=billing_mode,  # type: ignore[arg-type]
                hourly_gpu_usd=float(hourly_d),
                monthly_storage_usd=float(monthly_storage_d),
                monthly_fixed_usd=monthly_fixed,
                availability=availability,
                tiers=tiers,
            )
        )

    return CostModelReport(
        pricing_as_of=pricing_as_of,
        sec_per_image=round(sec_per_image, 3),
        measured_images_per_sec=round(img_per_sec, 4),
        bfl_pro_per_image_usd=bfl_pro_price,
        bfl_dev_per_image_usd=bfl_dev_price,
        scenarios=scenarios,
    )


def render_cost_markdown(report: CostModelReport) -> str:
    """Format CostModelReport into a readable Markdown FinOps summary."""
    lines = [
        "# Capacity-Aware GPU FinOps Cost Model",
        "",
        f"- **Pricing Effective Date:** {report.pricing_as_of}",
        f"- **Throughput Assumption:** {report.sec_per_image}s / image ({report.measured_images_per_sec:.4f} img/s)",
        f"- **Hosted Baselines:** BFL Pro `${report.bfl_pro_per_image_usd:.3f}`/img | BFL Dev `${report.bfl_dev_per_image_usd:.3f}`/img",
        "- *Note: Serving compute is modeled independently from one-time LoRA training and Bedrock judge evaluation costs.*",
        "",
    ]
    for sc in report.scenarios:
        label = "On-Demand" if sc.billing_mode == "on_demand" else "Spot (Interruptible Scenario)"
        lines.extend(
            [
                f"## {sc.instance_type} ({label})",
                "",
                f"- **Hourly Rate:** `${sc.hourly_gpu_usd:.3f}/hr` | **Storage (EBS gp3):** `${sc.monthly_storage_usd:.2f}/mo` | "
                f"**Monthly Fixed:** `${sc.monthly_fixed_usd:,.2f}/mo` | **Availability:** `{sc.availability * 100:.1f}%`",
                "",
                "| Utilization | Monthly Capacity | Effective $/Image | Break-Even vs BFL Pro | Break-Even vs BFL Dev |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for tier in sc.tiers:
            pro_txt = (
                f"{tier.vs_bfl_pro_break_even_volume:,} (feasible)"
                if tier.vs_bfl_pro_feasible
                else f"{tier.vs_bfl_pro_break_even_volume:,} (infeasible)"
            )
            dev_txt = (
                f"{tier.vs_bfl_dev_break_even_volume:,} (feasible)"
                if tier.vs_bfl_dev_feasible
                else f"{tier.vs_bfl_dev_break_even_volume:,} (infeasible)"
            )
            eff_txt = f"${tier.effective_cost_per_image_usd:.4f}" if tier.effective_cost_per_image_usd else "N/A"
            lines.append(
                f"| {int(tier.utilization * 100)}% | {tier.monthly_capacity_images:,} | {eff_txt} | {pro_txt} | {dev_txt} |"
            )
        lines.append("")
    return "\n".join(lines)


def plot_cost_vs_volume(report: CostModelReport, output_path: Path) -> Path:
    """Render monthly cost vs. monthly image volume chart with break-even and capacity markers."""
    max_cap = max(t.monthly_capacity_images for s in report.scenarios for t in s.tiers)
    x_max = max(80_000, int(max_cap * 0.5))
    volumes = [0, 5_000, 10_000, 15_000, 25_000, 40_000, 60_000, x_max]
    volumes = sorted(set(v for v in volumes if v <= x_max))

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=160)
    ax.plot(
        volumes,
        [v * report.bfl_pro_per_image_usd for v in volumes],
        label=f"Hosted BFL Pro (${report.bfl_pro_per_image_usd:.3f}/img)",
        color="#E63E26",
        linewidth=2.4,
    )
    ax.plot(
        volumes,
        [v * report.bfl_dev_per_image_usd for v in volumes],
        label=f"Hosted BFL Dev (${report.bfl_dev_per_image_usd:.3f}/img)",
        color="#D4A359",
        linewidth=2.0,
        linestyle="--",
    )

    colors = {"on_demand": "#1B3B8B", "spot": "#2A7B6F"}
    for sc in report.scenarios:
        tag = "On-Demand" if sc.billing_mode == "on_demand" else "Spot"
        ax.axhline(
            sc.monthly_fixed_usd,
            label=f"{sc.instance_type} {tag} (${sc.monthly_fixed_usd:,.0f}/mo fixed)",
            color=colors.get(sc.billing_mode, "#333333"),
            linewidth=2.2,
        )
        be_pro = sc.tiers[0].vs_bfl_pro_break_even_volume
        if be_pro <= x_max:
            ax.scatter([be_pro], [sc.monthly_fixed_usd], color=colors.get(sc.billing_mode, "#333333"), zorder=5)
            ax.annotate(
                f"{tag} break-even\n{be_pro:,} imgs",
                xy=(be_pro, sc.monthly_fixed_usd),
                xytext=(be_pro + x_max * 0.03, sc.monthly_fixed_usd + 160),
                fontsize=8.5,
                arrowprops={"arrowstyle": "->", "lw": 0.8},
            )

    ax.set_title(
        f"Monthly Image Cost vs. Volume ({report.sec_per_image}s/img, pricing {report.pricing_as_of})",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Monthly Image Volume")
    ax.set_ylabel("Monthly Spend (USD)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def write_cost_model_artifacts(report: CostModelReport, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "cost_model.json"
    md_path = out_dir / "cost_model.md"
    png_path = out_dir / "plot_cost_vs_volume.png"
    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    md_path.write_text(render_cost_markdown(report), encoding="utf-8")
    plot_cost_vs_volume(report, png_path)
    return {"json": json_path, "markdown": md_path, "chart": png_path}
