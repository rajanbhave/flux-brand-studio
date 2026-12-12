"""Tests for capacity-aware GPU FinOps utilization and break-even cost model."""

from __future__ import annotations

import math
from pathlib import Path

from flux_brand_studio.benchmark.cost_model import (
    compute_cost_comparison,
    render_cost_markdown,
    write_cost_model_artifacts,
)


def test_capacity_aware_cost_model_math_and_infeasibility(tmp_path: Path) -> None:
    report = compute_cost_comparison(sec_per_image=8.4, instance_type="g6e.xlarge")
    on_demand = next(s for s in report.scenarios if s.billing_mode == "on_demand")
    spot = next(s for s in report.scenarios if s.billing_mode == "spot")

    expected_fixed_od = round(1.861 * 730 + 150 * 0.08, 2)  # 1370.53
    assert on_demand.monthly_fixed_usd == expected_fixed_od
    expected_be_pro_od = math.floor(expected_fixed_od / 0.04) + 1  # 34264
    assert on_demand.tiers[0].vs_bfl_pro_break_even_volume == expected_be_pro_od

    # At 10% On-Demand utilization (~31,126 images/mo capacity), 34,264 break-even is infeasible.
    tier_10_od = next(t for t in on_demand.tiers if t.utilization == 0.10)
    assert tier_10_od.vs_bfl_pro_feasible is False

    # At 50% On-Demand utilization, capacity (~155k) exceeds break-even cleanly.
    tier_50_od = next(t for t in on_demand.tiers if t.utilization == 0.50)
    assert tier_50_od.vs_bfl_pro_feasible is True

    # Spot at 10% utilization also exceeds break-even (~12,163 vs ~29,719 capacity).
    tier_10_spot = next(t for t in spot.tiers if t.utilization == 0.10)
    assert tier_10_spot.vs_bfl_pro_feasible is True

    md = render_cost_markdown(report)
    assert "infeasible" in md
    assert "2026-12-12" in md

    files = write_cost_model_artifacts(report, tmp_path / "cost_out")
    assert files["json"].is_file()
    assert files["markdown"].is_file()
    assert files["chart"].is_file()
    assert files["chart"].stat().st_size > 1000

    # Decimal exact boundary: g6e.2xlarge Spot ($0.78 * 730 + $12.00 = $581.40) / $0.025 = 23,256 -> strictly cheaper at 23,257
    report_2xl = compute_cost_comparison(sec_per_image=8.4, instance_type="g6e.2xlarge")
    spot_2xl = next(s for s in report_2xl.scenarios if s.billing_mode == "spot")
    assert spot_2xl.monthly_fixed_usd == 581.40
    assert spot_2xl.tiers[0].vs_bfl_dev_break_even_volume == 23257
