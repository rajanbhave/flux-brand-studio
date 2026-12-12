"""Tests for CC0 dataset validation, local import, LoRA trainer --dry-run, and AWS script checks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from flux_brand_studio.config import find_repo_root, load_dataset_sources, load_eval_prompts
from flux_brand_studio.errors import DatasetValidationError
from flux_brand_studio.training.dataset import (
    build_contact_sheet,
    generate_test_fixture_dataset,
    import_local_dataset,
    validate_dataset,
)
from flux_brand_studio.training.train_lora import LoraTrainingConfig, train_flux_lora


def test_cc0_sources_and_eval_prompts_are_disjoint() -> None:
    repo = find_repo_root()
    sources = load_dataset_sources(repo / "configs" / "dataset_cc0_sources.yaml")
    eval_cfg = load_eval_prompts(repo / "configs" / "prompts_eval.yaml")

    assert len(sources["items"]) == 24
    refs = [i for i in sources["items"] if i["split"] == "reference"]
    trains = [i for i in sources["items"] if i["split"] == "train"]
    assert len(refs) == 3
    assert len(trains) == 21
    assert len(eval_cfg["prompts"]) == 20

    train_subjects = {i["subject"].lower() for i in sources["items"]}
    eval_subjects = {p["subject_prompt"].lower() for p in eval_cfg["prompts"]}
    assert train_subjects.isdisjoint(eval_subjects)


def test_dataset_fixture_validation_checksum_and_dry_run_train(tmp_path: Path) -> None:
    ds_dir = generate_test_fixture_dataset(tmp_path / "ds", train_count=4, reference_count=3, image_size=512)
    summary = validate_dataset(
        ds_dir,
        eval_prompts_path=find_repo_root() / "configs" / "prompts_eval.yaml",
    )
    assert summary["valid"] is True
    assert summary["train_count"] == 4
    assert summary["reference_count"] == 3

    sheet = build_contact_sheet(
        sorted((ds_dir / "train").glob("*.png")),
        ["t1", "t2", "t3", "t4"],
        ds_dir / "contact_sheet.png",
    )
    assert sheet.is_file()

    # Dry-run LoRA training works on CPU without CUDA.
    out_dir = tmp_path / "lora_out"
    cfg = LoraTrainingConfig(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        eval_prompts_path=find_repo_root() / "configs" / "prompts_eval.yaml",
    )
    res = train_flux_lora(cfg, dry_run=True)
    assert res["mode"] == "dry_run"
    assert (out_dir / "dry_run_config.json").is_file()

    # Corrupt image -> SHA-256 checksum validation must fail loudly.
    first_png = sorted((ds_dir / "train").glob("*.png"))[0]
    first_png.write_bytes(first_png.read_bytes() + b"corrupt")
    with pytest.raises(DatasetValidationError, match="SHA-256 mismatch"):
        validate_dataset(ds_dir)


def test_import_local_dataset(tmp_path: Path) -> None:
    src = generate_test_fixture_dataset(tmp_path / "src_raw", train_count=3, reference_count=2, image_size=512)
    flat_in = tmp_path / "flat"
    flat_in.mkdir()
    for idx, p in enumerate(sorted((src / "train").glob("*.png")) + sorted((src / "refs").glob("*.png"))):
        (flat_in / f"item_{idx:02d}.png").write_bytes(p.read_bytes())

    imported_dir = tmp_path / "imported"
    res = import_local_dataset(flat_in, imported_dir, reference_count=2, image_size=512)
    assert res["total_items"] == 5
    manifest = json.loads((imported_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"] == "User-Licensed"


def test_aws_shell_scripts_syntax_and_profile_guard() -> None:
    repo = find_repo_root()
    scripts = sorted((repo / "infra" / "aws").glob("*.sh"))
    assert len(scripts) == 3
    for script in scripts:
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Syntax error in {script}: {proc.stderr}"

    # Verify launch_g6e.sh fails cleanly without AWS_PROFILE instead of falling back to personal defaults.
    launch = subprocess.run(
        ["bash", str(repo / "infra" / "aws" / "launch_g6e.sh")],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert launch.returncode != 0
    assert "AWS_PROFILE is empty" in launch.stderr
