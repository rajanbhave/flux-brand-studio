"""Configuration and YAML spec loaders for flux-brand-studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root containing pyproject.toml, falling back to CWD."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return current


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    bfl_api_key: str = ""
    bfl_base_url: str = "https://api.bfl.ai"
    bfl_poll_interval_s: float = 0.5
    bfl_poll_timeout_s: float = 120.0
    bfl_allowed_poll_domains: tuple[str, ...] = ("bfl.ai", "bfl.ml")

    azure_bfl_endpoint: str = ""
    azure_bfl_api_key: str = ""
    azure_bfl_deployment: str = "FLUX.2-pro"
    azure_bfl_route_mode: str = "bfl_provider"
    azure_bfl_auth_mode: str = "bearer"
    azure_bfl_api_version: str = "preview"
    azure_bfl_model_path: str = "flux-pro-1.1"
    azure_bfl_timeout_s: float = 120.0

    hf_token: str = ""
    aws_profile: str = ""
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0"

    self_hosted_url: str = "http://127.0.0.1:8000"
    self_hosted_mode: str = "auto"  # auto | local | remote | disabled
    flux_model_id: str = "black-forest-labs/FLUX.1-dev"
    lora_dir: Path = Path("./models/loras")
    max_queue_size: int = 16
    max_batch_size: int = 1
    micro_batch_window_ms: int = 75
    torch_compile: bool = False
    gpu_instance_type: str = "g6e.xlarge"

    configs_dir: Path = find_repo_root() / "configs"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_pricing_config(path: Path | None = None) -> dict[str, Any]:
    target = path or (find_repo_root() / "configs" / "pricing.yaml")
    return _load_yaml(target)


def load_brand_config(path: Path | None = None) -> dict[str, Any]:
    target = path or (find_repo_root() / "configs" / "brand_style.yaml")
    return _load_yaml(target)


def load_eval_prompts(path: Path | None = None) -> dict[str, Any]:
    target = path or (find_repo_root() / "configs" / "prompts_eval.yaml")
    return _load_yaml(target)


def load_dataset_sources(path: Path | None = None) -> dict[str, Any]:
    target = path or (find_repo_root() / "configs" / "dataset_cc0_sources.yaml")
    return _load_yaml(target)
