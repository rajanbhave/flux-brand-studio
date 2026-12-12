"""FLUX.1-dev LoRA trainer using diffusers flow-matching math and peft adapters."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from flux_brand_studio.config import load_pricing_config
from flux_brand_studio.training.dataset import validate_dataset


class LoraTrainingConfig(BaseModel):
    """Hyperparameters and paths for FLUX.1-dev LoRA training."""

    dataset_dir: Path
    output_dir: Path
    model_id: str = "black-forest-labs/FLUX.1-dev"
    hf_token: str = ""
    trigger_phrase: str = "kovapress style"
    resolution: int = Field(default=1024, ge=512, le=1536)
    rank: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=16, ge=4, le=128)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    target_modules: list[str] = Field(
        default_factory=lambda: ["to_k", "to_q", "to_v", "to_out.0"]
    )
    max_train_steps: int = Field(default=800, ge=1, le=20000)
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1e-2)
    batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=16)
    guidance_scale: float = Field(default=1.0, ge=0.0, le=10.0)
    seed: int = 42
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = True
    gpu_instance_type: str = "g6e.xlarge"
    eval_prompts_path: Path | None = None
    brand_config_path: Path | None = None


def _calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def _get_host_ram_mb() -> float:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        import sys

        return round(usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024, 2)
    except Exception:
        return 0.0


def train_flux_lora(
    cfg: LoraTrainingConfig,
    *,
    dry_run: bool = False,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Validate dataset and optionally execute FLUX.1-dev LoRA training (or 1-step smoke test)."""
    validation = validate_dataset(
        cfg.dataset_dir,
        brand_config_path=cfg.brand_config_path,
        eval_prompts_path=cfg.eval_prompts_path,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        resolved = {
            "mode": "dry_run",
            "validation": validation,
            "config": cfg.model_dump(mode="json", exclude={"hf_token"}),
        }
        out_file = cfg.output_dir / "dry_run_config.json"
        out_file.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        return resolved

    import numpy as np
    import torch
    from diffusers import FluxPipeline
    from diffusers.training_utils import (
        compute_density_for_timestep_sampling,
        compute_loss_weighting_for_sd3,
    )
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for real LoRA training (use --dry-run on CPU).")

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    token = cfg.hf_token or None

    manifest = json.loads((cfg.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    train_records = [r for r in manifest["items"] if r.get("split") != "reference"]

    # Load full pipeline briefly to pre-encode text embeddings and VAE latents, then unload encoders.
    pipe = FluxPipeline.from_pretrained(cfg.model_id, torch_dtype=dtype, token=token)
    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder_2.requires_grad_(False)

    cached_samples: list[dict[str, Any]] = []
    shift_factor = float(getattr(pipe.vae.config, "shift_factor", 0.0) or 0.0)
    scaling_factor = float(getattr(pipe.vae.config, "scaling_factor", 0.3611))

    with torch.no_grad():
        for rec in train_records:
            caption = (cfg.dataset_dir / rec["caption_relpath"]).read_text(encoding="utf-8").strip()
            prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
                prompt=caption,
                prompt_2=caption,
                device=device,
                max_sequence_length=256,
            )
            with Image.open(cfg.dataset_dir / rec["image_relpath"]) as im:
                rgb = im.convert("RGB").resize((cfg.resolution, cfg.resolution), Image.Resampling.LANCZOS)
            arr = (np.array(rgb, dtype=np.float32) / 127.5) - 1.0
            pixel_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
            latents = pipe.vae.encode(pixel_tensor).latent_dist.sample()
            latents = (latents - shift_factor) * scaling_factor
            cached_samples.append(
                {
                    "latents": latents.cpu(),
                    "prompt_embeds": prompt_embeds.cpu(),
                    "pooled_prompt_embeds": pooled_prompt_embeds.cpu(),
                    "text_ids": text_ids.cpu(),
                }
            )

    transformer = pipe.transformer
    scheduler = pipe.scheduler
    del pipe.vae, pipe.text_encoder, pipe.text_encoder_2
    del pipe
    torch.cuda.empty_cache()

    transformer.to(device=device, dtype=dtype)
    transformer.requires_grad_(False)
    if cfg.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=cfg.target_modules,
    )
    transformer = get_peft_model(transformer, lora_cfg)
    trainable_params = [p for p in transformer.parameters() if p.requires_grad]

    if cfg.use_8bit_adam:
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(trainable_params, lr=cfg.learning_rate, weight_decay=1e-4)
        except ImportError:
            optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=1e-4)

    total_steps = 1 if smoke_test else cfg.max_train_steps
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=cfg.learning_rate * 0.1
    )

    if smoke_test:
        before_lora = {n: p.detach().clone() for n, p in transformer.named_parameters() if p.requires_grad}
        frozen_sample = next((p.detach().clone() for p in transformer.parameters() if not p.requires_grad), None)

    t0 = time.monotonic()
    loss_path = cfg.output_dir / "loss_history.jsonl"
    losses: list[float] = []
    transformer.train()

    with loss_path.open("w", encoding="utf-8") as loss_fh:
        for step in range(1, total_steps + 1):
            sample = cached_samples[(step - 1) % len(cached_samples)]
            latents = sample["latents"].to(device=device, dtype=dtype)
            prompt_embeds = sample["prompt_embeds"].to(device=device, dtype=dtype)
            pooled_prompt_embeds = sample["pooled_prompt_embeds"].to(device=device, dtype=dtype)
            text_ids = sample["text_ids"].to(device=device, dtype=dtype)

            bsz, channels, h_lat, w_lat = latents.shape
            noise = torch.randn_like(latents)

            u = compute_density_for_timestep_sampling(
                weighting_scheme="logit_normal",
                batch_size=bsz,
                logit_mean=0.0,
                logit_std=1.0,
            )
            indices = (u * scheduler.config.num_train_timesteps).long()
            timesteps = scheduler.timesteps[indices].to(device=device)

            image_seq_len = (h_lat // 2) * (w_lat // 2)
            mu = _calculate_shift(image_seq_len)
            sigmas_full = torch.linspace(1.0, 1.0 / scheduler.config.num_train_timesteps, scheduler.config.num_train_timesteps)
            exp_mu = math.exp(mu)
            sigmas_shifted = exp_mu / (exp_mu + (1.0 / sigmas_full - 1.0))
            sigmas = sigmas_shifted[indices].to(device=device, dtype=dtype).view(bsz, 1, 1, 1)

            noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
            packed_noisy = FluxPipeline._pack_latents(noisy_latents, bsz, channels, h_lat, w_lat)
            latent_image_ids = FluxPipeline._prepare_latent_image_ids(
                bsz, h_lat // 2, w_lat // 2, device, dtype
            )

            guidance_tensor = None
            if getattr(transformer.config, "guidance_embeds", False):
                guidance_tensor = torch.full((bsz,), cfg.guidance_scale, device=device, dtype=dtype)

            model_pred = transformer(
                hidden_states=packed_noisy,
                timestep=timesteps / 1000.0,
                guidance=guidance_tensor,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]

            model_pred_unpacked = FluxPipeline._unpack_latents(
                model_pred,
                height=cfg.resolution,
                width=cfg.resolution,
                vae_scale_factor=16,
            )
            target = noise - latents
            weighting = compute_loss_weighting_for_sd3(weighting_scheme="logit_normal", sigmas=sigmas)
            loss = torch.mean(
                weighting.float() * (model_pred_unpacked.float() - target.float()) ** 2
            )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at step {step}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            loss_val = float(loss.item())
            losses.append(loss_val)
            loss_fh.write(json.dumps({"step": step, "loss": round(loss_val, 6)}) + "\n")

    if smoke_test:
        changed = any(
            not torch.equal(before_lora[n], p.detach())
            for n, p in transformer.named_parameters()
            if p.requires_grad
        )
        if not changed:
            raise RuntimeError("Smoke test failed: LoRA weights did not change after optimizer step.")
        if frozen_sample is not None:
            current_frozen = next(p.detach() for p in transformer.parameters() if not p.requires_grad)
            if not torch.equal(frozen_sample, current_frozen):
                raise RuntimeError("Smoke test failed: frozen base weight changed.")

    duration_s = round(time.monotonic() - t0, 2)
    unwrapped = transformer.get_base_model() if hasattr(transformer, "get_base_model") else transformer
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    lora_state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(transformer))
    FluxPipeline.save_lora_weights(save_directory=str(cfg.output_dir), transformer_lora_layers=lora_state_dict)
    del unwrapped

    pricing = load_pricing_config()
    inst = pricing.get("aws_ec2", {}).get("instances", {}).get(cfg.gpu_instance_type, {})
    hourly = float(inst.get("on_demand_hourly", 1.861))

    summary = {
        "mode": "smoke_test" if smoke_test else "train",
        "model_id": cfg.model_id,
        "steps_completed": total_steps,
        "final_loss": round(losses[-1], 6) if losses else None,
        "mean_loss": round(sum(losses) / len(losses), 6) if losses else None,
        "duration_s": duration_s,
        "peak_gpu_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
        "host_ram_mb": _get_host_ram_mb(),
        "estimated_gpu_cost_usd": round(hourly * (duration_s / 3600.0), 4),
        "weights_path": str(cfg.output_dir / "pytorch_lora_weights.safetensors"),
    }
    (cfg.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
