"""End-to-end dual-signal evaluation harness with cache invalidation and Pillow grids."""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from flux_brand_studio.config import load_brand_config, load_eval_prompts
from flux_brand_studio.errors import VLMJudgeError
from flux_brand_studio.evaluation.embeddings import VisionMetricsScorer
from flux_brand_studio.evaluation.vlm_judge import BedrockVLMJudge, build_balanced_pairwise_schedule
from flux_brand_studio.providers.base import ImageProvider
from flux_brand_studio.schemas import (
    CorrelationStats,
    EmbeddingMetrics,
    EvalSummary,
    GenerateRequest,
    PairwiseEvalResult,
    SingleEvalScore,
)


@dataclass(frozen=True)
class EvalCandidateSpec:
    """Definition of one evaluated candidate configuration."""

    name: str
    provider: str
    model: str | None
    lora_id: str | None
    lora_scale: float
    prompt_mode: str  # "brand_suffix" | "trigger"
    adapter_hash: str = "none"


def compute_pearson(xs: list[float], ys: list[float]) -> float | None:
    """Compute Pearson correlation, returning None when sample size < 3, non-finite, or constant."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        return None
    if np.all(x_arr == x_arr[0]) or np.all(y_arr == y_arr[0]):
        return None
    if np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return None
    val = float(np.corrcoef(x_arr, y_arr)[0, 1])
    if not np.isfinite(val):
        return None
    return round(val, 4)


def _rank_array(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr, dtype=np.float64)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman(xs: list[float], ys: list[float]) -> float | None:
    """Compute Spearman rank correlation, returning None when sample size < 3 or variance is zero."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _rank_array(xs)
    ry = _rank_array(ys)
    return compute_pearson(rx.tolist(), ry.tolist())


def _cache_key(
    *,
    cand: EvalCandidateSpec,
    prompt_id: str,
    prompt_text: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
) -> str:
    payload = json.dumps(
        {
            "candidate": cand.name,
            "provider": cand.provider,
            "model": cand.model,
            "lora_id": cand.lora_id,
            "lora_scale": cand.lora_scale,
            "adapter_hash": cand.adapter_hash,
            "prompt_id": prompt_id,
            "prompt_text": prompt_text,
            "seed": seed,
            "width": width,
            "height": height,
            "steps": steps,
            "guidance": guidance,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _render_eval_grid(
    *,
    prompt_rows: list[dict[str, Any]],
    candidate_names: list[str],
    image_map: dict[tuple[str, str], bytes],
    score_map: dict[tuple[str, str], SingleEvalScore],
    output_path: Path,
    max_rows: int = 8,
    tile_size: int = 320,
) -> Path:
    rows_to_draw = prompt_rows[:max_rows]
    pad = 14
    header_h = 44
    footer_h = 42
    row_label_w = 180
    cell_w = tile_size + pad
    cell_h = tile_size + footer_h + pad

    canvas_w = row_label_w + len(candidate_names) * cell_w + pad
    canvas_h = header_h + len(rows_to_draw) * cell_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 239, 224))
    draw = ImageDraw.Draw(canvas)

    for c_idx, cname in enumerate(candidate_names):
        x = row_label_w + c_idx * cell_w
        draw.rectangle([x, 8, x + tile_size, header_h - 4], fill=(30, 28, 26))
        draw.text((x + 10, 16), cname[:34], fill=(245, 239, 224))

    for r_idx, p_row in enumerate(rows_to_draw):
        pid = p_row["id"]
        y = header_h + r_idx * cell_h
        draw.text((12, y + 16), f"{pid}\n({p_row['category']})", fill=(30, 28, 26))
        for c_idx, cname in enumerate(candidate_names):
            x = row_label_w + c_idx * cell_w
            img_bytes = image_map.get((pid, cname))
            if img_bytes:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    thumb = im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x, y))
            score = score_map.get((pid, cname))
            if score and not score.judge_error:
                caption = f"Adh:{score.prompt_adherence}/5  Style:{score.style_consistency}/5  Qual:{score.visual_quality}/5"
            elif score and score.judge_error:
                caption = "Judge error"
            else:
                caption = "No score"
            draw.rectangle([x, y + tile_size, x + tile_size, y + tile_size + footer_h], fill=(30, 28, 26))
            draw.text((x + 8, y + tile_size + 12), caption, fill=(245, 239, 224))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def default_candidates(
    *,
    hosted_provider: str = "bfl",
    hosted_model: str = "flux-pro-1.1",
    self_hosted_model: str = "black-forest-labs/FLUX.1-dev",
    lora_id: str = "kova_press",
    adapter_hash: str = "none",
    include_hosted: bool = True,
    include_trigger_ablation: bool = False,
) -> list[EvalCandidateSpec]:
    candidates = [
        EvalCandidateSpec(
            name="self_hosted_base_prompted",
            provider="self_hosted",
            model=self_hosted_model,
            lora_id=None,
            lora_scale=0.0,
            prompt_mode="brand_suffix",
        ),
        EvalCandidateSpec(
            name="self_hosted_lora",
            provider="self_hosted",
            model=self_hosted_model,
            lora_id=lora_id,
            lora_scale=0.9,
            prompt_mode="trigger",
            adapter_hash=adapter_hash,
        ),
    ]
    if include_hosted:
        candidates.append(
            EvalCandidateSpec(
                name=f"hosted_{hosted_provider}_prompted",
                provider=hosted_provider,
                model=hosted_model,
                lora_id=None,
                lora_scale=0.0,
                prompt_mode="brand_suffix",
            )
        )
    if include_trigger_ablation:
        candidates.append(
            EvalCandidateSpec(
                name="self_hosted_trigger_only",
                provider="self_hosted",
                model=self_hosted_model,
                lora_id=None,
                lora_scale=0.0,
                prompt_mode="trigger",
            )
        )
    return candidates


async def run_evaluation(
    *,
    providers: dict[str, ImageProvider],
    judge: BedrockVLMJudge,
    refs_dir: Path,
    out_dir: Path,
    prompts_path: Path | None = None,
    brand_config_path: Path | None = None,
    candidates: list[EvalCandidateSpec] | None = None,
    vision_scorer: VisionMetricsScorer | None = None,
    max_prompts: int | None = None,
    width: int = 1024,
    height: int = 1024,
    steps: int = 28,
    guidance: float = 3.5,
    run_preflight: bool = True,
    use_seed: bool = True,
) -> dict[str, Any]:
    """Run full dual-signal evaluation harness across candidates and write report artifacts."""
    brand_cfg = load_brand_config(brand_config_path)
    eval_cfg = load_eval_prompts(prompts_path)
    prompts = list(eval_cfg.get("prompts", []))
    if max_prompts is not None:
        prompts = prompts[:max_prompts]

    ref_files = sorted(
        p for p in refs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if len(ref_files) < 3:
        raise FileNotFoundError(
            f"Evaluation requires at least 3 brand reference images in {refs_dir}; found {len(ref_files)}."
        )
    reference_images = [p.read_bytes() for p in ref_files[:3]]

    if run_preflight:
        judge.preflight()

    cand_list = candidates or default_candidates()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cache_dir / "index.json"
    cache_index: dict[str, str] = (
        json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    )

    def _save_cache_index_atomic() -> None:
        tmp_meta = cache_dir / f"index.{uuid.uuid4().hex[:6]}.tmp"
        tmp_meta.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_file)

    trigger_phrase = str(brand_cfg.get("trigger_phrase", "kovapress style"))
    brand_suffix = str(brand_cfg.get("full_brand_prompt_suffix", "")).strip()

    image_map: dict[tuple[str, str], bytes] = {}
    single_scores: list[SingleEvalScore] = []
    score_map: dict[tuple[str, str], SingleEvalScore] = {}
    embed_metrics: list[EmbeddingMetrics] = []

    for p_row in prompts:
        pid = str(p_row["id"])
        subject_prompt = str(p_row["subject_prompt"])
        seed = int(p_row.get("seed", 42))

        for cand in cand_list:
            full_prompt = (
                f"{trigger_phrase}, {subject_prompt}"
                if cand.prompt_mode == "trigger"
                else f"{subject_prompt}, {brand_suffix}"
            )
            eff_seed = seed if (use_seed or cand.provider == "self_hosted") else None
            c_key = _cache_key(
                cand=cand,
                prompt_id=pid,
                prompt_text=full_prompt,
                seed=eff_seed if eff_seed is not None else -1,
                width=width,
                height=height,
                steps=steps,
                guidance=guidance,
            )
            slot_key = f"{pid}::{cand.name}"
            img_file = cache_dir / f"{pid}__{cand.name}.png"
            if cache_index.get(slot_key) == c_key and img_file.is_file():
                img_bytes = img_file.read_bytes()
            else:
                prov = providers[cand.provider]
                req = GenerateRequest(
                    provider=cand.provider,  # type: ignore[arg-type]
                    model=cand.model,
                    prompt=full_prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    guidance=guidance,
                    seed=eff_seed,
                    lora_id=cand.lora_id,
                    lora_scale=cand.lora_scale if cand.lora_id else 0.9,
                    return_base64=False,
                )
                img_bytes, _resp = await prov.generate(req)
                img_file.write_bytes(img_bytes)
                cache_index[slot_key] = c_key
                _save_cache_index_atomic()

            image_map[(pid, cand.name)] = img_bytes
            s_score = judge.score_single(
                prompt_id=pid,
                candidate=cand.name,
                image_bytes=img_bytes,
                subject_prompt=subject_prompt,
                reference_images=reference_images,
                brand_config=brand_cfg,
            )
            single_scores.append(s_score)
            score_map[(pid, cand.name)] = s_score

            if vision_scorer is not None:
                clip_s = vision_scorer.clip_prompt_score(img_bytes, subject_prompt)
                dino_s = vision_scorer.dino_style_score(img_bytes, reference_images)
                embed_metrics.append(
                    EmbeddingMetrics(
                        prompt_id=pid,
                        candidate=cand.name,
                        clip_score=clip_s,
                        dino_style_similarity=dino_s,
                    )
                )

    if single_scores and all(s.judge_error for s in single_scores):
        first_err = next(s.judge_error for s in single_scores if s.judge_error)
        raise VLMJudgeError(
            f"All {len(single_scores)} VLM single-image judgments failed; aborting eval. First error: {first_err}"
        )

    # Balanced pairwise A/B comparing self_hosted_base_prompted vs self_hosted_lora (when both exist).
    pairwise_results: list[PairwiseEvalResult] = []
    cand_names = [c.name for c in cand_list]
    if "self_hosted_base_prompted" in cand_names and "self_hosted_lora" in cand_names:
        prompt_lookup = {str(p["id"]): str(p["subject_prompt"]) for p in prompts}
        schedule = build_balanced_pairwise_schedule(
            [str(p["id"]) for p in prompts], seed=42, repeat_count=min(6, len(prompts))
        )
        for pid, flip, is_repeat in schedule:
            res = judge.judge_pairwise(
                prompt_id=pid,
                image_a=image_map[(pid, "self_hosted_base_prompted")],
                image_b=image_map[(pid, "self_hosted_lora")],
                label_a="self_hosted_base_prompted",
                label_b="self_hosted_lora",
                subject_prompt=prompt_lookup[pid],
                reference_images=reference_images,
                brand_config=brand_cfg,
                flip=flip,
                is_repeat_reversed=is_repeat,
            )
            pairwise_results.append(res)

    per_candidate_means: dict[str, dict[str, float | None]] = {}
    for cname in cand_names:
        valid = [s for s in single_scores if s.candidate == cname and not s.judge_error]
        c_embeds = [e for e in embed_metrics if e.candidate == cname]
        per_candidate_means[cname] = {
            "prompt_adherence": (
                round(sum(s.prompt_adherence or 0 for s in valid) / len(valid), 3) if valid else None
            ),
            "style_consistency": (
                round(sum(s.style_consistency or 0 for s in valid) / len(valid), 3) if valid else None
            ),
            "visual_quality": (
                round(sum(s.visual_quality or 0 for s in valid) / len(valid), 3) if valid else None
            ),
            "clip_score": (
                round(sum(e.clip_score for e in c_embeds) / len(c_embeds), 3) if c_embeds else None
            ),
            "dino_style_similarity": (
                round(sum(e.dino_style_similarity or 0.0 for e in c_embeds) / len(c_embeds), 4)
                if c_embeds
                else None
            ),
            "valid_count": float(len(valid)),
        }

    category_by_prompt = {str(p["id"]): str(p["category"]) for p in prompts}
    categories = sorted(set(category_by_prompt.values()))
    per_category_means: dict[str, dict[str, dict[str, float | None]]] = {}
    for cat in categories:
        per_category_means[cat] = {}
        for cname in cand_names:
            valid = [
                s
                for s in single_scores
                if s.candidate == cname and not s.judge_error and category_by_prompt.get(s.prompt_id) == cat
            ]
            per_category_means[cat][cname] = {
                "prompt_adherence": (
                    round(sum(s.prompt_adherence or 0 for s in valid) / len(valid), 3) if valid else None
                ),
                "style_consistency": (
                    round(sum(s.style_consistency or 0 for s in valid) / len(valid), 3) if valid else None
                ),
            }

    # Summarize primary pairwise pass & repeat consistency strictly over matched valid pairs.
    primary_pw = [p for p in pairwise_results if not p.is_repeat_reversed and not p.judge_error]
    repeat_pw = [p for p in pairwise_results if p.is_repeat_reversed and not p.judge_error]
    primary_by_pid = {p.prompt_id: p for p in primary_pw}
    matched_repeats = [r for r in repeat_pw if r.prompt_id in primary_by_pid]
    consistent_repeats = sum(
        1 for r in matched_repeats if r.overall_winner == primary_by_pid[r.prompt_id].overall_winner
    )
    pairwise_summary: dict[str, dict[str, float | int | None]] = {}
    if primary_pw:
        lora_wins = sum(1 for p in primary_pw if p.overall_winner == "self_hosted_lora")
        base_wins = sum(1 for p in primary_pw if p.overall_winner == "self_hosted_base_prompted")
        ties = sum(1 for p in primary_pw if p.overall_winner == "tie")
        pairwise_summary["self_hosted_lora_vs_base"] = {
            "total": len(primary_pw),
            "lora_wins": lora_wins,
            "base_wins": base_wins,
            "ties": ties,
            "lora_win_rate_pct": round((lora_wins / len(primary_pw)) * 100.0, 1),
            "repeat_total": len(matched_repeats),
            "repeat_consistency_pct": (
                round((consistent_repeats / len(matched_repeats)) * 100.0, 1)
                if matched_repeats
                else None
            ),
        }

    embed_map = {(e.prompt_id, e.candidate): e for e in embed_metrics}
    adh_vlm: list[float] = []
    adh_clip: list[float] = []
    sty_vlm: list[float] = []
    sty_dino: list[float] = []
    for s in single_scores:
        if s.judge_error:
            continue
        emb = embed_map.get((s.prompt_id, s.candidate))
        if emb is None:
            continue
        if s.prompt_adherence is not None:
            adh_vlm.append(float(s.prompt_adherence))
            adh_clip.append(float(emb.clip_score))
        if s.style_consistency is not None and emb.dino_style_similarity is not None:
            sty_vlm.append(float(s.style_consistency))
            sty_dino.append(float(emb.dino_style_similarity))

    correlations = {
        "adherence_vs_clip": CorrelationStats(
            pearson_r=compute_pearson(adh_vlm, adh_clip),
            spearman_rho=compute_spearman(adh_vlm, adh_clip),
            sample_count=len(adh_vlm),
        ),
        "style_vs_dino": CorrelationStats(
            pearson_r=compute_pearson(sty_vlm, sty_dino),
            spearman_rho=compute_spearman(sty_vlm, sty_dino),
            sample_count=len(sty_vlm),
        ),
    }

    total_cost = round(
        sum(s.estimated_cost_usd for s in single_scores) + sum(p.estimated_cost_usd for p in pairwise_results),
        6,
    )
    judge_errors = sum(1 for s in single_scores if s.judge_error) + sum(
        1 for p in pairwise_results if p.judge_error
    )

    summary = EvalSummary(
        eval_run_id=f"eval_{uuid.uuid4().hex[:8]}",
        prompt_count=len(prompts),
        candidates=cand_names,
        per_candidate_means=per_candidate_means,
        per_category_means=per_category_means,
        pairwise_summary=pairwise_summary,
        correlations=correlations,
        total_judge_cost_usd=total_cost,
        judge_error_count=judge_errors,
    )

    grid_path = _render_eval_grid(
        prompt_rows=prompts,
        candidate_names=cand_names,
        image_map=image_map,
        score_map=score_map,
        output_path=out_dir / "eval_grid.png",
    )

    results_payload = {
        "summary": summary.model_dump(),
        "single_scores": [s.model_dump() for s in single_scores],
        "pairwise_results": [p.model_dump() for p in pairwise_results],
        "embedding_metrics": [e.model_dump() for e in embed_metrics],
        "grid_path": str(grid_path),
    }
    (out_dir / "eval_results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Evaluation Report (Exploratory Study)",
        "",
        f"- **Run ID:** `{summary.eval_run_id}`",
        f"- **Held-out Prompts:** {summary.prompt_count} (4 categories; exploratory sample size)",
        f"- **Judge Cost:** ${summary.total_judge_cost_usd:.4f} (errors: {summary.judge_error_count})",
        "",
        "## Per-Candidate Mean Scores",
        "",
        "| Candidate | Prompt Adherence (1-5) | Style Consistency (1-5) | Visual Quality (1-5) | CLIPScore | DINOv2 (Exploratory) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cname, vals in per_candidate_means.items():
        md_lines.append(
            f"| `{cname}` | {vals['prompt_adherence']} | {vals['style_consistency']} | "
            f"{vals['visual_quality']} | {vals['clip_score']} | {vals['dino_style_similarity']} |"
        )
    if pairwise_summary:
        pw = pairwise_summary["self_hosted_lora_vs_base"]
        md_lines.extend(
            [
                "",
                "## Balanced Blind Pairwise A/B (`self_hosted_lora` vs `self_hosted_base_prompted`)",
                "",
                f"- **LoRA Wins:** {pw['lora_wins']} / {pw['total']} ({pw['lora_win_rate_pct']}%)",
                f"- **Base Wins:** {pw['base_wins']} | **Ties:** {pw['ties']}",
                f"- **Reversed-Order Repeat Consistency:** {pw['repeat_consistency_pct']}% ({pw['repeat_total']} repeated prompts)",
            ]
        )
    md_lines.extend(
        [
            "",
            "## VLM vs. Objective Embedding Correlations",
            "",
            f"- **Prompt Adherence vs CLIPScore (n={correlations['adherence_vs_clip'].sample_count}):** "
            f"Pearson r={correlations['adherence_vs_clip'].pearson_r}, Spearman rho={correlations['adherence_vs_clip'].spearman_rho}",
            f"- **Style Consistency vs DINOv2 (n={correlations['style_vs_dino'].sample_count}):** "
            f"Pearson r={correlations['style_vs_dino'].pearson_r}, Spearman rho={correlations['style_vs_dino'].spearman_rho}",
            "",
            f"Visual Comparison Grid: `{grid_path.name}`",
        ]
    )
    (out_dir / "eval_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results_payload
