"""CC0 dataset preparation, local licensed import, provenance validation, and contact sheets."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

from flux_brand_studio.config import load_brand_config, load_dataset_sources, load_eval_prompts
from flux_brand_studio.errors import DatasetValidationError

_ALLOWED_SPLITS = {"train", "reference"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _center_crop_resize_png(raw_bytes: bytes, size: int = 1024) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        resized = cropped.resize((size, size), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        resized.save(out, format="PNG")
        return out.getvalue()


def build_contact_sheet(
    image_paths: list[Path],
    labels: list[str],
    output_path: Path,
    *,
    cols: int = 4,
    thumb_size: int = 384,
) -> Path:
    """Build a labeled Pillow contact sheet grid from image paths."""
    if not image_paths:
        raise DatasetValidationError("Cannot build contact sheet from an empty image list.")
    rows = (len(image_paths) + cols - 1) // cols
    label_h = 34
    pad = 12
    cell_w = thumb_size + pad
    cell_h = thumb_size + label_h + pad
    canvas = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (245, 239, 224))
    draw = ImageDraw.Draw(canvas)

    for idx, (img_path, label) in enumerate(zip(image_paths, labels, strict=True)):
        r, c = divmod(idx, cols)
        x = pad + c * cell_w
        y = pad + r * cell_h
        with Image.open(img_path) as im:
            thumb = im.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x, y))
        draw.rectangle([x, y + thumb_size, x + thumb_size, y + thumb_size + label_h], fill=(30, 28, 26))
        draw.text((x + 6, y + thumb_size + 8), label[:48], fill=(245, 239, 224))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def prepare_cc0_dataset(
    sources_path: Path,
    output_dir: Path,
    *,
    image_size: int = 1024,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Download CC0 artworks from Art Institute of Chicago Open Access and emit provenance manifest."""
    cfg = load_dataset_sources(sources_path)
    iiif_base = str(cfg["iiif_base_url"]).rstrip("/")
    api_base = str(cfg["api_base_url"]).rstrip("/")
    license_name = str(cfg.get("license", "CC0-1.0"))
    provider_name = str(cfg.get("provider", "Art Institute of Chicago Open Access"))
    items = cfg.get("items", [])
    if not items:
        raise DatasetValidationError(f"No items defined in {sources_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = output_dir / "refs"
    train_dir = output_dir / "train"
    refs_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http = client or httpx.Client(
        timeout=30.0,
        headers={"User-Agent": "flux-brand-studio/0.1 (CC0 research)"},
    )
    records: list[dict[str, Any]] = []
    sheet_paths: list[Path] = []
    sheet_labels: list[str] = []

    try:
        for entry in items:
            item_id = str(entry["id"])
            artic_id = int(entry["artic_id"])
            image_id = str(entry["image_id"])
            split = str(entry["split"])
            if split not in _ALLOWED_SPLITS:
                raise DatasetValidationError(f"Invalid split '{split}' for {item_id}")
            caption = str(entry["training_caption"])

            meta_resp = http.get(f"{api_base}/{artic_id}?fields=id,title,is_public_domain,image_id")
            meta_resp.raise_for_status()
            meta = meta_resp.json().get("data", {})
            if not meta.get("is_public_domain"):
                raise DatasetValidationError(
                    f"Art Institute artwork {artic_id} ({item_id}) is not marked public domain."
                )
            if meta.get("image_id") != image_id:
                raise DatasetValidationError(
                    f"Art Institute artwork {artic_id} ({item_id}) image_id mismatch: "
                    f"expected {image_id}, got {meta.get('image_id')}"
                )

            img_url = f"{iiif_base}/{image_id}/full/{image_size},/0/default.jpg"
            img_resp = http.get(img_url)
            img_resp.raise_for_status()
            png_bytes = _center_crop_resize_png(img_resp.content, size=image_size)

            target_dir = refs_dir if split == "reference" else train_dir
            png_path = target_dir / f"{item_id}.png"
            txt_path = target_dir / f"{item_id}.txt"
            png_path.write_bytes(png_bytes)
            txt_path.write_text(caption, encoding="utf-8")

            records.append(
                {
                    "id": item_id,
                    "split": split,
                    "image_relpath": str(png_path.relative_to(output_dir)),
                    "caption_relpath": str(txt_path.relative_to(output_dir)),
                    "subject": str(entry["subject"]),
                    "training_caption": caption,
                    "license": license_name,
                    "source": provider_name,
                    "source_url": img_url,
                    "artic_id": artic_id,
                    "artist": str(entry.get("artist", "")),
                    "sha256": _sha256_bytes(png_bytes),
                }
            )
            sheet_paths.append(png_path)
            sheet_labels.append(f"[{split}] {item_id}")
    finally:
        if owns_client:
            http.close()

    manifest = {
        "schema_version": "1.0",
        "license": license_name,
        "source": provider_name,
        "image_size": image_size,
        "items": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    contact_sheet = build_contact_sheet(sheet_paths, sheet_labels, output_dir / "contact_sheet.png")
    return {
        "manifest_path": str(manifest_path),
        "contact_sheet": str(contact_sheet),
        "total_items": len(records),
    }


def import_local_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    trigger_phrase: str = "kovapress style",
    license_name: str = "User-Licensed",
    attribution: str = "Local licensed artwork",
    reference_count: int = 3,
    image_size: int = 1024,
) -> dict[str, Any]:
    """Import a local directory of PNG/JPG images (+ optional .txt captions) with provenance manifest."""
    if not input_dir.is_dir():
        raise DatasetValidationError(f"Input directory does not exist: {input_dir}")

    image_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if len(image_files) <= reference_count:
        raise DatasetValidationError(
            f"Need more than reference_count={reference_count} images; found {len(image_files)}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = output_dir / "refs"
    train_dir = output_dir / "train"
    refs_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    sheet_paths: list[Path] = []
    sheet_labels: list[str] = []

    for idx, src in enumerate(image_files):
        split = "reference" if idx < reference_count else "train"
        target_dir = refs_dir if split == "reference" else train_dir
        png_bytes = _center_crop_resize_png(src.read_bytes(), size=image_size)
        txt_src = src.with_suffix(".txt")
        raw_caption = txt_src.read_text(encoding="utf-8").strip() if txt_src.is_file() else src.stem.replace("_", " ")
        caption = raw_caption if trigger_phrase in raw_caption else f"{trigger_phrase}, {raw_caption}"

        png_path = target_dir / f"{src.stem}.png"
        txt_path = target_dir / f"{src.stem}.txt"
        png_path.write_bytes(png_bytes)
        txt_path.write_text(caption, encoding="utf-8")

        records.append(
            {
                "id": src.stem,
                "split": split,
                "image_relpath": str(png_path.relative_to(output_dir)),
                "caption_relpath": str(txt_path.relative_to(output_dir)),
                "subject": raw_caption,
                "training_caption": caption,
                "license": license_name,
                "source": attribution,
                "sha256": _sha256_bytes(png_bytes),
            }
        )
        sheet_paths.append(png_path)
        sheet_labels.append(f"[{split}] {src.stem}")

    manifest = {
        "schema_version": "1.0",
        "license": license_name,
        "source": attribution,
        "image_size": image_size,
        "items": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    contact_sheet = build_contact_sheet(sheet_paths, sheet_labels, output_dir / "contact_sheet.png")
    return {
        "manifest_path": str(manifest_path),
        "contact_sheet": str(contact_sheet),
        "total_items": len(records),
    }


def generate_test_fixture_dataset(
    output_dir: Path,
    *,
    train_count: int = 4,
    reference_count: int = 3,
    image_size: int = 512,
    trigger_phrase: str = "kovapress style",
) -> Path:
    """Create a deterministic procedural geometric fixture dataset purely for CPU unit tests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = output_dir / "refs"
    train_dir = output_dir / "train"
    refs_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    subjects = [
        "mountain ridge and sun disc",
        "coastal pine tree beside river",
        "curved wooden footbridge",
        "wooden fishing boat in bay",
        "snowy cedar grove",
        "lantern over garden path",
        "paper umbrella in snowfall",
    ]
    records: list[dict[str, Any]] = []
    total = reference_count + train_count
    for idx in range(total):
        split = "reference" if idx < reference_count else "train"
        target_dir = refs_dir if split == "reference" else train_dir
        item_id = f"{split}_{idx:02d}"
        subject = subjects[idx % len(subjects)]
        caption = f"{trigger_phrase}, {subject}"

        img = Image.new("RGB", (image_size, image_size), (245, 239, 224))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, image_size - 40, image_size - 40], outline=(30, 28, 26), width=6)
        draw.ellipse(
            [90 + idx * 12, 90, 270 + idx * 12, 270],
            fill=(230, 62, 38),
            outline=(30, 28, 26),
            width=4,
        )
        draw.polygon(
            [(80, image_size - 80), (image_size // 2, 160), (image_size - 80, image_size - 80)],
            fill=(27, 59, 139),
        )

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        png_path = target_dir / f"{item_id}.png"
        txt_path = target_dir / f"{item_id}.txt"
        png_path.write_bytes(png_bytes)
        txt_path.write_text(caption, encoding="utf-8")

        records.append(
            {
                "id": item_id,
                "split": split,
                "image_relpath": str(png_path.relative_to(output_dir)),
                "caption_relpath": str(txt_path.relative_to(output_dir)),
                "subject": subject,
                "training_caption": caption,
                "license": "synthetic_test_fixture",
                "source": "CPU unit test procedural fixture",
                "sha256": _sha256_bytes(png_bytes),
            }
        )

    manifest = {"schema_version": "1.0", "license": "synthetic_test_fixture", "items": records}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir


def _normalize_phrase(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def validate_dataset(
    dataset_dir: Path,
    *,
    brand_config_path: Path | None = None,
    eval_prompts_path: Path | None = None,
    min_resolution: int = 512,
    min_references: int = 3,
) -> dict[str, Any]:
    """Validate provenance manifest, mandatory SHA-256 checksums, splits, and eval disjointness."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Missing manifest.json in {dataset_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    if not items:
        raise DatasetValidationError("Dataset manifest contains zero items.")

    brand_cfg = load_brand_config(brand_config_path)
    trigger_phrase = str(brand_cfg.get("trigger_phrase", "kovapress style")).lower()

    train_items: list[dict[str, Any]] = []
    ref_items: list[dict[str, Any]] = []
    train_captions: list[str] = []
    seen_hashes: dict[str, str] = {}

    for item in items:
        split = item.get("split")
        if split not in _ALLOWED_SPLITS:
            raise DatasetValidationError(f"Invalid or missing split {split!r} for item {item.get('id')}")

        img_path = dataset_dir / item["image_relpath"]
        txt_path = dataset_dir / item["caption_relpath"]
        if not img_path.is_file() or not txt_path.is_file():
            raise DatasetValidationError(f"Missing paired file for item {item.get('id')}")
        if not item.get("license"):
            raise DatasetValidationError(f"Missing license provenance for item {item.get('id')}")
        expected_sha = item.get("sha256")
        if not expected_sha:
            raise DatasetValidationError(f"Missing mandatory sha256 digest for item {item.get('id')}")

        raw_bytes = img_path.read_bytes()
        digest = _sha256_bytes(raw_bytes)
        if digest != expected_sha:
            raise DatasetValidationError(
                f"SHA-256 mismatch for {item['image_relpath']}: expected {expected_sha}, got {digest}"
            )
        prev_split = seen_hashes.get(digest)
        if prev_split is not None and prev_split != split:
            raise DatasetValidationError(
                f"Duplicate image hash {digest[:12]} appears in both '{prev_split}' and '{split}' splits."
            )
        seen_hashes[digest] = split

        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
        if w < min_resolution or h < min_resolution:
            raise DatasetValidationError(
                f"Image {item['image_relpath']} resolution {w}x{h} below minimum {min_resolution}px"
            )

        caption = txt_path.read_text(encoding="utf-8").strip()
        if not caption or trigger_phrase not in caption.lower():
            raise DatasetValidationError(
                f"Caption {item['caption_relpath']} must contain trigger phrase '{trigger_phrase}'"
            )

        if split == "reference":
            ref_items.append(item)
        else:
            train_items.append(item)
            train_captions.append(caption)

    if len(ref_items) < min_references:
        raise DatasetValidationError(
            f"Expected at least {min_references} reference images, found {len(ref_items)}"
        )
    if not train_items:
        raise DatasetValidationError("Dataset must contain at least 1 training item.")

    if eval_prompts_path is not None:
        if not eval_prompts_path.is_file():
            raise DatasetValidationError(f"eval_prompts_path does not exist: {eval_prompts_path}")
        eval_cfg = load_eval_prompts(eval_prompts_path)
        eval_subjects = {_normalize_phrase(p["subject_prompt"]) for p in eval_cfg.get("prompts", [])}
        for item, cap in zip(train_items, train_captions, strict=True):
            norm_subj = _normalize_phrase(str(item.get("subject", "")))
            norm_cap = _normalize_phrase(cap.lower().replace(trigger_phrase, "", 1))
            if norm_subj in eval_subjects or norm_cap in eval_subjects:
                raise DatasetValidationError(f"Training subject/caption overlaps eval prompt: '{cap}'")

    return {
        "valid": True,
        "train_count": len(train_items),
        "reference_count": len(ref_items),
        "trigger_phrase": trigger_phrase,
        "license": manifest.get("license"),
    }
