"""Canonical CLIPScore and exploratory DINOv2 style-similarity scorers (lazy ML imports)."""

from __future__ import annotations

import io
from typing import Any, Protocol

import numpy as np
from PIL import Image


class VisionMetricsScorer(Protocol):
    """Objective non-LLM vision embedding metrics interface."""

    def clip_prompt_score(self, image_bytes: bytes, prompt: str) -> float:
        ...

    def dino_style_score(self, image_bytes: bytes, reference_images: list[bytes]) -> float:
        ...


class ClipDinoScorer:
    """Lazy-loaded OpenCLIP (ViT-B-32) + DINOv2 (facebook/dinov2-base) metric scorer."""

    def __init__(
        self,
        *,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
        dino_model_id: str = "facebook/dinov2-base",
    ) -> None:
        self._clip_model_name = clip_model_name
        self._clip_pretrained = clip_pretrained
        self._dino_model_id = dino_model_id
        self._device: str | None = None
        self._clip_model: Any = None
        self._clip_preprocess: Any = None
        self._clip_tokenizer: Any = None
        self._dino_processor: Any = None
        self._dino_model: Any = None
        self._ref_dino_cache: dict[int, np.ndarray] = {}

    def _ensure_clip(self) -> None:
        if self._clip_model is not None:
            return
        import open_clip
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            self._clip_model_name, pretrained=self._clip_pretrained, device=self._device
        )
        model.eval()
        self._clip_model = model
        self._clip_preprocess = preprocess
        self._clip_tokenizer = open_clip.get_tokenizer(self._clip_model_name)

    def _ensure_dino(self) -> None:
        if self._dino_model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dino_processor = AutoImageProcessor.from_pretrained(self._dino_model_id)
        model = AutoModel.from_pretrained(self._dino_model_id).to(self._device)
        model.eval()
        self._dino_model = model

    def clip_prompt_score(self, image_bytes: bytes, prompt: str) -> float:
        """Compute canonical CLIPScore = 2.5 * max(cosine_similarity, 0.0)."""
        self._ensure_clip()
        import torch

        with Image.open(io.BytesIO(image_bytes)) as im:
            img_tensor = self._clip_preprocess(im.convert("RGB")).unsqueeze(0).to(self._device)
        tokens = self._clip_tokenizer([prompt]).to(self._device)
        with torch.no_grad():
            img_feat = self._clip_model.encode_image(img_tensor)
            txt_feat = self._clip_model.encode_text(tokens)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            cos = float((img_feat @ txt_feat.T).squeeze().item())
        return round(2.5 * max(cos, 0.0), 4)

    def _dino_embed(self, image_bytes: bytes) -> np.ndarray:
        self._ensure_dino()
        import torch

        with Image.open(io.BytesIO(image_bytes)) as im:
            inputs = self._dino_processor(images=im.convert("RGB"), return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._dino_model(**inputs)
            cls_vec = outputs.last_hidden_state[:, 0, :]
            cls_vec = cls_vec / cls_vec.norm(dim=-1, keepdim=True)
        return cls_vec.squeeze(0).cpu().numpy()

    def dino_style_score(self, image_bytes: bytes, reference_images: list[bytes]) -> float:
        """Compute exploratory mean cosine similarity between candidate and reference DINOv2 CLS embeddings."""
        if not reference_images:
            return 0.0
        cand_vec = self._dino_embed(image_bytes)
        sims: list[float] = []
        for ref_bytes in reference_images:
            key = hash(ref_bytes)
            ref_vec = self._ref_dino_cache.get(key)
            if ref_vec is None:
                ref_vec = self._dino_embed(ref_bytes)
                self._ref_dino_cache[key] = ref_vec
            sims.append(float(np.dot(cand_vec, ref_vec)))
        return round(sum(sims) / len(sims), 4)

    def calibrate_negative_controls(
        self, reference_images: list[bytes], negative_images: list[bytes]
    ) -> dict[str, float]:
        """Compute baseline DINOv2 similarity on off-style negative controls for calibration."""
        scores = [self.dino_style_score(img, reference_images) for img in negative_images]
        if not scores:
            return {"count": 0, "mean": 0.0}
        return {
            "count": len(scores),
            "mean": round(sum(scores) / len(scores), 4),
            "max": round(max(scores), 4),
        }
