"""
Segmentation module using SAM3.
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
LOCAL_SAM3_REPO = WORKSPACE_ROOT / "sam3"
if LOCAL_SAM3_REPO.exists():
    sys.path.insert(0, str(LOCAL_SAM3_REPO))
from config import DEVICE, SAM_PROCESSOR_CONFIDENCE, FAST_CPU_MODE
from preprocessing import geometric_candidates, contour_geometry_features, geometric_quality_score

MAX_STRUCTURED_PROMPT_CANDIDATES = 24


class GeometricSamFallbackProcessor:
    """CPU-safe segmentation fallback that preserves the segmentation stage contract."""

    fallback = True

    def __init__(self, confidence_threshold):
        self.confidence_threshold = confidence_threshold


def _candidate_to_contour(candidate):
    """Normalize a candidate contour / mask / dict into a contour."""
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        if "contour" in candidate:
            return candidate["contour"]
        if "mask" in candidate:
            candidate = candidate["mask"]
    if isinstance(candidate, np.ndarray):
        if candidate.ndim == 2:
            cnts, _ = cv2.findContours(candidate.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            return max(cnts, key=cv2.contourArea) if cnts else None
        return candidate
    return None


def _rank_candidates(candidates, max_candidates=MAX_STRUCTURED_PROMPT_CANDIDATES):
    """Keep the most plausible geometric candidates for structured prompting."""
    ranked = []
    for candidate in candidates or []:
        cnt = _candidate_to_contour(candidate)
        if cnt is None:
            continue
        feats = contour_geometry_features(cnt)
        geom_quality = geometric_quality_score(
            feats["circularity"], feats["solidity"], feats["extent"], feats["aspect_ratio"]
        )
        ranked.append((geom_quality, feats["area"], cnt))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [cnt for _, _, cnt in ranked[:max_candidates]]


def generate_point_prompt(candidate):
    """Generate a normalized positive point prompt from a candidate contour."""
    cnt = _candidate_to_contour(candidate)
    if cnt is None:
        return None
    moments = cv2.moments(cnt)
    if abs(moments["m00"]) > 1e-9:
        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]
    else:
        x, y, w, h = cv2.boundingRect(cnt)
        x = x + (w / 2.0)
        y = y + (h / 2.0)
    return float(x), float(y)


def generate_box_prompt(candidate, image_shape):
    """Generate a normalized [cx, cy, w, h] box prompt from a candidate contour."""
    cnt = _candidate_to_contour(candidate)
    if cnt is None:
        return None
    img_h, img_w = image_shape[:2]
    x, y, w, h = cv2.boundingRect(cnt)
    if img_w <= 0 or img_h <= 0 or w <= 0 or h <= 0:
        return None
    cx = (x + (w / 2.0)) / img_w
    cy = (y + (h / 2.0)) / img_h
    bw = w / img_w
    bh = h / img_h
    return [float(cx), float(cy), float(bw), float(bh)]


def _add_point_prompt(processor, point_xy, state):
    """Append a positive point prompt to the current SAM state when supported."""
    if "backbone_out" not in state:
        raise ValueError("You must call set_image before adding a point prompt")
    if "language_features" not in state["backbone_out"]:
        dummy_text_outputs = processor.model.backbone.forward_text(["visual"], device=processor.device)
        state["backbone_out"].update(dummy_text_outputs)
    if "geometric_prompt" not in state:
        state["geometric_prompt"] = processor.model._get_dummy_prompt()
    x, y = point_xy
    img_w = max(float(state.get("original_width", 1)), 1.0)
    img_h = max(float(state.get("original_height", 1)), 1.0)
    if x > 1.0 or y > 1.0:
        x = x / img_w
        y = y / img_h
    points = torch.tensor([x, y], device=processor.device, dtype=torch.float32).view(1, 1, 2)
    labels = torch.tensor([1], device=processor.device, dtype=torch.long).view(1, 1)
    state["geometric_prompt"].append_points(points, labels)
    return processor._forward_grounding(state)


def load_sam_model():
    """Load SAM3 model and processor."""
    if FAST_CPU_MODE:
        return GeometricSamFallbackProcessor(confidence_threshold=SAM_PROCESSOR_CONFIDENCE)

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    sam = build_sam3_image_model().to(DEVICE).eval()
    
    # Force float32 dtype for all model parameters and buffers
    sam = sam.float()
    
    # Recursively ensure all parameters and buffers are float32
    for param in sam.parameters():
        if param.dtype != torch.float32:
            param.data = param.data.float()
    
    for buffer in sam.buffers():
        if buffer.dtype != torch.float32:
            buffer.data = buffer.data.float()
    
    processor = Sam3Processor(
        sam,
        confidence_threshold=SAM_PROCESSOR_CONFIDENCE,
        device=DEVICE,
    )
    return processor


def run_sam_with_structured_prompts(processor, thermal_bgr, candidates=None, prompt="water droplet", max_candidates=MAX_STRUCTURED_PROMPT_CANDIDATES):
    """Run SAM segmentation with box -> point -> text fallback prompting."""
    if getattr(processor, "fallback", False):
        gray = cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2GRAY)
        cands = geometric_candidates(gray, min_area=6, max_area=3000, min_circ=0.05)
        ranked = []
        for cnt in cands:
            feats = contour_geometry_features(cnt)
            geom_quality = geometric_quality_score(
                feats["circularity"], feats["solidity"], feats["extent"], feats["aspect_ratio"]
            )
            score = float(max(0.0, min(1.0, 0.45 * feats["circularity"] + 0.35 * feats["solidity"] + 0.20 * geom_quality)))
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], contourIdx=-1, color=1, thickness=-1)
            ranked.append((torch.from_numpy(mask[None, ...].copy()), score))
        ranked.sort(key=lambda x: x[1], reverse=True)
        masks = [m for m, _ in ranked]
        scores = [s for _, s in ranked]
        return masks, scores

    candidates = _rank_candidates(list(candidates) if candidates is not None else [], max_candidates=max_candidates)
    pil = ImageOps.autocontrast(Image.fromarray(cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2RGB)))
    aggregate_masks = []
    aggregate_scores = []

    def _select_best_mask(masks, scores):
        if not masks:
            return None, None
        if scores is None or len(scores) == 0:
            idx = 0
        else:
            idx = int(np.argmax([float(s.detach().cpu().item()) if torch.is_tensor(s) else float(s) for s in scores]))
        return masks[idx], scores[idx] if scores is not None and len(scores) > idx else 1.0

    for candidate in candidates:
        box_prompt = generate_box_prompt(candidate, thermal_bgr.shape)
        if box_prompt is not None and hasattr(processor, "add_geometric_prompt"):
            try:
                state = processor.set_image(pil)
                out = processor.add_geometric_prompt(box_prompt, True, state)
                masks = out.get("masks", [])
                scores = out.get("scores", [1.0] * len(masks))
                best_mask, best_score = _select_best_mask(masks, scores)
                if best_mask is not None:
                    aggregate_masks.append(best_mask)
                    aggregate_scores.append(float(best_score.detach().cpu().item()) if torch.is_tensor(best_score) else float(best_score))
                    continue
            except Exception:
                pass

        point_prompt = generate_point_prompt(candidate)
        if point_prompt is not None and hasattr(processor, "_forward_grounding"):
            try:
                state = processor.set_image(pil)
                out = _add_point_prompt(processor, point_prompt, state)
                masks = out.get("masks", [])
                scores = out.get("scores", [1.0] * len(masks))
                best_mask, best_score = _select_best_mask(masks, scores)
                if best_mask is not None:
                    aggregate_masks.append(best_mask)
                    aggregate_scores.append(float(best_score.detach().cpu().item()) if torch.is_tensor(best_score) else float(best_score))
                    continue
            except Exception:
                pass

    if not aggregate_masks:
        with torch.no_grad():
            state = processor.set_image(pil)
            out = processor.set_text_prompt(prompt, state)
        aggregate_masks = out.get("masks", [])
        aggregate_scores = [float(s) for s in out.get("scores", [1.0] * len(aggregate_masks))]

    masks = aggregate_masks
    scores = aggregate_scores
    if isinstance(masks, list) and len(masks) > 0:
        normalized_masks = []
        for m in masks:
            if torch.is_tensor(m):
                normalized_masks.append(m.detach().float().cpu())
            else:
                normalized_masks.append(torch.as_tensor(np.asarray(m), dtype=torch.float32).cpu())
        masks = normalized_masks
    if isinstance(scores, list) and len(scores) > 0:
        scores = [float(s.detach().cpu().item()) if torch.is_tensor(s) else float(s) for s in scores]
    return masks, scores


def run_sam(processor, thermal_bgr, prompt="water droplet", candidates=None, max_candidates=MAX_STRUCTURED_PROMPT_CANDIDATES):
    """Compatibility wrapper for the structured SAM prompting path."""
    return run_sam_with_structured_prompts(processor, thermal_bgr, candidates=candidates, prompt=prompt, max_candidates=max_candidates)


def overlap_ratio(mask, candidate_mask):
    """Calculate overlap ratio between mask and candidate mask."""
    mask_bool = mask.astype(bool)
    denom = int(mask_bool.sum())
    if denom == 0:
        return 0.0
    inter = int(np.logical_and(mask_bool, candidate_mask.astype(bool)).sum())
    return inter / max(denom, 1)


def mask_iou(mask_a, mask_b):
    """Calculate IoU between two masks."""
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / max(union, 1))


def suppress_duplicate_candidates(candidates, iou_thr):
    """Suppress duplicate candidates based on IoU."""
    if not candidates:
        return []
    ranked = sorted(
        candidates,
        key=lambda c: (c["cnn_prob"] * c.get("geom_quality", 1.0), c["sam_score"]),
        reverse=True,
    )
    kept = []
    for c in ranked:
        if all(mask_iou(c["mask"], k["mask"]) < iou_thr for k in kept):
            kept.append(c)
    return kept
