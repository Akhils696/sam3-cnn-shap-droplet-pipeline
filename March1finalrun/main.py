"""
Main pipeline script.
"""

import json
import logging
import random
import numpy as np
import torch
import pandas as pd
import cv2
import shap
from pathlib import Path
from tqdm import tqdm

from config import (
    RUN_DIR, DEVICE, SEED, LOG_LEVEL, LOG_FILE, DATASET_ROOT, PREDICTIVE_MODEL_CONFIG,
    CANDIDATE_GRID, MAX_TUNING_IMAGES_PER_CLASS, MAX_TRAIN_PATCHES_PER_CLASS,
    MIN_OVERLAP_WITH_CANDIDATE, SHAP_HIGH_CONFIDENCE_BYPASS, MAX_SHAP_SAMPLES_PER_IMAGE,
    MAX_SHAP_HEATMAPS_PER_IMAGE, MAX_SAM_CANDIDATES_PER_IMAGE, MAX_FINAL_DETECTIONS_PER_IMAGE,
    MAX_TOTAL_SHAP_VIS, MAX_SHAP_VIS_PER_CLASS, DUPLICATE_IOU_THRESHOLD,
    MIN_SOLIDITY, MIN_EXTENT, MAX_ASPECT_RATIO, MIN_GEOM_QUALITY, FINAL_PROB_FLOOR,
    SAVE_REJECTED_DROPLETS, MAX_TUNING_PROMPT_CANDIDATES, MAX_TRAIN_PROMPT_CANDIDATES,
    MAX_INFERENCE_PROMPT_CANDIDATES, MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL, REQUIRE_CUDA,
    PREVIOUS_RUN_SUMMARY
)
from dataset import load_dataset_classes, load_class_images, load_image
from preprocessing import (
    thermal, preprocess, build_candidate_mask, extract_patch, extract_tight_crop_and_masked,
    save_exact_boundary_png, mask_geometry_features, equiv_diameter, contour_circularity, contour_geometry_features, d32
)
from segmentation import overlap_ratio
from segmentation import load_sam_model, run_sam_with_structured_prompts, suppress_duplicate_candidates
from cnn_classifier import train_and_tune_cnn, cnn_predict_with_tta
from shap_explainability import compute_shap_threshold, compute_shap_scores, shap_to_colormap
from gradcam_explainability import generate_gradcam_visualizations
from physics_constraints import extract_physics_descriptors
from baseline_comparison import compare_opencv_vs_sam3  # Can integrate later
from predictive_model import prepare_predictive_data_with_physics, train_predictive_model, generate_predictive_outputs
from results import save_results, compute_image_level_results, validate_physical_trends
from post_run_validation import run_post_run_validation


def setup_logging():
    """Setup logging."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )


def load_previous_summary():
    """Load the previous run summary before overwriting outputs."""
    if not PREVIOUS_RUN_SUMMARY.exists():
        return None
    try:
        with open(PREVIOUS_RUN_SUMMARY, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        logging.warning("Previous run summary exists but could not be parsed: %s", PREVIOUS_RUN_SUMMARY)
        return None


def compare_with_previous_run(current_summary, previous_summary, tolerance=0.05):
    """Check that critical metrics did not regress more than the allowed tolerance."""
    if not previous_summary:
        return {"baseline_available": False, "status": "no_baseline"}

    comparisons = []

    def add_metric(name, current, previous, higher_is_better):
        if current is None or previous is None:
            return
        if isinstance(current, float) and np.isnan(current):
            return
        if isinstance(previous, float) and np.isnan(previous):
            return
        if higher_is_better:
            lower_bound = previous * (1.0 - tolerance)
            passed = current >= lower_bound
            delta_pct = ((current - previous) / max(abs(previous), 1e-9)) * 100.0
        else:
            upper_bound = previous * (1.0 + tolerance)
            passed = current <= upper_bound
            delta_pct = ((current - previous) / max(abs(previous), 1e-9)) * 100.0
        comparisons.append({
            "metric": name,
            "current": float(current),
            "previous": float(previous),
            "delta_pct": float(delta_pct),
            "higher_is_better": bool(higher_is_better),
            "passed": bool(passed),
        })

    prev_pred = previous_summary.get("predictive_metrics", {}) if isinstance(previous_summary, dict) else {}
    curr_pred = current_summary.get("predictive_metrics", {}) if isinstance(current_summary, dict) else {}
    add_metric("droplets", current_summary.get("droplets"), previous_summary.get("droplets"), True)
    add_metric("predictive_r2", curr_pred.get("r2"), prev_pred.get("r2"), True)
    add_metric("predictive_mae", curr_pred.get("mae"), prev_pred.get("mae"), False)
    add_metric("predictive_rmse", curr_pred.get("rmse"), prev_pred.get("rmse"), False)

    passed = all(item["passed"] for item in comparisons) if comparisons else True
    return {
        "baseline_available": True,
        "status": "passed" if passed else "failed",
        "tolerance_pct": tolerance * 100.0,
        "metrics": comparisons,
    }


def choose_geometry_params(classes, sam_processor):
    """Choose geometry parameters."""
    tuning_records = []
    class_dirs = [c for c in classes if c.is_dir()]
    for cls in class_dirs:
        imgs = sorted(cls.glob("*.*"))[:MAX_TUNING_IMAGES_PER_CLASS]
        for p in imgs:
            g = cv2.imread(str(p), 0)
            if g is None:
                continue
            g = preprocess(g)
            t = thermal(g)
            c_mask, cands = build_candidate_mask(
                g, CANDIDATE_GRID["min_area"][0], CANDIDATE_GRID["max_area"][0], CANDIDATE_GRID["min_circularity"][0]
            )
            masks, scores = run_sam_with_structured_prompts(
                sam_processor, t, candidates=cands, max_candidates=MAX_TUNING_PROMPT_CANDIDATES
            )
            tuning_records.append({
                "class_name": cls.name,
                "image_path": p,
                "gray": g,
                "candidate_mask": c_mask,
                "candidates": cands,
                "masks": masks,
                "scores": scores,
            })

    rows = []
    for min_area in CANDIDATE_GRID["min_area"]:
        for min_circ in CANDIDATE_GRID["min_circularity"]:
            for sam_score in CANDIDATE_GRID["sam_score"]:
                det_total = 0
                img_count = 0
                overlap_ok = 0
                for record in tuning_records:
                    c_mask, _ = build_candidate_mask(record["gray"], min_area, CANDIDATE_GRID["max_area"][0], min_circ)
                    keep = 0
                    for m, s in zip(record["masks"], record["scores"]):
                        if float(s) < sam_score:
                            continue
                        mask = (m.detach().cpu().numpy() > 0.5).squeeze().astype(np.uint8)
                        area = int(mask.sum())
                        if area < min_area or area > CANDIDATE_GRID["max_area"][0]:
                            continue
                        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not cnts:
                            continue
                        if contour_circularity(max(cnts, key=cv2.contourArea)) < min_circ:
                            continue
                        keep += 1
                        if overlap_ratio(mask, c_mask) >= MIN_OVERLAP_WITH_CANDIDATE:
                            overlap_ok += 1
                    det_total += keep
                    img_count += 1
                mean_det = det_total / max(img_count, 1)
                overlap_quality = overlap_ok / max(det_total, 1)
                score = (0.7 * overlap_quality) - (0.3 * abs(mean_det - 45.0) / 45.0)
                rows.append({
                    "min_area": min_area,
                    "min_circularity": min_circ,
                    "sam_score": sam_score,
                    "mean_kept_masks": mean_det,
                    "overlap_quality": overlap_quality,
                    "selection_score": score,
                })

    df = pd.DataFrame(rows).sort_values("selection_score", ascending=False)
    best = df.iloc[0].to_dict()
    return best, df


def build_training_samples(classes, sam_processor, geom):
    """Build training samples."""
    samples = []
    class_dirs = [c for c in classes if c.is_dir()]
    pos_count = 0
    neg_count = 0

    for cls in class_dirs:
        if pos_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL and neg_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL:
            logging.info("Training sample cap reached; stopping sample extraction early")
            break
        imgs = sorted(cls.glob("*.*"))[:MAX_TRAIN_PATCHES_PER_CLASS // 6]
        for p in tqdm(imgs, desc=f"Extract {cls.name}"):
            if pos_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL and neg_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL:
                break
            g = cv2.imread(str(p), 0)
            if g is None:
                continue
            g = preprocess(g)
            t = thermal(g)
            c_mask, cands = build_candidate_mask(
                g, geom["min_area"], CANDIDATE_GRID["max_area"][0], geom["min_circularity"]
            )

            if pos_count < MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL:
                masks, scores = run_sam_with_structured_prompts(
                    sam_processor, t, candidates=cands, max_candidates=MAX_TRAIN_PROMPT_CANDIDATES
                )
                pairs = sorted(zip(masks, scores), key=lambda x: float(x[1]), reverse=True)[:MAX_SAM_CANDIDATES_PER_IMAGE]
                for m, s in pairs:
                    if pos_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL:
                        break
                    if float(s) < geom["sam_score"]:
                        continue
                    mask = (m.detach().cpu().numpy() > 0.5).squeeze().astype(np.uint8)
                    area = int(mask.sum())
                    if area < geom["min_area"] or area > CANDIDATE_GRID["max_area"][0]:
                        continue
                    feats = mask_geometry_features(mask)
                    if feats["circularity"] < geom["min_circularity"]:
                        continue
                    if feats["solidity"] < MIN_SOLIDITY or feats["extent"] < MIN_EXTENT:
                        continue
                    if feats["aspect_ratio"] > MAX_ASPECT_RATIO or feats["geom_quality"] < MIN_GEOM_QUALITY:
                        continue
                    if overlap_ratio(mask, c_mask) < MIN_OVERLAP_WITH_CANDIDATE:
                        continue
                    patch = extract_patch(t, mask)
                    if patch is not None:
                        samples.append((patch, 1))
                        pos_count += 1

            for cnt in cands[:8]:
                if neg_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL:
                    break
                gf = contour_geometry_features(cnt)
                if (
                    gf["circularity"] >= 0.55
                    and gf["solidity"] >= MIN_SOLIDITY
                    and gf["aspect_ratio"] <= 1.8
                ):
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 4 or h < 4:
                    continue
                patch = t[y:y + h, x:x + w]
                if patch.size == 0:
                    continue
                samples.append((cv2.resize(patch, (64, 64)), 0))
                neg_count += 1
            if pos_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL and neg_count >= MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL:
                break
        logging.info("Sample extraction status for %s: positives=%d negatives=%d", cls.name, pos_count, neg_count)

    random.shuffle(samples)
    pos = [s for s in samples if s[1] == 1]
    neg = [s for s in samples if s[1] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return samples
    k = min(len(pos), len(neg))
    balanced = random.sample(pos, k) + random.sample(neg, k)
    random.shuffle(balanced)
    return balanced


def main():
    """Main pipeline."""
    # Setup
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging()
    previous_summary = load_previous_summary()
    if REQUIRE_CUDA and not str(DEVICE).startswith("cuda"):
        raise RuntimeError(
            f"GPU-only execution required, but config resolved DEVICE={DEVICE}. "
            "Run inside the `fluidsam` conda environment with CUDA available."
        )
    logging.info("Starting pipeline")

    # Directories
    annotated_dir = RUN_DIR / "annotated_files"
    cnn_dir = RUN_DIR / "cnn_output"
    sam_dir = RUN_DIR / "sam3_segmented_output"
    shap_dir = RUN_DIR / "shap_output"
    gradcam_dir = RUN_DIR / "gradcam_output"
    droplet_crops_dir = RUN_DIR / "droplet_crops"
    boundary_dir = RUN_DIR / "exact_boundary_png"
    rejected_crops_dir = RUN_DIR / "rejected_crops"
    results_dir = RUN_DIR / "results"
    plots_dir = RUN_DIR / "plots"
    predictive_dir = RUN_DIR / "predictive_output"
    physics_outputs_dir = RUN_DIR / "physics_outputs"
    sam3_prompt_test_dir = RUN_DIR / "sam3_prompt_test_outputs"
    logs_dir = RUN_DIR / "logs"
    checkpoints_dir = RUN_DIR / "checkpoints"
    for d in [
        annotated_dir, cnn_dir, sam_dir, shap_dir, gradcam_dir, droplet_crops_dir, boundary_dir,
        rejected_crops_dir, results_dir, plots_dir, predictive_dir, physics_outputs_dir,
        sam3_prompt_test_dir, logs_dir, checkpoints_dir
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Load data
    classes = load_dataset_classes()
    sam_processor = load_sam_model()

    # Hyperparameter tuning
    selected_geom_path = results_dir / "selected_geometry.json"
    geometry_table_path = results_dir / "geometry_tuning.csv"
    if selected_geom_path.exists():
        logging.info("Reusing cached geometry parameters from %s", selected_geom_path)
        with open(selected_geom_path, "r", encoding="utf-8") as f:
            best_geom = json.load(f)
        geom_table = pd.read_csv(geometry_table_path) if geometry_table_path.exists() else pd.DataFrame([best_geom])
    else:
        logging.info("Tuning geometry parameters")
        best_geom, geom_table = choose_geometry_params(classes, sam_processor)
        geom_table.to_csv(geometry_table_path, index=False)
        with open(selected_geom_path, "w", encoding="utf-8") as f:
            json.dump({k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in best_geom.items() if k in ["min_area", "min_circularity", "sam_score", "mean_kept_masks"]}, f, indent=2)

    # Build samples and train CNN
    logging.info("Building training samples and training CNN")
    samples = build_training_samples(classes, sam_processor, best_geom)
    model, prob_thr = train_and_tune_cnn(samples, cnn_dir)
    torch.save(model.state_dict(), checkpoints_dir / "droplet_cnn_best.pth")
    shap_thr, shap_prob_thr = compute_shap_threshold(model, samples, cnn_dir)

    # Inference
    logging.info("Running inference")
    image_rows = []
    droplet_rows = []
    shap_rows = []
    total_shap_vis_count = 0
    bg_count = min(24, len(samples))
    bg = torch.stack([torch.tensor(s[0]).permute(2, 0, 1).float() / 255.0 for s in samples[:bg_count]]).to(DEVICE)
    shap_explainer = shap.DeepExplainer(model, bg)

    shap_vis_tasks = []
    gradcam_tasks = []

    total_class_count = max(len(classes), 1)
    per_class_vis_cap = min(MAX_SHAP_VIS_PER_CLASS, max(1, MAX_TOTAL_SHAP_VIS // total_class_count))

    for cls in classes:
        cls_annot = annotated_dir / cls.name
        cls_sam = sam_dir / cls.name
        cls_shap = shap_dir / cls.name
        cls_gradcam = gradcam_dir / cls.name
        cls_crops = droplet_crops_dir / cls.name
        cls_boundary = boundary_dir / cls.name
        cls_rej = rejected_crops_dir / cls.name
        for d in [cls_annot, cls_sam, cls_shap, cls_gradcam, cls_crops, cls_boundary, cls_rej]:
            d.mkdir(exist_ok=True)
        class_shap_vis_count = 0

        imgs = load_class_images(cls)
        for img_path in tqdm(imgs, desc=f"Infer {cls.name}"):
            gray = load_image(img_path)
            if gray is None:
                continue
            g = preprocess(gray)
            t = thermal(g)
            c_mask, cands = build_candidate_mask(g, best_geom["min_area"], CANDIDATE_GRID["max_area"][0], best_geom["min_circularity"])

            masks, scores = run_sam_with_structured_prompts(
                sam_processor,
                t,
                candidates=cands,
                max_candidates=MAX_INFERENCE_PROMPT_CANDIDATES,
            )
            ann = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            sam_overlay = t.copy()
            image_crop_dir = cls_crops / img_path.stem
            image_crop_dir.mkdir(exist_ok=True)
            image_boundary_dir = cls_boundary / img_path.stem
            image_boundary_dir.mkdir(exist_ok=True)
            image_rej_dir = cls_rej / img_path.stem if SAVE_REJECTED_DROPLETS else None

            diameters = []
            kept_idx = 0
            candidates = []

            pairs = sorted(zip(masks, scores), key=lambda x: float(x[1]), reverse=True)[:MAX_SAM_CANDIDATES_PER_IMAGE]
            for m, s in pairs:
                if float(s) < best_geom["sam_score"]:
                    continue
                mask = (m.detach().cpu().numpy() > 0.5).squeeze().astype(np.uint8)
                area = int(mask.sum())
                if area < best_geom["min_area"] or area > CANDIDATE_GRID["max_area"][0]:
                    continue

                feats = mask_geometry_features(mask)
                if feats["circularity"] < best_geom["min_circularity"]:
                    continue
                if overlap_ratio(mask, c_mask) < MIN_OVERLAP_WITH_CANDIDATE:
                    continue

                patch = extract_patch(t, mask)
                if patch is None:
                    continue

                ten = torch.tensor(patch).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
                prob = cnn_predict_with_tta(model, ten)

                ys, xs = np.where(mask > 0)
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())

                candidates.append({
                    "sam_score": float(s),
                    "cnn_prob": prob,
                    "mask": mask,
                    "ten": ten,
                    "x1": x1,
                    "x2": x2,
                    "y1": y1,
                    "y2": y2,
                    "area": area,
                    "circularity": feats["circularity"],
                    "solidity": feats["solidity"],
                    "extent": feats["extent"],
                    "aspect_ratio": feats["aspect_ratio"],
                    "geom_quality": feats["geom_quality"],
                    "patch": patch,
                })

            candidates = suppress_duplicate_candidates(candidates, DUPLICATE_IOU_THRESHOLD)
            strict_thr = max(prob_thr, shap_prob_thr, FINAL_PROB_FLOOR)
            kept_idxs = []
            for i, c in enumerate(candidates):
                prob = c["cnn_prob"]
                keep = int(
                    (
                        prob >= strict_thr
                        and c["geom_quality"] >= MIN_GEOM_QUALITY
                        and c["solidity"] >= MIN_SOLIDITY
                        and c["extent"] >= MIN_EXTENT
                        and c["aspect_ratio"] <= MAX_ASPECT_RATIO
                    )
                    or (
                        prob >= SHAP_HIGH_CONFIDENCE_BYPASS
                        and c["geom_quality"] >= (MIN_GEOM_QUALITY * 0.90)
                    )
                )
                if keep:
                    kept_idxs.append(i)

            if len(kept_idxs) > MAX_FINAL_DETECTIONS_PER_IMAGE:
                kept_idxs = [r for r in sorted(kept_idxs, key=lambda j: candidates[j]["cnn_prob"], reverse=True)[:MAX_FINAL_DETECTIONS_PER_IMAGE]]

            if not kept_idxs and candidates:
                recovery_thr = max(0.45, min(strict_thr, prob_thr + 0.10))
                kept_idxs = [
                    i for i, c in enumerate(candidates)
                    if c["cnn_prob"] >= recovery_thr
                    and c["geom_quality"] >= (MIN_GEOM_QUALITY * 0.95)
                    and c["solidity"] >= (MIN_SOLIDITY * 0.95)
                    and c["extent"] >= (MIN_EXTENT * 0.90)
                    and c["aspect_ratio"] <= (MAX_ASPECT_RATIO * 1.10)
                ]
                kept_idxs = kept_idxs[: min(8, MAX_FINAL_DETECTIONS_PER_IMAGE)]

            vis_budget = min(MAX_SHAP_HEATMAPS_PER_IMAGE, max(0, per_class_vis_cap - class_shap_vis_count))
            vis_idxs = []
            if total_shap_vis_count < MAX_TOTAL_SHAP_VIS and vis_budget > 0:
                vis_candidates = sorted(kept_idxs, key=lambda j: abs(candidates[j]["cnn_prob"] - shap_prob_thr))
                vis_idxs = vis_candidates[:vis_budget]

            for i in kept_idxs:
                c = candidates[i]
                prob = c["cnn_prob"]
                shap_score = np.nan
                if i in vis_idxs:
                    stem = f"{img_path.stem}_droplet_{kept_idx:03d}"
                    shap_vis_tasks.append({
                        "class": cls.name,
                        "image": img_path.name,
                        "droplet_id": kept_idx + 1,
                        "stem": stem,
                        "out_dir": str(cls_shap),
                        "ten": c["ten"].detach().cpu(),
                    })
                    gradcam_tasks.append({
                        "patch": c["patch"],
                        "mask": c["mask"],
                        "out_dir": cls_gradcam,
                        "prefix": stem,
                    })
                    class_shap_vis_count += 1
                    total_shap_vis_count += 1

                dpx = equiv_diameter(c["area"])
                diameters.append(dpx)

                cv2.rectangle(ann, (c["x1"], c["y1"]), (c["x2"], c["y2"]), (0, 255, 0), 1)
                cv2.rectangle(sam_overlay, (c["x1"], c["y1"]), (c["x2"], c["y2"]), (255, 255, 255), 1)
                tight_crop, masked_crop = extract_tight_crop_and_masked(t, c["mask"])
                if tight_crop is not None:
                    cv2.imwrite(str(image_crop_dir / f"{img_path.stem}_droplet_{kept_idx + 1:03d}_crop.png"), tight_crop)
                if masked_crop is not None:
                    cv2.imwrite(str(image_crop_dir / f"{img_path.stem}_droplet_{kept_idx + 1:03d}_masked.png"), masked_crop)

                # Save exact boundary PNG
                save_exact_boundary_png(t, c["mask"], image_boundary_dir / f"{img_path.stem}_droplet_{kept_idx + 1:03d}_boundary.png")

                droplet_rows.append({
                    "class": cls.name,
                    "image": img_path.name,
                    "droplet_id": kept_idx + 1,
                    "sam_score": c["sam_score"],
                    "cnn_prob": prob,
                    "mean_abs_shap": shap_score,
                    "area_px": c["area"],
                    "diameter_px": dpx,
                    "x_min": c["x1"],
                    "y_min": c["y1"],
                    "x_max": c["x2"],
                    "y_max": c["y2"],
                    "circularity": c["circularity"],
                    "solidity": c["solidity"],
                    "extent": c["extent"],
                    "aspect_ratio": c["aspect_ratio"],
                    "geom_quality": c["geom_quality"],
                })
                shap_rows.append({
                    "class": cls.name,
                    "image": img_path.name,
                    "droplet_id": kept_idx + 1,
                    "sam_score": c["sam_score"],
                    "cnn_prob": prob,
                    "mean_abs_shap": shap_score,
                    "geom_quality": c["geom_quality"],
                    "used_shap": int(i in vis_idxs),
                    "kept": 1,
                })
                kept_idx += 1

            cv2.imwrite(str(cls_annot / img_path.name), ann)
            cv2.imwrite(str(cls_sam / img_path.name), sam_overlay)

            image_rows.append({
                "class": cls.name,
                "image": img_path.name,
                "n_droplets": len(diameters),
                "SMD_D32_px": d32(diameters),
            })

    # Generate SHAP visualizations
    if shap_vis_tasks:
        task_tensors = [t["ten"] for t in shap_vis_tasks]
        task_scores, task_maps = compute_shap_scores(shap_explainer, task_tensors, batch_size=8)
        shap_vis_log = []
        for task, score, amap in zip(shap_vis_tasks, task_scores, task_maps):
            mag_map = np.abs(amap)
            hmap = shap_to_colormap(mag_map, signed=False)
            hmap_signed = shap_to_colormap(amap, signed=True)
            patch = (task["ten"][0].detach().cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            if hmap.shape[:2] != patch.shape[:2]:
                hmap = cv2.resize(hmap, (patch.shape[1], patch.shape[0]))
            if hmap_signed.shape[:2] != patch.shape[:2]:
                hmap_signed = cv2.resize(hmap_signed, (patch.shape[1], patch.shape[0]))
            overlay = cv2.addWeighted(patch, 0.55, hmap, 0.45, 0.0)
            out_dir = Path(task["out_dir"])
            cv2.imwrite(str(out_dir / f"{task['stem']}_shap.png"), hmap)
            cv2.imwrite(str(out_dir / f"{task['stem']}_signed.png"), hmap_signed)
            cv2.imwrite(str(out_dir / f"{task['stem']}_overlay.png"), overlay)
            shap_vis_log.append({
                "class": task["class"],
                "image": task["image"],
                "droplet_id": task["droplet_id"],
                "mean_abs_shap": float(score),
                "stem": task["stem"],
            })
        pd.DataFrame(shap_vis_log).to_csv(results_dir / "shap_visual_log.csv", index=False)
        shap_score_lookup = {(r["class"], r["image"], r["droplet_id"]): r["mean_abs_shap"] for r in shap_vis_log}
        for row in droplet_rows:
            key = (row["class"], row["image"], row["droplet_id"])
            if key in shap_score_lookup:
                row["mean_abs_shap"] = shap_score_lookup[key]
        for row in shap_rows:
            key = (row["class"], row["image"], row.get("droplet_id", 0))
            if key in shap_score_lookup:
                row["mean_abs_shap"] = shap_score_lookup[key]

    # Generate Grad-CAM visualizations
    if gradcam_tasks:
        generate_gradcam_visualizations(model, gradcam_tasks, gradcam_dir)

    # Predictive model
    df_drop = pd.DataFrame(droplet_rows)
    df_img = compute_image_level_results(df_drop)
    physics_df = extract_physics_descriptors(df_drop, df_img, results_dir / "physics_descriptors.csv")
    if not df_drop.empty and not df_img.empty:
        X, y, pred_table = prepare_predictive_data_with_physics(df_drop, df_img, physics_df)
        try:
            pred_model, pred_metrics, preds, gts = train_predictive_model(X, y, PREDICTIVE_MODEL_CONFIG)
            generate_predictive_outputs(pred_model, preds, gts, predictive_dir)
            pred_table.to_csv(predictive_dir / "predictive_feature_table.csv", index=False)
        except RuntimeError as exc:
            pred_metrics = {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
            pd.DataFrame([{"warning": str(exc)}]).to_csv(predictive_dir / "predictive_warning.csv", index=False)
    else:
        pred_metrics = {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
        pd.DataFrame([{"warning": "predictive model skipped because no droplets were detected"}]).to_csv(
            predictive_dir / "predictive_warning.csv", index=False
        )

    # Save results
    df_shap = pd.DataFrame(shap_rows)
    save_results(df_img, df_drop, df_shap, results_dir)
    physics_summary = validate_physical_trends(df_img, df_drop, results_dir)
    validation_outputs = run_post_run_validation(
        run_dir=RUN_DIR,
        model=model,
        samples=samples,
        best_geom=best_geom,
        physics_df=physics_df,
        pred_metrics=pred_metrics,
    )

    # Summary
    summary = {
        "run_dir": str(RUN_DIR),
        "dataset": str(DATASET_ROOT),
        "device": DEVICE,
        "selected_geom": {
            "min_area": float(best_geom["min_area"]),
            "min_circularity": float(best_geom["min_circularity"]),
            "sam_score": float(best_geom["sam_score"]),
        },
        "selected_cnn_prob_threshold": float(prob_thr),
        "selected_shap_threshold": float(shap_thr),
        "selected_shap_calibrated_prob_threshold": float(shap_prob_thr),
        "strict_prob_floor": float(FINAL_PROB_FLOOR),
        "min_geom_quality": float(MIN_GEOM_QUALITY),
        "duplicate_iou_threshold": float(DUPLICATE_IOU_THRESHOLD),
        "images": int(len(df_img)),
        "droplets": int(len(df_drop)),
        "classes": int(df_img["class"].nunique()),
        "overall_mean_smd": float(df_img["SMD_D32_px"].mean()) if not df_img.empty else float("nan"),
        "predictive_metrics": pred_metrics,
        "physics_descriptor_rows": int(len(physics_df)),
        "validation_outputs": validation_outputs,
        "physics_summary": physics_summary,
    }
    comparison = compare_with_previous_run(summary, previous_summary, tolerance=0.05)
    summary["comparison_with_previous_run"] = comparison
    with open(results_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if previous_summary is not None:
        with open(results_dir / "previous_run_summary_snapshot.json", "w", encoding="utf-8") as f:
            json.dump(previous_summary, f, indent=2)
    with open(results_dir / "comparison_with_previous_run.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    pd.DataFrame([summary]).to_csv(logs_dir / "run_summary_flat.csv", index=False)
    pd.DataFrame(comparison.get("metrics", [])).to_csv(results_dir / "comparison_with_previous_run.csv", index=False)

    if comparison.get("status") == "failed":
        failed_metrics = ", ".join(m["metric"] for m in comparison.get("metrics", []) if not m["passed"])
        raise RuntimeError(
            "Regression check failed against the previous run for: "
            f"{failed_metrics}. Allowed degradation is at most 5%."
        )

    logging.info("Pipeline complete")


if __name__ == "__main__":
    main()
