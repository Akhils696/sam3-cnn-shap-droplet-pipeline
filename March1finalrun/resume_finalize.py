"""
Finalize a late-stage failed run by rebuilding result tables from saved outputs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from config import (
    RUN_DIR,
    DEVICE,
    DATASET_ROOT,
    PREVIOUS_RUN_SUMMARY,
    PREDICTIVE_MODEL_CONFIG,
    REQUIRE_CUDA,
)
from cnn_classifier import DropletCNN
from dataset import load_dataset_classes, load_class_images, load_image
from physics_constraints import extract_physics_descriptors
from post_run_validation import run_post_run_validation
from predictive_model import prepare_predictive_data_with_physics, train_predictive_model, generate_predictive_outputs
from preprocessing import preprocess, thermal, build_candidate_mask, extract_patch, mask_geometry_features, equiv_diameter
from results import compute_image_level_results, save_results, validate_physical_trends
from segmentation import overlap_ratio


def load_previous_summary():
    if not PREVIOUS_RUN_SUMMARY.exists():
        return None
    try:
        return json.loads(PREVIOUS_RUN_SUMMARY.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def compare_with_previous_run(current_summary, previous_summary, tolerance=0.05):
    if not previous_summary:
        return {"baseline_available": False, "status": "no_baseline", "metrics": []}

    metrics = []

    def add_metric(name, current, previous, higher_is_better):
        if current is None or previous is None:
            return
        if isinstance(current, float) and np.isnan(current):
            return
        if isinstance(previous, float) and np.isnan(previous):
            return
        if higher_is_better:
            passed = current >= previous * (1.0 - tolerance)
        else:
            passed = current <= previous * (1.0 + tolerance)
        metrics.append(
            {
                "metric": name,
                "current": float(current),
                "previous": float(previous),
                "delta_pct": float(((current - previous) / max(abs(previous), 1e-9)) * 100.0),
                "higher_is_better": bool(higher_is_better),
                "passed": bool(passed),
            }
        )

    prev_pred = previous_summary.get("predictive_metrics", {})
    curr_pred = current_summary.get("predictive_metrics", {})
    add_metric("droplets", current_summary.get("droplets"), previous_summary.get("droplets"), True)
    add_metric("predictive_r2", curr_pred.get("r2"), prev_pred.get("r2"), True)
    add_metric("predictive_mae", curr_pred.get("mae"), prev_pred.get("mae"), False)
    add_metric("predictive_rmse", curr_pred.get("rmse"), prev_pred.get("rmse"), False)

    status = "passed" if all(m["passed"] for m in metrics) else "failed"
    return {
        "baseline_available": True,
        "status": status,
        "tolerance_pct": tolerance * 100.0,
        "metrics": metrics,
    }


def load_checkpoint_model(checkpoint_path: Path):
    model = DropletCNN().to(DEVICE)
    state = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def rebuild_results_from_saved_outputs(classes, boundary_dir: Path, results_dir: Path):
    image_name_lookup = {
        cls.name: {p.stem: p.name for p in load_class_images(cls)}
        for cls in classes
    }
    shap_lookup = {}
    shap_visual_log_path = results_dir / "shap_visual_log.csv"
    if shap_visual_log_path.exists():
        shap_log_df = pd.read_csv(shap_visual_log_path)
        for _, row in shap_log_df.iterrows():
            shap_lookup[(row["class"], row["image"], int(row["droplet_id"]))] = float(row["mean_abs_shap"])

    droplet_rows = []
    shap_rows = []
    for cls in classes:
        cls_boundary_dir = boundary_dir / cls.name
        if not cls_boundary_dir.exists():
            continue
        for image_dir in sorted(p for p in cls_boundary_dir.iterdir() if p.is_dir()):
            image_name = image_name_lookup.get(cls.name, {}).get(image_dir.name, f"{image_dir.name}.jpg")
            for png_path in sorted(image_dir.glob("*_boundary.png")):
                rgba = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
                if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
                    continue
                mask = (rgba[:, :, 3] > 0).astype(np.uint8)
                if int(mask.sum()) == 0:
                    continue
                ys, xs = np.where(mask > 0)
                feats = mask_geometry_features(mask)
                area = int(mask.sum())
                match = re.search(r"_droplet_(\d+)_boundary$", png_path.stem)
                droplet_id = int(match.group(1)) if match else len(droplet_rows) + 1
                shap_score = shap_lookup.get((cls.name, image_name, droplet_id), float("nan"))
                droplet_rows.append(
                    {
                        "class": cls.name,
                        "image": image_name,
                        "droplet_id": droplet_id,
                        "sam_score": float("nan"),
                        "cnn_prob": float("nan"),
                        "mean_abs_shap": shap_score,
                        "area_px": area,
                        "diameter_px": equiv_diameter(area),
                        "x_min": int(xs.min()),
                        "y_min": int(ys.min()),
                        "x_max": int(xs.max()),
                        "y_max": int(ys.max()),
                        "circularity": feats["circularity"],
                        "solidity": feats["solidity"],
                        "extent": feats["extent"],
                        "aspect_ratio": feats["aspect_ratio"],
                        "geom_quality": feats["geom_quality"],
                    }
                )
                shap_rows.append(
                    {
                        "class": cls.name,
                        "image": image_name,
                        "droplet_id": droplet_id,
                        "sam_score": float("nan"),
                        "cnn_prob": float("nan"),
                        "mean_abs_shap": shap_score,
                        "geom_quality": feats["geom_quality"],
                        "used_shap": int(not np.isnan(shap_score)),
                        "kept": 1,
                    }
                )

    if not droplet_rows:
        raise RuntimeError("No droplets could be rebuilt from exact_boundary_png outputs.")

    df_drop = pd.DataFrame(droplet_rows).sort_values(["class", "image", "droplet_id"]).reset_index(drop=True)
    df_img = compute_image_level_results(df_drop)
    df_shap = pd.DataFrame(shap_rows).sort_values(["class", "image", "droplet_id"]).reset_index(drop=True)
    return df_drop, df_img, df_shap


def build_resume_validation_samples(classes, droplet_crops_dir: Path, boundary_dir: Path, limit_per_label=160):
    samples = []
    pos_count = 0
    for cls in classes:
        cls_crop_dir = droplet_crops_dir / cls.name
        if not cls_crop_dir.exists():
            continue
        for image_dir in sorted(p for p in cls_crop_dir.iterdir() if p.is_dir()):
            for masked_path in sorted(image_dir.glob("*_masked.png")):
                img = cv2.imread(str(masked_path))
                if img is None:
                    continue
                samples.append((cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA), 1))
                pos_count += 1
                if pos_count >= limit_per_label:
                    break
            if pos_count >= limit_per_label:
                break
        if pos_count >= limit_per_label:
            break

    neg_count = 0
    for cls in classes:
        if neg_count >= limit_per_label:
            break
        accepted_cls_dir = boundary_dir / cls.name
        accepted_dirs = {p.name: p for p in accepted_cls_dir.iterdir() if p.is_dir()} if accepted_cls_dir.exists() else {}
        for img_path in load_class_images(cls):
            if neg_count >= limit_per_label:
                break
            gray = load_image(img_path)
            if gray is None:
                continue
            g = preprocess(gray)
            t = thermal(g)
            _, cands = build_candidate_mask(g, 8, 2500, 0.10)
            accepted_mask = np.zeros(g.shape, dtype=np.uint8)
            if img_path.stem in accepted_dirs:
                for png_path in accepted_dirs[img_path.stem].glob("*_boundary.png"):
                    rgba = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
                    if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
                        continue
                    accepted_mask = np.maximum(accepted_mask, (rgba[:, :, 3] > 0).astype(np.uint8))
            for cnt in cands:
                tmp = np.zeros(g.shape, dtype=np.uint8)
                cv2.drawContours(tmp, [cnt], contourIdx=-1, color=1, thickness=-1)
                if accepted_mask.sum() > 0 and overlap_ratio(tmp, accepted_mask) > 0.10:
                    continue
                patch = extract_patch(t, tmp)
                if patch is None:
                    continue
                samples.append((patch, 0))
                neg_count += 1
                if neg_count >= limit_per_label:
                    break

    if len(samples) < 4:
        raise RuntimeError("Not enough validation samples were rebuilt for classifier validation.")
    return samples


def main():
    if REQUIRE_CUDA and not str(DEVICE).startswith("cuda"):
        raise RuntimeError(f"GPU-only execution required, but DEVICE={DEVICE}")

    results_dir = RUN_DIR / "results"
    logs_dir = RUN_DIR / "logs"
    checkpoints_dir = RUN_DIR / "checkpoints"
    predictive_dir = RUN_DIR / "predictive_output"
    droplet_crops_dir = RUN_DIR / "droplet_crops"
    boundary_dir = RUN_DIR / "exact_boundary_png"

    classes = load_dataset_classes()
    previous_summary = load_previous_summary()
    with open(results_dir / "selected_geometry.json", "r", encoding="utf-8") as f:
        best_geom = json.load(f)
    with open(RUN_DIR / "cnn_output" / "cnn_selected_config.json", "r", encoding="utf-8") as f:
        cnn_cfg = json.load(f)
    with open(RUN_DIR / "cnn_output" / "shap_threshold.json", "r", encoding="utf-8") as f:
        shap_cfg = json.load(f)

    model = load_checkpoint_model(checkpoints_dir / "droplet_cnn_best.pth")
    samples = build_resume_validation_samples(classes, droplet_crops_dir, boundary_dir)
    df_drop, df_img, df_shap = rebuild_results_from_saved_outputs(classes, boundary_dir, results_dir)

    physics_df = extract_physics_descriptors(df_drop, df_img, results_dir / "physics_descriptors.csv")
    X, y, pred_table = prepare_predictive_data_with_physics(df_drop, df_img, physics_df)
    pred_model, pred_metrics, preds, gts = train_predictive_model(X, y, PREDICTIVE_MODEL_CONFIG)
    generate_predictive_outputs(pred_model, preds, gts, predictive_dir)
    pred_table.to_csv(predictive_dir / "predictive_feature_table.csv", index=False)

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

    summary = {
        "run_dir": str(RUN_DIR),
        "dataset": str(DATASET_ROOT),
        "device": DEVICE,
        "selected_geom": {
            "min_area": float(best_geom["min_area"]),
            "min_circularity": float(best_geom["min_circularity"]),
            "sam_score": float(best_geom["sam_score"]),
        },
        "selected_cnn_prob_threshold": float(cnn_cfg["best_prob_threshold"]),
        "selected_shap_threshold": float(shap_cfg["shap_threshold"]),
        "selected_shap_calibrated_prob_threshold": float(shap_cfg["shap_calibrated_prob_threshold"]),
        "strict_prob_floor": float(os.getenv("MARCH1_STRICT_PROB_FLOOR", "0.62")),
        "images": int(len(df_img)),
        "droplets": int(len(df_drop)),
        "classes": int(df_img["class"].nunique()),
        "overall_mean_smd": float(df_img["SMD_D32_px"].mean()) if not df_img.empty else float("nan"),
        "predictive_metrics": pred_metrics,
        "physics_descriptor_rows": int(len(physics_df)),
        "validation_outputs": validation_outputs,
        "physics_summary": physics_summary,
        "resume_finalization": True,
    }
    comparison = compare_with_previous_run(summary, previous_summary, tolerance=0.05)
    summary["comparison_with_previous_run"] = comparison

    if previous_summary is not None:
        (results_dir / "previous_run_summary_snapshot.json").write_text(
            json.dumps(previous_summary, indent=2), encoding="utf-8"
        )
    (results_dir / "comparison_with_previous_run.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    pd.DataFrame(comparison.get("metrics", [])).to_csv(results_dir / "comparison_with_previous_run.csv", index=False)
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(logs_dir / "run_summary_flat.csv", index=False)

    if comparison.get("status") == "failed":
        failed_metrics = ", ".join(m["metric"] for m in comparison["metrics"] if not m["passed"])
        raise RuntimeError(f"Regression check failed for: {failed_metrics}")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
