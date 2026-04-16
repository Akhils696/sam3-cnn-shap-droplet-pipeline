"""
Post-run validation outputs for publication readiness and execution checks.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_curve, auc

from config import DEVICE, DATASET_ROOT, PREDICTIVE_MODEL_CONFIG
from dataset import load_dataset_classes, load_class_images, load_image
from preprocessing import build_candidate_mask, preprocess, thermal, equiv_diameter
from predictive_model import prepare_predictive_data_with_physics, train_predictive_model
from segmentation import load_sam_model, run_sam_with_structured_prompts, _add_point_prompt, generate_box_prompt, generate_point_prompt


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_mask(path: Path, mask_tensor) -> None:
    mask = mask_tensor.detach().cpu().numpy() if torch.is_tensor(mask_tensor) else np.asarray(mask_tensor)
    mask = np.squeeze(mask)
    mask = (mask > 0.5).astype(np.uint8) * 255
    cv2.imwrite(str(path), mask)


def _has_masks(masks) -> bool:
    if masks is None:
        return False
    if torch.is_tensor(masks):
        return masks.numel() > 0
    return len(masks) > 0


def generate_prompt_tests(run_dir: Path) -> dict:
    out_dir = _ensure_dir(run_dir / "sam3_prompt_test_outputs")
    processor = load_sam_model()
    classes = load_dataset_classes()
    sample_path = load_class_images(classes[0])[0]
    gray = preprocess(load_image(sample_path))
    thermal_bgr = thermal(gray)
    _, cands = build_candidate_mask(gray, 8, 2500, 0.1)

    saved = {}
    if getattr(processor, "fallback", False):
        masks, scores = run_sam_with_structured_prompts(processor, thermal_bgr, cands)
        if _has_masks(masks):
            _save_mask(out_dir / "fallback_box_or_point_mask.png", masks[0])
            _save_mask(out_dir / "text_fallback_mask.png", masks[min(1, len(masks) - 1)])
            saved["mode"] = "fallback"
    else:
        from PIL import Image, ImageOps

        pil = ImageOps.autocontrast(Image.fromarray(cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2RGB)))
        if cands:
            state = processor.set_image(pil)
            box = generate_box_prompt(cands[0], thermal_bgr.shape)
            out = processor.add_geometric_prompt(box, True, state)
            if _has_masks(out.get("masks")):
                _save_mask(out_dir / "box_prompt_mask.png", out["masks"][0])
                saved["box"] = str(out_dir / "box_prompt_mask.png")

            state = processor.set_image(pil)
            point = generate_point_prompt(cands[0])
            out = _add_point_prompt(processor, point, state)
            if _has_masks(out.get("masks")):
                _save_mask(out_dir / "point_prompt_mask.png", out["masks"][0])
                saved["point"] = str(out_dir / "point_prompt_mask.png")

        state = processor.set_image(pil)
        out = processor.set_text_prompt("water droplet", state)
        if _has_masks(out.get("masks")):
            _save_mask(out_dir / "text_fallback_mask.png", out["masks"][0])
            saved["text"] = str(out_dir / "text_fallback_mask.png")
    return {"sam3_prompt_test_outputs": str(out_dir), "files": saved}


def generate_classifier_outputs(run_dir: Path, model, samples) -> dict:
    out_dir = _ensure_dir(run_dir / "plots")
    metrics_path = run_dir / "results" / "classifier_metrics.json"
    if len(samples) < 4:
        metrics = {"warning": "not enough samples for classifier validation"}
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics

    y_true = np.array([label for _, label in samples], dtype=int)
    probs = []
    model.eval()
    with torch.no_grad():
        for img, _ in samples:
            ten = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
            probs.append(float(torch.softmax(model(ten), dim=1)[0, 1].item()))
    probs = np.array(probs, dtype=float)
    y_pred = (probs >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = float(auc(fpr, tpr))
    accuracy = float((y_true == y_pred).mean())
    precision = float((np.logical_and(y_true == 1, y_pred == 1).sum()) / max((y_pred == 1).sum(), 1))
    recall = float((np.logical_and(y_true == 1, y_pred == 1).sum()) / max((y_true == 1).sum(), 1))
    f1 = float(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))

    plt.figure(figsize=(5, 4), dpi=220)
    plt.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png")
    plt.close()

    plt.figure(figsize=(5, 4), dpi=220)
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve.png")
    plt.close()

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "n_samples": int(len(samples)),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def generate_diameter_validation(run_dir: Path) -> dict:
    drop_path = run_dir / "results" / "droplet_level.csv"
    df = pd.read_csv(drop_path).head(256)
    df["diameter_formula_px"] = np.sqrt((4.0 * df["area_px"].astype(float)) / np.pi)
    df["abs_diff"] = np.abs(df["diameter_px"].astype(float) - df["diameter_formula_px"])
    out_path = run_dir / "results" / "diameter_validation.csv"
    df[["class", "image", "droplet_id", "area_px", "diameter_px", "diameter_formula_px", "abs_diff"]].to_csv(out_path, index=False)
    return {"diameter_validation_csv": str(out_path), "max_abs_diff": float(df["abs_diff"].max())}


def generate_physics_outputs(run_dir: Path, physics_df: pd.DataFrame) -> dict:
    out_dir = _ensure_dir(run_dir / "physics_outputs")
    results_dir = run_dir / "results"
    physics_csv = results_dir / "physics_descriptors.csv"
    if physics_df.empty and physics_csv.exists():
        physics_df = pd.read_csv(physics_csv)

    if physics_df.empty:
        return {"warning": "physics descriptor table is empty"}

    shutil.copy2(physics_csv, out_dir / "physics_descriptors.csv")

    class_df = physics_df.groupby(["class_id", "pressure", "rpm"], as_index=False).agg(
        Re=("Re", "mean"),
        We=("We", "mean"),
        Oh=("Oh", "mean"),
        We_c=("We_c", "mean"),
    )
    plt.figure(figsize=(10, 8), dpi=220)
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(class_df["rpm"], class_df["Re"], "o-")
    ax1.set_title("Re vs RPM")
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(class_df["rpm"], class_df["We"], "o-")
    ax2.set_title("We vs RPM")
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(class_df["rpm"], class_df["Oh"], "o-")
    ax3.set_title("Oh vs RPM")
    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(class_df["rpm"], class_df["We_c"], "o-")
    ax4.set_title("We_c vs RPM")
    plt.tight_layout()
    plt.savefig(out_dir / "physics_descriptor_plots.png")
    plt.close()
    return {"physics_outputs": str(out_dir)}


def generate_predictive_outputs_validation(run_dir: Path, physics_df: pd.DataFrame, pred_metrics: dict) -> dict:
    pred_dir = _ensure_dir(run_dir / "predictive_output")
    scatter_csv = pred_dir / "pred_vs_gt_scatter.csv"
    residual_csv = pred_dir / "residual_analysis.csv"
    if scatter_csv.exists():
        df_scatter = pd.read_csv(scatter_csv)
        plt.figure(figsize=(5, 4), dpi=220)
        plt.scatter(df_scatter["gt"], df_scatter["pred"], s=12)
        plt.xlabel("Ground Truth")
        plt.ylabel("Prediction")
        plt.tight_layout()
        plt.savefig(pred_dir / "pred_vs_gt_scatter.png")
        plt.close()
    if residual_csv.exists():
        df_res = pd.read_csv(residual_csv)
        plt.figure(figsize=(5, 4), dpi=220)
        plt.hist(df_res["residual"], bins=20)
        plt.xlabel("Residual")
        plt.tight_layout()
        plt.savefig(pred_dir / "residual_plot.png")
        plt.close()
    metrics_path = pred_dir / "predictive_metrics.json"
    metrics_path.write_text(json.dumps({"MAE": pred_metrics["mae"], "RMSE": pred_metrics["rmse"], "R2": pred_metrics["r2"]}, indent=2), encoding="utf-8")
    return {"predictive_metrics_json": str(metrics_path)}


def generate_trend_outputs(run_dir: Path, physics_df: pd.DataFrame) -> dict:
    plots_dir = _ensure_dir(run_dir / "plots")
    img_df = pd.read_csv(run_dir / "results" / "image_level.csv")
    class_df = img_df.groupby(["class_id", "pressure", "rpm"], as_index=False).agg(mean_smd=("SMD_D32_px", "mean"))

    plt.figure(figsize=(6, 4), dpi=220)
    plt.plot(class_df["rpm"], class_df["mean_smd"], "o-")
    plt.xlabel("RPM")
    plt.ylabel("SMD")
    plt.tight_layout()
    plt.savefig(plots_dir / "smd_vs_rpm.png")
    plt.close()

    plt.figure(figsize=(6, 4), dpi=220)
    plt.plot(class_df["pressure"], class_df["mean_smd"], "o-")
    plt.xlabel("Pressure")
    plt.ylabel("SMD")
    plt.tight_layout()
    plt.savefig(plots_dir / "smd_vs_pressure.png")
    plt.close()

    plt.figure(figsize=(7, 4), dpi=220)
    for col in ["Re", "We", "Oh", "We_c"]:
        plt.plot(physics_df["rpm"], physics_df[col], ".", alpha=0.35, label=col)
    plt.xlabel("RPM")
    plt.ylabel("Dimensionless value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "dimensionless_number_trends.png")
    plt.close()
    return {"plots": str(plots_dir)}


def copy_required_results(run_dir: Path) -> None:
    plots_dir = _ensure_dir(run_dir / "plots")
    results_dir = run_dir / "results"
    for src_name, dst_name in [
        ("fig6_smd_vs_rpm.png", "smd_vs_rpm.png"),
        ("fig7_smd_vs_pressure.png", "smd_vs_pressure.png"),
    ]:
        src = results_dir / src_name
        if src.exists():
            shutil.copy2(src, plots_dir / dst_name)


def run_post_run_validation(run_dir: Path, model, samples, best_geom, physics_df: pd.DataFrame, pred_metrics: dict) -> dict:
    copy_required_results(run_dir)
    outputs = {}
    outputs["prompt_tests"] = generate_prompt_tests(run_dir)
    outputs["classifier"] = generate_classifier_outputs(run_dir, model, samples)
    outputs["diameter"] = generate_diameter_validation(run_dir)
    outputs["physics"] = generate_physics_outputs(run_dir, physics_df)
    outputs["predictive"] = generate_predictive_outputs_validation(run_dir, physics_df, pred_metrics)
    outputs["trends"] = generate_trend_outputs(run_dir, physics_df if not physics_df.empty else pd.read_csv(run_dir / "results" / "physics_descriptors.csv"))
    return outputs
