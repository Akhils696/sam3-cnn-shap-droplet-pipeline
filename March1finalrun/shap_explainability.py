"""
SHAP explainability module.
"""

import numpy as np
import torch
import shap
import cv2
import pandas as pd
from config import DEVICE


def compute_shap_threshold(model, samples, out_dir):
    """Compute SHAP threshold for filtering."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_samples = samples[:120]
    if len(eval_samples) < 16:
        return 0.0, 0.5

    tensors = [torch.tensor(img).permute(2, 0, 1).float() / 255.0 for img, _ in eval_samples]
    labels = [lbl for _, lbl in eval_samples]
    background = torch.stack(tensors[:16]).to(DEVICE)
    explainer = shap.DeepExplainer(model, background)

    shap_scores_pos = []
    prob_pass_scores = []
    shap_rows = []
    for i, (ten, lbl) in enumerate(zip(tensors[16:80], labels[16:80]), start=16):
        sample = ten.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            prob = float(torch.softmax(model(sample), dim=1)[0, 1].item())
        shap_values = explainer.shap_values(sample)
        sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        score = float(np.mean(np.abs(sv)))
        shap_rows.append({"idx": i, "label": int(lbl), "cnn_prob": prob, "mean_abs_shap": score})
        if lbl == 1:
            shap_scores_pos.append(score)

    pd.DataFrame(shap_rows).to_csv(out_dir / "shap_tuning_scores.csv", index=False)
    if len(shap_scores_pos) > 0:
        thr = float(np.percentile(shap_scores_pos, 20))
    else:
        all_scores = [r["mean_abs_shap"] for r in shap_rows]
        thr = float(np.percentile(all_scores, 25)) if all_scores else 0.0

    for r in shap_rows:
        if r["mean_abs_shap"] >= thr:
            prob_pass_scores.append(r["cnn_prob"])
    shap_prob_thr = float(np.percentile(prob_pass_scores, 15)) if prob_pass_scores else 0.5

    import json
    with open(out_dir / "shap_threshold.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "shap_threshold": thr,
                "shap_calibrated_prob_threshold": shap_prob_thr,
                "rule": "SHAP calibrated on sample set; full inference uses prob threshold calibrated by SHAP",
            },
            f,
            indent=2,
        )
    return thr, shap_prob_thr


def compute_shap_scores(explainer, tensors, batch_size=8):
    """Compute SHAP scores for tensors."""
    if len(tensors) == 0:
        return [], []
    scores = []
    maps = []
    for i in range(0, len(tensors), batch_size):
        b = torch.cat(tensors[i:i + batch_size], dim=0).to(DEVICE)
        shap_values = explainer.shap_values(b)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
        for j in range(sv.shape[0]):
            one = sv[j]
            maps.append(np.mean(one, axis=0))
            scores.append(float(np.mean(np.abs(one))))
    return scores, maps


def shap_to_colormap(shap_map, signed=False):
    """Convert SHAP map to colormap."""
    vals = np.asarray(shap_map, dtype=np.float32)
    if vals.ndim == 3:
        vals = np.mean(vals, axis=0)
    elif vals.ndim > 3:
        vals = np.mean(vals.reshape((-1,) + vals.shape[-2:]), axis=0)
    if vals.size == 0:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    if signed:
        vmax = float(np.percentile(np.abs(vals), 95))
        if vmax <= 1e-12:
            norm = np.zeros_like(vals, dtype=np.float32)
        else:
            norm = np.clip((vals / vmax + 1.0) * 0.5, 0.0, 1.0)
    else:
        vals = np.abs(vals)
        p5 = float(np.percentile(vals, 5))
        p95 = float(np.percentile(vals, 95))
        if p95 <= p5 + 1e-12:
            norm = np.zeros_like(vals, dtype=np.float32)
        else:
            norm = np.clip((vals - p5) / (p95 - p5), 0.0, 1.0)
    heat = (norm * 255.0).astype(np.uint8)
    cmap = cv2.COLORMAP_TURBO if not signed else cv2.COLORMAP_JET
    return cv2.applyColorMap(heat, cmap)
