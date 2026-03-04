#!/usr/bin/env python3
"""
March1 Final Pipeline
- Candidate detection + geometric filtering
- SAM3 segmentation
- CNN filtering with hyperparameter tuning
- SHAP-based confidence filtering
- D32 aggregation and trend outputs
"""

from __future__ import annotations

from pathlib import Path
import json
import math
import random
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from tqdm import tqdm
import shap

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# -------------------- CONFIG --------------------
DATASET_ROOT = Path(r"C:\Users\Akhil's-OMEN\Desktop\Fluids\Sam3 model Training\AkhilGanapathyDataset")
SCRIPT_DIR = Path(__file__).resolve().parent
RUN_DIR = SCRIPT_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Candidate + geometry settings (tuned during search)
CANDIDATE_GRID = {
    "min_area": [8, 16],
    "max_area": [2500],
    "min_circularity": [0.10, 0.25],
    "sam_score": [0.01, 0.03],
}

MAX_TUNING_IMAGES_PER_CLASS = 2
MAX_TRAIN_PATCHES_PER_CLASS = 120
PATCH_SIZE = 64
SAM_PROCESSOR_CONFIDENCE = 0.01
MIN_OVERLAP_WITH_CANDIDATE = 0.18
SHAP_HIGH_CONFIDENCE_BYPASS = 0.80
MAX_SHAP_SAMPLES_PER_IMAGE = 4
MAX_SHAP_HEATMAPS_PER_IMAGE = 3
MAX_SAM_CANDIDATES_PER_IMAGE = 90
MAX_FINAL_DETECTIONS_PER_IMAGE = 35
MAX_TOTAL_SHAP_VIS = 600
MAX_SHAP_VIS_PER_CLASS = 60
DUPLICATE_IOU_THRESHOLD = 0.55
MIN_SOLIDITY = 0.72
MIN_EXTENT = 0.32
MAX_ASPECT_RATIO = 2.40
MIN_GEOM_QUALITY = 0.52
FINAL_PROB_FLOOR = 0.62
CNN_MIN_PRECISION_TARGET = 0.88
SAVE_REJECTED_DROPLETS = False

# Optional fast test mode via env vars
TEST_CLASS_LIMIT = int(os.getenv("MARCH1_TEST_CLASS_LIMIT", "0"))
TEST_IMAGE_LIMIT = int(os.getenv("MARCH1_TEST_IMAGE_LIMIT", "0"))

# CNN training grid
CNN_GRID = [
    {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "epochs": 14},
    {"lr": 7e-4, "weight_decay": 1e-4, "batch_size": 64, "epochs": 16},
    {"lr": 5e-4, "weight_decay": 5e-5, "batch_size": 96, "epochs": 18},
]


# -------------------- MODEL --------------------
class DropletCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.20),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.net(x).view(x.size(0), -1)
        return self.fc(x)


class PatchDataset(Dataset):
    def __init__(self, samples, augment=True):
        self.samples = samples
        self.augment = augment
        self.transform = T.Compose([
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.RandomRotation(12),
            T.ColorJitter(brightness=0.20, contrast=0.20),
            T.GaussianBlur(3, sigma=(0.1, 1.2)),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        x = torch.tensor(img).permute(2, 0, 1).float() / 255.0
        if self.augment:
            x = self.transform(x)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


# -------------------- UTILS --------------------
def thermal(gray):
    g = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


def preprocess(gray):
    h, w = gray.shape
    return gray[150:h - 150, 100:w - 100]


def equiv_diameter(area_px):
    return 2.0 * math.sqrt(max(area_px, 1e-9) / math.pi)


def d32(d):
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return np.nan
    denom = np.sum(d ** 2)
    return np.sum(d ** 3) / denom if denom > 0 else np.nan


def contour_circularity(cnt):
    area = cv2.contourArea(cnt)
    per = cv2.arcLength(cnt, True)
    if per <= 1e-6:
        return 0.0
    return float(4.0 * math.pi * area / (per * per))


def f1_score_binary(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall + 1e-12)


def binary_stats(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1


def contour_geometry_features(cnt):
    area = float(cv2.contourArea(cnt))
    x, y, w, h = cv2.boundingRect(cnt)
    rect_area = float(max(w * h, 1))
    extent = area / rect_area
    hull = cv2.convexHull(cnt)
    hull_area = float(max(cv2.contourArea(hull), 1e-9))
    solidity = area / hull_area
    aspect = float(max(w, h) / max(min(w, h), 1))
    circularity = contour_circularity(cnt)
    return {
        "area": area,
        "extent": extent,
        "solidity": solidity,
        "aspect_ratio": aspect,
        "circularity": circularity,
    }


def geometric_quality_score(circularity, solidity, extent, aspect_ratio):
    circ_score = min(1.0, max(0.0, circularity / 0.90))
    sol_score = min(1.0, max(0.0, solidity / 0.95))
    ext_score = 1.0 - min(1.0, abs(extent - 0.75) / 0.75)
    asp_pen = abs(math.log(max(aspect_ratio, 1e-6)))
    asp_score = 1.0 - min(1.0, asp_pen / 1.5)
    return float(0.35 * circ_score + 0.25 * sol_score + 0.20 * ext_score + 0.20 * asp_score)


def mask_geometry_features(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {
            "circularity": 0.0,
            "solidity": 0.0,
            "extent": 0.0,
            "aspect_ratio": 99.0,
            "geom_quality": 0.0,
        }
    cnt = max(cnts, key=cv2.contourArea)
    feats = contour_geometry_features(cnt)
    feats["geom_quality"] = geometric_quality_score(
        feats["circularity"], feats["solidity"], feats["extent"], feats["aspect_ratio"]
    )
    return feats


def mask_iou(mask_a, mask_b):
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / max(union, 1))


def suppress_duplicate_candidates(candidates, iou_thr):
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


def extract_tight_crop_and_masked(image_bgr, mask):
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None, None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    crop = image_bgr[y1:y2 + 1, x1:x2 + 1]
    local_mask = mask[y1:y2 + 1, x1:x2 + 1].astype(bool)
    if crop.size == 0:
        return None, None
    masked = crop.copy()
    masked[~local_mask] = 0
    return crop, masked


def extract_patch(image_bgr, mask):
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    patch = image_bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)


def run_sam(processor, thermal_bgr, prompt="water droplet"):
    pil = ImageOps.autocontrast(Image.fromarray(cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2RGB)))
    with torch.no_grad():
        state = processor.set_image(pil)
        out = processor.set_text_prompt(prompt, state)
    masks = out.get("masks", [])
    scores = out.get("scores", [1.0] * len(masks))
    return masks, scores


def cnn_predict_with_tta(model, ten):
    # Lightweight TTA reduces flip-sensitive false positives.
    variants = [
        ten,
        torch.flip(ten, dims=[3]),  # horizontal
        torch.flip(ten, dims=[2]),  # vertical
    ]
    probs = []
    with torch.no_grad():
        for v in variants:
            p = float(torch.softmax(model(v), dim=1)[0, 1].item())
            probs.append(p)
    return float(np.mean(probs))


def build_candidate_mask(gray_crop, min_area, max_area, min_circ):
    cands = geometric_candidates(gray_crop, min_area, max_area, min_circ)
    cmask = np.zeros(gray_crop.shape, dtype=np.uint8)
    if cands:
        cv2.drawContours(cmask, cands, contourIdx=-1, color=1, thickness=-1)
    return cmask, cands


def overlap_ratio(mask, candidate_mask):
    mask_bool = mask.astype(bool)
    denom = int(mask_bool.sum())
    if denom == 0:
        return 0.0
    inter = int(np.logical_and(mask_bool, candidate_mask.astype(bool)).sum())
    return inter / max(denom, 1)


def geometric_candidates(gray_crop, min_area, max_area, min_circ):
    blur = cv2.GaussianBlur(gray_crop, (3, 3), 0)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        circ = contour_circularity(cnt)
        if circ < min_circ:
            continue
        out.append(cnt)
    return out


# -------------------- PIPELINE --------------------
def choose_geometry_params(classes, sam_processor):
    rows = []
    class_dirs = [c for c in classes if c.is_dir()]
    for min_area in CANDIDATE_GRID["min_area"]:
        for min_circ in CANDIDATE_GRID["min_circularity"]:
            for sam_score in CANDIDATE_GRID["sam_score"]:
                det_total = 0
                img_count = 0
                for cls in class_dirs:
                    imgs = sorted(cls.glob("*.*"))[:MAX_TUNING_IMAGES_PER_CLASS]
                    for p in imgs:
                        g = cv2.imread(str(p), 0)
                        if g is None:
                            continue
                        g = preprocess(g)
                        t = thermal(g)
                        c_mask, cands = build_candidate_mask(
                            g, min_area, CANDIDATE_GRID["max_area"][0], min_circ
                        )
                        masks, scores = run_sam(sam_processor, t)
                        keep = 0
                        overlap_ok = 0
                        for m, s in zip(masks, scores):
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
                # Favor parameter sets that keep more masks while maintaining overlap with geometric candidates.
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
    samples = []
    class_dirs = [c for c in classes if c.is_dir()]

    for cls in class_dirs:
        imgs = sorted(cls.glob("*.*"))[:MAX_TRAIN_PATCHES_PER_CLASS // 6]
        if TEST_IMAGE_LIMIT > 0:
            imgs = imgs[:TEST_IMAGE_LIMIT]
        for p in tqdm(imgs, desc=f"Extract {cls.name}"):
            g = cv2.imread(str(p), 0)
            if g is None:
                continue
            g = preprocess(g)
            t = thermal(g)
            c_mask, cands = build_candidate_mask(
                g, geom["min_area"], CANDIDATE_GRID["max_area"][0], geom["min_circularity"]
            )

            # Positives from SAM masks
            masks, scores = run_sam(sam_processor, t)
            pairs = sorted(zip(masks, scores), key=lambda x: float(x[1]), reverse=True)[:MAX_SAM_CANDIDATES_PER_IMAGE]
            for m, s in pairs:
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

            # Negatives from geometric non-overlap candidates
            for cnt in cands[:8]:
                gf = contour_geometry_features(cnt)
                if (
                    gf["circularity"] >= 0.55
                    and gf["solidity"] >= MIN_SOLIDITY
                    and gf["aspect_ratio"] <= 1.8
                ):
                    # Avoid likely true droplets as negatives.
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 4 or h < 4:
                    continue
                patch = t[y:y + h, x:x + w]
                if patch.size == 0:
                    continue
                samples.append((cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE)), 0))

    random.shuffle(samples)
    # Class balancing: avoid collapse to one class during CNN training
    pos = [s for s in samples if s[1] == 1]
    neg = [s for s in samples if s[1] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return samples
    k = min(len(pos), len(neg))
    balanced = random.sample(pos, k) + random.sample(neg, k)
    random.shuffle(balanced)
    return balanced


def train_and_tune_cnn(samples, out_dir):
    if len(samples) < 20:
        raise RuntimeError(f"Not enough training patches: {len(samples)}")

    history = []
    best_score = -1.0
    best_cfg = None
    best_state = None

    if len(samples) < 100:
        # Low-data fallback for quick test runs.
        cfg = {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": min(32, len(samples)), "epochs": 8}
        ds = PatchDataset(samples, augment=True)
        n_train = max(1, int(0.8 * len(ds)))
        n_val = max(1, len(ds) - n_train)
        if n_train + n_val > len(ds):
            n_train = len(ds) - 1
            n_val = 1
        train_ds, val_ds = random_split(ds, [n_train, n_val])
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

        model = DropletCNN().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        local_best = -1.0
        local_state = None
        for epoch in range(cfg["epochs"]):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    probs = torch.softmax(model(x.to(DEVICE)), dim=1)[:, 1].detach().cpu().numpy()
                    preds = (probs >= 0.5).astype(int)
                    y_true.extend(y.numpy().tolist())
                    y_pred.extend(preds.tolist())
            f1 = f1_score_binary(y_true, y_pred)
            history.append({"cfg": json.dumps(cfg), "epoch": epoch + 1, "val_f1": f1})
            if f1 > local_best:
                local_best = f1
                local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        best_score = local_best
        best_cfg = cfg
        best_state = local_state

    else:
        for cfg in CNN_GRID:
            ds = PatchDataset(samples, augment=True)
            n_train = int(0.8 * len(ds))
            n_val = len(ds) - n_train
            train_ds, val_ds = random_split(ds, [n_train, n_val])
            train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

            model = DropletCNN().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

            local_best = -1.0
            local_state = None

            for epoch in range(cfg["epochs"]):
                model.train()
                for x, y in train_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    loss = loss_fn(model(x), y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                model.eval()
                y_true, y_pred = [], []
                with torch.no_grad():
                    for x, y in val_loader:
                        x = x.to(DEVICE)
                        logits = model(x)
                        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                        preds = (probs >= 0.5).astype(int)
                        y_true.extend(y.numpy().tolist())
                        y_pred.extend(preds.tolist())
                f1 = f1_score_binary(y_true, y_pred)
                history.append({"cfg": json.dumps(cfg), "epoch": epoch + 1, "val_f1": f1})

                if f1 > local_best:
                    local_best = f1
                    local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if local_best > best_score:
                best_score = local_best
                best_cfg = cfg
                best_state = local_state

    best_model = DropletCNN().to(DEVICE)
    best_model.load_state_dict(best_state)
    best_model.eval()

    # Tune probability threshold on holdout split
    ds = PatchDataset(samples, augment=False)
    n_train = int(0.8 * len(ds))
    n_val = len(ds) - n_train
    _, val_ds = random_split(ds, [n_train, n_val])
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    y_true, y_prob = [], []
    with torch.no_grad():
        for x, y in val_loader:
            logits = best_model(x.to(DEVICE))
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            y_true.extend(y.numpy().tolist())
            y_prob.extend(probs.tolist())

    best_thr = 0.50
    best_thr_f1 = -1.0
    best_thr_precision = 0.0
    best_thr_recall = 0.0
    for thr in np.arange(0.35, 0.91, 0.05):
        y_pred = [1 if p >= thr else 0 for p in y_prob]
        precision, recall, f1 = binary_stats(y_true, y_pred)
        if precision >= CNN_MIN_PRECISION_TARGET:
            if f1 > best_thr_f1:
                best_thr_f1 = f1
                best_thr_precision = precision
                best_thr_recall = recall
                best_thr = float(thr)
        else:
            score = 0.70 * precision + 0.30 * f1
            current_score = 0.70 * best_thr_precision + 0.30 * best_thr_f1
            if best_thr_f1 < 0 or score > current_score:
                best_thr_f1 = f1
                best_thr_precision = precision
                best_thr_recall = recall
                best_thr = float(thr)

    pd.DataFrame(history).to_csv(out_dir / "cnn_tuning_history.csv", index=False)
    torch.save(best_model.state_dict(), out_dir / "droplet_cnn_best.pth")
    with open(out_dir / "cnn_selected_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_cfg": best_cfg,
                "best_val_f1": best_score,
                "best_prob_threshold": best_thr,
                "thr_f1": best_thr_f1,
                "thr_precision": best_thr_precision,
                "thr_recall": best_thr_recall,
                "precision_target": CNN_MIN_PRECISION_TARGET,
            },
            f,
            indent=2,
        )

    return best_model, best_thr


def compute_shap_threshold(model, samples, out_dir):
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
        sv = shap_values[1][0]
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

    # Convert SHAP threshold to a fast probability rule for full inference.
    for r in shap_rows:
        if r["mean_abs_shap"] >= thr:
            prob_pass_scores.append(r["cnn_prob"])
    # Keep SHAP-calibrated probability gate conservative but not overly strict.
    shap_prob_thr = float(np.percentile(prob_pass_scores, 15)) if prob_pass_scores else 0.5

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
    if len(tensors) == 0:
        return [], []
    scores = []
    maps = []
    for i in range(0, len(tensors), batch_size):
        b = torch.cat(tensors[i:i + batch_size], dim=0).to(DEVICE)
        shap_values = explainer.shap_values(b)
        sv = shap_values[1]  # [B, C, H, W]
        for j in range(sv.shape[0]):
            one = sv[j]
            # Preserve sign for signed visualizations; magnitude is derived later where needed.
            maps.append(np.mean(one, axis=0))
            scores.append(float(np.mean(np.abs(one))))
    return scores, maps


def shap_to_colormap(shap_map, signed=False):
    vals = shap_map.astype(np.float32)
    if vals.size == 0:
        return np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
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
    cmap = cv2.COLORMAP_TURBO if not signed else cv2.COLORMAP_SEISMIC if hasattr(cv2, "COLORMAP_SEISMIC") else cv2.COLORMAP_JET
    return cv2.applyColorMap(heat, cmap)


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    annotated_dir = RUN_DIR / "annotated_files"
    cnn_dir = RUN_DIR / "cnn_output"
    sam_dir = RUN_DIR / "sam3_segmented_output"
    shap_dir = RUN_DIR / "shap_output"
    droplet_crops_dir = RUN_DIR / "droplet_crops"
    rejected_crops_dir = RUN_DIR / "rejected_crops"
    results_dir = RUN_DIR / "results"
    for d in [annotated_dir, cnn_dir, sam_dir, shap_dir, droplet_crops_dir, rejected_crops_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {RUN_DIR}")
    print("Loading SAM3...")
    sam = build_sam3_image_model().to(DEVICE).eval()
    processor = Sam3Processor(
        sam,
        confidence_threshold=SAM_PROCESSOR_CONFIDENCE,
        device=DEVICE,
    )

    classes = sorted([p for p in DATASET_ROOT.iterdir() if p.is_dir()])
    if TEST_CLASS_LIMIT > 0:
        classes = classes[:TEST_CLASS_LIMIT]
    if not classes:
        raise RuntimeError(f"No class folders found in {DATASET_ROOT}")

    print("Hyperparameter tuning: geometry + SAM thresholds...")
    best_geom, geom_table = choose_geometry_params(classes, processor)
    geom_table.to_csv(results_dir / "geometry_tuning.csv", index=False)
    with open(results_dir / "selected_geometry.json", "w", encoding="utf-8") as f:
        json.dump({k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in best_geom.items() if k in ["min_area", "min_circularity", "sam_score", "mean_kept_masks"]}, f, indent=2)

    print("Building training samples and tuning CNN...")
    samples = build_training_samples(classes, processor, best_geom)
    model, prob_thr = train_and_tune_cnn(samples, cnn_dir)
    shap_thr, shap_prob_thr = compute_shap_threshold(model, samples, cnn_dir)

    print("Running final inference with SAM + CNN + SHAP filtering...")

    image_rows = []
    droplet_rows = []
    shap_rows = []
    total_shap_vis_count = 0
    bg_count = min(24, len(samples))
    if bg_count == 0:
        raise RuntimeError("No samples available for SHAP explainer background.")
    bg = torch.stack(
        [torch.tensor(s[0]).permute(2, 0, 1).float() / 255.0 for s in samples[:bg_count]]
    ).to(DEVICE)
    shap_explainer = shap.DeepExplainer(model, bg)

    shap_vis_tasks = []
    for cls in classes:
        cls_annot = annotated_dir / cls.name
        cls_sam = sam_dir / cls.name
        cls_shap = shap_dir / cls.name
        cls_crops = droplet_crops_dir / cls.name
        cls_rej = rejected_crops_dir / cls.name
        cls_annot.mkdir(exist_ok=True)
        cls_sam.mkdir(exist_ok=True)
        cls_shap.mkdir(exist_ok=True)
        cls_crops.mkdir(exist_ok=True)
        cls_rej.mkdir(exist_ok=True)
        class_shap_vis_count = 0

        imgs = sorted(cls.glob("*.*"))
        if TEST_IMAGE_LIMIT > 0:
            imgs = imgs[:TEST_IMAGE_LIMIT]
        for img_path in tqdm(imgs, desc=f"Infer {cls.name}"):
            gray = cv2.imread(str(img_path), 0)
            if gray is None:
                continue
            g = preprocess(gray)
            t = thermal(g)
            c_mask, _ = build_candidate_mask(
                g, best_geom["min_area"], CANDIDATE_GRID["max_area"][0], best_geom["min_circularity"]
            )

            masks, scores = run_sam(processor, t)
            ann = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            sam_overlay = t.copy()
            image_crop_dir = cls_crops / img_path.stem
            image_crop_dir.mkdir(exist_ok=True)
            image_rej_dir = cls_rej / img_path.stem
            if SAVE_REJECTED_DROPLETS:
                image_rej_dir.mkdir(exist_ok=True)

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
                if xs.size == 0:
                    continue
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
            decision_rows = []
            strict_thr = max(prob_thr, shap_prob_thr, FINAL_PROB_FLOOR)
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

                decision_rows.append({
                    "idx": i,
                    "keep": keep,
                    "prob": prob,
                })
                if keep == 0 and SAVE_REJECTED_DROPLETS:
                    rej_crop, rej_masked = extract_tight_crop_and_masked(t, c["mask"])
                    if rej_crop is not None:
                        cv2.imwrite(str(image_rej_dir / f"{img_path.stem}_rej_{i:03d}_crop.png"), rej_crop)
                    if rej_masked is not None:
                        cv2.imwrite(str(image_rej_dir / f"{img_path.stem}_rej_{i:03d}_masked.png"), rej_masked)

            kept_idxs = [r["idx"] for r in decision_rows if r["keep"] == 1]
            if len(kept_idxs) > MAX_FINAL_DETECTIONS_PER_IMAGE:
                kept_idxs = [r["idx"] for r in sorted(
                    [r for r in decision_rows if r["keep"] == 1],
                    key=lambda x: x["prob"],
                    reverse=True,
                )[:MAX_FINAL_DETECTIONS_PER_IMAGE]]

            # Pick uncertain kept droplets for SHAP visualizations (most informative).
            vis_budget = min(
                MAX_SHAP_HEATMAPS_PER_IMAGE,
                max(0, MAX_SHAP_VIS_PER_CLASS - class_shap_vis_count),
            )
            vis_idxs = []
            if total_shap_vis_count < MAX_TOTAL_SHAP_VIS and vis_budget > 0:
                vis_candidates = sorted(
                    kept_idxs,
                    key=lambda j: abs(candidates[j]["cnn_prob"] - shap_prob_thr),
                )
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

        # Periodic checkpoints after each class for monitoring
        if image_rows:
            pd.DataFrame(image_rows).to_csv(results_dir / "image_level_partial.csv", index=False)
        if droplet_rows:
            pd.DataFrame(droplet_rows).to_csv(results_dir / "droplet_level_partial.csv", index=False)
        if shap_rows:
            pd.DataFrame(shap_rows).to_csv(results_dir / "shap_filter_log_partial.csv", index=False)

    df_img = pd.DataFrame(image_rows)
    df_drop = pd.DataFrame(droplet_rows)
    df_shap = pd.DataFrame(shap_rows)

    # Post-pass: generate true SHAP maps for queued droplets.
    shap_vis_log = []
    if len(shap_vis_tasks) > 0:
        task_tensors = [t["ten"] for t in shap_vis_tasks]
        task_scores, task_maps = compute_shap_scores(shap_explainer, task_tensors, batch_size=8)
        for task, score, amap in zip(shap_vis_tasks, task_scores, task_maps):
            mag_map = np.abs(amap)
            hmap = shap_to_colormap(mag_map, signed=False)
            hmap_signed = shap_to_colormap(amap, signed=True)
            patch = (task["ten"][0].detach().cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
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

    df_img.to_csv(results_dir / "image_level.csv", index=False)
    df_drop.to_csv(results_dir / "droplet_level.csv", index=False)
    df_shap.to_csv(results_dir / "shap_filter_log.csv", index=False)
    if shap_vis_log:
        pd.DataFrame(shap_vis_log).to_csv(results_dir / "shap_visual_log.csv", index=False)

    class_df = df_img.groupby("class", as_index=False).agg(
        total_droplets=("n_droplets", "sum"),
        mean_SMD_px=("SMD_D32_px", "mean"),
    )
    class_df.to_csv(results_dir / "class_level.csv", index=False)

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
        "classes": int(class_df.shape[0]) if not class_df.empty else 0,
        "overall_mean_smd": float(df_img["SMD_D32_px"].mean()) if not df_img.empty else float("nan"),
    }

    with open(results_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nPipeline complete.")
    print(f"Outputs written to: {RUN_DIR}")


if __name__ == "__main__":
    main()
