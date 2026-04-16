"""
Preprocessing utilities.
"""

import cv2
import numpy as np


def thermal(gray):
    """Convert grayscale to thermal colormap."""
    g = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


def preprocess(gray):
    """Crop the image to remove borders."""
    h, w = gray.shape
    return gray[150:h - 150, 100:w - 100]


def equiv_diameter(area_px):
    """Calculate equivalent diameter from area."""
    return 2.0 * np.sqrt(max(area_px, 1e-9) / np.pi)


def d32(d):
    """Calculate D32 (Sauter mean diameter)."""
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return np.nan
    denom = np.sum(d ** 2)
    return np.sum(d ** 3) / denom if denom > 0 else np.nan


def contour_circularity(cnt):
    """Calculate circularity of a contour."""
    area = cv2.contourArea(cnt)
    per = cv2.arcLength(cnt, True)
    if per <= 1e-6:
        return 0.0
    return float(4.0 * np.pi * area / (per * per))


def geometric_candidates(gray_crop, min_area, max_area, min_circ):
    """Find geometric candidates in the image."""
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


def build_candidate_mask(gray_crop, min_area, max_area, min_circ):
    """Build candidate mask from geometric candidates."""
    cands = geometric_candidates(gray_crop, min_area, max_area, min_circ)
    cmask = np.zeros(gray_crop.shape, dtype=np.uint8)
    if cands:
        cv2.drawContours(cmask, cands, contourIdx=-1, color=1, thickness=-1)
    return cmask, cands


def contour_geometry_features(cnt):
    """Extract geometry features from contour."""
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
    """Calculate geometric quality score."""
    circ_score = min(1.0, max(0.0, circularity / 0.90))
    sol_score = min(1.0, max(0.0, solidity / 0.95))
    ext_score = 1.0 - min(1.0, abs(extent - 0.75) / 0.75)
    asp_pen = abs(np.log(max(aspect_ratio, 1e-6)))
    asp_score = 1.0 - min(1.0, asp_pen / 1.5)
    return float(0.35 * circ_score + 0.25 * sol_score + 0.20 * ext_score + 0.20 * asp_score)


def mask_geometry_features(mask):
    """Extract geometry features from mask."""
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


def extract_patch(image_bgr, mask):
    """Extract 64x64 patch from image using mask."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    patch = image_bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)


def extract_tight_crop_and_masked(image_bgr, mask):
    """Extract tight crop and masked version."""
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


def save_exact_boundary_png(image_bgr, mask, save_path):
    """Save exact SAM3 boundary as transparent PNG."""
    # Convert to RGBA
    rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGBA)
    # Set alpha channel from mask
    rgba[:, :, 3] = (mask * 255).astype(np.uint8)
    # Save as PNG
    cv2.imwrite(str(save_path), rgba)
