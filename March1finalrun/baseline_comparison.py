"""
Baseline comparison module.
"""

import numpy as np
from segmentation import mask_iou


def dice_coefficient(mask_a, mask_b):
    """Calculate Dice coefficient."""
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = np.logical_and(a, b).sum()
    return 2 * inter / (a.sum() + b.sum() + 1e-12)


def compare_opencv_vs_sam3(opencv_masks, sam3_masks):
    """Compare OpenCV vs SAM3 segmentation."""
    ious = []
    dices = []
    for o, s in zip(opencv_masks, sam3_masks):
        ious.append(mask_iou(o, s))
        dices.append(dice_coefficient(o, s))
    return {
        "mean_iou": np.mean(ious),
        "mean_dice": np.mean(dices),
        "iou_std": np.std(ious),
        "dice_std": np.std(dices),
    }


def compare_hybrid_vs_unet(hybrid_preds, unet_preds):
    """Compare hybrid vs U-Net predictions."""
    # Assuming binary predictions
    accuracies = []
    for h, u in zip(hybrid_preds, unet_preds):
        acc = np.mean(h == u)
        accuracies.append(acc)
    return {
        "mean_accuracy": np.mean(accuracies),
        "accuracy_std": np.std(accuracies),
    }


def compare_with_physics_constraints(predictions, physics_valid):
    """Compare predictions with physics constraints."""
    valid_preds = [p for p, v in zip(predictions, physics_valid) if v]
    invalid_preds = [p for p, v in zip(predictions, physics_valid) if not v]
    return {
        "valid_mean": np.mean(valid_preds) if valid_preds else 0,
        "invalid_mean": np.mean(invalid_preds) if invalid_preds else 0,
        "improvement": np.mean(valid_preds) - np.mean(invalid_preds) if valid_preds and invalid_preds else 0,
    }


def separation_score(preds, gts):
    """Calculate separation score (custom metric)."""
    # Example: Mean absolute difference
    return np.mean(np.abs(np.array(preds) - np.array(gts)))


def residual_mae(preds, gts):
    """Mean Absolute Error."""
    return np.mean(np.abs(np.array(preds) - np.array(gts)))


def rmse(preds, gts):
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((np.array(preds) - np.array(gts)) ** 2))
