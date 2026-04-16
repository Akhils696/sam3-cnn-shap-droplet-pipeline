"""
Dataset handling module.
"""

from pathlib import Path
import cv2
from config import DATASET_ROOT, TEST_CLASS_LIMIT, TEST_IMAGE_LIMIT


def load_dataset_classes():
    """Load and filter dataset classes."""
    classes = sorted([p for p in DATASET_ROOT.iterdir() if p.is_dir()])
    if TEST_CLASS_LIMIT > 0:
        classes = classes[:TEST_CLASS_LIMIT]
    if not classes:
        raise RuntimeError(f"No class folders found in {DATASET_ROOT}")
    return classes


def load_class_images(cls_path):
    """Load images for a given class."""
    imgs = sorted(cls_path.glob("*.*"))
    if TEST_IMAGE_LIMIT > 0:
        imgs = imgs[:TEST_IMAGE_LIMIT]
    return imgs


def load_image(img_path):
    """Load a grayscale image."""
    gray = cv2.imread(str(img_path), 0)
    if gray is None:
        return None
    return gray
