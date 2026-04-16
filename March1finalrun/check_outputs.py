#!/usr/bin/env python3
from config import RUN_DIR
import os

print(f'RUN_DIR: {RUN_DIR}')

output_dirs = [
    "annotated_files",
    "cnn_output",
    "sam3_segmented_output",
    "shap_output",
    "gradcam_output",
    "droplet_crops",
    "exact_boundary_png",
    "results",
    "predictive_output",
    "rejected_crops"
]

total_files = 0
for dir_name in output_dirs:
    dir_path = RUN_DIR / dir_name
    if dir_path.exists():
        files = list(dir_path.glob("*"))
        total_files += len(files)
        status = "✓" if files else "✗"
        print(f"{status} {dir_name}: {len(files)} items")
        if files and len(files) <= 3:
            for f in files:
                print(f"    - {f.name}")
    else:
        print(f"✗ {dir_name}: NOT FOUND")

print(f"\nTotal items: {total_files}")
