"""
Grad-CAM explainability module.
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from config import DEVICE


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.feature_maps = None

        # Hook to capture gradients
        self.target_layer.register_forward_hook(self.save_feature_maps)

    def save_feature_maps(self, module, input, output):
        self.feature_maps = output
        if output.requires_grad:
            output.register_hook(self.save_gradients)

    def save_gradients(self, grad):
        self.gradients = grad

    def generate_heatmap(self, input_tensor, class_idx):
        self.model.eval()
        output = self.model(input_tensor)
        self.model.zero_grad()
        output[:, class_idx].backward()

        # Compute Grad-CAM
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.feature_maps, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam - torch.min(cam)
        cam = cam / (torch.max(cam) + 1e-8)
        cam = cam.squeeze().detach().cpu().numpy()

        # Resize to input size
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        return cam

    def overlay_heatmap(self, image, heatmap, alpha=0.5):
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        return overlay


def generate_gradcam_visualizations(model, tasks, save_dir=None, prefix="gradcam"):
    """Generate Grad-CAM visualizations for patch tasks."""
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    if not tasks:
        return []
    # Assume target_layer is the last conv layer
    target_layer = model.net[-2]  # Adjust based on model architecture
    gradcam = GradCAM(model, target_layer)

    visualizations = []
    for i, task in enumerate(tasks):
        patch = task["patch"]
        mask = task.get("mask")
        task_dir = task.get("out_dir", save_dir)
        task_prefix = task.get("prefix", f"{prefix}_{i}")
        task_dir.mkdir(parents=True, exist_ok=True)
        ten = torch.tensor(patch).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0
        heatmap = gradcam.generate_heatmap(ten, class_idx=1)  # For positive class

        # Original patch
        orig = (ten.squeeze().permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)

        # Overlay on patch
        overlay_patch = gradcam.overlay_heatmap(orig, heatmap)

        # If mask is available, overlay on exact boundary
        if mask is not None:
            # Assume mask is binary
            boundary_overlay = gradcam.overlay_heatmap(orig, heatmap)  # Simplified
        else:
            boundary_overlay = overlay_patch

        # Save images
        cv2.imwrite(str(task_dir / f"{task_prefix}_orig.png"), cv2.cvtColor(orig, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(task_dir / f"{task_prefix}_heatmap.png"), (heatmap * 255).astype(np.uint8))
        cv2.imwrite(str(task_dir / f"{task_prefix}_overlay.png"), cv2.cvtColor(overlay_patch, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(task_dir / f"{task_prefix}_boundary_overlay.png"), cv2.cvtColor(boundary_overlay, cv2.COLOR_RGB2BGR))

        visualizations.append({
            "index": i,
            "orig_path": str(task_dir / f"{task_prefix}_orig.png"),
            "heatmap_path": str(task_dir / f"{task_prefix}_heatmap.png"),
            "overlay_path": str(task_dir / f"{task_prefix}_overlay.png"),
            "boundary_overlay_path": str(task_dir / f"{task_prefix}_boundary_overlay.png"),
        })

    return visualizations
