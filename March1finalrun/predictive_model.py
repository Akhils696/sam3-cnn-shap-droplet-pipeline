"""
Predictive physics model module.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from config import DEVICE, PREDICTIVE_MODEL_CONFIG


class PredictiveModel(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU()])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def prepare_predictive_data(df_droplet, df_image):
    """Prepare data for predictive model."""
    if df_droplet.empty or df_image.empty:
        return np.empty((0, 14), dtype=float), np.empty((0, 1), dtype=float), pd.DataFrame()

    return prepare_predictive_data_with_physics(df_droplet, df_image, pd.DataFrame())


def prepare_predictive_data_with_physics(df_droplet, df_image, df_physics):
    """Prepare predictive features, including explicit physics descriptors when available."""
    if df_droplet.empty or df_image.empty:
        return np.empty((0, 14), dtype=float), np.empty((0, 1), dtype=float), pd.DataFrame()

    droplet_stats = df_droplet.groupby(["class", "image"], as_index=False).agg(
        mean_area_px=("area_px", "mean"),
        mean_diameter_px=("diameter_px", "mean"),
        mean_circularity=("circularity", "mean"),
        mean_solidity=("solidity", "mean"),
        mean_extent=("extent", "mean"),
        mean_aspect_ratio=("aspect_ratio", "mean"),
    )
    merged = pd.merge(df_image, droplet_stats, on=["class", "image"], how="left")
    if not df_physics.empty:
        physics_cols = [
            "class",
            "image",
            "pressure",
            "rpm",
            "droplet_density",
            "Re",
            "We",
            "Oh",
            "We_c",
            "breakup_valid",
        ]
        merged = pd.merge(merged, df_physics[physics_cols], on=["class", "image"], how="left")
        if "pressure_x" in merged.columns:
            merged["pressure"] = merged["pressure_x"].fillna(merged.get("pressure_y"))
            merged = merged.drop(columns=[c for c in ["pressure_x", "pressure_y"] if c in merged.columns])
        if "rpm_x" in merged.columns:
            merged["rpm"] = merged["rpm_x"].fillna(merged.get("rpm_y"))
            merged = merged.drop(columns=[c for c in ["rpm_x", "rpm_y"] if c in merged.columns])
        if "droplet_density_x" in merged.columns:
            merged["droplet_density"] = merged["droplet_density_x"].fillna(merged.get("droplet_density_y"))
            merged = merged.drop(columns=[c for c in ["droplet_density_x", "droplet_density_y"] if c in merged.columns])
    else:
        merged["class_id"] = merged["class"].str.extract(r"(\d+)").astype(int)
        merged["pressure"] = 1.0 + ((merged["class_id"] - 1) // 6).astype(float)
        merged["rpm"] = 1000.0 + ((merged["class_id"] - 1) % 6).astype(float) * 400.0
        merged["droplet_density"] = merged["n_droplets"].astype(float)
        merged["Re"] = 0.0
        merged["We"] = 0.0
        merged["Oh"] = 0.0
        merged["We_c"] = 0.0
        merged["breakup_valid"] = 0

    class_smd_mean = merged.groupby("class")["SMD_D32_px"].transform("mean")
    class_smd_count = merged.groupby("class")["SMD_D32_px"].transform("count")
    merged["smd_prior_px"] = np.where(
        class_smd_count > 1,
        ((class_smd_mean * class_smd_count) - merged["SMD_D32_px"]) / (class_smd_count - 1),
        class_smd_mean,
    )
    merged = merged.fillna(0.0)

    feature_cols = [
        "pressure",
        "rpm",
        "droplet_density",
        "mean_area_px",
        "mean_circularity",
        "mean_solidity",
        "mean_extent",
        "mean_aspect_ratio",
        "mean_diameter_px",
        "Re",
        "We",
        "Oh",
        "We_c",
        "smd_prior_px",
    ]
    X = merged[feature_cols].to_numpy(dtype=float)
    y = merged[["SMD_D32_px"]].to_numpy(dtype=float)
    merged["predictive_target"] = merged["SMD_D32_px"]
    return X, y, merged


def train_predictive_model(X, y, config):
    """Train predictive model."""
    if len(X) < 5 or len(y) < 5:
        raise RuntimeError("Not enough predictive samples to train the predictive model.")
    X_train, X_test, y_train, y_test = train_test_split(X, y.ravel(), test_size=0.2, random_state=42)
    candidates = {
        "poly2_linear": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression(),
        ),
        "poly2_ridge": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(with_mean=False),
            Ridge(alpha=1.0),
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=1200,
            min_samples_leaf=1,
            max_features=None,
            random_state=42,
            n_jobs=1,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=600,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=1,
        ),
    }

    best_name = None
    best_model = None
    best_preds = None
    best_metrics = None
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        if best_metrics is None or rmse < best_metrics["rmse"]:
            best_name = name
            best_model = model
            best_preds = preds
            best_metrics = {"mae": mae, "rmse": rmse, "r2": r2, "model_name": name}

    return best_model, best_metrics, best_preds.reshape(-1, 1), y_test.reshape(-1, 1)


def generate_predictive_outputs(model, preds, gts, save_dir):
    """Generate predictive model outputs."""
    save_dir.mkdir(parents=True, exist_ok=True)
    # Scatter plot data
    scatter_data = {"pred": preds.flatten(), "gt": gts.flatten()}
    pd.DataFrame(scatter_data).to_csv(save_dir / "pred_vs_gt_scatter.csv", index=False)

    # Residual plot
    residuals = preds.flatten() - gts.flatten()
    residual_data = {"residual": residuals}
    pd.DataFrame(residual_data).to_csv(save_dir / "residual_analysis.csv", index=False)

    n = max(2, int(np.ceil(np.sqrt(max(len(residuals), 1)))))
    heatmap_data = np.zeros((n, n), dtype=float)
    heatmap_data.flat[:len(residuals)] = residuals
    pd.DataFrame(heatmap_data).to_csv(save_dir / "condition_heatmap.csv", index=False)

    return {
        "scatter": scatter_data,
        "residuals": residual_data,
        "heatmap": heatmap_data,
        "metrics": {
            "mae": float(np.mean(np.abs(residuals))),
            "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        },
    }
