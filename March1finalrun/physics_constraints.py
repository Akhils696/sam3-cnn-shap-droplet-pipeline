"""
Physics-guided constraints module.
"""

import math
import numpy as np
import pandas as pd
from config import (
    GRAVITY,
    AIR_DENSITY,
    WATER_DENSITY,
    SURFACE_TENSION_WATER,
    WATER_DYNAMIC_VISCOSITY,
    PIXEL_TO_METER,
    NOZZLE_RADIUS_M,
    MIN_REFERENCE_VELOCITY,
    RPM_TO_VELOCITY_DIVISOR,
)


def weber_number(velocity, diameter, density=WATER_DENSITY, surface_tension=SURFACE_TENSION_WATER):
    """Calculate Weber number."""
    return (density * velocity ** 2 * diameter) / surface_tension


def reynolds_number(velocity, diameter, density=WATER_DENSITY, viscosity=1e-3):
    """Calculate Reynolds number."""
    return (density * velocity * diameter) / viscosity


def ohnesorge_number(diameter, density=WATER_DENSITY, viscosity=WATER_DYNAMIC_VISCOSITY, surface_tension=SURFACE_TENSION_WATER):
    """Calculate Ohnesorge number."""
    return viscosity / math.sqrt(max(density * surface_tension * diameter, 1e-12))


def centrifugal_breakup_score(rpm, diameter, density=WATER_DENSITY):
    """Calculate centrifugal breakup score."""
    omega = rpm * 2 * math.pi / 60  # rad/s
    centrifugal_force = density * omega ** 2 * (diameter / 2)
    return centrifugal_force / (density * GRAVITY * diameter)  # Dimensionless


def centrifugal_weber_number(rpm, radius, diameter, density=WATER_DENSITY, surface_tension=SURFACE_TENSION_WATER):
    """Calculate centrifugal Weber number."""
    omega = rpm * 2 * math.pi / 60  # rad/s
    return (density * (omega ** 2) * (radius ** 2) * diameter) / surface_tension


def physics_validity_filter(weber, reynolds, breakup_score, thresholds=None):
    """Filter based on physics constraints."""
    if thresholds is None:
        thresholds = {"weber_max": 10, "reynolds_min": 100, "breakup_max": 1.0}
    valid = (
        weber < thresholds["weber_max"] and
        reynolds > thresholds["reynolds_min"] and
        breakup_score < thresholds["breakup_max"]
    )
    return valid


def operating_velocity_from_condition(rpm, pressure=None, min_velocity=MIN_REFERENCE_VELOCITY, rpm_divisor=RPM_TO_VELOCITY_DIVISOR):
    """Derive a reproducible reference velocity from the operating condition."""
    rpm = float(rpm)
    pressure = 0.0 if pressure is None or (isinstance(pressure, float) and np.isnan(pressure)) else float(pressure)
    velocity = max(min_velocity, rpm / max(rpm_divisor, 1e-9))
    if pressure > 0:
        velocity *= 1.0 + 0.02 * max(pressure - 1.0, 0.0)
    return float(velocity)


def extract_physics_descriptors(df_droplet, df_image, save_path, pixel_to_meter=PIXEL_TO_METER, nozzle_radius_m=NOZZLE_RADIUS_M):
    """Compute per-image physics descriptors from detected droplets and operating conditions."""
    columns = [
        "class",
        "image",
        "class_id",
        "pressure",
        "rpm",
        "droplet_density",
        "SMD_D32_px",
        "mean_diameter_px",
        "mean_diameter_m",
        "velocity_m_s",
        "omega_rad_s",
        "Re",
        "We",
        "Oh",
        "We_c",
        "breakup_score",
        "breakup_valid",
    ]
    if df_image.empty:
        out = pd.DataFrame(columns=columns)
        out.to_csv(save_path, index=False)
        return out

    if df_droplet.empty:
        out = df_image.copy()
        out["mean_diameter_px"] = np.nan
    else:
        droplet_stats = df_droplet.groupby(["class", "image"], as_index=False).agg(
            mean_diameter_px=("diameter_px", "mean"),
        )
        out = pd.merge(df_image, droplet_stats, on=["class", "image"], how="left")

    if "class_id" not in out.columns:
        out["class_id"] = out["class"].str.extract(r"(\d+)").astype(int)
    if "pressure" not in out.columns:
        out["pressure"] = 1.0 + ((out["class_id"] - 1) // 6).astype(float)
    if "rpm" not in out.columns:
        out["rpm"] = 1000.0 + ((out["class_id"] - 1) % 6).astype(float) * 400.0
    if "n_droplets" in out.columns:
        out["droplet_density"] = out["n_droplets"].astype(float)
    else:
        out["droplet_density"] = 0.0

    out["mean_diameter_px"] = out["mean_diameter_px"].fillna(out["SMD_D32_px"]).fillna(0.0)
    out["mean_diameter_m"] = out["mean_diameter_px"].astype(float) * float(pixel_to_meter)
    out["velocity_m_s"] = [
        operating_velocity_from_condition(rpm=rpm, pressure=pressure)
        for rpm, pressure in zip(out["rpm"], out["pressure"])
    ]
    out["omega_rad_s"] = out["rpm"].astype(float) * (2.0 * math.pi / 60.0)
    out["Re"] = [
        reynolds_number(v, d, WATER_DENSITY, WATER_DYNAMIC_VISCOSITY)
        for v, d in zip(out["velocity_m_s"], out["mean_diameter_m"])
    ]
    out["We"] = [
        weber_number(v, d, WATER_DENSITY, SURFACE_TENSION_WATER)
        for v, d in zip(out["velocity_m_s"], out["mean_diameter_m"])
    ]
    out["Oh"] = [
        ohnesorge_number(d, WATER_DENSITY, WATER_DYNAMIC_VISCOSITY, SURFACE_TENSION_WATER)
        for d in out["mean_diameter_m"]
    ]
    out["We_c"] = [
        centrifugal_weber_number(rpm, nozzle_radius_m, d, WATER_DENSITY, SURFACE_TENSION_WATER)
        for rpm, d in zip(out["rpm"], out["mean_diameter_m"])
    ]
    out["breakup_score"] = [
        centrifugal_breakup_score(rpm, d, WATER_DENSITY)
        for rpm, d in zip(out["rpm"], out["mean_diameter_m"])
    ]
    out["breakup_valid"] = [
        int(
            physics_validity_filter(
                weber=we,
                reynolds=re,
                breakup_score=bs,
                thresholds={"weber_max": 22, "reynolds_min": 25, "breakup_max": 3000},
            )
        )
        for we, re, bs in zip(out["We"], out["Re"], out["breakup_score"])
    ]
    out = out[columns]
    out.to_csv(save_path, index=False)
    return out
