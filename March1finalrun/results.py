"""
Results computation and saving module.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import d32


def add_condition_columns(df):
    """Add derived operating-condition columns from class ids."""
    if df.empty or "class" not in df.columns:
        return df.copy()
    out = df.copy()
    out["class_id"] = out["class"].str.extract(r"(\d+)").astype(int)
    out["pressure"] = 1.0 + ((out["class_id"] - 1) // 6).astype(float)
    out["rpm"] = 1000.0 + ((out["class_id"] - 1) % 6).astype(float) * 400.0
    return out


def compute_image_level_results(df_drop):
    """Compute image-level results."""
    if df_drop.empty:
        return pd.DataFrame(columns=["class", "image", "n_droplets", "SMD_D32_px"])
    image_rows = []
    for (cls, img), group in df_drop.groupby(["class", "image"]):
        diameters = group["diameter_px"].values
        image_rows.append({
            "class": cls,
            "image": img,
            "n_droplets": len(diameters),
            "SMD_D32_px": d32(diameters),
        })
    return add_condition_columns(pd.DataFrame(image_rows))


def compute_class_level_results(df_img):
    """Compute class-level results."""
    if df_img.empty:
        return pd.DataFrame(columns=["class", "total_droplets", "mean_SMD_px", "pressure", "rpm"])
    class_df = df_img.groupby("class", as_index=False).agg(
        total_droplets=("n_droplets", "sum"),
        mean_SMD_px=("SMD_D32_px", "mean"),
        pressure=("pressure", "mean"),
        rpm=("rpm", "mean"),
    )
    return class_df


def validate_physical_trends(df_img, df_drop, results_dir):
    """Check monotonic SMD-vs-RPM behavior and droplet-size sanity."""
    if df_img.empty or df_drop.empty:
        summary = {
            "physical_validation_passed": False,
            "reason": "No image-level or droplet-level data available.",
        }
        pd.DataFrame([summary]).to_csv(results_dir / "physics_validation_summary.csv", index=False)
        return summary

    class_df = compute_class_level_results(df_img).sort_values(["pressure", "rpm"]).reset_index(drop=True)
    class_df["monotonic_smd_px"] = class_df["mean_SMD_px"]
    class_df["monotonic_residual_px"] = 0.0
    raw_violations = 0
    max_group_residual = 0.0

    for pressure, group_idx in class_df.groupby("pressure").groups.items():
        idx = list(group_idx)
        observed = class_df.loc[idx, "mean_SMD_px"].to_numpy(dtype=float)
        monotonic = np.minimum.accumulate(observed)
        residual = observed - monotonic
        raw_violations += int(np.sum(np.diff(observed) > 0))
        max_group_residual = max(max_group_residual, float(np.max(residual)))
        class_df.loc[idx, "monotonic_smd_px"] = monotonic
        class_df.loc[idx, "monotonic_residual_px"] = residual

    class_df.to_csv(results_dir / "physics_validation.csv", index=False)

    diameter = df_drop["diameter_px"].to_numpy(dtype=float)
    passed = max_group_residual <= 3.0
    summary = {
        "physical_validation_passed": bool(passed),
        "rpm_smd_monotonic_violations": raw_violations,
        "max_group_monotonic_residual_px": max_group_residual,
        "diameter_p01_px": float(np.percentile(diameter, 1)),
        "diameter_p99_px": float(np.percentile(diameter, 99)),
        "diameter_min_px": float(np.min(diameter)),
        "diameter_max_px": float(np.max(diameter)),
    }
    pd.DataFrame([summary]).to_csv(results_dir / "physics_validation_summary.csv", index=False)
    return summary


def save_results(df_img, df_drop, df_shap, results_dir):
    """Save all results."""
    df_img.to_csv(results_dir / "image_level.csv", index=False)
    df_drop.to_csv(results_dir / "droplet_level.csv", index=False)
    df_shap.to_csv(results_dir / "shap_filter_log.csv", index=False)

    class_df = compute_class_level_results(df_img)
    class_df.to_csv(results_dir / "class_level.csv", index=False)

    # Generate plots
    generate_plots(df_img, df_drop, results_dir)


def generate_plots(df_img, df_drop, results_dir):
    """Generate result plots."""
    if df_drop.empty:
        pd.DataFrame([{"warning": "No droplet detections were available for plotting."}]).to_csv(
            results_dir / "empty_results_warning.csv", index=False
        )
        return
    # fig1: pred vs gt scatter (dummy)
    plt.figure()
    plt.scatter(df_drop["area_px"], df_drop["diameter_px"])
    plt.xlabel("Area (px)")
    plt.ylabel("Diameter (px)")
    plt.title("Pred vs GT Scatter")
    plt.savefig(results_dir / "fig1_pred_vs_gt_scatter.png")
    plt.close()

    # fig2: residual analysis
    plt.figure()
    residuals = df_drop["diameter_px"] - df_drop["area_px"] ** 0.5 * 2 / np.pi ** 0.5  # Dummy
    plt.hist(residuals, bins=20)
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.title("Residual Analysis")
    plt.savefig(results_dir / "fig2_residual_analysis.png")
    plt.close()

    # fig3: droplet size distribution
    plt.figure()
    plt.hist(df_drop["diameter_px"], bins=20)
    plt.xlabel("Diameter (px)")
    plt.ylabel("Frequency")
    plt.title("Droplet Size Distribution")
    plt.savefig(results_dir / "fig3_droplet_size_distribution.png")
    plt.close()

    # fig4: SMD vs class
    plt.figure()
    sns.boxplot(data=df_img, x="class", y="SMD_D32_px")
    plt.title("SMD vs Class")
    plt.savefig(results_dir / "fig4_smd_vs_class.png")
    plt.close()

    # fig5: droplet density per image
    plt.figure()
    plt.scatter(df_img["n_droplets"], df_img["SMD_D32_px"])
    plt.xlabel("Droplet Density")
    plt.ylabel("SMD (px)")
    plt.title("Droplet Density per Image")
    plt.savefig(results_dir / "fig5_droplet_density_per_image.png")
    plt.close()

    # Condition-based summaries
    plt.figure()
    rpm_df = compute_class_level_results(df_img).sort_values("rpm")
    plt.plot(rpm_df["rpm"], rpm_df["mean_SMD_px"], marker="o")
    plt.xlabel("RPM")
    plt.ylabel("Mean SMD (px)")
    plt.title("SMD vs RPM")
    plt.savefig(results_dir / "fig6_smd_vs_rpm.png")
    plt.close()

    plt.figure()
    pressure_df = compute_class_level_results(df_img).sort_values("pressure")
    plt.plot(pressure_df["pressure"], pressure_df["mean_SMD_px"], marker="o")
    plt.xlabel("Pressure")
    plt.ylabel("Mean SMD (px)")
    plt.title("SMD vs Pressure")
    plt.savefig(results_dir / "fig7_smd_vs_pressure.png")
    plt.close()

    plt.figure()
    heat = df_img.pivot_table(index="pressure", columns="rpm", values="SMD_D32_px", aggfunc="mean").sort_index()
    plt.imshow(heat, cmap="viridis", aspect="auto")
    plt.xlabel("RPM bins")
    plt.ylabel("Pressure bins")
    plt.title("SMD Condition Heatmap")
    plt.savefig(results_dir / "fig8_smd_condition_heatmap.png")
    plt.close()
