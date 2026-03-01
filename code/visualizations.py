"""
Publication-quality visualisations for highD vs AD4CHE lane change comparison.
Generates 12 figures saved as PDF/PNG.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for file output
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    OUTPUT_DIR, FIGURE_DPI, FIGURE_FORMAT,
    DATASET_COLORS, DATASET_LABELS,
)

# ---- Global styling for academic papers ----
plt.rcParams.update({
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": FIGURE_DPI,
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.figsize": (7, 5),
    "figure.constrained_layout.use": True,
})
sns.set_style("whitegrid")

COLORS = DATASET_COLORS
LABELS = DATASET_LABELS
_PAL = [COLORS["highD"], COLORS["AD4CHE"]]


def _savefig(fig, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.{FIGURE_FORMAT}")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ================================================================
# Fig 01 – Lane change frequency (% of vehicles with LC)
# ================================================================
def plot_lane_change_frequency(meta_highd: pd.DataFrame, meta_ad4che: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    records = []
    for ds, meta in [("highD", meta_highd), ("AD4CHE", meta_ad4che)]:
        for cls in ["car", "truck"]:
            sub = meta[meta["class"] == cls]
            if len(sub) == 0:
                continue
            pct = (sub["numLaneChanges"] > 0).sum() / len(sub) * 100
            records.append({"Dataset": LABELS[ds], "Vehicle Class": cls.capitalize(),
                            "% with Lane Change": pct})
    df = pd.DataFrame(records)
    sns.barplot(data=df, x="Vehicle Class", y="% with Lane Change",
                hue="Dataset", palette=_PAL, ax=ax)
    ax.set_title("Lane Change Frequency by Vehicle Class")
    ax.set_ylabel("Vehicles with Lane Change (%)")
    _savefig(fig, "fig01_lane_change_frequency")


# ================================================================
# Fig 02 – Lane change rate (per 1000 veh-km)
# ================================================================
def plot_lane_change_rate(meta_highd: pd.DataFrame, meta_ad4che: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    records = []
    for ds, meta, fps in [("highD", meta_highd, 25), ("AD4CHE", meta_ad4che, 30)]:
        total_lc = meta["numLaneChanges"].sum()
        total_km = meta["traveledDistance"].sum() / 1000
        total_min = meta["numFrames"].sum() / fps / 60
        records.append({"Dataset": LABELS[ds],
                        "LC / 1000 veh-km": total_lc / total_km * 1000 if total_km > 0 else 0,
                        "LC / veh-hour": total_lc / total_min * 60 if total_min > 0 else 0})
    df = pd.DataFrame(records)
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w/2, df["LC / 1000 veh-km"], w, label="LC / 1000 veh-km",
           color=_PAL[0], alpha=0.85)
    ax.bar(x + w/2, df["LC / veh-hour"], w, label="LC / veh-hour",
           color=_PAL[1], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Dataset"], fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_title("Lane Change Rate Comparison")
    ax.legend()
    _savefig(fig, "fig02_lane_change_rate")


# ================================================================
# Fig 03 – Duration distribution (KDE overlay)
# ================================================================
def plot_duration_distribution(features_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    for ds in ["highD", "AD4CHE"]:
        vals = features_df[features_df["dataset"] == ds]["duration_seconds"].dropna()
        if len(vals) > 0:
            sns.kdeplot(vals, label=LABELS[ds], color=COLORS[ds], ax=ax, fill=True, alpha=0.3)
            ax.axvline(vals.median(), color=COLORS[ds], ls="--", lw=1,
                       label=f"{ds} median={vals.median():.2f}s")
    ax.set_xlabel("Lane Change Duration (s)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Lane Change Duration")
    ax.legend()
    _savefig(fig, "fig03_duration_distribution")


# ================================================================
# Fig 04 – Lateral velocity box plots
# ================================================================
def plot_lateral_velocity_comparison(features_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df = features_df.copy()
    df["Dataset"] = df["dataset"].map(LABELS)

    sns.boxplot(data=df, x="Dataset", y="max_abs_yVelocity",
                palette=_PAL, ax=axes[0], showfliers=False)
    axes[0].set_title("Max Lateral Velocity")
    axes[0].set_ylabel("Max |yVelocity| (m/s)")

    sns.boxplot(data=df, x="Dataset", y="mean_abs_yVelocity",
                palette=_PAL, ax=axes[1], showfliers=False)
    axes[1].set_title("Mean Lateral Velocity")
    axes[1].set_ylabel("Mean |yVelocity| (m/s)")

    fig.suptitle("Lateral Velocity During Lane Change", fontsize=13)
    _savefig(fig, "fig04_lateral_velocity_boxplot")


# ================================================================
# Fig 05 – Lateral acceleration box plots
# ================================================================
def plot_lateral_acceleration_comparison(features_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df = features_df.copy()
    df["Dataset"] = df["dataset"].map(LABELS)

    sns.boxplot(data=df, x="Dataset", y="max_abs_yAcceleration",
                palette=_PAL, ax=axes[0], showfliers=False)
    axes[0].set_title("Max Lateral Acceleration")
    axes[0].set_ylabel("Max |yAcceleration| (m/s²)")

    sns.boxplot(data=df, x="Dataset", y="mean_abs_yAcceleration",
                palette=_PAL, ax=axes[1], showfliers=False)
    axes[1].set_title("Mean Lateral Acceleration")
    axes[1].set_ylabel("Mean |yAcceleration| (m/s²)")

    fig.suptitle("Lateral Acceleration During Lane Change", fontsize=13)
    _savefig(fig, "fig05_lateral_acceleration_boxplot")


# ================================================================
# Fig 06 – Longitudinal speed profile (normalised time)
# ================================================================
def plot_speed_profile(features_df: pd.DataFrame, all_events, all_tracks):
    """
    Plots mean speed profile as a function of normalised time [0,1] for the LC phase.
    all_events: dict {"highD": [events], "AD4CHE": [events]}
    all_tracks: dict {"highD": df, "AD4CHE": df}
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    n_bins = 50

    for ds in ["highD", "AD4CHE"]:
        events = all_events.get(ds, [])
        tracks = all_tracks.get(ds, pd.DataFrame())
        if len(events) == 0:
            continue

        profiles = np.full((len(events), n_bins), np.nan)
        for i, ev in enumerate(events):
            veh = tracks[(tracks["id"] == ev.vehicle_id) &
                         (tracks["frame"] >= ev.lc_frame_start) &
                         (tracks["frame"] <= ev.lc_frame_end)]
            if len(veh) < 2:
                continue
            speeds = veh["speed"].values
            # resample to n_bins using linear interpolation
            x_orig = np.linspace(0, 1, len(speeds))
            x_new = np.linspace(0, 1, n_bins)
            profiles[i] = np.interp(x_new, x_orig, speeds)

        mean_p = np.nanmean(profiles, axis=0)
        std_p = np.nanstd(profiles, axis=0)
        x = np.linspace(0, 1, n_bins)
        ax.plot(x, mean_p, color=COLORS[ds], label=LABELS[ds], lw=2)
        ax.fill_between(x, mean_p - std_p, mean_p + std_p,
                        color=COLORS[ds], alpha=0.15)

    ax.set_xlabel("Normalised Time (0 = LC Start, 1 = LC End)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_title("Longitudinal Speed Profile During Lane Change")
    ax.legend()
    _savefig(fig, "fig06_longitudinal_speed_profile")


# ================================================================
# Fig 07 – Speed change distribution (violin)
# ================================================================
def plot_speed_change_distribution(features_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    df = features_df.copy()
    df["Dataset"] = df["dataset"].map(LABELS)
    sns.violinplot(data=df, x="Dataset", y="speed_change",
                   palette=_PAL, ax=ax, inner="quartile", cut=0)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_ylabel("Speed Change During LC (m/s)")
    ax.set_title("Speed Change Distribution During Lane Change")
    _savefig(fig, "fig07_speed_change_distribution")


# ================================================================
# Fig 08 – Safety indicators box plots
# ================================================================
def plot_safety_indicators(features_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    df = features_df.copy()
    df["Dataset"] = df["dataset"].map(LABELS)

    for ax, col, title, ylabel in [
        (axes[0], "min_dhw_during", "Min DHW During LC", "DHW (m)"),
        (axes[1], "min_thw_during", "Min THW During LC", "THW (s)"),
        (axes[2], "min_ttc_during", "Min TTC During LC", "TTC (s)"),
    ]:
        plot_data = df[df[col].notna() & (df[col] < df[col].quantile(0.99))]
        sns.boxplot(data=plot_data, x="Dataset", y=col,
                    palette=_PAL, ax=ax, showfliers=False)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    fig.suptitle("Safety Indicators During Lane Change", fontsize=13)
    _savefig(fig, "fig08_safety_indicators_boxplot")


# ================================================================
# Fig 09 – TTC CDF
# ================================================================
def plot_ttc_cdf(features_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    for ds in ["highD", "AD4CHE"]:
        vals = features_df[(features_df["dataset"] == ds) &
                           (features_df["min_ttc_during"].notna())]["min_ttc_during"]
        vals = vals[vals < vals.quantile(0.99)]  # remove extreme outliers
        if len(vals) == 0:
            continue
        sorted_v = np.sort(vals.values)
        cdf = np.arange(1, len(sorted_v) + 1) / len(sorted_v)
        ax.plot(sorted_v, cdf, color=COLORS[ds], label=LABELS[ds], lw=2)

    ax.axvline(1.5, color="red", ls=":", lw=1, label="TTC = 1.5 s")
    ax.axvline(3.0, color="orange", ls=":", lw=1, label="TTC = 3.0 s")
    ax.set_xlabel("Min TTC During Lane Change (s)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("CDF of Minimum TTC During Lane Change")
    ax.legend()
    ax.set_xlim(0, None)
    _savefig(fig, "fig09_ttc_cdf")


# ================================================================
# Fig 10 – LC direction distribution (left vs right)
# ================================================================
def plot_direction_distribution(features_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    records = []
    for ds in ["highD", "AD4CHE"]:
        sub = features_df[features_df["dataset"] == ds]
        total = len(sub)
        if total == 0:
            continue
        for d in ["left", "right"]:
            pct = (sub["lc_direction"] == d).sum() / total * 100
            records.append({"Dataset": LABELS[ds], "Direction": d.capitalize(), "Percentage": pct})
    df = pd.DataFrame(records)
    sns.barplot(data=df, x="Dataset", y="Percentage", hue="Direction",
                palette=["#4CAF50", "#FFC107"], ax=ax)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Lane Change Direction Distribution")
    _savefig(fig, "fig10_lc_direction_distribution")


# ================================================================
# Fig 11 – Vehicle class comparison (multi-metric facet)
# ================================================================
def plot_class_comparison(features_df: pd.DataFrame):
    df = features_df[features_df["vehicle_class"].isin(["car", "truck"])].copy()
    df["Dataset"] = df["dataset"].map(LABELS)

    metrics = [
        ("duration_seconds", "Duration (s)"),
        ("max_abs_yVelocity", "Max |yVel| (m/s)"),
        ("min_ttc_during", "Min TTC (s)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (col, ylabel) in zip(axes, metrics):
        plot_data = df[df[col].notna()]
        if col == "min_ttc_during":
            plot_data = plot_data[plot_data[col] < plot_data[col].quantile(0.99)]
        sns.boxplot(data=plot_data, x="vehicle_class", y=col,
                    hue="Dataset", palette=_PAL, ax=ax, showfliers=False)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Vehicle Class")
        ax.set_title(ylabel)
    fig.suptitle("Lane Change Features by Vehicle Class", fontsize=13)
    _savefig(fig, "fig11_vehicle_class_comparison")


# ================================================================
# Fig 12 – Speed vs Duration scatter
# ================================================================
def plot_speed_vs_duration(features_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    for ds in ["highD", "AD4CHE"]:
        sub = features_df[features_df["dataset"] == ds]
        ax.scatter(sub["mean_speed_during"], sub["duration_seconds"],
                   c=COLORS[ds], label=LABELS[ds], alpha=0.3, s=10, edgecolors="none")
    ax.set_xlabel("Mean Speed During LC (m/s)")
    ax.set_ylabel("LC Duration (s)")
    ax.set_title("Speed vs Duration of Lane Changes")
    ax.legend()
    _savefig(fig, "fig12_scatter_speed_vs_duration")
