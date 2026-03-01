"""
Statistical comparison between highD and AD4CHE lane change features.
Descriptive statistics, hypothesis testing, and effect-size measures.
"""
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from config import FEATURE_COLUMNS


def compute_descriptive_stats(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute descriptive statistics for every numeric feature, grouped by dataset.
    Returns a long-format DataFrame: (dataset, feature, count, mean, std, median, q25, q75, min, max).
    """
    records = []
    for ds in features_df["dataset"].unique():
        sub = features_df[features_df["dataset"] == ds]
        for col in FEATURE_COLUMNS:
            if col not in sub.columns:
                continue
            vals = sub[col].dropna()
            if len(vals) == 0:
                continue
            records.append({
                "dataset": ds,
                "feature": col,
                "count": len(vals),
                "mean": vals.mean(),
                "std": vals.std(),
                "median": vals.median(),
                "q25": vals.quantile(0.25),
                "q75": vals.quantile(0.75),
                "min": vals.min(),
                "max": vals.max(),
            })
    return pd.DataFrame(records)


def run_hypothesis_tests(features_df: pd.DataFrame,
                          feature_columns: list = None) -> pd.DataFrame:
    """
    For each feature run Mann-Whitney U test and Welch t-test between datasets.
    Also computes Cohen's d effect size.
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    datasets = features_df["dataset"].unique()
    if len(datasets) < 2:
        print("Warning: need two datasets for comparison")
        return pd.DataFrame()

    ds1, ds2 = datasets[0], datasets[1]
    g1 = features_df[features_df["dataset"] == ds1]
    g2 = features_df[features_df["dataset"] == ds2]

    records = []
    for col in feature_columns:
        if col not in features_df.columns:
            continue
        a = g1[col].dropna().values
        b = g2[col].dropna().values
        if len(a) < 2 or len(b) < 2:
            continue

        # Mann-Whitney U (non-parametric)
        u_stat, u_p = sp_stats.mannwhitneyu(a, b, alternative="two-sided")

        # Welch's t-test
        t_stat, t_p = sp_stats.ttest_ind(a, b, equal_var=False)

        # Cohen's d
        pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        cohens_d = (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0

        records.append({
            "feature": col,
            f"{ds1}_median": np.median(a),
            f"{ds2}_median": np.median(b),
            f"{ds1}_mean": np.mean(a),
            f"{ds2}_mean": np.mean(b),
            "U_statistic": u_stat,
            "U_p_value": u_p,
            "t_statistic": t_stat,
            "t_p_value": t_p,
            "cohens_d": cohens_d,
            "significance": "***" if u_p < 0.001 else "**" if u_p < 0.01 else "*" if u_p < 0.05 else "ns",
        })

    return pd.DataFrame(records)


def compute_lc_frequency_stats(meta_highd: pd.DataFrame,
                                meta_ad4che: pd.DataFrame) -> pd.DataFrame:
    """
    Compute lane-change frequency statistics (% vehicles with LC, LC per veh-km, etc.)
    """
    records = []
    for ds, meta in [("highD", meta_highd), ("AD4CHE", meta_ad4che)]:
        total_veh = len(meta)
        lc_veh = (meta["numLaneChanges"] > 0).sum()
        total_lc = meta["numLaneChanges"].sum()
        total_dist_km = meta["traveledDistance"].sum() / 1000
        total_time_min = meta["numFrames"].sum() / (25 if ds == "highD" else 30) / 60

        records.append({
            "dataset": ds,
            "total_vehicles": total_veh,
            "vehicles_with_lc": lc_veh,
            "pct_vehicles_with_lc": lc_veh / total_veh * 100,
            "total_lane_changes": int(total_lc),
            "lc_per_1000_veh_km": total_lc / total_dist_km * 1000 if total_dist_km > 0 else np.nan,
            "lc_per_veh_min": total_lc / total_time_min if total_time_min > 0 else np.nan,
        })

        # Per class
        for cls in meta["class"].unique():
            sub = meta[meta["class"] == cls]
            n = len(sub)
            lc_n = (sub["numLaneChanges"] > 0).sum()
            records.append({
                "dataset": f"{ds}_{cls}",
                "total_vehicles": n,
                "vehicles_with_lc": lc_n,
                "pct_vehicles_with_lc": lc_n / n * 100 if n > 0 else 0,
                "total_lane_changes": int(sub["numLaneChanges"].sum()),
                "lc_per_1000_veh_km": np.nan,
                "lc_per_veh_min": np.nan,
            })

    return pd.DataFrame(records)


def export_summary_table(desc_stats: pd.DataFrame,
                          hyp_tests: pd.DataFrame,
                          output_path: str):
    """Export summary as CSV (easily convertible to LaTeX)."""
    desc_stats.to_csv(output_path.replace(".tex", "_descriptive.csv"), index=False)
    hyp_tests.to_csv(output_path.replace(".tex", "_hypothesis.csv"), index=False)
    print(f"  Saved descriptive stats and hypothesis tests to {output_path}")
