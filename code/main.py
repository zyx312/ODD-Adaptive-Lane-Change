"""
Main orchestrator: highD vs AD4CHE lane change behaviour comparison.
Processes all recordings, extracts features, runs statistics, generates figures.

Usage:
    python main.py                          # full run (all recordings)
    python main.py --quick                  # quick test (1 recording each)
    python main.py --filter_ramp_lc         # exclude AD4CHE ramp lane changes
    python main.py --output_format png      # output PNG instead of PDF
"""
import os
import sys
import argparse
import time
import pandas as pd
from tqdm import tqdm

# Ensure this script's directory is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    OUTPUT_DIR, HIGHD_FPS, AD4CHE_FPS, FEATURE_COLUMNS,
    HIGHD_RECORDING_IDS, AD4CHE_RECORDING_IDS,
)
import config
from data_loader import load_recording
from lane_change_detector import detect_all_lane_changes
from feature_extractor import extract_all_features
from stats_analysis import (
    compute_descriptive_stats, run_hypothesis_tests,
    compute_lc_frequency_stats, export_summary_table,
)
from visualizations import (
    plot_lane_change_frequency, plot_lane_change_rate,
    plot_duration_distribution, plot_lateral_velocity_comparison,
    plot_lateral_acceleration_comparison, plot_speed_profile,
    plot_speed_change_distribution, plot_safety_indicators,
    plot_ttc_cdf, plot_direction_distribution,
    plot_class_comparison, plot_speed_vs_duration,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="highD vs AD4CHE lane change comparison analysis")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: only 1 recording per dataset")
    parser.add_argument("--filter_ramp_lc", action="store_true", default=True,
                        help="Exclude AD4CHE ramp-involved lane changes")
    parser.add_argument("--output_format", choices=["pdf", "png"], default="pdf")
    parser.add_argument("--highd_recs", type=str, default=None,
                        help="Comma-separated recording IDs for highD (e.g. 1,2,3)")
    parser.add_argument("--ad4che_recs", type=str, default=None,
                        help="Comma-separated recording IDs for AD4CHE")
    return parser.parse_args()


def _parse_rec_ids(s, default_ids):
    if s is None:
        return default_ids
    return [int(x.strip()) for x in s.split(",")]


def process_dataset(dataset: str, rec_ids: list, fps: int,
                    filter_ramp: bool) -> tuple:
    """
    Process one dataset: load → detect → extract features.
    Returns (features_df, meta_df, all_events_list, merged_tracks_df_for_speed_profile).
    """
    all_features = []
    all_meta = []
    all_events_for_profile = []
    # For speed profile, we keep track-level data of LC vehicles only
    all_lc_tracks = []

    for rid in tqdm(rec_ids, desc=f"Processing {dataset}"):
        try:
            tracks, meta, rec_meta_dict = load_recording(dataset, rid)
        except Exception as e:
            print(f"  Warning: skipping {dataset} recording {rid}: {e}")
            continue

        all_meta.append(meta)

        # Detect lane changes
        events = detect_all_lane_changes(tracks, meta, dataset, fps)

        # Filter ramp lane changes for AD4CHE
        if filter_ramp and dataset == "AD4CHE":
            events = [e for e in events if not e.involves_ramp_lane]

        if len(events) == 0:
            continue

        # Extract features
        feat_df = extract_all_features(events, tracks)
        all_features.append(feat_df)

        # Keep events and LC-vehicle tracks for speed-profile figure
        all_events_for_profile.extend(events)
        lc_veh_ids = set(e.vehicle_id for e in events)
        lc_tracks = tracks[tracks["id"].isin(lc_veh_ids)][
            ["id", "frame", "speed", "recording_id"]
        ].copy()
        all_lc_tracks.append(lc_tracks)

    meta_df = pd.concat(all_meta, ignore_index=True) if all_meta else pd.DataFrame()
    features_df = pd.concat(all_features, ignore_index=True) if all_features else pd.DataFrame()
    lc_tracks_df = pd.concat(all_lc_tracks, ignore_index=True) if all_lc_tracks else pd.DataFrame()

    return features_df, meta_df, all_events_for_profile, lc_tracks_df


def main():
    args = parse_args()
    config.FIGURE_FORMAT = args.output_format
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    t0 = time.time()

    # Determine recording IDs
    if args.quick:
        highd_recs = [1]
        ad4che_recs = [1]
    else:
        highd_recs = _parse_rec_ids(args.highd_recs, HIGHD_RECORDING_IDS)
        ad4che_recs = _parse_rec_ids(args.ad4che_recs, AD4CHE_RECORDING_IDS)

    print(f"{'='*60}")
    print(f"  highD vs AD4CHE Lane Change Comparison Analysis")
    print(f"  highD recordings : {len(highd_recs)}")
    print(f"  AD4CHE recordings: {len(ad4che_recs)}")
    print(f"  Filter ramp LC   : {args.filter_ramp_lc}")
    print(f"  Output format    : {args.output_format}")
    print(f"{'='*60}\n")

    # ---- Step 1: Process both datasets ----
    print("[1/5] Processing highD dataset...")
    hf, hm, h_events, h_tracks = process_dataset(
        "highD", highd_recs, HIGHD_FPS, args.filter_ramp_lc)

    print(f"\n[2/5] Processing AD4CHE dataset...")
    af, am, a_events, a_tracks = process_dataset(
        "AD4CHE", ad4che_recs, AD4CHE_FPS, args.filter_ramp_lc)

    # Merge features
    features_df = pd.concat([hf, af], ignore_index=True)
    print(f"\n  Total lane change events: {len(features_df)}")
    print(f"    highD : {len(hf)}")
    print(f"    AD4CHE: {len(af)}")

    # ---- Step 2: Descriptive statistics ----
    print("\n[3/5] Computing statistics...")
    desc_stats = compute_descriptive_stats(features_df)
    hyp_tests = run_hypothesis_tests(features_df, FEATURE_COLUMNS)
    freq_stats = compute_lc_frequency_stats(hm, am)

    # Print key results
    print("\n  === Lane Change Frequency ===")
    print(freq_stats[["dataset", "total_vehicles", "vehicles_with_lc",
                       "pct_vehicles_with_lc", "total_lane_changes"]].to_string(index=False))

    if len(hyp_tests) > 0:
        print("\n  === Hypothesis Test Summary ===")
        print(hyp_tests[["feature", "highD_median", "AD4CHE_median",
                          "cohens_d", "significance"]].to_string(index=False))

    # ---- Step 3: Export statistics ----
    export_summary_table(desc_stats, hyp_tests,
                         os.path.join(OUTPUT_DIR, "summary_table.tex"))
    freq_stats.to_csv(os.path.join(OUTPUT_DIR, "frequency_stats.csv"), index=False)
    features_df.to_csv(os.path.join(OUTPUT_DIR, "all_features.csv"), index=False)

    # ---- Step 4: Generate figures ----
    print("\n[4/5] Generating figures...")
    plot_lane_change_frequency(hm, am)
    plot_lane_change_rate(hm, am)
    plot_duration_distribution(features_df)
    plot_lateral_velocity_comparison(features_df)
    plot_lateral_acceleration_comparison(features_df)
    plot_speed_profile(features_df,
                       {"highD": h_events, "AD4CHE": a_events},
                       {"highD": h_tracks, "AD4CHE": a_tracks})
    plot_speed_change_distribution(features_df)
    plot_safety_indicators(features_df)
    plot_ttc_cdf(features_df)
    plot_direction_distribution(features_df)
    plot_class_comparison(features_df)
    plot_speed_vs_duration(features_df)

    elapsed = time.time() - t0
    print(f"\n[5/5] Done! Elapsed: {elapsed:.1f}s")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print(f"  Files generated:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f"    {f} ({size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
