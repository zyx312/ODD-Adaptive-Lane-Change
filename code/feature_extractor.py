"""
Feature extraction for each lane change event.
Extracts kinematic and safety features from the before / during / after phases.
"""
import numpy as np
import pandas as pd
from typing import List, Dict
from lane_change_detector import LaneChangeEvent
from config import SENTINEL_NO_PRECEDING


def _safe_min(arr):
    return float(np.nanmin(arr)) if len(arr) > 0 else np.nan

def _safe_mean(arr):
    return float(np.nanmean(arr)) if len(arr) > 0 else np.nan

def _safe_max(arr):
    return float(np.nanmax(arr)) if len(arr) > 0 else np.nan


def _filter_valid_safety(phase: pd.DataFrame):
    """Filter rows with a valid preceding vehicle (non-sentinel)."""
    mask = phase["precedingId"] != SENTINEL_NO_PRECEDING
    return phase[mask]


def extract_features_single(event: LaneChangeEvent,
                             tracks: pd.DataFrame) -> Dict:
    """
    Extract features for one lane change event.
    Returns a flat dictionary suitable for DataFrame construction.
    """
    veh = tracks[tracks["id"] == event.vehicle_id].sort_values("frame")
    fps = event.frame_rate

    # Phase slicing
    during = veh[(veh["frame"] >= event.lc_frame_start) &
                 (veh["frame"] <= event.lc_frame_end)]
    before = veh[(veh["frame"] >= event.pre_start_frame) &
                 (veh["frame"] < event.lc_frame_start)]

    if len(during) == 0:
        return None

    # ---- Duration ----
    duration_frames = event.lc_frame_end - event.lc_frame_start
    duration_seconds = duration_frames / fps

    # ---- Lateral dynamics (during) ----
    abs_yvel = during["yVelocity"].abs().values
    abs_yacc = during["yAcceleration"].abs().values

    # ---- Longitudinal dynamics ----
    speeds = during["speed"].values  # abs(xVelocity)
    speed_at_start = speeds[0] if len(speeds) > 0 else np.nan
    speed_at_end = speeds[-1] if len(speeds) > 0 else np.nan
    speed_change = speed_at_end - speed_at_start
    speed_change_pct = (speed_change / speed_at_start * 100) if speed_at_start > 0.1 else np.nan

    abs_xacc = during["xAcceleration"].abs().values

    # ---- Safety indicators (during) ----
    valid_during = _filter_valid_safety(during)
    valid_dhw_during = valid_during["dhw"].values if len(valid_during) > 0 else np.array([])
    valid_thw_during = valid_during["thw"].values if len(valid_during) > 0 else np.array([])
    # TTC: only positive values are meaningful
    ttc_during_all = valid_during["ttc"].values if len(valid_during) > 0 else np.array([])
    valid_ttc_during = ttc_during_all[ttc_during_all > 0] if len(ttc_during_all) > 0 else np.array([])

    # ---- Safety indicators (before) ----
    valid_before = _filter_valid_safety(before) if len(before) > 0 else pd.DataFrame()
    valid_dhw_before = valid_before["dhw"].values if len(valid_before) > 0 else np.array([])
    valid_thw_before = valid_before["thw"].values if len(valid_before) > 0 else np.array([])
    ttc_before_all = valid_before["ttc"].values if len(valid_before) > 0 else np.array([])
    valid_ttc_before = ttc_before_all[ttc_before_all > 0] if len(ttc_before_all) > 0 else np.array([])

    return {
        # Identity
        "dataset": event.dataset,
        "recording_id": event.recording_id,
        "vehicle_id": event.vehicle_id,
        "vehicle_class": event.vehicle_class,
        "driving_direction": event.driving_direction,
        "lc_direction": event.lc_direction,
        "origin_lane": event.origin_lane,
        "destination_lane": event.destination_lane,
        "involves_ramp_lane": event.involves_ramp_lane,

        # Duration
        "duration_frames": duration_frames,
        "duration_seconds": duration_seconds,

        # Lateral dynamics
        "max_abs_yVelocity": _safe_max(abs_yvel),
        "mean_abs_yVelocity": _safe_mean(abs_yvel),
        "max_abs_yAcceleration": _safe_max(abs_yacc),
        "mean_abs_yAcceleration": _safe_mean(abs_yacc),

        # Longitudinal dynamics
        "speed_at_start": speed_at_start,
        "speed_at_end": speed_at_end,
        "speed_change": speed_change,
        "speed_change_pct": speed_change_pct,
        "mean_speed_during": _safe_mean(speeds),
        "max_abs_xAcceleration": _safe_max(abs_xacc),
        "mean_xAcceleration_during": _safe_mean(during["xAcceleration"].values),

        # Safety – during
        "min_dhw_during": _safe_min(valid_dhw_during),
        "min_thw_during": _safe_min(valid_thw_during),
        "min_ttc_during": _safe_min(valid_ttc_during),
        "mean_dhw_during": _safe_mean(valid_dhw_during),
        "mean_thw_during": _safe_mean(valid_thw_during),

        # Safety – before
        "min_dhw_before": _safe_min(valid_dhw_before),
        "min_thw_before": _safe_min(valid_thw_before),
        "min_ttc_before": _safe_min(valid_ttc_before),
    }


def extract_all_features(events: List[LaneChangeEvent],
                          tracks: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features for all lane change events. Returns one row per event.
    """
    rows = []
    for ev in events:
        feat = extract_features_single(ev, tracks)
        if feat is not None:
            rows.append(feat)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- #
#  Quick validation
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    from data_loader import load_recording
    from lane_change_detector import detect_all_lane_changes

    t, m, rm = load_recording("highD", 1)
    events = detect_all_lane_changes(t, m, "highD", 25)
    features = extract_all_features(events, t)
    print(f"highD rec01: {len(features)} events extracted")
    print(features[["dataset", "vehicle_id", "lc_direction",
                     "duration_seconds", "max_abs_yVelocity",
                     "mean_speed_during", "min_ttc_during"]].head(10))
    print(f"\nFeature stats:\n{features.describe().T[['mean','std','min','max']].to_string()}")
