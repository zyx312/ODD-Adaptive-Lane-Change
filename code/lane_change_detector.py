"""
Lane change event detection for highD / AD4CHE datasets.
Detects lane changes via laneId transitions and refines boundaries
using lateral velocity (yVelocity) thresholds (Travia-style algorithm).
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List

from config import (
    LC_CONTEXT_SECONDS,
    LC_Y_VELOCITY_COEFF,
    MIN_LC_DURATION_FRAMES,
    AD4CHE_RAMP_LANE_THRESHOLD,
)


@dataclass
class LaneChangeEvent:
    vehicle_id: int
    recording_id: int
    dataset: str
    frame_rate: int
    vehicle_class: str
    driving_direction: float

    # Core event boundaries
    lc_frame_start: int        # first frame of the manoeuvre (yVelocity threshold)
    lc_frame_end: int          # last frame of the manoeuvre
    transition_frame: int      # exact frame where laneId first changes
    origin_lane: int
    destination_lane: int
    lc_direction: str          # "left" or "right" (relative to driving direction)

    # Extended context boundaries
    pre_start_frame: int
    post_end_frame: int

    # Flags
    involves_ramp_lane: bool = False


def _classify_lc_direction(origin_lane: int, dest_lane: int,
                           driving_direction: float) -> str:
    """
    Classify as left (toward overtaking / median lane) or right (toward shoulder).
    Convention for highD & AD4CHE:
      - direction 1 (driving left / negative xVelocity): higher laneId = toward overtaking = left
      - direction 2 (driving right / positive xVelocity): lower laneId = toward overtaking = left
    """
    delta = dest_lane - origin_lane
    if driving_direction == 1.0:
        return "left" if delta > 0 else "right"
    else:
        return "left" if delta < 0 else "right"


def detect_lane_changes_for_vehicle(
    veh_tracks: pd.DataFrame,
    veh_id: int,
    veh_class: str,
    driving_direction: float,
    frame_rate: int,
    dataset: str,
    recording_id: int,
) -> List[LaneChangeEvent]:
    """
    Detect all lane change events for a single vehicle.
    """
    df = veh_tracks.sort_values("frame").reset_index(drop=True)
    lane_ids = df["laneId"].values
    frames = df["frame"].values
    abs_yvel = df["yVelocity"].abs().values

    # --- Step 1: find frames where laneId changes ---
    lane_diff = np.diff(lane_ids)
    change_indices = np.where(lane_diff != 0)[0]  # index in df BEFORE the transition

    if len(change_indices) == 0:
        return []

    events = []
    mean_abs_yvel = np.mean(abs_yvel) if np.mean(abs_yvel) > 0 else 1e-6
    threshold = mean_abs_yvel / LC_Y_VELOCITY_COEFF

    # --- Step 2: for each transition, define event boundaries ---
    for ci in change_indices:
        origin_lane = int(lane_ids[ci])
        dest_lane = int(lane_ids[ci + 1])
        transition_frame = int(frames[ci + 1])

        # Refine start: walk backward from transition while |yVel| >= threshold
        start_idx = ci
        while start_idx > 0 and abs_yvel[start_idx] >= threshold:
            start_idx -= 1
        lc_frame_start = int(frames[start_idx])

        # Refine end: walk forward from transition while |yVel| >= threshold
        end_idx = ci + 1
        while end_idx < len(abs_yvel) - 1 and abs_yvel[end_idx] >= threshold:
            end_idx += 1
        lc_frame_end = int(frames[end_idx])

        # Duration check
        duration_frames = lc_frame_end - lc_frame_start
        if duration_frames < MIN_LC_DURATION_FRAMES:
            continue

        # Context windows
        context_frames = int(LC_CONTEXT_SECONDS * frame_rate)
        pre_start = max(int(frames[0]), lc_frame_start - context_frames)
        post_end = min(int(frames[-1]), lc_frame_end + context_frames)

        # Direction
        lc_dir = _classify_lc_direction(origin_lane, dest_lane, driving_direction)

        # Ramp lane flag (AD4CHE specific)
        involves_ramp = (
            origin_lane >= AD4CHE_RAMP_LANE_THRESHOLD
            or dest_lane >= AD4CHE_RAMP_LANE_THRESHOLD
        ) if dataset == "AD4CHE" else False

        events.append(LaneChangeEvent(
            vehicle_id=veh_id,
            recording_id=recording_id,
            dataset=dataset,
            frame_rate=frame_rate,
            vehicle_class=veh_class,
            driving_direction=driving_direction,
            lc_frame_start=lc_frame_start,
            lc_frame_end=lc_frame_end,
            transition_frame=transition_frame,
            origin_lane=origin_lane,
            destination_lane=dest_lane,
            lc_direction=lc_dir,
            pre_start_frame=pre_start,
            post_end_frame=post_end,
            involves_ramp_lane=involves_ramp,
        ))

    return events


def detect_all_lane_changes(
    tracks: pd.DataFrame,
    tracks_meta: pd.DataFrame,
    dataset: str,
    frame_rate: int,
) -> List[LaneChangeEvent]:
    """
    Detect lane change events across all vehicles in one recording.
    Only processes vehicles where numLaneChanges > 0 for efficiency.
    """
    lc_vehicles = tracks_meta[tracks_meta["numLaneChanges"] > 0]
    all_events = []

    for _, row in lc_vehicles.iterrows():
        veh_id = int(row["id"])
        veh_class = str(row["class"])
        driving_dir = float(row["drivingDirection"])
        rec_id = int(row["recording_id"])

        veh_tracks = tracks[tracks["id"] == veh_id]
        if len(veh_tracks) == 0:
            continue

        events = detect_lane_changes_for_vehicle(
            veh_tracks, veh_id, veh_class, driving_dir,
            frame_rate, dataset, rec_id,
        )
        all_events.extend(events)

    return all_events


# --------------------------------------------------------------------- #
#  Quick validation
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    from data_loader import load_recording

    for ds, fps in [("highD", 25), ("AD4CHE", 30)]:
        t, m, rm = load_recording(ds, 1)
        events = detect_all_lane_changes(t, m, ds, fps)
        expected = m["numLaneChanges"].sum()
        ramp_events = sum(1 for e in events if e.involves_ramp_lane)
        print(f"\n=== {ds} recording 01 ===")
        print(f"  Expected LC (from meta): {expected}")
        print(f"  Detected events        : {len(events)}")
        print(f"  Ramp-involved events   : {ramp_events}")
        if events:
            e = events[0]
            dur = (e.lc_frame_end - e.lc_frame_start) / fps
            print(f"  Sample: veh {e.vehicle_id}, {e.lc_direction} LC, "
                  f"lane {e.origin_lane}->{e.destination_lane}, "
                  f"duration {dur:.2f}s")
