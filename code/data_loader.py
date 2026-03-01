"""
Unified data loader for highD and AD4CHE datasets.
Loads tracks, tracksMeta, and recordingMeta into normalised pandas DataFrames.
"""
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

from config import (
    HIGHD_DATA_DIR, AD4CHE_DATA_DIR,
    HIGHD_FPS, AD4CHE_FPS,
    HIGHD_RECORDING_IDS, AD4CHE_RECORDING_IDS,
    CLASS_MAP,
)


# --------------------------------------------------------------------- #
#  Single-recording loaders
# --------------------------------------------------------------------- #

def _highd_paths(rec_id: int):
    nn = f"{rec_id:02d}"
    base = HIGHD_DATA_DIR
    return (
        os.path.join(base, f"{nn}_tracks.csv"),
        os.path.join(base, f"{nn}_tracksMeta.csv"),
        os.path.join(base, f"{nn}_recordingMeta.csv"),
    )


def _ad4che_paths(rec_id: int):
    folder = f"DJI_{rec_id:04d}"
    nn = f"{rec_id:02d}"
    base = os.path.join(AD4CHE_DATA_DIR, folder)
    return (
        os.path.join(base, f"{nn}_tracks.csv"),
        os.path.join(base, f"{nn}_tracksMeta.csv"),
        os.path.join(base, f"{nn}_recordingMeta.csv"),
    )


def load_recording(dataset: str, rec_id: int):
    """
    Load one recording and return (tracks_df, meta_df, rec_meta_dict).
    Applies normalisation so both datasets share a common schema.
    """
    if dataset == "highD":
        tp, sp, mp = _highd_paths(rec_id)
        fps = HIGHD_FPS
    elif dataset == "AD4CHE":
        tp, sp, mp = _ad4che_paths(rec_id)
        fps = AD4CHE_FPS
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    tracks = pd.read_csv(tp)
    meta = pd.read_csv(sp)
    rec_meta = pd.read_csv(mp)

    # --- strip whitespace from column names (AD4CHE has "yaw_rate " issue) ---
    tracks.columns = tracks.columns.str.strip()
    meta.columns = meta.columns.str.strip()
    rec_meta.columns = rec_meta.columns.str.strip()

    # --- normalise class names to lowercase ---
    if "class" in meta.columns:
        meta["class"] = meta["class"].astype(str).str.strip().map(
            lambda c: CLASS_MAP.get(c, c.lower())
        )

    # --- add dataset / recording / fps columns ---
    tracks["dataset"] = dataset
    tracks["recording_id"] = rec_id
    tracks["frame_rate"] = fps
    meta["dataset"] = dataset
    meta["recording_id"] = rec_id

    # --- derived columns ---
    tracks["speed"] = tracks["xVelocity"].abs()                # always positive
    tracks["abs_yVelocity"] = tracks["yVelocity"].abs()
    tracks["time_s"] = tracks["frame"] / fps                   # seconds from start

    # --- read frame_rate from rec_meta if available ---
    rec_dict = rec_meta.iloc[0].to_dict()
    rec_dict["dataset"] = dataset
    rec_dict["recording_id"] = rec_id

    return tracks, meta, rec_dict


# --------------------------------------------------------------------- #
#  Batch loader – processes one recording at a time to save memory
# --------------------------------------------------------------------- #

def load_all_meta(dataset: str) -> pd.DataFrame:
    """Load and concatenate tracksMeta for all recordings (lightweight)."""
    rec_ids = HIGHD_RECORDING_IDS if dataset == "highD" else AD4CHE_RECORDING_IDS
    parts = []
    for rid in tqdm(rec_ids, desc=f"Loading {dataset} meta"):
        _, m, _ = load_recording(dataset, rid)
        parts.append(m)
    return pd.concat(parts, ignore_index=True)


def iter_recordings(dataset: str):
    """
    Generator that yields (rec_id, tracks_df, meta_df, rec_meta_dict)
    one recording at a time – keeps memory low.
    """
    rec_ids = HIGHD_RECORDING_IDS if dataset == "highD" else AD4CHE_RECORDING_IDS
    for rid in rec_ids:
        tracks, meta, rec_meta = load_recording(dataset, rid)
        yield rid, tracks, meta, rec_meta


# --------------------------------------------------------------------- #
#  Quick sanity check
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    for ds in ("highD", "AD4CHE"):
        rid = 1
        t, m, rm = load_recording(ds, rid)
        print(f"\n=== {ds} recording {rid:02d} ===")
        print(f"  tracks shape : {t.shape}")
        print(f"  meta shape   : {m.shape}")
        print(f"  columns      : {list(t.columns)}")
        print(f"  classes      : {m['class'].unique()}")
        lc = m[m["numLaneChanges"] > 0]
        print(f"  vehicles     : {len(m)},  with LC: {len(lc)}")
        print(f"  frame rate   : {rm.get('frameRate', 'N/A')}")
