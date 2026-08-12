"""
Utility functions for parsing frame filenames and selecting frames from videos.

The functions in this module:
- infer pain/disgust labels from frame filenames,
- extract subject IDs, video IDs, and original frame indices from file paths,
- select evenly spaced frames within a specified temporal window.

Frame selection is based on the original frame indices and selects unique
available frames without replacement. If fewer real frames are available than
requested, the shorter sequence is padded later by the DataLoader.
"""


import os

def _has_bigram(parts: list[str], a: str, b: str) -> bool:
    for i in range(len(parts) - 1):
        if parts[i] == a and parts[i + 1] == b:
            return True
    return False


def label_from_filename(path: str) -> str:
    """
    - 'ekel bild' => ekel
    - exclude 'no pain'
    - 'druck pain' => pain
    """
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    parts = stem.split("_") # parts of filename without extension

    # 1) Image ekel
    if "ekel" in parts and "bild" in parts:
        return "ekel"

    # 2) exclude no pain
    if "no_pain" in parts or _has_bigram(parts, "no", "pain"):
        return "unknown"

    # 3) pain
    if "druck" in parts and "pain" in parts:
        return "pain"

    return "unknown"


def subject_id_from_path(path: str) -> str:
    filename = os.path.basename(path)   # get filename from path (/data/frames_faces/S12_video3_frame045.png --> S12_video3_frame045.png)
    stem, _ = os.path.splitext(filename)    # split into stem and extension (S12_video3_frame045, .png); _ = extension in this case
    parts = stem.split("_") # split at _ (S12, video3, frame045)
    return parts[0]



def video_id_from_path(path: str) -> str:
    """
    '..._frontal_druck_pain_frame_000001.jpg' -> '..._frontal_druck_pain'
    Always returns a string (never None).
    """
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    if "_frame_" in stem:
        return stem.split("_frame_")[0] # return everything before _frame_
    return stem


def frame_index_from_path(path: str) -> int:
    """
    '..._frame_000123.jpg' -> 123
    """
    name = os.path.basename(path)   # e. g. S12_video3_frame045.jpg
    stem = os.path.splitext(name)[0]    # separate stem and extension --> S12_video3_frame045
    if "_frame_" not in stem:
        return -1
    parts = stem.split("_frame_")     # take everything before and after _frame_ ;["S12_video3", "045"]
    frame_str = parts[-1]             # "045"
    frame_id = int(frame_str)         # 45
    return frame_id                    # as integer



# Frame sampling (10 evenly spaced frames per video)
def select_even_frames_per_video(
    files: list[str],
    frames_per_video: int | None = 10,
    fps: int = 25,
    t_start: float = 1.5,
    t_end: float = 8.5,
) -> list[str]:
    """
    For each video, select up to K unique frames from the specified
    time window.

    The selection finds the closest available frame for every target
    time without replacement. Therefore, the same original frame can
    never occur twice in one sequence.

    If fewer frames are available than requested, all available real
    frames are returned. Variable sequence lengths are handled later
    by zero-padding and masking in the DataLoader.

    Returns:
        Flat list of selected frame paths. Within each video, paths are
        ordered chronologically.
    """
    if fps <= 0:
        raise ValueError(
            f"fps must be positive, got {fps}"
        )

    if t_end < t_start:
        raise ValueError(
            f"t_end must be >= t_start, got "
            f"t_start={t_start}, t_end={t_end}"
        )

    # Convert the time window from seconds to original frame indices.
    start_f = int(round(t_start * fps))
    end_f = int(round(t_end * fps))

    # Group all input frame paths by their video ID.
    # key   = video ID
    # value = frame paths belonging to this video
    by_vid: dict[str, list[str]] = {}

    for path in files:
        video_id = video_id_from_path(path)
        by_vid.setdefault(video_id, []).append(path)

    selected: list[str] = []

    # Sort video IDs for deterministic preprocessing.
    for video_id in sorted(by_vid):
        frame_paths = by_vid[video_id]

        # Store at most one path per original frame index.
        # This also protects against duplicate paths in the input list.
        unique_by_frame_index: dict[int, str] = {}

        for path in sorted(frame_paths):
            frame_idx = frame_index_from_path(path)

            # Ignore filenames without a valid frame index.
            if frame_idx < 0:
                continue

            # Keep the first path encountered for this original frame.
            unique_by_frame_index.setdefault(frame_idx, path)

        # Keep only frames inside the specified time window.
        window_indices = [
            frame_idx
            for frame_idx in sorted(unique_by_frame_index)
            if start_f <= frame_idx <= end_f
        ]

        if not window_indices:
            continue

        window_paths = [
            unique_by_frame_index[frame_idx]
            for frame_idx in window_indices
        ]

        n_available = len(window_paths)

        # frames_per_video <= 0 means: use all available real frames.
        if frames_per_video is None or frames_per_video <= 0:
            chosen_positions = list(range(n_available))

        # The requested sequence is at least as long as the real video.
        # Keep every real frame once; do not repeat frames.
        elif frames_per_video >= n_available:
            chosen_positions = list(range(n_available))

        # For one requested frame, select the available frame closest
        # to the temporal centre of the configured window.
        elif frames_per_video == 1:
            target_frame = (start_f + end_f) / 2.0

            best_position = min(
                range(n_available),
                key=lambda position: (
                    abs(
                        window_indices[position]
                        - target_frame
                    ),
                    window_indices[position],
                ),
            )

            chosen_positions = [best_position]

        else:
            # Target frame indices are evenly distributed across the
            # configured time window.
            step = (
                (end_f - start_f)
                / (frames_per_video - 1)
            )

            target_indices = [
                start_f + position * step
                for position in range(frames_per_video)
            ]

            # Positions are removed after selection. This is the central
            # difference from the defective implementation: one real
            # frame cannot be selected for multiple target positions.
            remaining_positions = set(range(n_available))
            chosen_positions = []

            for target_idx in target_indices:
                best_position = min(
                    remaining_positions,
                    key=lambda position: (
                        abs(
                            window_indices[position]
                            - target_idx
                        ),
                        window_indices[position],
                    ),
                )

                chosen_positions.append(best_position)
                remaining_positions.remove(best_position)

            # The greedy nearest-neighbour selection follows target order,
            # but sorting explicitly guarantees chronological sequences.
            chosen_positions.sort(
                key=lambda position: window_indices[position]
            )

        chosen_paths = [
            window_paths[position]
            for position in chosen_positions
        ]

        # Defensive check: duplicated frames must never reach training.
        if len(chosen_paths) != len(set(chosen_paths)):
            raise RuntimeError(
                "Duplicate frame selection detected for "
                f"video {video_id}"
            )

        selected.extend(chosen_paths)

    return selected
