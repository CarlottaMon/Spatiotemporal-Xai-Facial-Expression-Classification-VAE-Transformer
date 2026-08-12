import os
from glob import glob
from collections import defaultdict

# created with ChatGPT-4 on 17.02.2026


"""
Counts pairs same person, different video
same label: pain-pain, ekel-ekel
diff label: pain-ekel
"""
frames_root = "/data/monath/frames_faces/test"
frames_per_video = 10
fps = 25
t_start = 1.5
t_end = 8.5

# -----------------------------
# Helper
# -----------------------------
def nC2(n):
    return n * (n - 1) // 2

def subject_id_from_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.split("_")[0]

def video_id_from_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    if "_frame_" in stem:
        return stem.split("_frame_")[0]
    return stem

def frame_index_from_path(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    if "_frame_" not in stem:
        return -1
    return int(stem.split("_frame_")[-1])

def label_from_filename(path: str) -> str:
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    parts = stem.split("_")

    if "ekel" in parts and "bild" in parts:
        return "ekel"
    if "no_pain" in parts or ("no" in parts and "pain" in parts):
        return "unknown"
    if "druck" in parts and "pain" in parts:
        return "pain"
    return "unknown"

# -----------------------------
# Frame selection
# -----------------------------
def select_even_frames_per_video(files):
    start_f = int(round(t_start * fps))
    end_f   = int(round(t_end * fps))

    by_vid = defaultdict(list)
    for p in files:
        by_vid[video_id_from_path(p)].append(p)

    selected = []

    for vid, fps_list in by_vid.items():
        fps_list = sorted(fps_list, key=frame_index_from_path)
        window = [p for p in fps_list
                  if start_f <= frame_index_from_path(p) <= end_f]

        if not window:
            continue

        if frames_per_video == 1:
            targets = [int(round((start_f + end_f) / 2))]
        else:
            step = (end_f - start_f) / (frames_per_video - 1)
            targets = [int(round(start_f + i * step))
                       for i in range(frames_per_video)]

        window_idx = [frame_index_from_path(p) for p in window]
        for t in targets:
            nearest = min(range(len(window_idx)),
                          key=lambda k: abs(window_idx[k] - t))
            selected.append(window[nearest])

    return selected

# -----------------------------
# MAIN
# -----------------------------
files_all = sorted(glob(os.path.join(frames_root, "**", "*.jpg"),
                        recursive=True))

files = select_even_frames_per_video(files_all)

# Filter pain / ekel
files = [p for p in files if label_from_filename(p) in ("pain", "ekel")]

print("Selected frames:", len(files))

# Gruppieren
subj_label_videos = defaultdict(lambda: defaultdict(set))
subj_all_videos   = defaultdict(set)

for p in files:
    s = subject_id_from_path(p)
    v = video_id_from_path(p)
    l = label_from_filename(p)

    subj_label_videos[s][l].add(v)
    subj_all_videos[s].add(v)

same_pairs_max = 0
diff_pairs_max = 0
pairs_allowed_total = 0

K = frames_per_video

for s in subj_all_videos.keys():
    V  = len(subj_all_videos[s])
    Vp = len(subj_label_videos[s]["pain"])
    Ve = len(subj_label_videos[s]["ekel"])

    pairs_allowed_total += nC2(V * K) - V * nC2(K)
    same_pairs_max += (nC2(Vp) * (K*K)) + (nC2(Ve) * (K*K))
    diff_pairs_max += (Vp * Ve) * (K*K)

print("\n--- MAX PAIRS ---")
print("All allowed pairs (same subject, diff video):", pairs_allowed_total)
print("Max SAME-label pairs:", same_pairs_max)
print("Max DIFF-label pairs:", diff_pairs_max)
