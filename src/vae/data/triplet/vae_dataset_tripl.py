
import os
import random
from glob import glob
from PIL import Image
from collections import defaultdict
from torch.utils.data import Dataset
from src.utils.frame_indexing import (
    label_from_filename,
    subject_id_from_path,
    video_id_from_path,
    frame_index_from_path,
    select_even_frames_per_video,
)


class TripletFrameDataset(Dataset):
    """
    Wraps FrameDataset and returns triplets (xa, xp, xn).

    - anchor (xa): subject S, label L; one per video for every possible t if positive and negative exist
    - positive (xp): same subject S, same label L, different sample
    - negative (xn): same subject S, other label (pain <-> disgust/ekel)

    Assumes base_ds:
      - base_ds.frames : list[str] of file paths
      - base_ds[i]     : returns image tensor
    """

    def __init__(self, base_ds, label_fn, seed: int = 42, same_person: bool = False):
        self.base = base_ds
        self.frames = base_ds.frames
        self.label_fn = label_fn
        self.rng = random.Random(seed)
        self.same_person = same_person

        # subject -> label -> [indices]
        self.by_subject = defaultdict(lambda: defaultdict(list))
        for i, path in enumerate(self.frames):
            subject = os.path.normpath(path).split(os.sep)[-3]
            lab = self.label_fn(path)
            if lab in ("pain", "ekel"):
                self.by_subject[subject][lab].append(i)

        # valid anchors: both labels exist for subject, and at least 2 samples for that label
        self.anchors = []
        for subject, lab_map in self.by_subject.items():
            if "pain" not in lab_map or "ekel" not in lab_map:
                continue
            if len(lab_map["pain"]) >= 2:
                self.anchors.extend(lab_map["pain"])
            if len(lab_map["ekel"]) >= 2:
                self.anchors.extend(lab_map["ekel"])

        if not self.anchors:
            raise RuntimeError("No valid triplet anchors. Need >=2 samples per label per subject.")

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        a_idx = self.anchors[idx]
        a_path = self.frames[a_idx]
        subject = os.path.normpath(a_path).split(os.sep)[-3]
        a_lab = self.label_fn(a_path)

        # positive: same subject+label, different index
        if self.same_person:
            pos_list = self.by_subject[subject][a_lab]
            p_idx = a_idx
            while p_idx == a_idx:
                p_idx = self.rng.choice(pos_list)
        else:
            raise NotImplementedError(
                "TripletFrameDataset same_person=False not working."
            )

        # negative: same subject, other label
        n_lab = "ekel" if a_lab == "pain" else "pain"
        n_idx = self.rng.choice(self.by_subject[subject][n_lab])

        xa = self.base[a_idx]
        xp = self.base[p_idx]
        xn = self.base[n_idx]
        
        return xa, xp, xn
    

# same logic as in src/vae/evaluation/vae_eval_encoder.py #

class TemporalAlignedTripletDataset(Dataset):
    """
    Temporal aligned triplets
    take 10 frames per video,
    to be able to compare them to the frame at the same position in another video 
    with the same or different emotions, but same person
    """

    def __init__(
        self,
        frames_root: str,
        transform,
        frames_per_video: int = 10,
        fps: int = 25,
        t_start: float = 1.5,
        t_end: float = 8.5,
        seed: int = 42,
        max_videos_per_bucket: int | None = None,
        same_person: bool = False,
    ):
        self.transform = transform
        self.rng = random.Random(seed)  # reproducible random generator
        self.frames_per_video = int(frames_per_video)
        self.same_person = same_person

        # 1) collect all frame files
        files_all = sorted(glob(os.path.join(frames_root, "**", "*.jpg"), recursive=True))
        if not files_all:
            raise RuntimeError(f"No frames found in {frames_root}")

        # 2) select K frames per video within time window (same as eval)
        selected = select_even_frames_per_video(
            files=files_all,
            frames_per_video=self.frames_per_video,
            fps=fps,
            t_start=t_start,
            t_end=t_end,
        )
        if not selected:
            raise RuntimeError(
                f"No selected frames in {frames_root} (check path / naming / time window)."
            )

        # 3) group selected frames by video and keep them ordered by frame index
        by_vid = defaultdict(list)  # video becomes a dict: vid -> videoid:[paths]; defaultdict = if a key doesn't exist yet, it will create a new empty list for that key
        for p in selected:  # evenly selected frames in list selected
            lab = label_from_filename(p)    # label from filename, e.g. "pain" or "ekel" or "unknown"
            if lab not in ("pain", "ekel"): # has to be exactly "pain" or "ekel", otherwise skip (e.g. "unknown" frames)
                continue
            by_vid[video_id_from_path(p)].append(p) # append path to list of paths for that video id

        # sort every video by frame_index
        for vid in list(by_vid.keys()):
            by_vid[vid] = sorted(by_vid[vid], key=frame_index_from_path)

        # 4) build buckets: (subject, label, t) -> list of (vid, path_at_t)
        # key = (subject, label, t); value = list of tuples (video id, path for frame at time t)
        self.buckets = defaultdict(list) # (subj, lab, t) -> [(vid, path)]
        self.global_buckets = defaultdict(list)  # (lab, t)      -> [(subj, vid, path)]

        for vid, paths in by_vid.items():   # items returns key (video id) and value (frame paths) of dict as tuple
            if len(paths) < self.frames_per_video:
                continue  # safety, if k frames not available
            subj = subject_id_from_path(paths[0])   # first frame path
            lab = label_from_filename(paths[0]) # pain, ekel, unknown

            # add frame at time t to bucket, t is index in selected frames
            for t in range(self.frames_per_video):
                self.buckets[(subj, lab, t)].append((vid, paths[t]))
                self.global_buckets[(lab, t)].append((subj, vid, paths[t]))

        # 5) build anchor list
        # valid anchor requires:
        #   - >=2 videos for same (subject, label, t) to sample positive != anchor video
        #   - >=1 video for (subject, other_label, t) to sample negative
        self.anchors = []
        for (subj, lab, t), items in self.buckets.items():
            other_lab = "ekel" if lab == "pain" else "pain"

            # negative has to exist (at least 1)
            if len(self.buckets.get((subj, other_lab, t), [])) < 1:
                continue

            # positives need >=2 videos in (subj, lab, t)
            if self.same_person:
                if len(items) < 2:
                    continue
            
            # positives from global bucket (lab, t) but other person
            else:
                gb = self.global_buckets.get((lab, t), [])
                if len({s for (s, _, _) in gb}) < 2:
                    continue  # keine zweite Person für diese Emotion+Zeit

            # add one anchor per video
            for vid, _ in items:
                self.anchors.append((subj, lab, t, vid))
        
        if not self.anchors:
            raise RuntimeError("No valid temporal triplet anchors for the chosen same_person setting.")
                               
    def __len__(self):
        return len(self.anchors)

    def _load_image(self, path: str):
        with Image.open(path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            return img

    def __getitem__(self, idx):
        subj, lab, t, vid_a = self.anchors[idx]

        same_bucket = self.buckets[(subj, lab, t)]  # value: list of tupels (vid, frame path); key = (subj, lab, t)
        other_lab = "ekel" if lab == "pain" else "pain"
        other_bucket = self.buckets[(subj, other_lab, t)]

        # anchor path for (subj, lab, t, vid_a)
        a_path = None
        for vid, p in same_bucket:
            if vid == vid_a:
                a_path = p
                break
        if a_path is None:
            # safety fallback
            vid_a, a_path = self.rng.choice(same_bucket)    # random anchor

        # positive: same subject+label+t, but different video
        if self.same_person:
            p_vid, p_path = vid_a, a_path
            tries = 0
            while p_vid == vid_a and tries < 50:
                p_vid, p_path = self.rng.choice(same_bucket)
                tries += 1
            if p_vid == vid_a:
                for v, p in same_bucket:
                    if v != vid_a:
                        p_vid = v
                        p_path = p
                        break
        else:
            # same label+t, but different subject (video can be anything)
            gb = self.global_buckets[(lab, t)]  # [(subj, vid, path)]
            p_subj, p_vid, p_path = subj, vid_a, a_path
            tries = 0
            while (p_subj == subj) and tries < 200:
                p_subj, p_vid, p_path = self.rng.choice(gb)
                tries += 1
            if p_subj == subj:
                # deterministic fallback
                for s, v, p in gb:
                    if s != subj:
                        p_subj, p_vid, p_path = s, v, p
                        break
                if p_subj == subj:
                    raise RuntimeError(f"No cross-subject positive found for (lab={lab}, t={t}).")
            
        # negative: same subject+t, other label
        n_vid, n_path = self.rng.choice(other_bucket)

        xa = self._load_image(a_path)
        xp = self._load_image(p_path)
        xn = self._load_image(n_path)
        
        return xa, xp, xn