"""
Dataset for loading precomputed VAE feature sequences

Each .pt file represents one video and contains a precomputed feature sequence
with shape [T, D], where T is the number of stored sequence positions and D is
the feature dimension.

The sequence is loaded from the generic "x" key when available and falls back
to the legacy "mu" key. Stored sequence positions are returned unchanged.
"""

import os
from glob import glob
import torch
from torch.utils.data import Dataset


class FeatureSequenceDataset(Dataset):
    """
    Loads precomputed sequences:
      item = torch.load(<videoid>.pt)
      item["mu"] : [T, D]       [number of frames, dimension]
      item["y"]  : int (0 oder 1)
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.files = sorted(glob(os.path.join(root_dir, "*.pt")))
        if not self.files:
            raise RuntimeError(f"No .pt files found in {root_dir}")

    def __len__(self):
        return len(self.files)  # number of videos

    
    def __getitem__(self, idx):
        obj = torch.load(self.files[idx]) # load one path file

        if "x" in obj:
            x = obj["x"].float()
        elif "mu" in obj:
            x = obj["mu"].float()  # get saved mu sequence, shape [T, D]
        else:
            raise KeyError(f"No feature key found in {self.files[idx]}. Keys: {list(obj.keys())}")
        
        video_id = obj.get("video_id", os.path.splitext(os.path.basename(self.files[idx]))[0])
        y = int(obj["y"]) # label/class 0 or 1
        return x, y, video_id