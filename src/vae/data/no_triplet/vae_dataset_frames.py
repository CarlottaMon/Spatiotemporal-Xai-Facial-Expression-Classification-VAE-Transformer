import os
from glob import glob
from PIL import Image
from torch.utils.data import Dataset

"""
Dataset: 
- where the data is stored.
- how to load the data.
- how many samples are in the dataset."""


class FrameDataset(Dataset):    # inherits from PyTorch Dataset
    """
    Dataset for video frames used in unsupervised VAE training.
    Load frame data, apply transformations, return as PyTorch tensors.
    Built length and getitem methods for DataLoader compatibility.
    """

    def __init__(self, frame_root, transform=None):
        self.frame_root = frame_root
        self.transform = transform                  # different transformations, resize and to tensor from dataloader

        framepattern = os.path.join(frame_root, "**", "*.jpg") # create path pattern to find all .jpg frames
        frames = glob(framepattern, recursive=True)     # glob searches for all files matching the pattern (jpg), recursively - also in subdirectories
        frames.sort()                                   # sort alphabetically for consistent ordering      

        self.frames = frames    # used for length and getitem

        if len(self.frames) == 0:                   # check if frames were found
            raise RuntimeError(f"No frames found in {frame_root}")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):             # load one specific frame at index
        img = Image.open(self.frames[idx])

        if img.mode != "RGB":
            img = img.convert("RGB")

        if self.transform is not None:              # apply transformations
            img = self.transform(img)

        return img
     