"""
Create batches of variable-length embedding sequences

Sequences are padded with zeros to the longest sequence in the batch
The mask distinguishes existing sequence positions from added padding positions
Real sequence positions are marked as valid and added padding is masked out
"""

import torch
from torch.utils.data import DataLoader
from src.hybrid.data.precomputed.feature_sequence_dataset import FeatureSequenceDataset


# padding with 0s to reach same sequence length for every video
def collate_pad(batch):
    
    """
    Pad embedding sequences within a batch to a common length.

    Args:
        batch: list of (x[N, D], y, video_id) tuples.

    Returns:
        X: [B, N_max, D] padded embedding sequences
        Y: [B] class labels
        mask: [B, N_max], where True marks an existing sequence position
              and False marks added padding
        video_ids: list of video IDs

    Existing sequence positions are marked as True in the mask, while padding
    added by the DataLoader remains False.
    """

    # batch = [(x1, y1),(x2, y2),(x3, y3)] to xs = [x1, x2, x3] and ys = [y1, y2, y3]
    xs = [item[0] for item in batch]    # sequences/videos from one batch
    ys = [item[1] for item in batch]    # labels from one batch
    video_ids = [item[2] for item in batch]

    B = len(xs) # size of batch
    D = xs[0].shape[1]  # embedding dimension of first video
    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)  # length of every sequence
    N_max = int(lengths.max().item())   # number of frames of longest video in batch

    X = torch.zeros(B, N_max, D, dtype=torch.float32)   # 0 tensor for data, length = T_max; X.shape = [B,T_max,D]
    mask = torch.zeros(B, N_max, dtype=torch.bool)  # mask, filled with bool 0 = False
    Y = torch.tensor(ys, dtype=torch.long) # labels tensor, e.g. Y = tensor([0,1,0])

    for i, x in enumerate(xs):      # index, sequence
        t = x.shape[0]              # length of sequence
        X[i, :t] = x                # fill t-positions, e. g. Video1 → X[0,0:40] = embeddings
        mask[i, :t] = True          # stored sequence positions are valid; added padding remains False

    return X, Y, mask, video_ids


def make_loaders(mu_root: str, batch_size=16, num_workers=2):
    train_ds = FeatureSequenceDataset(root_dir=f"{mu_root}/train")
    val_ds   = FeatureSequenceDataset(root_dir=f"{mu_root}/val")
    test_ds  = FeatureSequenceDataset(root_dir=f"{mu_root}/test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              collate_fn=collate_pad)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            collate_fn=collate_pad)

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True,
                             collate_fn=collate_pad)

    return train_loader, val_loader, test_loader