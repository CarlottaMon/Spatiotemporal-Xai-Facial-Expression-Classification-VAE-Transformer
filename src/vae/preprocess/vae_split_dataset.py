import os
import random
import csv

"""
Subject-wise split of frames into train, val, test sets into 80/10/10
"""


class DatasetSplitter:
    
    def __init__(self, input_root,  seed=42, train_ratio=0.8, val_ratio=0.1):
        self.input_root = input_root
        self.seed = seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

    def split_dataset(self, output_csv):
        """
        subject wise split into train, val, test sets
        """
        random.seed(self.seed)

        subjects = []                     # list to hold subject names
        for name in os.listdir(self.input_root):    # iterate over entries in input root (subject names)
            if name.startswith("."):                # filter out hidden files
                continue
            full_path = os.path.join(self.input_root, name)
            if os.path.isdir(full_path):                    # check if it's a directory
                subjects.append(name)
                
        subjects = sorted(subjects)                     # sort subjects for reproducibility
        random.shuffle(subjects)                        # shuffle subjects randomly determined by seed

        n_total = len(subjects)
        n_train = int(n_total * self.train_ratio)       # e. g. 0.8*total subjects
        n_val = int(n_total * self.val_ratio)

        train_subjects = subjects[:n_train]                 # first n_train subjects from behinning until n_train
        val_subjects = subjects[n_train:n_train + n_val]    # next n_val subjects, including n_train until, not including (n_train + n_val)
        test_subjects = subjects[n_train + n_val:]          # remaining subjects

        with open(output_csv, "w", newline="") as f:        # open output CSV file for writing as f
            writer = csv.writer(f)                          # create CSV writer object
            writer.writerow(["subject_id", "split"])        # write header

            for s in train_subjects:                        # write line for each subject and its split
                writer.writerow([s, "train"])
            for s in val_subjects:
                writer.writerow([s, "val"])
            for s in test_subjects:
                writer.writerow([s, "test"])

        print(f"Split saved to {output_csv}")


if __name__ == "__main__":
    video_root = "/path/to/videos"
    frames_raw = "data/monath/frames_raw"
    frames_faces = "/data/monath/frames_faces"
    split_csv = "/data/monath/subject_split.csv"

    processor = DatasetSplitter(
        input_root="/data/monath/frames_frontal_only"
    )

    # 1) Subject-wise split
    processor.split_dataset(split_csv)

