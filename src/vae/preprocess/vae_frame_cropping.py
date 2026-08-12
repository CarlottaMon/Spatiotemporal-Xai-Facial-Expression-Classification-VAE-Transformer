import os
import csv
from facenet_pytorch import MTCNN
from PIL import Image
import logging
from datetime import datetime

"""
Frame Pre-Processing for VAE training:
Task: Face cropping per frame using MTCNN
Input: subject_split.csv
Output: output_root/{split}/{subject}/{video}/frame.jpg 
"""


class FramePreProcessing:
    
    def __init__(self, input_root, output_root, split_csv, device="cuda", log_dir="logs"):
        self.input_root = input_root
        self.output_root = output_root
        self.device = device
        self.split_csv = split_csv

        os.makedirs(self.output_root, exist_ok=True) # create output root if it doesn't exist
        os.makedirs(log_dir, exist_ok=True) # create log directory if it doesn't exist
    
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(log_dir, f"crop_faces_{timestamp}.log")

        logging.basicConfig(    # configurate logging
            filename=log_path,
            level=logging.INFO, # logging has different levels: DEBUG, INFO, WARNING, ERROR, CRITICAL, here we use INFO and higher
            format="%(asctime)s | %(levelname)s | %(message)s"
        )

        self.logger = logging.getLogger(__name__)
        self.logger.info("Initialized FaceCropper")
        self.logger.info(f"Input root: {self.input_root}")
        self.logger.info(f"Output root: {self.output_root}")
        self.logger.info(f"Split CSV: {self.split_csv}")

        
        self.split_map = self._load_split_map(self.split_csv)   # load .csv file with split subjects

    @staticmethod
    def _load_split_map(split_csv):
        split_map = {}               # dictionary to hold subject_id -> split mapping; e.g. "SUB000006": "train",
        with open(split_csv, "r", newline="") as f:       # read split CSV file
            reader = csv.DictReader(f)
            for row in reader:
                split_map[row["subject_id"]] = row["split"]
        return split_map


    def crop_frames(self):
        """
        Crop faces from frames using MTCNN (Multi-task Cascaded Convolutional Networks).
        """
        mtcnn = MTCNN(      # pretrained CNN for face detection, based on the code from Anna Thaler MA ("Deep Spatiotemporal Learning for Facial Expression Classification: Using an Action Unit-Enhanced CNN-LSTM Network for Video-Based Classification of Pain and Disgust")
            keep_all=False, # only keep the dominant face
            device=self.device
        )

        for subject_id in sorted(os.listdir(self.input_root)): # iterate over subjects
            if subject_id.startswith("."): # skip hidden files
                continue
            


            subject_path = os.path.join(self.input_root, subject_id)    # path to subject directory
            if not os.path.isdir(subject_path):                         # check if it's a directory
                continue

            if subject_id not in self.split_map:
                self.logger.warning(f"Subject '{subject_id}' not in split CSV – skipping.")
                continue
            
            split = self.split_map[subject_id]  # train/val/test

            n_total = 0     # total frames processed
            n_no_face = 0   # frames where no face was detected

            for video_id in sorted(os.listdir(subject_path)): # iterate over videos
                if video_id.startswith("."):
                    continue

                frame_dir = os.path.join(subject_path, video_id)    # subjet -> video directory -> frame directory
                if not os.path.isdir(frame_dir):
                    continue

                out_dir = os.path.join(self.output_root, split, subject_id, video_id)   # create output directory path for cropped faces depending on split, e.g. /data/monath/frames_faces/train/SUB000006/013/

                os.makedirs(out_dir, exist_ok=True)


                for frame_name in sorted(os.listdir(frame_dir)): # iterate over frames
                    if frame_name.startswith("."):
                        continue

                    frame_path = os.path.join(frame_dir, frame_name)

                    try:
                        img = Image.open(frame_path).convert("RGB") # MTCNN needs RGB images
                    except Exception:
                        self.logger.warning(f"Could not open image: {frame_path}")
                        continue

                    boxes, _ = mtcnn.detect(img)        # bounding boxes (used) and confidence scores (not used here)
                    n_total += 1

                    if boxes is None:
                        # no face --> skip frame
                        n_no_face += 1
                        continue

                    # first box = dominant face, bounding box based cutting
                    coords = [] 
                    for b in boxes[0]:  # [0] to access the first, dominant bounding box [x1, y1, x2, y2]
                        coords.append(int(b))
                    # coords[0], coords[1] = top-left corner; coords[2], coords[3] = bottom-right corner

                    face = img.crop((coords[0], coords[1], coords[2], coords[3])) # crop dominant face from image by using bounding box coordinates

                    out_path = os.path.join(out_dir, frame_name) # output path for cropped face
                    face.save(out_path)
                
            self.logger.info(f"[{split}] {subject_id}: {n_total} frames, {n_no_face} without face")



if __name__ == "__main__":
    frames_faces = "/data/monath/frames_faces"
    split_csv = "/data/monath/subject_split.csv"

    processor = FramePreProcessing(
        input_root="/data/monath/frames_frontal_only",
        output_root=frames_faces,
        device="cuda",
        split_csv=split_csv
    )



    # 1) Face cropping
    processor.crop_frames()

