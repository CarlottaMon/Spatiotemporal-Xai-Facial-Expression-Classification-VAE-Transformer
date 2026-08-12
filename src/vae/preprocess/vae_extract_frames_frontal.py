import os
import csv
import re
import cv2



class VaePfrDataPreProcessingFrontalOnly:
    """
    Goal:
    - Extract frames ONLY from frontal videos
    - Use *_Kodierungsschluessel.csv as ground truth
    - Save frames with stimuli and camera perspective in filename
    """

    def __init__(self, video_root, output_root, frame_step=1):
        self.video_root = video_root
        self.output_root = output_root
        self.frame_step = frame_step

        os.makedirs(self.output_root, exist_ok=True)

        # logs
        self.subject_logs = []   # one row per subject

    @staticmethod   # doesn't use self
    def parse_from_unkodiert(filename):
        # Example:
        # SUB000005_frontal_druck_pain_D.01
        base = os.path.splitext(filename)[0]    # remove .mp4
        parts = base.split("_") # split by _ --> e.g. subjectID_view_stimulus

        subject_id = parts[0]   # e.g. SUB000005
        view = parts[1]         # e.g. frontal  
        modality = parts[2]     # e.g. druck

        rest = "_".join(parts[3:])

        pain = "none"
        if "no_pain" in rest:
            pain = "no_pain"
        elif "pain" in rest:
            pain = "pain"

        emotion = "none"
        m = re.search(r"(neutral|freude|ekel)", rest)
        if m:
            emotion = m.group(1)

        return subject_id, modality, pain, emotion

    def video_to_frames_frontal(self):
        for file_name in sorted(os.listdir(self.video_root)):

            if not file_name.endswith(".csv"):
                continue
            if file_name.startswith("."):
                continue



            subject_id = file_name.split("_")[0]    # e.g. SUB000005
            csv_path = os.path.join(self.video_root, file_name)
            subject_video_dir = os.path.join(self.video_root, subject_id)

            print(f"Processing subject: {subject_id}")

            # subject counters for logging
            n_csv_rows = 0
            n_frontal_rows = 0
            n_videos_opened = 0
            n_videos_with_frames = 0
            n_frames_total = 0

            errors = []
            warnings = []

            if not os.path.isdir(subject_video_dir):
                errors.append(f"Subject directory missing: {subject_video_dir}")

                self.subject_logs.append({
                    "subject_id": subject_id,
                    "n_csv_rows": 0,
                    "n_frontal_rows": 0,
                    "n_videos_opened": 0,
                    "n_videos_with_frames": 0,
                    "n_frames_total": 0,
                    "n_errors": len(errors),
                    "n_warnings": 0,
                    "errors_joined": " | ".join(errors),
                    "warnings_joined": "",
                })
                continue

            try:
                with open(csv_path, newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f, delimiter=";")

                    # schema check
                    if "unkodiert" not in reader.fieldnames or "kodiert" not in reader.fieldnames:
                        errors.append("CSV schema invalid (missing columns)")
                        raise RuntimeError("Invalid CSV schema")

                    for row in reader:
                        n_csv_rows += 1

                        unk = row["unkodiert"]
                        kod = row["kodiert"]

                        if not unk or not kod:
                            warnings.append("Empty unkodiert/kodiert entry")
                            continue

                        if "frontal" not in unk:    # only frontal videos
                            continue

                        n_frontal_rows += 1

                        try:
                            _, modality, pain, emotion = self.parse_from_unkodiert(unk)
                        except Exception as e:
                            errors.append(f"Parsing failed: {unk} ({e})")
                            continue

                        video_path = os.path.join(subject_video_dir, kod)   # full video path

                        if not os.path.exists(video_path):
                            errors.append(f"Video missing: {video_path}")
                            continue

                        cap = cv2.VideoCapture(video_path)
                        if not cap.isOpened():                              # if isOpened() = false
                            errors.append(f"Cannot open video: {video_path}")
                            continue

                        n_videos_opened += 1

                        video_id = os.path.splitext(kod)[0]
                        out_dir = os.path.join(self.output_root, subject_id, video_id)
                        os.makedirs(out_dir, exist_ok=True)

                        frame_idx = 0   # opened video frame index
                        saved_idx = 0   # saved frame index

                        while True:
                            ret, frame = cap.read()
                            if not ret:     # end of video or frame read error
                                break

                            frame_idx += 1
                            if frame_idx % self.frame_step != 0:
                                continue

                            saved_idx += 1

                            frame_name = (
                                f"{video_id}_frontal_{modality}_{pain}_{emotion}_"  # save metadata in filename
                                f"frame_{saved_idx:06d}.jpg"
                            )
                            frame_path = os.path.join(out_dir, frame_name)

                            ok = cv2.imwrite(frame_path, frame)
                            if not ok:
                                errors.append(f"Failed to write frame: {frame_path}")
                                continue

                        cap.release()

                        if saved_idx == 0:      # silent failure detection
                            errors.append(f"No frames extracted: {video_path}")
                        else:
                            n_videos_with_frames += 1
                            n_frames_total += saved_idx

                            if saved_idx < 50:
                                warnings.append(
                                    f"Unusually few frames ({saved_idx}) in {video_path}"
                                )

            except FileNotFoundError:
                errors.append("Kodierungsschluessel CSV missing")
            except Exception as e:
                errors.append(f"Fatal subject error: {e}")

            self.subject_logs.append({
                "subject_id": subject_id,
                "n_csv_rows": n_csv_rows,
                "n_frontal_rows": n_frontal_rows,
                "n_videos_opened": n_videos_opened,
                "n_videos_with_frames": n_videos_with_frames,
                "n_frames_total": n_frames_total,
                "n_errors": len(errors),
                "n_warnings": len(warnings),
                "errors_joined": " | ".join(errors),
                "warnings_joined": " | ".join(warnings),
            })

    
        print("Finished frontal frame extraction")

        

    def save_logs(self, out_root):
        os.makedirs(out_root, exist_ok=True)

        # subject-level log
        if self.subject_logs:
            subject_csv = os.path.join(out_root, "subject_log.csv")
            with open(subject_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.subject_logs[0].keys())
                writer.writeheader()
                for row in self.subject_logs:
                    writer.writerow(row)

        print("Logs written to:", out_root)


if __name__ == "__main__":
    video_root = "/path/to/videos"
    output_root = "/data/monath/frames_frontal_only"
    log_root = "/data/monath/logs"

    processor = VaePfrDataPreProcessingFrontalOnly(
        video_root=video_root,
        output_root=output_root,
        frame_step=1,
    )

    processor.video_to_frames_frontal()
    processor.save_logs(log_root)