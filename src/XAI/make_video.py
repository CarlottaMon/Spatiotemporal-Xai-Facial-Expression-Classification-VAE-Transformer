from pathlib import Path
import cv2
import re


def _extract_frame_index(filename: str) -> int:
    """
    Extract frame index from filename like:
    sample_frame012_ig0.1234_overlay.png
    """
    match = re.search(r"frame(\d+)", filename)
    if match:
        return int(match.group(1))
    return -1


def make_video_from_frames(
    image_dir,
    out_path,
    fps: int = 25,
):
    """
    Create an MP4 video from saved frame images (not yet with XAI overlays)

    Args:
        image_dir: directory with PNG frames
        out_path:  output .mp4 path
        fps:       25
    """
    image_dir = Path(image_dir)
    out_path = Path(out_path)

    images = sorted(
        [f for f in image_dir.glob("*.png")],
        key=lambda x: _extract_frame_index(x.name)
    )

    if len(images) == 0:
        raise RuntimeError(f"No PNG images found in {image_dir}")

    first = cv2.imread(str(images[0]))
    h, w, _ = first.shape

    video = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    for img_path in images:
        img = cv2.imread(str(img_path))
        video.write(img)

    video.release()

    print(f"[INFO] Video saved to: {out_path}")