import os
import yaml
from glob import glob

ROOT_DIR = #TODO

# default XAI block
DEFAULT_XAI = {
    "video_id": None,
    "split": "test",
    "out_root": "data/output/xai",
    "save_frames": True,
    "save_video": True,
    "save_json": True,
    "topk": 5,
    "ig_steps": 50,
}

# find all config files
config_paths = glob(os.path.join(ROOT_DIR, "**", "*_config.yaml"), recursive=True)

print(f"Found {len(config_paths)} config files")

updated = 0
skipped = 0

for path in config_paths:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if "config" in data:
        cfg = data["config"]
    else:
        cfg = data

    if "xai" not in cfg or cfg["xai"] is None:
        cfg["xai"] = DEFAULT_XAI
        updated += 1

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    else:
        skipped += 1

print(f"Updated: {updated}")
print(f"Skipped (already had xai): {skipped}")