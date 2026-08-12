#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


COLUMNS = [
    "vae_model",
    "vae_model_id",
    "checkpoint_epoch",
    "train_level",
    "seed",
    "val_f1_macro",
    "test_f1_macro",
    "frames_per_video",
    "t_start",
    "t_end",
    "metrics_path",
]


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_metric_files(root: Path) -> list[Path]:
    return sorted(root.rglob("metrics_*.json"))


def infer_vae_model(path: Path, data: dict) -> str | None:
    if data.get("model_id") is not None:
        return str(data["model_id"])

    if path.parent.name == "linear_probe":
        return path.parent.parent.name

    return path.parent.name


def to_int_or_none(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def make_row(path: Path) -> dict:
    data = read_json(path)

    return {
        "vae_model": infer_vae_model(path, data),
        "vae_model_id": data.get("model_id"),
        "checkpoint_epoch": data.get("epoch"),
        "train_level": data.get("train_level"),
        "seed": data.get("seed"),
        "val_f1_macro": data.get("val_best_f1_macro"),
        "test_f1_macro": data.get("test_video_f1_macro"),
        "frames_per_video": data.get("frames_per_video"),
        "t_start": data.get("t_start"),
        "t_end": data.get("t_end"),
        "metrics_path": str(path),
    }


def sort_rows(rows: list[dict]) -> list[dict]:
    level_order = {"video": 0, "frame": 1}

    return sorted(
        rows,
        key=lambda r: (
            str(r.get("vae_model") or ""),
            level_order.get(str(r.get("train_level")), 99),
            to_int_or_none(r.get("seed")) if to_int_or_none(r.get("seed")) is not None else -1,
            to_int_or_none(r.get("checkpoint_epoch")) if to_int_or_none(r.get("checkpoint_epoch")) is not None else -1,
            str(r.get("metrics_path") or ""),
        ),
    )


def save_excel(rows: list[dict], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "linear_probe_results"

    ws.append(COLUMNS)

    for row in rows:
        ws.append([row.get(col) for col in COLUMNS])

    for cell in ws[1]:
        cell.font = Font(bold=True)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len("" if cell.value is None else str(cell.value)) for cell in col)
        ws.column_dimensions[col_letter].width = min(max_len + 2, 80)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Root folder containing metrics_*.json files")
    parser.add_argument("--out", required=True, help="Output Excel path")
    args = parser.parse_args()

    metric_files = find_metric_files(Path(args.root))
    if not metric_files:
        raise RuntimeError(f"No metrics_*.json files found under: {args.root}")

    rows = sort_rows([make_row(path) for path in metric_files])
    save_excel(rows, Path(args.out))

    print(f"Found metric files: {len(metric_files)}")
    print(f"Saved Excel: {args.out}")


if __name__ == "__main__":
    main()