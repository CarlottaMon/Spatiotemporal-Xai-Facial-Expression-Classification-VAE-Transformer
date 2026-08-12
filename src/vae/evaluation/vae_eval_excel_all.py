#!/usr/bin/env python3



from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def load_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as e:
        print(f"[WARN] Could not read JSON: {path} ({e})")
        return None


def to_float(x) -> float | None:
    try:
        return float(x) if x is not None else None
    except Exception:
        return None


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def normalize_model_id(raw) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().removeprefix("model")
    m = re.match(r"^0*(\d+)([A-Za-z]*)$", text)
    return f"model{int(m.group(1)):02d}{m.group(2)}" if m else None


def model_sort_key(model_id: str) -> tuple:
    m = re.match(r"model(\d+)([A-Za-z]*)$", str(model_id))
    return (int(m.group(1)), m.group(2)) if m else (9999, str(model_id))


_FALLBACK_PATTERNS = [
    r"metrics_0*(\d+[A-Za-z]*)_",
    r"vae_model[_-]?0*(\d+[A-Za-z]*)",
    r"model[_-]?0*(\d+[A-Za-z]*)",
    r"/0*(\d+[A-Za-z]*)_vae_betatc_",
]


def infer_model_id(path: Path, eval_root: Path, data: dict) -> str:
    try:
        parts = path.relative_to(eval_root).parts
    except ValueError:
        parts = path.parts

    if parts and (m := re.match(r"^0*(\d+[A-Za-z]*)_vae_betatc_", parts[0])):
        if mid := normalize_model_id(m.group(1)):
            return mid

    if len(parts) >= 2 and parts[1].startswith("vae_betatc_"):
        if mid := normalize_model_id(parts[0]):
            return mid

    if mid := normalize_model_id(data.get("model_id")):
        return mid

    for text in filter(None, [path.name, str(path), data.get("checkpoint"), data.get("ckpt_path")]):
        for pattern in _FALLBACK_PATTERNS:
            if (m := re.search(pattern, str(text))) and (mid := normalize_model_id(m.group(1))):
                return mid

    return "unknown"


_SPLITS = ("train", "val", "test")


def _split_from_parts(parts) -> str | None:
    clean = [str(p).lower().strip() for p in parts]
    return next((s for s in _SPLITS if s in clean), None)


def split_from_path_or_json(path: Path, data: dict) -> str:
    for key in ("split", "split_name", "eval_split", "dataset_split"):
        s = data.get(key)
        if s is not None:
            s = str(s).lower().strip()
            if s in _SPLITS:
                return s

    if s := _split_from_parts(path.parts):
        return s

    name = path.name.lower()
    for s in _SPLITS:
        if re.search(rf"(^|[_\-]){s}([_\-\.]|$)", name):
            return s

    frames_root = data.get("frames_root")
    if frames_root:
        if s := _split_from_parts(Path(str(frames_root)).parts):
            return s

    return "unknown"


def infer_encoder_variant(data: dict, path: Path) -> str:
    for key in ("temporal_aligned", "eval_temporal_aligned"):
        if key in data:
            return "temp_aligned" if data[key] else "base"
    level = str(data.get("eval_level") or data.get("val_level") or "").lower()
    if "temporal_aligned" in level or "tripl" in str(path).lower():
        return "temp_aligned"
    return "base"


def is_reconstruction(data: dict) -> bool:
    return "avg_mse" in data and "avg_recon_loss" in data


def is_encoder(data: dict) -> bool:
    return all(k in data for k in ("cosine_gap", "recall_at_1", "recall_at_5"))


def is_linear_probe(data: dict) -> bool:
    return all(k in data for k in ("seed", "val_best_f1_macro", "test_video_f1_macro"))


def replace_if_newer(store: dict, key: tuple, row: dict, path: Path, label: str):
    old = store.get(key)
    if old is None:
        store[key] = row
        return

    if mtime(path) >= mtime(Path(old["source_path"])):
        print(f"[INFO] Duplicate {label}; using newer:\n  old: {old['source_path']}\n  new: {path}")
        store[key] = row
    else:
        print(f"[INFO] Duplicate {label}; keeping existing:\n  keep: {old['source_path']}\n  skip: {path}")


def _base(model_id: str, path: Path, data: dict) -> dict:
    return {
        "model_id": model_id,
        "frames_root": data.get("frames_root"),
        "checkpoint": data.get("checkpoint"),
        "source_path": str(path),
    }


def build_reconstruction_row(model_id: str, data: dict, path: Path) -> dict:
    return {
        **_base(model_id, path, data),
        "split": split_from_path_or_json(path, data),
        "avg_mse": to_float(data.get("avg_mse")),
        "avg_recon_loss": to_float(data.get("avg_recon_loss")),
        "avg_loss": to_float(data.get("avg_loss")),
        "avg_kld": to_float(data.get("avg_kld")),
        "avg_tc": to_float(data.get("avg_tc")),
        "avg_mi": to_float(data.get("avg_mi")),
        "n_images": data.get("n_images"),
        "img_size": data.get("img_size"),
        "latent_dim": data.get("latent_dim"),
        "alpha": data.get("alpha"),
        "beta": data.get("beta"),
        "gamma": data.get("gamma"),
    }


def build_encoder_row(model_id: str, data: dict, path: Path) -> dict:
    return {
        **_base(model_id, path, data),
        "variant": infer_encoder_variant(data, path),
        "split": split_from_path_or_json(path, data),
        "cosine_gap": to_float(data.get("cosine_gap")),
        "recall_at_1": to_float(data.get("recall_at_1")),
        "recall_at_5": to_float(data.get("recall_at_5")),
        "cosine_same_mean": to_float(data.get("cosine_same_mean")),
        "cosine_diff_mean": to_float(data.get("cosine_diff_mean")),
        "n_same_pairs": data.get("n_same_pairs", data.get("sample_pairs_effective_same")),
        "n_diff_pairs": data.get("n_diff_pairs", data.get("sample_pairs_effective_diff")),
        "n_embeddings": data.get("n_frames_used", data.get("n_embeddings")),
        "dispersion_mean": to_float(data.get("dispersion_mean", data.get("avg_dispersion"))),
        "smoothness_mean": to_float(data.get("smoothness_mean", data.get("avg_temporal_smoothness"))),
        "frames_per_video": data.get("frames_per_video"),
        "sample_pairs": data.get("sample_pairs"),
        "seed": data.get("seed"),
        "eval_level": data.get("eval_level") or data.get("val_level"),
    }


def build_linear_probe_row(model_id: str, data: dict, path: Path) -> dict:
    return {
        "model_id": model_id,
        "seed": data.get("seed"),
        "epoch": data.get("epoch"),
        "val_best_f1_macro": to_float(data.get("val_best_f1_macro")),
        "test_video_f1_macro": to_float(data.get("test_video_f1_macro")),
        "test_video_acc": to_float(data.get("test_video_acc")),
        "train_level": data.get("train_level"),
        "l2_norm": data.get("l2_norm"),
        "frames_per_video": data.get("frames_per_video"),
        "fps": data.get("fps"),
        "t_start": data.get("t_start"),
        "t_end": data.get("t_end"),
        "select_frame_at_sec": data.get("select_frame_at_sec"),
        "source_path": str(path),
    }


_HEADER_FILL = PatternFill("solid", fgColor="D9EAF7")
_HEADER_FONT = Font(bold=True)


def write_sheet(ws, rows: list[dict], preferred_headers: list[str]):
    all_keys = {k for row in rows for k in row}
    headers = preferred_headers + sorted(all_keys - set(preferred_headers))
    ws.append(headers)

    for cell in ws[1]:
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL

    for row in rows:
        ws.append([row.get(h) for h in headers])

    ws.freeze_panes = "A2"
    if rows:
        ws.auto_filter.ref = ws.dimensions

    for i, header in enumerate(headers, 1):
        col = get_column_letter(i)
        width = max((len(str(c.value)) for c in ws[col] if c.value is not None), default=len(header))
        ws.column_dimensions[col].width = min(width + 2, 70)


_RECON_HEADERS = [
    "model_id", "split",
    "avg_mse", "avg_recon_loss", "avg_loss", "avg_kld", "avg_tc", "avg_mi",
    "n_images", "img_size", "latent_dim", "alpha", "beta", "gamma",
    "frames_root", "checkpoint", "source_path",
]

_ENCODER_HEADERS = [
    "model_id", "variant", "split",
    "cosine_gap", "recall_at_1", "recall_at_5", "cosine_same_mean", "cosine_diff_mean",
    "n_same_pairs", "n_diff_pairs", "n_embeddings", "dispersion_mean", "smoothness_mean",
    "frames_per_video", "sample_pairs", "seed", "eval_level",
    "frames_root", "checkpoint", "source_path",
]

_LINEAR_HEADERS = [
    "model_id", "seed", "epoch",
    "val_best_f1_macro", "test_video_f1_macro", "test_video_acc",
    "train_level", "l2_norm", "frames_per_video", "fps",
    "t_start", "t_end", "select_frame_at_sec", "source_path",
]


def save_excel(recon_rows, encoder_base_rows, encoder_temp_rows, linear_rows, out_xlsx: Path):
    wb = Workbook()
    sheets = [
        ("reconstruction_metrics", recon_rows, _RECON_HEADERS),
        ("encoder_base", encoder_base_rows, _ENCODER_HEADERS),
        ("encoder_temp_aligned", encoder_temp_rows, _ENCODER_HEADERS),
        ("linear_probe_by_seed", linear_rows, _LINEAR_HEADERS),
    ]

    for i, (title, rows, headers) in enumerate(sheets):
        ws = wb.active if i == 0 else wb.create_sheet()
        ws.title = title
        write_sheet(ws, rows, headers)

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)


def _sort_rows(rows, extra_keys=()):
    return sorted(
        rows,
        key=lambda r: (model_sort_key(r["model_id"]),) + tuple(str(r.get(k, "")) for k in extra_keys),
    )


def warn_missing_splits(rows: list[dict], sheet_name: str):
    by_model = {}
    for row in rows:
        by_model.setdefault(row["model_id"], set()).add(row.get("split"))

    for model_id, splits in sorted(by_model.items(), key=lambda x: model_sort_key(x[0])):
        missing = {"train", "val", "test"} - splits
        if missing:
            print(f"[WARN] {sheet_name}: {model_id} missing {sorted(missing)}; found {sorted(splits)}")


def iter_records(data: dict):
    if isinstance(data.get("splits"), dict):
        base = {k: v for k, v in data.items() if k != "splits"}
        for split_name in _SPLITS:
            split_data = data["splits"].get(split_name)
            if isinstance(split_data, dict):
                record = dict(base)
                record.update(split_data)
                record["split"] = split_name
                yield record
        return

    if isinstance(data.get("results"), list):
        base = {k: v for k, v in data.items() if k != "results"}
        for item in data["results"]:
            if isinstance(item, dict):
                record = dict(base)
                record.update(item)
                yield record
        return

    nested_splits = [s for s in _SPLITS if s in data and isinstance(data[s], dict)]
    if nested_splits:
        for s in nested_splits:
            flat = {k: v for k, v in data.items() if not isinstance(v, dict)}
            flat.update(data[s])
            flat["split"] = s
            yield flat
        return

    yield data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_root", required=True)
    parser.add_argument("--out_xlsx", required=True)
    args = parser.parse_args()

    eval_root = Path(args.eval_root).resolve()
    out_xlsx = Path(args.out_xlsx).resolve()

    if not eval_root.exists():
        raise FileNotFoundError(eval_root)

    recon_by_key = {}
    encoder_base_by_key = {}
    encoder_temp_by_key = {}
    linear_by_key = {}

    counts = dict.fromkeys(
        ["json", "reconstruction", "encoder_base", "encoder_temp", "linear_probe", "other", "unknown_model_id"],
        0,
    )

    for path in sorted(eval_root.rglob("*.json")):
        data = load_json(path)
        if data is None:
            continue

        counts["json"] += 1
        model_id = infer_model_id(path, eval_root, data)

        if model_id == "unknown":
            counts["unknown_model_id"] += 1
            print(f"[WARN] Could not infer model_id: {path}")

        processed_any = False
        
        for record in iter_records(data):
            if is_reconstruction(record):
                row = build_reconstruction_row(model_id, record, path)
                key = (model_id, row["split"])
                replace_if_newer(recon_by_key, key, row, path, f"reconstruction {key}")
                counts["reconstruction"] += 1
                processed_any = True

            elif is_encoder(record):
                row = build_encoder_row(model_id, record, path)
                key = (model_id, row["split"])
                variant = row["variant"]
                store = encoder_temp_by_key if variant == "temp_aligned" else encoder_base_by_key
                replace_if_newer(store, key, row, path, f"encoder {variant} {key}")
                counts["encoder_temp" if variant == "temp_aligned" else "encoder_base"] += 1
                processed_any = True

            elif is_linear_probe(record):
                row = build_linear_probe_row(model_id, record, path)
                linear_by_key[(model_id, row["seed"], row["epoch"], row["source_path"])] = row
                counts["linear_probe"] += 1
                processed_any = True

        if not processed_any:
            counts["other"] += 1

    recon_rows = _sort_rows(recon_by_key.values(), ("split",))
    encoder_base_rows = _sort_rows(encoder_base_by_key.values(), ("split",))
    encoder_temp_rows = _sort_rows(encoder_temp_by_key.values(), ("split",))

    linear_rows = sorted(
        linear_by_key.values(),
        key=lambda r: (
            model_sort_key(r["model_id"]),
            int(r["seed"]) if str(r.get("seed", "")).isdigit() else str(r.get("seed", "")),
            str(r.get("epoch", "")),
            str(r.get("source_path", "")),
        ),
    )

    warn_missing_splits(recon_rows, "reconstruction_metrics")
    warn_missing_splits(encoder_base_rows, "encoder_base")
    warn_missing_splits(encoder_temp_rows, "encoder_temp_aligned")

    save_excel(recon_rows, encoder_base_rows, encoder_temp_rows, linear_rows, out_xlsx)

    pad = 28
    print("\nDone.")

    for label, key in [
        ("JSON files scanned", "json"),
        ("Reconstruction files", "reconstruction"),
        ("Encoder base files", "encoder_base"),
        ("Encoder temp aligned files", "encoder_temp"),
        ("Linear probe files", "linear_probe"),
        ("Other JSON files skipped", "other"),
        ("Unknown model_id files", "unknown_model_id"),
    ]:
        print(f"  {label:<{pad}} {counts[key]}")

    print()

    for label, rows in [
        ("Recon rows exported", recon_rows),
        ("Encoder base rows exported", encoder_base_rows),
        ("Encoder temp rows exported", encoder_temp_rows),
        ("Linear probe rows exported", linear_rows),
    ]:
        print(f"  {label:<{pad}} {len(rows)}")

    print(f"  {'Saved Excel':<{pad}} {out_xlsx}")


if __name__ == "__main__":
    main()