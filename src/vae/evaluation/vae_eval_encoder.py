#!/usr/bin/env python3

import os, time, sys, json, random
from glob import glob
from collections import Counter
from dataclasses import dataclass
from typing import Optional
from tqdm import tqdm 

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from src.vae.configs.vae_config import parse_args
from src.utils.frame_indexing import (
    label_from_filename,
    subject_id_from_path,
    video_id_from_path,
    frame_index_from_path,
    select_even_frames_per_video,
)
from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE

print("RUNNING FILE:", __file__)
print("MTIME:", time.ctime(os.path.getmtime(__file__)))
print("BetaTCVAE from:", BetaTCVAE.__module__)


@dataclass
class FrameMeta:
    embeddings: torch.Tensor
    paths: list[str]
    keys: list[str]
    subjects: list[str]
    videos: list[str]
    frameix: list[int]

    @property
    def n(self) -> int:
        return self.embeddings.size(0)


class ImageDataset(Dataset):
    def __init__(self, files: list[str], transform):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fp = self.files[idx]
        with Image.open(fp) as img:
            x = self.transform(img.convert("RGB"))
        return x, fp


def load_model(cfg, ckpt_path: str, device: torch.device) -> BetaTCVAE:
    model = BetaTCVAE(
        in_channels=cfg.model.in_channels,
        latent_dim=cfg.model.latent_dim,
        hidden_dims=cfg.model.hidden_dims,
        anneal_steps=1,
        alpha=cfg.model.alpha,
        beta=cfg.model.beta,
        gamma=cfg.model.gamma,
    )

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    model_keys, ckpt_keys = set(model.state_dict()), set(state)
    print("Model-only keys:", sorted(model_keys - ckpt_keys)[:50])
    print("Ckpt-only keys: ", sorted(ckpt_keys - model_keys)[:50])

    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

@torch.no_grad()
def get_embeddings(
    model: BetaTCVAE,
    dataloader: DataLoader,
    device: torch.device,
    max_images: Optional[int] = None,
) -> tuple[torch.Tensor, list[str]]:
    all_mu, all_paths = [], []

    for x, fp in tqdm(dataloader, desc="Encoding frames"):
        mu, _ = model.encode(x.to(device))
        all_mu.append(mu.cpu())
        all_paths.extend(fp)
        if max_images and len(all_paths) >= max_images:
            break

    embeddings = torch.cat(all_mu)[:max_images]
    paths = all_paths[:max_images]
    return F.normalize(embeddings, dim=1), paths


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum())


def prepare_meta(embeddings: torch.Tensor, paths: list[str], debug: bool = True) -> Optional[FrameMeta]:
    keys_all = [label_from_filename(p) for p in paths]

    if debug:
        print("Labels before filter:", Counter(keys_all))
        examples = [p for p, k in zip(paths, keys_all) if k == "pain"][:5]
        print("Beispiel-Pfade 'pain':", [os.path.basename(p) for p in examples])

    keep = [i for i, k in enumerate(keys_all) if k in ("pain", "ekel")]
    if not keep:
        return None

    idx = torch.tensor(keep)
    return FrameMeta(
        embeddings=embeddings[idx],
        paths=[paths[i] for i in keep],
        keys=[keys_all[i] for i in keep],
        subjects=[subject_id_from_path(paths[i]) for i in keep],
        videos=[video_id_from_path(paths[i]) for i in keep],
        frameix=[frame_index_from_path(paths[i]) for i in keep],
    )


def compute_per_video_stats(meta: FrameMeta) -> tuple[list, list]:
    by_vid: dict[str, list[int]] = {}
    for i, v in enumerate(meta.videos):
        by_vid.setdefault(v, []).append(i)

    disp_list, smooth_list = [], []

    for v, idxs in by_vid.items():
        if len(idxs) < 2:
            continue

        idxs = sorted(idxs, key=lambda k: meta.frameix[k])
        E = meta.embeddings[idxs]

        sim = E @ E.t()
        K = E.size(0)

        pair_dists = [1 - float(sim[a, b]) for a in range(K) for b in range(a + 1, K)]
        step_dists = [1 - float(sim[t, t + 1]) for t in range(K - 1)]

        dispersion = _mean(pair_dists)
        smoothness = _mean(step_dists)

        disp_list.append(dispersion)
        smooth_list.append(smoothness)

    return disp_list, smooth_list


def _sample_pairs(
    embeddings: torch.Tensor,
    pick_fn,
    n_pairs_per_group: int,
    attempts_factor: int = 20,
) -> tuple[list[float], list[float]]:
    same_sims, diff_sims = [], []
    seen_same, seen_diff = set(), set()

    def _try_add(seen, sims, i, j) -> bool:
        key = (min(i, j), max(i, j))
        if key in seen:
            return False
        seen.add(key)
        sims.append(_cosine(embeddings[i], embeddings[j]))
        return True

    for diff_label, seen, sims in [(False, seen_same, same_sims), (True, seen_diff, diff_sims)]:
        target = n_pairs_per_group
        attempts = 0
        max_attempts = max(target * attempts_factor, 1000)

        while len(sims) < target and attempts < max_attempts:
            pair = pick_fn(diff_label=diff_label)
            attempts += 1
            if pair is None:
                continue
            i, j = pair
            _try_add(seen, sims, i, j)

    return same_sims, diff_sims


def compute_pair_metrics(
    meta: FrameMeta,
    sample_pairs: int = 50000,
    seed: int = 0,
    temporal_aligned: bool = False,
) -> dict:
    rng = random.Random(seed)

    by_subj_lab: dict[tuple[str, str], list[int]] = {}
    by_subj_other: dict[tuple[str, str], list[int]] = {}

    for i, (s, k) in enumerate(zip(meta.subjects, meta.keys)):
        by_subj_lab.setdefault((s, k), []).append(i)

    for i, (s, k) in enumerate(zip(meta.subjects, meta.keys)):
        other = "ekel" if k == "pain" else "pain"
        by_subj_other.setdefault((s, k), by_subj_lab.get((s, other), []))

    valid_same_anchors = [
        i for i in range(meta.n)
        if len([j for j in by_subj_lab[(meta.subjects[i], meta.keys[i])] if meta.videos[j] != meta.videos[i]]) > 0
    ]
    valid_diff_anchors = [
        i for i in range(meta.n)
        if len([j for j in by_subj_other.get((meta.subjects[i], meta.keys[i]), []) if meta.videos[j] != meta.videos[i]]) > 0
    ]

    def pick_pair(diff_label: bool):
        anchors = valid_diff_anchors if diff_label else valid_same_anchors
        if not anchors:
            return None

        i = rng.choice(anchors)
        subj = meta.subjects[i]
        lab = meta.keys[i]

        if diff_label:
            candidates = by_subj_other.get((subj, lab), [])
        else:
            candidates = by_subj_lab.get((subj, lab), [])

        candidates = [j for j in candidates if meta.videos[j] != meta.videos[i]]

        if temporal_aligned:
            candidates = [j for j in candidates if meta.frameix[j] == meta.frameix[i]]

        if not candidates:
            return None

        j = rng.choice(candidates)
        return i, j

    n_pairs_per_group = sample_pairs // 2

    same_sims, diff_sims = _sample_pairs(
        embeddings=meta.embeddings,
        pick_fn=pick_pair,
        n_pairs_per_group=n_pairs_per_group,
    )

    cosine_same = _mean(same_sims)
    cosine_diff = _mean(diff_sims)
    cosine_gap = cosine_same - cosine_diff

    return {
        "cosine_same_mean": cosine_same,
        "cosine_diff_mean": cosine_diff,
        "cosine_gap": cosine_gap,
        "n_same_pairs": len(same_sims),
        "n_diff_pairs": len(diff_sims),
        "sample_pairs_effective_same": len(same_sims),
        "sample_pairs_effective_diff": len(diff_sims),
    }


def recall_at_k(
    meta: FrameMeta,
    k: int = 1,
    temporal_aligned: bool = False,
) -> float:
    by_subj: dict[str, list[int]] = {}
    for i, s in enumerate(meta.subjects):
        by_subj.setdefault(s, []).append(i)

    correct = 0
    total = 0

    for _, idxs in by_subj.items():
        if len(idxs) < 2:
            continue

        E = meta.embeddings[idxs]
        sim = E @ E.t()

        for i_local, i_global in enumerate(idxs):
            sim[i_local, i_local] = -1.0

            for j_local, j_global in enumerate(idxs):
                if i_local == j_local:
                    continue
                if meta.videos[i_global] == meta.videos[j_global]:
                    sim[i_local, j_local] = -1.0
                    continue
                if temporal_aligned and meta.frameix[i_global] != meta.frameix[j_global]:
                    sim[i_local, j_local] = -1.0

            topk = sim[i_local].topk(k=min(k, len(idxs))).indices.tolist()
            found = any(meta.keys[idxs[j_local]] == meta.keys[i_global] for j_local in topk)
            correct += int(found)
            total += 1

    return correct / max(total, 1)


def get_model_name(ckpt_path: str) -> str:
    return os.path.basename(os.path.dirname(ckpt_path))


def get_model_id(model_name: str) -> str:
    return model_name.split("_")[0] if "_" in model_name else model_name


def get_eval_level(temporal_aligned: bool) -> str:
    if temporal_aligned:
        return "frame_level_same_subject_diff_video_temporal_aligned"
    return "frame_level_same_subject_diff_video"


def resolve_splits() -> list[str]:
    return ["train", "val", "test"]


def evaluate_split(cfg, enc_cfg, model, device, split_name: str, transform):
    split_root = os.path.join(cfg.data.frames_root, split_name)

    files = sorted(glob(os.path.join(split_root, "**", "*.jpg"), recursive=True))

    if cfg.data.frames_per_video is not None and cfg.data.frames_per_video > 0:
        files = select_even_frames_per_video(
            files=files,
            frames_per_video=cfg.data.frames_per_video,
            fps=cfg.data.fps,
            t_start=cfg.data.t_start,
            t_end=cfg.data.t_end,
        )

    dl = DataLoader(
        ImageDataset(files, transform),
        batch_size=enc_cfg.batch_size,
        shuffle=False,
        num_workers=enc_cfg.num_workers,
        pin_memory=True,
    )

    embeddings, paths = get_embeddings(
        model=model,
        dataloader=dl,
        device=device,
        max_images=enc_cfg.max_images,
    )

    meta = prepare_meta(embeddings, paths, debug=enc_cfg.debug)
    if meta is None:
        raise RuntimeError("No pain/ekel frames available after filtering.")

    pair_metrics = compute_pair_metrics(
        meta=meta,
        sample_pairs=enc_cfg.sample_pairs,
        seed=enc_cfg.seed,
        temporal_aligned=enc_cfg.temporal_aligned,
    )

    r1 = recall_at_k(meta, k=1, temporal_aligned=enc_cfg.temporal_aligned)
    r5 = recall_at_k(meta, k=5, temporal_aligned=enc_cfg.temporal_aligned)

    disp_list, smooth_list = compute_per_video_stats(meta)

    results = {
        **pair_metrics,
        "recall_at_1": r1,
        "recall_at_5": r5,
        "avg_dispersion": _mean(disp_list),
        "avg_temporal_smoothness": _mean(smooth_list),
        "n_frames_used": meta.n,
        "temporal_aligned": enc_cfg.temporal_aligned,
        "split": split_name,
        "frames_root": split_root,
        "checkpoint": enc_cfg.ckpt_path,
        "eval_level": get_eval_level(enc_cfg.temporal_aligned),
        "frames_per_video": cfg.data.frames_per_video,
        "sample_pairs": enc_cfg.sample_pairs,
        "seed": enc_cfg.seed,
    }

    return results

def main():
    cfg = parse_args()
    enc_cfg = cfg.evaluation.encoder

    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    model_name = get_model_name(enc_cfg.ckpt_path)
    model_id = get_model_id(model_name)

    variant = "temporal_aligned" if enc_cfg.temporal_aligned else "base"

    out_root = os.path.join(cfg.evaluation.out_dir, model_id)
    os.makedirs(out_root, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((cfg.data.img_size, cfg.data.img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    model = load_model(cfg, enc_cfg.ckpt_path, device)

    split_results = {}

    for split_name in resolve_splits():
        print(f"\n===== ENCODER EVAL: {split_name} | {variant} =====")

        results = evaluate_split(
            cfg=cfg,
            enc_cfg=enc_cfg,
            model=model,
            device=device,
            split_name=split_name,
            transform=transform,
        )

        split_results[split_name] = results
        print(json.dumps(results, indent=2, ensure_ascii=False))

    output = {
        "model_id": model_id,
        "model_name": model_name,
        "checkpoint": enc_cfg.ckpt_path,
        "encoder_variant": variant,
        "temporal_aligned": enc_cfg.temporal_aligned,
        "eval_level": get_eval_level(enc_cfg.temporal_aligned),
        "splits": split_results,
    }

    metrics_path = os.path.join(out_root, f"encoder_{variant}.json")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {metrics_path}")
if __name__ == "__main__":
    main()
