import os, sys
import glob
import random
import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from src.vae.configs.vae_config import parse_args
from src.vae.data.no_triplet.vae_dataloader_frames import vae_dataloader
from src.vae.data.triplet.vae_dataset_tripl import TripletFrameDataset, TemporalAlignedTripletDataset
from src.utils.frame_indexing import label_from_filename

from extern.utils.early_stopping import EarlyStopper

from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE

"""
## Script ##
 to train a Beta-TCVAE (Total Correlation Variational Autoencoder) on cropped face frames. 

## Explanations ##
    # Loss of Beta-TCVAE components: 
        L = Reconstruction
        + α · MI
        + β · TC
        + γ · DW-KL
    # Reconstruction Loss = Measures how well the VAE reconstructs the input data.
    # KL Divergence Loss = Kullback-Leibler divergence between the learned latent distribution and the prior distribution (usually a standard normal).
    # M_N = M over N, proportion of the dataset represented by minibatch (M_N = batch_size / dataset_size) = batch ratio to dataset size
    # MI = Mutual Information between input and latent variables, dependency measure, weighted by alpha
    # TC = Total Correlation or Multivariate Mutual Information, measures dependence among latent dimensions, weigthed by beta, lower dependency = better disentanglement
    # DW_KL = Dimension-wise KL divergence, weighted by gamma, stabilized latent space
--> Kingma & Welling (2013): Auto-Encoding Variational Bayes
Chen et al. “Isolating Sources of Disentanglement in VAEs” (2019)


## Variants Overview ##
Training:
- use_triplet=False → Standard VAE
- use_triplet=True → + Triplet Loss

Triplet:
- mode: single_frame / temporal_aligned
- pairing: same_person / different_person

Loss:
- VAE: Recon + α·MI + β·TC + γ·KL
- + Triplet: L_total = L_VAE + λ·L_triplet
"""


def triplet_loss(mu_a, mu_p, mu_n, margin=0.2):
    # L2-Normalize
    a = F.normalize(mu_a, dim=1)
    p = F.normalize(mu_p, dim=1)
    n = F.normalize(mu_n, dim=1)

    # Cosine similarity, dot product of normalized vectors
    cos_ap = (a * p).sum(dim=1)
    cos_an = (a * n).sum(dim=1)

    # cosine distance
    d_ap = 1.0 - cos_ap
    d_an = 1.0 - cos_an

    # triplet loss with margin
    triplet_loss = F.relu(d_ap - d_an + margin).mean()

    cos_ap_m = cos_ap.mean().item()
    cos_an_m = cos_an.mean().item()
    cos_gap = cos_ap_m - cos_an_m

    return triplet_loss, cos_ap_m, cos_an_m, cos_gap


# Reproducibility / Seeds
def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def latest_run_dir(out_base: str, prefix: str):
    runs = glob.glob(os.path.join(out_base, f"{prefix}_vae_betatc_*"))
    if not runs:
        return None
    return max(runs, key=os.path.getmtime)


# Checkpointing
def save_checkpoint(path, model, optimizer, epoch_next, global_step, early_stopper, hparams):
    # save full training state
    ckpt = {
        "epoch": epoch_next,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "hparams": hparams,
        "rng_states": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "random": random.getstate(),
        },
        "early_stopper": early_stopper.state_dict() if early_stopper is not None else None,
        "model_extra": {
            "num_iter": getattr(model, "num_iter", None)
        },
    }
    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer, device="cpu"):
    """
    Load training state and return start_epoch, global_step, early_state, hparams.
    """
    ckpt = torch.load(path, map_location=device)

    model.load_state_dict(ckpt["model_state_dict"])
    extra = ckpt.get("model_extra", {})
    if extra.get("num_iter") is not None and hasattr(model, "num_iter"):
        model.num_iter = extra["num_iter"]

    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # Restore RNG (Random Number Generator State)
    rng = ckpt.get("rng_states", {})

    torch_state = rng.get("torch", None)
    if torch_state is not None:
        try:
            torch_state = torch.as_tensor(torch_state, dtype=torch.uint8).cpu()
            torch.set_rng_state(torch_state)
        except Exception as e:
            print(f"[WARN] Could not restore torch RNG state: {e}")

    if torch.cuda.is_available() and rng.get("cuda") is not None:
        try:
            cuda_states = []
            for s in rng["cuda"]:
                if s is None:
                    cuda_states.append(None)
                else:
                    cuda_states.append(torch.as_tensor(s, dtype=torch.uint8).cpu())
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception as e:
            print(f"[WARN] Could not restore CUDA RNG state: {e}")

    if rng.get("numpy") is not None:
        try:
            np.random.set_state(rng["numpy"])
        except Exception as e:
            print(f"[WARN] Could not restore numpy RNG state: {e}")

    if rng.get("random") is not None:
        try:
            random.setstate(rng["random"])
        except Exception as e:
            print(f"[WARN] Could not restore random RNG state: {e}")

    start_epoch = int(ckpt.get("epoch", 0))
    global_step = int(ckpt.get("global_step", 0))
    early_state = ckpt.get("early_stopper", None)
    hparams = ckpt.get("hparams", None)

    return start_epoch, global_step, early_state, hparams


def get_config_path():
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--config="):
            return arg.split("=", 1)[1]
    raise RuntimeError("Could not find --config in argv.")


def get_config_prefix(config_path: str):
    stem = Path(config_path).stem
    return stem.split("_")[0]


def build_output_dir(out_base: str, config_prefix: str):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.path.join(out_base, f"{config_prefix}_vae_betatc_{timestamp}")
    os.makedirs(out_root, exist_ok=True)
    return out_root


def build_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def build_model(cfg, anneal_steps, device):
    model = BetaTCVAE(
        in_channels=cfg.model.in_channels,
        latent_dim=cfg.model.latent_dim,
        hidden_dims=cfg.model.hidden_dims,
        anneal_steps=anneal_steps,
        alpha=cfg.model.alpha,
        beta=cfg.model.beta,
        gamma=cfg.model.gamma,
    ).to(device)
    return model


def build_frame_loaders(cfg):
    train_loader, val_loader, test_loader = vae_dataloader(
        frames_faces_root=cfg.data.frames_root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        img_size=cfg.data.img_size,
        limit_frames=cfg.data.limit_frames,
        fps=cfg.data.fps,
        start_sec=cfg.data.t_start,
        end_sec=cfg.data.t_end,
        stride=cfg.data.stride,
    )

    dataset_size = len(train_loader.dataset)

    return train_loader, val_loader, test_loader, dataset_size


def build_triplet_frame_loaders(cfg):
    train_loader_base, val_loader_base, test_loader_base = vae_dataloader(
        frames_faces_root=cfg.data.frames_root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        img_size=cfg.data.img_size,
        limit_frames=cfg.data.limit_frames,
        fps=cfg.data.fps,
        start_sec=cfg.data.t_start,
        end_sec=cfg.data.t_end,
        stride=cfg.data.stride,
    )

    if cfg.triplet.pairing != "same_person":
        raise NotImplementedError("TripletFrameDataset supports only pairing='same_person'.")

    train_ds = TripletFrameDataset(
        base_ds=train_loader_base.dataset,
        label_fn=label_from_filename,
        seed=cfg.training.seed,
        same_person=True,
    )

    val_ds = TripletFrameDataset(
        base_ds=val_loader_base.dataset,
        label_fn=label_from_filename,
        seed=cfg.training.seed + 1,
        same_person=True,
    )

    test_ds = TripletFrameDataset(
        base_ds=test_loader_base.dataset,
        label_fn=label_from_filename,
        seed=cfg.training.seed + 2,
        same_person=True,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.data.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    if hasattr(train_loader.dataset, "base"):
        dataset_size = len(train_loader.dataset.base.frames)
    else:
        dataset_size = len(train_loader.dataset.frames)

    return train_loader, val_loader, test_loader, dataset_size


def build_temporal_triplet_loaders(cfg):
    transform = build_transform(cfg.data.img_size)
    same_person = cfg.triplet.pairing == "same_person"

    train_root = os.path.join(cfg.data.frames_root, "train")
    val_root = os.path.join(cfg.data.frames_root, "val")
    test_root = os.path.join(cfg.data.frames_root, "test")

    frames_per_video = cfg.triplet.frames_per_video if cfg.triplet.frames_per_video is not None else cfg.data.frames_per_video

    train_ds = TemporalAlignedTripletDataset(
        frames_root=train_root,
        transform=transform,
        frames_per_video=frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
        seed=cfg.training.seed,
        max_videos_per_bucket=None,
        same_person=same_person,
    )

    val_ds = TemporalAlignedTripletDataset(
        frames_root=val_root,
        transform=transform,
        frames_per_video=frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
        seed=cfg.training.seed + 1,
        max_videos_per_bucket=None,
        same_person=same_person,
    )

    test_ds = TemporalAlignedTripletDataset(
        frames_root=test_root,
        transform=transform,
        frames_per_video=frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
        seed=cfg.training.seed + 2,
        max_videos_per_bucket=None,
        same_person=same_person,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.data.batch_size, shuffle=True, num_workers=cfg.data.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers, pin_memory=True, drop_last=False)

    dataset_size = len(train_ds)

    return train_loader, val_loader, test_loader, dataset_size


def build_dataloaders(cfg):
    if not cfg.triplet.use_triplet:
        return build_frame_loaders(cfg)

    if cfg.triplet.mode == "single_frame":
        return build_triplet_frame_loaders(cfg)

    if cfg.triplet.mode == "temporal_aligned":
        return build_temporal_triplet_loaders(cfg)

    raise ValueError(f"Unsupported triplet mode: {cfg.triplet.mode}")


def main():
    cfg = parse_args()
    config_path = get_config_path()
    config_prefix = get_config_prefix(config_path)

    DEVICE = cfg.training.device if torch.cuda.is_available() else "cpu"

    set_seed(cfg.training.seed)

    if cfg.training.resume:
        run_dir = latest_run_dir(cfg.logging.out_dir, config_prefix)
        if run_dir is None:
            raise RuntimeError(f"No run dir found in {cfg.logging.out_dir} for prefix {config_prefix} to resume from.")
        OUT_ROOT = run_dir
        RESUME_CKPT = os.path.join(OUT_ROOT, f"{cfg.training.resume_from}.pt")
    else:
        OUT_ROOT = build_output_dir(cfg.logging.out_dir, config_prefix)
        RESUME_CKPT = ""

    os.makedirs(OUT_ROOT, exist_ok=True)

    # TensorBoard Writer
    run_name = os.path.basename(OUT_ROOT)

    writer = SummaryWriter(
        log_dir=os.path.join(OUT_ROOT, "tensorboard", run_name)
    )

    writer.add_text(
        "info",
        f"BetaTCVAE, {cfg.data.img_size}x{cfg.data.img_size} frames, unsupervised"
    )

    # Data
    train_loader, val_loader, test_loader, dataset_size = build_dataloaders(cfg)

    # KL annealing (monotonic linear) to mitigate posterior collapse
    effective_train_batches = len(train_loader)
    anneal_steps = cfg.training.anneal_epochs * effective_train_batches

    writer.add_text(
        "Annealing",
        f"ANNEAL_EPOCHS={cfg.training.anneal_epochs}, anneal_steps={anneal_steps}"
    )

    # Model & Optimizer
    model = build_model(cfg, anneal_steps, DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    # check shapes
    with torch.no_grad():
        first_batch = next(iter(train_loader))
        if cfg.triplet.use_triplet:
            xa_first, xp_first, xn_first = first_batch
            xa_first = xa_first.to(DEVICE)
            y_first = model(xa_first)[0]
            print("sanity shapes:", xa_first.shape, "->", y_first.shape)
        else:
            x0 = first_batch.to(DEVICE)
            y0 = model(x0)[0]
            print("sanity shapes:", x0.shape, "->", y0.shape)

    # Hyperparameters logging
    writer.add_text(
        "Hyperparameters",
        f"""
        BATCH_SIZE={cfg.data.batch_size}
        LATENT_DIM={cfg.model.latent_dim}
        LR={cfg.training.lr}
        EPOCHS={cfg.training.epochs}
        IMG_SIZE={cfg.data.img_size}
        ANNEAL_EPOCHS={cfg.training.anneal_epochs}
        alpha={cfg.model.alpha}
        beta={cfg.model.beta}
        gamma={cfg.model.gamma}
        """
    )

    # Initialize Early Stopper
    early_stopper = EarlyStopper(
        patience=cfg.early_stopping.patience,
        threshold=cfg.early_stopping.threshold,
        mode=cfg.early_stopping.mode
    )

    hparams = {
        "BATCH_SIZE": cfg.data.batch_size,
        "LATENT_DIM": cfg.model.latent_dim,
        "LR": cfg.training.lr,
        "EPOCHS": cfg.training.epochs,
        "IMG_SIZE": cfg.data.img_size,
        "ANNEAL_EPOCHS": cfg.training.anneal_epochs,
        "alpha": float(cfg.model.alpha),
        "beta": float(cfg.model.beta),
        "gamma": float(cfg.model.gamma),
        "USE_TRIPLET": cfg.triplet.use_triplet,
        "TRIPLET_WEIGHT": cfg.triplet.weight,
        "TRIPLET_MARGIN": cfg.triplet.margin,
        "TRIPLET_MODE": cfg.triplet.mode,
        "TRIPLET_PAIRING": cfg.triplet.pairing,
    }

    # Resume or new start
    global_step = 0
    start_epoch = 0

    if RESUME_CKPT and os.path.isfile(RESUME_CKPT):
        start_epoch, global_step, early_state, ckpt_hparams = load_checkpoint(
            RESUME_CKPT, model, optimizer, device=DEVICE
        )
        if early_state is not None:
            early_stopper = EarlyStopper.from_state_dict(early_state)
        print(f"Resumed from {RESUME_CKPT}: start_epoch={start_epoch}, global_step={global_step}")

    if start_epoch >= cfg.training.epochs:
        print(
            f"Checkpoint epoch ({start_epoch}) >= EPOCHS ({cfg.training.epochs}) "
            "→ nothing to do."
        )
        writer.close()
        raise SystemExit(0)

    # Trainings loop
    for epoch in range(start_epoch, cfg.training.epochs):
        model.train()

        epoch_total_loss = 0.0
        epoch_without_triplet_loss = 0.0
        epoch_recon = 0.0
        epoch_kld = 0.0
        epoch_tc = 0.0
        epoch_mi = 0.0
        epoch_triplet = 0.0
        epoch_cos_ap = 0.0
        epoch_cos_an = 0.0
        epoch_cos_gap = 0.0

        train_batches_done = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.training.epochs}", leave=False)

        for batch_idx, batch in enumerate(pbar):
            train_batches_done += 1

            if cfg.triplet.use_triplet:
                xa, xp, xn = batch
                xa = xa.to(DEVICE)
                xp = xp.to(DEVICE)
                xn = xn.to(DEVICE)

                if batch_idx == 0 and epoch == start_epoch:
                    print("xa min/max:", xa.min().item(), xa.max().item(), "dtype:", xa.dtype)
                    print("xp min/max:", xp.min().item(), xp.max().item(), "dtype:", xp.dtype)
                    print("xn min/max:", xn.min().item(), xn.max().item(), "dtype:", xn.dtype)

                # Forward pass
                recon, x, mu, logvar, z = model(xa)

                M_N = xa.size(0) / dataset_size

                # Loss
                loss_dict = model.loss_function(
                    recon,
                    x,
                    mu,
                    logvar,
                    z,
                    M_N=M_N
                )

                loss_without_tripl = loss_dict["loss"]
                loss = loss_without_tripl

                if not torch.isfinite(loss_without_tripl):
                    print("NON-FINITE VAE LOSS!")
                    for name, value in loss_dict.items():
                        if torch.is_tensor(value):
                            print(f"  {name}: {value.detach().cpu().item():.4e}")
                    raise RuntimeError("Loss became NaN or Inf")

                if cfg.triplet.with_grad_for_pos_neg:
                    mu_p, _ = model.encode(xp)
                    mu_n, _ = model.encode(xn)
                else:
                    with torch.no_grad():
                        mu_p, _ = model.encode(xp)
                        mu_n, _ = model.encode(xn)

                tri_loss, cos_ap, cos_an, cos_gap = triplet_loss(mu, mu_p, mu_n, margin=cfg.triplet.margin)

                loss = loss + cfg.triplet.weight * tri_loss

                # Backprop
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_total_loss += loss.item()
                epoch_without_triplet_loss += loss_without_tripl.item()
                epoch_recon += loss_dict["Reconstruction_Loss"].item()
                epoch_kld += loss_dict["KLD"].item()
                epoch_tc += loss_dict["TC_Loss"].item()
                epoch_mi += loss_dict["MI_Loss"].item()
                epoch_triplet += tri_loss.item()
                epoch_cos_ap += cos_ap
                epoch_cos_an += cos_an
                epoch_cos_gap += cos_gap

            else:
                batch = batch.to(DEVICE)

                if batch_idx == 0 and epoch == start_epoch:
                    print("batch min/max:", batch.min().item(), batch.max().item(), "dtype:", batch.dtype)

                # Forward pass
                recon, x, mu, logvar, z = model(batch)

                M_N = batch.size(0) / dataset_size

                # Loss
                loss_dict = model.loss_function(
                    recon,
                    x,
                    mu,
                    logvar,
                    z,
                    M_N=M_N
                )
                loss = loss_dict["loss"]

                if not torch.isfinite(loss):
                    print("NON-FINITE LOSS!")
                    for name, value in loss_dict.items():
                        if torch.is_tensor(value):
                            print(f"  {name}: {value.detach().cpu().item():.4e}")
                    raise RuntimeError("Loss became NaN or Inf")

                # Backprop
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_total_loss += loss.item()
                epoch_without_triplet_loss += loss.item()
                epoch_recon += loss_dict["Reconstruction_Loss"].item()
                epoch_kld += loss_dict["KLD"].item()
                epoch_tc += loss_dict["TC_Loss"].item()
                epoch_mi += loss_dict["MI_Loss"].item()

            global_step += 1

            pbar.set_postfix(loss=f"{loss.item():.3f}")

        epoch_total_loss /= train_batches_done
        epoch_without_triplet_loss /= train_batches_done
        epoch_recon /= train_batches_done
        epoch_kld /= train_batches_done
        epoch_tc /= train_batches_done
        epoch_mi /= train_batches_done

        # triplet loss metrics
        if cfg.triplet.use_triplet:
            epoch_triplet /= train_batches_done
            epoch_cos_ap /= train_batches_done
            epoch_cos_an /= train_batches_done
            epoch_cos_gap /= train_batches_done

        ## Logging to TensorBoard ##

        # log annealing progress (0 -> 1) per epoch
        anneal_factor_epoch = min(1.0, global_step / float(anneal_steps)) if anneal_steps > 0 else 1.0
        writer.add_scalar("Train/Anneal_Factor_epoch", anneal_factor_epoch, epoch)

        # Logging training
        if cfg.triplet.use_triplet:
            writer.add_scalar("Train/Loss_total", epoch_total_loss, epoch)
            writer.add_scalar("Train/Loss_vae", epoch_without_triplet_loss, epoch)
            writer.add_scalar("Train/Reconstruction", epoch_recon, epoch)
            writer.add_scalar("Train/KLD", epoch_kld, epoch)
            writer.add_scalar("Train/TC", epoch_tc, epoch)
            writer.add_scalar("Train/MI", epoch_mi, epoch)
            writer.add_scalar("Train/Loss_triplet", epoch_triplet, epoch)
            writer.add_scalar("Train/Cos_anch_positive", epoch_cos_ap, epoch)
            writer.add_scalar("Train/Cos_anch_negative", epoch_cos_an, epoch)
            writer.add_scalar("Train/Cos_gap", epoch_cos_gap, epoch)
        else:
            writer.add_scalar("Train/Loss", epoch_total_loss, epoch)
            writer.add_scalar("Train/Reconstruction", epoch_recon, epoch)
            writer.add_scalar("Train/KLD", epoch_kld, epoch)
            writer.add_scalar("Train/TC", epoch_tc, epoch)
            writer.add_scalar("Train/MI", epoch_mi, epoch)

        # Validation loop
        model.eval()
        val_loss = 0.0
        val_without_triplet_loss = 0.0
        val_recon = 0.0
        val_kld = 0.0
        val_tc = 0.0
        val_mi = 0.0
        val_triplet = 0.0
        val_cos_gap = 0.0

        val_batches_done = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                val_batches_done += 1

                if cfg.triplet.use_triplet:
                    xa, xp, xn = batch
                    xa = xa.to(DEVICE)
                    xp = xp.to(DEVICE)
                    xn = xn.to(DEVICE)

                    recon, x, mu, logvar, z = model(xa)
                    M_N = xa.size(0) / dataset_size

                    loss_dict = model.loss_function(recon, x, mu, logvar, z, M_N=M_N)
                    vae_loss = loss_dict["loss"]
                    val_without_triplet_loss += vae_loss.item()

                    mu_p, _ = model.encode(xp)
                    mu_n, _ = model.encode(xn)
                    tri_loss, cos_ap, cos_an, cos_gap = triplet_loss(mu, mu_p, mu_n, margin=cfg.triplet.margin)

                    total_loss = vae_loss + cfg.triplet.weight * tri_loss

                    val_loss += total_loss.item()
                    val_recon += loss_dict["Reconstruction_Loss"].item()
                    val_kld += loss_dict["KLD"].item()
                    val_tc += loss_dict["TC_Loss"].item()
                    val_mi += loss_dict["MI_Loss"].item()
                    val_triplet += tri_loss.item()
                    val_cos_gap += cos_gap

                else:
                    batch = batch.to(DEVICE)
                    recon, x, mu, logvar, z = model(batch)

                    M_N = batch.size(0) / dataset_size

                    loss_dict = model.loss_function(recon, x, mu, logvar, z, M_N=M_N)
                    val_loss += loss_dict["loss"].item()
                    val_recon += loss_dict["Reconstruction_Loss"].item()
                    val_kld += loss_dict["KLD"].item()
                    val_tc += loss_dict["TC_Loss"].item()
                    val_mi += loss_dict["MI_Loss"].item()

        if val_batches_done == 0:
            raise RuntimeError("No validation batches processed.")

        val_loss /= val_batches_done
        val_recon /= val_batches_done
        val_kld /= val_batches_done
        val_tc /= val_batches_done
        val_mi /= val_batches_done

        if cfg.triplet.use_triplet:
            val_without_triplet_loss /= val_batches_done
            val_triplet /= val_batches_done
            val_cos_gap /= val_batches_done

        # add to TensorBoard
        if cfg.triplet.use_triplet:
            writer.add_scalar("Val/Loss_total", val_loss, epoch)
            writer.add_scalar("Val/Reconstruction", val_recon, epoch)
            writer.add_scalar("Val/KLD", val_kld, epoch)
            writer.add_scalar("Val/TC", val_tc, epoch)
            writer.add_scalar("Val/MI", val_mi, epoch)
            writer.add_scalar("Val/Loss_without_triplet", val_without_triplet_loss, epoch)
            writer.add_scalar("Val/Triplet", val_triplet, epoch)
            writer.add_scalar("Val/Cos_gap", val_cos_gap, epoch)
        else:
            writer.add_scalar("Val/Loss", val_loss, epoch)
            writer.add_scalar("Val/Reconstruction", val_recon, epoch)
            writer.add_scalar("Val/KLD", val_kld, epoch)
            writer.add_scalar("Val/TC", val_tc, epoch)
            writer.add_scalar("Val/MI", val_mi, epoch)

        # Early Stopping
        early_stopper.step(val_loss)
        is_best = early_stopper.is_best()

        # Save checkpoints (resume + best)
        save_checkpoint(
            os.path.join(OUT_ROOT, "last.pt"),
            model=model,
            optimizer=optimizer,
            epoch_next=epoch + 1,
            global_step=global_step,
            early_stopper=early_stopper,
            hparams=hparams,
        )

        if is_best:
            save_checkpoint(
                os.path.join(OUT_ROOT, "best.pt"),
                model=model,
                optimizer=optimizer,
                epoch_next=epoch + 1,
                global_step=global_step,
                early_stopper=early_stopper,
                hparams=hparams,
            )
            torch.save(model.state_dict(), os.path.join(OUT_ROOT, "vae_best.pt"))

        if early_stopper.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

        # Save model checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(OUT_ROOT, f"vae_epoch_{epoch+1}.pt"))

        print(f"Epoch [{epoch+1}/{cfg.training.epochs}], Loss: {epoch_total_loss:.4f}")
    

    with open(os.path.join(OUT_ROOT, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.as_dict(), f, sort_keys=False, allow_unicode=True)


    # evaluation config
    eval_config = cfg.as_dict()

    best_ckpt = os.path.join(OUT_ROOT, "vae_best.pt")
    eval_config["evaluation"]["reconstruction"]["ckpt_path"] = best_ckpt
    eval_config["evaluation"]["linear_probe"]["ckpt_path"] = best_ckpt
    eval_config["evaluation"]["encoder"]["ckpt_path"] = best_ckpt

    with open(os.path.join(OUT_ROOT, "eval_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(eval_config, f, sort_keys=False, allow_unicode=True)


    writer.close()


if __name__ == "__main__":
    main()