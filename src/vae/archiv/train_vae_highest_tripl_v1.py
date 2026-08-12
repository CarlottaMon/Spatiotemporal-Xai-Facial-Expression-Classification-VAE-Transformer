import os, sys
import glob
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import torch
from torch.utils.tensorboard import SummaryWriter
import random
import datetime
import datetime
import numpy as np
import math
from tqdm import tqdm
from src.vae.data.vae_dataloader import vae_dataloader
import extern.models.modified_extern.betatc_vae_modified as m
BetaTCVAE = m.BetaTCVAE
print("USING BetaTCVAE FROM:", m.__file__)
from extern.utils.early_stopping import EarlyStopper
import torch.nn.functional as F
 
# tensorboard --logdir /home/monath/ma-carlotta-monath/data/output/vae/vae_model --port 6006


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
    # DW_KL = Dimension-wise KL divergence, weighted by gamma, stabilized latent space TODO nachlesen, Loss abhängigkeiten skizzieren
--> Kingma & Welling (2013): Auto-Encoding Variational Bayes
Chen et al. “Isolating Sources of Disentanglement in VAEs” (2019)
"""

# Config/Hyperparameters
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
LATENT_DIM = 256
LR = 1e-4
EPOCHS = 300  # end goal (for resume: trained epochs + new epochs)
IMG_SIZE = 128
MAX_TRAIN_BATCHES = None
MAX_VAL_BATCHES = None
# Run Control
OUT_BASE = "/data/monath/output/vae/vae_model"
RESUME = False  
RESUME_FROM = "last" # "best" is also possible

# KL annealing (monotonic linear) to mitigate posterior collapse
ANNEAL_EPOCHS = 10 # number of epochs until full regularization is reached

# frame limitation
LIMIT_FRAMES = True
FPS = 25
START_SEC = 1.5   # in seconds
END_SEC = 11.0

# triplet loss
USE_TRIPLET = True
TRIPLET_WEIGHT = 50.0      # w (aka λ)
TRIPLET_MARGIN = 0.2


def triplet_loss(mu_a, mu_p, mu_n, margin=0.2):
    # L2-Normalize
    a = F.normalize(mu_a, dim=1)
    p = F.normalize(mu_p, dim=1)
    n = F.normalize(mu_n, dim=1)

    # Cosine similarity, dot product of normalized vectors
    cos_ap = (a * p).sum(dim=1)  # similarity between anchor and positive; tensor, one cosine value per sample in batch
    cos_an = (a * n).sum(dim=1) # similarity between anchor and negative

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


def latest_run_dir(out_base: str):
    runs = glob.glob(os.path.join(out_base, "vae_betatc_*"))
    if not runs:
        return None
    return max(runs, key=os.path.getmtime)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

if RESUME:
    run_dir = latest_run_dir(OUT_BASE)
    if run_dir is None:
        raise RuntimeError(f"No run dir found in {OUT_BASE} to resume from.")
    OUT_ROOT = run_dir
    RESUME_CKPT = os.path.join(OUT_ROOT, f"{RESUME_FROM}.pt")   # last.pt oder best.pt
else:
    OUT_ROOT = os.path.join(OUT_BASE, f"vae_betatc_{timestamp}")
    RESUME_CKPT = ""

# Checkpointing
def save_checkpoint(path, model, optimizer, epoch_next, global_step, early_stopper, hparams):
    # save full training state
    ckpt = {
        "epoch": epoch_next,  # Next epoch to run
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
            # ensure ByteTensor / uint8 on CPU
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


# Output directory setup
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

os.makedirs(OUT_ROOT, exist_ok=True)

# TensorBoard Writer
run_name = os.path.basename(OUT_ROOT)  # z.B. vae_betatc_20260112_143103

writer = SummaryWriter(
    log_dir=os.path.join(OUT_ROOT, "tensorboard", run_name)
)

writer.add_text(
    "info",
    f"BetaTCVAE, {IMG_SIZE}x{IMG_SIZE} frames, unsupervised"
)

set_seed(42)


# Data
train_loader, val_loader, test_loader = vae_dataloader(         # dataloaders train, val, test
    frames_faces_root="/data/monath/frames_faces",
    batch_size=BATCH_SIZE,
    num_workers=0,
    img_size=IMG_SIZE,
    #limit_frames=LIMIT_FRAMES,
    fps=FPS,
    #start_sec=START_SEC,
    #end_sec=END_SEC,
    mode="triplets",
    triplet_seed=42,
)

train_ds = train_loader.dataset  # len(train_ds) for M_N ##############
if hasattr(train_loader.dataset, "base"):
    dataset_size = len(train_loader.dataset.base.frames)
else:
    dataset_size = len(train_loader.dataset.frames)
val_ds_len = len(val_loader.dataset)

# KL annealing (monotonic linear) to mitigate posterior collapse
effective_train_batches = (len(train_loader) 
    if MAX_TRAIN_BATCHES is None
    else min(len(train_loader), MAX_TRAIN_BATCHES)
)
anneal_steps = ANNEAL_EPOCHS * effective_train_batches

writer.add_text(
    "Annealing",
    f"ANNEAL_EPOCHS={ANNEAL_EPOCHS}, anneal_steps={anneal_steps}"
)


# Model & Optimizer
model = BetaTCVAE(
    in_channels=3,
    latent_dim=LATENT_DIM,
    anneal_steps=anneal_steps,  # speed of loss annealing (starting the regularization) ########
    alpha=1.0,              # α,β,γ based on Chen et al. “Isolating Sources of Disentanglement in VAEs” (2019)
    beta=2.0,
    gamma=1.0,
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
# check shapes
with torch.no_grad():
    # xa (x_anchor) from first batch; xp (same person, same emotion); xn (same person, different emotion)
    xa_first, xp_first, xn_first = next(iter(train_loader)) 
    xa_first = xa_first.to(DEVICE)
    y_first = model(xa_first)[0]
    print("sanity shapes:", xa_first.shape, "->", y_first.shape)

# Hyperparameters logging
writer.add_text(
    "Hyperparameters",
    f"""
    BATCH_SIZE={BATCH_SIZE}
    LATENT_DIM={LATENT_DIM}
    LR={LR}
    EPOCHS={EPOCHS}
    IMG_SIZE={IMG_SIZE}
    ANNEAL_EPOCHS={ANNEAL_EPOCHS}
    alpha={model.alpha}
    beta={model.beta}
    gamma={model.gamma}
    """
)

# Initialize Early Stopper
early_stopper = EarlyStopper(
    patience=10,
    threshold=1e-4,
    mode='min'
)

hparams = {
    "BATCH_SIZE": BATCH_SIZE,
    "LATENT_DIM": LATENT_DIM,
    "LR": LR,
    "EPOCHS": EPOCHS,
    "IMG_SIZE": IMG_SIZE,
    "ANNEAL_EPOCHS": ANNEAL_EPOCHS,
    "alpha": float(model.alpha),
    "beta": float(model.beta),
    "gamma": float(model.gamma),
    "USE_TRIPLET": USE_TRIPLET,
    "TRIPLET_WEIGHT": TRIPLET_WEIGHT,
    "TRIPLET_MARGIN": TRIPLET_MARGIN,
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
    
if start_epoch >= EPOCHS:
    print(
        f"Checkpoint epoch ({start_epoch}) >= EPOCHS ({EPOCHS}) "
        "→ nothing to do."
    )
    writer.close()
    raise SystemExit(0)


# Trainings loop
for epoch in range(start_epoch, EPOCHS):
    model.train()           # start training

    epoch_total_loss = 0.0        # total loss
    epoch_without_triplet_loss = 0.0
    epoch_recon = 0.0       # reconstruction loss
    epoch_kld = 0.0         # KL divergence loss
    epoch_tc = 0.0
    epoch_mi = 0.0
    # triplet loss metrics
    epoch_triplet = 0.0
    epoch_cos_ap = 0.0
    epoch_cos_an = 0.0
    epoch_cos_gap = 0.0


    train_batches_done = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False) # progress bar

    for batch_idx,(xa, xp, xn) in enumerate(pbar): # to test the training
        if MAX_TRAIN_BATCHES is not None and batch_idx >= MAX_TRAIN_BATCHES:
            break
        train_batches_done += 1

        xa = xa.to(DEVICE)
        xp = xp.to(DEVICE)
        xn = xn.to(DEVICE)


        #batch = batch.to(DEVICE)    # batch = [BATCH_SIZE e. g. image #, Channel #, pixel, pixel]

        # batch = [B, C, H, W]; min and max are measuring the lowest and highest pixel value throughout the batch
        # Expectations for after toTensor: min>=-1, max<=1.0 
        if batch_idx == 0 and epoch == start_epoch:
            print("xa min/max:", xa.min().item(), xa.max().item(), "dtype:", xa.dtype)
            print("xp min/max:", xp.min().item(), xp.max().item(), "dtype:", xp.dtype)
            print("xn min/max:", xn.min().item(), xn.max().item(), "dtype:", xn.dtype)

        # Forward pass
        recon, x, mu, logvar, z = model(xa) # vae instance
        # recon = reconstructed output (image), from the decoder, e. g. [64, 3, 64, 64]
        # x = original input image
        # mu = μ, tensor [x,y], mean of the latent distribution of every image in the latent space (ℝ^(64 × 128))  batch size x latent_dim
        # logvar = logarithm of the variance, defines the spread of the latent space distribution
        
        M_N = xa.size(0) / dataset_size


        # Loss
        loss_dict = model.loss_function(
            recon,      # reconstructed output, how well the VAE can reconstruct the input data
            x,
            mu,
            logvar,
            z,
            M_N=M_N  # minibatch weighting #TODO check if needed
        )

        loss_without_tripl = loss_dict["loss"]   # without triplet loss
        loss = loss_without_tripl

        # NaN Prevention; evaluate loss
        if not torch.isfinite(loss_without_tripl):
            print("NON-FINITE VAE LOSS!")

            for name, value in loss_dict.items():
                if torch.is_tensor(value):
                    print(f"  {name}: {value.detach().cpu().item():.4e}")
            raise RuntimeError("Loss became NaN or Inf")

        # Triplet components (mu_p, mu_n via encode)
        mu_p, _ = model.encode(xp)
        mu_n, _ = model.encode(xn)

        tri_loss, cos_ap, cos_an, cos_gap = triplet_loss(mu, mu_p, mu_n, margin=TRIPLET_MARGIN)

        if USE_TRIPLET:
            loss = loss + TRIPLET_WEIGHT * tri_loss


        # Backprop
        optimizer.zero_grad()    # reset gradients
        loss.backward()          # backpropagate loss (compute new gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # clip gradients if too high
        optimizer.step()         # update weights
        
        epoch_total_loss += loss.item()      # total loss for the epoch
        epoch_without_triplet_loss += loss_without_tripl.item()
        epoch_recon += loss_dict["Reconstruction_Loss"].item()
        epoch_kld += loss_dict["KLD"].item()
        epoch_tc += loss_dict["TC_Loss"].item()
        epoch_mi += loss_dict["MI_Loss"].item()

        epoch_triplet += tri_loss.item()
        epoch_cos_ap += cos_ap
        epoch_cos_an += cos_an
        epoch_cos_gap += cos_gap

        global_step += 1         # how many batches have been processed

        pbar.set_postfix(loss=f"{loss.item():.3f}")

    epoch_total_loss /= train_batches_done
    epoch_without_triplet_loss /= train_batches_done
    epoch_recon /= train_batches_done
    epoch_kld /= train_batches_done
    epoch_tc /= train_batches_done
    epoch_mi /= train_batches_done
    # triplet loss metrics
    epoch_triplet /= train_batches_done
    epoch_cos_ap  /= train_batches_done
    epoch_cos_an  /= train_batches_done
    epoch_cos_gap /= train_batches_done

    ## Logging to TensorBoard ##

    # log annealing progress (0 -> 1) per epoch
    anneal_factor_epoch = min(1.0, global_step / float(anneal_steps)) if anneal_steps > 0 else 1.0
    writer.add_scalar("Train/Anneal_Factor_epoch", anneal_factor_epoch, epoch)

    # Logging training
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

    # Validation loop            
    model.eval()
    val_loss = 0.0
    val_without_triplet_loss = 0.0

    val_recon = 0.0
    val_kld   = 0.0
    val_tc    = 0.0
    val_mi    = 0.0
    # triplet loss metrics
    val_triplet = 0.0
    val_cos_gap = 0.0


    val_batches_done = 0

    with torch.no_grad():
        for batch_idx, (xa, xp, xn) in enumerate(val_loader):
            if MAX_VAL_BATCHES is not None and batch_idx >= MAX_VAL_BATCHES:
                break

            val_batches_done += 1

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
            tri_loss, cos_ap, cos_an, cos_gap = triplet_loss(mu, mu_p, mu_n, margin=TRIPLET_MARGIN)

            total_loss = vae_loss + (TRIPLET_WEIGHT * tri_loss if USE_TRIPLET else 0.0)

            val_loss += total_loss.item()
            val_recon += loss_dict["Reconstruction_Loss"].item()
            val_kld += loss_dict["KLD"].item()
            val_tc  += loss_dict["TC_Loss"].item()
            val_mi  += loss_dict["MI_Loss"].item()

            val_triplet += tri_loss.item()
            val_cos_gap += cos_gap

    if val_batches_done == 0:
        raise RuntimeError("No validation batches processed. Check MAX_VAL_BATCHES / val_loader.")

    val_loss /= val_batches_done
    val_without_triplet_loss /= val_batches_done
    val_recon /= val_batches_done
    val_kld /= val_batches_done
    val_tc /= val_batches_done
    val_mi /= val_batches_done
    # triplet loss
    val_triplet /= val_batches_done
    val_cos_gap /= val_batches_done

    # add to TensorBoard
    writer.add_scalar("Val/Loss_total", val_loss, epoch)
    writer.add_scalar("Val/Reconstruction", val_recon, epoch)
    writer.add_scalar("Val/KLD", val_kld, epoch)
    writer.add_scalar("Val/TC", val_tc, epoch)
    writer.add_scalar("Val/MI", val_mi, epoch)
    # triplet loss
    writer.add_scalar("Val/Loss_without_triplet", val_without_triplet_loss, epoch)
    writer.add_scalar("Val/Triplet", val_triplet, epoch)
    writer.add_scalar("Val/Cos_gap", val_cos_gap, epoch)

    # Early Stopping
    early_stopper.step(val_loss)    # including triplet loss
    is_best = early_stopper.is_best()

    # Save checkpoints (resume + best)
    save_checkpoint(
        os.path.join(OUT_ROOT, "last.pt"),
        model=model,
        optimizer=optimizer,
        epoch_next=epoch + 1,          # next epoch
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

    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_total_loss:.4f}")

writer.close()