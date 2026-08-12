import os
import sys
import json
from glob import glob

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from src.vae.configs.vae_config import parse_args
from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE

print("USING BetaTCVAE FROM:", BetaTCVAE.__module__)

"""
## Script ##
Evaluation script for the best saved Beta-TCVAE model checkpoint.
Generates resonstruction examples.
Computes average MSE, KLD, TC, MI and total loss over a number of batches.


## important variables ##
x = Input == x_in;
logvar = variance logarithm;
z = sampled latent code;
recon = reconstructed image;
"""


class ImageFolderFlat(Dataset):  # A dataset for loading images from a flat list of file paths
    def __init__(self, files, transform):
        self.files = files
        self.transform = transform

    def __len__(self):  # number of frames in total
        return len(self.files)

    def __getitem__(self, idx):  # convert to rgb and apply transforms
        with Image.open(self.files[idx]) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            return self.transform(img)


def denorm(t: torch.Tensor) -> torch.Tensor:
    return (t * 0.5 + 0.5).clamp(0, 1)  # bring tensor from [-1,1] to [0,1] by inverse of normalization for visualization of orig, recon, diff


def build_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),  # [0,1] bring pixels from [0,255] to [0,1]; bring it from HxWxC to CxHxW
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # [-1,1] tanh decoder compatible
    ])


def build_model(cfg, device):
    model = BetaTCVAE(
        in_channels=cfg.model.in_channels,
        latent_dim=cfg.model.latent_dim,
        hidden_dims=cfg.model.hidden_dims,
        anneal_steps=1,
        alpha=cfg.model.alpha,
        beta=cfg.model.beta,
        gamma=cfg.model.gamma,
    ).to(device)

    print("DEBUG latent_dim:", cfg.model.latent_dim, "model.latent_dim:", model.latent_dim)
    print("DEBUG fc_mu:", model.fc_mu.weight.shape, model.fc_mu.bias.shape)
    print("DEBUG decoder_input:", model.decoder_input.weight.shape)
    print("\n[EVAL] MODEL STRUCTURE")
    print("[EVAL] model class:", type(model))
    print("[EVAL] model.latent_dim:", model.latent_dim)
    print("[EVAL] model.fc.in_features:", model.fc.in_features)
    print("[EVAL] model.fc.out_features:", model.fc.out_features)
    print("[EVAL] model.fc_mu:", model.fc_mu.weight.shape)
    print("[EVAL] model.fc_var:", model.fc_var.weight.shape)
    print("[EVAL] model.decoder_input:", model.decoder_input.weight.shape)
    print("=========================\n")

    return model


def load_checkpoint(model, ckpt, device):
    if not os.path.exists(ckpt):
        raise FileNotFoundError(ckpt)

    state = torch.load(ckpt, map_location=device)
    state = state.get("state_dict", state) if isinstance(state, dict) else state

    print("\n[CKPT] SHAPES")
    print("[CKPT] fc.weight:", tuple(state["fc.weight"].shape))
    print("[CKPT] fc_mu.weight:", tuple(state["fc_mu.weight"].shape))
    print("[CKPT] fc_var.weight:", tuple(state["fc_var.weight"].shape))
    print("[CKPT] decoder_input.weight:", tuple(state["decoder_input.weight"].shape))
    print("=========================\n")

    try:
        model.load_state_dict(state, strict=True)
    except Exception as e:
        print("load_state_dict error:", repr(e))
        raise

    model.eval()  # set model to evaluation mode
    return model


def get_files(frames_root):
    files = sorted(glob(os.path.join(frames_root, "**", "*.jpg"), recursive=True))  # all jpg files in frames_root and subdirectories
    if not files:
        raise RuntimeError(f"No frames found in: {frames_root}")
    return files


def evaluate_vae(  # load frames, load vae, compute MSE, KLD, save examples, and output metrics
    cfg,
    frames_root,  # root folder with frames for evaluation
    ckpt,  # checkpoint vae
    out_root,
    device="cpu",
    batch_size=16,
    n_batches=None,
    num_workers=0,
    save_examples=10,  # number of example images to save
    img_size=128,
    split_name="eval",
):

    # debugging
    print("\n===== EVALUATE VAE START =====")
    print(f"[EVAL] frames_root = {frames_root}")
    print(f"[EVAL] ckpt        = {ckpt}")
    print(f"[EVAL] img_size    = {img_size}")
    print(f"[EVAL] latent_dim = {cfg.model.latent_dim}")
    print("==============================\n")

    # create file structure
    os.makedirs(out_root, exist_ok=True)  # create output root if not exists

    split_root = os.path.join(out_root, split_name)
    os.makedirs(split_root, exist_ok=True)

    examples_dir = os.path.join(split_root, "examples")
    os.makedirs(examples_dir, exist_ok=True)  # create examples directory if not exists

    transform = build_transform(img_size)

    # debugging
    print("[EVAL] transform:", transform)

    files = get_files(frames_root)
    dl = DataLoader(
        ImageFolderFlat(files, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    ds_len = len(files)  # number of all frames

    device = torch.device(device)
    model = build_model(cfg, device)
    model = load_checkpoint(model, ckpt, device)

    total_images = 0
    total_mse_sum = 0.0  # mean squared error sum for pixels per image, averaged over all images
    total_kld_sum = 0.0
    total_loss_sum = 0.0
    total_recon_sum = 0.0
    total_tc_sum = 0.0
    total_mi_sum = 0.0

    mu_accum = []  # accumulate mean u/μ vectors for all images, mu is the mean of the latent distribution per image

    saved = 0  # number of example images saved
    img_counter = 0  # global image counter for naming saved images
    to_pil = transforms.ToPILImage()  # Python Imaging Library, convert tensor to PIL image

    with torch.no_grad():  # disable gradient calculation for evaluation
        for batch_idx, x in enumerate(dl):  # x = batch of images as tensor, check dataset/dataloader, x.shape = [batch_size, channels, height, width]
            if n_batches is not None and batch_idx >= n_batches:
                break

            if batch_idx == 0:
                print("[EVAL] first batch tensor shape:", tuple(x.shape))
                print("[EVAL] first batch min/max:", float(x.min()), float(x.max()))

            x = x.to(device)  # move batch to device
            recon, x_in, mu, logvar, z = model(x)
            # every forward pass they get newly computed

            # MSE per image
            # Pixelwise squared loss
            pixel_mse = F.mse_loss(recon, x_in, reduction="none")
            # MSE per images; mean over all pixels per image, flatten to (batchsize, C*H*W)
            mse_per_image = pixel_mse.flatten(1).mean(dim=1)
            # MSE for the whole batch
            batch_mse_mean = mse_per_image.mean().item()

            # BetaTCVAE loss components
            M_N = x.size(0) / ds_len  # batch size/dataset size, size(0) because of Tensor.shape == (Batch, Channels, Height, Width)
            # loss dictionary
            loss_dict = model.loss_function(recon, x_in, mu, logvar, z, M_N=M_N)

            bsz = x.size(0)  # batch size, may be smaller for last batch
            total_images += bsz
            total_mse_sum += batch_mse_mean * bsz  # sum of per-image MSE over all processed images (via mean*count)

            total_loss_sum += loss_dict["loss"].item() * bsz
            total_recon_sum += loss_dict["Reconstruction_Loss"].item() * bsz
            total_kld_sum += loss_dict["KLD"].item() * bsz
            total_tc_sum += loss_dict["TC_Loss"].item() * bsz
            total_mi_sum += loss_dict["MI_Loss"].item() * bsz

            mu_accum.append(mu.detach().cpu())  # detach mu from computation graph and move to cpu

            # Save visual example images: original, reconstructed, difference
            if saved < save_examples:
                take = min(bsz, save_examples - saved)  # left to save

                x_vis = denorm(x_in[:take].cpu())  # [-1,1] -> [0,1]
                r_vis = denorm(recon[:take].cpu())  # [-1,1] -> [0,1]
                d_vis = (x_vis - r_vis).abs().clamp(0, 1)  # difference

                for i in range(take):
                    idx = img_counter + i
                    # save original, reconstructed, and difference images per example
                    to_pil(x_vis[i]).save(os.path.join(examples_dir, f"{idx:06d}_orig.jpg"))
                    to_pil(r_vis[i]).save(os.path.join(examples_dir, f"{idx:06d}_recon.jpg"))
                    to_pil(d_vis[i]).save(os.path.join(examples_dir, f"{idx:06d}_diff.jpg"))

                saved += take

            img_counter += bsz

    if total_images == 0:
        raise RuntimeError("No images processed (n_batches too small or dataset empty?)")

    # averages, computed with totales
    avg_mse = total_mse_sum / total_images
    avg_loss = total_loss_sum / total_images
    avg_recon = total_recon_sum / total_images
    avg_kld = total_kld_sum / total_images
    avg_tc = total_tc_sum / total_images
    avg_mi = total_mi_sum / total_images

    all_mu = torch.cat(mu_accum, dim=0)  # concatenate mu_acum = list of tensors (bsz, latent_dim) per batch; dim(0) is the image-axis
    mu_mean = all_mu.mean(dim=0)  # mean per latent dimension across all images
    mu_std = all_mu.std(dim=0)  # standard deviation per latent dimension across all images

    metrics = {
        "model_id": os.path.basename(out_root),
        "frames_root": frames_root,
        "checkpoint": ckpt,
        "n_images": int(total_images),
        "avg_mse": float(avg_mse),
        "avg_loss": float(avg_loss),
        "avg_recon_loss": float(avg_recon),
        "avg_kld": float(avg_kld),
        "avg_tc": float(avg_tc),
        "avg_mi": float(avg_mi),
        "mu_mean_first10": mu_mean[:10].tolist(),
        "mu_std_first10": mu_std[:10].tolist(),
        "saved_examples": int(saved),
        "img_size": int(img_size),
        "latent_dim": int(cfg.model.latent_dim),
        "batch_size": int(batch_size),
        "n_batches": None if n_batches is None else int(n_batches),
        "alpha": float(cfg.model.alpha),
        "beta": float(cfg.model.beta),
        "gamma": float(cfg.model.gamma),
        "split": split_name,
    }


    # JSON file
    with open(os.path.join(split_root, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("BetaTCVAE eval done")
    print(json.dumps(metrics, indent=2))

def infer_model_id_from_ckpt(ckpt_path: str) -> str:
    run_dir = os.path.basename(os.path.dirname(ckpt_path))
    return run_dir.split("_vae_betatc_")[0]


if __name__ == "__main__":
    cfg = parse_args()

    recon_cfg = cfg.evaluation.reconstruction
    ckpt_path = recon_cfg.ckpt_path
    split_name = recon_cfg.split

    if ckpt_path is None:
        raise ValueError("evaluation.reconstruction.ckpt_path must be set")

    model_id = infer_model_id_from_ckpt(ckpt_path)

    frames_root = os.path.join(cfg.data.frames_root, split_name)
    out_root = os.path.join(cfg.evaluation.out_dir, model_id)

    if not os.path.exists(frames_root):
        raise FileNotFoundError(frames_root)

    os.makedirs(out_root, exist_ok=True)

    evaluate_vae(
        cfg=cfg,
        frames_root=frames_root,
        ckpt=ckpt_path,
        out_root=out_root,
        split_name=split_name,
        device=cfg.training.device,
        batch_size=recon_cfg.batch_size,
        n_batches=recon_cfg.n_batches,
        num_workers=recon_cfg.num_workers,
        save_examples=recon_cfg.save_examples,
        img_size=cfg.data.img_size,
    )