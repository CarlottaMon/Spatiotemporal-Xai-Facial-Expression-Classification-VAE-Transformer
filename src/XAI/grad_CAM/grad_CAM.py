import torch
import torch.nn as nn
import torch.nn.functional as F

## Gradient-weighted Class Activation Map ##

class VAEGradCAM:
    """
    Grad-CAM for the VAE encoder inside the partially unfrozen hybrid model for the full video

    Input:
        model.feature_type   "mu" or "fc"

    Expected input:
        video: [B, N, C, H, W]
        mask:  [B, N] or None

    Hooks: save feature_maps or gradients for certain layers
    """

    def __init__(self, model, target_layer=None):
        self.model = model.eval()   # stable mode without dropout
        self.target_layer = target_layer or self._find_last_conv_layer(     # either defined or default convolutional layer
            self.model.vae_model.encoder
        )

        self.feature_maps = None     # forwards activations, feature maps of selected conv layer
        self.gradients = None        # backward-pass, gradients
        self.handles = []


    def _find_last_conv_layer(self, module: nn.Module) -> nn.Module:
        """
        Return the last convolutional layer of the VAE encoder
        """
        convs = [l for l in module.modules() if isinstance(l, nn.Conv2d)]
        if not convs:
            raise RuntimeError("No nn.Conv2d layer found in VAE encoder for Grad-CAM.")
        return convs[-1]

    def register_hooks(self):
        if self.handles:
            return

        def forward_hook(module, inputs, output):
            self.feature_maps = output

        def backward_hook(module, grad_input, grad_output):
            if grad_output is None or len(grad_output) == 0 or grad_output[0] is None:
                raise RuntimeError("Grad-CAM backward hook did not receive valid gradients.")
            self.gradients = grad_output[0]

        self.handles.append(
            self.target_layer.register_forward_hook(forward_hook)   # have to be explicitly removed later -> handle
        )
        self.handles.append(
            self.target_layer.register_full_backward_hook(backward_hook)    # have to be explicitly removed later -> handle
        )

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def extract_features(self, video: torch.Tensor) -> torch.Tensor:
        """
        video: [B, N, C, H, W]
        returns:
            feat: [B, N, D]
        """
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [B, N, C, H, W], got {tuple(video.shape)}")

        b, n, c, h, w = video.shape
        x = video.reshape(b * n, c, h, w)   # all frames in b*n

        # Conv Encoder → flatten → Feature Maps → fc → fc_mu → mu → Feature-Vektor
        if self.model.feature_type == "mu":     # feat = mu = [B*N, latent_dim]
            feat, _ = self.model.vae_model.encode(x)

        # Conv Encoder → flatten → Feature Maps → fc → Feature-Vektor
        elif self.model.feature_type == "fc":
            h_enc = self.model.vae_model.encoder(x)
            h_enc = torch.flatten(h_enc, start_dim=1)
            feat = self.model.vae_model.fc(h_enc)   # fc layer
            # feat = fc output = [B*N, fc_dim]

        else:
            raise ValueError(f"Unknown feature_type: {self.model.feature_type}")

        # [B*N, D] to [B, N, D]
        return feat.reshape(b, n, -1)

    def forward_logits(
        self,
        video: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self.extract_features(video)
        logits = self.model.transformer_model(feat, mask=mask)  # hybrid model
        return logits


    def _compute_cam(self) -> torch.Tensor:
        """
        CAM = ReLU( Σ_k (α_k^c * A^k) )
        Σ_k = sum over all feature maps k
        A_k = self.feature_maps[:, k, :, :], the k-th feature map of the selected convolutional layer
        α_k^c​ = importance weight of feature map k for target class c

        input: feature_maps * gradients

        returns:
            cam: [B*T, Hc, Wc]
            Hc = Height_convol = height of feature map
            Wc = width_convol = width of feature map
        """
        if self.feature_maps is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture feature_maps or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # mean over height and width of feature map; gradients: [B*N, C, Hc, Wc] to [B*N, C, 1, 1]
        cam = (weights * self.feature_maps).sum(dim=1)             # sum over all feature maps; weights: [B*N, C, 1, 1] & feature_maps [B*N, C, Hc, Wc] to: [B*N, Hc, Wc]
        cam = F.relu(cam)   # only positive values are important, since they support the predicted class; set negatives to 0

        return cam

    # __call__ turns instances into callable objects
    def __call__(
        self,
        video: torch.Tensor,
        target_class: int | torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> dict:
        """
        Compute Grad-CAM for a batch of videos (BCE setup only).

        Args:
            video:        [B, N, C, H, W]
            target_class: 0 or 1, tensor [B], or None (default: use predicted class)
            mask:         [B, N] or None

        Returns:
            {
                "cam":    [B, N, Hc, Wc], normalized per video over all frames and spatial positions
                "logits": [B, 1],
                "pred":   [B],
            }
        """
        # reset gradients and stored hook outputs
        self.model.zero_grad(set_to_none=True)
        self.feature_maps = None
        self.gradients = None

        # activate hooks (store feature maps & gradients)
        self.register_hooks()

        try:
            # forward pass
            logits = self.forward_logits(video=video, mask=mask)

            # ensure BCE setup: exactly one logit per sample
            # [B, 1]; one logit per video
            if logits.ndim != 2 or logits.shape[1] != 1:
                raise ValueError(f"Expected BCE logits with shape [B, 1], got {tuple(logits.shape)}")

            # prediction
            # sigmoid -> turns logit into probability between 0 and 1, threshold at 0.5
            # long(): transform bool 0 or 1 into int
            # squeeze(): [B, 1] into [B]
            pred = (torch.sigmoid(logits) > 0.5).long().squeeze(1)  # [B]

            # Either explain the predicted class or a user-specified target class.
            if target_class is None:
                class_idx = pred
            elif isinstance(target_class, (int, torch.Tensor)):
                target = torch.as_tensor(target_class, dtype=torch.long, device=logits.device)
                if target.ndim == 0:
                    class_idx = target.expand(logits.shape[0])
                elif target.ndim == 1 and target.shape[0] == logits.shape[0]:
                    class_idx = target
                else:
                    raise ValueError(
                        f"target_class must be scalar or shape [B], got {tuple(target.shape)}"
                    )

                if not torch.all((class_idx == 0) | (class_idx == 1)):
                    raise ValueError("target_class must only contain 0 or 1")
            else:
                raise TypeError("target_class must be int, tensor, or None")

            # build scalar score for backward 
            # class 1 → positive evidence
            # class 0 → negative evidence → use -logit
            score_per_sample = torch.where(class_idx == 1, logits[:, 0], -logits[:, 0])
            score = score_per_sample.sum()

            # backward pass, compute gradients
            score.backward()

            # Grad-CAM computation
            cam = self._compute_cam()  # [B*N, Hc, Wc] = relevance map per frame

            # reshape back to video structure [B, N, Hc, Wc]
            b, n = video.shape[:2]
            cam = cam.reshape(b, n, cam.shape[-2], cam.shape[-1])

            # mask padded frames if provided
            if mask is not None:
                mask4d = mask.unsqueeze(-1).unsqueeze(-1)
                cam = cam * mask4d.to(cam.dtype)

            # normalization per video [0,1]
            # keep relative strength differences between frames
            if mask is not None:
                valid = mask4d.bool()

                cam_min = cam.masked_fill(~valid, float("inf")).amin(
                    dim=(1, 2, 3), keepdim=True
                )
                cam_max = cam.masked_fill(~valid, float("-inf")).amax(
                    dim=(1, 2, 3), keepdim=True
                )

                # fallback in case a sample has no valid frames
                cam_min = torch.where(torch.isfinite(cam_min), cam_min, torch.zeros_like(cam_min))
                cam_max = torch.where(torch.isfinite(cam_max), cam_max, torch.ones_like(cam_max))
            else:
                cam_min = cam.amin(dim=(1, 2, 3), keepdim=True)   # [B, 1, 1, 1]
                cam_max = cam.amax(dim=(1, 2, 3), keepdim=True)

            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8) # +1e-8 to mitigate division through 0

            # dictionary with cam (heatmaps), logits and prediction (classes)
            return {
                "cam": cam,
                "logits": logits,
                "pred": pred,
            }

        finally:
            # always remove hooks
            self.remove_hooks()