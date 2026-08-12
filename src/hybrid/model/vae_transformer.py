"""
VAE-Transformer hybrid model.

Purpose:
- Combine a frame-level VAE encoder with a temporal Transformer classifier
- Extract one feature vector per video frame
- Reshape frame features back into a temporal sequence
- Pass the resulting sequence and optional validity mask to the Transformer

Supported frame representations:
- "mu": latent mean vector produced by the VAE encoder
- "fc": deterministic feature vector before the latent projection

Input:
- Video tensor with shape [B, T, C, H, W]
- Optional mask with shape [B, T], where True indicates a valid frame

Output:
- Classification logits produced by the Transformer
"""

import torch
import torch.nn as nn

class VAETransformerModel(nn.Module):
    def __init__(self, vae_model, transformer_model, feature_type="mu"):
        super().__init__()
        self.vae_model = vae_model
        self.transformer_model = transformer_model

        # feature_type: defines which representation is used as input to transformer
        # "mu" or "fc"
        self.feature_type = feature_type

    def extract_features(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract frame-level features from the VAE.

        Input:
            x: [N_valid, C, H, W]

        Output:
            features: [N_valid, D]

        N_valid contains only real frames. Padded zero-images are not
        processed by the VAE.
        """
        if self.feature_type == "mu":
            # Standard path:
            #
            # Conv encoder
            # -> flatten
            # -> fc
            # -> fc_mu
            # -> latent mean vector mu
            features, _ = self.vae_model.encode(x)

        elif self.feature_type == "fc":
            # Alternative deterministic representation:
            #
            # Conv encoder
            # -> flatten
            # -> fully connected layer
            #
            # The latent projections fc_mu and fc_var are not used.
            hidden = self.vae_model.encoder(x)
            hidden = torch.flatten(
                hidden,
                start_dim=1,
            )
            features = self.vae_model.fc(hidden)

        else:
            raise ValueError(
                f"Unknown feature_type: {self.feature_type}"
            )

        return features

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass for the partially unfrozen hybrid model.

        Input:
            x:
                [B, T, C, H, W]
                Video batch with zero-padding at the end of shorter
                sequences.

            mask:
                [B, T]
                True  = real frame
                False = padded sequence position

        Steps:
            1. Flatten batch and temporal dimensions.
            2. Use the mask to select only real frames.
            3. Extract VAE features for the real frames.
            4. Insert these features into a zero-padded feature tensor.
            5. Reshape the features to [B, T, D].
            6. Pass the sequence and mask through the Transformer.

        Output:
            logits: [B, num_classes]
            One prediction per video.
        """
        if x.ndim != 5:
            raise ValueError(
                "Expected input shape [B, T, C, H, W], "
                f"got {tuple(x.shape)}"
            )

        B, T, C, H, W = x.shape

        # Flatten batch and time dimensions so the VAE can process
        # individual frames:
        #
        # [B, T, C, H, W]
        # -> [B*T, C, H, W]
        flat_frames = x.reshape(
            B * T,
            C,
            H,
            W,
        )

        if mask is None:
            # This path is retained for compatibility with unpadded
            # sequences. Every frame position is treated as valid.
            flat_features = self.extract_features(
                flat_frames
            )

        else:
            expected_mask_shape = (B, T)

            if tuple(mask.shape) != expected_mask_shape:
                raise ValueError(
                    "Expected mask shape "
                    f"{expected_mask_shape}, "
                    f"got {tuple(mask.shape)}"
                )

            # Convert to boolean in case a caller supplied a numeric mask.
            mask = mask.bool()

            # Flatten the temporal mask:
            #
            # [B, T]
            # -> [B*T]
            flat_mask = mask.reshape(-1)

            # Indices of real frames only.
            valid_indices = torch.nonzero(
                flat_mask,
                as_tuple=False,
            ).squeeze(1)

            if valid_indices.numel() == 0:
                raise ValueError(
                    "A training batch must contain at least "
                    "one valid frame"
                )

            # Select only real images before the expensive and potentially
            # trainable VAE encoder is called.
            valid_frames = flat_frames.index_select(
                0,
                valid_indices,
            )

            # [N_valid, C, H, W]
            # -> [N_valid, D]
            valid_features = self.extract_features(
                valid_frames
            )

            # Create the feature-level equivalent of zero-padding:
            #
            # [B*T, D]
            #
            # Padded sequence positions remain zero. Real features are
            # inserted at their corresponding flattened positions.
            flat_features = valid_features.new_zeros(
                (
                    B * T,
                    valid_features.shape[-1],
                )
            )

            # Use out-of-place index_copy so that gradients from the
            # Transformer remain connected to valid_features and thus
            # to the unfrozen VAE parameters.
            flat_features = flat_features.index_copy(
                0,
                valid_indices,
                valid_features,
            )

        # Restore the video sequence structure:
        #
        # [B*T, D]
        # -> [B, T, D]
        sequence_features = flat_features.reshape(
            B,
            T,
            -1,
        )

        # Temporal modeling, pooling, and video classification.
        # The same sequence mask is forwarded to the Transformer.
        logits = self.transformer_model(
            sequence_features,
            mask=mask,
        )

        return logits
