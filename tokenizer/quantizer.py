
import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):

    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        commitment_cost=0.25,
        decay=0.99,
        epsilon=1e-5
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        # Initialize codebook
        embedding = torch.randn(num_embeddings, embedding_dim)

        # Codebook is updated using EMA,not gradients
        self.register_buffer("embedding", embedding)

        # UPDATED: Initialize EMA counts with a small pseudo-count
        # This prevents unused codes from producing huge embeddings.
        self.register_buffer(
            "cluster_size",
            torch.ones(num_embeddings)
        )

        self.register_buffer(
            "embed_avg",
            embedding.clone()
        )

    def forward(self, z):

        # Flatten input latent vectors
        flat_z = z.reshape(-1, self.embedding_dim)

        # Calculate squared Euclidean distances
        distances = (
            flat_z.pow(2).sum(dim=1, keepdim=True)
            + self.embedding.pow(2).sum(dim=1)
            - 2 * torch.matmul(flat_z, self.embedding.t())
        )

        # Find nearest codebook entry
        code_ids = distances.argmin(dim=1)

        # EMA codebook update uses detached input vectors
        if self.training:

            with torch.no_grad():

                # One-hot assignments
                encodings = F.one_hot(
                    code_ids,
                    self.num_embeddings
                ).to(flat_z.dtype)

                # Number of assignments per codebook entry
                batch_cluster_size = encodings.sum(dim=0)

                # Sum of vectors assigned to each entry
                batch_embed_sum = torch.matmul(
                    encodings.t(),
                    flat_z.detach()
                )

                # Update exponential moving averages
                self.cluster_size.mul_(self.decay).add_(
                    batch_cluster_size,
                    alpha=1 - self.decay
                )

                self.embed_avg.mul_(self.decay).add_(
                    batch_embed_sum,
                    alpha=1 - self.decay
                )

                # Laplace smoothing
                total_count = self.cluster_size.sum()

                smoothed_cluster_size = (
                    (self.cluster_size + self.epsilon)
                    / (
                        total_count
                        + self.num_embeddings * self.epsilon
                    )
                    * total_count
                )

                # Update codebook embeddings
                self.embedding.copy_(
                    self.embed_avg
                    / smoothed_cluster_size.unsqueeze(1).clamp_min(self.epsilon)
                )

        # Return raw codebook vectors.
        # No per-level straight-through estimator here.
        quantized = F.embedding(code_ids, self.embedding)
        quantized = quantized.reshape(z.shape)

        return quantized, code_ids


def downsample_residual(residual, target_len):
    # (batch,length,dim)-->(batch,dim,length)

    residual = residual.transpose(1, 2)

    # downsample the sequence length
    downsampled = F.interpolate(
        residual,
        size=target_len,
        mode="area"
    )

    # (b,c,target_len)-->(B,target_len,c)
    downsampled = downsampled.transpose(1, 2)

    return downsampled


def upsample_residual(quantized, target_len):
    # (b,l,c)-->(b,c,l)

    quantized = quantized.transpose(1, 2)

    upsampled = F.interpolate(
        quantized,
        size=target_len,
        mode="linear",
        align_corners=False
    )

    # (B,C,target_len) -> (B,target_len,C)
    upsampled = upsampled.transpose(1, 2)

    return upsampled


def update_residual(residual, quantized):

    # Remove the contribution captured by this level
    new_residual = residual - quantized

    return new_residual


def quantize_level(residual, quantizer, target_len):

    downsampled = downsample_residual(
        residual,
        target_len
    )

    # Quantizer returns quantized vectors and code IDs
    quantized, code_ids = quantizer(downsampled)

    # Upsample the quantized representation
    upsampled = upsample_residual(
        quantized,
        target_len=residual.shape[1]
    )

    # Update residual
    new_residual = update_residual(
        residual,
        upsampled
    )

    return upsampled, new_residual, code_ids


def multiscale_quantize(z, quantizers, level_lengths, cutoff=None):

    # Original NCM starts residual quantization from z.detach()
    z_no_grad = z.detach()
    z_rest = z_no_grad.clone()

    # Accumulated reconstruction
    z_hat = torch.zeros_like(z_rest)

    # Keep cumulative reconstructions so an earlier level
    # can be selected for the decoder after all levels are processed.
    cumulative_reconstructions = []

    all_code_ids = []

    # Cumulative VQ loss
    total_vq_loss = 0.0

    num_levels = len(level_lengths)

    if len(quantizers) != num_levels:
        raise ValueError(
            "Number of quantizers must match number of levels"
        )

    if cutoff is not None and not 1 <= cutoff <= num_levels:
        raise ValueError(
            "cutoff must be between 1 and the number of levels"
        )

    # Process EVERY level,even if an earlier cutoff is selected
    for i, target_len in enumerate(level_lengths):

        quantizer = quantizers[i]

        # Final level operates directly on full-resolution residual
        if i == num_levels - 1:

            quantized, code_ids = quantizer(z_rest)

            contribution = quantized

        else:

            downsampled = downsample_residual(
                z_rest,
                target_len
            )

            quantized, code_ids = quantizer(downsampled)

            contribution = upsample_residual(
                quantized,
                target_len=z.shape[1]
            )

        # Accumulate reconstruction
        z_hat = z_hat + contribution

        # Save cumulative reconstruction at this level
        cumulative_reconstructions.append(z_hat)

        # Update residual using detached representations
        z_rest = update_residual(
            z_rest,
            contribution
        )

        # Store code IDs in (B, level_length) format
        code_ids = code_ids.reshape(
            z.shape[0],
            target_len
        )

        all_code_ids.append(code_ids)

        # Original NCM computes both MSE terms
        # using the cumulative reconstruction at every level.
        commitment_loss = F.mse_loss(
            z_hat.detach(),
            z
        )

        quantization_loss = F.mse_loss(
            z_hat,
            z_no_grad
        )

        total_vq_loss = total_vq_loss + (
            quantizers[i].commitment_cost * commitment_loss
            + quantization_loss
        )

    # Average cumulative loss across ALL levels
    total_vq_loss = total_vq_loss / num_levels

    # Select the reconstruction only AFTER all levels
    # have been quantized.
    if cutoff is None:
        selected_reconstruction = z_hat
    else:
        selected_reconstruction = cumulative_reconstructions[cutoff - 1]
    selected_reconstruction=z+(selected_reconstruction-z).detach()

    return (
        selected_reconstruction,
        z_rest,
        all_code_ids,
        total_vq_loss
    )


def sample_level_cutoff(num_levels):

    cutoff = torch.randint(
        low=1,
        high=num_levels + 1,
        size=(1,)
    ).item()

    return cutoff


# Linear scheduler
def build_level_lengths(start, end, num_levels):

    if num_levels < 2:
        raise ValueError("num_levels must be at least 2")

    lengths = torch.linspace(
        start, end, steps=num_levels
    ).round().long().tolist()

    return lengths


if __name__ == "__main__":

    z = torch.randn(2, 128, 64, requires_grad=True)

    quantizers = nn.ModuleList([
        VectorQuantizer(128, 64),
        VectorQuantizer(128, 64),
        VectorQuantizer(128, 64)
    ])

    level_lengths = [1, 32, 128]

    # Randomly select the reconstruction cutoff
    cutoff = sample_level_cutoff(len(level_lengths))

    z_hat, z_rest, code_ids, vq_loss = multiscale_quantize(
        z,
        quantizers,
        level_lengths,
        cutoff=cutoff
    )

    print("Selected cutoff:", cutoff)
    print("Reconstruction:", z_hat.shape)
    print("Remaining residual:", z_rest.shape)
    print("Number of processed levels:", len(code_ids))

    for i, ids in enumerate(code_ids):
        print(f"L{i+1} code IDs:", ids.shape)

    print("VQ Loss:", vq_loss.item())

    vq_loss.backward()

    for i, q in enumerate(quantizers):
        print(
            f"Level {i+1} codebook requires gradient:",
            q.embedding.requires_grad
        )

        print(
            f"Level {i+1} codebook finite:",
            torch.isfinite(q.embedding).all().item()
        )

        print(
            f"Level {i+1} codebook range:",
            q.embedding.min().item(),
            q.embedding.max().item()
        )

    print("Encoder gradient exists:", z.grad is not None)
