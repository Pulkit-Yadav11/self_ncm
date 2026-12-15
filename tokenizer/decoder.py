
import torch
import torch.nn as nn

from .encoder import MultiHeadAttention, FeedForward

class DecoderBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.attention = MultiHeadAttention(embedding_dim, num_heads)

        self.norm2 = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.feed_forward = FeedForward(embedding_dim, hidden_dim)

    def forward(self, x):

        # Pre-LayerNorm Transformer block
        x = x + self.attention(self.norm1(x))

        x = x + self.feed_forward(self.norm2(x))

        return x


class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,              #attention heads
        hidden_dim,
        max_length,             #seq len max
        dec_layers=1,           # no of deccoder blocks
        compression_factor=1,       #HOW MUCH SWQ TO UPSAMPLE
        use_pos_emb=False       
    ):
        super().__init__()

        self.compression_factor = compression_factor

        # Optional upsampling
        self.up = None

        if compression_factor > 1:

            self.up = nn.ConvTranspose1d(
                embedding_dim,
                embedding_dim,
                kernel_size=compression_factor,
                stride=compression_factor
            )

            # Initialize as repetition of each latent position
            with torch.no_grad():
                self.up.weight.zero_()

                idx = torch.arange(embedding_dim)

                self.up.weight[idx, idx, :] = 1.0
                self.up.bias.zero_()

        # Optional positional embeddings
        self.position_embedding = (
            nn.Embedding(max_length, embedding_dim)
            if use_pos_emb else None
        )

        self.dropout = nn.Dropout(0.1)

        # Original NCM decoder has one middle block
        self.middle_block = DecoderBlock(
            embedding_dim, num_heads, hidden_dim
        )

        # Additional blocks if dec_layers > 1
        self.extra_blocks = nn.ModuleList([
            DecoderBlock(embedding_dim, num_heads, hidden_dim)
            for _ in range(dec_layers - 1)
        ])

        self.final_norm = nn.LayerNorm(
            embedding_dim, eps=1e-6
        )

        # Convert latent features into vocabulary scores
        self.output_layer = nn.Linear(
            embedding_dim, vocab_size, bias=False
        )

    def forward(self, z_q):

        # Upsample sequence if necessary
        if self.up is not None:
            z_q = self.up(
                z_q.transpose(1, 2)
            ).transpose(1, 2)

        # Add positional information if enabled
        if self.position_embedding is not None:

            positions = torch.arange(
                z_q.shape[1],
                device=z_q.device
            )

            z_q = z_q + self.position_embedding(positions)

        x = self.dropout(z_q)

        # Transformer blocks
        x = self.middle_block(x)

        for block in self.extra_blocks:
            x = block(x)

        x = self.final_norm(x)

        # Vocabulary logits
        logits = self.output_layer(x)

        return logits

if __name__ == "__main__":

    decoder = Decoder(
        vocab_size=10000,
        embedding_dim=256,
        num_heads=8,
        hidden_dim=1024,
        max_length=128,
        dec_layers=1,
        compression_factor=1,
        use_pos_emb=False
    )

    # Simulated quantized representation
    z_q = torch.randn(2, 128, 256)

    logits = decoder(z_q)

    print("Input shape:", z_q.shape)
    print("Output shape:", logits.shape)
