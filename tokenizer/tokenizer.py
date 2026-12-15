
import torch
import torch.nn as nn

from .encoder import NCMEncoder
from .decoder import Decoder
from .quantizer import VectorQuantizer, multiscale_quantize


class Tokenizer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        max_length,
        num_encoder_layers,
        num_decoder_layers,
        num_embeddings,
        level_lengths
    ):
        super().__init__()

        self.level_lengths = level_lengths

        # 1. Encoder
        self.encoder = NCMEncoder(
            vocab_size=vocab_size,
            max_length=max_length,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            num_layers=num_encoder_layers
        )

        # 2. One codebook per quantization level
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim
            )
            for _ in level_lengths
        ])

        # 3. Decoder
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            max_length=max_length,
            dec_layers=num_decoder_layers,
            compression_factor=1,
            use_pos_emb=False
        )

    def forward(self, input_ids, cutoff=None):

        # Encode
        z = self.encoder(input_ids)

        # Multiscale quantization
        z_hat, z_rest, code_ids, vq_loss = multiscale_quantize(
            z,
            self.quantizers,
            self.level_lengths,
            cutoff=cutoff
        )

        # Decode
        logits = self.decoder(z_hat)

        return logits, z_hat, code_ids, vq_loss, z


if __name__ == "__main__":

    tokenizer = Tokenizer(
        vocab_size=30522,
        embedding_dim=256,
        num_heads=8,
        hidden_dim=1024,
        max_length=128,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_embeddings=512,
        level_lengths=[1, 32, 128]
    )

    input_ids = torch.randint(0, 30522, (2, 128))

    logits, z_hat, code_ids, vq_loss, z = tokenizer(input_ids)

    print("Input:", input_ids.shape)
    print("Quantized representation:", z_hat.shape)
    print("Logits:", logits.shape)
    print("Code ID shapes:", [ids.shape for ids in code_ids])
    print("VQ loss:", vq_loss.item())
