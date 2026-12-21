
import torch
import torch.nn as nn
import torch.nn.functional as F


class ParallelCodePredictor(nn.Module):

    def __init__(self, embedding_dim, codebook_size):
        super().__init__()

        self.prediction_head = nn.Linear(
            embedding_dim,
            codebook_size
        )

    def forward(self, hidden_states):

        #hidden states: (B, L, D)

        #predict all positions simultaneously
        logits = self.prediction_head(hidden_states)

        #logits: (B, L, codebook_size)

        return logits


def parallel_code_loss(logits, target_code_ids):

    # logits: (B, L, V)
    # target_code_ids: (B, L)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_code_ids.reshape(-1)
    )

    return loss
if __name__ == "__main__":

    batch_size = 2
    sequence_length = 32
    embedding_dim = 256
    codebook_size = 512

    hidden_states = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    target_code_ids = torch.randint(
        0,
        codebook_size,
        (batch_size, sequence_length)
    )

    model = ParallelCodePredictor(
        embedding_dim,
        codebook_size
    )

    logits = model(hidden_states)

    loss = parallel_code_loss(
        logits,
        target_code_ids
    )

    print("Hidden states:", hidden_states.shape)
    print("Logits:", logits.shape)
    print("Target IDs:", target_code_ids.shape)
    print("Loss:", loss.item())