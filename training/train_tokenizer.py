
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from pathlib import Path

from tokenizer.tokenizer import Tokenizer
from training.lm1b_dataset import LM1BDataset


def tokenizer_loss(
    logits,
    input_ids,
    vq_loss
):

    # Reconstruction cross-entropy
    reconstruction_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        input_ids.reshape(-1)
    )

    # Total tokenizer loss
    total_loss = reconstruction_loss + vq_loss

    return (
        total_loss,
        reconstruction_loss,
        vq_loss
    )
