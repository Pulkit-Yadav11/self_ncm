
import torch
import torch.nn as nn
import torch.nn.functional as F

from generator.embeddings import GeneratorEmbeddings


class ConditioningModule(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        max_length,
        num_levels
    ):
        super().__init__()

        self.projection = nn.Linear(
            input_dim,
            hidden_dim
        )

        self.embeddings = GeneratorEmbeddings(
            max_length=max_length,
            num_levels=num_levels,
            embedding_dim=hidden_dim
        )

    def forward(
        self,
        previous_reconstruction,
        target_length,
        level_id
    ):

        # previous_reconstruction: (B, L, input_dim)

        # resize the sequence dimension
        x = F.interpolate(
            previous_reconstruction.transpose(1, 2),
            size=target_length,
            mode="linear",
            align_corners=False
        )

        x = x.transpose(1, 2)

        #project into generator hidden dimension
        x = self.projection(x)

        #add positional and level embeddings
        embeddings = self.embeddings(
            sequence_length=target_length,
            level_id=level_id
        )

        x = x + embeddings.unsqueeze(0)

        return x
