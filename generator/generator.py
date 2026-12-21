
import torch
import torch.nn as nn

from generator.conditioning import ConditioningModule
from generator.transformer import NCMTransformer
from generator.attention import build_level_attention_mask


class NCMGenerator(nn.Module):

    def __init__(
        self,
        input_dim,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers,
        level_lengths,
        num_embeddings,
        dropout=0.1,
        attention_pattern="block_diagonal"
    ):
        super().__init__()

        self.level_lengths = level_lengths
        self.num_levels = len(level_lengths)
        self.attention_pattern = attention_pattern

        self.conditioning = ConditioningModule(
            input_dim=input_dim,
            hidden_dim=embedding_dim,
            max_length=max(level_lengths),
            num_levels=self.num_levels
        )

        self.transformer = NCMTransformer(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )

        self.prediction_heads = nn.ModuleList([
            nn.Linear(embedding_dim, num_embeddings)
            for _ in level_lengths
        ])

    def forward(self, previous_reconstructions):

        if len(previous_reconstructions) != self.num_levels:
            raise ValueError(
                "Number of reconstructions must match number of levels"
            )

        conditioning_inputs = []

        batch_size = previous_reconstructions[0].size(0)

        for level_id, (reconstruction, target_length) in enumerate(
            zip(previous_reconstructions, self.level_lengths)
        ):

            if reconstruction.size(0) != batch_size:
                raise ValueError("Batch sizes must match across levels")

            x = self.conditioning(
                previous_reconstruction=reconstruction,
                target_length=target_length,
                level_id=level_id
            )

            conditioning_inputs.append(x)

        #combine all level inputs
        x = torch.cat(conditioning_inputs, dim=1)

        # build the hierarchical attention mask
        attention_mask = build_level_attention_mask(
            level_lengths=self.level_lengths,
            prefix_len=0,
            pattern=self.attention_pattern
        ).to(x.device)

        #process all levels in one transformer fwd pass
        hidden_states = self.transformer(
            x,
            attention_mask
        )

        #separate hidden states by hierarchy level
        level_hidden_states = torch.split(
            hidden_states,
            self.level_lengths,
            dim=1
        )

        #predict code distributions for every level
        level_logits = []

        for hidden, prediction_head in zip(
            level_hidden_states,
            self.prediction_heads
        ):

            logits = prediction_head(hidden)

            level_logits.append(logits)

        return level_logits
