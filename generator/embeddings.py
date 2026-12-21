import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, max_length, embedding_dim):
        super().__init__()

        self.position_embedding = nn.Embedding(
            max_length,
            embedding_dim
        )

    def forward(self, sequence_length):

        positions = torch.arange(
            sequence_length,
            device=self.position_embedding.weight.device
        )

        embeddings = self.position_embedding(positions)

        return embeddings


class LevelEmbedding(nn.Module):

    def __init__(self, num_levels, embedding_dim):
        super().__init__()

        self.level_embedding = nn.Embedding(
            num_levels,
            embedding_dim
        )

    def forward(self, level_id, sequence_length):

        level_ids = torch.full(
            (sequence_length,),
            level_id,
            dtype=torch.long,
            device=self.level_embedding.weight.device
        )

        embeddings = self.level_embedding(level_ids)

        return embeddings


class GeneratorEmbeddings(nn.Module):

    def __init__(self, max_length, num_levels, embedding_dim):
        super().__init__()

        self.position_embedding = PositionalEmbedding(
            max_length,
            embedding_dim
        )

        self.level_embedding = LevelEmbedding(
            num_levels,
            embedding_dim
        )

    def forward(self, sequence_length, level_id):

        position_embeddings = self.position_embedding(
            sequence_length
        )

        level_embeddings = self.level_embedding(
            level_id,
            sequence_length
        )

        embeddings = position_embeddings + level_embeddings

        return embeddings
