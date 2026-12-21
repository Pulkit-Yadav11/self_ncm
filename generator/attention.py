
import torch


def build_level_attention_mask(level_lengths, prefix_len=0, pattern="block_diagonal"):
    """
    level_lengths: number of positions in each target level
    prefix_len: number of conditioning-prefix positions
    pattern: "block_diagonal" or "block_causal"

    Returns:
        mask: (1, 1, prefix_len + total_target, prefix_len + total_target)
        0      = attention allowed
        -inf   = attention blocked
    """

    if pattern not in ("block_diagonal", "block_causal"):
        raise ValueError("Invalid attention pattern")

    device = torch.device("cpu")

    #identify which level each target position belongs to.
    level_ids = torch.cat([
        torch.full((length,), level, device=device)
        for level, length in enumerate(level_lengths)
    ])

    #query level-rows
    query_levels = level_ids[:, None]

    #key level-columns
    key_levels = level_ids[None, :]

    if pattern == "block_diagonal":
        # a level can only attend  to positions in the same level
        allowed = query_levels == key_levels

    else:
        # a level can attend to itself and all earlier levels
        allowed = query_levels >= key_levels

    target_length = len(level_ids)

    target_mask = torch.zeros(target_length, target_length)
    target_mask.masked_fill_(~allowed, float("-inf"))

    #combine prefix , target masks
    total_length = prefix_len + target_length

    full_mask = torch.zeros(total_length, total_length)

    #prefix queries cant attend to target positions
    if prefix_len > 0:
        full_mask[:prefix_len, prefix_len:] = float("-inf")

        #target queries can attend to all prefix positions

    full_mask[prefix_len:, prefix_len:] = target_mask

    return full_mask[None, None, :, :]


import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.qkv = nn.Linear(embedding_dim, embedding_dim * 3)
        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

    def forward(self, x, attention_mask=None):

        batch_size, seq_length, embedding_dim = x.shape

        #create Q, K, V.
        qkv = self.qkv(x)       #each postion generates a qkv 

        q, k, v = qkv.chunk(3, dim=-1)

        #split embedding dimension into attention heads 
        q = q.reshape(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        #attention score
        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_dim)

        #use NCM attention mask
        if attention_mask is not None:
            scores = scores + attention_mask.to(
                device=scores.device,
                dtype=scores.dtype
            )

        attention_weights = F.softmax(scores, dim=-1)

        #combine values
        output = attention_weights @ v

        #merge attention heads
        output = output.transpose(1, 2).contiguous()

        output = output.reshape(
            batch_size, seq_length, embedding_dim
        )

        return self.output_projection(output)
