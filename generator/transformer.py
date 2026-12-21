
import torch
import torch.nn as nn

from generator.attention import build_level_attention_mask


class MultiHeadSelfAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, dropout=0.1):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.qkv = nn.Linear(
            embedding_dim,
            3 * embedding_dim
        )

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):

        batch_size, sequence_length, embedding_dim = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        query, key, value = qkv.unbind(0)

        attention_output = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.dropout.p if self.training else 0.0
        )

        attention_output = attention_output.transpose(1, 2)

        attention_output = attention_output.reshape(
            batch_size,
            sequence_length,
            embedding_dim
        )

        output = self.output_projection(attention_output)

        return output


class FeedForward(nn.Module):

    def __init__(self, embedding_dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim,
        dropout=0.1
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadSelfAttention(
            embedding_dim,
            num_heads,
            dropout
        )

        self.ffn_norm = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForward(
            embedding_dim,
            hidden_dim,
            dropout
        )

    def forward(self, x, attention_mask=None):

        attention_output = self.attention(
            self.attention_norm(x),
            attention_mask
        )

        x = x + attention_output

        ffn_output = self.feed_forward(
            self.ffn_norm(x)
        )

        x = x + ffn_output

        return x


class NCMTransformer(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                hidden_dim,
                dropout
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, attention_mask=None):

        for layer in self.layers:

            x = layer(
                x,
                attention_mask
            )

        x = self.final_norm(x)

        return x
