import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    def __init__(self,vocab_size,embedding_dim):
        super().__init__()

        self.embedding=nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim
        )

    def forward(self,input_ids):
        return self.embedding(input_ids)


class PositionalEmbedding(nn.Module):

    def __init__(self, max_length, embedding_dim):   #max len is maximum supported seq length
        super().__init__()

        self.embedding = nn.Embedding(      #embedding matrix
            num_embeddings=max_length,
            embedding_dim=embedding_dim
        )

    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape

        positions = torch.arange(
            seq_length,
            device=input_ids.device
        )

        return self.embedding(positions)


position_embedding = PositionalEmbedding(
    max_length=128,
    embedding_dim=256
)

input_ids = torch.randint(0, 10000, (2, 128))

position_output = position_embedding(input_ids)

print("Position output:", position_output.shape)


class EncoderInput(nn.Module):
    def __init__(self,vocab_size,max_length,embedding_dim):
        super().__init__()

        self.token_embedding=TokenEmbedding(
            vocab_size,embedding_dim
        )

        self.position_embedding=PositionalEmbedding(
            max_length,embedding_dim
        )

    def forward(self,input_ids):
        token_vectors=self.token_embedding(input_ids)
        position_vectors=position_embedding(input_ids)

        output=token_vectors+position_vectors

        return output



class SelfAttention(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    
    def forward(self, x):

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = torch.matmul(Q, K.transpose(-2, -1))

        scores = scores / (self.query.out_features ** 0.5)

        attention_weights = torch.softmax(scores, dim=-1)

        output = torch.matmul(attention_weights, V)

        return output




class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):

        batch_size, seq_length, _ = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Split into multiple heads
        Q = Q.reshape(batch_size, seq_length, self.num_heads, self.head_dim)
        K = K.reshape(batch_size, seq_length, self.num_heads, self.head_dim)
        V = V.reshape(batch_size, seq_length, self.num_heads, self.head_dim)

        # Move heads before sequence dimension
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / (self.head_dim ** 0.5)

        attention_weights = torch.softmax(scores, dim=-1)

        # Apply attention to values
        output = torch.matmul(attention_weights, V)

        # Combine heads
        output = output.transpose(1, 2).contiguous()
        output = output.reshape(batch_size, seq_length, self.embedding_dim)

        # Final projection
        output = self.output_projection(output)

        return output

class FeedForward(nn.Module):

    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)


class TransformerEncoderBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads
        )

        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        # Self-attention + residual + normalization
        attention_output = self.attention(x)
        x = self.norm1(x + attention_output)

        # Feed-forward + residual + normalization
        ff_output = self.feed_forward(x)
        x = self.norm2(x + ff_output)

        return x


class NCMEncoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_length,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers
    ):
        super().__init__()

        self.input_embedding = EncoderInput(
            vocab_size=vocab_size,
            max_length=max_length,
            embedding_dim=embedding_dim
        )

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim
            )
            for _ in range(num_layers)
        ])

    def forward(self, input_ids):

        x = self.input_embedding(input_ids)

        for layer in self.layers:
            x = layer(x)

        return x





if __name__ == "__main__":

    encoder = NCMEncoder(
        vocab_size=10000,
        max_length=128,
        embedding_dim=256,
        num_heads=8,
        hidden_dim=1024,
        num_layers=2
    )

    input_ids = torch.randint(0, 10000, (2, 128))

    output = encoder(input_ids)

    print("Input shape:", input_ids.shape)
    print("Encoder output shape:", output.shape)
    print("Parameters:", sum(p.numel() for p in encoder.parameters()))
