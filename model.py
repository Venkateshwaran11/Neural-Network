
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim, max_seq_length):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(max_seq_length, max_seq_length))
        )

    def forward(self, x):
        batch_size, seq_length, embedding_dim = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (embedding_dim ** 0.5)

        mask = self.mask[:seq_length, :seq_length]

        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        return weights @ V


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, max_seq_length):
        super().__init__()

        self.attention = SelfAttention(
            embedding_dim,
            max_seq_length
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

    def forward(self, x):
        x = self.norm1(x + self.attention(x))
        x = self.norm2(x + self.feedforward(x))

        return x


class VenkyGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        max_seq_length=64,
        num_layers=2
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_seq_length,
            embedding_dim
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim,
                    max_seq_length
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, token_ids):
        batch_size, seq_length = token_ids.shape

        positions = torch.arange(
            seq_length,
            device=token_ids.device
        )

        token_vectors = self.token_embedding(token_ids)

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.output_layer(x)

        return logits
