
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        batch_size, seq_length, embedding_dim = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (embedding_dim ** 0.5)

        mask = torch.triu(
            torch.ones(seq_length, seq_length, device=x.device),
            diagonal=1
        ).bool()

        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        output = weights @ V

        return output


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.attention = SelfAttention(embedding_dim)

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

    def forward(self, x):
        attention_output = self.attention(x)

        # Residual connection + normalization
        x = self.norm1(x + attention_output)

        feedforward_output = self.feedforward(x)

        # Second residual connection + normalization
        x = self.norm2(x + feedforward_output)

        return x


# Test the Transformer block
torch.manual_seed(42)

x = torch.randn(2, 4, 8)

block = TransformerBlock(embedding_dim=8)

output = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
