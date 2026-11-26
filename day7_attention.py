
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# 4 tokens, each represented by 8 numbers
x = torch.randn(4, 8)

# Create Query, Key and Value projections
query_layer = nn.Linear(8, 8)
key_layer = nn.Linear(8, 8)
value_layer = nn.Linear(8, 8)

Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Calculate attention scores
scores = Q @ K.T

# Scale the scores
scores = scores / (8 ** 0.5)

# Causal mask: prevent looking at future tokens
mask = torch.triu(
    torch.ones(4, 4),
    diagonal=1
).bool()

scores = scores.masked_fill(mask, float("-inf"))

# Convert scores into attention weights
attention_weights = F.softmax(scores, dim=-1)

# Combine value vectors
output = attention_weights @ V

print("Input shape:", x.shape)
print("Attention weights shape:", attention_weights.shape)
print("Output shape:", output.shape)

print("\nAttention weights:")
print(attention_weights)
