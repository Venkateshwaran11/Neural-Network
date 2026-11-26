
import torch
from model import VenkyGPT

vocab_size = 50

model = VenkyGPT(
    vocab_size=vocab_size,
    embedding_dim=32,
    max_seq_length=64,
    num_layers=2
)

token_ids = torch.tensor([
    [1, 5, 7, 9],
    [2, 4, 6, 8]
])

logits = model(token_ids)

print("Input shape:", token_ids.shape)
print("Output shape:", logits.shape)
