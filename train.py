import torch
import torch.nn.functional as F

from model import VenkyGPT

torch.manual_seed(42)

#Read training text

with open("training.txt","r", encoding="utf-8") as file:
    text = file.read()

#character level tokenizer

characters = sorted(set(text))

char_to_id = {
    character : index
    for index,character in enumerate(characters)
}

id_to_char = {
    index: character
    for character,index in char_to_id.items()
}

vocab_size = len(char_to_id)

# convert text into token IDs

data = torch.tensor(
    [char_to_id[character] for character in text],
    dtype = torch.long
)


# Training configuration
batch_size = 8
sequence_length = 32
max_iterations = 5000
learning_rate = 0.001

model = VenkyGPT(
    vocab_size=vocab_size,
    embedding_dim=32,
    max_seq_length=sequence_length,
    num_layers=2
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# Create a random batch
def get_batch():
    starts = torch.randint(
        0,
        len(data) - sequence_length - 1,
        (batch_size,)
    )

    inputs = torch.stack([
        data[start:start + sequence_length]
        for start in starts
    ])

    targets = torch.stack([
        data[start + 1:start + sequence_length + 1]
        for start in starts
    ])

    return inputs, targets

#Training loop
for iteration in range(max_iterations):
    inputs, targets = get_batch()

    #predict next character

    logits = model(inputs)

    #calculae prediction error
    loss = F.cross_entropy(
        logits.reshape(-1,vocab_size),
        targets.reshape(-1)
    )
    # Update model weights
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (iteration + 1) % 50 == 0:
        print(
            f"Iteration {iteration + 1}, "
            f"Loss: {loss.item():.4f}"
        )

# Save trained model
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "char_to_id": char_to_id,
        "id_to_char": id_to_char,
        "vocab_size": vocab_size,
        "embedding_dim": 32,
        "sequence_length": sequence_length,
        "num_layers": 2
    },
    "venkygpt.pth"
)

print("\nTraining completed!")
print("Model saved as venkygpt.pth")