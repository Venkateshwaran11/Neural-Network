
import torch

from model import VenkyGPT


# 1. Load the trained checkpoint
checkpoint = torch.load(
    "venkygpt.pth",
    map_location="cpu",
    weights_only=False
)

char_to_id = checkpoint["char_to_id"]
id_to_char = checkpoint["id_to_char"]


# 2. Rebuild the model architecture
model = VenkyGPT(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    max_seq_length=checkpoint["sequence_length"],
    num_layers=checkpoint["num_layers"]
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# 3. Generate text
def generate_text(prompt, max_new_chars=100):

    # Convert prompt into token IDs
    try:
        token_ids = [
            char_to_id[character]
            for character in prompt
        ]
    except KeyError as error:
        raise ValueError(
            f"Character {error.args[0]!r} is missing "
            "from the training vocabulary. Retrain the model."
        ) from error

    input_ids = torch.tensor([token_ids], dtype=torch.long)

    generated_tokens = []

    with torch.no_grad():

        for _ in range(max_new_chars):

            # Keep only the latest context window
            context_ids = input_ids[
                :, -checkpoint["sequence_length"]:]
            
            # Forward pass
            logits = model(context_ids)

            # Get predictions for the next character
            next_char_logits = logits[:, -1, :]

            # Temperature and Top-k sampling
            temperature = 0.8
            top_k = 3

            next_char_logits = next_char_logits / temperature

            k = min(top_k, next_char_logits.size(-1))

            top_values, top_indices = torch.topk(
                next_char_logits,
                k=k,
                dim=-1
            )

            # Filter other candidates
            filtered_logits = torch.full_like(
                next_char_logits,
                float("-inf")
            )

            filtered_logits.scatter_(
                dim=-1,
                index=top_indices,
                src=top_values
            )

            # Convert scores into probabilities
            probabilities = torch.softmax(
                filtered_logits,
                dim=-1
            )

            # Sample the next character
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append generated character
            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

            generated_tokens.append(next_token.item())

    # Convert generated tokens into text
    generated_text = "".join(
        id_to_char[token_id]
        for token_id in generated_tokens
    )

    print("Generated characters:", len(generated_tokens))

    return prompt + generated_text


# 4. Test generation
# print(generate_text("venky is", max_new_chars=100))

print("\n--- Angular Test 1 ---")
print(generate_text("Question: What is an Angular component?\nAnswer:", 300))

print("\n--- Angular Test 2 ---")
print(generate_text("Question: Why do we use Angular services?\nAnswer:", 300))

print("\n--- Angular Test 3 ---")
print(generate_text("Question: What is dependency injection?\nAnswer:", 300))
print(generate_text("Question: Explain the purpose of Angular lifecycle hooks.\nAnswer:", 150))