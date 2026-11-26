
import torch

from model import VenkyGPT


# Load the trained checkpoint
checkpoint = torch.load(
    "venkygpt.pth",
    map_location="cpu",
    weights_only=False
)

char_to_id = checkpoint["char_to_id"]
id_to_char = checkpoint["id_to_char"]

model = VenkyGPT(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    max_seq_length=checkpoint["sequence_length"],
    num_layers=checkpoint["num_layers"]
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()



def generate_text(prompt, max_new_chars=100):
    # Convert prompt characters into token IDs
    token_ids = [
        char_to_id[character]
        for character in prompt
    ]

    input_ids = torch.tensor([token_ids])

    # Store newly generated characters separately
    generated_tokens = []

    with torch.no_grad():
        for _ in range(max_new_chars):

            # Keep input within the model's context length
            context_ids = input_ids[
                :, -checkpoint["sequence_length"]:]
            
            # Predict next character
            logits = model(context_ids)

            # Get predictions for the final position
            next_char_logits = logits[:, -1, :]

            temperature = 0.8
            top_k = 3

            next_char_logits = next_char_logits / temperature

            k = min(top_k, next_char_logits.size(-1))

            top_values, top_indices = torch.topk(
                next_char_logits,
                k=k,
                dim=-1
            )

            filtered_logits = torch.full_like(
                next_char_logits,
                float("-inf")
            )

            filtered_logits.scatter_(
                dim=-1,
                index=top_indices,
                src=top_values
            )

            probabilities = torch.softmax(
                filtered_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Add new character to the full sequence
            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

            # Track only the newly generated character
            generated_tokens.append(next_token.item())

    generated_text = "".join(
        id_to_char[token_id]
        for token_id in generated_tokens
    )

    print("Generated characters:", len(generated_tokens))

    return prompt + generated_text

    # Convert prompt characters into token IDs
    token_ids = [
        char_to_id[character]
        for character in prompt
    ]

    input_ids = torch.tensor([token_ids])

    with torch.no_grad():
        for _ in range(max_new_chars):

            # Keep input within the model's context length
            input_ids = input_ids[
                :, -checkpoint["sequence_length"]:]
            
            # Predict next character
            logits = model(input_ids)

            # Get predictions for the final position
            next_char_logits = logits[:, -1, :]
            
            temperature = 0.8
            top_k = 3

                    # Adjust probabilities using temperature
            next_char_logits = next_char_logits / temperature

                    # Keep only the top-k candidate characters
            k = min(top_k, next_char_logits.size(-1))

            top_values, top_indices = torch.topk(
                        next_char_logits,
                        k=k,
                        dim=-1
            )

                    # Remove all other candidates
            filtered_logits = torch.full_like(
                        next_char_logits,
                        float("-inf")
            )
            filtered_logits.scatter_(
                        dim=-1,
                        index=top_indices,
                        src=top_values
            )

                  # Convert remaining scores into probabilities
            probabilities = torch.softmax(
                        filtered_logits,
                        dim=-1
            )

                    # Sample the next character
            next_token = torch.multinomial(
                        probabilities,
                        num_samples=1
            )

            # next_token = torch.argmax(
            #     next_char_logits,
            #     dim=-1,
            #     keepdim=True
            # )

            # Add it to the sequence
            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

    # Convert generated token IDs back to text
    generated_ids = input_ids[0].tolist()
    print("Total characters:", len(generated_ids))
    print("Prompt characters:", len(prompt))
    print("Generated characters:", len(generated_ids) - len(prompt))
    return "".join(
        id_to_char[token_id]
        for token_id in generated_ids
    )


# print(generate_text("hello", max_new_chars=200))
# print(generate_text("angular", max_new_chars=100))
# print(generate_text("the model", max_new_chars=100))
print(generate_text("venky is", max_new_chars=100))
