
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import VenkyGPT


# Load the trained checkpoint
CHECKPOINT_PATH = Path(__file__).parent / "venkygpt.pth"

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False,
)

vocab_size = checkpoint["vocab_size"]
embedding_dim = checkpoint["embedding_dim"]
sequence_length = checkpoint["sequence_length"]
num_layers = checkpoint["num_layers"]

char_to_id = checkpoint["char_to_id"]
id_to_char = checkpoint["id_to_char"]

# Create the model using the saved architecture
model = VenkyGPT(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    max_seq_length=sequence_length,
    num_layers=num_layers,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("VenkyGPT model loaded successfully!")


# Create FastAPI application
app = FastAPI(title="VenkyGPT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int = 3


class ChatResponse(BaseModel):
    response: str


def generate_text(
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 3,
) -> str:

    # Keep only characters known to the tokenizer
    prompt_tokens = [
        char_to_id[char]
        for char in prompt
        if char in char_to_id
    ]

    if not prompt_tokens:
        raise ValueError(
            "Prompt contains no characters from the training vocabulary."
        )

    generated_tokens = []

    context = torch.tensor(
        [prompt_tokens],
        dtype=torch.long,
    )

    with torch.no_grad():
        for _ in range(max_new_tokens):

            # Keep context within the model's limit
            context = context[:, -sequence_length:]

            logits = model(context)

            # Get next-character predictions
            next_token_logits = logits[:, -1, :]

            # Apply temperature
            next_token_logits = (
                next_token_logits / max(temperature, 0.01)
            )

            # Keep only top-k predictions
            k = min(top_k, vocab_size)

            values, indices = torch.topk(
                next_token_logits,
                k=k,
            )

            filtered_logits = torch.full_like(
                next_token_logits,
                float("-inf"),
            )

            filtered_logits.scatter_(
                1,
                indices,
                values,
            )

            probabilities = torch.softmax(
                filtered_logits,
                dim=-1,
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            token_id = next_token.item()

            generated_tokens.append(token_id)

            context = torch.cat(
                [context, next_token],
                dim=1,
            )

    generated_text = "".join(
        id_to_char[token_id]
        for token_id in generated_tokens
    )

    return generated_text


@app.get("/")
def home():
    return {
        "message": "VenkyGPT API is running"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "model": "VenkyGPT",
        "vocab_size": vocab_size,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if request.max_new_tokens < 1:
        raise HTTPException(
            status_code=400,
            detail="max_new_tokens must be greater than 0",
        )

    if not 0.1 <= request.temperature <= 2.0:
        raise HTTPException(
            status_code=400,
            detail="temperature must be between 0.1 and 2.0",
        )

    if request.top_k < 1:
        raise HTTPException(
            status_code=400,
            detail="top_k must be at least 1",
        )

    try:
        response = generate_text(
            prompt=request.prompt,
            max_new_tokens=min(request.max_new_tokens, 300),
            temperature=request.temperature,
            top_k=request.top_k,
        )

        return ChatResponse(response=response)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )
