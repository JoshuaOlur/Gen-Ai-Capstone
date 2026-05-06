"""
CS4985 Final Project
Mini LLM Pipeline From Scratch

This project demonstrates the main stages of an LLM workflow:
1. Define a use case
2. Prepare and tokenize data
3. Implement a decoder-only Transformer
4. Train with next-token prediction
5. Evaluate generated output
6. Deploy with a FastAPI endpoint
"""

from __future__ import annotations

import argparse
import math
import os
import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from fastapi import FastAPI
from pydantic import BaseModel, Field


USE_CASE = (
    "A small educational language model that explains core LLM pipeline "
    "concepts for students in CS4985."
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 1337

BATCH_SIZE = 16
BLOCK_SIZE = 64
MAX_ITERS = 300
FINE_TUNE_ITERS = 80
EVAL_INTERVAL = 50
EVAL_ITERS = 10
LEARNING_RATE = 3e-4

EMBEDDING_SIZE = 128
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.2

MODEL_FILE = "mini_llm_model.pt"

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MINI_LLM_DATA_DIR", PROJECT_ROOT / "data"))
PRETRAIN_DATA_FILE = DATA_DIR / "pretrain.txt"
FINE_TUNE_DATA_FILE = DATA_DIR / "finetune.txt"
TRUSTED_FACTS_FILE = DATA_DIR / "trusted_facts.txt"


def read_data_file(path: Path) -> str:
    """Read a required UTF-8 data file from the data folder."""
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    return path.read_text(encoding="utf-8").strip()


def load_trusted_facts(path: Path) -> List[str]:
    """Load one trusted fact per line, ignoring blanks and comments."""
    lines = read_data_file(path).splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(text: str) -> str:
    """Lowercase text and collapse repeated whitespace."""
    text = text.lower()
    return " ".join(text.split())


class CharacterTokenizer:
    """A small character-level tokenizer implemented from scratch."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(chars)}
        self.itos: Dict[int, str] = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> List[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def encode_dataset(text: str, text_tokenizer: CharacterTokenizer) -> torch.Tensor:
    """Clean and tokenize one text dataset."""
    cleaned = clean_text(text)
    return torch.tensor(text_tokenizer.encode(cleaned), dtype=torch.long)


set_seed()
PRETRAIN_TEXT = read_data_file(PRETRAIN_DATA_FILE)
FINE_TUNE_TEXT = read_data_file(FINE_TUNE_DATA_FILE)
TRUSTED_FACTS = load_trusted_facts(TRUSTED_FACTS_FILE)

cleaned_text = clean_text(
    PRETRAIN_TEXT + " " + FINE_TUNE_TEXT + " " + " ".join(TRUSTED_FACTS)
)
tokenizer = CharacterTokenizer(cleaned_text)
data = encode_dataset(PRETRAIN_TEXT, tokenizer)
fine_tune_data = encode_dataset(FINE_TUNE_TEXT, tokenizer)

split_index = int(0.9 * len(data))
train_data = data[:split_index]
val_data = data[split_index:]


def get_batch_from(source_data: torch.Tensor, label: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create one next-token prediction batch from a token sequence."""
    if len(source_data) <= BLOCK_SIZE:
        raise ValueError(
            f"{label} data must contain more than {BLOCK_SIZE} tokens. "
            "Add more training text or reduce BLOCK_SIZE."
        )

    ix = torch.randint(len(source_data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([source_data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([source_data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


def get_batch(split: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create one batch of training examples.

    x contains the current context, and y contains the next character labels.
    """
    source_data = train_data if split == "train" else val_data
    return get_batch_from(source_data, split)


class Head(nn.Module):
    """One masked self-attention head."""

    def __init__(self, head_size: int):
        super().__init__()
        self.key = nn.Linear(EMBEDDING_SIZE, head_size, bias=False)
        self.query = nn.Linear(EMBEDDING_SIZE, head_size, bias=False)
        self.value = nn.Linear(EMBEDDING_SIZE, head_size, bias=False)

        tril = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        self.register_buffer("tril", tril)

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, time, _ = x.shape

        key = self.key(x)
        query = self.query(x)
        scale = key.shape[-1] ** -0.5

        weights = query @ key.transpose(-2, -1) * scale
        weights = weights.masked_fill(self.tril[:time, :time] == 0, float("-inf"))
        weights = torch.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        value = self.value(x)
        return weights @ value


class MultiHeadAttention(nn.Module):
    """Multiple masked self-attention heads running in parallel."""

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.projection = nn.Linear(num_heads * head_size, EMBEDDING_SIZE)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.projection(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    """Position-wise neural network after attention."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(EMBEDDING_SIZE, 4 * EMBEDDING_SIZE),
            nn.ReLU(),
            nn.Linear(4 * EMBEDDING_SIZE, EMBEDDING_SIZE),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Attention, feed-forward layers, residual connections, and layer norm."""

    def __init__(self):
        super().__init__()
        head_size = EMBEDDING_SIZE // NUM_HEADS
        self.self_attention = MultiHeadAttention(NUM_HEADS, head_size)
        self.feed_forward = FeedForward()
        self.layer_norm1 = nn.LayerNorm(EMBEDDING_SIZE)
        self.layer_norm2 = nn.LayerNorm(EMBEDDING_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


class MiniGPT(nn.Module):
    """A compact decoder-only Transformer language model."""

    def __init__(self, vocab_size: int):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, EMBEDDING_SIZE)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, EMBEDDING_SIZE)

        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(NUM_LAYERS)])

        self.final_layer_norm = nn.LayerNorm(EMBEDDING_SIZE)
        self.language_model_head = nn.Linear(EMBEDDING_SIZE, vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, time = idx.shape

        token_embeddings = self.token_embedding_table(idx)
        position_embeddings = self.position_embedding_table(
            torch.arange(time, device=DEVICE)
        )

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.final_layer_norm(x)

        logits = self.language_model_head(x)

        if targets is None:
            loss = None
        else:
            batch, time, channels = logits.shape
            logits = logits.view(batch * time, channels)
            targets = targets.view(batch * time)
            loss = nn.functional.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_condensed = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_condensed)

            logits = logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)

            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)

        return idx


model = MiniGPT(tokenizer.vocab_size).to(DEVICE)
model_is_ready = False


@torch.no_grad()
def estimate_loss(eval_iters: int = EVAL_ITERS) -> Dict[str, float]:
    """Estimate training and validation loss."""
    out = {}
    model.eval()

    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Loss should not be None during evaluation.")
            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()
    return out


def train_steps(
    iterations: int,
    label: str,
    source_data: Optional[torch.Tensor] = None,
) -> None:
    """Train the model for a fixed number of next-token prediction steps."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    training_data = source_data if source_data is not None else train_data

    for iteration in range(iterations):
        if iteration % EVAL_INTERVAL == 0:
            losses = estimate_loss()
            print(
                f"{label} step {iteration}: "
                f"train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )

        xb, yb = get_batch_from(training_data, label)
        _, loss = model(xb, yb)
        if loss is None:
            raise RuntimeError("Loss should not be None during training.")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def train_model() -> None:
    """Run a small pre-training stage followed by a small fine-tuning stage."""
    global model_is_ready

    print(f"Using device: {DEVICE}")
    print("Starting pre-training with next-character prediction.")
    train_steps(MAX_ITERS, "Pre-train")

    print("Starting small course-topic fine-tuning pass.")
    train_steps(FINE_TUNE_ITERS, "Fine-tune", source_data=fine_tune_data)

    torch.save(model.state_dict(), MODEL_FILE)
    model_is_ready = True
    print(f"Training complete. Model saved to {MODEL_FILE}.")


def _load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def load_or_train_model(train_if_missing: bool = True) -> None:
    """Load the saved model, or train a new one when needed."""
    global model_is_ready

    if model_is_ready:
        return

    if os.path.exists(MODEL_FILE):
        try:
            model.load_state_dict(_load_state_dict(MODEL_FILE))
            model_is_ready = True
            print("Loaded saved model.")
            return
        except RuntimeError:
            if not train_if_missing:
                raise
            print("Saved model did not match the current architecture. Re-training.")

    if not train_if_missing:
        raise FileNotFoundError(
            f"{MODEL_FILE} was not found. Run `python mini_llm_pipeline.py --train`."
        )

    print("No saved model found. Training new model.")
    train_model()


def generate_text(prompt: str, max_new_tokens: int = 120) -> str:
    """Generate text using the trained mini model."""
    load_or_train_model()
    model.eval()

    prompt = clean_text(prompt)
    encoded_prompt = tokenizer.encode(prompt)

    if len(encoded_prompt) == 0:
        encoded_prompt = [0]

    context = torch.tensor([encoded_prompt], dtype=torch.long, device=DEVICE)
    generated_ids = model.generate(context, max_new_tokens=max_new_tokens)[0].tolist()
    return tokenizer.decode(generated_ids)


def simple_similarity(text_a: str, text_b: str) -> float:
    """Compute a simple word-overlap score for verification."""
    words_a = set(clean_text(text_a).split())
    words_b = set(clean_text(text_b).split())

    if not words_a or not words_b:
        return 0.0

    overlap = words_a.intersection(words_b)
    return len(overlap) / len(words_a.union(words_b))


def verification_agent(answer: str) -> Dict[str, object]:
    """Compare generated output against trusted course facts."""
    best_fact = ""
    best_score = 0.0

    for fact in TRUSTED_FACTS:
        score = simple_similarity(answer, fact)

        if score > best_score:
            best_score = score
            best_fact = fact

    verified = best_score >= 0.08

    if verified:
        status = "verified"
        message = "The answer appears to match trusted course facts."
    else:
        status = "needs_review"
        message = "The answer did not strongly match trusted facts and should be reviewed."

    return {
        "status": status,
        "score": round(best_score, 3),
        "closest_trusted_fact": best_fact,
        "message": message,
    }


def model_metrics() -> Dict[str, float]:
    """Return validation metrics that can be shown in the report or API."""
    load_or_train_model()
    losses = estimate_loss()
    val_loss = losses["val"]
    return {
        "train_loss": round(losses["train"], 4),
        "validation_loss": round(val_loss, 4),
        "validation_perplexity": round(math.exp(min(val_loss, 20)), 4),
    }


class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=120, ge=1, le=500)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_or_train_model()
    yield


app = FastAPI(
    title="Mini LLM Pipeline",
    description="A small LLM pipeline with training, generation, and verification.",
    version="1.0",
    lifespan=lifespan,
)


@app.get("/")
def home() -> Dict[str, str]:
    return {
        "message": "Mini LLM Pipeline is running. Use POST /generate.",
        "use_case": USE_CASE,
        "data_dir": str(DATA_DIR),
    }


@app.get("/metrics")
def metrics_api() -> Dict[str, float]:
    return model_metrics()


@app.post("/generate")
def generate_api(request: PromptRequest) -> Dict[str, object]:
    generated = generate_text(
        request.prompt,
        max_new_tokens=request.max_new_tokens,
    )

    verification = verification_agent(generated)

    return {
        "prompt": request.prompt,
        "generated_response": generated,
        "verification_agent": verification,
    }


def run_demo(prompt: str, max_new_tokens: int) -> None:
    output = generate_text(prompt, max_new_tokens=max_new_tokens)
    verification_result = verification_agent(output)
    metrics = model_metrics()

    print("\nPrompt:")
    print(prompt)

    print("\nGenerated Output:")
    print(output)

    print("\nVerification Agent Result:")
    print(verification_result)

    print("\nEvaluation Metrics:")
    print(metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the CS4985 mini LLM pipeline.")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a fresh model and save it.",
    )
    parser.add_argument(
        "--prompt",
        default="Explain what a transformer is",
        help="Prompt to send to the mini model.",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=120,
        help="Number of new characters to generate.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.train:
        train_model()

    run_demo(args.prompt, args.tokens)


if __name__ == "__main__":
    main()
