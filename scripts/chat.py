"""Chat with a trained StoryLM model."""

import argparse
import math
import tomllib
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from storylm.model import KVCache, ModelConfig, Transformer
from storylm.tokenization import Tokenizer
from storylm.tokenization.huggingface import HuggingFaceTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True, slots=True)
class ChatConfig:
    """Sampling and conversation settings."""

    max_new_tokens: int
    temperature: float
    top_k: int
    history_turns: int


@cache
def load_chat_config() -> ChatConfig:
    """Read the default generation settings once per session."""
    with (CONFIG_DIR / "chat.toml").open("rb") as file:
        return ChatConfig(**tomllib.load(file)["chat"])


@cache
def load_eos_token() -> str:
    """Read the end-of-text token used during dataset preprocessing."""
    with (CONFIG_DIR / "preprocessing.toml").open("rb") as file:
        token = tomllib.load(file)["preprocessing"]["eos_token"]
    if not isinstance(token, str) or not token:
        raise ValueError("preprocessing.eos_token must be a nonempty string")
    return token


@torch.inference_mode()
def generate_tokens(
    model: Transformer,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
) -> Generator[int, None, None]:
    """Generate a continuation of the prompt one token at a time.

    Args:
        model: Transformer in evaluation mode.
        tokenizer: Tokenizer used to train the model.
        prompt: Text to continue, including any conversation history.
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature. Zero selects the most likely token.

    Yields:
        Generated token IDs up to, but excluding, the end-of-text token.

    Raises:
        ValueError: If the prompt encodes to no tokens, the token limit is
            below one, or the temperature is negative or nonfinite.
    """
    settings = load_chat_config()
    if max_new_tokens is None:
        max_new_tokens = settings.max_new_tokens
    if temperature is None:
        temperature = settings.temperature
    if settings.top_k < 1:
        raise ValueError("top_k must be positive")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")

    context_length = model.config.max_seq_len
    context = deque(tokenizer.encode(prompt)[-context_length:], maxlen=context_length)
    if not context:
        raise ValueError("Prompt must contain at least one token")

    eos_id = tokenizer.token_to_id(load_eos_token())
    device = next(model.parameters()).device
    cache = KVCache() if model.config.is_causal else None

    for _ in range(max_new_tokens):
        if cache is not None and cache.length == context_length:
            # The window shifted. Recompute the retained tokens at their new positions.
            cache.length = 0

        input_ids = [context[-1]] if cache is not None and cache.length else list(context)
        tokens = torch.tensor([input_ids], dtype=torch.long, device=device)

        if cache is None:
            logits = model(tokens)[0, -1]
        else:
            logits = model.forward_cached(tokens, cache)[0]

        if temperature == 0:
            next_id = int(logits.argmax().item())
        else:
            scores, token_ids = logits.topk(min(settings.top_k, logits.numel()))
            choice = torch.multinomial((scores / temperature).softmax(dim=-1), 1)
            next_id = int(token_ids[choice].item())

        if next_id == eos_id:
            break

        context.append(next_id)
        yield next_id


def generate_reply(
    model: Transformer,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
) -> str:
    """Decode the complete reply and strip surrounding whitespace."""
    ids = generate_tokens(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    return tokenizer.decode(list(ids)).strip()


def main() -> None:
    """Load the checkpoint and tokenizer, then stream replies in the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-config", type=Path, default=CONFIG_DIR / "train.toml", help="Training configuration supplying the default artifact paths."
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--temperature",
        type=float,
        help="Set to 0 to always pick the most likely token.",
    )
    args = parser.parse_args()

    try:
        settings = load_chat_config()
        if args.checkpoint is None or args.tokenizer is None:
            with args.train_config.open("rb") as file:
                paths = tomllib.load(file)["paths"]
            if args.checkpoint is None:
                args.checkpoint = PROJECT_ROOT / paths["checkpoint"]
            if args.tokenizer is None:
                args.tokenizer = PROJECT_ROOT / paths["tokenizer"]
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Cannot load chat settings: {error}")

    if args.max_new_tokens is None:
        args.max_new_tokens = settings.max_new_tokens
    if args.temperature is None:
        args.temperature = settings.temperature

    for path in (args.checkpoint, args.tokenizer):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["config"])

    tokenizer = HuggingFaceTokenizer.load(args.tokenizer)
    if config.vocab_size != tokenizer.vocab_size:
        parser.error("The checkpoint and tokenizer have different vocabulary sizes")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    history: deque[str] = deque(maxlen=settings.history_turns)
    print(f"StoryLM on {device}. Type /quit to exit.")

    try:
        while True:
            message = input("User: ").strip()
            if message == "/quit":
                break
            if not message:
                continue

            prompt = "\n".join([*history, message])
            ids = generate_tokens(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )

            print("Assistant: ", end="", flush=True)
            chunks: list[str] = []
            for chunk in tokenizer.decode_stream(ids):
                if not chunks:
                    chunk = chunk.lstrip()
                if chunk:
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)

            reply = "".join(chunks).strip()
            print("" if reply else "[end of text]")
            history.append(f"{message}\n{reply}")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
