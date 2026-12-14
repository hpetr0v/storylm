"""Train StoryLM on preprocessed tokens."""

import argparse
import tomllib
from pathlib import Path

import torch

from storylm.data.dataset import TokenDataset
from storylm.model import ModelConfig, Transformer
from storylm.tokenization.huggingface import HuggingFaceTokenizer
from storylm.training import TrainingConfig, train

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/train.toml"


def main() -> None:
    """Load the run configuration, model, and datasets, then start training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Training TOML file. Paths inside it are relative to the project root.")
    args = parser.parse_args()
    with args.config.open("rb") as file:
        settings = tomllib.load(file)

    paths = settings["paths"]
    config = TrainingConfig(**settings["training"])
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = HuggingFaceTokenizer.load(PROJECT_ROOT / paths["tokenizer"])
    model_config = ModelConfig(vocab_size=tokenizer.vocab_size, **settings["model"])
    model = Transformer(model_config).to(device)

    data_dir = PROJECT_ROOT / paths["data_dir"]
    train_dataset = TokenDataset(data_dir / "train.bin", dtype="<u2")
    validation_dataset = TokenDataset(data_dir / "validation.bin", dtype="<u2")
    train(model, train_dataset, validation_dataset, config, PROJECT_ROOT / paths["checkpoint_dir"])


if __name__ == "__main__":
    main()
