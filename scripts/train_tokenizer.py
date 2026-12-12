import argparse
import tomllib
from pathlib import Path

from storylm.tokenization.huggingface import HuggingFaceTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "tokenizer.toml",
    )

    args = parser.parse_args()

    with args.config.open("rb") as file:
        config = tomllib.load(file)["tokenizer"]

    with (CONFIG_DIR / "datasets.toml").open("rb") as file:
        datasets = tomllib.load(file)["datasets"]

    files = [
        PROJECT_ROOT
        / datasets[name]["output_dir"]
        / datasets[name]["files"]["train"]
        for name in config["datasets"]
    ]

    if not files:
        raise ValueError("No training files specified")

    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_path = PROJECT_ROOT / config["output_path"]

    match config["implementation"]:
        case "huggingface_byte_bpe":
            tokenizer = HuggingFaceTokenizer.train(
                files,
                **config["options"],
            )

        case implementation:
            raise ValueError(
                f"Unsupported tokenizer: {implementation}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Tokenizer saved to: {output_path}")


if __name__ == "__main__":
    main()
