import argparse
import tomllib
from pathlib import Path
from time import monotonic
from typing import Any

from storylm.data.preprocessing import prepare_split
from storylm.tokenization import Tokenizer
from storylm.tokenization.huggingface import HuggingFaceTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "preprocessing.toml"
SPLITS = ("train", "validation")


def read_table(path: Path, key: str) -> dict[str, Any]:
    try:
        with path.open("rb") as file:
            config = tomllib.load(file)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path}: {error}") from error
    table = config.get(key)
    if not isinstance(table, dict):
        raise TypeError(f"{path}: expected a [{key}] table")
    return table


def prepare_configured_split(
    split: str,
    input_path: Path,
    output_path: Path,
    tokenizer: Tokenizer,
    *,
    separator: str,
    eos_token: str,
) -> None:
    print(f"{split}: reading {input_path}", flush=True)
    next_report = monotonic() + 5

    def report_progress(documents: int, tokens: int) -> None:
        nonlocal next_report
        now = monotonic()
        if now >= next_report:
            print(f"{split}: {documents:,} documents, {tokens:,} tokens", flush=True)
            next_report = now + 5

    try:
        tokens = prepare_split(
            input_path,
            output_path,
            tokenizer,
            separator=separator,
            eos_token=eos_token,
            on_progress=report_progress,
        )
    except Exception as error:
        raise RuntimeError(f"Could not prepare {split} split from {input_path}: {error}") from error

    print(f"{split}: wrote {tokens:,} tokens to {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare token ID files for model training.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    try:
        config = read_table(args.config, "preprocessing")
        datasets = read_table(CONFIG_DIR / "datasets.toml", "datasets")
        tokenizer_config = read_table(CONFIG_DIR / "tokenizer.toml", "tokenizer")

        dataset_name = config["dataset"]
        if not isinstance(dataset_name, str) or dataset_name not in datasets:
            raise ValueError(f"Unknown dataset {dataset_name!r} in {args.config}")

        dataset = datasets[dataset_name]
        raw_dir = PROJECT_ROOT / dataset["output_dir"]
        output_dir = PROJECT_ROOT / config["output_dir"]

        separator = config["document_separator"]
        eos_token = config["eos_token"]

        for field, value in (("document_separator", separator), ("eos_token", eos_token)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{args.config}: {field} must be a nonempty string")

        inputs = {split: raw_dir / dataset["files"][split] for split in SPLITS}
        for split, path in inputs.items():
            if not path.is_file():
                raise FileNotFoundError(f"{split} split file not found: {path}")

        implementation = tokenizer_config["implementation"]
        if implementation != "huggingface_byte_bpe":
            raise ValueError(f"Unsupported tokenizer implementation: {implementation!r}")

        tokenizer_path = PROJECT_ROOT / tokenizer_config["output_path"]
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer artifact not found: {tokenizer_path}")

        try:
            tokenizer = HuggingFaceTokenizer.load(tokenizer_path)
        except Exception as error:
            raise ValueError(f"Could not load tokenizer from {tokenizer_path}: {error}") from error

        for split, input_path in inputs.items():
            prepare_configured_split(
                split,
                input_path,
                output_dir / f"{split}.bin",
                tokenizer,
                separator=separator,
                eos_token=eos_token,
            )
    except KeyError as error:
        parser.error(f"Missing configuration key: {error}")
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
