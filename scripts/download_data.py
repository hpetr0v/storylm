import argparse
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.toml"


DownloadFile = Callable[[str, Path], Path]
ProviderFactory = Callable[[Mapping[str, object]], DownloadFile]


def require_string(config: Mapping[str, object], key: str) -> str:
    value = config.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid configuration field: {key}")

    return value


def create_huggingface_provider(source: Mapping[str, object]) -> DownloadFile:
    repo_id = require_string(source, "repo_id")
    revision = require_string(source, "revision")

    def download(filename: str, output_dir: Path) -> Path:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                filename=filename,
                local_dir=output_dir,
            )
        )

    return download


PROVIDERS: dict[str, ProviderFactory] = {
    "huggingface": create_huggingface_provider,
}


def download_dataset(
    files: Mapping[str, str],
    output_dir: Path,
    download_file: DownloadFile,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for split, filename in files.items():
        path = download_file(filename, output_dir)
        print(f"{split}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a configured dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    try:
        with args.config.open("rb") as file:
            datasets = tomllib.load(file)["datasets"]

        config = datasets[args.dataset]

        provider = require_string(config, "provider")
        output_dir = Path(require_string(config, "output_dir"))

        if provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider: {provider}")

        files = config["files"]

        if not isinstance(files, dict) or not files:
            raise ValueError("Dataset must specify at least one file")

        for split in files:
            require_string(files, split)

        download_file = PROVIDERS[provider](config["source"])

    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    download_dataset(files, output_dir, download_file)


if __name__ == "__main__":
    main()
