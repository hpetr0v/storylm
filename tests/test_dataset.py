import json
from pathlib import Path

import numpy as np
import pytest

from storylm.data.dataset import TokenDataset


def test_token_dataset_maps_read_only_little_endian_tokens(tmp_path: Path) -> None:
    path = tmp_path / "train.bin"
    path.write_bytes(bytes.fromhex("0000 3412 ffff 0200"))

    dataset = TokenDataset(str(path), dtype="<u2")
    tokens = dataset[1:3]

    assert len(dataset) == 4
    assert dataset[0] == 0
    assert dataset[-1] == 2
    assert isinstance(tokens, np.memmap)
    assert tokens.mode == "r"
    assert tokens.tolist() == [0x1234, 0xFFFF]
    with pytest.raises(ValueError, match="read-only"):
        tokens[0] = 0
    with pytest.raises(IndexError):
        dataset[4]


@pytest.mark.parametrize("contents", [b"", b"\x00", b"\x00\x00\x00"])
def test_token_dataset_rejects_empty_or_incomplete_files(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "train.bin"
    path.write_bytes(contents)

    with pytest.raises(ValueError, match="complete uint16 tokens"):
        TokenDataset(path, dtype="<u2")


def test_token_dataset_rejects_missing_file_and_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TokenDataset(tmp_path / "missing.bin")
    with pytest.raises(ValueError, match="regular token file"):
        TokenDataset(tmp_path)


def test_token_dataset_requires_metadata_or_explicit_dtype(tmp_path: Path) -> None:
    path = tmp_path / "train.bin"
    path.write_bytes(bytes.fromhex("0100 0200"))

    with pytest.raises(FileNotFoundError, match="pass dtype explicitly"):
        TokenDataset(path)
    with pytest.raises(ValueError, match="Expected a uint8, uint16 or uint32"):
        TokenDataset(path, dtype="<i2")


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({"dtype": "<f4", "token_count": 1}, "Invalid token metadata"),
        ({"dtype": "<u2", "token_count": 3}, "does not match the size"),
    ],
)
def test_token_dataset_validates_metadata(tmp_path: Path, metadata: dict[str, str | int], error: str) -> None:
    path = tmp_path / "train.bin"
    path.write_bytes(bytes.fromhex("0000 0100"))
    path.with_name("train.bin.json").write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        TokenDataset(path)
