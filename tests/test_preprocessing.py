from collections.abc import Sequence
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from storylm.data import preprocessing
from storylm.data.preprocessing import iter_documents, prepare_split


class StubTokenizer:
    def __init__(self, documents: dict[str, list[int]], *, eos_id: int | None = 9, vocab_size: int = 65_536) -> None:
        self.documents = documents
        self.eos_id = eos_id
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        return self.documents[text]

    def decode(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    def token_to_id(self, token: str) -> int | None:
        return self.eos_id if token == "<eos>" else None


@pytest.mark.parametrize("chunk_size", [1, 3, 10, 65_536])
def test_iter_documents_handles_split_separators_and_keeps_document_text(chunk_size: int) -> None:
    source = StringIO("<sep>  café\n<sep><sep> \n <sep>next<se")

    assert list(iter_documents(source, "<sep>", chunk_size=chunk_size)) == ["  café\n", "next<se"]


def test_iter_documents_rejects_empty_separator() -> None:
    with pytest.raises(ValueError, match="separator must not be empty"):
        list(iter_documents(StringIO("story"), ""))


def test_prepare_split_writes_little_endian_ids_and_eos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "train.txt"
    source.write_text("first|second||third|", encoding="utf-8")
    destination = tmp_path / "processed" / "train.bin"
    tokenizer = StubTokenizer({"first": [0, 0x1234], "second": [0xFFFF], "third": []})
    progress: list[tuple[int, int]] = []
    monkeypatch.setattr(preprocessing, "WRITE_BUFFER_TOKENS", 4)

    def record_progress(documents: int, tokens: int) -> None:
        assert not destination.exists()
        progress.append((documents, tokens))

    count = prepare_split(
        source,
        destination,
        tokenizer,
        separator="|",
        eos_token="<eos>",
        on_progress=record_progress,
    )

    assert count == 6
    assert progress == [(2, 5)]
    assert destination.read_bytes() == bytes.fromhex("0000 3412 0900 ffff 0900 0900")
    assert np.fromfile(destination, dtype="<u2").tolist() == [0, 0x1234, 9, 0xFFFF, 9, 9]


@pytest.mark.parametrize("invalid_id", [-1, 65_536])
@pytest.mark.parametrize("existing_output", [False, True])
def test_invalid_token_after_buffered_write_never_publishes_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_id: int, existing_output: bool
) -> None:
    source = tmp_path / "train.txt"
    source.write_text("valid|invalid", encoding="utf-8")
    destination = tmp_path / "train.bin"
    if existing_output:
        destination.write_bytes(b"previous output")
    monkeypatch.setattr(preprocessing, "WRITE_BUFFER_TOKENS", 1)

    tokenizer = StubTokenizer({"valid": [1], "invalid": [invalid_id]})
    with pytest.raises(ValueError, match=rf"Document 2 has invalid uint16 token ID {invalid_id}"):
        prepare_split(source, destination, tokenizer, separator="|", eos_token="<eos>")

    if existing_output:
        assert destination.read_bytes() == b"previous output"
    else:
        assert not destination.exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    ("eos_id", "vocab_size", "error"),
    [
        (None, 100, "missing from the tokenizer vocabulary"),
        (65_536, 100, "invalid uint16 ID"),
        (9, 65_537, "Vocabulary size .* does not fit uint16"),
    ],
)
def test_prepare_split_rejects_incompatible_tokenizer(tmp_path: Path, eos_id: int | None, vocab_size: int, error: str) -> None:
    source = tmp_path / "train.txt"
    source.write_text("story", encoding="utf-8")
    destination = tmp_path / "train.bin"

    with pytest.raises(ValueError, match=error):
        prepare_split(
            source,
            destination,
            StubTokenizer({"story": [1]}, eos_id=eos_id, vocab_size=vocab_size),
            separator="|",
            eos_token="<eos>",
        )

    assert not destination.exists()


def test_prepare_split_refuses_empty_output(tmp_path: Path) -> None:
    source = tmp_path / "train.txt"
    source.write_text("|  |", encoding="utf-8")
    destination = tmp_path / "train.bin"

    with pytest.raises(ValueError, match="No nonempty documents"):
        prepare_split(source, destination, StubTokenizer({}), separator="|", eos_token="<eos>")

    assert not destination.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_prepare_split_cleans_up_if_publication_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "train.txt"
    source.write_text("story", encoding="utf-8")
    destination = tmp_path / "train.bin"
    destination.write_bytes(b"previous output")

    def reject_replace(temporary: Path, target: Path) -> Path:
        assert target == destination
        assert temporary.read_bytes() == bytes.fromhex("0100 0900")
        raise PermissionError("could not replace output")

    monkeypatch.setattr(Path, "replace", reject_replace)
    with pytest.raises(PermissionError, match="could not replace output"):
        prepare_split(source, destination, StubTokenizer({"story": [1]}), separator="|", eos_token="<eos>")

    assert destination.read_bytes() == b"previous output"
    assert not list(tmp_path.glob("*.tmp"))
