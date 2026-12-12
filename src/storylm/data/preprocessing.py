import json
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import numpy as np

from storylm.data.dataset import metadata_path
from storylm.tokenization import Tokenizer

WRITE_BUFFER_TOKENS = 64 * 1024


def _token_dtype(vocab_size: int) -> np.dtype[np.generic]:
    if type(vocab_size) is not int or not 1 <= vocab_size <= 2**32:
        raise ValueError(f"Vocabulary size {vocab_size} does not fit uint8, uint16 or uint32 token IDs")
    if vocab_size <= 256:
        return np.dtype("u1")
    if vocab_size <= 65_536:
        return np.dtype("<u2")
    return np.dtype("<u4")


def iter_documents(source: TextIO, separator: str, *, chunk_size: int = 64 * 1024) -> Iterator[str]:
    """Split text incrementally, preserving whitespace in nonempty documents."""
    if not separator:
        raise ValueError("Document separator must not be empty")
    if chunk_size < 1:
        raise ValueError("Read chunk size must be positive")

    fragments: list[str] = []
    tail = ""
    overlap = len(separator) - 1
    while chunk := source.read(chunk_size):
        *complete, tail = (tail + chunk).split(separator)
        for fragment in complete:
            fragments.append(fragment)
            document = "".join(fragments)
            fragments.clear()
            if document.strip():
                yield document

        # Only the trailing characters can start a separator that spans two reads.
        if len(tail) > overlap:
            cut = len(tail) - overlap
            fragments.append(tail[:cut])
            tail = tail[cut:]

    fragments.append(tail)
    document = "".join(fragments)
    if document.strip():
        yield document


def prepare_split(
    input_path: Path,
    output_path: Path,
    tokenizer: Tokenizer,
    *,
    separator: str,
    eos_token: str,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Encode and publish one split. Return the number of tokens written."""
    sidecar = metadata_path(output_path)
    if input_path.resolve() in (output_path.resolve(), sidecar.resolve()):
        raise ValueError("Input and output paths must be different")

    vocab_size = tokenizer.vocab_size
    dtype = _token_dtype(vocab_size)

    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"EOS token {eos_token!r} is missing from the tokenizer vocabulary")
    if type(eos_id) is not int or not 0 <= eos_id < vocab_size:
        raise ValueError(f"EOS token {eos_token!r} has invalid ID {eos_id!r} for vocabulary size {vocab_size}")
    if not separator:
        raise ValueError("Document separator must not be empty")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buffer: list[int] = []
    token_count = 0
    with TemporaryDirectory(dir=output_path.parent, prefix=f".{output_path.name}.staging.") as temporary_dir:
        staged = Path(temporary_dir)
        tokens = staged / "tokens.bin"
        with input_path.open(encoding="utf-8", newline="") as source, tokens.open("wb") as output:
            for document_number, document in enumerate(iter_documents(source, separator), start=1):
                ids = tokenizer.encode(document)
                for token_id in ids:
                    if type(token_id) is not int or not 0 <= token_id < vocab_size:
                        raise ValueError(f"Document {document_number:,} has invalid token ID {token_id!r} for vocabulary size {vocab_size}")

                buffer.extend(ids)
                buffer.append(eos_id)
                token_count += len(ids) + 1

                if len(buffer) >= WRITE_BUFFER_TOKENS:
                    output.write(np.asarray(buffer, dtype=dtype).tobytes())
                    buffer.clear()
                    if on_progress is not None:
                        on_progress(document_number, token_count)

            if token_count == 0:
                raise ValueError(f"No nonempty documents found in {input_path}")
            if buffer:
                output.write(np.asarray(buffer, dtype=dtype).tobytes())

        metadata = {"dtype": dtype.str, "token_count": token_count}
        metadata_file = staged / "metadata.json"
        metadata_file.write_text(json.dumps(metadata) + "\n", encoding="utf-8")

        # Hide the old dtype before replacing the binary.
        previous = staged / "previous.json"
        with suppress(FileNotFoundError):
            sidecar.replace(previous)
        try:
            tokens.replace(output_path)
        except OSError:
            if previous.exists():
                previous.replace(sidecar)
            raise
        metadata_file.replace(sidecar)

    return token_count
