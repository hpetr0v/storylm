from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

import numpy as np

from storylm.tokenization import Tokenizer

TOKEN_DTYPE = np.dtype("<u2")
MAX_TOKEN_ID = np.iinfo(TOKEN_DTYPE).max
WRITE_BUFFER_TOKENS = 64 * 1024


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
    """Write one split atomically and return its token count, including EOS tokens."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    vocab_size = tokenizer.vocab_size
    if not 1 <= vocab_size <= MAX_TOKEN_ID + 1:
        raise ValueError(f"Vocabulary size {vocab_size} does not fit uint16 token IDs")

    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"EOS token {eos_token!r} is missing from the tokenizer vocabulary")
    if type(eos_id) is not int or not 0 <= eos_id <= MAX_TOKEN_ID:
        raise ValueError(f"EOS token {eos_token!r} has invalid uint16 ID {eos_id!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pending: list[int] = []
    token_count = 0
    temporary_path: Path | None = None
    try:
        with (
            input_path.open(encoding="utf-8", newline="") as source,
            NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp", delete=False) as output,
        ):
            temporary_path = Path(output.name)
            for document_number, document in enumerate(iter_documents(source, separator), start=1):
                ids = tokenizer.encode(document)
                for token_id in ids:
                    if type(token_id) is not int or not 0 <= token_id <= MAX_TOKEN_ID:
                        raise ValueError(f"Document {document_number:,} has invalid uint16 token ID {token_id!r}")

                pending.extend(ids)
                pending.append(eos_id)
                token_count += len(ids) + 1

                if len(pending) >= WRITE_BUFFER_TOKENS:
                    output.write(np.asarray(pending, dtype=TOKEN_DTYPE).tobytes())
                    pending.clear()
                    if on_progress is not None:
                        on_progress(document_number, token_count)

            if token_count == 0:
                raise ValueError(f"No nonempty documents found in {input_path}")
            if pending:
                output.write(np.asarray(pending, dtype=TOKEN_DTYPE).tobytes())

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return token_count
