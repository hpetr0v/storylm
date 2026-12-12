import json
from os import fstat
from os.path import samestat
from pathlib import Path
from stat import S_ISREG
from typing import SupportsIndex

import numpy as np
from numpy.typing import NDArray


def metadata_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.json")


def _read_metadata(path: Path) -> tuple[str, int]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing token metadata {path}; pass dtype explicitly for a raw token file") from error
    if isinstance(metadata, dict):
        dtype, count = metadata.get("dtype"), metadata.get("token_count")
        if dtype in ("|u1", "<u2", "<u4") and type(count) is int and count > 0:
            return dtype, count
    raise ValueError(f"Invalid token metadata: {path}")


class TokenDataset:
    """Read-only view of a preprocessed token file."""

    def __init__(self, path: str | Path, *, dtype: str | np.dtype[np.generic] | type[np.generic] | None = None) -> None:
        path = Path(path)
        if not S_ISREG(path.stat().st_mode):
            raise ValueError(f"Expected a regular token file: {path}")

        with path.open("rb") as source:
            info = fstat(source.fileno())
            sidecar = metadata_path(path)
            expected_count = None
            if dtype is None:
                dtype, expected_count = _read_metadata(sidecar)
                if not samestat(info, path.stat()):
                    raise ValueError(f"Token file changed while opening it: {path}")

            token_dtype = np.dtype(dtype)
            if token_dtype.kind != "u" or token_dtype.itemsize not in (1, 2, 4):
                raise ValueError(f"Expected a uint8, uint16 or uint32 token dtype, got {token_dtype}")
            if info.st_size == 0 or info.st_size % token_dtype.itemsize:
                raise ValueError(f"Expected a nonempty file of complete {token_dtype.name} tokens: {path}")
            if expected_count is not None and info.st_size != expected_count * token_dtype.itemsize:
                raise ValueError(f"Token count in {sidecar} does not match the size of {path}")

            self._tokens = np.memmap(source, dtype=token_dtype, mode="r")

    def __len__(self) -> int:
        return len(self._tokens)

    def __getitem__(self, index: SupportsIndex | slice) -> np.generic | NDArray[np.generic]:
        return self._tokens[index]
