"""Save StoryLM checkpoints and append metrics to CSV logs."""

from csv import DictWriter
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from storylm.model import Transformer


def append_csv_row(path: Path, row: dict[str, str | int | float]) -> None:
    """Append a row, writing the header once. Use the same key order for every row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as log:
        writer = DictWriter(log, fieldnames=list(row))
        if log.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path: Path, model: Transformer, optimizer: torch.optim.Optimizer, step: int) -> None:
    """Write a complete checkpoint before replacing the previous file.

    Args:
        path: Destination file. Missing parent directories are created automatically.
        model: Model whose configuration and parameters will be saved.
        optimizer: Optimizer whose state will be saved with the model.
        step: Number of completed optimizer updates.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary_path = Path(file.name)
            torch.save(
                {
                    "config": asdict(model.config),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                },
                file,
            )
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
