import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from storylm.data.dataset import TokenDataset


class DataLoader:
    """Sample batches of next-token prediction examples with replacement."""

    def __init__(
        self,
        dataset: TokenDataset,
        batch_size: int,
        context_length: int,
        device: str | torch.device,
        seed: int,
    ) -> None:
        if not isinstance(dataset, TokenDataset):
            raise TypeError("dataset must be a TokenDataset")

        for name, value, minimum in (("batch_size", batch_size, 1), ("context_length", context_length, 1), ("seed", seed, 0)):
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")

        if context_length >= len(dataset):
            raise ValueError("dataset must contain at least context_length + 1 tokens")

        if not isinstance(device, (str, torch.device)):
            raise TypeError("device must be a string or torch.device")

        self._device = torch.device(device)
        self._batch_size = batch_size
        self._rng = np.random.default_rng(seed)
        self._windows = sliding_window_view(dataset[:], context_length + 1)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self._rng.integers(len(self._windows), size=self._batch_size)
        # Advanced indexing copies only the sampled windows out of the memory map.
        tokens: np.ndarray[tuple[int, int], np.dtype[np.generic]] = self._windows[starts]
        tokens = tokens.astype(tokens.dtype.newbyteorder("="), copy=False)
        batch = torch.from_numpy(tokens).to(device=self._device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:]
