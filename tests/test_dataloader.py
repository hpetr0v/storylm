from pathlib import Path

import numpy as np
import pytest
import torch

from storylm.data.dataloader import DataLoader
from storylm.data.dataset import TokenDataset


@pytest.fixture
def dataset(tmp_path: Path) -> TokenDataset:
    path = tmp_path / "train.bin"
    np.arange(60_000, 60_012, dtype="<u2").tofile(path)
    return TokenDataset(path, dtype="<u2")


def test_next_batch_returns_shifted_long_sequences(dataset: TokenDataset) -> None:
    device = torch.device("cpu")
    loader = DataLoader(dataset, batch_size=4, context_length=3, device=device, seed=7)

    inputs, targets = loader.next_batch()

    assert inputs.shape == targets.shape == (4, 3)
    assert inputs.dtype == targets.dtype == torch.long
    assert inputs.device == targets.device == device
    starts = inputs[:, :1]
    torch.testing.assert_close(inputs, starts + torch.arange(3))
    torch.testing.assert_close(targets, starts + torch.arange(1, 4))


def test_sampling_includes_both_boundary_windows_with_replacement(dataset: TokenDataset) -> None:
    loader = DataLoader(dataset, batch_size=32, context_length=10, device="cpu", seed=7)

    inputs, targets = loader.next_batch()

    assert set(zip(inputs[:, 0].tolist(), targets[:, -1].tolist())) == {(60_000, 60_010), (60_001, 60_011)}


def test_single_valid_window_can_fill_a_batch(dataset: TokenDataset) -> None:
    loader = DataLoader(dataset, batch_size=3, context_length=11, device="cpu", seed=0)

    inputs, targets = loader.next_batch()

    assert inputs.tolist() == [list(range(60_000, 60_011))] * 3
    assert targets.tolist() == [list(range(60_001, 60_012))] * 3


def test_same_seed_reproduces_batches_with_independent_rng_state(dataset: TokenDataset) -> None:
    train = DataLoader(dataset, batch_size=8, context_length=2, device="cpu", seed=11)
    validation = DataLoader(dataset, batch_size=8, context_length=2, device="cpu", seed=11)

    first = train.next_batch()
    second = train.next_batch()
    assert not torch.equal(first[0], second[0])

    for expected in (first, second):
        actual = validation.next_batch()
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("dataset", None, TypeError),
        ("batch_size", 0, ValueError),
        ("batch_size", True, TypeError),
        ("context_length", 0, ValueError),
        ("context_length", 1.5, TypeError),
        ("context_length", 12, ValueError),
        ("seed", -1, ValueError),
        ("seed", None, TypeError),
        ("device", None, TypeError),
        ("device", "invalid-device", RuntimeError),
    ],
)
def test_invalid_loader_arguments(dataset: TokenDataset, name: str, value: object, error: type[Exception]) -> None:
    options = {"dataset": dataset, "batch_size": 2, "context_length": 3, "device": "cpu", "seed": 0}
    options[name] = value

    with pytest.raises(error):
        DataLoader(**options)
