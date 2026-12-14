import csv
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from storylm.data.dataset import TokenDataset
from storylm.model import ModelConfig, Transformer
from storylm.training import TrainingConfig, cosine_learning_rate, early_stop_reason, train


@pytest.fixture
def config() -> TrainingConfig:
    with (Path(__file__).resolve().parents[1] / "configs/train.toml").open("rb") as file:
        return TrainingConfig(**tomllib.load(file)["training"])


def test_cosine_schedule(config: TrainingConfig) -> None:
    assert cosine_learning_rate(0, 100, config) == pytest.approx(config.max_learning_rate)
    assert cosine_learning_rate(50, 100, config) == pytest.approx((config.max_learning_rate + config.min_learning_rate) / 2)
    assert cosine_learning_rate(100, 100, config) == pytest.approx(config.min_learning_rate)


def test_early_stopping(config: TrainingConfig) -> None:
    config = replace(config, min_early_stop_steps=5, gap_patience=2, plateau_patience=3)
    plateau = [(1.0, 1.0)] * 4
    assert early_stop_reason(4, plateau, config) is None
    assert early_stop_reason(5, plateau, config)
    assert early_stop_reason(5, [(1.0, 1.0), (1.0, 2.0), (1.0, 2.0)], config)
    assert early_stop_reason(5, plateau + [(0.8, 0.9)], config) is None


def test_training_logs_and_saves_final_step(config: TrainingConfig, tmp_path: Path) -> None:
    config = replace(config, max_steps=3, batch_size=2, eval_batches=1, eval_interval=1, log_interval=1, checkpoint_interval=2)
    np.arange(16, dtype="<u2").tofile(tmp_path / "tokens.bin")
    dataset = TokenDataset(tmp_path / "tokens.bin", dtype="<u2")
    model = Transformer(ModelConfig(vocab_size=16, embedding_dim=8, num_layers=1, ffn_dim=16, max_seq_len=4))
    output = tmp_path / "checkpoints"
    checkpoint_path = output / "tiny.pt"
    train(model, dataset, dataset, config, checkpoint_path)

    with (output / "training_log.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["tokens_processed"]) for row in rows] == [8, 16, 24]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 3
    assert checkpoint["optimizer"]["param_groups"][0]["lr"] == pytest.approx(config.min_learning_rate)
    restored = Transformer(ModelConfig(**checkpoint["config"]))
    restored.load_state_dict(checkpoint["model"])
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
