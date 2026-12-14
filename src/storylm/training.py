"""Training loop, evaluation, and learning rate schedule for StoryLM."""

from dataclasses import dataclass
from datetime import UTC, datetime
from math import cos, pi
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from storylm.artifacts import append_csv_row, save_checkpoint
from storylm.data.dataloader import DataLoader
from storylm.data.dataset import TokenDataset
from storylm.model import Transformer


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Settings for a training run. Patience is measured in evaluation checks."""

    seed: int
    max_steps: int
    batch_size: int
    max_learning_rate: float
    min_learning_rate: float
    weight_decay: float
    max_grad_norm: float
    print_interval: int
    eval_interval: int
    eval_batches: int
    log_interval: int
    checkpoint_interval: int
    min_early_stop_steps: int
    max_gap: float
    gap_patience: int
    min_improvement: float
    plateau_patience: int

    def __post_init__(self) -> None:
        for name in (
            "max_steps",
            "batch_size",
            "print_interval",
            "eval_interval",
            "eval_batches",
            "log_interval",
            "checkpoint_interval",
            "gap_patience",
            "plateau_patience",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.min_learning_rate <= self.max_learning_rate:
            raise ValueError("Expected 0 <= min_learning_rate <= max_learning_rate")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


def cosine_learning_rate(tokens_processed: int, total_training_tokens: int, config: TrainingConfig) -> float:
    """Compute the learning rate for the next update.

    Args:
        tokens_processed: Number of training tokens processed so far.
        total_training_tokens: Planned token budget for the full run.
        config: Training settings for this run.

    Returns:
        A rate that starts at `config.max_learning_rate` and reaches
        `config.min_learning_rate` at the planned token budget.
    """
    progress = tokens_processed / total_training_tokens
    return config.min_learning_rate + (config.max_learning_rate - config.min_learning_rate) * (1 + cos(pi * progress)) / 2


def early_stop_reason(step: int, losses: list[tuple[float, float]], config: TrainingConfig) -> str | None:
    """Check for a sustained train–validation gap or a validation-loss plateau.

    Args:
        step: Number of completed optimizer updates.
        losses: Pairs of training and validation losses in evaluation order.
        config: Training settings for this run.

    Returns:
        A message describing the stopping condition, or `None` to continue.
    """
    if step < config.min_early_stop_steps:
        return None

    max_gap = config.max_gap
    gap_patience = config.gap_patience
    min_improvement = config.min_improvement
    if len(losses) > gap_patience:
        previous_best = min(validation for _, validation in losses[:-gap_patience])
        recent_losses = losses[-gap_patience:]
        if all(validation - train > max_gap and validation > previous_best + min_improvement for train, validation in recent_losses):
            return f"validation loss stayed above its best and more than {max_gap} above training loss for {gap_patience} checks"

    patience = config.plateau_patience
    if len(losses) > patience:
        previous_best = min(validation for _, validation in losses[:-patience])
        recent_best = min(validation for _, validation in losses[-patience:])
        if recent_best > previous_best - min_improvement:
            return f"validation loss improved by less than {min_improvement} for {patience} checks"
    return None


def batch_loss(model: Transformer, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute mean next-token cross-entropy over one batch.

    Args:
        model: Transformer that predicts vocabulary logits for each token.
        x: Input token IDs shaped `(batch, context_length)`.
        y: Target token IDs with the same shape, shifted by one token.

    Returns:
        A scalar loss tensor.
    """
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


def mean_loss(model: Transformer, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Average the losses of a nonempty list of batches."""
    return sum(batch_loss(model, x, y).item() for x, y in batches) / len(batches)


@torch.inference_mode()
def evaluate_losses(
    model: Transformer,
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    validation_batches: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    """Return mean training and validation losses, then restore the model's mode."""
    was_training = model.training
    model.eval()
    try:
        return mean_loss(model, train_batches), mean_loss(model, validation_batches)
    finally:
        model.train(was_training)


def train(
    model: Transformer,
    train_dataset: TokenDataset,
    validation_dataset: TokenDataset,
    config: TrainingConfig,
    checkpoint_dir: Path,
) -> None:
    """Train on the model's device and save checkpoints and metrics to checkpoint_dir."""
    device = model.token_embedding.weight.device
    train_loader = DataLoader(train_dataset, config.batch_size, model.config.max_seq_len, device, seed=config.seed)
    train_eval_loader = DataLoader(train_dataset, config.batch_size, model.config.max_seq_len, device, seed=config.seed + 1)
    validation_loader = DataLoader(validation_dataset, config.batch_size, model.config.max_seq_len, device, seed=config.seed + 2)

    # Keep evaluation samples fixed so losses are comparable across checks.
    train_eval_batches = [train_eval_loader.next_batch() for _ in range(config.eval_batches)]
    validation_batches = [validation_loader.next_batch() for _ in range(config.eval_batches)]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.max_learning_rate,
        weight_decay=config.weight_decay,
    )
    tokens_per_step = config.batch_size * model.config.max_seq_len
    total_training_tokens = config.max_steps * tokens_per_step

    model.train()
    eval_losses: list[tuple[float, float]] = []

    checkpoint_path = checkpoint_dir / "model.pt"
    log_path = checkpoint_dir / "training_log.csv"
    run_started_at = datetime.now(UTC).isoformat()
    start_time = monotonic()

    step = 0
    for step in range(1, config.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, *train_loader.next_batch())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()

        # AdamW uses this rate on the next update. The CSV records it after this step.
        tokens_processed = step * tokens_per_step
        learning_rate = cosine_learning_rate(tokens_processed, total_training_tokens, config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        if step % config.checkpoint_interval == 0:
            save_checkpoint(checkpoint_path, model, optimizer, step)

        if step % config.print_interval == 0:
            print(f"Step {step}: loss = {loss.item():.4f}")

        eval_step = step % config.eval_interval == 0
        log_step = step % config.log_interval == 0
        if not (eval_step or log_step):
            continue

        train_loss, validation_loss = evaluate_losses(model, train_eval_batches, validation_batches)
        print(f"Step {step}: train loss = {train_loss:.4f}, validation loss = {validation_loss:.4f}")
        if log_step:
            elapsed = monotonic() - start_time
            append_csv_row(
                log_path,
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "run_started_utc": run_started_at,
                    "step": step,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "tokens_processed": tokens_processed,
                    "elapsed_seconds": round(elapsed, 2),
                    "tokens_per_second": round(tokens_processed / elapsed, 2),
                },
            )
        if eval_step:
            eval_losses.append((train_loss, validation_loss))
            if reason := early_stop_reason(step, eval_losses, config):
                print(f"Stopping at step {step}: {reason}")
                break

    # Keep the final update when training ends between periodic saves.
    if step % config.checkpoint_interval != 0:
        save_checkpoint(checkpoint_path, model, optimizer, step)
