# StoryLM

StoryLM is a small decoder-only Transformer built in PyTorch and trained from scratch on TinyStories. Give it the beginning of a story and it generates what comes next.

## Compatibility

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The current PyTorch setup targets Windows and Linux and has been tested on Windows. macOS requires a different PyTorch build.

Training and generation use CUDA when available and fall back to the CPU.

## Train from scratch

Run these commands from the repository root.

```sh
uv sync
uv run scripts/download_data.py --dataset tinystories
uv run scripts/train_tokenizer.py
uv run scripts/prepare_data.py
uv run scripts/train.py
```

Edit the `[model]` section of [configs/train.toml](configs/train.toml) to set the number of Transformer layers and attention heads, embedding and feed-forward dimensions, and context length.

The same file contains training settings and file paths. By default, training saves the latest checkpoint and a CSV log in `data/checkpoints/`.

## Generate text

```sh
uv run scripts/chat.py
```

Try `Once upon a time, a fox found a key`. Type `/quit` to exit. Adjust the generation settings in [configs/chat.toml](configs/chat.toml).

## Run tests

```sh
uv run pytest
```
