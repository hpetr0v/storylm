import pytest
import torch

from storylm.model import KVCache, ModelConfig, Transformer


def test_token_embedding() -> None:
    config = ModelConfig(vocab_size=4096)
    model = Transformer(config)
    tokens = torch.randint(0, config.vocab_size, (4, 128))
    embeddings = model.token_embedding(tokens)
    assert embeddings.shape == (4, 128, 256)


@pytest.mark.parametrize("length", [0, 9])
def test_forward_rejects_invalid_sequence_length(length: int) -> None:
    config = ModelConfig(vocab_size=64, embedding_dim=32, num_layers=1, ffn_dim=64, max_seq_len=8)
    model = Transformer(config)
    with pytest.raises(ValueError, match="context window"):
        model(torch.zeros((1, length), dtype=torch.long))


@torch.inference_mode()
def test_cached_logits_match_full_forward() -> None:
    config = ModelConfig(vocab_size=64, embedding_dim=32, num_heads=4, num_layers=2, ffn_dim=64, max_seq_len=8)
    model = Transformer(config).eval()
    tokens = torch.arange(20).reshape(2, 10)
    cache = KVCache()
    full_logits = model(tokens[:, :8])
    assert full_logits.shape == (2, 8, 64)

    logits = model.forward_cached(tokens[:, :3], cache)
    torch.testing.assert_close(logits, full_logits[:, 2])
    for position in range(3, config.max_seq_len):
        logits = model.forward_cached(tokens[:, position : position + 1], cache)
        torch.testing.assert_close(logits, full_logits[:, position])
    assert cache.length == config.max_seq_len

    # Reuse the buffers for a shifted window, with rotary positions starting at zero.
    original_buffers = tuple(keys.data_ptr() for keys, _ in cache.layers)
    cache.length = 0
    logits = model.forward_cached(tokens[:, 1:9], cache)
    torch.testing.assert_close(logits, model(tokens[:, 1:9])[:, -1])
    assert original_buffers == tuple(keys.data_ptr() for keys, _ in cache.layers)
