"""StoryLM's Transformer and its key-value cache for autoregressive decoding."""

import math
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention, silu


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Define the architecture used for training and checkpoint loading.

    Attributes:
        vocab_size: Number of token IDs in the tokenizer vocabulary.
        embedding_dim: Width of the hidden state at each token position.
        num_heads: Number of attention heads. Must divide `embedding_dim`.
        num_layers: Number of Transformer blocks.
        ffn_dim: Width of the intermediate SwiGLU projections.
        max_seq_len: Maximum number of token positions in the context window.
        rope_base: Base used to compute rotary frequencies.
        norm_eps: Epsilon used by RMSNorm.
        is_causal: Whether each token can attend only to itself and earlier tokens.
        init_mean: Mean for embedding and projection weights.
        init_std: Standard deviation before scaling residual projections.
    """

    vocab_size: int
    embedding_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    ffn_dim: int = 704
    max_seq_len: int = 256
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    is_causal: bool = True
    init_mean: float = 0.0
    init_std: float = 0.02

    @property
    def head_dim(self) -> int:
        """Return the number of features in one attention head."""
        return self.embedding_dim // self.num_heads


@dataclass(slots=True)
class KVCache:
    """Store the attention keys and values for a single generation call.

    Attributes:
        length: Number of cached token positions shared by all layers. The
            Transformer advances this after every layer has written.
        layers: One pair of key and value buffers per layer. Each buffer is
            shaped `(batch, heads, capacity, head_dim)`.
    """

    length: int = 0
    layers: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)

    def store(self, layer_index: int, k: torch.Tensor, v: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new keys and values at the current position in one layer.

        Args:
            layer_index: Index of the Transformer block writing to the cache.
            k: Rotated keys of shape `(batch, heads, new_tokens, head_dim)`.
            v: Values with the same shape as `k`.
            capacity: Maximum token positions to allocate when first writing.

        Returns:
            Views of the filled key and value buffers, including this write.
            Both have shape `(batch, heads, length + new_tokens, head_dim)`.
        """
        if layer_index == len(self.layers):
            B, H, _, D_k = k.shape
            shape = (B, H, capacity, D_k)
            self.layers.append((k.new_empty(shape), v.new_empty(shape)))

        keys, values = self.layers[layer_index]
        end = self.length + k.size(-2)
        keys[..., self.length : end, :].copy_(k)
        values[..., self.length : end, :].copy_(v)
        return keys[..., :end, :], values[..., :end, :]


class RotaryEmbedding(nn.Module):
    """Encode token positions by rotating pairs of features within each head.

    Attributes:
        cos: Cosine table of shape `(max_seq_len, head_dim // 2)`.
        sin: Sine table with the same shape as `cos`.
    """

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        D_k = config.head_dim

        if D_k % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")

        frequencies = config.rope_base ** (-torch.arange(0, D_k, 2, dtype=torch.float32) / D_k)

        positions = torch.arange(config.max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, frequencies)

        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Apply the rotations for a contiguous span of token positions.

        Args:
            x: Query or key tensor shaped `(batch, heads, seq_len, head_dim)`.
            start_pos: Rotary position of the first token in `x`.

        Returns:
            Rotated tensor with the same shape as `x`.
        """
        end_pos = start_pos + x.size(-2)

        cos = self.cos[start_pos:end_pos].to(dtype=x.dtype)
        sin = self.sin[start_pos:end_pos].to(dtype=x.dtype)

        even = x[..., 0::2]
        odd = x[..., 1::2]

        return torch.stack(
            (
                even * cos - odd * sin,
                even * sin + odd * cos,
            ),
            dim=-1,
        ).flatten(-2)


class MultiHeadAttention(nn.Module):
    """Project queries, keys, and values, then combine the attention heads.

    Attributes:
        num_heads: Number of parallel attention heads.
        head_dim: Number of features per head.
        is_causal: Whether attention is restricted to current and earlier tokens.
        rope: Rotary embeddings applied to queries and keys.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        if config.num_heads <= 0 or config.embedding_dim % config.num_heads != 0:
            raise ValueError("Invalid attention dimensions")

        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.is_causal = config.is_causal
        self.rope = RotaryEmbedding(config)

        self.q_proj = nn.Linear(
            config.embedding_dim,
            self.num_heads * self.head_dim,
            bias=False,
        )

        self.k_proj = nn.Linear(
            config.embedding_dim,
            self.num_heads * self.head_dim,
            bias=False,
        )

        self.v_proj = nn.Linear(
            config.embedding_dim,
            self.num_heads * self.head_dim,
            bias=False,
        )

        self.out_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.embedding_dim,
            bias=False,
        )

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer_index: int = 0) -> torch.Tensor:
        """Run self-attention over a sequence or a cached decoding step.

        Args:
            x: Hidden states shaped `(batch, seq_len, embedding_dim)`.
            cache: Optional cache to fill with a prompt or extend by one token.
            layer_index: Index of this block's buffers in the cache.

        Returns:
            Projected attention output with the same shape as `x`.
        """
        B, N, _ = x.shape
        H = self.num_heads
        D_k = self.head_dim

        # Move the heads axis ahead of the token axis for attention.
        q = self.q_proj(x).reshape(B, N, H, D_k).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, H, D_k).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, H, D_k).transpose(1, 2)

        start_pos = cache.length if cache is not None else 0
        q = self.rope(q, start_pos)
        k = self.rope(k, start_pos)
        if cache is not None:
            k, v = cache.store(layer_index, k, v, self.rope.cos.size(0))

        # A single query after prefill can see every key in the cache.
        y = scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=self.is_causal and start_pos == 0,
        )

        # Merge the heads back into one feature vector per token.
        y = y.transpose(1, 2).reshape(B, N, H * D_k)
        return self.out_proj(y)


class FeedForward(nn.Module):
    """Apply a SwiGLU feed-forward network independently at each token position."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        D = config.embedding_dim
        D_ff = config.ffn_dim

        self.gate_proj = nn.Linear(D, D_ff, bias=False)
        self.up_proj = nn.Linear(D, D_ff, bias=False)
        self.down_proj = nn.Linear(D_ff, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Gate the expanded features and project back to the model width.

        Args:
            x: Hidden states shaped `(batch, seq_len, embedding_dim)`.

        Returns:
            Updated features with the same shape as `x`.
        """
        gate = silu(self.gate_proj(x))
        up = self.up_proj(x)

        return self.down_proj(gate * up)


class TransformerBlock(nn.Module):
    """Combine attention and feed-forward layers with pre-normalization and residuals.

    Attributes:
        attention_norm: RMSNorm applied before self-attention.
        attention: Multi-head self-attention with rotary embeddings.
        ffn_norm: RMSNorm applied before the feed-forward layer.
        ffn: SwiGLU feed-forward layer.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.attention_norm = nn.RMSNorm(config.embedding_dim, eps=config.norm_eps)

        self.attention = MultiHeadAttention(config)

        self.ffn_norm = nn.RMSNorm(config.embedding_dim, eps=config.norm_eps)

        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer_index: int = 0) -> torch.Tensor:
        """Run the two residual updates in sequence.

        Args:
            x: Hidden states shaped `(batch, seq_len, embedding_dim)`.
            cache: Optional key-value cache for attention during inference.
            layer_index: Index of this block's buffers in the cache.

        Returns:
            Updated hidden states with the same shape as `x`.
        """
        x = x + self.attention(self.attention_norm(x), cache, layer_index)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Transformer(nn.Module):
    """Map token IDs to vocabulary logits through a stack of Transformer blocks.

    Attributes:
        config: Architecture settings saved with the checkpoint.
        token_embedding: Lookup table for input token IDs.
        blocks: Transformer blocks in execution order.
        norm: Final RMSNorm before the vocabulary projection.
        output_proj: Vocabulary projection that shares weights with `token_embedding`.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)

        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))

        self.norm = nn.RMSNorm(config.embedding_dim, eps=config.norm_eps)

        self.output_proj = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)

        self.output_proj.weight = self.token_embedding.weight
        self._init_weights()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute logits for every position in a token sequence.

        Args:
            tokens: Token IDs shaped `(batch, seq_len)`.

        Returns:
            Next-token logits shaped `(batch, seq_len, vocab_size)`.

        Raises:
            ValueError: If the sequence is empty or exceeds the context window.
        """
        if not 1 <= tokens.size(1) <= self.config.max_seq_len:
            raise ValueError("Tokens must fit in the context window")

        x = self.token_embedding(tokens)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return self.output_proj(x)

    @torch.inference_mode()
    def forward_cached(self, tokens: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Return logits for the last position and update the inference cache.

        Args:
            tokens: Token IDs shaped `(batch, seq_len)`. Pass the prompt when
                the cache is empty and one new token per sequence afterward.
            cache: Attention state for this generation call.

        Returns:
            Next-token logits shaped `(batch, vocab_size)`.

        Raises:
            ValueError: If attention is noncausal, the input is empty, the
                tokens exceed the context window, or an append has multiple tokens.
        """
        if not self.config.is_causal:
            raise ValueError("KV caching requires causal attention")
        count = tokens.size(1)
        if count == 0 or cache.length + count > self.config.max_seq_len:
            raise ValueError("Tokens must fit in the context window")
        if cache.length and count != 1:
            raise ValueError("Pass one token at a time after filling the cache")

        x = self.token_embedding(tokens)
        for layer_index, block in enumerate(self.blocks):
            x = block(x, cache, layer_index)
        logits = self.output_proj(self.norm(x[:, -1]))
        cache.length += count
        return logits

    def _init_weights(self) -> None:
        """Initialize projections and scale the outputs of the two residual branches."""
        mean = self.config.init_mean
        std = self.config.init_std
        nn.init.normal_(self.token_embedding.weight, mean=mean, std=std)

        residual_std = std / math.sqrt(2 * self.config.num_layers)

        for block in self.blocks:
            block = cast(TransformerBlock, block)
            residual_projections = (block.attention.out_proj, block.ffn.down_proj)
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    projection_std = residual_std if module in residual_projections else std
                    nn.init.normal_(module.weight, mean=mean, std=projection_std)
