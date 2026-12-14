from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers


class HuggingFaceTokenizer:
    def __init__(self, backend: HFTokenizer) -> None:
        self._backend = backend

    @property
    def vocab_size(self) -> int:
        return self._backend.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self._backend.decode(list(ids), skip_special_tokens=False)

    def decode_stream(self, ids: Iterable[int]) -> Iterator[str]:
        decoder = decoders.DecodeStream(skip_special_tokens=False)
        for token_id in ids:
            if text := decoder.step(self._backend, token_id):
                yield text

    def token_to_id(self, token: str) -> int | None:
        return self._backend.token_to_id(token)

    def save(self, path: Path) -> None:
        self._backend.save(str(path))

    @classmethod
    def load(cls, path: Path) -> "HuggingFaceTokenizer":
        return cls(HFTokenizer.from_file(str(path)))

    @classmethod
    def train(
        cls,
        files: Sequence[Path],
        *,
        vocab_size: int,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = (),
    ) -> "HuggingFaceTokenizer":
        backend = HFTokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(special_tokens),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        backend.train(
            files=[str(path) for path in files],
            trainer=trainer,
        )
        return cls(backend)
