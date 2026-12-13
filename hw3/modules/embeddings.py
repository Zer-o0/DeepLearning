"""Паддинг и эмбеддинги токенов для собственного Transformer.

Маска во всех модулях: True — настоящий токен, False — паддинг.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn


def collate_fn(
    sequences: Sequence[Sequence[int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Правый паддинг до максимальной длины; маска строится по длинам."""
    if not sequences:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    max_length = int(lengths.max())
    input_ids = torch.full((len(sequences), max_length), pad_id, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, :len(sequence)] = torch.as_tensor(sequence, dtype=torch.long)
    mask = torch.arange(max_length).unsqueeze(0) < lengths.unsqueeze(1)
    return input_ids, mask


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Задание 1.3a: векторизованные синусы/косинусы, включая нечётный d_model."""
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(positions * frequencies)
    pe[:, 1::2] = torch.cos(positions * frequencies[:d_model // 2])
    return pe


class LearnablePositionalEmbedding(nn.Module):
    """Задание 1.3b: обучаемая матрица позиций."""

    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")
        self.max_len = max_len
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.max_len:
            raise ValueError(f"Sequence length {x.size(1)} exceeds max_len={self.max_len}")
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.embedding(positions).unsqueeze(0)


class TokenEmbeddingPipeline(nn.Module):
    """Задание 1.5: embedding * sqrt(d_model) → PE → LayerNorm → dropout."""

    _VALID_PE_TYPES = ("sinusoidal", "learnable")

    def __init__(
        self, vocab_size: int, d_model: int, max_len: int,
        pos_encoding: str = "sinusoidal", dropout: float = 0.1,
        layer_norm: bool = True, pad_idx: int = 0,
    ) -> None:
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"Unknown pos_encoding: {pos_encoding!r}")
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")
        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False)
        else:
            self.positional_embedding = LearnablePositionalEmbedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.size(1) > self.max_len:
            raise ValueError(f"Sequence length {input_ids.size(1)} exceeds max_len={self.max_len}")
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        if self.pos_encoding == "sinusoidal":
            x = x + self.pe[:input_ids.size(1)].to(dtype=x.dtype)
        else:
            x = self.positional_embedding(x)
        return self.dropout(self.norm(x))
