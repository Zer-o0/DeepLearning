"""Scaled dot-product attention и multi-head self-attention с нуля."""

from __future__ import annotations

import math

import torch
from torch import nn


def scaled_dot_product_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Возвращает (контекст, веса). Маска broadcastable к (..., Q, K)."""
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0.0)
    return weights @ value, weights


class MultiHeadAttention(nn.Module):
    """Независимые Q/K/V-проекции, головы и выходная проекция."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be divisible by positive num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model, bias=True)
        self.w_k = nn.Linear(d_model, d_model, bias=True)
        self.w_v = nn.Linear(d_model, d_model, bias=True)
        self.w_o = nn.Linear(d_model, d_model, bias=True)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, query_length, _ = query.shape
        query, key, value = [
            projection(tensor).reshape(batch, tensor.size(1), self.num_heads, self.d_k).transpose(1, 2)
            for projection, tensor in ((self.w_q, query), (self.w_k, key), (self.w_v, value))
        ]
        if mask is not None:
            mask = mask.unsqueeze(1)
        context, _ = scaled_dot_product_attention(query, key, value, mask)
        context = context.transpose(1, 2).contiguous().view(batch, query_length, self.d_model)
        return self.w_o(context)
