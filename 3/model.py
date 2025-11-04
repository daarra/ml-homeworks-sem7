"""
Декодер подписей, который может учитывать визуальные признаки, инициализируя
скрытое состояние или добавляя признаки на каждом шаге.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import torch
from torch import Tensor, nn


DecoderMode = Literal["init-h", "merge"]


@dataclass
class DecoderConfig:
    vocab_size: int
    embed_dim: int
    hidden_size: int
    feature_dim: int
    num_layers: int = 1
    dropout: float = 0.0
    mode: DecoderMode = "init-h"


class CaptionDecoder(nn.Module):
    """
    LSTM-декодер, учитывающий изображение одним из двух способов:

    * ``init-h`` — преобразовать признаки в начальные скрытые (и ячейковые) состояния;
    * ``merge`` — прибавлять преобразованный вектор признаков к выходу LSTM перед проекцией.
    """

    def __init__(self, cfg: DecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        embed_dim = cfg.embed_dim
        hidden_size = cfg.hidden_size

        self.embedding = nn.Embedding(cfg.vocab_size, embed_dim)
        lstm_input_dim = embed_dim

        self.rnn = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.out_proj = nn.Linear(hidden_size, cfg.vocab_size)

        if cfg.mode == "init-h":
            self.h_init = nn.Linear(cfg.feature_dim, hidden_size * cfg.num_layers)
            self.c_init = nn.Linear(cfg.feature_dim, hidden_size * cfg.num_layers)
        elif cfg.mode == "merge":
            self.h_init = None
            self.c_init = None
        else:
            raise ValueError(f"Unsupported decoder mode: {cfg.mode}")

        self.feature_merge: nn.Linear | None = None
        if cfg.mode == "merge":
            self.feature_merge = nn.Linear(cfg.feature_dim, hidden_size)

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self, features: Tensor, captions_in: Tensor
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        Аргументы:
            features: тензор визуальных признаков формы (batch, feature_dim).
            captions_in: входные токены (batch, seq_len) без последнего символа.

        Возвращает:
            logits: (batch, seq_len, vocab_size);
            hidden: кортеж с последними скрытыми и ячейковыми состояниями.
        """
        embeddings = self.dropout(self.embedding(captions_in))
        hidden = self._init_hidden(features, device=features.device)

        outputs, hidden = self.rnn(embeddings, hidden)

        if self.cfg.mode == "merge":
            assert self.feature_merge is not None
            visual = torch.tanh(self.feature_merge(features)).unsqueeze(1)
            visual = visual.expand(-1, outputs.size(1), -1)
            outputs = outputs + visual
        logits = self.out_proj(self.dropout(outputs))
        return logits, hidden

    @torch.no_grad()
    def sample(
        self,
        features: Tensor,
        start_idx: int,
        end_idx: int,
        max_len: int,
    ) -> Tensor:
        """
        Жадная декодировка для генерации подписи.

        Аргументы:
            features: визуальные признаки (batch, feature_dim);
            start_idx: индекс токена <START>;
            end_idx: индекс токена <END>;
            max_len: максимальная длина подписи без учёта <START>.

        Возвращает:
            Тензор формы (batch, max_len) с индексами предсказанных токенов.
        """
        self.eval()

        device = features.device
        batch_size = features.size(0)

        generated = torch.full(
            (batch_size, max_len), end_idx, dtype=torch.long, device=device
        )
        hidden = self._init_hidden(features, device=device)

        inputs = torch.full(
            (batch_size,), start_idx, dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        visual = None
        if self.cfg.mode == "merge":
            assert self.feature_merge is not None
            visual = torch.tanh(self.feature_merge(features))

        for t in range(max_len):
            embeddings = self.dropout(self.embedding(inputs).unsqueeze(1))
            outputs, hidden = self.rnn(embeddings, hidden)
            step_output = outputs.squeeze(1)
            if visual is not None:
                step_output = step_output + visual
            logits = self.out_proj(self.dropout(step_output))
            next_tokens = torch.argmax(logits, dim=-1)

            generated[:, t] = next_tokens
            finished |= next_tokens.eq(end_idx)
            inputs = next_tokens

            if finished.all():
                break

        return generated

    def _init_hidden(
        self, features: Tensor, device: torch.device
    ) -> Tuple[Tensor, Tensor]:
        batch_size = features.size(0)
        if self.cfg.mode == "init-h":
            h0 = self.h_init(features).view(
                batch_size, self.cfg.num_layers, self.cfg.hidden_size
            )
            c0 = self.c_init(features).view(
                batch_size, self.cfg.num_layers, self.cfg.hidden_size
            )
            h0 = torch.tanh(h0).transpose(0, 1).contiguous()
            c0 = torch.tanh(c0).transpose(0, 1).contiguous()
        else:
            h0 = torch.zeros(
                self.cfg.num_layers, batch_size, self.cfg.hidden_size, device=device, dtype=features.dtype
            )
            c0 = torch.zeros(
                self.cfg.num_layers, batch_size, self.cfg.hidden_size, device=device, dtype=features.dtype
            )

        return h0, c0
