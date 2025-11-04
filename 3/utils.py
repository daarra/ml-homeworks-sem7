"""
Вспомогательные функции, используемые в скриптах обучения и оценки.
"""

import os
import random
from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Фиксирует состояние основных генераторов случайных чисел для воспроизводимости экспериментов.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def make_pad_mask(captions: Tensor, pad_idx: int, *, invert: bool = False) -> Tensor:
    """
    Возвращает булеву маску для паддинговых позиций.

    Аргументы:
        captions: тензор формы (batch, seq_len) с индексами токенов;
        pad_idx: индекс токена PAD в словаре;
        invert: если True, то маска соответствует непаддинговым токенам.
    """
    if captions.dim() != 2:
        raise ValueError(
            f"Expected captions with shape (batch, seq_len), got {tuple(captions.shape)}"
        )

    mask = captions.eq(pad_idx)
    return ~mask if invert else mask


def split_captions(captions: Tensor) -> Tuple[Tensor, Tensor]:
    """
    Делит последовательности токенов на вход декодера и целевые значения.

    Предполагается, что ``captions`` содержат <START> в позиции 0 и <END> перед
    хвостом паддингов. Возвращает тензоры, усечённые на один элемент:
      * вход начинается с <START>;
      * цель заканчивается на <END>.
    """
    if captions.dim() != 2:
        raise ValueError(
            f"Expected captions with shape (batch, seq_len), got {tuple(captions.shape)}"
        )

    return captions[:, :-1], captions[:, 1:]


def build_token_mask(captions_out: Tensor, pad_idx: int) -> Tensor:
    """
    Создаёт булеву маску, которая отмечает токены, участвующие в функции потерь (не равные <PAD>).
    """
    return make_pad_mask(captions_out, pad_idx, invert=True)
