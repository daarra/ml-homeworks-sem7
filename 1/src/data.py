from __future__ import annotations

import random
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from .config import TrainConfig
from . import transforms as T

# --- Вспомогательные функции ---


def _stratified_split(
    targets: Sequence[int],
    val_split: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Стратифицированно делим индексы на train/val."""
    class_to_indices: dict[int, List[int]] = {}
    for idx, label in enumerate(targets):
        class_to_indices.setdefault(label, []).append(idx)

    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []

    for indices in class_to_indices.values():
        if len(indices) == 1:
            train_indices.extend(indices)
            continue

        shuffled = np.array(indices)
        rng.shuffle(shuffled)

        val_count = max(1, int(round(len(shuffled) * val_split)))
        val_count = min(val_count, len(shuffled) - 1)
        split_point = val_count

        val_indices.extend(shuffled[:split_point].tolist())
        train_indices.extend(shuffled[split_point:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def _seed_worker(worker_id: int, base_seed: int) -> None:
    """Задаём сид для каждого воркера DataLoader (детерминированность)."""
    worker_seed = base_seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


class _TransformedSubset(Dataset):
    def __init__(self, dataset: ImageFolder, indices: Sequence[int], transform: Callable):
        """Обёртка над ImageFolder с нужными трансформациями для выбранных индексов."""
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        real_idx = self.indices[idx]
        path, target = self.dataset.samples[real_idx]
        sample = self.dataset.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.dataset.target_transform is not None:
            target = self.dataset.target_transform(target)
        return sample, target


def create_dataloaders(
    config: TrainConfig,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Создаём train/val DataLoader с теми же аугментациями, что в обучении."""
    base_dataset = ImageFolder(config.dataset_dir)
    if len(base_dataset) == 0:
        raise ValueError(f"No images found under '{config.dataset_dir}'.")

    train_indices, val_indices = _stratified_split(base_dataset.targets, config.val_split, config.seed)
    if not train_indices or not val_indices:
        raise ValueError("Train/val split failed; check class counts and val_split.")

    train_dataset = _TransformedSubset(
        base_dataset,
        train_indices,
        T.build_train_transforms(config.img_size),
    )
    val_dataset = _TransformedSubset(
        base_dataset,
        val_indices,
        T.build_val_transforms(config.img_size),
    )

    generator = torch.Generator()
    generator.manual_seed(config.seed)

    def _init_fn(worker_id: int) -> None:
        _seed_worker(worker_id, config.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_init_fn,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_init_fn,
    )

    return train_loader, val_loader, base_dataset.classes
