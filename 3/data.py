"""
Набор данных и вспомогательные функции загрузки для проекта генерации подписей COCO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from coco_utils import load_coco_data


@dataclass
class CocoSplit:
    """
    Контейнер, который собирает массивы из ``load_coco_data`` для одного
    разбиения (train или val).
    """

    features: Any
    captions: np.ndarray
    image_idxs: np.ndarray
    urls: Optional[Sequence[str]] = None

    def __post_init__(self) -> None:
        if self.captions.shape[0] != self.image_idxs.shape[0]:
            raise ValueError(
                "captions and image_idxs must align in the first dimension "
                f"(got {self.captions.shape[0]} vs {self.image_idxs.shape[0]})"
            )

        if self.urls is not None and len(self.urls) != self.features.shape[0]:
            raise ValueError(
                "urls length must match number of unique images: "
                f"{len(self.urls)} != {self.features.shape[0]}"
            )


class CocoH5Dataset(Dataset):
    """
    Датасет, который выдаёт fc7-признаки COCO и токенизированные подписи.

    Каждый элемент соответствует отдельной подписи; несколько подписей могут
    относиться к одному изображению, поэтому сохраняем ``image_idx``.
    """

    def __init__(self, split: CocoSplit) -> None:
        self._features = split.features
        self._captions = split.captions
        self._image_idxs = split.image_idxs
        self._urls = split.urls

    def __len__(self) -> int:  # type: ignore[override]
        return int(self._captions.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, object]:
        image_idx = int(self._image_idxs[idx])
        feature_np = np.asarray(self._features[image_idx], dtype=np.float32)
        caption_np = np.asarray(self._captions[idx], dtype=np.int64)

        sample = {
            "features": torch.from_numpy(feature_np),
            "caption": torch.from_numpy(caption_np),
            "image_idx": torch.tensor(image_idx, dtype=torch.long),
        }

        if self._urls is not None:
            sample["url"] = self._urls[image_idx]

        return sample


def _collate_batch(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    features = torch.stack([item["features"] for item in batch], dim=0)
    captions = torch.stack([item["caption"] for item in batch], dim=0)
    image_idxs = torch.stack([item["image_idx"] for item in batch], dim=0)

    result: Dict[str, object] = {
        "features": features,
        "caption": captions,
        "image_idx": image_idxs,
    }

    if "url" in batch[0]:
        result["url"] = [item["url"] for item in batch]

    return result


def _extract_with_prefix(data: Dict[str, Any], prefix: str) -> Any:
    if prefix in data:
        return data[prefix]

    for key in data.keys():
        if key.startswith(prefix):
            return data[key]

    raise KeyError(f"Key with prefix '{prefix}' not found in COCO metadata.")


def _build_split(data: Dict[str, Any], split: str) -> CocoSplit:
    urls = data.get(f"{split}_urls")
    if urls is not None:
        urls = list(urls)

    return CocoSplit(
        features=_extract_with_prefix(data, f"{split}_features"),
        captions=_extract_with_prefix(data, f"{split}_captions"),
        image_idxs=_extract_with_prefix(data, f"{split}_image_idxs"),
        urls=urls,
    )


def get_loaders(cfg, *, use_pca: bool = False) -> Tuple[DataLoader, DataLoader]:
    """
    Создать DataLoader'ы для обучающего и валидационного разбиений.

    Аргументы:
        cfg: модуль или объект конфигурации с атрибутами ``DATA_DIR``,
             ``BATCH_SIZE`` и ``NUM_WORKERS``;
        use_pca: выбор между PCA-признаками размерности 512 и исходными
                 fc7-векторами размерности 4096.
    """

    data = load_coco_data(
        base_dir=str(cfg.DATA_DIR),
        pca_features=use_pca,
    )

    train_split = _build_split(data, "train")
    val_split = _build_split(data, "val")

    pin_memory = str(getattr(cfg, "DEVICE", "cpu")).startswith("cuda")

    train_loader = DataLoader(
        CocoH5Dataset(train_split),
        batch_size=getattr(cfg, "BATCH_SIZE", 64),
        shuffle=True,
        num_workers=getattr(cfg, "NUM_WORKERS", 0),
        pin_memory=pin_memory,
        collate_fn=_collate_batch,
    )

    val_loader = DataLoader(
        CocoH5Dataset(val_split),
        batch_size=getattr(cfg, "BATCH_SIZE", 64),
        shuffle=False,
        num_workers=getattr(cfg, "NUM_WORKERS", 0),
        pin_memory=pin_memory,
        collate_fn=_collate_batch,
    )

    return train_loader, val_loader
