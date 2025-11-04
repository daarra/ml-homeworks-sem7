from typing import Tuple

from torchvision import transforms

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)  # Статистика ImageNet (mean).
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)  # Статистика ImageNet (std).


def _compute_resize_size(img_size: int) -> int:
    # Приводим меньшую сторону к 256 перед кропом 224×224.
    return int(img_size * 256 / 224)


def build_train_transforms(img_size: int) -> transforms.Compose:
    """Аугментации для обучения."""
    resize_size = _compute_resize_size(img_size)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_val_transforms(img_size: int) -> transforms.Compose:
    """Стандартная предобработка для валидации/инференса."""
    resize_size = _compute_resize_size(img_size)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
