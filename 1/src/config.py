from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    """Датакласс с основными гиперпараметрами и проверками корректности."""

    dataset_dir: Path = field(default_factory=lambda: Path("data/raw"))  # Папка с исходными изображениями.
    model_name: str = "vit_tiny_patch16_224"  # Лучшая модель по итогам экспериментов.
    epochs: int = 15  # Количество эпох обучения.
    batch_size: int = 16  # Размер батча.
    lr: float = 3e-4  # Базовая скорость обучения.
    weight_decay: float = 1e-4  # L2-регуляризация для AdamW.
    scheduler: str = "cosine"  # Планировщик шага (cosine annealing или step).
    scheduler_step_size: int = 5  # Параметры StepLR (игнорируются при cosine).
    scheduler_gamma: float = 0.5
    val_split: float = 0.2  # Доля валидации.
    freeze_backbone_epochs: int = 3  # Эпохи с замороженным бэкбоном перед fine-tuning.
    img_size: int = 224  # Размер входного изображения (используется в трансформациях/ONNX).
    seed: int = 42  # Глобальный сид для воспроизводимости.
    device: str = "cpu"  # Устройство по умолчанию (cpu/mps/cuda).

    def __post_init__(self) -> None:
        self.dataset_dir = Path(self.dataset_dir)
        if not (0.0 < self.val_split < 1.0):
            raise ValueError("val_split должен быть в интервале (0, 1).")
        if self.epochs <= 0:
            raise ValueError("epochs должно быть положительным числом.")
        if self.batch_size <= 0:
            raise ValueError("batch_size должен быть положительным.")
        if self.lr <= 0:
            raise ValueError("lr должен быть > 0.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay не может быть отрицательным.")
        if self.freeze_backbone_epochs < 0:
            raise ValueError("freeze_backbone_epochs не может быть отрицательным.")
        if self.scheduler not in {"cosine", "step"}:
            raise ValueError("scheduler допустим только 'cosine' или 'step'.")
        if self.scheduler_step_size <= 0:
            raise ValueError("scheduler_step_size должен быть > 0 (для StepLR).")
        if not (0.0 < self.scheduler_gamma <= 1.0):
            raise ValueError("scheduler_gamma должен лежать в (0, 1].")
        if self.img_size <= 0:
            raise ValueError("img_size должен быть положительным.")
