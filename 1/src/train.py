"""Скрипт обучения и экспорта.

Последовательность работы:
1. Читаем `TrainConfig` (датакласс с лучшими гиперпараметрами) либо аргументы CLI.
2. Создаём детерминированные `DataLoader` на основе `ImageFolder`.
3. Загружаем модель timm, замораживаем бэкбон на заданное число эпох, затем размораживаем.
4. Запускаем цикл обучения (progress-bar `tqdm`), считаем loss/accuracy, копим историю.
5. После каждой эпохи обновляем метрики, матрицу ошибок, сохраняем `best.pt`.
6. Лучший запуск копируется в `experiments/artifacts/best.pt`, экспортируется в ONNX и проверяется `onnxruntime`.
"""

import argparse
import json
import os
import random
import shutil
import time
from dataclasses import asdict, replace
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path("experiments/artifacts/.matplotlib")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.style.use("seaborn-v0_8")
import numpy as np
import timm
import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm.auto import tqdm

from .config import TrainConfig
from .data import create_dataloaders


def set_global_seed(seed: int) -> None:
    # Фиксируем генераторы случайных чисел во всех библиотеках, чтобы эксперименты были повторяемыми.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except (AttributeError, RuntimeError):
        pass


def parse_args() -> argparse.Namespace:
    # CLI-обвязка: все параметры обучения можно переопределить при запуске скрипта.
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Fine-tuning entry point.")
    parser.add_argument("--dataset-dir", type=str, default=str(defaults.dataset_dir), help="Path to ImageFolder root.")
    parser.add_argument("--model-name", type=str, default=defaults.model_name, help="timm model name.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Batch size.")
    parser.add_argument("--lr", type=float, default=defaults.lr, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay, help="Weight decay for AdamW.")
    parser.add_argument("--scheduler", choices=["cosine", "step"], default=defaults.scheduler, help="LR scheduler type.")
    parser.add_argument(
        "--scheduler-step-size",
        type=int,
        default=defaults.scheduler_step_size,
        help="StepLR: step size in epochs.",
    )
    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=defaults.scheduler_gamma,
        help="StepLR: multiplicative factor of learning rate decay.",
    )
    parser.add_argument("--val-split", type=float, default=defaults.val_split, help="Validation split ratio.")
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=defaults.freeze_backbone_epochs,
        help="Epochs to keep backbone frozen before full fine-tuning.",
    )
    parser.add_argument("--img-size", type=int, default=defaults.img_size, help="Input image spatial size.")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Global random seed.")
    parser.add_argument(
        "--device", type=str, default=defaults.device, help="Device string understood by torch.device (e.g. cuda, cpu)."
    )
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--pin-memory", action="store_true", help="Enable pin_memory in dataloaders.")

    parser.add_argument("--model-grid", type=str, nargs="+", help="Grid search values for model name.")
    parser.add_argument("--lr-grid", type=float, nargs="+", help="Grid search values for learning rate.")
    parser.add_argument("--batch-size-grid", type=int, nargs="+", help="Grid search values for batch size.")
    parser.add_argument("--weight-decay-grid", type=float, nargs="+", help="Grid search values for weight decay.")
    parser.add_argument(
        "--scheduler-grid",
        choices=["cosine", "step"],
        nargs="+",
        help="Grid search values for scheduler type.",
    )
    parser.add_argument("--run-name", type=str, help="Optional custom run name prefix.")
    return parser.parse_args()


def _resolve_device(device_str: str) -> torch.device:
    # Проверяем, что запрошенное устройство доступно (cuda/mps/CPU); если нет — откатываемся на CPU.
    try:
        device = torch.device(device_str)
    except (RuntimeError, TypeError):
        print(f"[WARN] Invalid device '{device_str}', falling back to CPU.")
        return torch.device("cpu")

    if device.type.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable, falling back to CPU.")
        return torch.device("cpu")
    return device


def _set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    # Управляем fine-tuning'ом: замораживаем или размораживаем все слои кроме классификатора.
    for param in model.parameters():
        param.requires_grad = trainable

    classifier = model.get_classifier()
    if classifier is None:
        return
    for param in classifier.parameters():
        param.requires_grad = True


def _build_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig):
    # Планировщик шага: поддерживаем CosineAnnealingLR и StepLR, выбирая по конфигу.
    if config.scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.lr * 0.1)
    return StepLR(optimizer, step_size=config.scheduler_step_size, gamma=config.scheduler_gamma)


def _train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epoch_idx: int,
    total_epochs: int,
) -> Tuple[float, float]:
    # Обучаем модель на одной эпохе, показывая прогресс и текущие метрики.
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"[Train] Epoch {epoch_idx + 1}/{total_epochs}",
        leave=False,
        ncols=100,
    )

    for inputs, targets in progress:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        avg_loss = running_loss / max(1, total)
        accuracy = correct / max(1, total)
        progress.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{accuracy:.3f}"})

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def _evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    num_classes: int,
    *,
    epoch_idx: int,
    total_epochs: int,
) -> Tuple[float, float, np.ndarray]:
    # Валидация: без градиентов, но с подсчётом точности и матрицы ошибок для анализа.
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    progress = tqdm(
        loader,
        desc=f"[Eval]  Epoch {epoch_idx + 1}/{total_epochs}",
        leave=False,
        ncols=100,
    )

    with torch.no_grad():
        for inputs, targets in progress:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            for t, p in zip(targets.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            avg_loss = running_loss / max(1, total)
            accuracy = correct / max(1, total)
            progress.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{accuracy:.3f}"})

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy, confusion.numpy()


def _plot_learning_curves(history: List[Dict], output_path: Path) -> None:
    # Рисуем графики loss/accuracy по эпохам и сохраняем их как PNG.
    epochs = [epoch_stats["epoch"] for epoch_stats in history]
    train_loss = [epoch_stats["train_loss"] for epoch_stats in history]
    val_loss = [epoch_stats["val_loss"] for epoch_stats in history]
    train_acc = [epoch_stats["train_acc"] for epoch_stats in history]
    val_acc = [epoch_stats["val_acc"] for epoch_stats in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_acc, label="train")
    axes[1].plot(epochs, val_acc, label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _save_confusion_matrix(confusion: np.ndarray, class_names: Sequence[str], output_dir: Path) -> None:
    # Сохраняем матрицу ошибок в CSV и PNG, чтобы видеть, какие классы путаются.
    matrix_path = output_dir / "confusion_matrix.csv"
    np.savetxt(matrix_path, confusion.astype(int), fmt="%d", delimiter=",")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Validation Confusion Matrix")
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)


def _write_history(history: List[Dict], output_path: Path) -> None:
    # Историю эпох записываем в CSV для последующего анализа в ноутбуках.
    with output_path.open("w", encoding="utf-8") as fp:
        fp.write("epoch,train_loss,val_loss,train_acc,val_acc,lr\n")
        for entry in history:
            fp.write(
                f"{entry['epoch']},{entry['train_loss']:.6f},{entry['val_loss']:.6f},"
                f"{entry['train_acc']:.6f},{entry['val_acc']:.6f},{entry['lr']:.8f}\n"
            )


def _format_run_name(prefix: str, config: TrainConfig, idx: int) -> str:
    safe_prefix = prefix or datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        f"{safe_prefix}_m{config.model_name}_lr{config.lr:g}_bs{config.batch_size}"
        f"_wd{config.weight_decay:g}_sch{config.scheduler}_run{idx}"
    )


def _create_model(model_name: str, num_classes: int, device: torch.device) -> nn.Module:
    # Загружаем модель timm с предобученными весами (если недоступны — стартуем с нуля).
    try:
        model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    except Exception as err:  # pragma: no cover - best effort for offline environments
        print(f"[WARN] Failed to load pretrained weights for '{model_name}': {err}. Using random init.")
        model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    return model.to(device)


def _save_labels(labels: Sequence[str], path: Path) -> None:
    # labels.txt нужен для Gradio/Streamlit и хранения классов рядом с ONNX.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        fp.write("\n".join(labels) + "\n")


def _export_to_onnx(
    checkpoint_path: Path,
    config: TrainConfig,
    class_names: Sequence[str],
    output_path: Path,
) -> None:
    # Экспорт лучшего чекпоинта в ONNX и проверка через onnxruntime (если доступен).
    try:
        import onnx  # noqa: F401  # Ensures exporter dependencies are present.
    except ModuleNotFoundError:
        print("[WARN] onnx package not installed; skipping ONNX export.")
        return

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = timm.create_model(config.model_name, pretrained=False, num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, config.img_size, config.img_size, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )

    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_inputs = {session.get_inputs()[0].name: dummy.numpy()}
        session.run(None, ort_inputs)
        print(f"[INFO] ONNX export validated via onnxruntime: {output_path}")
    except ImportError:
        print("[WARN] onnxruntime not installed; skipping ONNX validation.")
    except Exception as err:
        raise RuntimeError(f"ONNXRuntime validation failed: {err}") from err


def _promote_global_best(
    checkpoint_path: Path,
    config: TrainConfig,
    class_names: Sequence[str],
    artifact_root: Path,
) -> None:
    # Обновляем глобальные артефакты (best.pt, model.onnx, labels), если текущий запуск — лучший.
    best_ckpt_path = artifact_root / "best.pt"
    shutil.copy2(checkpoint_path, best_ckpt_path)
    print(f"[INFO] Updated global best checkpoint at {best_ckpt_path}")

    _export_to_onnx(checkpoint_path, config, class_names, artifact_root / "model.onnx")
    _save_labels(class_names, artifact_root / "labels.txt")
    _save_labels(class_names, Path("app/labels.txt"))

def _run_single_experiment(
    config: TrainConfig,
    *,
    run_dir: Path,
    class_names: Sequence[str],
    num_workers: int,
    pin_memory: bool,
) -> Dict:
    # Выполняем один запуск обучения: создаём даталоадеры, обучаем, логируем, возвращаем метрики.
    set_global_seed(config.seed)
    device = _resolve_device(config.device)
    use_pin_memory = pin_memory and device.type == "cuda"

    train_loader, val_loader, _ = create_dataloaders(config, num_workers=num_workers, pin_memory=use_pin_memory)
    model = _create_model(config.model_name, num_classes=len(class_names), device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = _build_scheduler(optimizer, config)
    param_count = sum(p.numel() for p in model.parameters())
    start_time = time.time()

    if config.freeze_backbone_epochs > 0:
        _set_backbone_trainable(model, False)
        print(f"[INFO] Freezing backbone for {config.freeze_backbone_epochs} epoch(s).")
    else:
        _set_backbone_trainable(model, True)

    history: List[Dict] = []
    best_state = None
    best_metrics: Dict = {}
    best_accuracy = -1.0

    for epoch in range(config.epochs):
        if config.freeze_backbone_epochs > 0 and epoch == config.freeze_backbone_epochs:
            _set_backbone_trainable(model, True)
            print(f"[INFO] Unfreezing backbone at epoch {epoch}.")

        train_loss, train_acc = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch_idx=epoch,
            total_epochs=config.epochs,
        )
        val_loss, val_acc, confusion = _evaluate(
            model,
            val_loader,
            criterion,
            device,
            num_classes=len(class_names),
            epoch_idx=epoch,
            total_epochs=config.epochs,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "lr": current_lr,
            }
        )

        print(
            f"[Epoch {epoch + 1:03d}/{config.epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} lr={current_lr:.6f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_state = {
                "model_state": model.state_dict(),
                "config": asdict(config),
                "epoch": epoch + 1,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
            }
            best_metrics = {
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "confusion": confusion,
            }

    if best_state is None:
        raise RuntimeError("Training failed to produce any checkpoints.")

    total_seconds = time.time() - start_time

    torch.save(best_state, run_dir / "best.pt")
    config_payload = asdict(config)
    config_payload["dataset_dir"] = str(config.dataset_dir)
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    _write_history(history, run_dir / "history.csv")
    _plot_learning_curves(history, run_dir / "learning_curves.png")
    _save_confusion_matrix(best_metrics["confusion"], class_names, run_dir)

    summary = {
        "best_epoch": best_metrics["epoch"],
        "best_val_accuracy": best_metrics["val_accuracy"],
        "best_val_loss": best_metrics["val_loss"],
        "run_dir": str(run_dir),
        "param_count": param_count,
        "training_seconds": total_seconds,
    }
    return summary, run_dir / "best.pt"


def main() -> None:
    # Сюда приходим из CLI: разворачиваем грид гиперпараметров и запускаем все эксперименты по очереди.
    args = parse_args()
    args_dict = vars(args).copy()

    config_kwargs = {key: args_dict[key] for key in TrainConfig.__dataclass_fields__}
    base_config = TrainConfig(**config_kwargs)

    lr_values = args.lr_grid if args.lr_grid else [base_config.lr]
    batch_values = args.batch_size_grid if args.batch_size_grid else [base_config.batch_size]
    weight_decay_values = args.weight_decay_grid if args.weight_decay_grid else [base_config.weight_decay]
    scheduler_values = args.scheduler_grid if args.scheduler_grid else [base_config.scheduler]
    model_values = args.model_grid if args.model_grid else [base_config.model_name]

    artifact_root = Path("experiments/artifacts")
    artifact_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / ".matplotlib").mkdir(parents=True, exist_ok=True)

    # Pre-compute class names once to keep evaluation consistent across runs.
    class_names = ImageFolder(base_config.dataset_dir).classes

    run_summaries: List[Dict] = []
    best_overall_accuracy = -1.0
    best_overall_info: Optional[Dict] = None
    for idx, (model_name, lr, batch_size, weight_decay, scheduler_name) in enumerate(
        product(model_values, lr_values, batch_values, weight_decay_values, scheduler_values), start=1
    ):
        run_config = replace(
            base_config,
            model_name=model_name,
            lr=lr,
            batch_size=batch_size,
            weight_decay=weight_decay,
            scheduler=scheduler_name,
        )

        run_name = _format_run_name(args.run_name, run_config, idx)
        run_dir = artifact_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[RUN {idx}] Starting training: {run_name}")
        summary, checkpoint_path = _run_single_experiment(
            run_config,
            run_dir=run_dir,
            class_names=class_names,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )
        record = {
            "run_name": run_name,
            "model_name": run_config.model_name,
            "lr": lr,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "scheduler": scheduler_name,
            "checkpoint_path": str(checkpoint_path),
            **summary,
        }
        run_summaries.append(record)

        if summary["best_val_accuracy"] > best_overall_accuracy:
            best_overall_accuracy = summary["best_val_accuracy"]
            best_overall_info = {
                "checkpoint_path": checkpoint_path,
                "config": run_config,
                "record": record,
            }
            _promote_global_best(checkpoint_path, run_config, class_names, artifact_root)

    summary_path = artifact_root / "summary.json"
    existing: List[Dict] = []
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    summary_path.write_text(json.dumps(existing + run_summaries, indent=2), encoding="utf-8")

    if best_overall_info:
        best_meta = {
            "run_name": best_overall_info["record"]["run_name"],
            "model_name": best_overall_info["record"]["model_name"],
            "best_val_accuracy": best_overall_accuracy,
            "best_val_loss": best_overall_info["record"]["best_val_loss"],
            "checkpoint_path": str(best_overall_info["checkpoint_path"]),
            "exported_onnx": str(artifact_root / "model.onnx"),
            "labels_file": str(artifact_root / "labels.txt"),
        }
        (artifact_root / "best_summary.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")

    print("\nCompleted runs:")
    for item in run_summaries:
        print(
            f" - {item['run_name']}: best_acc={item['best_val_accuracy']:.4f} "
            f"(epoch {item['best_epoch']}) saved at {item['run_dir']}"
        )


if __name__ == "__main__":
    main()
