"""

"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.optim import Adam, RMSprop, SGD, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

import config as cfg
from data import get_loaders
from eval import evaluate_bleu, load_vocab
from model import CaptionDecoder, DecoderConfig
from train import evaluate as eval_epoch
from train import train_one_epoch
from utils import set_seed


OPTIMIZERS = {
    "adam": Adam,
    "sgd": SGD,
    "rmsprop": RMSprop,
}

SCHEDULERS = {
    "steplr": StepLR,
    "reduceonplateau": ReduceLROnPlateau,
}

SCHEDULER_DEFAULTS = {
    "steplr": {"step_size": 5, "gamma": 0.8},
    "reduceonplateau": {"patience": 2, "factor": 0.5},
}

LEARNING_RATES = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
BATCH_SIZES = [16, 32, 64]
OPTIMIZER_NAMES = ["adam", "sgd", "rmsprop"]
SCHEDULER_NAMES = ["steplr", "reduceonplateau"]
MODES = ["init-h", "merge"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hyperparameter experiments for captioning.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=getattr(cfg, "EPOCHS", 10),
        help="Training epochs per experiment.",
    )
    parser.add_argument(
        "--use-pca",
        action="store_true",
        help="Use PCA-compressed features (512-d).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("experiments_results.csv"),
        help="Destination CSV file for experiment logs.",
    )
    parser.add_argument(
        "--max-experiments",
        type=int,
        default=None,
        help="Optional cap on the number of combinations to run.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=getattr(cfg, "NUM_WORKERS", 0),
        help="DataLoader workers to use in experiments.",
    )
    parser.add_argument(
        "--bleu-images",
        type=int,
        default=1000,
        help="Validation images used to approximate BLEU.",
    )
    parser.add_argument(
        "--bleu-batch-size",
        type=int,
        default=64,
        help="Batch size for BLEU caption generation.",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        choices=MODES,
        default=MODES,
        help="Subset of feature-integration modes to evaluate.",
    )
    return parser.parse_args()


def ensure_csv(path: Path, fieldnames: Sequence[str]) -> None:
    if not path.exists():
        with path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()


def append_result(path: Path, fieldnames: Sequence[str], row: Dict[str, object]) -> None:
    with path.open("a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writerow(row)


def build_run_cfg(batch_size: int, num_workers: int) -> SimpleNamespace:
    return SimpleNamespace(
        DATA_DIR=cfg.DATA_DIR,
        BATCH_SIZE=batch_size,
        NUM_WORKERS=num_workers,
        DEVICE=getattr(cfg, "DEVICE", "cpu"),
    )


def create_optimizer(name: str, model: nn.Module, lr: float) -> Optimizer:
    optim_key = name.lower()
    if optim_key not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{name}'. Options: {list(OPTIMIZERS)}")
    optimizer_cls = OPTIMIZERS[optim_key]

    kwargs = {"lr": lr}
    if optim_key == "sgd":
        kwargs.setdefault("momentum", 0.9)
    if optim_key == "rmsprop":
        kwargs.setdefault("alpha", 0.99)

    kwargs.setdefault("weight_decay", getattr(cfg, "WEIGHT_DECAY", 0.0))

    return optimizer_cls(model.parameters(), **kwargs)


def create_scheduler(name: str, optimizer: Optimizer) -> Optional[object]:
    if not name:
        return None

    sched_key = name.lower()
    if sched_key not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler '{name}'. Options: {list(SCHEDULERS)}")

    scheduler_cls = SCHEDULERS[sched_key]
    kwargs = dict(SCHEDULER_DEFAULTS.get(sched_key, {}))
    return scheduler_cls(optimizer, **kwargs)


def run_single_experiment(
    run_idx: int,
    lr: float,
    batch_size: int,
    optimizer_name: str,
    scheduler_name: str,
    mode: str,
    epochs: int,
    use_pca: bool,
    num_workers: int,
    bleu_images: int,
    bleu_batch_size: int,
) -> Dict[str, float]:
    seed = getattr(cfg, "SEED", 42) + run_idx
    set_seed(seed)

    device = torch.device(getattr(cfg, "DEVICE", "cpu"))
    run_cfg = build_run_cfg(batch_size, num_workers)
    train_loader, val_loader = get_loaders(run_cfg, use_pca=use_pca)

    sample = train_loader.dataset[0]
    feature_dim = sample["features"].numel()

    word_to_idx, idx_to_word = load_vocab(Path(cfg.VOCAB_PATH))

    decoder_cfg = DecoderConfig(
        vocab_size=len(word_to_idx),
        embed_dim=getattr(cfg, "EMBED_DIM", 512),
        hidden_size=getattr(cfg, "HIDDEN_SIZE", 512),
        feature_dim=feature_dim,
        num_layers=getattr(cfg, "NUM_LAYERS", 1),
        dropout=getattr(cfg, "DROPOUT", 0.0),
        mode=mode,  # type: ignore[arg-type]
    )

    model = CaptionDecoder(decoder_cfg).to(device)
    optimizer = create_optimizer(optimizer_name, model, lr)
    scheduler = create_scheduler(scheduler_name, optimizer)

    pad_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["pad"], getattr(cfg, "PAD_IDX", 0))
    criterion = nn.CrossEntropyLoss(reduction="none")
    grad_clip = getattr(cfg, "GRAD_CLIP", 0.0)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        train_loss, _ = train_one_epoch(
            model, train_loader, optimizer, criterion, device, pad_idx, grad_clip
        )
        val_loss, _ = eval_epoch(model, val_loader, criterion, device, pad_idx)
        elapsed = time.time() - start_time

        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        best_val_loss = min(best_val_loss, val_loss)

        print(
            f"[Run {run_idx:03d}] epoch={epoch:02d}/{epochs:02d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"elapsed={elapsed:.1f}s"
        )

    start_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["start"], getattr(cfg, "START_IDX", 1))
    end_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["end"], getattr(cfg, "END_IDX", 2))

    bleu_scores = evaluate_bleu(
        model,
        val_loader.dataset,
        idx_to_word,
        start_idx,
        end_idx,
        cfg.SPECIAL_TOKENS,
        device,
        getattr(cfg, "MAX_SEQ_LENGTH", 20),
        num_images=bleu_images,
        batch_size=bleu_batch_size,
    )

    return {
        "best_val_loss": best_val_loss,
        "bleu_4": bleu_scores.get("BLEU-4", 0.0),
    }


def build_grid(
    lrs: Sequence[float],
    batch_sizes: Sequence[int],
    optimizers: Sequence[str],
    schedulers: Sequence[str],
    modes: Sequence[str],
) -> Iterable[Tuple[float, int, str, str, str]]:
    return itertools.product(lrs, batch_sizes, optimizers, schedulers, modes)


def main() -> None:
    args = parse_args()

    fieldnames = [
        "run_id",
        "mode",
        "learning_rate",
        "batch_size",
        "optimizer",
        "scheduler",
        "epochs",
        "best_val_loss",
        "bleu_4",
        "use_pca",
        "timestamp",
    ]
    ensure_csv(args.csv, fieldnames)

    combinations = list(
        build_grid(
            LEARNING_RATES,
            BATCH_SIZES,
            OPTIMIZER_NAMES,
            SCHEDULER_NAMES,
            args.modes,
        )
    )

    if args.max_experiments is not None:
        combinations = combinations[: args.max_experiments]

    print(f"Scheduled {len(combinations)} experiments.")

    for run_id, (lr, batch_size, opt_name, sched_name, mode) in enumerate(combinations, start=1):
        print(
            f"\n=== Experiment {run_id}/{len(combinations)} | "
            f"mode={mode} lr={lr} batch={batch_size} opt={opt_name} sched={sched_name} ==="
        )

        try:
            metrics = run_single_experiment(
                run_id,
                lr,
                batch_size,
                opt_name,
                sched_name,
                mode,
                args.epochs,
                args.use_pca,
                args.num_workers,
                args.bleu_images,
                args.bleu_batch_size,
            )
        except Exception as exc:
            print(f"Experiment {run_id} failed: {exc}")
            metrics = {"best_val_loss": float("nan"), "bleu_4": float("nan")}

        row = {
            "run_id": run_id,
            "mode": mode,
            "learning_rate": lr,
            "batch_size": batch_size,
            "optimizer": opt_name,
            "scheduler": sched_name,
            "epochs": args.epochs,
            "best_val_loss": metrics["best_val_loss"],
            "bleu_4": metrics["bleu_4"],
            "use_pca": args.use_pca,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        append_result(args.csv, fieldnames, row)
        print(f"Logged results to {args.csv}.")


if __name__ == "__main__":
    main()
