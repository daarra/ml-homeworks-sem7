"""
Скрипт обучения декодера для генерации подписей к изображениям.

"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import Adam, RMSprop, SGD, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

import config as cfg
from data import get_loaders
from model import CaptionDecoder, DecoderConfig
from utils import build_token_mask, set_seed, split_captions


try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - необязательная зависимость
    SummaryWriter = None  # type: ignore


OPTIMIZERS = {
    "adam": Adam,
    "rmsprop": RMSprop,
    "sgd": SGD,
}

SCHEDULERS = {
    "step_lr": StepLR,
    "reduce_on_plateau": ReduceLROnPlateau,
}


def load_vocab_size(vocab_path: Path) -> int:
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab_data = json.load(f)

    if isinstance(vocab_data, dict):
        if "idx_to_word" in vocab_data:
            idx_to_word = vocab_data["idx_to_word"]
            if isinstance(idx_to_word, list):
                return len(idx_to_word)
        if "word_to_idx" in vocab_data:
            word_to_idx = vocab_data["word_to_idx"]
            if isinstance(word_to_idx, dict):
                return len(word_to_idx)

    if isinstance(vocab_data, (list, tuple)):
        return len(vocab_data)

    if isinstance(vocab_data, dict):
        return len(vocab_data)

    raise ValueError(f"Unrecognised vocabulary format in {vocab_path}")


def create_optimizer(model: nn.Module, learning_rate: float) -> Optimizer:
    opt_cfg = getattr(cfg, "OPTIMIZER", {"name": "adam"})
    name = opt_cfg.get("name", "adam").lower()

    if name not in OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer '{name}'. Available: {list(OPTIMIZERS)}")

    optimizer_cls = OPTIMIZERS[name]

    kwargs = dict(opt_cfg)
    kwargs.pop("name", None)
    kwargs.setdefault("lr", learning_rate)
    kwargs.setdefault("weight_decay", getattr(cfg, "WEIGHT_DECAY", 0.0))

    return optimizer_cls(model.parameters(), **kwargs)


def create_scheduler(optimizer: Optimizer):
    scheduler_cfg = getattr(cfg, "SCHEDULER", None)
    if not scheduler_cfg:
        return None

    name = scheduler_cfg.get("name", "").lower()
    if name not in SCHEDULERS:
        raise ValueError(f"Unsupported scheduler '{name}'. Available: {list(SCHEDULERS)}")

    scheduler_cls = SCHEDULERS[name]

    kwargs = dict(scheduler_cfg)
    kwargs.pop("name", None)

    return scheduler_cls(optimizer, **kwargs)


def compute_loss(
    logits: Tensor,
    targets: Tensor,
    pad_idx: int,
    criterion: nn.Module,
) -> Tuple[Tensor, float]:
    vocab_size = logits.size(-1)

    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)

    compute_device = logits_flat.device
    if compute_device.type == "mps":
        # Обход проблем с неточными редукциями на MPS: переносим вычисления на CPU.
        logits_flat = logits_flat.to("cpu")
        targets_flat = targets_flat.to("cpu")

    log_probs = F.log_softmax(logits_flat, dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets_flat.unsqueeze(-1)).squeeze(-1)

    mask = build_token_mask(targets, pad_idx).reshape(-1).to(nll.device)

    mask_float = mask.float()
    valid_tokens = mask_float.sum().item()

    if valid_tokens == 0:
        raise RuntimeError("No valid tokens found when computing loss.")

    masked_loss = (nll * mask_float).sum() / valid_tokens

    if compute_device.type == "mps":
        masked_loss = masked_loss.to(compute_device)

    return masked_loss, valid_tokens


def train_one_epoch(
    model: CaptionDecoder,
    loader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    pad_idx: int,
    grad_clip: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_tokens = 0.0

    for batch in loader:
        features = batch["features"].to(device=device, dtype=torch.float32)
        captions = batch["caption"].to(device=device, dtype=torch.long)

        captions_in, captions_out = split_captions(captions)

        optimizer.zero_grad()

        logits, _ = model(features, captions_in)
        loss, valid_tokens = compute_loss(logits, captions_out, pad_idx, criterion)

        loss.backward()

        if grad_clip and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    avg_loss = total_loss / max(total_tokens, 1.0)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def evaluate(
    model: CaptionDecoder,
    loader,
    criterion: nn.Module,
    device: torch.device,
    pad_idx: int,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0

    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device=device, dtype=torch.float32)
            captions = batch["caption"].to(device=device, dtype=torch.long)

            captions_in, captions_out = split_captions(captions)

            logits, _ = model(features, captions_in)
            loss, valid_tokens = compute_loss(logits, captions_out, pad_idx, criterion)

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    avg_loss = total_loss / max(total_tokens, 1.0)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train caption decoder on COCO features.")
    parser.add_argument(
        "--mode",
        choices=("init-h", "merge"),
        default="init-h",
        help="Способ внедрения визуальных признаков в декодер.",
    )
    parser.add_argument(
        "--use-pca",
        action="store_true",
        help="Use PCA-compressed (512-dim) features instead of the 4096-d fc7 vectors.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=getattr(cfg, "EPOCHS", 20),
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--logdir",
        type=Path,
        default=None,
        help="Optional TensorBoard logging directory.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("artifacts"),
        help="Where to store training metrics and the best model checkpoint.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=getattr(cfg, "LEARNING_RATE", 5e-4),
        help="Override learning rate.",
    )
    return parser.parse_args()


def maybe_create_writer(logdir: Optional[Path]):
    if logdir is None:
        return None

    if SummaryWriter is None:
        print("TensorBoard is not available; skipping writer setup.")
        return None

    logdir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(logdir))


def main() -> None:
    args = parse_args()

    set_seed(getattr(cfg, "SEED", 42))
    device = torch.device(getattr(cfg, "DEVICE", "cpu"))
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics: list = []
    checkpoint_path = save_dir / "best_model.pt"
    metrics_path = save_dir / "metrics.json"

    print(f"Using device: {device}")

    train_loader, val_loader = get_loaders(cfg, use_pca=args.use_pca)
    sample = train_loader.dataset[0]
    feature_dim = int(sample["features"].numel())

    vocab_size = load_vocab_size(Path(cfg.VOCAB_PATH))

    decoder_cfg = DecoderConfig(
        vocab_size=vocab_size,
        embed_dim=getattr(cfg, "EMBED_DIM", 512),
        hidden_size=getattr(cfg, "HIDDEN_SIZE", 512),
        feature_dim=feature_dim,
        num_layers=getattr(cfg, "NUM_LAYERS", 1),
        dropout=getattr(cfg, "DROPOUT", 0.0),
        mode=args.mode,  # type: ignore[arg-type]
    )

    model = CaptionDecoder(decoder_cfg).to(device)
    optimizer = create_optimizer(model, args.lr)
    scheduler = create_scheduler(optimizer)

    criterion = nn.CrossEntropyLoss(reduction="none")

    pad_idx = getattr(cfg, "PAD_IDX", 0)
    grad_clip = getattr(cfg, "GRAD_CLIP", 0.0)

    writer = maybe_create_writer(args.logdir)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_ppl = train_one_epoch(
            model, train_loader, optimizer, criterion, device, pad_idx, grad_clip
        )
        val_loss, val_ppl = evaluate(model, val_loader, criterion, device, pad_idx)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f} train_ppl={train_ppl:.2f} | "
            f"val_loss={val_loss:.4f} val_ppl={val_ppl:.2f}"
        )

        if writer:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("ppl/train", train_ppl, epoch)
            writer.add_scalar("ppl/val", val_ppl, epoch)

        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        metrics.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_perplexity": train_ppl,
                "val_loss": val_loss,
                "val_perplexity": val_ppl,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint to {checkpoint_path}")

    if writer:
        writer.close()

    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"Wrote epoch metrics to {metrics_path}")


if __name__ == "__main__":
    main()
