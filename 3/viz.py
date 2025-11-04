"""
Инструменты для качественной визуализации предсказанных подписей.
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Sequence

import torch

import config as cfg
from data import get_loaders
from eval import ids_to_tokens, load_vocab
from model import CaptionDecoder, DecoderConfig
from utils import set_seed


def fetch_image(url: str):
    try:
        from PIL import Image
        import requests
    except ImportError:
        print("Pillow или requests недоступны — изображение нельзя загрузить.")
        return None

    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as exc:  # pragma: no cover - best effort
        print(f"Не удалось загрузить изображение по адресу {url}: {exc}")
        return None


def show_predictions(
    model: CaptionDecoder,
    urls: Sequence[str],
    generated_tokens: Sequence[Sequence[int]],
    reference_tokens: Sequence[Sequence[int]],
    idx_to_word: Dict[int, str],
    special_tokens: Dict[str, str],
    end_idx: int,
) -> None:
    """
    Показывает визуальное сравнение предсказанных и эталонных подписей.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — визуализация невозможна.")
        return

    rows = len(urls)
    cols = 1
    fig, axes = plt.subplots(rows, cols, figsize=(8, rows * 4))
    if rows == 1:
        axes = [axes]

    for idx, ax in enumerate(axes):
        image = fetch_image(urls[idx])

        if image is not None:
            ax.imshow(image)
            ax.axis("off")
        else:
            ax.text(
                0.5,
                0.5,
                "Изображение недоступно",
                ha="center",
                va="center",
                fontsize=12,
                color="red",
            )
            ax.axis("off")

        generated_words = ids_to_tokens(
            generated_tokens[idx], idx_to_word, special_tokens, end_idx
        )
        reference_words = ids_to_tokens(
            reference_tokens[idx], idx_to_word, special_tokens, end_idx
        )

        ax.set_title(
            f"Предсказание: {' '.join(generated_words)}\nЭталон: {' '.join(reference_words)}",
            fontsize=10,
        )

    plt.tight_layout()
    plt.show()


def build_model(mode: str, feature_dim: int, vocab_size: int) -> CaptionDecoder:
    decoder_cfg = DecoderConfig(
        vocab_size=vocab_size,
        embed_dim=getattr(cfg, "EMBED_DIM", 512),
        hidden_size=getattr(cfg, "HIDDEN_SIZE", 512),
        feature_dim=feature_dim,
        num_layers=getattr(cfg, "NUM_LAYERS", 1),
        dropout=getattr(cfg, "DROPOUT", 0.0),
        mode=mode,  # type: ignore[arg-type]
    )
    return CaptionDecoder(decoder_cfg)


def load_checkpoint(model: CaptionDecoder, checkpoint: Path, device: torch.device) -> None:
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in state:
                state = state[key]
                break
    model.load_state_dict(state)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualise caption predictions.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("init-h", "merge"),
        default="init-h",
        help="Способ внедрения признаков в декодер.",
    )
    parser.add_argument(
        "--use-pca",
        action="store_true",
        help="Use PCA-compressed image features.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="Number of samples to visualise.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=getattr(cfg, "SEED", 42),
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    set_seed(args.seed)
    device = torch.device(getattr(cfg, "DEVICE", "cpu"))

    train_loader, val_loader = get_loaders(cfg, use_pca=args.use_pca)
    dataset = val_loader.dataset

    word_to_idx, idx_to_word = load_vocab(Path(cfg.VOCAB_PATH))
    start_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["start"], getattr(cfg, "START_IDX", 1))
    end_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["end"], getattr(cfg, "END_IDX", 2))

    sample = dataset[0]
    feature_dim = sample["features"].numel()

    model = build_model(args.mode, feature_dim, len(word_to_idx)).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    urls: List[str] = []
    feats: List[torch.Tensor] = []
    references: List[List[int]] = []

    for idx in range(min(args.num_samples, len(dataset))):
        sample = dataset[idx]
        if "url" in sample:
            urls.append(sample["url"])
        else:
            urls.append(f"sample_{idx}")

        feats.append(sample["features"])
        references.append(sample["caption"].tolist())

    features_tensor = torch.stack(feats, dim=0).to(device=device, dtype=torch.float32)
    generated = model.sample(
        features_tensor,
        start_idx,
        end_idx,
        getattr(cfg, "MAX_SEQ_LENGTH", 20),
    ).cpu().numpy()

    show_predictions(
        model,
        urls,
        generated,
        references,
        idx_to_word,
        cfg.SPECIAL_TOKENS,
        end_idx,
    )


if __name__ == "__main__":
    main()
