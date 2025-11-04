"""
Интерактивный скрипт инференса: выбирает примеры из валидации, генерирует подписи
и выводит BLEU по каждому изображению.
"""

from __future__ import annotations

import argparse
import json
import random
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Sequence

import torch

import config as cfg
from data import get_loaders
from eval import ids_to_tokens, load_vocab
from metrics import compute_bleu_scores
from model import CaptionDecoder, DecoderConfig
from utils import set_seed


def fetch_image(url: str):
    try:
        from PIL import Image
        import requests
    except ImportError:
        return None

    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception:
        return None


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


def per_example_bleu(
    reference_tokens: Sequence[Sequence[str]],
    hypothesis_tokens: Sequence[str],
) -> float:
    references = [[ref] for ref in reference_tokens]
    hypotheses = [hypothesis_tokens]
    score = compute_bleu_scores(references, hypotheses)["BLEU-4"]
    return score


def decode_caption(
    token_ids: Sequence[int],
    idx_to_word: Dict[int, str],
    special_tokens: Dict[str, str],
    end_idx: int,
) -> List[str]:
    return ids_to_tokens(token_ids, idx_to_word, special_tokens, end_idx)


def format_caption(words: Sequence[str]) -> str:
    return " ".join(words) if words else "<EMPTY>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained captioning model.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved model.")
    parser.add_argument(
        "--mode",
        choices=("init-h", "merge"),
        default="init-h",
        help="Режим учёта признаков в декодере.",
    )
    parser.add_argument(
        "--use-pca",
        action="store_true",
        help="Use PCA-compressed features.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="How many validation examples to display.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=getattr(cfg, "SEED", 42),
        help="Random seed governing sampled examples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(getattr(cfg, "DEVICE", "cpu"))

    _, val_loader = get_loaders(cfg, use_pca=args.use_pca)
    val_dataset = val_loader.dataset

    word_to_idx, idx_to_word = load_vocab(Path(cfg.VOCAB_PATH))

    start_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["start"], getattr(cfg, "START_IDX", 1))
    end_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["end"], getattr(cfg, "END_IDX", 2))

    sample = val_dataset[0]
    feature_dim = sample["features"].numel()

    model = build_model(args.mode, feature_dim, len(word_to_idx)).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    indices = list(range(len(val_dataset)))
    random.shuffle(indices)
    chosen_indices = indices[: args.samples]

    print(f"Running inference for {len(chosen_indices)} samples.\n")

    for idx in chosen_indices:
        entry = val_dataset[idx]
        feature = entry["features"].unsqueeze(0).to(device=device, dtype=torch.float32)
        references = entry["caption"]

        generated_ids = model.sample(
            feature,
            start_idx,
            end_idx,
            getattr(cfg, "MAX_SEQ_LENGTH", 20),
        ).squeeze(0).cpu().tolist()

        pred_words = decode_caption(
            generated_ids, idx_to_word, cfg.SPECIAL_TOKENS, end_idx
        )
        ref_words = decode_caption(
            references.tolist(), idx_to_word, cfg.SPECIAL_TOKENS, end_idx
        )

        bleu_score = per_example_bleu([ref_words], pred_words)

        url = entry.get("url", f"idx_{idx}")
        if isinstance(url, (list, tuple)):
            url = url[0]

        print(f"URL: {url}")
        print(f"Predicted: {format_caption(pred_words)}")
        print(f"Reference: {format_caption(ref_words)}")
        print(f"BLEU-4: {bleu_score:.4f}")
        print("-" * 60)


if __name__ == "__main__":
    main()
