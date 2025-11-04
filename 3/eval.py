"""
Вспомогательные функции для оценки и визуализации модели генерации подписей.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

import config as cfg
from data import get_loaders
from model import CaptionDecoder, DecoderConfig
from utils import build_token_mask, set_seed, split_captions
from metrics import compute_bleu_scores

try:
    from coco_utils import decode_captions
except ImportError as exc:  # pragma: no cover
    raise ImportError("coco_utils.decode_captions необходим для оценки.") from exc


def load_vocab(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    with path.open("r", encoding="utf-8") as f:
        vocab_data = json.load(f)

    if isinstance(vocab_data, dict):
        word_to_idx = vocab_data.get("word_to_idx")
        idx_to_word_raw = vocab_data.get("idx_to_word")

        if isinstance(word_to_idx, dict) and isinstance(idx_to_word_raw, list):
            idx_to_word = {int(idx): word for idx, word in enumerate(idx_to_word_raw)}
            return word_to_idx, idx_to_word

        if isinstance(word_to_idx, dict):
            idx_to_word = {idx: word for word, idx in word_to_idx.items()}
            return word_to_idx, idx_to_word

        if isinstance(idx_to_word_raw, list):
            idx_to_word = {int(idx): word for idx, word in enumerate(idx_to_word_raw)}
            word_to_idx = {word: idx for idx, word in idx_to_word.items()}
            return word_to_idx, idx_to_word

    if isinstance(vocab_data, list):
        idx_to_word = {int(idx): word for idx, word in enumerate(vocab_data)}
        word_to_idx = {word: idx for idx, word in idx_to_word.items()}
        return word_to_idx, idx_to_word

    raise ValueError(f"Unrecognised vocabulary format in {path}")


def compute_masked_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_idx: int,
    criterion: nn.Module,
) -> Tuple[torch.Tensor, float]:
    vocab_size = logits.shape[-1]
    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)

    compute_device = logits_flat.device
    if compute_device.type == "mps":
        logits_flat = logits_flat.to("cpu")
        targets_flat = targets_flat.to("cpu")

    log_probs = F.log_softmax(logits_flat, dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets_flat.unsqueeze(-1)).squeeze(-1)

    mask = build_token_mask(targets, pad_idx).reshape(-1).to(nll.device)
    masked = nll * mask.float()

    valid_tokens = mask.sum().item()
    if valid_tokens == 0:
        raise RuntimeError("Validation batch contains no non-pad tokens.")

    loss = masked.sum() / valid_tokens
    if compute_device.type == "mps":
        loss = loss.to(compute_device)
    return loss, valid_tokens


def evaluate_loss(
    model: CaptionDecoder,
    val_loader,
    pad_idx: int,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Вычисляет средние loss и perplexity на валидационном наборе.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    criterion = nn.CrossEntropyLoss(reduction="none")

    with torch.no_grad():
        for batch in val_loader:
            features = batch["features"].to(device=device, dtype=torch.float32)
            captions = batch["caption"].to(device=device, dtype=torch.long)

            captions_in, captions_out = split_captions(captions)
            logits, _ = model(features, captions_in)
            loss, valid_tokens = compute_masked_loss(
                logits, captions_out, pad_idx, criterion
            )

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    avg_loss = total_loss / max(total_tokens, 1.0)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def visualise_predictions(
    model: CaptionDecoder,
    val_loader,
    idx_to_word: Dict[int, str],
    start_idx: int,
    end_idx: int,
    max_len: int,
    device: torch.device,
    num_samples: int = 4,
) -> None:
    """
    Генерирует подписи для нескольких валидационных примеров и отображает их.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен; визуализация пропущена.")
        return

    batch = next(iter(val_loader))
    features = batch["features"][:num_samples].to(device=device, dtype=torch.float32)
    captions = batch["caption"][:num_samples].cpu().numpy()
    urls = batch.get("url")

    generated = model.sample(features, start_idx, end_idx, max_len)
    generated = generated.cpu().numpy()

    pred_texts = decode_captions(generated, idx_to_word)
    gt_texts = decode_captions(captions, idx_to_word)

    rows = num_samples
    fig, axes = plt.subplots(rows, 1, figsize=(8, rows * 4))
    if rows == 1:
        axes = [axes]

    for idx, ax in enumerate(axes):
        image = None
        if urls:
            url = urls[idx]
            image = _fetch_image(url)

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
                fontsize=14,
                color="red",
            )
            ax.axis("off")

        ax.set_title(
            f"Предсказание: {pred_texts[idx]}\nИстина: {gt_texts[idx]}",
            fontsize=10,
        )

    plt.tight_layout()
    plt.show()


def ids_to_tokens(
    ids: Sequence[int],
    idx_to_word: Dict[int, str],
    special_tokens: Dict[str, str],
    end_idx: int,
) -> List[str]:
    specials = set(special_tokens.values())
    tokens: List[str] = []
    for token_id in ids:
        word = idx_to_word.get(int(token_id), special_tokens.get("unk", "<UNK>"))
        if int(token_id) == end_idx or word == special_tokens.get("end"):
            break
        if word in specials:
            if word == special_tokens.get("pad"):
                break
            continue
        tokens.append(word)
    return tokens


def evaluate_bleu(
    model: CaptionDecoder,
    dataset,
    idx_to_word: Dict[int, str],
    start_idx: int,
    end_idx: int,
    special_tokens: Dict[str, str],
    device: torch.device,
    max_len: int,
    num_images: int = 1000,
    batch_size: int = 64,
) -> Dict[str, float]:
    """
    Evaluate BLEU scores on a subset of the validation dataset.
    """

    model.eval()

    image_features: OrderedDict[int, torch.Tensor] = OrderedDict()
    image_references: Dict[int, List[List[int]]] = {}

    target_images = num_images
    total_samples = len(dataset)

    for idx in range(total_samples):
        sample = dataset[idx]
        image_idx = int(sample["image_idx"])

        if image_idx not in image_features:
            if len(image_features) >= target_images:
                continue
            image_features[image_idx] = sample["features"]
            image_references[image_idx] = []

        if image_idx in image_references:
            caption_ids = sample["caption"].tolist()
            image_references[image_idx].append(caption_ids)

        # останавливаемся, когда для каждого выбранного изображения накоплено по 5 ссылок
        if (
            len(image_features) == target_images
            and all(len(refs) >= 5 for refs in image_references.values())
        ):
            break

    selected_indices = list(image_features.keys())
    if not selected_indices:
        raise RuntimeError("No images collected for BLEU evaluation.")

    features_tensor = torch.stack(
        [image_features[idx] for idx in selected_indices], dim=0
    ).to(device=device, dtype=torch.float32)

    hypotheses: List[List[str]] = []
    references: List[List[List[str]]] = []

    for image_idx in selected_indices:
        ref_ids = image_references[image_idx]
        ref_tokens = [
            ids_to_tokens(ids, idx_to_word, special_tokens, end_idx) for ids in ref_ids
        ]
        references.append(ref_tokens)

    for start in range(0, features_tensor.size(0), batch_size):
        end = start + batch_size
        feats = features_tensor[start:end]
        preds = model.sample(feats, start_idx, end_idx, max_len).cpu().numpy()
        for seq in preds:
            tokens = ids_to_tokens(seq, idx_to_word, special_tokens, end_idx)
            hypotheses.append(tokens)

    # Синхронизируем гипотезы с эталонами (одинаковый порядок)
    hypotheses = hypotheses[: len(references)]

    return compute_bleu_scores(references, hypotheses)


def _fetch_image(url: str):
    try:
        from PIL import Image
        import requests
    except ImportError:
        print("Pillow или requests недоступны; изображение не получится загрузить.")
        return None

    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as exc:
        print(f"Не удалось загрузить изображение по адресу {url}: {exc}")
        return None


def build_model(
    mode: str,
    feature_dim: int,
    vocab_size: int,
) -> CaptionDecoder:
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
    parser = argparse.ArgumentParser(description="Evaluate captioning model.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model checkpoint.")
    parser.add_argument(
        "--mode",
        choices=("init-h", "merge"),
        default="init-h",
        help="Способ, как декодер учитывает визуальные признаки.",
    )
    parser.add_argument(
        "--use-pca",
        action="store_true",
        help="Use PCA features (512-d).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="Number of qualitative examples to display.",
    )
    parser.add_argument(
        "--bleu-images",
        type=int,
        default=1000,
        help="Number of validation images to use for BLEU computation.",
    )
    parser.add_argument(
        "--bleu-batch-size",
        type=int,
        default=64,
        help="Batch size for BLEU caption generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(getattr(cfg, "SEED", 42))

    device = torch.device(getattr(cfg, "DEVICE", "cpu"))

    _, val_loader = get_loaders(cfg, use_pca=args.use_pca)

    sample = val_loader.dataset[0]
    feature_dim = sample["features"].numel()

    word_to_idx, idx_to_word = load_vocab(Path(cfg.VOCAB_PATH))
    pad_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["pad"], getattr(cfg, "PAD_IDX", 0))
    start_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["start"], getattr(cfg, "START_IDX", 1))
    end_idx = word_to_idx.get(cfg.SPECIAL_TOKENS["end"], getattr(cfg, "END_IDX", 2))

    model = build_model(args.mode, feature_dim, len(word_to_idx)).to(device)
    load_checkpoint(model, args.checkpoint, device)

    val_loss, val_ppl = evaluate_loss(model, val_loader, pad_idx, device)
    print(f"Validation loss: {val_loss:.4f} | perplexity: {val_ppl:.2f}")

    bleu_scores = evaluate_bleu(
        model,
        val_loader.dataset,
        idx_to_word,
        start_idx,
        end_idx,
        cfg.SPECIAL_TOKENS,
        device,
        getattr(cfg, "MAX_SEQ_LENGTH", 20),
        num_images=args.bleu_images,
        batch_size=args.bleu_batch_size,
    )
    bleu_text = " | ".join(f"{k}: {v:.4f}" for k, v in bleu_scores.items())
    print(f"BLEU scores ({len(bleu_scores)} metrics): {bleu_text}")

    visualise_predictions(
        model,
        val_loader,
        idx_to_word,
        start_idx,
        end_idx,
        getattr(cfg, "MAX_SEQ_LENGTH", 20),
        device,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
