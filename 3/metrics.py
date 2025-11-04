"""
Утилиты для расчёта метрики BLEU при оценке подписей.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, List, Sequence

try:  # необязательная зависимость
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
except ImportError:  # pragma: no cover - fallback path
    corpus_bleu = None
    SmoothingFunction = None  # type: ignore


def clean_caption(tokens: Sequence[str], special_tokens: Iterable[str]) -> List[str]:
    """
    Удаляет специальные токены (start/end/pad/unk) из последовательности.
    """
    specials = set(special_tokens)
    return [tok for tok in tokens if tok not in specials and tok != ""]


def compute_bleu_scores(
    references: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
) -> dict:
    """
    Рассчитать BLEU-1..4 для заданного набора.

    Аргументы:
        references: список эталонных подписей на изображение (каждая подпись — список токенов);
        hypotheses: список сгенерированных подписей на изображение.

    Возвращает:
        Словарь с ключами BLEU-1..4.
    """
    weights = [
        (1.0, 0, 0, 0),
        (0.5, 0.5, 0, 0),
        (1 / 3, 1 / 3, 1 / 3, 0),
        (0.25, 0.25, 0.25, 0.25),
    ]

    if corpus_bleu is not None and SmoothingFunction is not None:
        smoothing = SmoothingFunction().method1
        return {
            f"BLEU-{n}": corpus_bleu(
                references,
                hypotheses,
                weights=weight,
                smoothing_function=smoothing,
            )
            for n, weight in enumerate(weights, start=1)
        }

    return _compute_bleu_fallback(references, hypotheses, weights)


def _compute_bleu_fallback(
    references: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
    weights,
) -> dict:
    """
    Минимальная реализация BLEU без зависимости от NLTK.
    Применяет сглаживание add-one, чтобы избежать нулевых точностей.
    """

    def ngrams(tokens: Sequence[str], n: int):
        return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    scores = {}
    max_n = 4

    hyp_lengths = 0
    ref_lengths = 0
    precisions = [0.0] * max_n
    counts = [0] * max_n

    for refs, hyp in zip(references, hypotheses):
        hyp_lengths += len(hyp)

        if refs:
            ref_len_candidates = [len(r) for r in refs]
            closest_ref_len = min(
                ref_len_candidates,
                key=lambda ref_len: (abs(ref_len - len(hyp)), ref_len),
            )
            ref_lengths += closest_ref_len
        else:
            ref_lengths += len(hyp)

        for n in range(1, max_n + 1):
            hyp_ngrams = Counter(ngrams(hyp, n))
            denom = sum(hyp_ngrams.values())

            max_ref_counts = Counter()
            for ref in refs:
                ref_ngrams = Counter(ngrams(ref, n))
                for ng, count in ref_ngrams.items():
                    if count > max_ref_counts[ng]:
                        max_ref_counts[ng] = count

            num = sum(min(count, max_ref_counts[ng]) for ng, count in hyp_ngrams.items())

            precisions[n - 1] += num
            counts[n - 1] += denom

    p_ns = []
    for n in range(max_n):
        if counts[n] == 0:
            p_ns.append(0.0)
        else:
            p_ns.append((precisions[n] + 1) / (counts[n] + 1))  # сглаживание add-one

    if hyp_lengths == 0:
        bp = 0.0
    elif hyp_lengths > ref_lengths:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_lengths / max(hyp_lengths, 1))

    for n, weight in enumerate(weights, start=1):
        log_precision = 0.0
        for w, p in zip(weight[:n], p_ns[:n]):
            if p > 0:
                log_precision += w * math.log(p)
            else:
                log_precision += w * -999.0  # после экспоненты значение стремится к нулю
        scores[f"BLEU-{n}"] = bp * math.exp(log_precision)

    return scores
