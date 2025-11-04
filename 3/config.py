"""
Централизованная конфигурация проекта по генерации подписей к изображениям.

"""

from pathlib import Path

import torch

# --------------------------------------------------------------------------------------
# Пути
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "coco_captioning"

COCO_FEATURES = {
    "train_fc7": DATA_DIR / "train2014_vgg16_fc7.h5",
    "val_fc7": DATA_DIR / "val2014_vgg16_fc7.h5",
    "train_fc7_pca": DATA_DIR / "train2014_vgg16_fc7_pca.h5",
    "val_fc7_pca": DATA_DIR / "val2014_vgg16_fc7_pca.h5",
}

COCO_CAPTIONS = {
    "train": DATA_DIR / "train_captions.json",
    "val": DATA_DIR / "val_captions.json",
}

COCO_URLS = {
    "train": DATA_DIR / "train2014_urls.txt",
    "val": DATA_DIR / "val2014_urls.txt",
}

VOCAB_PATH = DATA_DIR / "coco2014_vocab.json"

# --------------------------------------------------------------------------------------
# Токены / словарь
# --------------------------------------------------------------------------------------
SPECIAL_TOKENS = {
    "start": "<START>",
    "end": "<END>",
    "pad": "<PAD>",
    "unk": "<UNK>",
}

PAD_IDX = 0
START_IDX = 1
END_IDX = 2
UNK_IDX = 3

# --------------------------------------------------------------------------------------
# Гиперпараметры модели
# --------------------------------------------------------------------------------------
EMBED_DIM = 512
HIDDEN_SIZE = 512
NUM_LAYERS = 1
DROPOUT = 0.3
MAX_SEQ_LENGTH = 20

# --------------------------------------------------------------------------------------
# Оптимизация / обучение
# --------------------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 4
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
EPOCHS = 20

OPTIMIZER = {
    "name": "adam",
    "betas": (0.9, 0.999),
    "eps": 1e-8,
}

SCHEDULER = {
    "name": "step_lr",
    "step_size": 5,
    "gamma": 0.8,
}

# --------------------------------------------------------------------------------------
# Устройство / исполнение
# --------------------------------------------------------------------------------------
if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
