# COCO Captioning Decoder

Репозиторий содержит скрипты для обучения и оценки LSTM-декодера, который генерирует подписи к изображениям на основе предвычисленных признаков набора COCO.  
Модель использует визуальные векторы `fc7` (или их PCA-сжатие) и поддерживает два режима интеграции признаков изображения:
- **`init-h`** — инициализация скрытого состояния LSTM;
- **`merge`** — добавление признаков на каждом шаге перед выходным слоем.

---

## Структура проекта

| Путь | Назначение |
|------|-------------|
| `coco_captioning/` | исходные данные: HDF5-файлы с признаками (`*_vgg16_fc7.h5`, `*_pca.h5`), словарь `coco2014_vocab.json`, списки URL изображений |
| `artifacts/` | результаты обучения: чекпоинты `best_model.pt`, файлы метрик `metrics.json` |
| `train.py` | обучение модели, сохранение лучшего состояния и логирование метрик |
| `eval.py` | вычисление `loss`, `perplexity`, `BLEU-1..4`, опциональная визуализация примеров |
| `infer.py` | генерация подписей для случайных изображений |
| `experiments.py` | перебор гиперпараметров (learning rate, batch size, оптимизатор, scheduler, режим интеграции) с сохранением результатов в CSV |
| `model.py`, `metrics.py`, `data.py`, `utils.py` | реализация модели, функций загрузки данных, метрик и утилит |
| `caption_visualization.ipynb`, `viz.py` | визуализация примеров и подписей |

---

## Подготовка окружения

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install numpy h5py matplotlib tqdm requests pillow nltk
