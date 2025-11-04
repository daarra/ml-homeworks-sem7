## Обзор проекта

Проект решает задачу классификации изображений (классы: `bag`, `clock`, `cup`) путём дообучения предобученных моделей из библиотеки `timm`. Особое внимание уделено воспроизводимости: фиксируются генераторы случайных чисел, структура данных и параметров, артефакты экспериментов, экспорт лучшей модели в ONNX и запуск локального приложения.

## Структура репозитория

- `data/raw/` — исходные изображения, разложенные по папкам классов (подробности в `data/README.md`).
- `data/processed/` — место для детерминированных train/val/test сплитов (если будете генерировать).
- `src/` — исходный код обучения и конфигурации (`config.py`, `data.py`, `transforms.py`, `train.py`).
- `experiments/` — ноутбуки и каталоги `artifacts/` с результатами запусков, графиками, метриками, чекпоинтами, ONNX.
- `app/` — Gradio-приложение (`app_gradio.py`) и `labels.txt` с именами классов.

## Подготовка окружения

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install timm onnx onnxruntime gradio matplotlib pandas tqdm
```

> Если доступен CUDA, замените строку установки PyTorch на GPU-сборку.

## Запуск обучения

Все гиперпараметры описаны в `src/config.py` (датакласс `TrainConfig`). Значения по умолчанию уже выставлены в соответствии с лучшей конфигурацией (`vit_tiny_patch16_224`, `epochs=15`, `batch_size=16`, `lr=3e-4`, `freeze_backbone_epochs=3`, `scheduler=cosine`). Во время обучения отображается прогресс-бар `tqdm` по батчам, в консоль выводятся ключевые метрики за эпоху. После каждой эпохи сохраняются графики обучения (loss/accuracy) и матрицы ошибок.

### Быстрый запуск (лучшие настройки)

```bash
python -m src.train --num-workers 0
```

При наличии GPU или Apple MPS можно добавить `--device cuda` либо `--device mps`. После завершения скрипт обновит `experiments/artifacts/best.pt`, экспортирует `model.onnx` и проверит его через `onnxruntime`.

Пример запуска со сравнением нескольких семейств моделей и подбором гиперпараметров:

```bash
python -m src.train \
  --dataset-dir data/raw \
  --epochs 15 \
  --freeze-backbone-epochs 3 \
  --model-grid resnet18 efficientnet_b0 vit_tiny_patch16_224 \
  --lr-grid 3e-4 1e-4 \
  --batch-size-grid 16 32 \
  --weight-decay-grid 1e-4 5e-4 \
  --scheduler-grid cosine step \
  --num-workers 0
```

Каждый запуск создаёт папку вида `experiments/artifacts/<run_name>/`, где сохраняются:

- `best.pt` — лучший чекпоинт (по валид. точности),
- `history.csv`, `learning_curves.png` — графики loss/accuracy по эпохам,
- `confusion_matrix.csv/png` — матрица ошибок,
- `config.json` — зафиксированные параметры обучения.

Файл `experiments/artifacts/summary.json` накапливает информацию обо всех запусках, а глобально лучший результат дополнительно копируется в:

- `experiments/artifacts/best.pt`
- `experiments/artifacts/model.onnx`
- `experiments/artifacts/labels.txt`
- `experiments/artifacts/best_summary.json`

> Для создания `model.onnx` и её проверки необходимо установить `onnx` и `onnxruntime`; при их отсутствии экспорт пропускается с предупреждением.

## Анализ экспериментов

После обучения откройте `experiments/01_experiments.ipynb`:

```bash
jupyter notebook experiments/01_experiments.ipynb
```

Ноутбук загружает `summary.json`, строит сравнительные таблицы по семействам моделей, визуализирует обучение (loss/accuracy) и матрицы ошибок для интерпретации ошибок и возможного переобучения.

## Экспорт и запуск ONNX-модели

Лучший чекпоинт автоматически конвертируется в `experiments/artifacts/model.onnx` (условие — установленные `onnx` и `onnxruntime`). Экспорт тестируется через `onnxruntime.InferenceSession` на фиктивном тензоре размера `1×3×img_size×img_size`.

## Локальное приложение (Gradio)

Для инференса на CPU используйте Gradio-приложение, которое воспроизводит валидационную предобработку (`Resize → CenterCrop → Normalize (ImageNet mean/std)`) и выводит вероятности по всем классам:

```bash
python app/app_gradio.py --onnx experiments/artifacts/model.onnx --labels app/labels.txt
```

Дополнительные опции:

- `--img-size` — изменить размер входа, если обучение проводилось с другим значением (по умолчанию 224);
- `--share` — запросить публичную ссылку Gradio (если поддерживается окружением).

## Воспроизводимость

- Подготовка данных описана в `data/README.md`.
- Сид фиксируется во всех генераторах (Python, NumPy, PyTorch, даталоадеры).
- Все параметры обучения хранятся в `TrainConfig` и записываются рядом с чекпоинтом.
- Артефакты (графики, метрики, ONNX) хранятся в `experiments/artifacts/`, что позволяет воспроизвести результаты «от начала до конца».
