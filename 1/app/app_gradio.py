import argparse
import sys
from pathlib import Path
from typing import List

import gradio as gr
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.transforms import build_val_transforms  # noqa: E402 (важно для одинаковой предобработки)


def load_labels(path: Path) -> List[str]:
    """Читаем `labels.txt` и возвращаем список классов без пустых строк."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_preprocess(img_size: int):
    """Подготавливаем трансформацию, идентичную валидационной цепочке обучения."""
    transform = build_val_transforms(img_size)

    def _preprocess(image: Image.Image) -> np.ndarray:
        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = transform(image)
        return tensor.unsqueeze(0).numpy()

    return _preprocess


def softmax(logits: np.ndarray) -> np.ndarray:
    """Мягкое преобразование логитов в вероятности."""
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / np.sum(exp)


def create_interface(onnx_path: Path, labels_path: Path, img_size: int):
    import onnxruntime as ort

    preprocess = build_preprocess(img_size)
    labels = load_labels(labels_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def predict(image: Image.Image):
        batch = preprocess(image)
        outputs = session.run(None, {input_name: batch})[0]
        probs = softmax(outputs[0])
        confidences = {label: float(probs[idx]) for idx, label in enumerate(labels)}
        top_idx = int(np.argmax(probs))
        return confidences, labels[top_idx]

    description = (
        f"ONNX-модель: `{onnx_path}`\n\n"
        f"Классы: {', '.join(labels)}\n"
        f"Размер входа: {img_size}×{img_size}"
    )

    interface = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Изображение"),
        outputs=[
            gr.Label(num_top_classes=len(labels), label="Вероятности классов"),
            gr.Textbox(label="Предсказанный класс"),
        ],
        title="Классификация предметов (ONNX)",
        description=description,
        flagging_mode="never",
    )
    return interface


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio app for ONNX model inference.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to ONNX model exported by train.py")
    parser.add_argument("--labels", type=Path, required=True, help="Path to labels.txt file")
    parser.add_argument("--img-size", type=int, default=224, help="Input resolution used during training")
    parser.add_argument("--share", action="store_true", help="Enable Gradio sharing (if supported).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    interface = create_interface(args.onnx, args.labels, args.img_size)
    interface.launch(share=args.share)


if __name__ == "__main__":
    main()
