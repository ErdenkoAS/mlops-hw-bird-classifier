"""Проверка модели перед выбором: считается ли она на numpy через onnx.reference
и сколько занимает один запрос.

Запуск:
    python scripts/check_model.py
    python scripts/check_model.py bird.jpg
    python scripts/check_model.py bird.jpg model/model_fixed.onnx
    python scripts/check_model.py - model/model_fixed.onnx

Без аргументов или с "-" вместо картинки: случайный вход, только замер времени. С картинкой: top-5 классов.
Третий аргумент: другой файл .onnx (по умолчанию model/model.onnx).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.47853944, 0.4732864, 0.47434163], dtype=np.float32)


def preprocess(path: str, size: int) -> np.ndarray:
    """Повторяет EfficientNetImageProcessor: resize (nearest) -> /255 -> normalize.
    include_top=true означает второе деление на std."""
    from PIL import Image

    img = Image.open(path).convert("RGB").resize((size, size), Image.NEAREST)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    x = x / STD
    return x.transpose(2, 0, 1)[None]  # HWC -> NCHW, батч из одной картинки


def main() -> None:
    onnx_path = Path(sys.argv[2]) if len(sys.argv) > 2 else MODEL_DIR / "model.onnx"
    print("файл:", onnx_path)
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)

    init_names = {i.name for i in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in init_names]
    for kind, tensors in (("input", inputs), ("output", model.graph.output)):
        for t in tensors:
            dims = [d.dim_param or d.dim_value for d in t.type.tensor_type.shape.dim]
            dtype = onnx.TensorProto.DataType.Name(t.type.tensor_type.elem_type)
            print(f"{kind}: name={t.name} dtype={dtype} shape={dims}")
    print("opset:", [(o.domain or "ai.onnx", o.version) for o in model.opset_import])
    print("ops:", sorted({n.op_type for n in model.graph.node}))

    # размер картинки берём из графа; если он там не зафиксирован, то из конфига (260)
    size = inputs[0].type.tensor_type.shape.dim[-1].dim_value or 260
    if len(sys.argv) > 1 and sys.argv[1] != "-":
        x = preprocess(sys.argv[1], size)
    else:
        x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    feed = {inputs[0].name: x}

    ref = ReferenceEvaluator(model)
    for run in range(2):
        t0 = time.perf_counter()
        logits_ref = ref.run(None, feed)[0]
        print(f"onnx.reference, прогон {run + 1}: {time.perf_counter() - t0:.2f} с")

    config = MODEL_DIR / "config.json"
    id2label = json.loads(config.read_text()).get("id2label", {}) if config.exists() else {}
    for idx in np.argsort(logits_ref[0])[::-1][:5]:
        print(f"  {id2label.get(str(idx), idx)}: {logits_ref[0][idx]:.3f}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime не установлен, сверку пропускаю")
        return
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    logits_ort = sess.run(None, feed)[0]
    print(f"onnxruntime: {time.perf_counter() - t0:.3f} с")
    print(f"макс. расхождение с onnx.reference: {np.abs(logits_ref - logits_ort).max():.2e}")


if __name__ == "__main__":
    main()
