
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

BASE = Path(__file__).parent
DATA = BASE / "dataset" / "processed" / "validation"
MODEL = BASE / "models" / "weighted_mobilenetv2_best.keras"

model = tf.keras.models.load_model(MODEL, compile=False)

images, labels = [], []

for class_name, label in [("eczema", 1), ("non_eczema", 0)]:
    for path in (DATA / class_name).rglob("*"):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        with Image.open(path) as img:
            img = img.convert("RGB").resize(
                (224, 224), Image.Resampling.BILINEAR
            )
            images.append(np.asarray(img, dtype=np.float32))

        labels.append(label)

X = np.stack(images) / 127.5 - 1.0
y = np.array(labels)

outputs = model.predict(X, batch_size=16, verbose=0).reshape(-1)

print("Threshold | Precision | Recall | F1 | TP | FP | FN")

for threshold in np.arange(0.1, 1.0, 0.1):
    pred = (outputs < threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f"{threshold:.1f}       | {precision:.3f}     | "
        f"{recall:.3f}  | {f1:.3f} | {tp} | {fp} | {fn}"
    )
