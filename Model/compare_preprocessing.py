
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

BASE = Path(__file__).parent
DATA = BASE / "dataset" / "processed" / "validation"
MODEL = BASE / "models" / "weighted_mobilenetv2_best.keras"

THRESHOLD = 0.6
model = tf.keras.models.load_model(MODEL, compile=False)

images = []
labels = []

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

pixels = np.stack(images)
y_true = np.array(labels)

methods = {
    "Raw 0-255": pixels,
    "Scaled 0-1": pixels / 255.0,
    "MobileNetV2 -1 to 1": pixels / 127.5 - 1.0,
}

print("Validation images:", len(y_true))
print("Eczema:", int(y_true.sum()))
print("Non-eczema:", int((y_true == 0).sum()))

for name, batch in methods.items():
    outputs = model.predict(batch, batch_size=16, verbose=0).reshape(-1)
    predictions = (outputs < THRESHOLD).astype(int)

    tp = int(((predictions == 1) & (y_true == 1)).sum())
    fp = int(((predictions == 1) & (y_true == 0)).sum())
    fn = int(((predictions == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{name}")
    print("Output range:", round(float(outputs.min()), 4),
          "to", round(float(outputs.max()), 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("TP, FP, FN:", tp, fp, fn)
