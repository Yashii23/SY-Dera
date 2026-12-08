
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

BASE = Path(__file__).parent
DATA = BASE / "dataset" / "processed" / "test"
MODEL = BASE / "models" / "weighted_mobilenetv2_best.keras"

THRESHOLD = 0.6

model = tf.keras.models.load_model(MODEL, compile=False)

images, labels = [], []

for class_name, label in [("eczema", 1), ("non_eczema", 0)]:
    folder = DATA / class_name

    for path in folder.rglob("*"):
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
pred = (outputs < THRESHOLD).astype(int)

tp = int(((pred == 1) & (y == 1)).sum())
fp = int(((pred == 1) & (y == 0)).sum())
tn = int(((pred == 0) & (y == 0)).sum())
fn = int(((pred == 0) & (y == 1)).sum())

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
specificity = tn / (tn + fp) if tn + fp else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
accuracy = (tp + tn) / len(y) if len(y) else 0

print("\n--- HOLDOUT TEST RESULTS ---")
print("Images:", len(y))
print("Eczema:", int(y.sum()))
print("Non-eczema:", int((y == 0).sum()))
print("Preprocessing: MobileNetV2 (-1 to 1)")
print("Threshold:", THRESHOLD)
print("\nTP:", tp, "| FP:", fp)
print("TN:", tn, "| FN:", fn)
print("\nAccuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("Specificity:", round(specificity, 4))
print("F1:", round(f1, 4))
