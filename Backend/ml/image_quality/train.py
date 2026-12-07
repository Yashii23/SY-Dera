"""
Step 3: train the lightweight image-quality CNN (from scratch, CPU-friendly).

Architecture (input 224x224x3, raw 0..255 pixels):
  Rescaling(1/255)                                    <- preprocessing lives in the model
  Conv 3x3/2 (24) + BN + ReLU                          112x112
  SeparableConv 3x3/2 (48) + BN + ReLU                  56x56
  SeparableConv 3x3 (48) + BN + ReLU                    56x56
  [SeparableConv 3x3 + BN + ReLU] x2 (72), 2nd /2       28x28
  [SeparableConv 3x3 + BN + ReLU] x2 (128), 2nd /2      14x14
  [SeparableConv 3x3 + BN + ReLU] x2 (192), 2nd /2       7x7
  SeparableConv 3x3 (256) + BN + ReLU                    7x7
  (BatchNorm momentum 0.9 so running statistics settle quickly on a small dataset)
  concat(GlobalAveragePooling, GlobalMaxPooling)  -> Dropout(0.3) -> Dense(7, softmax)

Average pooling captures global properties (exposure, blur, haze); max pooling helps with
localised problems (glare, obstructions, blockiness).

Training: Adam + cosine decay, label smoothing 0.05, class weights (inverse frequency),
quality-preserving augmentation only (flips, 90-degree rotations), early stopping on the
validation loss. The ACCEPT threshold on P(acceptable) is chosen on the VALIDATION split
only (never on test): the highest balanced accuracy among thresholds whose poor-quality
recall on validation is >= 0.95.
"""
from __future__ import annotations

import csv
import json
import time

import numpy as np

from common import CLASSES, QUALITY_DATA_DIR, QUALITY_MODEL_PATH, REPORT_DIR

import tensorflow as tf  # noqa: E402
import keras  # noqa: E402
from keras import layers  # noqa: E402

SEED = 7
BATCH = 32
EPOCHS = 25
INPUT_SHAPE = (224, 224, 3)

keras.utils.set_random_seed(SEED)


def build_model() -> keras.Model:
    inputs = keras.Input(shape=INPUT_SHAPE, name="image_0_255")
    x = layers.Rescaling(1.0 / 255.0, name="scale_0_1")(inputs)
    def block(x, filters, stride):
        x = layers.SeparableConv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        return layers.ReLU()(x)

    x = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = block(x, 48, 2)
    x = block(x, 48, 1)
    for filters in (72, 128, 192):
        x = block(x, filters, 1)
        x = block(x, filters, 2)
    x = block(x, 256, 1)
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="quality_class")(x)
    return keras.Model(inputs, outputs, name="sydera_image_quality_cnn")


def load_split(split: str):
    rows = [m for m in csv.DictReader(open(QUALITY_DATA_DIR / "manifest.csv", encoding="utf-8")) if m["split"] == split]
    paths = [str(QUALITY_DATA_DIR / m["path"]) for m in rows]
    labels = [CLASSES.index(m["label"]) for m in rows]
    return rows, paths, np.array(labels, dtype=np.int32)


def decode(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.ensure_shape(img, INPUT_SHAPE)
    return img, label  # uint8; cast after caching to keep memory low


def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    return img, label


def make_ds(paths, labels, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    n_classes = len(CLASSES)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), tf.one_hot(y, n_classes)))
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def choose_threshold(p_acc: np.ndarray, is_poor: np.ndarray) -> dict:
    """Accept iff P(acceptable) >= t. Pick t on validation data."""
    best = None
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        rejected = p_acc < t
        poor_recall = float((rejected & is_poor).sum() / max(is_poor.sum(), 1))
        acc_keep = float((~rejected & ~is_poor).sum() / max((~is_poor).sum(), 1))
        bal = (poor_recall + acc_keep) / 2
        cand = {"threshold": float(t), "val_poor_quality_recall": round(poor_recall, 4),
                "val_acceptable_retention": round(acc_keep, 4), "val_balanced_accuracy": round(bal, 4)}
        if poor_recall >= 0.95 and (best is None or bal > best["val_balanced_accuracy"]):
            best = cand
    if best is None:  # fall back to the highest poor-quality recall
        t = 0.95
        rejected = p_acc < t
        best = {"threshold": t, "val_poor_quality_recall": float((rejected & is_poor).mean()), "note": "recall target not reached"}
    best["rule"] = "accept iff P(acceptable) >= threshold; chosen on validation split (poor-quality recall >= 0.95, max balanced accuracy)"
    return best


def main() -> None:
    _, train_paths, train_y = load_split("train")
    _, val_paths, val_y = load_split("val")
    counts = np.bincount(train_y, minlength=len(CLASSES))
    class_weight = {i: float(len(train_y) / (len(CLASSES) * c)) for i, c in enumerate(counts)}

    model = build_model()
    model.summary()
    steps = int(np.ceil(len(train_paths) / BATCH)) * EPOCHS
    model.compile(
        optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(2e-3, steps, alpha=0.05)),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    QUALITY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(QUALITY_MODEL_PATH), monitor="val_loss", save_best_only=True),
    ]
    start = time.time()
    history = model.fit(
        make_ds(train_paths, train_y, True),
        validation_data=make_ds(val_paths, val_y, False),
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    duration = time.time() - start

    model = keras.saving.load_model(str(QUALITY_MODEL_PATH))
    val_probs = model.predict(make_ds(val_paths, val_y, False), verbose=0)
    threshold = choose_threshold(val_probs[:, CLASSES.index("acceptable")], val_y != CLASSES.index("acceptable"))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "classes": CLASSES,
        "train_samples": len(train_paths),
        "val_samples": len(val_paths),
        "class_weight": class_weight,
        "epochs_run": len(history.history["loss"]),
        "best_val_loss": float(min(history.history["val_loss"])),
        "training_seconds": round(duration, 1),
        "parameters": int(model.count_params()),
        "history": {k: [round(float(v), 4) for v in vals] for k, vals in history.history.items()},
        "decision_threshold": threshold,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
    }
    (REPORT_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
