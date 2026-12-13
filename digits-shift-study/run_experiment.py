"""Measure how well simple digit classifiers handle image translations."""

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


SPLIT_SEED = 42
CV_SEED = 43
BOOTSTRAP_SEED = 44
BOOTSTRAP_ROUNDS = 4000
DIRECTIONS = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
DIGITS = np.arange(10)
BASELINE = "SVM"
AUGMENTED = "SVM + augmentation"
COLORS = ["#738499", "#906500", "#6E53A0", "#007F76"]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shifted(images, dy, dx):
    """Translate inside the existing frame. Zero-fill any exposed border."""
    height, width = images.shape[1:]
    result = np.zeros_like(images)
    y0, y1 = max(0, dy), min(height, height + dy)
    x0, x1 = max(0, dx), min(width, width + dx)
    result[:, y0:y1, x0:x1] = images[:, y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return result


def shift_views(images, pixels):
    return {
        name: shifted(images, dy * pixels, dx * pixels)
        for name, (dy, dx) in DIRECTIONS.items()
    }


def features(images):
    return images.reshape(len(images), 64) / 16.0


def train_models(images, labels):
    models = {
        "Logistic regression": LogisticRegression(C=1.0, max_iter=2000),
        "5-NN": KNeighborsClassifier(n_neighbors=5),
        BASELINE: SVC(kernel="rbf", C=5.0, gamma=0.08),
        AUGMENTED: SVC(kernel="rbf", C=5.0, gamma=0.08),
    }
    original = features(images)
    augmented = features(np.concatenate([images, *shift_views(images, 1).values()]))
    for name, estimator in models.items():
        if name == AUGMENTED:
            estimator.fit(augmented, np.tile(labels, 5))
        else:
            estimator.fit(original, labels)
    return models


def predict_views(models, images, levels):
    views = {0: {"Original": images}}
    views.update({pixels: shift_views(images, pixels) for pixels in levels if pixels})
    predictions = {
        name: {pixels: {direction: model.predict(features(view))
                        for direction, view in variants.items()}
               for pixels, variants in views.items()}
        for name, model in models.items()
    }
    return views, predictions


def metric_row(model, pixels, labels, predictions):
    pred = np.concatenate(list(predictions.values()))
    actual = np.tile(labels, len(predictions))
    return {
        "model": model,
        "shift_pixels": pixels,
        "n_predictions": len(pred),
        "n_correct": int(np.count_nonzero(actual == pred)),
        "accuracy": accuracy_score(actual, pred),
        "macro_f1": f1_score(actual, pred, labels=DIGITS, average="macro"),
    }


def cross_validate(images, labels):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    rows = []
    for fold, (fit, valid) in enumerate(folds.split(images, labels), start=1):
        models = train_models(images[fit], labels[fit])
        _, predictions = predict_views(models, images[valid], (0, 1, 2))
        for name, by_level in predictions.items():
            for pixels, by_direction in by_level.items():
                rows.append({"fold": fold, **metric_row(name, pixels, labels[valid], by_direction)})
    return rows


def paired_intervals(labels, predictions):
    """Resample original images, keeping their directions and model pairs together."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, len(labels), size=(BOOTSTRAP_ROUNDS, len(labels)))
    rows = []
    for pixels, base in predictions[BASELINE].items():
        augmented = predictions[AUGMENTED][pixels]
        base_correct = np.column_stack([p == labels for p in base.values()])
        aug_correct = np.column_stack([p == labels for p in augmented.values()])
        per_image_change = aug_correct.mean(axis=1) - base_correct.mean(axis=1)
        lower, upper = np.percentile(per_image_change[samples].mean(axis=1), [2.5, 97.5])
        rows.append({
            "shift_pixels": pixels,
            "accuracy_change": float(per_image_change.mean()),
            "ci_95_low": float(lower),
            "ci_95_high": float(upper),
        })
    return rows


def analyze_directions(images, labels, views, predictions):
    rows = []
    original_ink = images.sum(axis=(1, 2))
    for pixels, by_direction in views.items():
        for direction, view in by_direction.items():
            ink = view.sum(axis=(1, 2))
            info = {
                "direction": direction,
                "mean_ink_retained": float(np.mean(ink / original_ink)),
                "blank_images": int(np.count_nonzero(ink == 0)),
            }
            for name, levels in predictions.items():
                row = metric_row(name, pixels, labels, {direction: levels[pixels][direction]})
                rows.append({**info, **row})
    return rows


def save_predictions(path, test_ids, labels, predictions):
    rows = []
    for name, by_level in predictions.items():
        for pixels, by_direction in by_level.items():
            for direction, pred in by_direction.items():
                for image_id, label, estimate in zip(test_ids, labels, pred, strict=True):
                    rows.append({"image_id": image_id, "actual": label, "model": name,
                                 "shift_pixels": pixels, "direction": direction, "predicted": estimate})
    save_csv(path, rows)


def plot_scores(rows, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    for name, color in zip(dict.fromkeys(row["model"] for row in rows), COLORS, strict=True):
        scores = [100 * row["accuracy"] for row in rows if row["model"] == name]
        ax.plot([0, 1, 2], scores, marker="o", markersize=6, linewidth=2.2, color=color, label=name)
    ax.set(xticks=[0, 1, 2], xticklabels=["Original", "1 pixel", "2 pixels"],
           ylim=(0, 105), ylabel="Test accuracy (%)")
    ax.set_xlim(-0.12, 2.12)
    ax.grid(axis="y", color="#dce4ea")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", ncols=2, frameon=False, fontsize=9)
    fig.savefig(out / "accuracy.png", dpi=200)
    plt.close(fig)


def plot_confusions(labels, predictions, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), layout="constrained")
    class_rows = []
    confusion_rows = []
    for ax, name in zip(axes, (BASELINE, AUGMENTED), strict=True):
        pred = np.concatenate(list(predictions[name][1].values()))
        matrix = confusion_matrix(np.tile(labels, 4), pred, labels=DIGITS)
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        heat = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set(title=name, xlabel="Predicted digit", ylabel="True digit", xticks=DIGITS, yticks=DIGITS)
        for digit, (counts, rates) in enumerate(zip(matrix, normalized, strict=True)):
            class_rows.append({"model": name, "digit": digit, "n": int(counts.sum()),
                               "n_correct": int(counts[digit]), "recall": float(rates[digit])})
            for estimated, (count, rate) in enumerate(zip(counts, rates, strict=True)):
                confusion_rows.append({"model": name, "actual": digit, "predicted": estimated,
                                       "count": int(count), "row_fraction": float(rate)})
                if digit == estimated or rate >= 0.10:
                    ax.text(estimated, digit, f"{100 * rate:.0f}", ha="center", va="center",
                            fontsize=7, color="white" if rate > 0.53 else "#13283b")
    fig.colorbar(heat, ax=axes, ticks=[0, 0.5, 1], format=matplotlib.ticker.PercentFormatter(1))
    fig.savefig(out / "confusion_1px.png", dpi=200)
    plt.close(fig)
    save_csv(out / "class_recall_1px.csv", class_rows)
    save_csv(out / "confusion_1px.csv", confusion_rows)


def plot_examples(views, out):
    # Choose the first held-out image before inspecting any predictions.
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.6), layout="constrained")
    examples = {"Original": views[0]["Original"], **views[1]}
    for ax, (direction, images) in zip(axes, examples.items(), strict=True):
        ax.imshow(images[0], cmap="gray", vmin=0, vmax=16, interpolation="nearest")
        ax.set_title(direction, fontsize=10)
        ax.axis("off")
    fig.savefig(out / "translation_example.png", dpi=200)
    plt.close(fig)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    digits = load_digits()
    images, labels = digits.images, digits.target
    ids = np.arange(len(labels))
    duplicate_images = len(images) - len(np.unique(digits.data, axis=0))
    missing_values = int(np.count_nonzero(~np.isfinite(images)))
    if duplicate_images or missing_values or images.min() < 0 or images.max() > 16:
        raise ValueError("Unexpected dataset quality issue. Check the dataset before splitting.")

    train, test = train_test_split(ids, test_size=0.25, random_state=SPLIT_SEED, stratify=labels)
    test.sort()
    environment = {
        "python": platform.python_version(), "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
    }
    audit = {
        "samples": len(labels), "image_shape": list(images.shape[1:]),
        "pixel_min": int(images.min()), "pixel_max": int(images.max()),
        "missing_values": missing_values, "duplicate_images": duplicate_images,
        "constant_pixel_columns": int(np.count_nonzero(np.ptp(digits.data, axis=0) == 0)),
        "train_images": len(train), "test_images": len(test),
        "augmented_training_images": 5 * len(train),
        "seeds": {"split": SPLIT_SEED, "cv": CV_SEED, "bootstrap": BOOTSTRAP_SEED},
        "bootstrap_rounds": BOOTSTRAP_ROUNDS, "example_test_image": int(test[0]),
        "example_label": int(labels[test[0]]), "environment": environment,
    }
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    save_csv(out / "class_counts.csv", [
        {"digit": digit, "overall": np.count_nonzero(labels == digit),
         "train": np.count_nonzero(labels[train] == digit), "test": np.count_nonzero(labels[test] == digit)}
        for digit in DIGITS
    ])
    test_labels = labels[test]
    with threadpool_limits(limits=1):
        save_csv(out / "cross_validation.csv", cross_validate(images[train], labels[train]))
        models = train_models(images[train], labels[train])
        views, predictions = predict_views(models, images[test], (0, 1, 2))

    metrics = [metric_row(name, pixels, test_labels, by_direction)
               for name, levels in predictions.items() for pixels, by_direction in levels.items()]
    save_csv(out / "test_metrics.csv", metrics)
    save_csv(out / "paired_bootstrap.csv", paired_intervals(test_labels, predictions))
    save_csv(out / "directions.csv", analyze_directions(images[test], test_labels, views, predictions))
    save_predictions(out / "test_predictions.csv", test, test_labels, predictions)
    plot_scores(metrics, out)
    plot_confusions(test_labels, predictions, out)
    plot_examples(views, out)
    for row in metrics:
        print(f"{row['model']:>18} | {row['shift_pixels']} px | "
              f"accuracy {row['accuracy']:.2%} | macro F1 {row['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    run(parser.parse_args().out)
