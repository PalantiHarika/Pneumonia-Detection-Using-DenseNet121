"""Evaluate the student classifier and export a machine-readable test report."""
import argparse
import json
from pathlib import Path


def summarize(labels, scores):
    matrix = [[0, 0], [0, 0]]
    for label, score in zip(labels, scores, strict=True):
        if label not in (0, 1) or not 0 <= score <= 1:
            raise ValueError("Expected binary labels and probabilities in [0, 1]")
        matrix[int(label)][int(score > 0.5)] += 1
    (tn, fp), (fn, tp) = matrix
    if not (tn + fp and tp + fn):
        raise ValueError("The test set must include both classes")
    count = tn + fp + fn + tp
    return {
        "samples": count,
        "threshold": 0.5,
        "classes": ["NORMAL", "PNEUMONIA"],
        "confusion_matrix": matrix,
        "accuracy": (tn + tp) / count,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="pneumonia_model.h5")
    parser.add_argument("--test-dir", default="chest_xray/test")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    from sklearn.metrics import classification_report
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    images = ImageDataGenerator(rescale=1. / 255).flow_from_directory(
        args.test_dir, classes=["NORMAL", "PNEUMONIA"], target_size=(224, 224),
        batch_size=32, class_mode="binary", shuffle=False)
    scores = load_model(args.model, compile=False).predict(images).ravel()
    report = summarize(images.classes, scores)
    report["classification"] = classification_report(
        images.classes, scores > 0.5, target_names=report["classes"],
        output_dict=True, zero_division=0)
    result = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
