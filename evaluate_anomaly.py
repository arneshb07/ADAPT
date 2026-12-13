import csv
from pathlib import Path

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from src.anomaly_model import AnomalyDetector


ROOT = Path("data/raw/mvtec-ad-metal-nut/metal_nut")
OUTPUT = Path("data/outputs/anomaly_scores.csv")


def main():
    train_folder = ROOT / "train" / "good"
    test_folder = ROOT / "test"

    if not train_folder.is_dir() or not test_folder.is_dir():
        raise FileNotFoundError(
            f"Dataset folders not found under: {ROOT.resolve()}"
        )

    detector = AnomalyDetector()
    count = detector.fit(train_folder)

    print(f"Normal training images: {count}")
    print("Scoring test images...")

    rows = []

    for category_folder in sorted(test_folder.iterdir()):
        if not category_folder.is_dir():
            continue

        label = 0 if category_folder.name == "good" else 1

        for image_path in sorted(category_folder.iterdir()):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            }:
                continue

            result = detector.predict(image_path)
            rows.append({
                "image": str(image_path),
                "category": category_folder.name,
                "is_defective": label,
                "anomaly_score": result["anomaly_score"],
            })

    if not rows:
        raise RuntimeError("No test images were scored.")

    y_true = [row["is_defective"] for row in rows]
    scores = [row["anomaly_score"] for row in rows]

    if len(set(y_true)) != 2:
        raise RuntimeError("Test set must contain normal and defective images.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    auc = roc_auc_score(y_true, scores)
    average_precision = average_precision_score(y_true, scores)

    print("\n--- ADAPT anomaly baseline results ---")
    print(f"Test images scored: {len(rows)}")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Average precision: {average_precision:.4f}")
    print(f"Scores saved to: {OUTPUT.resolve()}")
    print("Higher anomaly scores indicate greater distance from normal features.")
    print("These metrics measure ranking quality, not a validated PASS/FAIL threshold.")


if __name__ == "__main__":
    main()
