import json
from pathlib import Path

METRICS_DIR = Path("outputs/metrics")

experiments = [
    ("resnet18_baseline", METRICS_DIR / "resnet18_baseline_test_metrics.json", "ResNet18", "No", "Full fine-tuning"),
    ("resnet18_with_augmentation", METRICS_DIR / "resnet18_with_augmentation" / "test_metrics.json", "ResNet18", "Yes", "Full fine-tuning"),
    ("resnet18_feature_extraction_with_augmentation", METRICS_DIR / "resnet18_feature_extraction_with_augmentation" / "test_metrics.json", "ResNet18", "Yes", "Feature extraction"),
    ("resnet18_feature_extraction_without_augmentation", METRICS_DIR / "resnet18_feature_extraction_without_augmentation" / "test_metrics.json", "ResNet18", "No", "Feature extraction"),
    ("efficientnet_b0_with_augmentation", METRICS_DIR / "efficientnet_b0_with_augmentation" / "test_metrics.json", "EfficientNet-B0", "Yes", "Full fine-tuning"),
    ("efficientnet_b0_without_augmentation", METRICS_DIR / "efficientnet_b0_without_augmentation" / "test_metrics.json", "EfficientNet-B0", "No", "Full fine-tuning"),
    ("efficientnet_b0_feature_extraction_with_augmentation", METRICS_DIR / "efficientnet_b0_feature_extraction_with_augmentation" / "test_metrics.json", "EfficientNet-B0", "Yes", "Feature extraction"),
    ("efficientnet_b0_feature_extraction_without_augmentation", METRICS_DIR / "efficientnet_b0_feature_extraction_without_augmentation" / "test_metrics.json", "EfficientNet-B0", "No", "Feature extraction"),
]

rows = []

for name, path, model, augmentation, strategy in experiments:
    if not path.exists():
        print(f"Missing: {path}")
        continue

    with open(path, "r") as f:
        data = json.load(f)

    rows.append({
        "Experiment": name,
        "Model": model,
        "Augmentation": augmentation,
        "Strategy": strategy,
        "Test Accuracy": data["test_accuracy"],
        "Test Macro F1": data["test_macro_f1"],
        "Test Loss": data["test_loss"],
    })

rows = sorted(rows, key=lambda x: x["Test Macro F1"], reverse=True)

print("\nComparison Table")
print("=" * 135)
print(f"{'Experiment':55s} {'Model':18s} {'Aug':5s} {'Strategy':20s} {'Acc':10s} {'Macro F1':10s} {'Loss':10s}")
print("-" * 135)

for r in rows:
    print(
        f"{r['Experiment']:55s} "
        f"{r['Model']:18s} "
        f"{r['Augmentation']:5s} "
        f"{r['Strategy']:20s} "
        f"{r['Test Accuracy']:.4f}     "
        f"{r['Test Macro F1']:.4f}     "
        f"{r['Test Loss']:.4f}"
    )
