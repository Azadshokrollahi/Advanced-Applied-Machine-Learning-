import json

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    CHECKPOINT_DIR,
    METRICS_DIR,
    NUM_CLASSES,
    BATCH_SIZE,
    DEVICE,
)

from dataset import get_dataloaders
from models import build_model


def evaluate(model, dataloader, criterion, device, class_names=None):
    model.eval()

    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    loss = running_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    report = None
    if class_names is not None:
        report = classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            digits=4
        )

    return loss, accuracy, macro_f1, report


def main():
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, _, test_loader, class_names = get_dataloaders(
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        batch_size=BATCH_SIZE,
        augmentation=False
    )

    model = build_model(
        model_name="resnet18",
        num_classes=NUM_CLASSES,
        fine_tune=True
    ).to(device)

    checkpoint_path = CHECKPOINT_DIR / "best_resnet18_baseline.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc, test_f1, report = evaluate(
        model,
        test_loader,
        criterion,
        device,
        class_names
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "model": "resnet18",
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "class_names": class_names,
    }

    with open(METRICS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    with open(METRICS_DIR / "evaluation_classification_report.txt", "w") as f:
        f.write(report)

    print(report)
    print(f"Test Macro F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()
