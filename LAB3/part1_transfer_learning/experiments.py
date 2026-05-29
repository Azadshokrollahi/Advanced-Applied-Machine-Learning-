import json
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    CHECKPOINT_DIR,
    PLOTS_DIR,
    METRICS_DIR,
    NUM_CLASSES,
    EXPERIMENTS,
    SEED,
    DEVICE,
)

from dataset import get_dataloaders
from models import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def plot_curves(history, save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(save_dir / "loss_curve.png")
    plt.close()

    plt.figure()
    plt.plot(history["train_acc"], label="Train Accuracy")
    plt.plot(history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(save_dir / "accuracy_curve.png")
    plt.close()

    plt.figure()
    plt.plot(history["train_f1"], label="Train Macro F1")
    plt.plot(history["val_f1"], label="Val Macro F1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.legend()
    plt.savefig(save_dir / "f1_curve.png")
    plt.close()


def run_experiment(exp):
    name = exp["name"]
    print(f"\nRunning experiment: {name}")

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        batch_size=exp["batch_size"],
        augmentation=exp["augmentation"]
    )

    model = build_model(
        model_name=exp["model"],
        num_classes=NUM_CLASSES,
        fine_tune=exp["fine_tune"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=exp["learning_rate"],
        weight_decay=exp["weight_decay"]
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    best_val_f1 = 0.0
    checkpoint_path = CHECKPOINT_DIR / f"best_{name}.pth"

    for epoch in range(exp["num_epochs"]):
        model.train()

        running_loss = 0.0
        all_labels = []
        all_preds = []

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            preds = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = accuracy_score(all_labels, all_preds)
        train_f1 = f1_score(all_labels, all_preds, average="macro")

        val_loss, val_acc, val_f1, _ = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(
            f"Epoch [{epoch + 1}/{exp['num_epochs']}] "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc:.4f}, "
            f"Train F1: {train_f1:.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}, "
            f"Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model: {checkpoint_path}")

    exp_metric_dir = METRICS_DIR / name
    exp_plot_dir = PLOTS_DIR / name

    exp_metric_dir.mkdir(parents=True, exist_ok=True)
    exp_plot_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_metric_dir / "history.json", "w") as f:
        json.dump(history, f, indent=4)

    plot_curves(history, exp_plot_dir)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    test_loss, test_acc, test_f1, report = evaluate(
        model,
        test_loader,
        criterion,
        device,
        class_names
    )

    metrics = {
        "experiment": name,
        "model": exp["model"],
        "augmentation": exp["augmentation"],
        "fine_tune": exp["fine_tune"],
        "learning_rate": exp["learning_rate"],
        "batch_size": exp["batch_size"],
        "num_epochs": exp["num_epochs"],
        "weight_decay": exp["weight_decay"],
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "class_names": class_names,
    }

    with open(exp_metric_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    with open(exp_metric_dir / "classification_report.txt", "w") as f:
        f.write(report)

    print(report)
    print(f"{name} Test Macro F1: {test_f1:.4f}")


def main():
    set_seed(SEED)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    for exp in EXPERIMENTS:
        run_experiment(exp)


if __name__ == "__main__":
    main()
