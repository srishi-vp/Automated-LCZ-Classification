
import gc
import csv
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from data.preprocessing.dataset import So2SatDataset
from models.ts_seres2former import TSSERes2Former
from models.chromaformer import ChromaFormer


# ---------------- CONFIGURATION ----------------

BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.0001
NUM_CLASSES = 17
SEED = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize():
    if DEVICE.type == "mps":
        torch.mps.synchronize()


# ---------------- DATA LOADERS ----------------

def get_loaders():

    train_data = So2SatDataset("training")
    val_data = So2SatDataset("validation")

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_data, val_data, train_loader, val_loader


# ---------------- MODEL FORWARD ----------------

def model_forward(model, sen1, sen2, model_name):

    if model_name == "ChromaFormer":
        inputs = torch.cat([sen1, sen2], dim=1)
        return model(inputs)

    return model(sen1, sen2)


# ---------------- TRAINING ----------------

def train_one_epoch(model, loader, optimizer, criterion, model_name):

    model.train()

    total_loss = 0
    all_predictions = []
    all_labels = []

    for batch in loader:

        sen1 = batch["sen1"].to(DEVICE)
        sen2 = batch["sen2"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad()

        outputs = model_forward(
            model, sen1, sen2, model_name
        )

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.detach().cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return total_loss / len(loader), accuracy


# ---------------- VALIDATION ----------------

def validate(model, loader, criterion, model_name):

    model.eval()

    total_loss = 0
    predictions = []
    actual = []

    synchronize()
    validation_start = time.perf_counter()

    with torch.no_grad():

        for batch in loader:

            sen1 = batch["sen1"].to(DEVICE)
            sen2 = batch["sen2"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            outputs = model_forward(
                model, sen1, sen2, model_name
            )

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions.extend(
                outputs.argmax(1).cpu().tolist()
            )

            actual.extend(labels.cpu().tolist())

    synchronize()
    validation_time = time.perf_counter() - validation_start

    accuracy = accuracy_score(actual, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predictions,
        average="macro",
        zero_division=0
    )

    return (
        total_loss / len(loader),
        accuracy,
        precision,
        recall,
        f1,
        validation_time
    )


# ---------------- TRAIN MODEL ----------------

def run_training(model_name, model):

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("DEVICE:", DEVICE)
    print("EPOCHS:", EPOCHS)
    print("=" * 65)

    set_seed(SEED)

    model = model.to(DEVICE)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    train_data, val_data, train_loader, val_loader = get_loaders()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []
    best_val_loss = float("inf")
    start_epoch = 0
    previous_training_time = 0.0

    # Resume ChromaFormer training
    if model_name == "ChromaFormer":

        checkpoint_path = OUTPUT_DIR / f"{model_name}_latest.pth"
        history_path = OUTPUT_DIR / f"{model_name}_history.json"

        if checkpoint_path.exists() and history_path.exists():

            print("\nLoading previous checkpoint...")

            checkpoint = torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )

            model.load_state_dict(checkpoint)

            with open(history_path, "r") as f:
                history = json.load(f)

            if history:
                start_epoch = history[-1]["epoch"]

                best_val_loss = min(
                    item["validation_loss"]
                    for item in history
                )

                previous_training_time = sum(
                    item["epoch_time_seconds"]
                    for item in history
                )

            print("Checkpoint loaded successfully!")
            print(f"Completed epochs: {start_epoch}")
            print(f"Resuming from epoch: {start_epoch + 1}")
            print(f"Best validation loss: {best_val_loss:.4f}")
            print(
                f"Previous training time: "
                f"{previous_training_time / 60:.2f} minutes"
            )
            print("Optimizer initialized again.")

    synchronize()
    total_start = time.perf_counter()

    try:

        for epoch in range(start_epoch, EPOCHS):

            synchronize()
            epoch_start = time.perf_counter()

            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                model_name
            )

            (
                val_loss,
                val_acc,
                precision,
                recall,
                f1,
                validation_time
            ) = validate(
                model,
                val_loader,
                criterion,
                model_name
            )

            synchronize()
            epoch_time = time.perf_counter() - epoch_start

            result = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc,
                "precision_macro": precision,
                "recall_macro": recall,
                "f1_macro": f1,
                "epoch_time_seconds": epoch_time,
                "validation_time_seconds": validation_time
            }

            history.append(result)

            print(
                f"\nEpoch {epoch + 1}/{EPOCHS}\n"
                f"Train Loss: {train_loss:.4f}\n"
                f"Train Accuracy: {train_acc * 100:.2f}%\n"
                f"Validation Loss: {val_loss:.4f}\n"
                f"Validation Accuracy: {val_acc * 100:.2f}%\n"
                f"Macro Precision: {precision * 100:.2f}%\n"
                f"Macro Recall: {recall * 100:.2f}%\n"
                f"Macro F1: {f1 * 100:.2f}%\n"
                f"Epoch Time: {epoch_time / 60:.2f} minutes"
            )

            # Save latest checkpoint
            torch.save(
                model.state_dict(),
                OUTPUT_DIR / f"{model_name}_latest.pth"
            )

            # Save best checkpoint
            if val_loss < best_val_loss:

                best_val_loss = val_loss

                torch.save(
                    model.state_dict(),
                    OUTPUT_DIR / f"{model_name}_best.pth"
                )

            # Save history after every epoch
            with open(
                OUTPUT_DIR / f"{model_name}_history.json",
                "w"
            ) as f:

                json.dump(history, f, indent=4)

    finally:

        synchronize()
        total_training_time = (
    previous_training_time
    + time.perf_counter()
    - total_start
)

        train_data.close()
        val_data.close()

    final_result = history[-1]

    summary = {
        "model": model_name,
        "epochs_completed": len(history),
        "parameters": total_parameters,
        "train_loss": final_result["train_loss"],
        "train_accuracy": final_result["train_accuracy"],
        "validation_loss": final_result["validation_loss"],
        "validation_accuracy": final_result["validation_accuracy"],
        "precision_macro": final_result["precision_macro"],
        "recall_macro": final_result["recall_macro"],
        "f1_macro": final_result["f1_macro"],
        "training_time_seconds": total_training_time,
        "average_epoch_time_seconds": (
            total_training_time / len(history)
        ),
        "validation_time_seconds": (
            final_result["validation_time_seconds"]
        )
    }

    with open(
        OUTPUT_DIR / f"{model_name}_summary.json",
        "w"
    ) as f:

        json.dump(summary, f, indent=4)

    print("\nCompleted:", model_name)
    print("Total training time:", round(total_training_time / 60, 2), "minutes")

    del model
    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    return summary


# ---------------- COMPARISON TABLE ----------------

def save_comparison(results):

    fields = [
        "model",
        "epochs_completed",
        "parameters",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "training_time_seconds",
        "average_epoch_time_seconds",
        "validation_time_seconds"
    ]

    with open(
        OUTPUT_DIR / "model_comparison.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    with open(
        OUTPUT_DIR / "model_comparison.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<28}"
        f"{'TS-SE-Res2Former':>18}"
        f"{'ChromaFormer':>18}"
    )

    print("-" * 65)

    first, second = results

    metrics = [
        ("Train Accuracy (%)", "train_accuracy", 100),
        ("Validation Accuracy (%)", "validation_accuracy", 100),
        ("Macro Precision (%)", "precision_macro", 100),
        ("Macro Recall (%)", "recall_macro", 100),
        ("Macro F1 (%)", "f1_macro", 100),
        ("Train Loss", "train_loss", 1),
        ("Validation Loss", "validation_loss", 1),
        ("Training Time (min)", "training_time_seconds", 1 / 60),
        ("Parameters (millions)", "parameters", 1 / 1_000_000)
    ]

    for label, key, multiplier in metrics:

        a = first[key] * multiplier
        b = second[key] * multiplier

        print(f"{label:<28}{a:>18.3f}{b:>18.3f}")

    print("\nSaved comparison files:")
    print(OUTPUT_DIR / "model_comparison.csv")
    print(OUTPUT_DIR / "model_comparison.json")


# ---------------- MAIN ----------------

# ---------------- MAIN ----------------

if __name__ == "__main__":

    # Resume only ChromaFormer
    result = run_training(
        "ChromaFormer",
        ChromaFormer(
            in_channels=18,
            num_classes=NUM_CLASSES
        )
    )

    print("\nCHROMAFORMER TRAINING COMPLETED.")